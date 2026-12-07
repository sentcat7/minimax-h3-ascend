#!/usr/bin/env python3
"""Decode one MiniMax-H3 video latent with TP1 or TP8 and compare outputs.

The decode modes run on the target machine.  ``compare`` is CPU-only and
compares the canonical post-processor tensors emitted by the two runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch


SCHEMA = "minimax-h3-video-vae-replay/v1"


def _atomic_torch_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.part")
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.part")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_component_config(component_dir: Path) -> dict[str, Any]:
    config = json.loads((component_dir / "config.json").read_text(encoding="utf-8"))
    for name in ("latents_mean", "latents_std"):
        values = config.get(name)
        if not isinstance(values, list) or len(values) != 24:
            raise ValueError(f"video VAE config {name} must contain 24 values")
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
            raise ValueError(f"video VAE config {name} must contain finite numbers")
    if not all(float(value) > 0 for value in config["latents_std"]):
        raise ValueError("video VAE config latents_std must be positive")
    return config


def _load_snapshot(path: Path) -> tuple[dict[str, Any], torch.Tensor]:
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(artifact, dict) or artifact.get("schema") != "minimax-h3-final-latents/v1":
        raise ValueError("unsupported final-latent artifact")
    video = artifact.get("video")
    latent = video.get("tensor") if isinstance(video, dict) else None
    if not isinstance(latent, torch.Tensor) or latent.ndim != 5:
        raise ValueError("snapshot video tensor must be [B,C,T,H,W]")
    if tuple(latent.shape[:2]) != (1, 24):
        raise ValueError(f"snapshot video tensor must start with [1,24], got {tuple(latent.shape)}")
    if not torch.isfinite(latent).all().item():
        raise ValueError("snapshot video tensor contains non-finite values")
    return artifact, latent.float().contiguous()


def reverse_normalize(latent: torch.Tensor, config: dict[str, Any]) -> torch.Tensor:
    mean = torch.tensor(config["latents_mean"], dtype=latent.dtype).view(1, 24, 1, 1, 1)
    std = torch.tensor(config["latents_std"], dtype=latent.dtype).view(1, 24, 1, 1, 1)
    return latent * std + mean


def _tensor_sha256(tensor: torch.Tensor) -> str:
    """Hash a contiguous CPU tensor without allocating one giant byte string."""
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        raise ValueError("tensor hash requires a contiguous CPU tensor")
    digest = hashlib.sha256()
    digest.update(memoryview(tensor.numpy()).cast("B"))
    return digest.hexdigest()


def _init_runtime(topology: str) -> tuple[int, int, Any | None]:
    expected_world = 8 if topology == "tp8" else 1
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size != expected_world:
        raise RuntimeError(f"{topology} replay requires WORLD_SIZE={expected_world}, got {world_size}")

    control_group = None
    if topology == "tp8":
        runtime_dir = Path(__file__).resolve().parents[1] / "runtime"
        sys.path.insert(0, str(runtime_dir))
        from torchrun_entry import bootstrap, get_control_group

        bootstrap()
        control_group = get_control_group()
    else:
        import torch_npu  # noqa: F401

        torch.npu.set_device(local_rank)

    from sglang.multimodal_gen.runtime.distributed import parallel_state

    parallel_state.maybe_init_distributed_environment_and_model_parallel(
        tp_size=expected_world,
        sp_size=1,
        cfg_degree=1,
        ulysses_degree=1,
        ring_degree=1,
        dp_size=1,
        distributed_init_method="env://",
        dist_timeout=int(os.getenv("HCCL_EXEC_TIMEOUT", "1800")),
    )
    decode_group = parallel_state.get_decode_parallel_group_coordinator()
    if decode_group.world_size != expected_world:
        raise RuntimeError(
            f"decode group must have {expected_world} ranks, got {decode_group.world_size}"
        )
    return rank, local_rank, control_group


def _load_vae(component_dir: Path, *, parallel: bool, device: torch.device):
    from safetensors.torch import load_file
    from sglang.multimodal_gen.configs.models.vaes.minimax_h3_video import (
        MiniMaxH3VideoVAEConfig,
    )
    from sglang.multimodal_gen.runtime.loader.utils import set_default_torch_dtype, skip_init_modules
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3VideoVAE

    component_config = _read_component_config(component_dir)
    config = MiniMaxH3VideoVAEConfig(
        use_tiling=True,
        use_parallel_tiling=parallel,
        use_parallel_decode=parallel,
        parallel_decode_mode="tiled",
    )
    config.update_model_arch(component_config)
    config.post_init()
    dtype = torch.float16
    with set_default_torch_dtype(dtype), skip_init_modules():
        vae = MiniMaxH3VideoVAE(config).to(device=device, dtype=dtype)
    weights_path = component_dir / "source" / "model.safetensors"
    loaded = load_file(str(weights_path), device="cpu")
    incompatible = vae.load_state_dict(loaded, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict video VAE load failed: {incompatible}")
    del loaded
    vae.eval()
    return vae, component_config


def decode(args: argparse.Namespace) -> int:
    if args.repeat < 1:
        raise ValueError("--repeat must be at least 1")
    os.environ.setdefault("SGLANG_ASCEND_PROFILE", "legacy_910_d801")
    os.environ.setdefault("H3_VAE_DECODE_STACK_TILING", "0")
    os.environ.setdefault("MINIMAX_H3_VAE_DECODER_STREAM_TEMPORAL_CAT", "1")
    os.environ.setdefault("MINIMAX_H3_VAE_DECODER_TEMPORAL_CAT_DTYPE", "float32")
    rank, local_rank, _control_group = _init_runtime(args.topology)
    import torch.distributed as dist

    device = torch.device(f"npu:{local_rank}")
    artifact, latent = _load_snapshot(args.snapshot)
    vae, component_config = _load_vae(
        args.component_dir, parallel=args.topology == "tp8", device=device
    )
    normalized = reverse_normalize(latent, component_config).to(device)
    from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
    geometry = artifact.get("target_geometry") or {}
    target_h = int(geometry.get("latent_h", latent.shape[-2])) * 16
    target_w = int(geometry.get("latent_w", latent.shape[-1])) * 16
    repeat_reports: list[dict[str, Any]] = []
    baseline_frames: torch.Tensor | None = None
    output_frames: torch.Tensor | None = None
    output_shape: list[int] | None = None
    all_repeats_exact = True

    for repeat_index in range(args.repeat):
        dist.barrier()
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(device)
        started = time.perf_counter()
        with torch.no_grad(), torch.autocast(device_type="npu", dtype=torch.float16):
            with set_forward_context(current_timestep=0, attn_metadata=None):
                decoded = vae.decode_base(normalized)
            frames = vae.processor.revert_tensor(decoded)
        torch.npu.synchronize()
        decode_seconds = time.perf_counter() - started
        if frames.ndim != 5 or tuple(frames.shape[:2]) != (1, 3):
            raise RuntimeError(f"unexpected decoded frame shape {tuple(frames.shape)}")
        frames = frames[..., :target_h, :target_w].float().contiguous()
        current_output_shape = list(frames.shape)
        if output_shape is None:
            output_shape = current_output_shape
        elif current_output_shape != output_shape:
            raise RuntimeError(
                f"decoded frame shape changed between repeats: "
                f"{current_output_shape} != {output_shape}"
            )
        if not torch.isfinite(frames).all().item():
            raise RuntimeError("decoded frames contain non-finite values")
        peak_bytes = int(torch.npu.max_memory_allocated(device))
        repeat_report: dict[str, Any] = {
            "index": repeat_index,
            "decode_seconds": decode_seconds,
            "peak_memory_bytes": peak_bytes,
            "output_min": float(frames.min().item()),
            "output_max": float(frames.max().item()),
            "output_mean": float(frames.mean().item()),
        }
        if rank == 0:
            current_frames = frames.cpu()
            repeat_report["sha256"] = _tensor_sha256(current_frames)
            if baseline_frames is None:
                baseline_frames = current_frames
                repeat_report["exact_vs_first"] = True
            else:
                exact = bool(torch.equal(baseline_frames, current_frames))
                repeat_report["exact_vs_first"] = exact
                all_repeats_exact = all_repeats_exact and exact
            if repeat_index == args.repeat - 1:
                output_frames = current_frames
        repeat_reports.append(repeat_report)
        del decoded, frames

    if rank == 0 and (baseline_frames is None or output_frames is None):
        raise RuntimeError("rank 0 did not retain decoded frames")
    first_repeat = repeat_reports[0]
    final_repeat = repeat_reports[-1]
    report = {
        "schema": SCHEMA,
        "mode": "decode",
        "topology": args.topology,
        "rank": rank,
        "world_size": dist.get_world_size(),
        "snapshot": str(args.snapshot),
        "request_id": artifact.get("request_id"),
        "latent_shape": list(latent.shape),
        "output_shape": output_shape,
        "decode_seconds": first_repeat["decode_seconds"],
        "peak_memory_bytes": first_repeat["peak_memory_bytes"],
        "output_min": final_repeat["output_min"],
        "output_max": final_repeat["output_max"],
        "output_mean": final_repeat["output_mean"],
        "repeat_count": args.repeat,
        "repeat_exact": all_repeats_exact if rank == 0 else None,
        "repeats": repeat_reports,
    }
    _atomic_json(report, args.report_dir / f"{args.topology}-rank{rank}.json")
    if rank == 0:
        _atomic_torch_save(
            {
                "schema": SCHEMA,
                "topology": args.topology,
                "frames": output_frames,
                "report": report,
            },
            args.output,
        )
    dist.barrier()
    return 0


def _tile_boundaries(length: int, tile_size: int = 256, overlap_min: int = 64, ratio: int = 16) -> list[int]:
    if tile_size >= length:
        return []
    count = math.ceil(length / tile_size)
    while True:
        overlaps = [overlap_min] * (count - 1)
        remaining = tile_size * count - sum(overlaps) - length
        if remaining < 0:
            count += 1
        else:
            break
    for index in range(remaining // ratio):
        overlaps[index % (count - 1)] += ratio
    starts = [0]
    for overlap in overlaps:
        starts.append(starts[-1] + tile_size - overlap)
    return starts[1:]


def _global_ssim(sum_x: float, sum_y: float, sum_x2: float, sum_y2: float, sum_xy: float, count: int, data_range: float) -> float:
    mean_x, mean_y = sum_x / count, sum_y / count
    var_x = max(sum_x2 / count - mean_x * mean_x, 0.0)
    var_y = max(sum_y2 / count - mean_y * mean_y, 0.0)
    covariance = sum_xy / count - mean_x * mean_y
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    return ((2 * mean_x * mean_y + c1) * (2 * covariance + c2)) / (
        (mean_x * mean_x + mean_y * mean_y + c1) * (var_x + var_y + c2)
    )


def compare(args: argparse.Namespace) -> int:
    reference = torch.load(args.reference, map_location="cpu", weights_only=False)["frames"]
    candidate = torch.load(args.candidate, map_location="cpu", weights_only=False)["frames"]
    if reference.shape != candidate.shape:
        raise ValueError(f"shape mismatch: {tuple(reference.shape)} != {tuple(candidate.shape)}")
    reference = reference.float()
    candidate = candidate.float()
    data_range = max(float(reference.max() - reference.min()), 1e-12)
    count = reference.numel()
    seam_mask = torch.zeros(reference.shape[-2:], dtype=torch.bool)
    for y in _tile_boundaries(reference.shape[-2]):
        seam_mask[max(0, y - args.seam_radius) : y + args.seam_radius + 1, :] = True
    for x in _tile_boundaries(reference.shape[-1]):
        seam_mask[:, max(0, x - args.seam_radius) : x + args.seam_radius + 1] = True
    sum_x = sum_y = sum_x2 = sum_y2 = sum_xy = 0.0
    square_error_sum = absolute_error_sum = 0.0
    seam_absolute_sum = non_seam_absolute_sum = 0.0
    seam_count = non_seam_count = 0
    max_abs = 0.0
    # Accumulate in FP64 one temporal frame at a time.  A single float32
    # cosine reduction over a 760M-element tensor exceeded 1.0 on the target
    # CPU, even for identical inputs; streaming FP64 is both bounded and exact.
    for frame_index in range(reference.shape[-3]):
        x = reference[..., frame_index, :, :]
        y = candidate[..., frame_index, :, :]
        difference = y - x
        absolute = difference.abs()
        sum_x += float(x.sum(dtype=torch.float64))
        sum_y += float(y.sum(dtype=torch.float64))
        sum_x2 += float(x.square().sum(dtype=torch.float64))
        sum_y2 += float(y.square().sum(dtype=torch.float64))
        sum_xy += float((x * y).sum(dtype=torch.float64))
        square_error_sum += float(difference.square().sum(dtype=torch.float64))
        absolute_error_sum += float(absolute.sum(dtype=torch.float64))
        max_abs = max(max_abs, float(absolute.max()))
        seam_values = absolute[..., seam_mask]
        non_seam_values = absolute[..., ~seam_mask]
        seam_absolute_sum += float(seam_values.sum(dtype=torch.float64))
        non_seam_absolute_sum += float(non_seam_values.sum(dtype=torch.float64))
        seam_count += seam_values.numel()
        non_seam_count += non_seam_values.numel()

    mse = square_error_sum / count
    mean_abs = absolute_error_sum / count
    cosine = sum_xy / math.sqrt(sum_x2 * sum_y2)
    ssim = _global_ssim(sum_x, sum_y, sum_x2, sum_y2, sum_xy, count, data_range)
    psnr = math.inf if mse == 0 else 10.0 * math.log10(data_range * data_range / mse)
    report = {
        "schema": SCHEMA,
        "mode": "compare",
        "reference": str(args.reference),
        "candidate": str(args.candidate),
        "shape": list(reference.shape),
        "data_range": data_range,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mean_abs": mean_abs,
        "max_abs": max_abs,
        "cosine": cosine,
        "psnr_db": psnr,
        "ssim_global": ssim,
        "seam_mean_abs": seam_absolute_sum / seam_count if seam_count else 0.0,
        "non_seam_mean_abs": (
            non_seam_absolute_sum / non_seam_count if non_seam_count else 0.0
        ),
        "passed": bool(psnr >= args.min_psnr and ssim >= args.min_ssim),
        "thresholds": {"min_psnr_db": args.min_psnr, "min_ssim": args.min_ssim},
    }
    _atomic_json(report, args.report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["passed"] else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    decode_parser = subparsers.add_parser("decode")
    decode_parser.add_argument("--topology", choices=("tp1", "tp8"), required=True)
    decode_parser.add_argument("--snapshot", type=Path, required=True)
    decode_parser.add_argument("--component-dir", type=Path, required=True)
    decode_parser.add_argument("--output", type=Path, required=True)
    decode_parser.add_argument("--report-dir", type=Path, required=True)
    decode_parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="decode repeatedly in one loaded process to separate cold and warm execution",
    )
    decode_parser.set_defaults(handler=decode)
    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--reference", type=Path, required=True)
    compare_parser.add_argument("--candidate", type=Path, required=True)
    compare_parser.add_argument("--report", type=Path, required=True)
    compare_parser.add_argument("--seam-radius", type=int, default=4)
    compare_parser.add_argument("--min-psnr", type=float, default=50.0)
    compare_parser.add_argument("--min-ssim", type=float, default=0.999)
    compare_parser.set_defaults(handler=compare)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
