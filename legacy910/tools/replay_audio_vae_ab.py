#!/usr/bin/env python3
"""Replay one saved MiniMax-H3 audio latent through native and official VAEs."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import sys
import wave
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from safetensors.torch import load_file


def _stats(value: torch.Tensor) -> dict[str, object]:
    data = value.detach().float().cpu()
    return {
        "shape": list(data.shape),
        "dtype": str(value.dtype),
        "finite": bool(torch.isfinite(data).all()),
        "min": float(data.min()),
        "max": float(data.max()),
        "mean": float(data.mean()),
        "rms": float(torch.sqrt(torch.mean(data.square()))),
        "clipped_samples": int((data.abs() >= 1.0).sum()),
    }


def _write_pcm16(path: Path, waveform: torch.Tensor, sample_rate: int) -> None:
    samples = waveform.detach().float().cpu()
    if samples.ndim == 3 and samples.shape[1] == 1:
        samples = samples[:, 0, :]
    if samples.ndim != 2:
        raise ValueError(f"expected [channels,samples], got {tuple(samples.shape)}")
    pcm = (samples.clamp(-1, 1).t() * 32767.0).round().to(torch.int16).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(int(samples.shape[0]))
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm.tobytes())


def _decode_official(
    component_dir: Path, latent: torch.Tensor, device: str
) -> torch.Tensor:
    sys.path.insert(0, str(component_dir.parent))
    module = importlib.import_module("audio_vae.minimax_h3_audio_vae")
    model = module.MiniMaxH3AudioVAE.from_pretrained(str(component_dir))
    model = model.eval().to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        result = model.decode(latent.to(device=device, dtype=torch.float32))
        torch.npu.synchronize()
    return result.detach().float().cpu()


def _decode_native(
    component_dir: Path, latent: torch.Tensor, device: str
) -> torch.Tensor:
    from sglang.multimodal_gen.configs.models.vaes.minimax_h3_audio import (
        MiniMaxH3AudioVAEConfig,
    )
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import (
        MiniMaxH3AudioVAE,
    )

    model = MiniMaxH3AudioVAE(MiniMaxH3AudioVAEConfig())
    model.load_state_dict(load_file(component_dir / "model.safetensors"), strict=True)
    model = model.eval().to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        result = model.decode(latent.to(device=device, dtype=torch.float32))
        torch.npu.synchronize()
    return result.detach().float().cpu()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--component-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    args = parser.parse_args()

    artifact = torch.load(args.snapshot, map_location="cpu", weights_only=False)
    latent = artifact["audio"]["tensor"].detach().float().cpu()
    config = json.loads((args.component_dir / "config.json").read_text("utf-8"))
    mean = torch.tensor(config["latents_mean"], dtype=torch.float32).view(1, -1, 1)
    std = torch.tensor(config["latents_std"], dtype=torch.float32).view(1, -1, 1)
    normalized_input = latent * std + mean

    torch.npu.set_device(args.device)
    official = _decode_official(args.component_dir, normalized_input, args.device)
    official_raw = _decode_official(args.component_dir, latent, args.device)
    gc.collect()
    torch.npu.empty_cache()
    native = _decode_native(args.component_dir, normalized_input, args.device)

    if native.shape != official.shape:
        raise RuntimeError(f"native/official shape mismatch: {native.shape} vs {official.shape}")
    delta = native - official
    denom = float(torch.linalg.vector_norm(native) * torch.linalg.vector_norm(official))
    cosine = (
        float(torch.dot(native.reshape(-1), official.reshape(-1)) / denom)
        if denom > 0
        else math.nan
    )
    sample_rate = int(config.get("sample_rate", 32000))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, waveform in (
        ("native", native),
        ("official", official),
        ("official_raw_latent", official_raw),
    ):
        _write_pcm16(args.output_dir / f"{name}.wav", waveform, sample_rate)

    report = {
        "schema": "minimax-h3-audio-vae-ab/v1",
        "request_id": artifact.get("request_id"),
        "snapshot": str(args.snapshot),
        "component_dir": str(args.component_dir),
        "latent": _stats(latent),
        "normalized_input": _stats(normalized_input),
        "native": _stats(native),
        "official": _stats(official),
        "official_raw_latent": _stats(official_raw),
        "native_official_max_abs": float(delta.abs().max()),
        "native_official_mean_abs": float(delta.abs().mean()),
        "native_official_cosine": cosine,
        "sample_rate": sample_rate,
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
