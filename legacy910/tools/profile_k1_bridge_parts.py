#!/usr/bin/env python3
"""Measure legacy910 K1 prepack/core/postpack without changing its math."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=78336)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--native-core-only",
        action="store_true",
        help=(
            "Prepack once, warm and measure only attention_k1_core, then run one "
            "post-measurement fused call for a raw-bit exact reference."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def event():
    return torch.npu.Event(enable_timing=True)


def elapsed_ms(start, end) -> float:
    return float(start.elapsed_time(end))


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * quantile)))
    return float(ordered[index])


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "min_ms": min(values),
        "median_ms": float(statistics.median(values)),
        "p95_ms": percentile(values, 0.95),
        "max_ms": max(values),
    }


def digest_cpu_tensor(tensor: torch.Tensor) -> str:
    cpu = tensor.detach().to("cpu").contiguous()
    return hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()


def prepack_once(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], float]:
    start, end = event(), event()
    start.record()
    packed = torch.ops.h3_legacy910.attention_k1_prepack(
        query, key, value, float(scale)
    )
    end.record()
    torch.npu.synchronize()
    return packed, elapsed_ms(start, end)


def run_native_core(
    query_nz: torch.Tensor,
    key_nz: torch.Tensor,
    value_nz: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    start, end = event(), event()
    start.record()
    output_nz = torch.ops.h3_legacy910.attention_k1_core(
        query_nz, key_nz, value_nz
    )
    end.record()
    torch.npu.synchronize()
    return output_nz, elapsed_ms(start, end)


def run_decomposed(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    start_prepack, end_prepack = event(), event()
    start_core, end_core = event(), event()
    start_postpack, end_postpack = event(), event()
    start_total, end_total = event(), event()

    start_total.record()
    start_prepack.record()
    query_nz, key_nz, value_nz = torch.ops.h3_legacy910.attention_k1_prepack(
        query, key, value, float(scale)
    )
    end_prepack.record()
    start_core.record()
    output_nz = torch.ops.h3_legacy910.attention_k1_core(
        query_nz, key_nz, value_nz
    )
    end_core.record()
    start_postpack.record()
    output = torch.ops.h3_legacy910.attention_k1_postpack(output_nz)
    end_postpack.record()
    end_total.record()
    torch.npu.synchronize()

    timings = {
        "prepack_ms": elapsed_ms(start_prepack, end_prepack),
        "core_ms": elapsed_ms(start_core, end_core),
        "postpack_ms": elapsed_ms(start_postpack, end_postpack),
        "total_ms": elapsed_ms(start_total, end_total),
    }
    timings["event_gap_ms"] = timings["total_ms"] - sum(
        timings[name] for name in ("prepack_ms", "core_ms", "postpack_ms")
    )
    return output, timings


def run_fused(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, float]:
    start, end = event(), event()
    start.record()
    output = torch.ops.h3_legacy910.attention_k1(query, key, value, float(scale))
    end.record()
    torch.npu.synchronize()
    return output, elapsed_ms(start, end)


def run_native_core_only(
    args: argparse.Namespace,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    library: Path,
) -> tuple[dict[str, object], bool]:
    (query_nz, key_nz, value_nz), prepack_setup_ms = prepack_once(
        query, key, value, scale
    )
    for _ in range(args.warmups):
        run_native_core(query_nz, key_nz, value_nz)

    core_runs_ms: list[float] = []
    output_nz = None
    for _ in range(args.repeats):
        output_nz, core_ms = run_native_core(query_nz, key_nz, value_nz)
        core_runs_ms.append(core_ms)

    assert output_nz is not None
    output = torch.ops.h3_legacy910.attention_k1_postpack(output_nz)
    fused_output, fused_reference_ms = run_fused(query, key, value, scale)
    torch.npu.synchronize()
    exact = bool(torch.equal(output, fused_output))
    max_abs = float((output.float() - fused_output.float()).abs().max().item())
    output_sha256 = digest_cpu_tensor(output)
    fused_output_sha256 = digest_cpu_tensor(fused_output)
    report: dict[str, object] = {
        "schema": "minimax-h3-k1-native-core-profile/v1",
        "mode": "native-core-only",
        "tokens": args.tokens,
        "shape": list(query.shape),
        "device_id": args.device_id,
        "seed": args.seed,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "library": str(library),
        "prepack_setup_ms": prepack_setup_ms,
        "core_runs_ms": core_runs_ms,
        "core_summary_ms": summarize(core_runs_ms),
        "fused_reference_ms": fused_reference_ms,
        "native_vs_fused_exact": exact,
        "native_vs_fused_max_abs": max_abs,
        "output_sha256": output_sha256,
        "fused_output_sha256": fused_output_sha256,
    }
    return report, exact


def main() -> int:
    args = parse_args()
    if args.tokens <= 0 or args.warmups < 0 or args.repeats <= 0:
        raise SystemExit("tokens and repeats must be positive; warmups must be nonnegative")

    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device_id)
    library = Path(
        os.environ.get(
            "H3_ASCEND910_K1_LIBRARY",
            Path(__file__).parents[1]
            / "custom_ops/ascend910_k1/_h3_ascend910_k1_tik.cpython-311-aarch64-linux-gnu.so",
        )
    ).resolve()
    torch.ops.load_library(str(library))
    required_ops = (
        "attention_k1",
        "attention_k1_prepack",
        "attention_k1_core",
        "attention_k1_postpack",
    )
    missing = [name for name in required_ops if not hasattr(torch.ops.h3_legacy910, name)]
    if missing:
        raise RuntimeError(f"K1 diagnostic extension is missing operators: {missing}")

    torch.manual_seed(args.seed)
    shape = (args.tokens, 7, 128)
    device = torch.device(f"npu:{args.device_id}")
    query = torch.randn(shape, dtype=torch.float16, device=device).contiguous()
    key = torch.randn(shape, dtype=torch.float16, device=device).contiguous()
    value = torch.randn(shape, dtype=torch.float16, device=device).contiguous()
    scale = 1.0 / math.sqrt(128.0)

    if args.native_core_only:
        report, exact = run_native_core_only(
            args, query, key, value, scale, library
        )
        rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".part")
        temporary.write_text(rendered, encoding="utf-8")
        os.replace(temporary, args.output)
        print(rendered, end="")
        return 0 if exact else 1

    for _ in range(args.warmups):
        run_decomposed(query, key, value, scale)
        run_fused(query, key, value, scale)

    decomposed_runs: list[dict[str, float]] = []
    fused_runs: list[float] = []
    decomposed_output = fused_output = None
    for _ in range(args.repeats):
        decomposed_output, timings = run_decomposed(query, key, value, scale)
        fused_output, fused_ms = run_fused(query, key, value, scale)
        decomposed_runs.append(timings)
        fused_runs.append(fused_ms)

    assert decomposed_output is not None and fused_output is not None
    exact = bool(torch.equal(decomposed_output, fused_output))
    max_abs = float(
        (decomposed_output.float() - fused_output.float()).abs().max().item()
    )
    summaries = {
        key: summarize([run[key] for run in decomposed_runs])
        for key in (
            "prepack_ms",
            "core_ms",
            "postpack_ms",
            "total_ms",
            "event_gap_ms",
        )
    }
    fused_summary = summarize(fused_runs)
    layout_median_ms = (
        summaries["prepack_ms"]["median_ms"]
        + summaries["postpack_ms"]["median_ms"]
    )
    report = {
        "schema": "minimax-h3-k1-bridge-profile/v1",
        "tokens": args.tokens,
        "shape": list(shape),
        "device_id": args.device_id,
        "seed": args.seed,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "library": str(library),
        "decomposed_runs": decomposed_runs,
        "fused_runs_ms": fused_runs,
        "summary": {**summaries, "fused_ms": fused_summary},
        "layout_median_ms": layout_median_ms,
        "decomposed_vs_fused_exact": exact,
        "decomposed_vs_fused_max_abs": max_abs,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".part")
    temporary.write_text(rendered, encoding="utf-8")
    os.replace(temporary, args.output)
    print(rendered, end="")
    return 0 if exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
