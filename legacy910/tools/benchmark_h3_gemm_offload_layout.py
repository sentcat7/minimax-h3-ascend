#!/usr/bin/env python3
"""Benchmark H3 exact GEMM layouts with the layerwise-offload copy included."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F


CASES = {
    "qkv": (78336, 5376, 2688),
    "out_proj": (78336, 896, 5376),
    "fc1": (78336, 5376, 3584),
    "fc2": (78336, 1792, 5376),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASES), required=True)
    parser.add_argument("--m", type=int, help="override the packed-row count")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "min_ms": min(values),
        "median_ms": float(statistics.median(values)),
        "max_ms": max(values),
    }


def tensor_contract(tensor: torch.Tensor, torch_npu) -> dict[str, object]:
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "storage_offset": int(tensor.storage_offset()),
        "contiguous": bool(tensor.is_contiguous()),
        "npu_format": int(torch_npu.get_npu_format(tensor)),
    }


def run_once(
    x: torch.Tensor,
    cpu_operand: torch.Tensor,
    *,
    mode: str,
    copy_stream,
) -> tuple[torch.Tensor, dict[str, float]]:
    device = x.device
    current_stream = torch.npu.current_stream(device=device)
    copy_start = torch.npu.Event(enable_timing=True)
    copy_done = torch.npu.Event(enable_timing=True)
    compute_start = torch.npu.Event(enable_timing=True)
    compute_done = torch.npu.Event(enable_timing=True)

    host_start = time.perf_counter_ns()
    with torch.npu.stream(copy_stream):
        device_operand = torch.empty(
            cpu_operand.shape, dtype=cpu_operand.dtype, device=device
        )
        copy_start.record(copy_stream)
        device_operand.copy_(cpu_operand, non_blocking=True)
        copy_done.record(copy_stream)

    current_stream.wait_event(copy_done)
    compute_start.record(current_stream)
    if mode == "linear":
        output = F.linear(x, device_operand)
    elif mode == "matmul":
        output = torch.matmul(x, device_operand)
    else:
        raise ValueError(f"unsupported mode: {mode}")
    compute_done.record(current_stream)
    compute_done.synchronize()
    host_end = time.perf_counter_ns()

    timings = {
        "copy_ms": float(copy_start.elapsed_time(copy_done)),
        "compute_ms": float(compute_start.elapsed_time(compute_done)),
        "copy_to_compute_done_ms": float(copy_start.elapsed_time(compute_done)),
        "host_wall_ms": float(host_end - host_start) / 1e6,
    }
    return output, timings


def run_candidate(
    x: torch.Tensor,
    cpu_operand: torch.Tensor,
    *,
    mode: str,
    copy_stream,
    warmups: int,
    repeats: int,
) -> tuple[torch.Tensor, dict[str, object]]:
    for _ in range(warmups):
        output, _ = run_once(x, cpu_operand, mode=mode, copy_stream=copy_stream)
        del output

    samples: list[dict[str, float]] = []
    output = None
    for _ in range(repeats):
        next_output, timings = run_once(
            x, cpu_operand, mode=mode, copy_stream=copy_stream
        )
        if output is not None:
            del output
        output = next_output
        samples.append(timings)
    assert output is not None
    return output, {
        "samples": samples,
        "summary": {
            key: summarize([sample[key] for sample in samples])
            for key in samples[0]
        },
    }


def main() -> int:
    args = parse_args()
    if args.warmups < 0 or args.repeats <= 0:
        raise SystemExit("warmups must be nonnegative and repeats positive")

    import torch_npu

    default_m, k, n = CASES[args.case]
    m = args.m if args.m is not None else default_m
    if m <= 0:
        raise SystemExit("m must be positive")
    torch.npu.set_device(args.device_id)
    torch.manual_seed(args.seed)
    device = torch.device(f"npu:{args.device_id}")
    copy_stream = torch.npu.Stream(device=device)
    x = torch.randn((m, k), dtype=torch.float16, device=device).contiguous()

    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed + 1)
    cpu_weight_nd = torch.empty(
        (n, k), dtype=torch.float16, device="cpu", pin_memory=True
    )
    cpu_weight_nd.normal_(generator=generator)
    cpu_weight_t_nd = (
        cpu_weight_nd.transpose(0, 1).contiguous().pin_memory()
    )
    torch.npu.synchronize()

    torch.npu.reset_peak_memory_stats(device)
    baseline, baseline_report = run_candidate(
        x,
        cpu_weight_nd,
        mode="linear",
        copy_stream=copy_stream,
        warmups=args.warmups,
        repeats=args.repeats,
    )
    candidate, candidate_report = run_candidate(
        x,
        cpu_weight_t_nd,
        mode="matmul",
        copy_stream=copy_stream,
        warmups=args.warmups,
        repeats=args.repeats,
    )
    exact = bool(torch.equal(candidate, baseline))
    max_abs = float((candidate.float() - baseline.float()).abs().max().item())

    baseline_ms = baseline_report["summary"]["copy_to_compute_done_ms"]["median_ms"]
    candidate_ms = candidate_report["summary"]["copy_to_compute_done_ms"]["median_ms"]
    report = {
        "schema": "minimax-h3-gemm-offload-layout/v1",
        "case": args.case,
        "shape": {"m": m, "k": k, "n": n},
        "device_id": args.device_id,
        "seed": args.seed,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "input": tensor_contract(x, torch_npu),
        "baseline": {
            "mode": "linear_weight_nd",
            "cpu_operand_shape": list(cpu_weight_nd.shape),
            **baseline_report,
        },
        "candidate": {
            "mode": "matmul_weight_t_nd",
            "cpu_operand_shape": list(cpu_weight_t_nd.shape),
            **candidate_report,
        },
        "candidate_vs_baseline_exact": exact,
        "candidate_vs_baseline_max_abs": max_abs,
        "speedup_copy_to_compute_done": float(baseline_ms / candidate_ms),
        "peak_memory_allocated_bytes": int(torch.npu.max_memory_allocated(device)),
        "peak_memory_reserved_bytes": int(torch.npu.max_memory_reserved(device)),
        "environment": {
            "soc_version": str(torch.npu.get_soc_version()),
            "device_name": str(torch.npu.get_device_name(args.device_id)),
            "tune_bank_path_set": bool(os.getenv("TUNE_BANK_PATH", "")),
            "op_bank_path_set": bool(os.getenv("op_bank_path", "")),
            "ascend_cache_path_set": bool(os.getenv("ASCEND_CACHE_PATH", "")),
        },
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
