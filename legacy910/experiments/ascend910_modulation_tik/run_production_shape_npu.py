#!/usr/bin/env python3
"""Exactness and timing gate for the static MiniMax-H3 production shape."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch_npu


TOKENS = 78336
HIDDEN = 5376
PARAM_ROWS = 9
INDEX_TOKENS = 78480
EXACT_CHUNK_ROWS = 256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=9)
    return parser.parse_args()


def build_indices(device: torch.device) -> torch.Tensor:
    runs = [
        (0, 6),
        (1, 885),
        (0, 1000),
        (2, 810),
        (0, 72595),
        (4, 2),
        (5, 2),
        (6, 2),
        (7, 2),
        (8, 2),
        (3, 1000),
        (0, 1014),
        (3, 1016),
    ]
    host = torch.cat(
        [torch.full((length,), value, dtype=torch.int32) for value, length in runs]
    )
    if host.numel() != TOKENS:
        raise AssertionError(f"invalid synthetic production indices: {host.numel()}")
    padded = torch.zeros(INDEX_TOKENS, dtype=torch.int32)
    padded[:TOKENS] = host
    return padded.to(device)


def bit_mismatches(actual: torch.Tensor, expected: torch.Tensor) -> int:
    actual_cpu = actual.detach().cpu().contiguous()
    expected_cpu = expected.detach().cpu().contiguous()
    if actual_cpu.dtype == torch.float16:
        return int(
            (actual_cpu.view(torch.int16) != expected_cpu.view(torch.int16))
            .sum()
            .item()
        )
    if actual_cpu.dtype == torch.float32:
        return int(
            (actual_cpu.view(torch.int32) != expected_cpu.view(torch.int32))
            .sum()
            .item()
        )
    raise TypeError(actual_cpu.dtype)


def exact_affine(
    actual: torch.Tensor,
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    indices: torch.Tensor,
) -> int:
    mismatches = 0
    for start in range(0, TOKENS, EXACT_CHUNK_ROWS):
        stop = min(start + EXACT_CHUNK_ROWS, TOKENS)
        local_indices = indices[start:stop]
        expected = (
            x[start:stop] * (1.0 + scale.index_select(0, local_indices))
            + shift.index_select(0, local_indices)
        ).to(torch.float16)
        mismatches += bit_mismatches(actual[start:stop], expected)
    return mismatches


def exact_gate(
    actual: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> int:
    mismatches = 0
    for start in range(0, TOKENS, EXACT_CHUNK_ROWS):
        stop = min(start + EXACT_CHUNK_ROWS, TOKENS)
        local_indices = indices[start:stop]
        expected = (
            residual[start:stop]
            + gate.index_select(0, local_indices) * other[start:stop]
        ).to(torch.float32)
        mismatches += bit_mismatches(actual[start:stop], expected)
    return mismatches


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return float(ordered[index])


def time_operator(operation, warmups: int, repeats: int) -> dict[str, object]:
    for _ in range(warmups):
        output = operation()
        torch.npu.synchronize()
        del output
    device_times = []
    host_times = []
    for _ in range(repeats):
        start_event = torch.npu.Event(enable_timing=True)
        end_event = torch.npu.Event(enable_timing=True)
        host_start = time.perf_counter()
        start_event.record()
        output = operation()
        end_event.record()
        torch.npu.synchronize()
        host_times.append((time.perf_counter() - host_start) * 1000.0)
        device_times.append(float(start_event.elapsed_time(end_event)))
        del output
    p50 = float(statistics.median(device_times))
    p95 = percentile(device_times, 0.95)
    return {
        "device_ms": device_times,
        "host_ms": host_times,
        "device_p50_ms": p50,
        "device_p95_ms": p95,
        "stable": p95 <= 1.15 * p50,
    }


def main() -> int:
    args = parse_args()
    library = args.library.resolve()
    if not library.is_file():
        raise SystemExit(f"library missing: {library}")
    if args.warmups < 1 or args.repeats < 5:
        raise SystemExit("require at least one warmup and five repeats")

    torch.ops.load_library(str(library))
    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    torch.manual_seed(20260824)
    residual = torch.empty((TOKENS, HIDDEN), dtype=torch.float32, device=device)
    residual.uniform_(-2.0, 2.0)
    other = torch.empty((TOKENS, HIDDEN), dtype=torch.float16, device=device)
    other.uniform_(-2.0, 2.0)
    scale = torch.empty((PARAM_ROWS, HIDDEN), dtype=torch.float16, device=device)
    shift = torch.empty((PARAM_ROWS, HIDDEN), dtype=torch.float16, device=device)
    gate = torch.empty((PARAM_ROWS, HIDDEN), dtype=torch.float16, device=device)
    scale.uniform_(-0.25, 0.25)
    shift.uniform_(-0.25, 0.25)
    gate.uniform_(-0.25, 0.25)
    indices = build_indices(device)
    torch.npu.synchronize()

    affine = lambda: torch.ops.h3_legacy910.modulate_affine_production(
        residual, scale, shift, indices
    )
    gated = lambda: torch.ops.h3_legacy910.gate_residual_production(
        residual, gate, other, indices
    )

    affine_actual = affine()
    torch.npu.synchronize()
    affine_mismatches = exact_affine(
        affine_actual, residual, scale, shift, indices
    )
    del affine_actual
    gate_actual = gated()
    torch.npu.synchronize()
    gate_mismatches = exact_gate(gate_actual, residual, gate, other, indices)
    del gate_actual
    torch.npu.synchronize()

    affine_timing = time_operator(affine, args.warmups, args.repeats)
    gate_timing = time_operator(gated, args.warmups, args.repeats)
    combined_p50 = (
        2.0 * float(affine_timing["device_p50_ms"])
        + 2.0 * float(gate_timing["device_p50_ms"])
    )
    exact = affine_mismatches == 0 and gate_mismatches == 0
    stable = bool(affine_timing["stable"] and gate_timing["stable"])
    go = exact and stable and combined_p50 <= 25.0
    result = {
        "schema": "h3-modulation-tik-production-shape-gate/v1",
        "device": str(device),
        "library": str(library),
        "shape": [TOKENS, HIDDEN],
        "parameter_shape": [PARAM_ROWS, HIDDEN],
        "indices": {
            "dtype": "torch.int32",
            "runs": 13,
            "padded_tokens": INDEX_TOKENS,
            "unique_values": list(range(PARAM_ROWS)),
            "counts": [74615, 885, 810, 2016, 2, 2, 2, 2, 2],
            "min_run": 2,
            "max_run": 72595,
        },
        "exact": exact,
        "affine_mismatch_count": affine_mismatches,
        "gate_mismatch_count": gate_mismatches,
        "affine_timing": affine_timing,
        "gate_timing": gate_timing,
        "combined_four_call_p50_ms": combined_p50,
        "threshold_ms": 25.0,
        "go": go,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if go else 1


if __name__ == "__main__":
    raise SystemExit(main())
