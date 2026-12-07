#!/usr/bin/env python3
"""Benchmark one production-shape F.linear and persist full raw-bit evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-bits", type=Path, required=True)
    return parser.parse_args()


def event():
    return torch.npu.Event(enable_timing=True)


def digest_cpu_tensor(
    tensor: torch.Tensor,
    *,
    output_bits: Path | None = None,
) -> tuple[str, int]:
    cpu = tensor.detach().to(device="cpu").contiguous()
    raw = memoryview(cpu.numpy()).cast("B")
    digest = hashlib.sha256()
    chunk_size = 64 * 1024 * 1024
    handle = None
    try:
        if output_bits is not None:
            output_bits.parent.mkdir(parents=True, exist_ok=True)
            handle = output_bits.open("xb")
        for start in range(0, len(raw), chunk_size):
            chunk = raw[start : start + chunk_size]
            digest.update(chunk)
            if handle is not None:
                handle.write(chunk)
    finally:
        if handle is not None:
            handle.close()
    return digest.hexdigest(), len(raw)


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


def main() -> int:
    args = parse_args()
    if min(args.m, args.k, args.n, args.repeats) <= 0 or args.warmups < 0:
        raise SystemExit("m/k/n/repeats must be positive and warmups nonnegative")
    for target in (args.output, args.output_bits):
        if target.exists():
            raise SystemExit(f"output must be fresh: {target}")

    import torch_npu

    torch.npu.set_device(args.device_id)
    torch.manual_seed(args.seed)
    device = torch.device(f"npu:{args.device_id}")
    x = torch.randn((args.m, args.k), dtype=torch.float16, device=device).contiguous()
    weight = torch.randn(
        (args.n, args.k), dtype=torch.float16, device=device
    ).contiguous()
    torch.npu.synchronize()

    for _ in range(args.warmups):
        F.linear(x, weight)
        torch.npu.synchronize()

    if hasattr(torch.npu, "reset_peak_memory_stats"):
        torch.npu.reset_peak_memory_stats(args.device_id)
    timings: list[float] = []
    output = None
    reference = None
    repeat_exact: list[bool] = []
    for _ in range(args.repeats):
        start, end = event(), event()
        start.record()
        output = F.linear(x, weight)
        end.record()
        torch.npu.synchronize()
        timings.append(float(start.elapsed_time(end)))
        if reference is None:
            reference = output.clone()
            repeat_exact.append(True)
        else:
            repeat_exact.append(bool(torch.equal(output, reference)))
    assert output is not None

    output_sha256, output_bytes = digest_cpu_tensor(
        output, output_bits=args.output_bits
    )
    input_sha256, input_bytes = digest_cpu_tensor(x)
    weight_sha256, weight_bytes = digest_cpu_tensor(weight)
    report = {
        "schema": "minimax-h3-linear-bank-benchmark/v1",
        "label": args.label,
        "shape": {"m": args.m, "k": args.k, "n": args.n},
        "dtype": "torch.float16",
        "device_id": args.device_id,
        "seed": args.seed,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "timings_ms": timings,
        "summary": {
            "min_ms": min(timings),
            "median_ms": float(statistics.median(timings)),
            "max_ms": max(timings),
        },
        "repeat_exact": repeat_exact,
        "all_repeats_exact": all(repeat_exact),
        "input": {
            **tensor_contract(x, torch_npu),
            "sha256": input_sha256,
            "bytes": input_bytes,
        },
        "weight": {
            **tensor_contract(weight, torch_npu),
            "sha256": weight_sha256,
            "bytes": weight_bytes,
        },
        "output": {
            **tensor_contract(output, torch_npu),
            "sha256": output_sha256,
            "bytes": output_bytes,
            "raw_bits_path": str(args.output_bits),
        },
        "memory": {
            "max_allocated_bytes": int(torch.npu.max_memory_allocated(args.device_id)),
            "max_reserved_bytes": int(torch.npu.max_memory_reserved(args.device_id)),
        },
        "environment": {
            "soc_version": str(torch.npu.get_soc_version()),
            "device_name": str(torch.npu.get_device_name(args.device_id)),
            "tune_bank_path": os.getenv("TUNE_BANK_PATH", ""),
            "ascend_cache_path": os.getenv("ASCEND_CACHE_PATH", ""),
            "acl_op_compiler_cache_mode": os.getenv(
                "ACL_OP_COMPILER_CACHE_MODE", ""
            ),
            "acl_op_compiler_cache_dir": os.getenv(
                "ACL_OP_COMPILER_CACHE_DIR", ""
            ),
        },
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".part")
    temporary.write_text(rendered, encoding="utf-8")
    os.replace(temporary, args.output)
    print(rendered, end="")
    return 0 if report["all_repeats_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
