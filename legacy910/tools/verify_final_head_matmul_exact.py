#!/usr/bin/env python3
"""Repeat one production-shape FP32 final-head GEMM on a single Ascend NPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import torch
import torch.nn.functional as F


def _sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().to(device="cpu").contiguous()
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rows", type=int, default=78400)
    parser.add_argument("--in-features", type=int, default=5376)
    parser.add_argument("--out-features", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2101)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--deterministic-algorithms", action="store_true")
    args = parser.parse_args()
    for name in ("rows", "in_features", "out_features", "repeats"):
        if getattr(args, name) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    if args.warmup < 0:
        raise SystemExit("--warmup must be non-negative")

    import torch_npu  # noqa: F401

    torch.use_deterministic_algorithms(args.deterministic_algorithms)
    torch.npu.set_device(args.device)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    x = torch.randn(
        (args.rows, args.in_features), dtype=torch.float32, generator=generator
    ).npu(non_blocking=False)
    weight = torch.randn(
        (args.out_features, args.in_features),
        dtype=torch.float32,
        generator=generator,
    ).npu(non_blocking=False)
    bias = torch.randn(
        (args.out_features,), dtype=torch.float32, generator=generator
    ).npu(non_blocking=False)

    for _ in range(args.warmup):
        F.linear(x, weight, bias)
        torch.npu.synchronize()

    digests: list[str] = []
    elapsed_ms: list[float] = []
    reference: torch.Tensor | None = None
    max_abs: list[float] = []
    for _ in range(args.repeats):
        started = time.perf_counter()
        output = F.linear(x, weight, bias)
        torch.npu.synchronize()
        elapsed_ms.append((time.perf_counter() - started) * 1000.0)
        cpu_output = output.detach().to(device="cpu").contiguous()
        digests.append(_sha256(cpu_output))
        if reference is None:
            reference = cpu_output
            max_abs.append(0.0)
        else:
            max_abs.append(float((cpu_output - reference).abs().max().item()))

    report = {
        "schema": "minimax-h3-final-head-matmul-exact/v1",
        "device": args.device,
        "shape": [args.rows, args.in_features, args.out_features],
        "dtype": "torch.float32",
        "seed": args.seed,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "deterministic_algorithms": args.deterministic_algorithms,
        "atb_matmul_shuffle_k_enable": os.getenv("ATB_MATMUL_SHUFFLE_K_ENABLE"),
        "digests": digests,
        "all_exact": len(set(digests)) == 1,
        "max_abs_vs_first": max_abs,
        "elapsed_ms": elapsed_ms,
    }
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    if not report["all_exact"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
