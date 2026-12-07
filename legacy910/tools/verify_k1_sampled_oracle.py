#!/usr/bin/env python3
"""Compare production legacy910 K1 output rows with a CPU FP32 oracle."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch


def sample_indices(tokens: int, count: int) -> list[int]:
    if tokens <= 0 or count <= 0:
        raise ValueError("tokens and sample count must be positive")
    count = min(tokens, count)
    if count == 1:
        return [tokens // 2]
    return sorted({round(index * (tokens - 1) / (count - 1)) for index in range(count)})


def sampled_fp32_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: list[int],
    scale: float,
) -> torch.Tensor:
    """Exact full-key attention for selected query rows, accumulated in FP32."""
    q = query[indices].float().permute(1, 0, 2)
    k = key.float().permute(1, 2, 0)
    v = value.float().permute(1, 0, 2)
    scores = torch.matmul(q, k) * float(scale)
    probabilities = torch.softmax(scores, dim=-1)
    return torch.matmul(probabilities, v).permute(1, 0, 2).contiguous()


def cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    left_flat = left.float().reshape(-1)
    right_flat = right.float().reshape(-1)
    denominator = torch.linalg.vector_norm(left_flat) * torch.linalg.vector_norm(right_flat)
    if float(denominator.item()) == 0.0:
        return 1.0 if torch.equal(left_flat, right_flat) else 0.0
    return float(torch.dot(left_flat, right_flat).div(denominator).item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=38912)
    parser.add_argument("--sample-queries", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260822)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-abs", type=float, default=2e-2)
    parser.add_argument("--mean-abs", type=float, default=2e-3)
    parser.add_argument("--min-cosine", type=float, default=0.999)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.tokens <= 0 or args.sample_queries <= 0 or args.warmups < 0 or args.repeats <= 0:
        raise SystemExit("invalid positive token/sample/repeat arguments")
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device_id)
    library = Path(
        os.environ.get(
            "H3_ASCEND910_K1_LIBRARY",
            Path(__file__).parents[1]
            / "custom_ops/ascend910_k1/_h3_ascend910_k1.cpython-311-aarch64-linux-gnu.so",
        )
    ).resolve()
    torch.ops.load_library(str(library))

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    shape = (args.tokens, 7, 128)
    query_cpu = torch.randn(shape, dtype=torch.float16, generator=generator)
    key_cpu = torch.randn(shape, dtype=torch.float16, generator=generator)
    value_cpu = torch.randn(shape, dtype=torch.float16, generator=generator)
    device = torch.device(f"npu:{args.device_id}")
    query = query_cpu.to(device).contiguous()
    key = key_cpu.to(device).contiguous()
    value = value_cpu.to(device).contiguous()
    scale = 1.0 / math.sqrt(128.0)

    for _ in range(args.warmups):
        torch.ops.h3_legacy910.attention_k1(query, key, value, scale)
        torch.npu.synchronize()
    durations_ms = []
    output = None
    for _ in range(args.repeats):
        started = time.monotonic()
        output = torch.ops.h3_legacy910.attention_k1(query, key, value, scale)
        torch.npu.synchronize()
        durations_ms.append((time.monotonic() - started) * 1000.0)
    assert output is not None

    indices = sample_indices(args.tokens, args.sample_queries)
    actual = output[indices].cpu().float()
    reference = sampled_fp32_reference(query_cpu, key_cpu, value_cpu, indices, scale)
    difference = (actual - reference).abs()
    metrics = {
        "max_abs": float(difference.max().item()),
        "mean_abs": float(difference.mean().item()),
        "p99_abs": float(torch.quantile(difference.reshape(-1), 0.99).item()),
        "cosine": cosine(actual, reference),
    }
    finite = bool(torch.isfinite(output).all().item())
    passed = bool(
        finite
        and metrics["max_abs"] <= args.max_abs
        and metrics["mean_abs"] <= args.mean_abs
        and metrics["cosine"] >= args.min_cosine
    )
    report = {
        "schema": "minimax-h3-k1-sampled-fp32-oracle/v1",
        "tokens": args.tokens,
        "shape": list(shape),
        "sample_indices": indices,
        "seed": args.seed,
        "device_id": args.device_id,
        "library": str(library),
        "durations_ms": durations_ms,
        "finite": finite,
        "metrics": metrics,
        "thresholds": {
            "max_abs": args.max_abs,
            "mean_abs": args.mean_abs,
            "min_cosine": args.min_cosine,
        },
        "passed": passed,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".part")
    temporary.write_text(rendered, encoding="utf-8")
    os.replace(temporary, args.output)
    print(rendered, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
