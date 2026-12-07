#!/usr/bin/env python3
"""Numerical and bounded-memory smoke for the legacy Ascend910 K1 op."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), required=True)
    parser.add_argument("--tokens", type=int, default=17)
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--skip-reference", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.device == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(0)
    library = Path(
        os.environ.get(
            "H3_ASCEND910_K1_LIBRARY",
            Path(__file__).parents[1]
            / "custom_ops/ascend910_k1/_h3_ascend910_k1.cpython-311-aarch64-linux-gnu.so",
        )
    ).resolve()
    torch.ops.load_library(str(library))
    torch.manual_seed(args.seed)
    device = torch.device(args.device + (":0" if args.device == "npu" else ""))
    query = torch.randn(args.tokens, 7, 128, dtype=torch.float16, device=device)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    scale = 1.0 / math.sqrt(128.0)
    if args.device == "npu":
        torch.npu.synchronize()
    durations_ms = []
    output = None
    for _ in range(args.repeats):
        started = time.monotonic()
        output = torch.ops.h3_legacy910.attention_k1(query, key, value, scale)
        if args.device == "npu":
            torch.npu.synchronize()
        durations_ms.append((time.monotonic() - started) * 1000.0)
    assert output is not None
    report: dict[str, object] = {
        "device": args.device,
        "tokens": args.tokens,
        "shape": list(output.shape),
        "dtype": str(output.dtype),
        "finite": bool(torch.isfinite(output).all().item()),
        "durations_ms": durations_ms,
        "library": str(library),
    }
    if not args.skip_reference:
        q = query.transpose(0, 1).cpu().float()
        k = key.transpose(0, 1).cpu().float()
        v = value.transpose(0, 1).cpu().float()
        reference = (
            torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * scale, dim=-1)
            @ v
        ).transpose(0, 1).half()
        difference = (output.cpu() - reference).abs().float()
        report["max_abs_error"] = float(difference.max().item())
        report["mean_abs_error"] = float(difference.mean().item())
        if report["max_abs_error"] > 0.08:
            raise RuntimeError(f"K1 numerical mismatch: {report}")
    if not report["finite"] or output.shape != query.shape or output.dtype != torch.float16:
        raise RuntimeError(f"K1 output contract failed: {report}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
