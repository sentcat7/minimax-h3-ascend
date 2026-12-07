#!/usr/bin/env python3
"""Capture one production-shape H3 FP16 linear in the torch-NPU profiler."""

from __future__ import annotations

import argparse
import json
import os
import time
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
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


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
    if min(args.m, args.k, args.n) <= 0:
        raise SystemExit("m/k/n must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"output directory must be fresh: {args.output_dir}")

    import torch_npu
    from torch_npu.profiler import (
        AiCMetrics,
        ExportType,
        ProfilerActivity,
        ProfilerLevel,
        _ExperimentalConfig,
        profile,
        schedule,
        tensorboard_trace_handler,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.npu.set_device(args.device_id)
    torch.manual_seed(args.seed)
    device = torch.device(f"npu:{args.device_id}")
    x = torch.randn((args.m, args.k), dtype=torch.float16, device=device).contiguous()
    weight = torch.randn(
        (args.n, args.k), dtype=torch.float16, device=device
    ).contiguous()

    # Prime lazy compilation outside the captured interval. The profiled call remains
    # the same eager F.linear contract used by the H3 tensor-parallel projection.
    F.linear(x, weight)
    torch.npu.synchronize()

    experimental_config = _ExperimentalConfig(
        export_type=[ExportType.Text, ExportType.Db],
        profiler_level=ProfilerLevel.Level1,
        aic_metrics=AiCMetrics.PipeUtilization,
        msprof_tx=False,
        l2_cache=False,
        op_attr=True,
        data_simplification=False,
        record_op_args=True,
    )
    handler = tensorboard_trace_handler(
        str(args.output_dir),
        worker_name=f"{args.label}-npu{args.device_id}",
        analyse_flag=False,
        async_mode=False,
    )
    started_ns = time.time_ns()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
        schedule=schedule(wait=0, warmup=1, active=1, repeat=1),
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        experimental_config=experimental_config,
        on_trace_ready=handler,
    ) as profiler:
        output = None
        for cycle_name in ("h3_profiler_warmup", "h3_profiled_linear"):
            with torch.autograd.profiler.record_function(cycle_name):
                output = F.linear(x, weight)
            torch.npu.synchronize()
            profiler.step()
    finished_ns = time.time_ns()
    assert output is not None

    report = {
        "schema": "minimax-h3-linear-ir-profile/v1",
        "label": args.label,
        "shape": {"m": args.m, "k": args.k, "n": args.n},
        "dtype": "torch.float16",
        "device_id": args.device_id,
        "seed": args.seed,
        "input": tensor_contract(x, torch_npu),
        "weight": tensor_contract(weight, torch_npu),
        "output": tensor_contract(output, torch_npu),
        "capture_wall_ms": (finished_ns - started_ns) / 1_000_000.0,
        "environment": {
            "soc_version": str(torch.npu.get_soc_version()),
            "device_name": str(torch.npu.get_device_name(args.device_id)),
            "tune_bank_path": os.getenv("TUNE_BANK_PATH", ""),
            "op_bank_path": os.getenv("op_bank_path", ""),
            "ascend_cache_path": os.getenv("ASCEND_CACHE_PATH", ""),
        },
        "analysis_required": True,
    }
    metadata_path = args.output_dir / "capture.json"
    temporary = metadata_path.with_suffix(".json.part")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, metadata_path)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
