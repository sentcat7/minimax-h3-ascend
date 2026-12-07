"""Real legacy-d801 NPU smoke for the unfused VAE ViT SwiGLU path."""
from __future__ import annotations

import json
import os
import time

import torch
import torch_npu  # noqa: F401


def _run(hidden_states: torch.Tensor) -> torch.Tensor:
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.base_module import (
        _legacy910_vae_unfused_silu_and_mul,
    )

    return _legacy910_vae_unfused_silu_and_mul(hidden_states)


def main() -> int:
    if os.getenv("SGLANG_ASCEND_PROFILE") != "legacy_910_d801":
        raise RuntimeError("set SGLANG_ASCEND_PROFILE=legacy_910_d801")
    torch.npu.set_device(0)
    torch.manual_seed(20260821)

    inner_dim = 8192
    print("SMOKE_START small_tokens=65 inner_dim=8192", flush=True)
    small = torch.randn(1, 65, inner_dim * 2, dtype=torch.float16)
    small_npu = small.npu()
    started = time.perf_counter()
    small_actual = _run(small_npu)
    torch.npu.synchronize()
    small_seconds = time.perf_counter() - started
    gate, value = small.chunk(2, dim=-1)
    small_expected = torch.nn.functional.silu(gate) * value
    small_cpu = small_actual.cpu()
    difference = (small_cpu - small_expected).abs().float()
    print(
        "SMALL_DONE "
        f"seconds={small_seconds:.6f} "
        f"max_abs={difference.max().item():.6f} "
        f"mean_abs={difference.mean().item():.6f}",
        flush=True,
    )

    print("ACTUAL_START tokens=1029 inner_dim=8192", flush=True)
    actual_input = torch.randn(
        1, 1029, inner_dim * 2, device="npu", dtype=torch.float16
    )
    started = time.perf_counter()
    actual_output = _run(actual_input)
    torch.npu.synchronize()
    actual_seconds = time.perf_counter() - started
    print(f"ACTUAL_DONE seconds={actual_seconds:.6f}", flush=True)

    result = {
        "profile": os.environ["SGLANG_ASCEND_PROFILE"],
        "small_shape": list(small_actual.shape),
        "small_seconds": small_seconds,
        "small_max_abs": difference.max().item(),
        "small_mean_abs": difference.mean().item(),
        "actual_input_shape": list(actual_input.shape),
        "actual_output_shape": list(actual_output.shape),
        "actual_seconds": actual_seconds,
        "actual_finite": bool(torch.isfinite(actual_output).all().item()),
        "actual_contiguous": actual_output.is_contiguous(),
        "actual_storage_offset": actual_output.storage_offset(),
    }
    print(json.dumps(result, sort_keys=True))
    if result["small_max_abs"] > 0.01 or result["small_mean_abs"] > 0.001:
        raise RuntimeError(f"legacy d801 VAE SwiGLU parity failed: {result}")
    if not result["actual_finite"]:
        raise RuntimeError("legacy d801 VAE SwiGLU produced NaN/Inf")
    if not result["actual_contiguous"] or result["actual_storage_offset"] != 0:
        raise RuntimeError("legacy d801 VAE SwiGLU output contract failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
