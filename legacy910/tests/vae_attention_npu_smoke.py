"""Real-device smoke for legacy d801 MiniMax-H3 VAE tile attention."""
from __future__ import annotations

import json
import os
import time

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.attention import (
    _legacy910_vae_math_attention,
)


def _cpu_reference(query, key, value):
    return F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        dropout_p=0.0,
    ).transpose(1, 2)


def main() -> int:
    os.environ.setdefault("SGLANG_ASCEND_PROFILE", "legacy_910_d801")
    torch.manual_seed(1101)
    torch.npu.set_device(0)

    cpu_tensors = [
        torch.randn(1, 65, 32, 64, dtype=torch.float16) for _ in range(3)
    ]
    reference = _cpu_reference(*cpu_tensors)
    npu_tensors = [tensor.npu() for tensor in cpu_tensors]
    actual = _legacy910_vae_math_attention(*npu_tensors).cpu()
    difference = (actual.float() - reference.float()).abs()

    full_tensors = [
        torch.randn(1, 1029, 32, 64, device="npu", dtype=torch.float16)
        for _ in range(3)
    ]
    torch.npu.synchronize()
    started = time.perf_counter()
    full_output = _legacy910_vae_math_attention(*full_tensors)
    torch.npu.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    evidence = {
        "small_max_abs": float(difference.max().item()),
        "small_mean_abs": float(difference.mean().item()),
        "full_shape": list(full_output.shape),
        "full_finite": bool(torch.isfinite(full_output).all().item()),
        "full_contiguous": bool(full_output.is_contiguous()),
        "full_storage_offset": int(full_output.storage_offset()),
        "elapsed_ms": elapsed_ms,
    }
    print(json.dumps(evidence, sort_keys=True))
    if not (
        evidence["small_max_abs"] <= 0.02
        and evidence["small_mean_abs"] <= 0.002
        and evidence["full_shape"] == [1, 1029, 32, 64]
        and evidence["full_finite"]
        and evidence["full_contiguous"]
        and evidence["full_storage_offset"] == 0
    ):
        raise RuntimeError(f"legacy d801 VAE attention smoke failed: {evidence}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
