"""Real-device smoke for the legacy d801 K1 packed adapter.

This mirrors the H3 token-refiner contract: one effective segment followed by
an optional padding suffix. It is intentionally not collected by pytest on a
CPU development host.
"""
from __future__ import annotations

import json
import os
import time

import torch
import torch_npu  # noqa: F401

from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_910_k1 import (
    Ascend910K1Impl,
)


def main() -> int:
    os.environ.setdefault("SGLANG_ASCEND_PROFILE", "legacy_910_d801")
    os.environ.setdefault("H3_910_SKIP_PADDING_SUFFIX", "1")
    torch.npu.set_device(0)

    effective_tokens = 4032
    total_tokens = 4096
    tensors = [
        torch.randn(total_tokens, 7, 128, device="npu", dtype=torch.float16)
        for _ in range(3)
    ]
    cu_seqlens = torch.tensor(
        [0, effective_tokens, total_tokens], device="npu", dtype=torch.int32
    )
    implementation = Ascend910K1Impl(
        7,
        128,
        False,
        128 ** -0.5,
        num_kv_heads=7,
    )

    torch.npu.synchronize()
    started = time.perf_counter()
    output = implementation.forward_varlen(
        tensors[0],
        tensors[1],
        tensors[2],
        cu_seqlens=cu_seqlens,
        max_seqlen=effective_tokens,
        cu_seqlens_host=(0, effective_tokens, total_tokens),
    )
    torch.npu.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    evidence = {
        "shape": list(output.shape),
        "dtype": str(output.dtype),
        "finite": bool(torch.isfinite(output[:effective_tokens]).all().item()),
        "padding_nonzero": int(torch.count_nonzero(output[effective_tokens:]).item()),
        "storage_offset": int(output.storage_offset()),
        "contiguous": bool(output.is_contiguous()),
        "elapsed_ms": elapsed_ms,
    }
    print(json.dumps(evidence, sort_keys=True))
    if not (
        evidence["shape"] == [total_tokens, 7, 128]
        and evidence["dtype"] == "torch.float16"
        and evidence["finite"]
        and evidence["padding_nonzero"] == 0
        and evidence["storage_offset"] == 0
        and evidence["contiguous"]
    ):
        raise RuntimeError(f"K1 packed NPU smoke failed: {evidence}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
