"""Legacy Ascend 910 eager fallback for Ulysses QKV destination-major packing."""
from __future__ import annotations

import torch


def pack_qkv_destination_major(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    world_size: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if q.dim() != 3 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, and v must have the same [rows, heads, dim] shape")
    if q.device != k.device or q.device != v.device or q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k, and v must have the same device and dtype")
    if world_size < 1 or q.shape[1] % world_size:
        raise ValueError("world_size must be positive and divide global heads")
    rows, global_heads, head_size = q.shape
    local_heads = global_heads // world_size
    expected = (world_size, rows, local_heads, 3 * head_size)
    if out is not None:
        if out.shape != expected or out.device != q.device or out.dtype != q.dtype:
            raise ValueError("out has unexpected shape, device, or dtype")
        result = out
    else:
        result = torch.empty(expected, dtype=q.dtype, device=q.device)
    # [rows, world, local_heads, D] -> [world, rows, local_heads, D]
    q_parts = q.reshape(rows, world_size, local_heads, head_size).permute(1, 0, 2, 3)
    k_parts = k.reshape(rows, world_size, local_heads, head_size).permute(1, 0, 2, 3)
    v_parts = v.reshape(rows, world_size, local_heads, head_size).permute(1, 0, 2, 3)
    result.copy_(torch.cat((q_parts, k_parts, v_parts), dim=-1))
    return result


__all__ = ["pack_qkv_destination_major"]
