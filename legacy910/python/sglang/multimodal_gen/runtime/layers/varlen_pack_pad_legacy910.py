"""Legacy Ascend 910 FP16 fallback for packed varlen QKV layout.

This keeps the public Triton module name so existing H3 call sites resolve it,
but uses ATen gather/scatter. It is intentionally a correctness baseline.
"""
from __future__ import annotations

import torch


def fused_pack_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError("Q/K/V must share shape")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("Q/K/V must share dtype")
    if q.dim() != 4:
        raise ValueError("Q/K/V must be [B, S, H, D]")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("indices must be int32 or int64")
    rows = q.shape[0] * q.shape[1]
    flat_indices = indices.long()
    if flat_indices.numel() and (flat_indices.min() < 0 or flat_indices.max() >= rows):
        raise ValueError("indices outside [0, B*S)")
    q_flat = q.reshape(rows, *q.shape[2:])
    k_flat = k.reshape(rows, *k.shape[2:])
    v_flat = v.reshape(rows, *v.shape[2:])
    return q_flat.index_select(0, flat_indices), k_flat.index_select(0, flat_indices), v_flat.index_select(0, flat_indices)


def fused_scatter_to_padded(
    out_unpad: torch.Tensor,
    inv_indices: torch.Tensor,
    batch_size: int,
    seqlen: int,
) -> torch.Tensor:
    if out_unpad.dim() != 3:
        raise ValueError("out_unpad must be [total_valid, H, D]")
    if inv_indices.shape != (batch_size * seqlen,):
        raise ValueError("inv_indices must be [B*S]")
    if inv_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("inv_indices must be int32 or int64")
    output = out_unpad.new_zeros((batch_size * seqlen, *out_unpad.shape[1:]))
    valid_rows = inv_indices >= 0
    if valid_rows.any():
        source = inv_indices[valid_rows].long()
        if source.max() >= out_unpad.shape[0]:
            raise ValueError("inv_indices references unavailable packed row")
        output[valid_rows] = out_unpad.index_select(0, source)
    return output.view(batch_size, seqlen, *out_unpad.shape[1:])


def build_inv_indices(indices: torch.Tensor, total_rows: int) -> torch.Tensor:
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("indices must be int32 or int64")
    inv = torch.full((total_rows,), -1, dtype=torch.int32, device=indices.device)
    if indices.numel():
        indices64 = indices.long()
        if indices64.min() < 0 or indices64.max() >= total_rows:
            raise ValueError("indices outside [0, total_rows)")
        inv[indices64] = torch.arange(indices.numel(), dtype=torch.int32, device=indices.device)
    return inv
