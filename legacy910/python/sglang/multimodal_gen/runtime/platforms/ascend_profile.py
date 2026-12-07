"""Legacy Ascend 910 (PCI d801) hardware profile for MiniMax-H3."""
from __future__ import annotations

import os

import torch


_LEGACY_NAMES = {"legacy_910", "legacy_910_d801"}


def ascend_profile_name() -> str:
    return os.getenv("SGLANG_ASCEND_PROFILE", "").strip().lower()


def legacy_910_enabled() -> bool:
    return ascend_profile_name() in _LEGACY_NAMES


def h3_runtime_dtype_name() -> str:
    return "fp16" if legacy_910_enabled() else "bf16"


def h3_runtime_dtype() -> torch.dtype:
    return torch.float16 if legacy_910_enabled() else torch.bfloat16


def log_startup_banner() -> str:
    lines = [
        f"Ascend profile               : {ascend_profile_name() or 'unset'}",
        "Expected PCI family          : d801",
        f"H3 runtime dtype             : {h3_runtime_dtype_name()}",
        "A2/A3 fused varlen attention : disabled"
        if legacy_910_enabled()
        else "A2/A3 fused varlen attention : allowed",
        "Ring attention               : disabled"
        if legacy_910_enabled()
        else "Ring attention               : default",
    ]
    return "\n".join(lines)


def legacy910_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    output_dtype = x.dtype
    x32 = x.float()
    inv_rms = torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + eps)
    return (x32 * inv_rms * weight.float()).to(output_dtype)
