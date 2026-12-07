#!/usr/bin/env python3
"""Audit captured real K1 output against full-KV CPU FP32 attention.

This measures local attention error, not final media quality. No NPU or model
reload is required. Small query batches bound the CPU score workspace.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


def recurrence_ablation(path: Path) -> dict:
    """Rounded CPU model of the r3 Bc=256 recurrence, not a bit-exact emulator.

    Keep tile logits/probabilities/PV in FP16 in both cases. Change only the
    running normalization and output arithmetic to isolate its error budget.
    """
    a = torch.load(path, map_location="cpu", weights_only=True)
    pick = torch.arange(0, len(a["indices"]), 4)
    q = a["query"][pick].float().permute(1, 0, 2)
    k = a["key"].float().permute(1, 0, 2)
    v = a["value"].float().permute(1, 0, 2)
    actual = a["actual"][pick].float().permute(1, 0, 2)
    reference = ((q @ k.transpose(-1, -2)) * a["scale"]).softmax(-1) @ v

    def half_round(x):
        return x.half().float()

    q = half_round(q * math.sqrt(a["scale"]))
    k = half_round(k * math.sqrt(a["scale"]))
    states = {"fp16_recurrence": None, "fp32_recurrence": None}
    for start in range(0, k.shape[1], 256):
        scores = half_round(q @ k[:, start:start + 256].transpose(-1, -2))
        tile_max = scores.max(-1, keepdim=True).values
        probabilities = half_round(torch.exp(half_round(scores - tile_max)))
        tile_sum = half_round(probabilities.sum(-1, keepdim=True))
        pv = half_round(probabilities @ v[:, start:start + 256])
        for name, state in states.items():
            rnd = half_round if name == "fp16_recurrence" else lambda x: x
            if state is None:
                states[name] = (tile_max, tile_sum, rnd(pv * rnd(tile_sum.reciprocal())))
                continue
            old_max, old_sum, old_output = state
            new_max = torch.maximum(old_max, tile_max)
            alpha = rnd(torch.exp(rnd(old_max - new_max)))
            beta = rnd(torch.exp(rnd(tile_max - new_max)))
            new_sum = rnd(rnd(alpha * old_sum) + rnd(beta * tile_sum))
            reciprocal = rnd(new_sum.reciprocal())
            old_scale = rnd(rnd(old_sum * alpha) * reciprocal)
            tile_scale = rnd(beta * reciprocal)
            output = rnd(rnd(old_output * old_scale) + rnd(pv * tile_scale))
            states[name] = (new_max, new_sum, output)
    rms = reference.square().mean().sqrt().clamp_min(1e-30)
    outputs = {"actual": actual, **{name: state[2] for name, state in states.items()}}
    return {
        "note": "CPU rounded-operation simulation; not a bit-exact NPU emulator or quality verdict",
        "query_count": len(pick), "kv_tile": 256,
        "variants": {name: {
            "relative_rmse_vs_fp32": ((value - reference).square().mean().sqrt() / rms).item(),
            "relative_rmse_vs_actual": ((value - actual).square().mean().sqrt() / rms).item(),
        } for name, value in outputs.items()},
    }


def audit(path: Path, batch_size: int = 8) -> dict:
    a = torch.load(path, map_location="cpu", weights_only=True)
    if a["schema"] != "minimax-h3-real-k1-capture/v1":
        raise ValueError("unsupported capture schema")
    q, k, v, actual = (a[name].float() for name in ("query", "key", "value", "actual"))
    if (q.shape != actual.shape or k.shape != v.shape or q.shape[1:] != k.shape[1:]
            or len(a["indices"]) != q.shape[0] or batch_size <= 0):
        raise ValueError("invalid capture dimensions or batch size")
    refs = []
    with torch.inference_mode():
        for start in range(0, q.shape[0], batch_size):
            scores = torch.matmul(q[start:start + batch_size].permute(1, 0, 2),
                                  k.permute(1, 2, 0)) * a["scale"]
            refs.append(torch.matmul(scores.softmax(-1), v.permute(1, 0, 2)).permute(1, 0, 2))
    reference = torch.cat(refs)
    delta = actual - reference
    rms = reference.square().mean().sqrt()
    cosine = torch.nn.functional.cosine_similarity(actual.reshape(1, -1), reference.reshape(1, -1)).item()
    # Casting-only error separates FP16 output rounding from kernel accumulation.
    rounding = reference.half().float() - reference
    return {
        "schema": "minimax-h3-real-k1-fp32-audit/v1",
        "capture": str(path), "prefix": a["prefix"], "ordinal": a["ordinal"],
        "tokens": k.shape[0], "query_count": q.shape[0], "bounds": a["bounds"],
        "finite": bool(torch.isfinite(actual).all() and torch.isfinite(reference).all()),
        "max_abs": delta.abs().max().item(), "mean_abs": delta.abs().mean().item(),
        "rmse": delta.square().mean().sqrt().item(), "reference_rms": rms.item(),
        "relative_rmse": (delta.square().mean().sqrt() / rms.clamp_min(1e-30)).item(),
        "cosine": cosine, "output_rounding_rmse": rounding.square().mean().sqrt().item(),
        "rows": [{"index": index, "max_abs": d.abs().max().item(),
                  "rmse": d.square().mean().sqrt().item()}
                 for index, d in zip(a["indices"], delta)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--recurrence-ablation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    result = audit(args.capture)
    if args.recurrence_ablation:
        result["recurrence_ablation"] = recurrence_ablation(args.capture)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
