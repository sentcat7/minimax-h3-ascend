#!/usr/bin/env python3
"""Compare two TP8 MiniMax-H3 DiT forward snapshot directories exactly."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch


SCHEMA = "minimax-h3-dit-forward-snapshot/v1"


def _tensor_result(left: torch.Tensor, right: torch.Tensor) -> dict[str, Any]:
    shape_equal = tuple(left.shape) == tuple(right.shape)
    dtype_equal = left.dtype == right.dtype
    exact = bool(shape_equal and dtype_equal and torch.equal(left, right))
    result: dict[str, Any] = {
        "kind": "tensor",
        "shape_left": list(left.shape),
        "shape_right": list(right.shape),
        "dtype_left": str(left.dtype),
        "dtype_right": str(right.dtype),
        "contiguous_left": bool(left.is_contiguous()),
        "contiguous_right": bool(right.is_contiguous()),
        "finite_left": bool(torch.isfinite(left.float()).all()),
        "finite_right": bool(torch.isfinite(right.float()).all()),
        "exact": exact,
    }
    if shape_equal and left.numel() and right.numel():
        delta = left.float() - right.float()
        result["max_abs"] = float(delta.abs().max())
        result["mean_abs"] = float(delta.abs().mean())
    return result


def _compare(left: Any, right: Any, *, path: str, out: dict[str, Any]) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        result = _tensor_result(left, right)
        out[path] = result
        return bool(result["exact"])
    if type(left) is not type(right):
        out[path] = {
            "kind": "type_mismatch",
            "left": type(left).__name__,
            "right": type(right).__name__,
            "exact": False,
        }
        return False
    if isinstance(left, dict):
        exact = set(left) == set(right)
        if not exact:
            out[path] = {
                "kind": "key_mismatch",
                "left_only": sorted(set(left) - set(right)),
                "right_only": sorted(set(right) - set(left)),
                "exact": False,
            }
        for key in sorted(set(left) & set(right)):
            exact = _compare(
                left[key], right[key], path=f"{path}.{key}", out=out
            ) and exact
        return exact
    if isinstance(left, (tuple, list)):
        exact = len(left) == len(right)
        if not exact:
            out[path] = {
                "kind": "length_mismatch",
                "left": len(left),
                "right": len(right),
                "exact": False,
            }
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            exact = _compare(
                left_item,
                right_item,
                path=f"{path}[{index}]",
                out=out,
            ) and exact
        return exact
    exact = left == right
    if not exact:
        out[path] = {
            "kind": "value_mismatch",
            "left": repr(left),
            "right": repr(right),
            "exact": False,
        }
    return bool(exact)


def _load(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError(f"unexpected snapshot schema: {path}")
    return payload


def compare_directories(
    left_dir: Path,
    right_dir: Path,
    *,
    expected_world_size: int = 8,
) -> dict[str, Any]:
    left_files = {path.name.split(".rank-", 1)[-1]: path for path in left_dir.glob("*.dit-forward.pt")}
    right_files = {path.name.split(".rank-", 1)[-1]: path for path in right_dir.glob("*.dit-forward.pt")}
    ranks = sorted(set(left_files) | set(right_files))
    report: dict[str, Any] = {
        "schema": "minimax-h3-dit-forward-snapshot-compare/v1",
        "left_dir": str(left_dir),
        "right_dir": str(right_dir),
        "rank_files_left": len(left_files),
        "rank_files_right": len(right_files),
        "expected_world_size": expected_world_size,
        "ranks": {},
    }
    all_exact = bool(
        len(ranks) == expected_world_size
        and set(left_files) == set(right_files)
    )
    for rank_key in ranks:
        if rank_key not in left_files or rank_key not in right_files:
            report["ranks"][rank_key] = {"exact": False, "missing": True}
            all_exact = False
            continue
        left = _load(left_files[rank_key])
        right = _load(right_files[rank_key])
        details: dict[str, Any] = {}
        rank_exact = bool(
            left.get("world_size") == expected_world_size
            and right.get("world_size") == expected_world_size
        )
        if not rank_exact:
            details["expected_world_size"] = {
                "kind": "world_size_mismatch",
                "expected": expected_world_size,
                "left": left.get("world_size"),
                "right": right.get("world_size"),
                "exact": False,
            }
        for key in (
            "rank",
            "world_size",
            "step",
            "video_sigma",
            "audio_sigma",
            "forward_kwargs",
            "video_target_before",
            "audio_target_before",
            "raw_video_velocity",
            "raw_audio_velocity",
            "video_target_after",
            "audio_target_after",
        ):
            rank_exact = _compare(
                left.get(key), right.get(key), path=key, out=details
            ) and rank_exact
        report["ranks"][rank_key] = {
            "exact": rank_exact,
            "differences": details,
        }
        all_exact = all_exact and rank_exact
    report["exact"] = all_exact
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-world-size", type=int, default=8)
    args = parser.parse_args()
    if args.expected_world_size <= 0:
        parser.error("--expected-world-size must be positive")
    report = compare_directories(
        args.left,
        args.right,
        expected_world_size=args.expected_world_size,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
