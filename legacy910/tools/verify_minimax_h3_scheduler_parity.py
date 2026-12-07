#!/usr/bin/env python3
"""Verify the MiniMax-H3 50-step rectified-flow schedule contract.

This is intentionally CPU-only.  It compares the production float32 schedule
against an independent high-precision Decimal implementation, validates the
video/audio timestep and sigma-ratio plans, and checks the in-place Euler
identity used by the d801 denoise loop.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
TIME_REQUEST_PATH = (
    REPO_ROOT
    / "vendor/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
    "model_specific_stages/minimax_h3/time_request.py"
)


def _load_time_request_module():
    spec = importlib.util.spec_from_file_location(
        "minimax_h3_time_request_parity", TIME_REQUEST_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {TIME_REQUEST_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_sigmas(*, num_steps: int, shift_scale: float) -> list[float]:
    """Independent high-precision form of s*q/(1+(s-1)*q)."""
    if num_steps <= 0 or shift_scale <= 0:
        raise ValueError("num_steps and shift_scale must be positive")
    getcontext().prec = 50
    steps = Decimal(num_steps)
    shift = Decimal(str(shift_scale))
    one = Decimal(1)
    result: list[float] = []
    for index in range(num_steps + 1):
        base = Decimal(num_steps - index) / steps
        shifted = shift * base / (one + (shift - one) * base)
        result.append(float(shifted))
    return result


def _max_abs(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return math.inf
    return max((abs(a - b) for a, b in zip(left, right)), default=0.0)


def _schedule_report(
    *, name: str, actual: list[float], expected: list[float], tolerance: float
) -> dict[str, Any]:
    max_abs = _max_abs(actual, expected)
    timesteps = [1.0 - sigma for sigma in actual[:-1]]
    ratios = [next_sigma / sigma for sigma, next_sigma in zip(actual, actual[1:])]
    monotonic = all(left > right for left, right in zip(actual, actual[1:]))
    return {
        "name": name,
        "entries": len(actual),
        "forward_count": len(actual) - 1,
        "first_sigma": actual[0],
        "last_sigma": actual[-1],
        "monotonic": monotonic,
        "max_abs_vs_decimal_reference": max_abs,
        "tolerance": tolerance,
        "timesteps": timesteps,
        "sigma_ratios": ratios,
        "sigmas": actual,
        "passed": bool(
            len(actual) == len(expected)
            and actual[0] == 1.0
            and actual[-1] == 0.0
            and monotonic
            and max_abs <= tolerance
        ),
    }


def _euler_identity_report(sigmas: list[float]) -> dict[str, Any]:
    # Scalar values make the algebra easy to audit while exercising every
    # schedule edge, including the final transition to zero.
    state0 = 0.3125
    velocity = -0.1875
    max_abs = 0.0
    for sigma_curr, sigma_next in zip(sigmas, sigmas[1:]):
        ratio = sigma_next / sigma_curr
        denoised = state0 + sigma_curr * velocity
        production_form = ratio * state0 + (1.0 - ratio) * denoised
        direct_euler = state0 + (sigma_curr - sigma_next) * velocity
        max_abs = max(max_abs, abs(production_form - direct_euler))
    return {
        "max_abs": max_abs,
        "tolerance": 1e-12,
        "passed": max_abs <= 1e-12,
    }


def verify(*, num_steps: int = 50, video_shift: float = 12.0, audio_shift: float = 3.0) -> dict[str, Any]:
    module = _load_time_request_module()
    tolerance = 2e-7
    actual_video = module.minimax_h3_time_shift_sigmas(
        num_steps=num_steps, shift_scale=video_shift
    )
    actual_audio = module.minimax_h3_time_shift_sigmas(
        num_steps=num_steps, shift_scale=audio_shift
    )
    expected_video = reference_sigmas(
        num_steps=num_steps, shift_scale=video_shift
    )
    expected_audio = reference_sigmas(
        num_steps=num_steps, shift_scale=audio_shift
    )
    video = _schedule_report(
        name="video", actual=actual_video, expected=expected_video, tolerance=tolerance
    )
    audio = _schedule_report(
        name="audio", actual=actual_audio, expected=expected_audio, tolerance=tolerance
    )
    euler_video = _euler_identity_report(actual_video)
    euler_audio = _euler_identity_report(actual_audio)
    passed = bool(
        video["passed"]
        and audio["passed"]
        and euler_video["passed"]
        and euler_audio["passed"]
        and video["forward_count"] == num_steps
        and audio["forward_count"] == num_steps
        and video["sigmas"] != audio["sigmas"]
    )
    return {
        "schema": "minimax-h3-scheduler-parity/v1",
        "requested_num_inference_steps": num_steps,
        "expected_model_forward_count": num_steps,
        "video_shift": video_shift,
        "audio_shift": audio_shift,
        "video": video,
        "audio": audio,
        "euler_identity": {"video": euler_video, "audio": euler_audio},
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-steps", type=int, default=50)
    parser.add_argument("--video-shift", type=float, default=12.0)
    parser.add_argument("--audio-shift", type=float, default=3.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = verify(
        num_steps=args.num_steps,
        video_shift=args.video_shift,
        audio_shift=args.audio_shift,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
