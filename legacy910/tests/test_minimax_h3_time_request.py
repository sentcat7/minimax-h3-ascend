from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


MODULE_PATH = (
    Path(__file__).parents[2]
    / "vendor/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
    "model_specific_stages/minimax_h3/time_request.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("minimax_h3_time_request", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("num_steps", [1, 2, 5, 20, 50])
def test_sigma_schedule_runs_exact_requested_forward_count(num_steps: int) -> None:
    module = _load_module()
    sigmas = module.minimax_h3_time_shift_sigmas(
        num_steps=num_steps,
        shift_scale=3.0,
    )

    assert len(sigmas) == num_steps + 1
    assert sigmas[0] == pytest.approx(1.0)
    assert sigmas[-1] == pytest.approx(0.0)
    assert all(left > right for left, right in zip(sigmas, sigmas[1:]))


def test_video_and_audio_shift_schedules_are_distinct() -> None:
    module = _load_module()
    video = module.minimax_h3_time_shift_sigmas(num_steps=5, shift_scale=12.0)
    audio = module.minimax_h3_time_shift_sigmas(num_steps=5, shift_scale=3.0)

    assert video[1:-1] != audio[1:-1]
