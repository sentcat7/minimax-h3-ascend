# SPDX-License-Identifier: Apache-2.0
"""Self-contained regressions for the legacy H3 audio telemetry contract."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / (
    "vendor/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/"
    "model_specific_stages/minimax_h3/denoise_loop.py"
)
DIT_MODULE_PATH = ROOT / (
    "vendor/sglang/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
)


def _install_stub(name: str, **attributes) -> None:
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    sys.modules[name] = module


def _load_module():
    _install_stub(
        "sglang.multimodal_gen.configs.models.dits.minimax_h3",
        MINIMAX_H3_ADALN_MODALITY_NUM=4,
    )
    _install_stub(
        "sglang.multimodal_gen.runtime.distributed.parallel_state",
        get_ring_ctx=lambda: (1, 0),
        get_ulysses_ctx=lambda: (1, 0),
    )
    _install_stub(
        "sglang.multimodal_gen.runtime.distributed.rank_work_tracker",
        get_rank_work_tracker=lambda: None,
    )
    spec = importlib.util.spec_from_file_location("h3_denoise_loop_contract", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_update_mask_must_be_reference_prefix_then_target_suffix():
    module = _load_module()
    module._require_reference_prefix(
        torch.tensor([False, False, True, True]), name="audio_update_mask"
    )
    with pytest.raises(ValueError, match="reference prefix and target suffix"):
        module._require_reference_prefix(
            torch.tensor([False, True, False, True]), name="audio_update_mask"
        )


def test_audio_telemetry_reads_velocity_before_scheduler_reuses_it(monkeypatch):
    module = _load_module()
    captured = {}

    class Tracker:
        def host_timed(self, _name):
            return nullcontext()

        def diagnostic(self, name, payload):
            captured[name] = payload

    class Positive:
        video_target_start = 0
        audio_target_start = 0
        video_target_slice = slice(0, None)
        audio_target_slice = slice(0, None)
        img_pos = torch.arange(2)
        audio_pos = torch.arange(3)
        cond_row_idx = torch.empty(0, dtype=torch.long)
        audio_ref_row_idx = torch.empty(0, dtype=torch.long)

        def prepare_timestep_plan(self, *, video_timesteps, audio_timesteps, **_kwargs):
            assert len(video_timesteps) == len(audio_timesteps)
            return [(torch.tensor([0.0]), None, None) for _ in video_timesteps]

        def forward_kwargs(self, **_kwargs):
            return {}

    class Model:
        def prepare_adaln_plans(self, _plans):
            return None

    monkeypatch.setenv("H3_AUDIO_DENOISE_TELEMETRY", "1")
    monkeypatch.setattr(module, "get_rank_work_tracker", lambda: Tracker())
    initial_video = torch.ones(2, 96)
    initial_audio = torch.ones(3, 32)

    _, final_audio = module.minimax_h3_denoise_loop(
        model=Model(),
        model_forward=lambda _model, _kwargs, _step: (
            torch.zeros_like(initial_video),
            torch.full_like(initial_audio, 2.0),
        ),
        positive=Positive(),
        initial_video_rows=initial_video,
        initial_audio_rows=initial_audio,
        keyframe_cond_rows=None,
        sigmas_video=[1.0, 0.0],
        sigmas_audio=[1.0, 0.0],
        device=torch.device("cpu"),
    )

    assert captured["audio_denoise"]["steps"][0]["audio_velocity"]["rms"] == 2.0
    torch.testing.assert_close(final_audio, torch.full_like(final_audio, 3.0))


def test_audio_dit_parity_stats_avoid_legacy_fp32_reduce_max():
    source = DIT_MODULE_PATH.read_text(encoding="utf-8")
    start = source.index("def _audio_parity_tensor_stats")
    stop = source.index("\n\ndef _required_kwarg", start)
    helper = source[start:stop]

    assert ".amax(" not in helper
    assert ".max(" not in helper
    assert '.to(device="cpu").contiguous()' in helper
    assert "value.square().mean().sqrt()" in helper
    assert '"sha256": hashlib.sha256(' in helper


def test_audio_dit_parity_includes_bounded_video_modality_comparison():
    source = DIT_MODULE_PATH.read_text(encoding="utf-8")

    assert '"video_patch_proj"' in source
    assert '"video_blocks"' in source
    assert '"final_norm_audio"' in source
    assert '"final_norm_video"' in source
    assert '"final_adaln_shift_audio"' in source
    assert '"final_adaln_shift_video"' in source
    assert '"final_adaln_scale_audio"' in source
    assert '"final_adaln_scale_video"' in source
    assert '"final_norm_modulated_video"' in source


def test_legacy910_fp32_residual_is_opt_in_and_keeps_compute_branches_reduced():
    source = DIT_MODULE_PATH.read_text(encoding="utf-8")
    assert 'os.getenv("H3_910_FP32_RESIDUAL", "0") == "1"' in source
    assert "residual_dtype = (" in source
    assert "residual = x.to(dtype=residual_dtype, copy=False)" in source
    assert "h, shift_msa, scale_msa, combined_indices, dtype=_BF16_DTYPE" in source
    assert "h, shift_mlp, scale_mlp, combined_indices, dtype=_BF16_DTYPE" in source
    assert source.count("dtype=residual_dtype,") == 3
    assert '"tp_full_video_velocity"' in source
    assert "comparison_rows = min(" in source
    assert "dtype=torch.int32" in source
    assert "audio_logits[:64]" in source
