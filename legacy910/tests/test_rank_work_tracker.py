"""Pure-logic tests for request-scoped all-rank evidence validation."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch


LEGACY_PYTHON = Path(__file__).parents[1] / "python"
VENDOR_TRACKER = (
    Path(__file__).parents[2]
    / "vendor"
    / "sglang"
    / "python"
    / "sglang"
    / "multimodal_gen"
    / "runtime"
    / "distributed"
    / "rank_work_tracker.py"
)
LEGACY_TRACKER = (
    LEGACY_PYTHON
    / "sglang"
    / "multimodal_gen"
    / "runtime"
    / "distributed"
    / "rank_work_tracker.py"
)
sys.path.insert(0, str(LEGACY_PYTHON))

from sglang.multimodal_gen.runtime.distributed.rank_work_tracker import (  # noqa: E402
    RankWorkTracker,
    classify_rank_evidence,
    summarize_rank_timings,
)


def test_vendor_tracker_mirrors_legacy_overlay() -> None:
    assert VENDOR_TRACKER.read_text(encoding="utf-8") == LEGACY_TRACKER.read_text(
        encoding="utf-8"
    )


def _rows(
    *,
    text_layers: int = 50,
    text_cache_calls: int = 0,
    text_cache_all_hits: int = 0,
    packed_calls: int = 27,
    attention_tokens: int = 448,
) -> list[list[int]]:
    return [
        [
            text_layers,
            text_cache_calls,
            text_cache_all_hits,
            2450,
            packed_calls,
            attention_tokens,
            4096,
            4096,
            7,
            524288,
        ]
        for _ in range(8)
    ]


def test_all_ranks_packed_attention_is_accepted() -> None:
    attention_path, failed = classify_rank_evidence(_rows())

    assert attention_path == "packed"
    assert failed == {}


def test_all_ranks_non_packed_attention_is_accepted() -> None:
    attention_path, failed = classify_rank_evidence(
        _rows(packed_calls=0, attention_tokens=0)
    )

    assert attention_path == "non_packed"
    assert failed == {}


@pytest.mark.parametrize("field_index", (4, 5))
def test_partial_rank_attention_evidence_is_rejected(field_index: int) -> None:
    rows = _rows()
    rows[-1][field_index] = 0

    attention_path, failed = classify_rank_evidence(rows)

    assert attention_path == "inconsistent"
    assert failed["packed_attention_calls"] == (
        [27] * 7 + [0] if field_index == 4 else [27] * 8
    )
    assert failed["attention_tokens"] == (
        [448] * 7 + [0] if field_index == 5 else [448] * 8
    )


@pytest.mark.parametrize("field_index", (0, 3, 6, 7, 8, 9))
def test_any_inactive_core_rank_is_rejected(field_index: int) -> None:
    rows = _rows(packed_calls=0, attention_tokens=0)
    rows[3][field_index] = 0

    attention_path, failed = classify_rank_evidence(rows)

    assert attention_path == "non_packed"
    assert len(failed) == 1
    assert 0 in next(iter(failed.values()))


def test_all_rank_exact_text_cache_hit_can_replace_text_layer_calls() -> None:
    attention_path, failed = classify_rank_evidence(
        _rows(text_layers=0, text_cache_calls=2, text_cache_all_hits=1)
    )

    assert attention_path == "packed"
    assert failed == {}


@pytest.mark.parametrize("mode", ("no_calls", "one_rank_miss", "call_mismatch"))
def test_text_cache_exemption_fails_closed(mode: str) -> None:
    rows = _rows(text_layers=0, text_cache_calls=2, text_cache_all_hits=1)
    if mode == "no_calls":
        for row in rows:
            row[1] = 0
            row[2] = 0
    elif mode == "one_rank_miss":
        rows[-1][2] = 0
    else:
        rows[-1][1] = 1

    _, failed = classify_rank_evidence(rows)

    assert failed["text_encoder_layer_calls"] == [0] * 8


def test_mixed_text_layer_counts_are_not_hidden_by_cache_evidence() -> None:
    rows = _rows(text_layers=0, text_cache_calls=2, text_cache_all_hits=1)
    rows[-1][0] = 50

    _, failed = classify_rank_evidence(rows)

    assert failed["text_encoder_layer_calls"] == [0] * 7 + [50]


def test_text_cache_request_state_is_scoped_and_miss_is_sticky(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("H3_REQUIRE_ALL_RANKS_ACTIVE", "1")
    tracker = RankWorkTracker()

    tracker.text_presentation_cache_result(True)
    assert tracker.counters.text_presentation_cache_calls == 0

    tracker.begin_request("text-cache-state")
    tracker.text_presentation_cache_result(True)
    tracker.text_presentation_cache_result(True)
    assert tracker.counters.text_presentation_cache_calls == 2
    assert tracker.counters.text_presentation_cache_all_hits == 1

    tracker.text_presentation_cache_result(False)
    tracker.text_presentation_cache_result(True)
    assert tracker.counters.text_presentation_cache_calls == 4
    assert tracker.counters.text_presentation_cache_all_hits == 0


def test_keyframe_cache_evidence_tracks_consensus_and_encoder_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("H3_REQUIRE_ALL_RANKS_ACTIVE", "1")
    tracker = RankWorkTracker()

    tracker.keyframe_rows_cache_result(False, encoder_called=True)
    assert "h3.keyframe_rows_cache_evidence" not in tracker.counters.diagnostics

    tracker.begin_request("keyframe-cache-state")
    tracker.keyframe_rows_cache_result(True, encoder_called=False)
    tracker.keyframe_rows_cache_result(False, encoder_called=True)
    tracker.keyframe_rows_cache_result(True, encoder_called=False)

    assert tracker.counters.diagnostics["h3.keyframe_rows_cache_evidence"] == {
        "calls": 3,
        "all_hits": 0,
        "encoder_calls": 1,
    }


def test_device_timings_resolve_with_one_request_end_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeEvent:
        def record(self) -> None:
            pass

        def elapsed_time(self, end: "FakeEvent") -> float:
            assert isinstance(end, FakeEvent)
            return 12.5

    class FakeDeviceModule:
        def __init__(self) -> None:
            self.sync_calls = 0

        def Event(self, *, enable_timing: bool) -> FakeEvent:
            assert enable_timing
            return FakeEvent()

        def synchronize(self) -> None:
            self.sync_calls += 1

    device_module = FakeDeviceModule()
    monkeypatch.setenv("H3_REQUIRE_ALL_RANKS_ACTIVE", "1")
    monkeypatch.setenv("H3_DIT_BLOCK_PROFILE", "1")
    monkeypatch.setattr("torch.get_device_module", lambda: device_module)

    tracker = RankWorkTracker()
    tracker.begin_request("timing-test")
    with tracker.timed("dit.qkv_proj"):
        pass
    with tracker.timed("dit.qkv_proj"):
        pass

    assert device_module.sync_calls == 0
    tracker._resolve_device_timings()

    assert device_module.sync_calls == 1
    assert tracker.counters.timing_calls == {"dit.qkv_proj": 2}
    assert tracker.counters.timing_ms == {"dit.qkv_proj": 25.0}


def test_profile_key_only_selects_representative_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("H3_DIT_BLOCK_PROFILE", "1")
    tracker = RankWorkTracker()

    assert tracker.profile_key("blocks.0.attn", "qkv_proj") == (
        "blocks.0.attn.qkv_proj"
    )
    assert tracker.profile_key("blocks.24.mlp", "fc1") == "blocks.24.mlp.fc1"
    assert tracker.profile_key("blocks.49", "block_total") == (
        "blocks.49.block_total"
    )
    assert tracker.profile_key("token_refiner.blocks.1.attn", "attention_core") == (
        "token_refiner.blocks.1.attn.attention_core"
    )
    assert tracker.profile_key("blocks.1.attn", "qkv_proj") is None


def test_profile_prefixes_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("H3_DIT_BLOCK_PROFILE", "1")
    monkeypatch.setenv("H3_DIT_PROFILE_PREFIXES", "blocks.7, blocks.13")
    tracker = RankWorkTracker()

    assert tracker.profile_key("blocks.7.attn", "attention_core") is not None
    assert tracker.profile_key("blocks.0.attn", "attention_core") is None


def test_profile_step_filter_selects_only_requested_denoising_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("H3_REQUIRE_ALL_RANKS_ACTIVE", "1")
    monkeypatch.setenv("H3_DIT_BLOCK_PROFILE", "1")
    monkeypatch.setenv("H3_DIT_PROFILE_STEP", "1")
    tracker = RankWorkTracker()
    tracker.begin_request("step-filter")

    assert tracker.profile_key("blocks.24.mlp", "fc1") is None
    with tracker.step_context(0):
        assert tracker.profile_key("blocks.24.mlp", "fc1") is None
        assert tracker.step_key("dit.final_layer") is None
    with tracker.step_context(1):
        assert tracker.profile_key("blocks.24.mlp", "fc1") == (
            "blocks.24.mlp.fc1"
        )
        assert tracker.step_key("dit.final_layer") == "dit.final_layer.step1"


@pytest.mark.parametrize("configured", ("-1", "1.0", "step1", "  "))
def test_profile_step_filter_is_fail_closed_but_allows_empty(
    monkeypatch: pytest.MonkeyPatch, configured: str
) -> None:
    monkeypatch.setenv("H3_DIT_PROFILE_STEP", configured)
    if configured.strip():
        with pytest.raises(RuntimeError, match="non-negative integer"):
            RankWorkTracker.timing_step_filter()
    else:
        assert RankWorkTracker.timing_step_filter() is None


def test_rank_timing_summary_reports_slowest_value_and_rank() -> None:
    keys = ("blocks.24.mlp.activation", "blocks.49.mlp.activation")
    rows = [
        [4.0, 5.0],
        [4.5, 4.75],
        [3.5, 6.25],
    ]

    maximum_ms, maximum_rank = summarize_rank_timings(keys, rows)

    assert maximum_ms == {
        "blocks.24.mlp.activation": 4.5,
        "blocks.49.mlp.activation": 6.25,
    }
    assert maximum_rank == {
        "blocks.24.mlp.activation": 1,
        "blocks.49.mlp.activation": 2,
    }
    with pytest.raises(ValueError, match="timing key schema"):
        summarize_rank_timings(keys, [[1.0]])


def test_timing_rank_max_gather_uses_identical_keys_and_rank_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def fake_all_gather(outputs: list[torch.Tensor], local: torch.Tensor) -> None:
        nonlocal calls
        if calls == 0:
            for output in outputs:
                output.copy_(local)
        else:
            for output, values in zip(
                outputs,
                ([3.5, 8.0], [4.75, 7.5], [4.0, 9.25]),
                strict=True,
            ):
                output.copy_(torch.tensor(values, dtype=local.dtype))
        calls += 1

    monkeypatch.setattr("torch.distributed.all_gather", fake_all_gather)
    tracker = RankWorkTracker()

    maximum_ms, maximum_rank = tracker._gather_timing_rank_max(
        {"b": 0.0, "a": 0.0},
        world_size=3,
        label="device",
    )

    assert calls == 2
    assert maximum_ms == {"a": 4.75, "b": 9.25}
    assert maximum_rank == {"a": 1, "b": 2}


def test_host_timings_are_separate_and_request_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("H3_REQUIRE_ALL_RANKS_ACTIVE", "1")
    monkeypatch.setenv("H3_DIT_BLOCK_PROFILE", "1")
    times = iter((10.0, 10.125))
    monkeypatch.setattr("time.perf_counter", lambda: next(times))
    tracker = RankWorkTracker()

    with tracker.host_timed("ignored"):
        pass
    assert tracker.counters.host_timing_ms == {}

    tracker.begin_request("host-timing-test")
    with tracker.host_timed("dit.embed_total"):
        pass

    assert tracker.counters.host_timing_calls == {"dit.embed_total": 1}
    assert tracker.counters.host_timing_ms == {"dit.embed_total": 125.0}


def test_step_context_is_opt_in_request_scoped_and_restored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("H3_REQUIRE_ALL_RANKS_ACTIVE", "1")
    tracker = RankWorkTracker()
    tracker.begin_request("step-context-test")

    with tracker.step_context(0):
        assert tracker.step_key("dit.embed_total") is None

    monkeypatch.setenv("H3_DIT_BLOCK_PROFILE", "1")
    with tracker.step_context(0):
        assert tracker.step_key("dit.embed_total") == "dit.embed_total.step0"
        with tracker.step_context(1):
            assert tracker.step_key("dit.embed_total") == "dit.embed_total.step1"
        assert tracker.step_key("dit.embed_total") == "dit.embed_total.step0"

    assert tracker.step_key("dit.embed_total") is None


def test_step_timing_records_step_key_without_replacing_aggregate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("H3_REQUIRE_ALL_RANKS_ACTIVE", "1")
    monkeypatch.setenv("H3_DIT_BLOCK_PROFILE", "1")
    times = iter((20.0, 20.0, 20.0, 20.0, 20.050, 20.050, 20.050, 20.050))
    monkeypatch.setattr("time.perf_counter", lambda: next(times))

    def no_device_module():
        raise AttributeError("CPU test has no timing events")

    monkeypatch.setattr(torch, "get_device_module", no_device_module)
    tracker = RankWorkTracker()
    tracker.begin_request("step-timing-test")

    with tracker.step_context(1):
        with tracker.host_timed("dit.final_layer"), tracker.timed(
            "dit.final_layer"
        ), tracker.step_timed("dit.final_layer"):
            pass

    assert tracker.counters.timing_calls == {
        "dit.final_layer": 1,
        "dit.final_layer.step1": 1,
    }
    assert tracker.counters.host_timing_calls == {
        "dit.final_layer": 1,
        "dit.final_layer.step1": 1,
    }
    assert tracker.counters.timing_ms["dit.final_layer.step1"] == pytest.approx(50.0)
    assert tracker.counters.timing_ms["dit.final_layer"] == pytest.approx(50.0)
    assert tracker.counters.host_timing_ms["dit.final_layer.step1"] == pytest.approx(
        50.0
    )
    assert tracker.counters.host_timing_ms["dit.final_layer"] == pytest.approx(50.0)


def test_segment_timing_records_device_and_host_maps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("H3_REQUIRE_ALL_RANKS_ACTIVE", "1")
    monkeypatch.setenv("H3_DIT_BLOCK_PROFILE", "1")
    times = iter((10.0, 10.025, 10.075, 10.1))
    monkeypatch.setattr("time.perf_counter", lambda: next(times))

    def no_device_module():
        raise AttributeError("CPU test has no timing events")

    monkeypatch.setattr(torch, "get_device_module", no_device_module)
    tracker = RankWorkTracker()
    tracker.begin_request("segment-timing-test")

    with tracker.segment_timed("blocks.24.attn.k1_native"):
        pass

    assert tracker.counters.timing_calls == {"blocks.24.attn.k1_native": 1}
    assert tracker.counters.timing_ms["blocks.24.attn.k1_native"] == pytest.approx(50.0)
    assert tracker.counters.host_timing_calls == {"blocks.24.attn.k1_native": 1}
    assert tracker.counters.host_timing_ms["blocks.24.attn.k1_native"] == pytest.approx(
        100.0
    )


def test_diagnostic_append_preserves_each_model_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("H3_REQUIRE_ALL_RANKS_ACTIVE", "1")
    tracker = RankWorkTracker()
    tracker.begin_request("audio-parity")

    tracker.diagnostic_append("audio_dit_parity", {"step": 0})
    tracker.diagnostic_append("audio_dit_parity", {"step": 1})

    assert tracker.counters.diagnostics["audio_dit_parity"] == [
        {"step": 0},
        {"step": 1},
    ]


def test_diagnostic_is_request_scoped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("H3_REQUIRE_ALL_RANKS_ACTIVE", "1")
    tracker = RankWorkTracker()

    tracker.diagnostic("ignored", {"value": 1})
    assert tracker.counters.diagnostics == {}

    tracker.begin_request("diagnostic-test")
    tracker.diagnostic("audio_denoise", {"audio_sigmas": [1.0, 0.0]})
    assert tracker.counters.diagnostics["audio_denoise"]["audio_sigmas"] == [
        1.0,
        0.0,
    ]


def test_diagnostic_once_preserves_first_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("H3_REQUIRE_ALL_RANKS_ACTIVE", "1")
    tracker = RankWorkTracker()
    tracker.begin_request("shape-test")

    tracker.diagnostic_once("blocks.24.attn.k1_contract", {"query_shape": [10, 7, 128]})
    tracker.diagnostic_once("blocks.24.attn.k1_contract", {"query_shape": [20, 7, 128]})

    assert tracker.counters.diagnostics["blocks.24.attn.k1_contract"] == {
        "query_shape": [10, 7, 128]
    }


def test_diagnostic_once_factory_is_lazy_and_request_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("H3_REQUIRE_ALL_RANKS_ACTIVE", "1")
    tracker = RankWorkTracker()
    calls: list[int] = []

    def build_payload() -> dict[str, int]:
        calls.append(1)
        return {"unique_count": 4}

    tracker.diagnostic_once_factory("h3.modulation.indices", build_payload)
    assert calls == []

    tracker.begin_request("modulation-profile")
    tracker.diagnostic_once_factory("h3.modulation.indices", build_payload)
    tracker.diagnostic_once_factory("h3.modulation.indices", build_payload)

    assert calls == [1]
    assert tracker.counters.diagnostics["h3.modulation.indices"] == {
        "unique_count": 4
    }


def test_denoising_stage_writes_opt_in_diagnostic_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("H3_REQUIRE_ALL_RANKS_ACTIVE", "1")
    monkeypatch.setenv("H3_AUDIO_DENOISE_TELEMETRY", "1")
    monkeypatch.setenv("H3_RANK_EVIDENCE_DIR", str(tmp_path))
    tracker = RankWorkTracker()
    tracker.begin_request("checkpoint-test")
    tracker.diagnostic("audio_denoise", {"steps": [{"audio_sigma": 1.0}]})

    tracker.stage_begin("MiniMaxH3DenoisingStage")
    tracker.stage_end("MiniMaxH3DenoisingStage")

    path = tmp_path / "checkpoint-test.rank-0.denoising.json"
    assert path.is_file()
    assert '"audio_sigma": 1.0' in path.read_text(encoding="utf-8")
