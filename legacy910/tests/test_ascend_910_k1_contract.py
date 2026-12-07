from __future__ import annotations

import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

MODULE_PATH = (
    Path(__file__).parents[1]
    / "python/sglang/multimodal_gen/runtime/layers/attention/backends/ascend_910_k1.py"
)


class _FakeTracker:
    def __init__(self, *, enabled: bool = False) -> None:
        self.enabled = enabled
        self.segments: list[str] = []
        self.diagnostics: dict[str, object] = {}

    def profile_key(self, prefix: str, operation: str) -> str | None:
        return f"{prefix}.{operation}" if self.enabled else None

    @contextmanager
    def segment_timed(self, name: str | None):
        if name is not None:
            self.segments.append(name)
        yield

    def diagnostic_once(self, name: str, payload: object) -> None:
        self.diagnostics.setdefault(name, payload)


def _load_module(tracker: _FakeTracker | None = None):
    backend = types.ModuleType(
        "sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend"
    )
    backend.AttentionBackend = type("AttentionBackend", (), {})
    backend.AttentionImpl = type("AttentionImpl", (), {})
    backend.AttentionMetadata = type("AttentionMetadata", (), {})
    backend.AttentionMetadataBuilder = type("AttentionMetadataBuilder", (), {})
    platforms = types.ModuleType("sglang.multimodal_gen.runtime.platforms")
    platforms.AttentionBackendEnum = type(
        "AttentionBackendEnum", (), {"ASCEND_910_EXACT": object()}
    )
    tracker = tracker or _FakeTracker()
    tracker_module = types.ModuleType(
        "sglang.multimodal_gen.runtime.distributed.rank_work_tracker"
    )
    tracker_module.get_rank_work_tracker = lambda: tracker
    package_names = [
        "sglang",
        "sglang.multimodal_gen",
        "sglang.multimodal_gen.runtime",
        "sglang.multimodal_gen.runtime.distributed",
        "sglang.multimodal_gen.runtime.layers",
        "sglang.multimodal_gen.runtime.layers.attention",
        "sglang.multimodal_gen.runtime.layers.attention.backends",
    ]
    for name in package_names:
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules[backend.__name__] = backend
    sys.modules[platforms.__name__] = platforms
    sys.modules[tracker_module.__name__] = tracker_module
    spec = importlib.util.spec_from_file_location("ascend_910_k1_test", MODULE_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _qkv():
    return tuple(
        torch.randn(11, 7, 128, dtype=torch.float16).contiguous()
        for _ in range(3)
    )


def test_dense_fp16_h7_d128_contract_is_accepted_on_host_validation():
    module = _load_module()
    q, k, v = _qkv()
    module.validate_k1_contract(
        q,
        k,
        v,
        causal=False,
        num_heads=7,
        num_kv_heads=7,
        head_size=128,
        require_npu=False,
    )


def test_causal_gqa_bf16_and_nonzero_offset_are_rejected():
    module = _load_module()
    q, k, v = _qkv()
    with pytest.raises(RuntimeError, match="causal"):
        module.validate_k1_contract(
            q, k, v, causal=True, num_heads=7, num_kv_heads=7, head_size=128,
            require_npu=False,
        )
    with pytest.raises(RuntimeError, match="H=7"):
        module.validate_k1_contract(
            q, k[:, :1], v[:, :1], causal=False, num_heads=7, num_kv_heads=1,
            head_size=128, require_npu=False,
        )
    bf16 = q.bfloat16()
    with pytest.raises(RuntimeError, match="FP16"):
        module.validate_k1_contract(
            bf16, bf16, bf16, causal=False, num_heads=7, num_kv_heads=7,
            head_size=128, require_npu=False,
        )
    backing = torch.randn(12, 7, 128, dtype=torch.float16)
    offset = backing[1:]
    assert offset.storage_offset() != 0
    with pytest.raises(RuntimeError, match="zero-offset"):
        module.validate_k1_contract(
            offset, offset, offset, causal=False, num_heads=7, num_kv_heads=7,
            head_size=128, require_npu=False,
        )


def test_packed_entrypoint_runs_each_nonempty_segment_with_zero_offset(monkeypatch):
    module = _load_module()
    impl = module.Ascend910K1Impl(7, 128, False, 0.1, num_kv_heads=7)
    backing = tuple(
        torch.randn(9, 7, 128, dtype=torch.float16) for _ in range(3)
    )
    q, k, v = (tensor[1:] for tensor in backing)
    calls = []

    def fake_attention(query, key, value, **kwargs):
        assert all(tensor.is_contiguous() for tensor in (query, key, value))
        assert all(tensor.storage_offset() == 0 for tensor in (query, key, value))
        calls.append((tuple(query.shape), kwargs))
        return query + 1

    monkeypatch.setattr(module, "attention_k1", fake_attention)
    output = impl.forward_varlen(
        q,
        k,
        v,
        cu_seqlens=torch.tensor([0, 3, 8], dtype=torch.int32),
        max_seqlen=5,
        cu_seqlens_host=(0, 3, 8),
    )

    assert [shape for shape, _ in calls] == [(3, 7, 128), (5, 7, 128)]
    assert torch.equal(output[:3], q[:3] + 1)
    assert torch.equal(output[3:], q[3:] + 1)


def test_packed_entrypoint_skips_h3_padding_suffix(monkeypatch):
    module = _load_module()
    monkeypatch.setenv("H3_910_SKIP_PADDING_SUFFIX", "1")
    impl = module.Ascend910K1Impl(7, 128, False, 0.1, num_kv_heads=7)
    q, k, v = _qkv()
    calls = []

    def fake_attention(query, key, value, **kwargs):
        calls.append(tuple(query.shape))
        return torch.full_like(query, 2)

    monkeypatch.setattr(module, "attention_k1", fake_attention)
    output = impl.forward_varlen(
        q,
        k,
        v,
        cu_seqlens=torch.tensor([0, 7, 11], dtype=torch.int32),
        max_seqlen=7,
        cu_seqlens_host=(0, 7, 11),
    )

    assert calls == [(7, 7, 128)]
    assert torch.equal(output[:7], torch.full_like(output[:7], 2))
    assert torch.count_nonzero(output[7:]) == 0


def test_packed_entrypoint_profiles_materialize_native_scatter_and_shape(monkeypatch):
    tracker = _FakeTracker(enabled=True)
    module = _load_module(tracker)
    impl = module.Ascend910K1Impl(
        7, 128, False, 0.1, num_kv_heads=7, prefix="blocks.24.attn"
    )
    backing = tuple(
        torch.randn(9, 7, 128, dtype=torch.float16) for _ in range(3)
    )
    q, k, v = (tensor[1:] for tensor in backing)
    monkeypatch.setattr(module, "attention_k1", lambda query, key, value, **kwargs: query)

    impl.forward_varlen(
        q,
        k,
        v,
        cu_seqlens=torch.tensor([0, 8], dtype=torch.int32),
        max_seqlen=8,
        cu_seqlens_host=(0, 8),
    )

    assert tracker.segments == [
        "blocks.24.attn.k1_packed_materialize",
        "blocks.24.attn.k1_native",
        "blocks.24.attn.k1_output_scatter",
    ]
    assert tracker.diagnostics["blocks.24.attn.k1_contract"]["query_shape"] == [
        8,
        7,
        128,
    ]


@pytest.mark.parametrize(
    "bounds",
    [(), (1, 8), (0, 4, 3, 8), (0, 7)],
)
def test_packed_entrypoint_rejects_invalid_boundaries(bounds):
    module = _load_module()
    impl = module.Ascend910K1Impl(7, 128, False, 0.1, num_kv_heads=7)
    q = torch.randn(8, 7, 128, dtype=torch.float16)
    with pytest.raises(ValueError, match="Invalid packed boundaries"):
        impl.forward_varlen(
            q,
            q,
            q,
            cu_seqlens=torch.tensor(bounds or [0], dtype=torch.int32),
            max_seqlen=8,
            cu_seqlens_host=bounds,
        )


def test_cpp_bridge_exposes_exact_prepack_core_postpack_diagnostics():
    cpp_path = (
        Path(__file__).parents[1]
        / "custom_ops/ascend910_k1/csrc/registration.cpp"
    )
    source = cpp_path.read_text(encoding="utf-8")
    assert "attention_k1_prepack" in source
    assert "attention_k1_core" in source
    assert "attention_k1_postpack" in source
    assert "auto packed = attention_k1_prepack" in source
    assert "auto output_nz = attention_k1_core" in source
    assert "return attention_k1_postpack(output_nz);" in source


def test_bridge_profile_tool_uses_device_events_and_exact_comparison():
    tool_path = Path(__file__).parents[1] / "tools/profile_k1_bridge_parts.py"
    source = tool_path.read_text(encoding="utf-8")
    assert "torch.npu.Event(enable_timing=True)" in source
    assert "attention_k1_prepack" in source
    assert "attention_k1_core" in source
    assert "attention_k1_postpack" in source
    assert "decomposed_vs_fused_exact" in source


def test_bridge_profile_tool_has_single_native_core_profile_mode():
    tool_path = Path(__file__).parents[1] / "tools/profile_k1_bridge_parts.py"
    source = tool_path.read_text(encoding="utf-8")
    assert '"--native-core-only"' in source
    assert "def run_native_core(" in source
    assert '"minimax-h3-k1-native-core-profile/v1"' in source
    assert '"native_vs_fused_exact"' in source
    assert '"output_sha256"' in source
