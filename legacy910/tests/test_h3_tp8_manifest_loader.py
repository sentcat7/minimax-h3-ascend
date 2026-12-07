from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

MODULE_PATH = (
    Path(__file__).parents[1]
    / "python/sglang/multimodal_gen/runtime/loader/h3_tp8_manifest.py"
)


def _load_module():
    ascend_profile = types.ModuleType(
        "sglang.multimodal_gen.runtime.platforms.ascend_profile"
    )
    ascend_profile.legacy_910_enabled = lambda: True
    names = [
        "sglang",
        "sglang.multimodal_gen",
        "sglang.multimodal_gen.runtime",
        "sglang.multimodal_gen.runtime.platforms",
    ]
    for name in names:
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules[
        "sglang.multimodal_gen.runtime.platforms.ascend_profile"
    ] = ascend_profile
    spec = importlib.util.spec_from_file_location("h3_tp8_manifest_test", MODULE_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _checkpoint(root: Path, *, dtype: torch.dtype = torch.float16) -> None:
    common = root / "common/text_encoder-common.safetensors"
    local = root / "rank03/text_encoder.safetensors"
    common.parent.mkdir(parents=True)
    local.parent.mkdir(parents=True)
    save_file({"common_weight": torch.arange(6, dtype=dtype).reshape(2, 3)}, common)
    save_file({"rank_weight": torch.arange(4, dtype=dtype).reshape(2, 2)}, local)
    outputs = {
        "common/text_encoder-common.safetensors": {
            "bytes": common.stat().st_size,
            "sha256": _sha(common),
        },
        "rank03/text_encoder.safetensors": {
            "bytes": local.stat().st_size,
            "sha256": _sha(local),
        },
    }
    dtype_name = "BF16" if dtype == torch.bfloat16 else "F16"
    manifest = {
        "schema_version": "h3-legacy910-tp8-fp16-v1",
        "state": "complete",
        "tp_size": 8,
        "outputs": outputs,
        "tensors": [
            {
                "component": "text_encoder",
                "key": "common_weight",
                "destination": "common/text_encoder-common.safetensors",
                "rank": None,
                "shape": [2, 3],
                "dtype": dtype_name,
            },
            {
                "component": "text_encoder",
                "key": "rank_weight",
                "destination": "rank03/text_encoder.safetensors",
                "rank": 3,
                "shape": [2, 2],
                "dtype": dtype_name,
            },
        ],
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class TinyModel(torch.nn.Module):
    def __init__(self, dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        self.common_weight = torch.nn.Parameter(torch.zeros(2, 3, dtype=dtype))
        self.rank_weight = torch.nn.Parameter(torch.zeros(2, 2, dtype=dtype))


def _patch_dist(module, monkeypatch) -> None:
    monkeypatch.setattr(module.dist, "is_available", lambda: True)
    monkeypatch.setattr(module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(module.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(module.dist, "get_rank", lambda: 3)


def test_streams_manifest_into_model_and_writes_evidence(tmp_path, monkeypatch):
    module = _load_module()
    _patch_dist(module, monkeypatch)
    _checkpoint(tmp_path)
    evidence = tmp_path / "evidence"
    monkeypatch.setenv("H3_TP8_CHECKPOINT_ROOT", str(tmp_path))
    monkeypatch.setenv("H3_TP8_LOAD_EVIDENCE_DIR", str(evidence))
    model = TinyModel()

    loaded = module.maybe_load_h3_tp8_manifest_component(
        model,
        component="text_encoder",
    )

    assert loaded == {"common_weight", "rank_weight"}
    torch.testing.assert_close(
        model.common_weight,
        torch.arange(6, dtype=torch.float16).reshape(2, 3),
    )
    torch.testing.assert_close(
        model.rank_weight,
        torch.arange(4, dtype=torch.float16).reshape(2, 2),
    )
    report = json.loads((evidence / "rank3.text_encoder.json").read_text())
    assert report["bf16_entries"] == 0
    assert report["fallback_full_tensor_keys"] == []
    assert report["max_host_tensor_bytes"] == 12
    assert report["loaded_key_count"] == 2


def test_hash_mismatch_fails_closed(tmp_path, monkeypatch):
    module = _load_module()
    _patch_dist(module, monkeypatch)
    _checkpoint(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["outputs"]["rank03/text_encoder.safetensors"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setenv("H3_TP8_CHECKPOINT_ROOT", str(tmp_path))
    monkeypatch.setenv("H3_TP8_LOAD_EVIDENCE_DIR", str(tmp_path / "evidence"))

    with pytest.raises(RuntimeError, match="hash mismatch"):
        module.maybe_load_h3_tp8_manifest_component(
            TinyModel(),
            component="text_encoder",
        )


def test_bf16_manifest_is_rejected(tmp_path, monkeypatch):
    module = _load_module()
    _patch_dist(module, monkeypatch)
    _checkpoint(tmp_path, dtype=torch.bfloat16)
    monkeypatch.setenv("H3_TP8_CHECKPOINT_ROOT", str(tmp_path))
    monkeypatch.setenv("H3_TP8_LOAD_EVIDENCE_DIR", str(tmp_path / "evidence"))

    with pytest.raises(RuntimeError, match="BF16 entry is forbidden"):
        module.maybe_load_h3_tp8_manifest_component(
            TinyModel(dtype=torch.bfloat16),
            component="text_encoder",
        )


def test_unset_environment_is_the_only_fallback(monkeypatch):
    module = _load_module()
    monkeypatch.delenv("H3_TP8_CHECKPOINT_ROOT", raising=False)
    assert (
        module.maybe_load_h3_tp8_manifest_component(
            TinyModel(),
            component="text_encoder",
        )
        is None
    )
