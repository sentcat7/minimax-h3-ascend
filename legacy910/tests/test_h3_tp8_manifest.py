from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import pytest
from safetensors.torch import save_file


def _load_module():
    profile_name = (
        "sglang.multimodal_gen.runtime.platforms.ascend_profile"
    )
    profile = types.ModuleType(profile_name)
    profile.legacy_910_enabled = lambda: True
    sys.modules[profile_name] = profile
    source = (
        Path(__file__).parents[1]
        / "python/sglang/multimodal_gen/runtime/loader/h3_tp8_manifest.py"
    )
    spec = importlib.util.spec_from_file_location("h3_tp8_manifest_test", source)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


loader = _load_module()


class TextEncoderFixture(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.visual = nn.Module()
        self.model.visual.blocks = nn.ModuleList([nn.Module()])
        self.model.visual.blocks[0].attn = nn.Module()
        self.model.visual.blocks[0].attn.qkv_proj = nn.Linear(2, 2, bias=False)
        self.local = nn.Linear(2, 1, bias=False)


class TransformerFixture(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.local = nn.Linear(2, 1, bias=False)
        self.rope = nn.Module()
        self.rope.register_buffer("inv_freq", torch.zeros(2, dtype=torch.float32))


def _write_checkpoint(
    root: Path,
    component: str,
    common: dict[str, torch.Tensor],
    local: dict[str, torch.Tensor],
) -> dict:
    common_name = f"common/{component}-common.safetensors"
    local_name = f"rank00/{component}.safetensors"
    (root / "common").mkdir(parents=True)
    (root / "rank00").mkdir(parents=True)
    save_file(common, root / common_name)
    save_file(local, root / local_name)
    outputs = {}
    for relative in (common_name, local_name):
        path = root / relative
        outputs[relative] = {
            "bytes": path.stat().st_size,
            "sha256": loader._sha256_file(path),
        }
    manifest = {
        "schema_version": loader._SCHEMA,
        "state": "complete",
        "tp_size": 8,
        "outputs": outputs,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def _enable_fixture(monkeypatch, root: Path, manifest: dict) -> None:
    monkeypatch.setenv("H3_TP8_CHECKPOINT_ROOT", str(root))
    monkeypatch.setenv("H3_TP8_LOAD_EVIDENCE_DIR", str(root / "evidence"))
    monkeypatch.setattr(loader, "_validate_manifest", lambda _: (manifest, 0))


def test_streams_text_encoder_and_maps_visual_qkv(monkeypatch, tmp_path: Path) -> None:
    model = TextEncoderFixture().half()
    qkv = torch.arange(4, dtype=torch.float16).reshape(2, 2)
    local = torch.tensor([[7.0, 8.0]], dtype=torch.float16)
    manifest = _write_checkpoint(
        tmp_path,
        "text_encoder",
        {"model.visual.blocks.0.attn.qkv.weight": qkv},
        {"local.weight": local},
    )
    _enable_fixture(monkeypatch, tmp_path, manifest)

    loaded = loader.maybe_load_h3_tp8_manifest_component(
        model, component="text_encoder"
    )

    assert loaded == set(model.state_dict())
    torch.testing.assert_close(
        model.model.visual.blocks[0].attn.qkv_proj.weight, qkv
    )
    torch.testing.assert_close(model.local.weight, local)
    evidence = json.loads(
        (tmp_path / "evidence/rank0.text_encoder.json").read_text()
    )
    assert evidence["fallback_full_tensor_keys"] == []
    assert evidence["loaded_key_count"] == 2


def test_persistent_transformer_buffer_is_part_of_coverage(
    monkeypatch, tmp_path: Path
) -> None:
    model = TransformerFixture().half()
    # Numerical islands remain FP32 after the model-wide FP16 conversion.
    model.rope.inv_freq = model.rope.inv_freq.float()
    local = torch.tensor([[3.0, 4.0]], dtype=torch.float16)
    rope = torch.tensor([0.25, 0.5], dtype=torch.float32)
    manifest = _write_checkpoint(
        tmp_path,
        "transformer",
        {"rope.inv_freq": rope},
        {"local.weight": local},
    )
    _enable_fixture(monkeypatch, tmp_path, manifest)

    loaded = loader.maybe_load_h3_tp8_manifest_component(
        model, component="transformer"
    )

    assert loaded == {"local.weight", "rope.inv_freq"}
    torch.testing.assert_close(model.local.weight, local)
    torch.testing.assert_close(model.rope.inv_freq, rope)


def test_checkpoint_filter_excludes_adaln_keys_from_metadata_and_stream(
    monkeypatch, tmp_path: Path
) -> None:
    model = TransformerFixture().half()
    model.rope.inv_freq = model.rope.inv_freq.float()
    local = torch.tensor([[3.0, 4.0]], dtype=torch.float16)
    rope = torch.tensor([0.25, 0.5], dtype=torch.float32)
    manifest = _write_checkpoint(
        tmp_path,
        "transformer",
        {"rope.inv_freq": rope},
        {
            "local.weight": local,
            "blocks.0.adaln_proj.linear.weight": torch.ones(
                (2, 2), dtype=torch.float16
            ),
        },
    )
    _enable_fixture(monkeypatch, tmp_path, manifest)

    loaded = loader.maybe_load_h3_tp8_manifest_component(
        model,
        component="transformer",
        checkpoint_key_filter=lambda name: ".adaln_proj.linear." not in name,
    )

    assert loaded == {"local.weight", "rope.inv_freq"}
    torch.testing.assert_close(model.local.weight, local)
    torch.testing.assert_close(model.rope.inv_freq, rope)


def test_checkpoint_filter_does_not_relax_unfiltered_coverage(
    monkeypatch, tmp_path: Path
) -> None:
    model = TransformerFixture().half()
    model.rope.inv_freq = model.rope.inv_freq.float()
    manifest = _write_checkpoint(
        tmp_path,
        "transformer",
        {"rope.inv_freq": torch.ones(2, dtype=torch.float32)},
        {
            "blocks.0.adaln_proj.linear.weight": torch.ones(
                (2, 2), dtype=torch.float16
            ),
        },
    )
    _enable_fixture(monkeypatch, tmp_path, manifest)

    with pytest.raises(RuntimeError, match="metadata validation failed"):
        loader.maybe_load_h3_tp8_manifest_component(
            model,
            component="transformer",
            checkpoint_key_filter=lambda name: ".adaln_proj.linear." not in name,
        )
    failure = json.loads(
        (tmp_path / "evidence/rank0.transformer.validation-failure.json").read_text()
    )
    coverage = next(item for item in failure["errors"] if item["kind"] == "coverage")
    assert coverage["missing"] == ["local.weight"]
    assert coverage["unexpected"] == []


def test_unfiltered_adaln_extra_still_fails_closed(monkeypatch, tmp_path: Path) -> None:
    model = TransformerFixture().half()
    model.rope.inv_freq = model.rope.inv_freq.float()
    manifest = _write_checkpoint(
        tmp_path,
        "transformer",
        {"rope.inv_freq": torch.ones(2, dtype=torch.float32)},
        {
            "local.weight": torch.ones((1, 2), dtype=torch.float16),
            "blocks.0.adaln_proj.linear.weight": torch.ones(
                (2, 2), dtype=torch.float16
            ),
        },
    )
    _enable_fixture(monkeypatch, tmp_path, manifest)

    with pytest.raises(RuntimeError, match="metadata validation failed"):
        loader.maybe_load_h3_tp8_manifest_component(model, component="transformer")


def test_coverage_mismatch_fails_before_copy(monkeypatch, tmp_path: Path) -> None:
    model = TransformerFixture().half()
    model.rope.inv_freq = model.rope.inv_freq.float()
    before = model.local.weight.detach().clone()
    manifest = _write_checkpoint(
        tmp_path,
        "transformer",
        {"rope.inv_freq": torch.ones(2, dtype=torch.float32)},
        {"unexpected.weight": torch.ones((1, 2), dtype=torch.float16)},
    )
    _enable_fixture(monkeypatch, tmp_path, manifest)

    try:
        loader.maybe_load_h3_tp8_manifest_component(model, component="transformer")
    except RuntimeError as error:
        assert "metadata validation failed" in str(error)
    else:
        raise AssertionError("coverage mismatch must fail closed")
    torch.testing.assert_close(model.local.weight, before)
    failure = json.loads(
        (tmp_path / "evidence/rank0.transformer.validation-failure.json").read_text()
    )
    coverage = next(item for item in failure["errors"] if item["kind"] == "coverage")
    assert coverage["missing"] == ["local.weight"]
    assert coverage["unexpected"] == ["unexpected.weight"]


def test_reports_all_shape_mismatches_before_copy(monkeypatch, tmp_path: Path) -> None:
    model = TransformerFixture().half()
    model.rope.inv_freq = model.rope.inv_freq.float()
    before = model.local.weight.detach().clone()
    manifest = _write_checkpoint(
        tmp_path,
        "transformer",
        {"rope.inv_freq": torch.ones(3, dtype=torch.float32)},
        {"local.weight": torch.ones((2, 2), dtype=torch.float16)},
    )
    _enable_fixture(monkeypatch, tmp_path, manifest)

    try:
        loader.maybe_load_h3_tp8_manifest_component(model, component="transformer")
    except RuntimeError as error:
        assert "error_count=2" in str(error)
    else:
        raise AssertionError("all shape mismatches must fail closed")
    torch.testing.assert_close(model.local.weight, before)
    failure = json.loads(
        (tmp_path / "evidence/rank0.transformer.validation-failure.json").read_text()
    )
    shapes = {item["name"]: item for item in failure["errors"] if item["kind"] == "shape"}
    assert shapes["local.weight"]["source_shape"] == [2, 2]
    assert shapes["local.weight"]["target_shape"] == [1, 2]
    assert shapes["rope.inv_freq"]["source_shape"] == [3]
    assert shapes["rope.inv_freq"]["target_shape"] == [2]
