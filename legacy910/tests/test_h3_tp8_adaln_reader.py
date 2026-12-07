from __future__ import annotations
import ast
import json
import logging
import sys
import types
from contextlib import ExitStack
from pathlib import Path
import struct
import pytest
import torch
from safetensors.torch import safe_open, save_file
from test_h3_tp8_manifest_loader import _load_module, _patch_dist, _sha


def checkpoint(root, dtype=torch.float16):
    paths = [root / "common/transformer-common.safetensors", root / "rank03/transformer.safetensors"]
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
    save_file({"other": torch.ones(1)}, paths[0])
    weights = {}
    for prefix, width in [("blocks.0", 18), ("final_layer", 2)]:
        weights[f"{prefix}.adaln_proj.linear.weight"] = torch.arange(width * 3).reshape(width, 3).to(dtype) / 100
        weights[f"{prefix}.adaln_proj.linear.bias"] = torch.arange(width).to(dtype) / 100
    save_file(weights, paths[1])
    d = {"schema_version": "h3-legacy910-tp8-fp16-v1", "state": "complete", "tp_size": 8,
         "outputs": {str(p.relative_to(root)): {"bytes": p.stat().st_size, "sha256": _sha(p)} for p in paths}}
    (root / "manifest.json").write_text(json.dumps(d))
    return paths, weights


def setup_reader(tmp_path, monkeypatch, dtype=torch.float16):
    module = _load_module()
    _patch_dist(module, monkeypatch)
    monkeypatch.setenv("H3_TP8_CHECKPOINT_ROOT", str(tmp_path))
    paths, weights = checkpoint(tmp_path, dtype)
    return module, paths, weights


def test_rank_local_files_and_integrity(tmp_path, monkeypatch):
    m, paths, _ = setup_reader(tmp_path, monkeypatch)
    assert m.h3_tp8_adaln_weight_files(tp_size=8, tp_rank=3) == list(map(str, paths))
    with paths[1].open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        m.h3_tp8_adaln_weight_files(tp_size=8, tp_rank=3)


def test_rank_mismatch_fails_closed(tmp_path, monkeypatch):
    m, _, _ = setup_reader(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="TP group"):
        m.h3_tp8_adaln_weight_files(tp_size=8, tp_rank=2)


def test_bf16_fails_closed(tmp_path, monkeypatch):
    m, _, _ = setup_reader(tmp_path, monkeypatch, torch.bfloat16)
    with pytest.raises(RuntimeError, match="must be FP16"):
        m.h3_tp8_adaln_weight_files(tp_size=8, tp_rank=3)


def test_no_manifest_leaves_standard_reader(monkeypatch):
    m = _load_module()
    monkeypatch.delenv("H3_TP8_CHECKPOINT_ROOT", raising=False)
    assert m.h3_tp8_adaln_weight_files(tp_size=1, tp_rank=0) is None


@pytest.mark.parametrize("compact", [False, True])
def test_online_build_uses_local_shard_once_and_hits_cache(tmp_path, monkeypatch, compact):
    m, _, weights = setup_reader(tmp_path, monkeypatch)
    monkeypatch.setitem(sys.modules, "sglang.multimodal_gen.runtime.loader.h3_tp8_manifest", m)
    source = Path(__file__).parents[2] / "vendor/sglang/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
    tree = ast.parse(source.read_text())
    nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    nodes += [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in ("MiniMaxH3AdalnCache", "_plan_key")]
    scope = {"torch": torch, "nn": torch.nn, "struct": struct, "os": __import__("os"), "ExitStack": ExitStack,
             "safe_open": safe_open, "_BF16_DTYPE": torch.float16, "_FP32_DTYPE": torch.float32,
             "MINIMAX_H3_ADALN_MODALITY_NUM": 3, "MINIMAX_H3_ADALN_MAX_PLAN_WIDTH": 4,
             "get_tp_world_size": lambda: 8, "get_tp_rank": lambda: 3,
             "tensor_model_parallel_all_gather": lambda x: torch.cat([x] * 8, dim=-1),
             "logger": logging.getLogger(__name__), "_pack_legacy910_modulation_params": lambda p: p}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(source), "exec"), scope)
    cache = scope["MiniMaxH3AdalnCache"](types.SimpleNamespace(num_layers=1, hidden_size=8), weight_files=["placeholder"], max_plans=2, max_plan_width=2)
    cache.load(torch.device("cpu"))
    if compact:
        cache._npu_block_cache = {}
        cache._npu_final_cache = {}
    plan = torch.tensor([1., 2.])
    embed = lambda t: (t[:, None].expand(-1, 3) / 10).half()
    cache.build([plan], embed=embed)
    actual_block = cache._npu_block_cache[0,0] if compact else cache.block_params[0,:2,0]
    actual_final = cache._npu_final_cache[0] if compact else cache.final_params[0,:2]
    for prefix, actual in [("blocks.0", actual_block), ("final_layer", actual_final)]:
        w = weights[f"{prefix}.adaln_proj.linear.weight"]
        b = weights[f"{prefix}.adaln_proj.linear.bias"]
        ref = torch.cat([torch.nn.functional.linear(embed(plan), w, b)] * 8, dim=-1)
        assert torch.equal(actual, ref)
    cache.build([plan], embed=embed)
    assert cache.rebuilds == 1

    slot=cache.lookup(plan)
    torch.testing.assert_close(torch.cat(cache.block(0,slot,2),dim=-1),actual_block.reshape(-1,6*8),rtol=0,atol=0)
    torch.testing.assert_close(torch.cat(cache.final(slot,2),dim=-1),actual_final.reshape(-1,2*8),rtol=0,atol=0)
