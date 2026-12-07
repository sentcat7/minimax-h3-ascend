from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

SCRIPT = Path(__file__).parents[1] / "tools" / "build_tp8_fp16_checkpoint.py"
spec = importlib.util.spec_from_file_location("tp8_converter", SCRIPT)
assert spec and spec.loader
converter = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = converter
spec.loader.exec_module(converter)


def source(component: str, key: str, file: str, shape: tuple[int, ...]) -> object:
    return converter.SourceTensor(component, key, file, shape, "BF16")


def plan(component: str, key: str, rule: str, rank: int | None, shape: tuple[int, ...], file: str) -> object:
    return converter.TensorPlan(
        component=component,
        key=key,
        destination="unused.safetensors",
        rank=rank,
        rule=rule,
        shape=shape,
        dtype="F16",
        source=source(component, key, file, shape),
    )


def collect(item: object, root: Path) -> torch.Tensor:
    return torch.cat(list(converter.chunks_for(item, root, 1)), dim=0)


def test_dit_grouped_qkv_reconstructs_source_layout() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        component = root / "transformer"
        component.mkdir()
        key = "blocks.0.attn.qkv_proj.weight"
        original = torch.arange(56 * 3 * 128 * 2, dtype=torch.float32).reshape(56 * 3 * 128, 2).bfloat16()
        save_file({key: original}, component / "source.safetensors")
        shards = []
        for rank in range(8):
            item = converter.TensorPlan(
                "transformer", key, "unused", rank,
                "dit_grouped_qkv_local_reorder", (3 * 7 * 128, 2), "F16",
                source("transformer", key, "source.safetensors", tuple(original.shape)),
            )
            local = collect(item, root)
            assert local.shape == (3 * 7 * 128, 2)
            # Runtime Q/K/V order -> checkpoint's per-head grouped order.
            local_grouped = local.reshape(3, 7, 128, 2).permute(1, 0, 2, 3).reshape(7 * 3 * 128, 2)
            shards.append(local_grouped)
        torch.testing.assert_close(torch.cat(shards), original.float().half())


def test_dit_fused_gate_up_reconstructs_global_halves() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        component = root / "transformer"
        component.mkdir()
        key = "blocks.0.mlp.fc1.weight"
        original = torch.arange(2 * 14336 * 2, dtype=torch.float32).reshape(2 * 14336, 2).bfloat16()
        save_file({key: original}, component / "source.safetensors")
        gates, ups = [], []
        for rank in range(8):
            item = converter.TensorPlan(
                "transformer", key, "unused", rank,
                "dit_fused_gate_up_local", (2 * (14336 // 8), 2), "F16",
                source("transformer", key, "source.safetensors", tuple(original.shape)),
            )
            local = collect(item, root)
            gates.append(local[: 14336 // 8])
            ups.append(local[14336 // 8 :])
        torch.testing.assert_close(torch.cat(gates), original[:14336].float().half())
        torch.testing.assert_close(torch.cat(ups), original[14336:].float().half())


def test_standard_column_row_and_common_reads_are_local_and_fp16() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        component = root / "text_encoder"
        component.mkdir()
        tensors = {
            "column": torch.arange(64, dtype=torch.float32).reshape(32, 2).bfloat16(),
            "row": torch.arange(64, dtype=torch.float32).reshape(2, 32).bfloat16(),
            "common": torch.arange(32, dtype=torch.float32).reshape(16, 2).bfloat16(),
        }
        save_file(tensors, component / "source.safetensors")
        column_shards, row_shards = [], []
        for rank in range(8):
            col = converter.TensorPlan("text_encoder", "column", "unused", rank, "column_parallel_dim0", (4, 2), "F16", source("text_encoder", "column", "source.safetensors", (32, 2)))
            row = converter.TensorPlan("text_encoder", "row", "unused", rank, "row_parallel_dim1", (2, 4), "F16", source("text_encoder", "row", "source.safetensors", (2, 32)))
            column_shards.append(collect(col, root))
            row_shards.append(collect(row, root))
        common = converter.TensorPlan("text_encoder", "common", "unused", None, "replicate", (16, 2), "F16", source("text_encoder", "common", "source.safetensors", (16, 2)))
        torch.testing.assert_close(torch.cat(column_shards), tensors["column"].float().half())
        torch.testing.assert_close(torch.cat(row_shards, dim=1), tensors["row"].float().half())
        torch.testing.assert_close(collect(common, root), tensors["common"].float().half())


def test_qwen_visual_rules_cover_all_runtime_tp_linears() -> None:
    cases = {
        "model.visual.blocks.0.attn.qkv.weight": ("qwen_vision_qkv_local_reorder", 0),
        "model.visual.blocks.0.attn.qkv.bias": ("qwen_vision_qkv_local_reorder", 0),
        "model.visual.blocks.0.attn.proj.weight": ("row_parallel_dim1", 1),
        "model.visual.blocks.0.mlp.linear_fc1.weight": ("column_parallel_dim0", 0),
        "model.visual.blocks.0.mlp.linear_fc1.bias": ("column_parallel_dim0", 0),
        "model.visual.blocks.0.mlp.linear_fc2.weight": ("row_parallel_dim1", 1),
        "model.visual.merger.linear_fc1.weight": ("column_parallel_dim0", 0),
        "model.visual.merger.linear_fc2.weight": ("row_parallel_dim1", 1),
        "model.visual.deepstack_merger_list.0.linear_fc1.bias": ("column_parallel_dim0", 0),
    }
    for key, expected in cases.items():
        shape = (3456, 1152) if "qkv.weight" in key else (3456,)
        item = source("text_encoder", key, "source.safetensors", shape)
        destination, rule, dim, dtype = converter.qwen_rule(key, item)
        assert destination == "rank"
        assert (rule, dim) == expected
        assert dtype == "F16"

    for key in (
        "model.visual.patch_embed.proj.weight",
        "model.visual.pos_embed.weight",
        "model.visual.blocks.0.norm1.weight",
        "model.visual.merger.norm.weight",
    ):
        item = source("text_encoder", key, "source.safetensors", (16,))
        assert converter.qwen_rule(key, item)[:3] == ("common", "replicate", None)


def test_qwen_visual_qkv_reconstructs_q_k_v_layout() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        component = root / "text_encoder"
        component.mkdir()
        for shape in ((3 * 32, 2), (3 * 32,)):
            key = "model.visual.blocks.0.attn.qkv." + (
                "weight" if len(shape) == 2 else "bias"
            )
            original = torch.arange(
                int(torch.tensor(shape).prod()), dtype=torch.float32
            ).reshape(shape).bfloat16()
            save_file({key: original}, component / "source.safetensors")
            shards = []
            for rank in range(8):
                item = converter.TensorPlan(
                    "text_encoder",
                    key,
                    "unused",
                    rank,
                    "qwen_vision_qkv_local_reorder",
                    (3 * 4, *shape[1:]),
                    "F16",
                    source("text_encoder", key, "source.safetensors", shape),
                )
                shards.append(collect(item, root))
            rebuilt_parts = []
            for part in range(3):
                rebuilt_parts.append(
                    torch.cat([local[part * 4 : (part + 1) * 4] for local in shards])
                )
            torch.testing.assert_close(
                torch.cat(rebuilt_parts), original.float().half()
            )
            (component / "source.safetensors").unlink()


def test_tp_rules_reject_non_divisible_shapes() -> None:
    item = source(
        "text_encoder",
        "model.visual.blocks.0.mlp.linear_fc1.weight",
        "source.safetensors",
        (15, 4),
    )
    destination, rule, dim, _ = converter.qwen_rule(item.key, item)
    assert destination == "rank"
    try:
        converter.output_shape(item, rule, dim)
    except RuntimeError as error:
        assert "cannot TP8 shard" in str(error)
    else:
        raise AssertionError("non-divisible TP shapes must fail closed")

    qkv = source(
        "text_encoder",
        "model.visual.blocks.0.attn.qkv.weight",
        "source.safetensors",
        (75, 4),
    )
    try:
        converter.output_shape(qkv, "qwen_vision_qkv_local_reorder", 0)
    except RuntimeError as error:
        assert "as Q/K/V" in str(error)
    else:
        raise AssertionError("non-divisible visual QKV must fail closed")


if __name__ == "__main__":
    test_dit_grouped_qkv_reconstructs_source_layout()
    test_dit_fused_gate_up_reconstructs_global_halves()
    test_standard_column_row_and_common_reads_are_local_and_fp16()
    print("tp8 checkpoint converter tests passed")
