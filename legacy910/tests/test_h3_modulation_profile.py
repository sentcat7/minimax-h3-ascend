from __future__ import annotations

import ast
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest
import torch


MODEL = (
    Path(__file__).parents[2]
    / "vendor/sglang/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py"
)
EXPERIMENT = (
    Path(__file__).parents[1] / "experiments/ascend910_modulation_tik"
)
PATCHER = Path(__file__).parents[1] / "scripts/apply_legacy910_patches.py"
PROFILE_FUNCTIONS = {
    "_legacy910_modulation_custom_op_enabled",
    "_pack_legacy910_modulation_params",
    "_modulation_profile_enabled",
    "_tensor_profile_contract",
    "_indices_profile_contract",
    "_record_modulation_profile_contract",
    "_modulation_profile_key",
    "_modulate_scale_shift",
    "_modulate_gate",
}


def test_profiled_modulation_releases_production_shape_temporaries() -> None:
    source = MODEL.read_text(encoding="utf-8")

    assert source.count("del selected_scale") == 1
    assert source.count("del factor") == 1
    assert source.count("del selected_gate") == 1


class _FakePlatform:
    @staticmethod
    def is_cuda() -> bool:
        return False

    @staticmethod
    def is_rocm() -> bool:
        return False


class _FakeTracker:
    def __init__(self) -> None:
        self.diagnostics: dict[str, Any] = {}
        self.timing_names: list[str | None] = []

    def diagnostic_once(self, name: str, payload: Any) -> None:
        self.diagnostics.setdefault(name, payload)

    def diagnostic_once_factory(self, name: str, factory) -> None:
        if name not in self.diagnostics:
            self.diagnostics[name] = factory()

    def step_key(self, name: str | None) -> str | None:
        return None if name is None else f"{name}.step1"

    @contextmanager
    def step_timed(self, name: str | None) -> Iterator[None]:
        self.timing_names.append(self.step_key(name))
        yield


def _load_profile_functions(tracker: _FakeTracker) -> dict[str, Any]:
    tree = ast.parse(MODEL.read_text(encoding="utf-8"))
    selected = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in PROFILE_FUNCTIONS
    ]
    assert {node.name for node in selected} == PROFILE_FUNCTIONS
    module = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, Any] = {
        "Any": Any,
        "os": os,
        "torch": torch,
        "_BF16_DTYPE": torch.bfloat16,
        "_MODULATION_PROFILE_ENV": "H3_910_MODULATION_PROFILE",
        "_MODULATION_CUSTOM_OP_ENV": "H3_910_MODULATION_CUSTOM_OP",
        "_MODULATION_PRODUCTION_TOKENS": 78336,
        "_MODULATION_PRODUCTION_HIDDEN": 5376,
        "_MODULATION_PRODUCTION_PARAM_ROWS": 9,
        "current_platform": _FakePlatform(),
        "get_rank_work_tracker": lambda: tracker,
        "indexed_scale_shift_bf16_": None,
        "indexed_gate_bf16": None,
        "indexed_gate_bf16_": None,
    }
    exec(compile(module, str(MODEL), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32])
def test_profiled_modulation_is_bitwise_equal_to_default_eager_path(
    monkeypatch: pytest.MonkeyPatch,
    output_dtype: torch.dtype,
) -> None:
    tracker = _FakeTracker()
    functions = _load_profile_functions(tracker)
    scale_shift = functions["_modulate_scale_shift"]
    gate = functions["_modulate_gate"]

    generator = torch.Generator().manual_seed(20260824)
    x = torch.randn((17, 32), generator=generator, dtype=torch.float32)
    residual = torch.randn((17, 32), generator=generator, dtype=torch.float32)
    shift = torch.randn((12, 32), generator=generator, dtype=torch.bfloat16)
    scale = torch.randn((12, 32), generator=generator, dtype=torch.bfloat16)
    gate_values = torch.randn((12, 32), generator=generator, dtype=torch.bfloat16)
    other = torch.randn((17, 32), generator=generator, dtype=torch.bfloat16)
    indices = torch.tensor(
        [0, 0, 3, 3, 3, 7, 7, 1, 1, 1, 1, 11, 11, 2, 2, 2, 0],
        dtype=torch.int64,
    )

    monkeypatch.setenv("H3_910_MODULATION_CUSTOM_OP", "0")
    monkeypatch.setenv("H3_910_MODULATION_PROFILE", "0")
    scale_shift_expected = scale_shift(
        x, shift, scale, indices, dtype=output_dtype
    )
    gate_expected = gate(
        residual, gate_values, other, indices, dtype=output_dtype
    )

    monkeypatch.setenv("H3_910_MODULATION_PROFILE", "1")
    scale_shift_actual = scale_shift(
        x,
        shift,
        scale,
        indices,
        dtype=output_dtype,
        profile_prefix="blocks.24.modulate_msa",
    )
    gate_actual = gate(
        residual,
        gate_values,
        other,
        indices,
        dtype=output_dtype,
        profile_prefix="blocks.24.gate_msa",
    )

    assert torch.equal(scale_shift_actual, scale_shift_expected)
    assert torch.equal(gate_actual, gate_expected)
    assert tracker.diagnostics["h3.modulation.indices"]["unique_count"] == 6
    assert tracker.diagnostics["h3.modulation.indices"]["contiguous_run_count"] == 7
    assert "blocks.24.modulate_msa.contract" in tracker.diagnostics
    assert "blocks.24.gate_msa.contract" in tracker.diagnostics
    assert tracker.timing_names == [
        "blocks.24.modulate_msa.scale_index_select.step1",
        "blocks.24.modulate_msa.one_plus_scale.step1",
        "blocks.24.modulate_msa.x_multiply.step1",
        "blocks.24.modulate_msa.shift_index_select.step1",
        "blocks.24.modulate_msa.shift_add.step1",
        "blocks.24.modulate_msa.final_cast.step1",
        "blocks.24.gate_msa.gate_index_select.step1",
        "blocks.24.gate_msa.gate_multiply.step1",
        "blocks.24.gate_msa.residual_add.step1",
        "blocks.24.gate_msa.final_cast.step1",
    ]


@pytest.mark.parametrize("rows", [3, 6, 9, 12])
def test_custom_op_parameter_pack_is_small_exact_and_zero_offset(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
) -> None:
    tracker = _FakeTracker()
    functions = _load_profile_functions(tracker)
    pack = functions["_pack_legacy910_modulation_params"]
    hidden = 5376
    base = torch.arange(rows * 6 * hidden, dtype=torch.float16).reshape(
        rows, 6, hidden
    )
    views = tuple(base.unbind(dim=1))
    assert all(not view.is_contiguous() for view in views)

    monkeypatch.setenv("H3_910_MODULATION_CUSTOM_OP", "0")
    assert pack(views) is views

    monkeypatch.setenv("H3_910_MODULATION_CUSTOM_OP", "1")
    packed = pack(views)
    assert len(packed) == 6
    for actual, expected in zip(packed, views, strict=True):
        expected_rows = 9 if rows in (3, 6, 9) else rows
        assert actual.shape == (expected_rows, hidden)
        assert actual.is_contiguous()
        assert actual.storage_offset() == 0
        assert torch.equal(actual[:rows], expected)
        if rows in (3, 6):
            assert torch.count_nonzero(actual[rows:]).item() == 0

        indices = torch.arange(19, dtype=torch.int64).remainder(rows)
        assert torch.equal(
            actual.index_select(0, indices),
            expected.index_select(0, indices),
        )


def test_custom_op_keeps_eager_math_for_unproven_token_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = _FakeTracker()
    functions = _load_profile_functions(tracker)
    scale_shift = functions["_modulate_scale_shift"]
    gate = functions["_modulate_gate"]

    generator = torch.Generator().manual_seed(20260824)
    x = torch.randn((17, 32), generator=generator, dtype=torch.float32)
    residual = torch.randn((17, 32), generator=generator, dtype=torch.float32)
    shift = torch.randn((6, 32), generator=generator, dtype=torch.bfloat16)
    scale = torch.randn((6, 32), generator=generator, dtype=torch.bfloat16)
    gate_values = torch.randn((6, 32), generator=generator, dtype=torch.bfloat16)
    other = torch.randn((17, 32), generator=generator, dtype=torch.bfloat16)
    indices = torch.arange(17, dtype=torch.int64).remainder(6)

    monkeypatch.setenv("H3_910_MODULATION_PROFILE", "0")
    monkeypatch.setenv("H3_910_MODULATION_CUSTOM_OP", "0")
    expected_affine = scale_shift(
        x, shift, scale, indices, dtype=torch.bfloat16
    )
    expected_gate = gate(
        residual, gate_values, other, indices, dtype=torch.float32
    )

    monkeypatch.setenv("H3_910_MODULATION_CUSTOM_OP", "1")
    actual_affine = scale_shift(
        x, shift, scale, indices, dtype=torch.bfloat16
    )
    actual_gate = gate(
        residual, gate_values, other, indices, dtype=torch.float32
    )

    assert torch.equal(actual_affine, expected_affine)
    assert torch.equal(actual_gate, expected_gate)


def test_custom_op_model_routes_only_the_proven_token_shape() -> None:
    source = MODEL.read_text(encoding="utf-8")

    assert source.count(
        "and legacy910_indices is not None\n"
        "        and tuple(x.shape)\n"
        "        == (_MODULATION_PRODUCTION_TOKENS, _MODULATION_PRODUCTION_HIDDEN)"
    ) == 2
    assert (
        "if tuple(indices.shape) != (_MODULATION_PRODUCTION_TOKENS,):\n"
        "            return None"
    ) in source
    assert (
        "legacy d801 MiniMaxH3DiTBlock requires padded request indices "
        '"\n                "for the production modulation custom op"'
    ) in source


def test_custom_op_contract_uses_all_nine_adaln_parameter_rows() -> None:
    sources = {
        "model": MODEL.read_text(encoding="utf-8"),
        "patcher": PATCHER.read_text(encoding="utf-8"),
        "bridge": (
            EXPERIMENT / "csrc/production_registration.cpp"
        ).read_text(encoding="utf-8"),
        "affine": (
            EXPERIMENT / "tbe/impl/h3_modulate_affine_production.py"
        ).read_text(encoding="utf-8"),
        "gate": (
            EXPERIMENT / "tbe/impl/h3_gate_residual_production.py"
        ).read_text(encoding="utf-8"),
        "compile": (
            EXPERIMENT / "compile_production_probe.py"
        ).read_text(encoding="utf-8"),
        "runtime_gate": (
            EXPERIMENT / "run_production_shape_npu.py"
        ).read_text(encoding="utf-8"),
    }

    assert "_MODULATION_PRODUCTION_PARAM_ROWS = 9" in sources["model"]
    assert "_MODULATION_PRODUCTION_PARAM_ROWS = 9" in sources["patcher"]
    assert "constexpr int64_t kParamRows = 9;" in sources["bridge"]
    for name in ("affine", "gate", "compile", "runtime_gate"):
        assert "PARAM_ROWS = 9" in sources[name], name
    assert "PARAM_ROWS = 6" not in "\n".join(sources.values())


def test_production_shape_gate_covers_every_adaln_parameter_row() -> None:
    source = (EXPERIMENT / "run_production_shape_npu.py").read_text(
        encoding="utf-8"
    )

    for row in range(9):
        assert f"({row}, " in source
    assert '"unique_values": list(range(PARAM_ROWS))' in source
    assert '"runs": 13' in source
