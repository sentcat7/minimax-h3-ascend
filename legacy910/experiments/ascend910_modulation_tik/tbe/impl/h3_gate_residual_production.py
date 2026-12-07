"""Static production-shape indexed gated residual for legacy Ascend 910."""

from __future__ import annotations

import te.platform as tbe_platform
from tbe import tik
from tbe.common.platform import get_soc_spec, set_current_compile_soc_info
from tbe.common.register import register_op_compute
from tbe.common.utils import para_check


TOKENS = 78336
HIDDEN = 5376
PARAM_ROWS = 9
TILE = 2048
CORE_NUM = 30
ROWS_PER_CORE = 2616
INDEX_TOKENS = CORE_NUM * ROWS_PER_CORE


def _require(name, descriptor, shape, dtype):
    actual_shape = tuple(int(value) for value in descriptor.get("shape", ()))
    actual_dtype = str(descriptor.get("dtype", "")).lower()
    if actual_shape != shape:
        raise RuntimeError(f"{name} must have shape {shape}, got {actual_shape}")
    if actual_dtype != dtype:
        raise RuntimeError(f"{name} must have dtype {dtype}, got {actual_dtype}")


def _build(kernel_name):
    set_current_compile_soc_info("Ascend910")
    detected_core_num = int(get_soc_spec(tbe_platform.CORE_NUM))
    if detected_core_num < CORE_NUM:
        raise RuntimeError(
            f"need at least {CORE_NUM} legacy cores, got {detected_core_num}"
        )
    instance = tik.Tik(disable_debug=True)

    residual_gm = instance.Tensor(
        "float32", (TOKENS, HIDDEN), name="residual_gm", scope=tik.scope_gm
    )
    gate_gm = instance.Tensor(
        "float16", (PARAM_ROWS, HIDDEN), name="gate_gm", scope=tik.scope_gm
    )
    other_gm = instance.Tensor(
        "float16", (TOKENS, HIDDEN), name="other_gm", scope=tik.scope_gm
    )
    indices_gm = instance.Tensor(
        "int32", (INDEX_TOKENS,), name="indices_gm", scope=tik.scope_gm
    )
    output_gm = instance.Tensor(
        "float32", (TOKENS, HIDDEN), name="output_gm", scope=tik.scope_gm
    )

    with instance.for_range(
        0, CORE_NUM, name="core_index", block_num=CORE_NUM
    ) as core_idx:
        indices_ub = instance.Tensor(
            "int32", (ROWS_PER_CORE,), name="indices_ub", scope=tik.scope_ubuf
        )
        core_row_start = core_idx * ROWS_PER_CORE
        instance.data_move(
            indices_ub,
            indices_gm[core_row_start],
            0,
            1,
            ROWS_PER_CORE * 4 // 32,
            0,
            0,
        )

        for tile_index, col_start in enumerate(range(0, HIDDEN, TILE)):
            tile = min(TILE, HIDDEN - col_start)
            if tile % 128 != 0:
                raise RuntimeError("production hidden tiles must be multiples of 128")
            fp16_blocks = tile * 2 // 32
            fp32_blocks = tile * 4 // 32
            fp16_repeats = tile // 128
            fp32_repeats = tile // 64

            gate_ub = instance.Tensor(
                "float16",
                (tile,),
                name=f"gate_ub_{tile_index}",
                scope=tik.scope_ubuf,
            )
            other_ub = instance.Tensor(
                "float16",
                (tile,),
                name=f"other_ub_{tile_index}",
                scope=tik.scope_ubuf,
            )
            branch_ub = instance.Tensor(
                "float16",
                (tile,),
                name=f"branch_ub_{tile_index}",
                scope=tik.scope_ubuf,
            )
            branch_fp32_ub = instance.Tensor(
                "float32",
                (tile,),
                name=f"branch_fp32_ub_{tile_index}",
                scope=tik.scope_ubuf,
            )
            residual_ub = instance.Tensor(
                "float32",
                (tile,),
                name=f"residual_ub_{tile_index}",
                scope=tik.scope_ubuf,
            )
            output_ub = instance.Tensor(
                "float32",
                (tile,),
                name=f"output_ub_{tile_index}",
                scope=tik.scope_ubuf,
            )
            cached_index = instance.Scalar(
                "int32", name=f"cached_index_{tile_index}", init_value=-1
            )

            with instance.for_range(
                0, ROWS_PER_CORE, name=f"row_{tile_index}"
            ) as local_row:
                global_row = core_row_start + local_row
                with instance.if_scope(global_row < TOKENS):
                    parameter_index = instance.Scalar(
                        "int32",
                        name=f"parameter_index_{tile_index}",
                        init_value=indices_ub[local_row],
                    )
                    with instance.if_scope(parameter_index != cached_index):
                        parameter_offset = parameter_index * HIDDEN + col_start
                        instance.data_move(
                            gate_ub,
                            gate_gm[parameter_offset],
                            0,
                            1,
                            fp16_blocks,
                            0,
                            0,
                        )
                        cached_index.set_as(parameter_index)

                    row_offset = global_row * HIDDEN + col_start
                    instance.data_move(
                        residual_ub,
                        residual_gm[row_offset],
                        0,
                        1,
                        fp32_blocks,
                        0,
                        0,
                    )
                    instance.data_move(
                        other_ub,
                        other_gm[row_offset],
                        0,
                        1,
                        fp16_blocks,
                        0,
                        0,
                    )
                    instance.vec_mul(
                        128,
                        branch_ub,
                        gate_ub,
                        other_ub,
                        fp16_repeats,
                        8,
                        8,
                        8,
                    )
                    instance.vec_conv(
                        64,
                        "",
                        branch_fp32_ub,
                        branch_ub,
                        fp32_repeats,
                        8,
                        4,
                    )
                    instance.vec_add(
                        64,
                        output_ub,
                        residual_ub,
                        branch_fp32_ub,
                        fp32_repeats,
                        8,
                        8,
                        8,
                    )
                    instance.data_move(
                        output_gm[row_offset],
                        output_ub,
                        0,
                        1,
                        fp32_blocks,
                        0,
                        0,
                    )

    instance.BuildCCE(
        kernel_name=kernel_name,
        inputs=[residual_gm, gate_gm, other_gm, indices_gm],
        outputs=[output_gm],
        config={
            "dump_cce_code": True,
            "save_temp_cce_file": True,
            "enable_const_fold": False,
        },
        enable_l2=True,
    )
    return instance


@register_op_compute("h3_gate_residual_production")
@para_check.check_op_params(
    para_check.REQUIRED_INPUT,
    para_check.REQUIRED_INPUT,
    para_check.REQUIRED_INPUT,
    para_check.REQUIRED_INPUT,
    para_check.REQUIRED_OUTPUT,
    para_check.KERNEL_NAME,
)
def h3_gate_residual_production(
    residual,
    gate,
    other,
    indices,
    output,
    kernel_name="h3_gate_residual_production",
):
    _require("residual", residual, (TOKENS, HIDDEN), "float32")
    _require("gate", gate, (PARAM_ROWS, HIDDEN), "float16")
    _require("other", other, (TOKENS, HIDDEN), "float16")
    _require("indices", indices, (INDEX_TOKENS,), "int32")
    _require("output", output, (TOKENS, HIDDEN), "float32")
    return _build(kernel_name)
