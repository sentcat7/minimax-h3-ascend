from __future__ import annotations

import ast
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

SCRIPT = Path(__file__).parents[1] / "scripts" / "apply_legacy910_patches.py"
spec = importlib.util.spec_from_file_location("apply_legacy910_patches_r2", SCRIPT)
assert spec and spec.loader
patcher = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = patcher
spec.loader.exec_module(patcher)


CONV_SOURCE = '''# SPDX-License-Identifier: Apache-2.0
# 3D convolution for the MiniMax H3 visual VAE.
import torch.nn as nn
import torch.nn.functional as F


class BaseConv3d(nn.Conv3d):
    def __init__(self, padding_mode="zeros"):
        super().__init__(
            1,
            1,
            kernel_size=1,
            padding=0,
            padding_mode=padding_mode,
        )
        padding_mode = "constant" if padding_mode == "zeros" else padding_mode
        self.pad_mode = padding_mode

    def _apply_padding(self, x):
        if sum(self.padding) == 0:
            return x

        x = F.pad(
            x,
            (self.padding[2], self.padding[2], self.padding[1], self.padding[1], 0, 0),
            mode=self.pad_mode,
        )

        x = self._apply_temporal_padding(x)
        return x
'''

QWEN_SOURCE = '''        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            position_ids = position_ids[1:]

        hidden_states = inputs_embeds
'''

VAE_CNN_SOURCE = '''# SPDX-License-Identifier: Apache-2.0
import os

import torch.nn as nn
import torch.nn.functional as F

from .conv import BaseConv3d


class Downsample3D(nn.Module):
    def forward(self, x):
        if self.space_stride == 2:
            pad = (0, 1, 0, 1, 0, 0)
            x = F.pad(x, pad, mode=self.pad_mode)
        return self.conv(x)
'''

QWEN_VISION_SOURCE = '''from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

logger = init_logger(__name__)


class Attention:
    def packed(self, query, key, value, metadata):
        for start, stop in zip(
            metadata.cu_seqlens_host[:-1], metadata.cu_seqlens_host[1:]
        ):
            if start == stop:
                continue
            segment = F.scaled_dot_product_attention(
                query[start:stop].transpose(0, 1).unsqueeze(0),
                key[start:stop].transpose(0, 1).unsqueeze(0),
                value[start:stop].transpose(0, 1).unsqueeze(0),
                dropout_p=0.0,
            )
'''

DECODING_AUDIO_SOURCE = '''from collections.abc import Mapping
import torch

class MiniMaxH3DecodingStage:
    def forward(self, audio_latent, server_args):
''' + patcher._H3_AUDIO_WORLD_BROADCAST_OLD


def _load_inserted_conv_helper(source: str):
    module = ast.parse(source)
    node = next(
        item
        for item in module.body
        if isinstance(item, ast.FunctionDef)
        and item.name == "_legacy910_nd_for_spatial_reflect_pad"
    )
    namespace = {"os": os}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<helper>", "exec"), namespace)
    return namespace[node.name]


def _install_fake_npu_helper(monkeypatch: pytest.MonkeyPatch, cast) -> None:
    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.hardware_backend",
        "sglang.srt.hardware_backend.npu",
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    utils = ModuleType("sglang.srt.hardware_backend.npu.utils")
    utils.NPUACLFormat = SimpleNamespace(ACL_FORMAT_ND=2)
    utils.npu_format_cast = cast
    monkeypatch.setitem(sys.modules, utils.__name__, utils)


class _FakeTensor:
    def __init__(self, device_type: str, *, shape=(1, 2, 3), dtype="float32"):
        self.device = SimpleNamespace(type=device_type)
        self.shape = shape
        self.dtype = dtype


def test_vae_conv_patch_is_exact_idempotent_and_fails_on_drift() -> None:
    patched = patcher._patch_h3_vae_conv_source(CONV_SOURCE)
    assert patched.count("def _legacy910_nd_for_spatial_reflect_pad(") == 1
    assert patched.count("x = _legacy910_nd_for_spatial_reflect_pad(") == 1
    assert "npu_format_cast(x, NPUACLFormat.ACL_FORMAT_ND)" in patched
    assert 'padding_mode="zeros"' in patched
    assert "BaseConv3d owns all non-zero spatial/temporal padding" in patched
    assert "x = F.pad(x, spatial_padding, mode=self.pad_mode)" in patched
    assert patcher._patch_h3_vae_conv_source(patched) == patched
    with pytest.raises(RuntimeError, match="exactly one BaseConv3d"):
        patcher._patch_h3_vae_conv_source(
            CONV_SOURCE.replace("mode=self.pad_mode", "mode='reflect'")
        )


def test_vae_reflect_guard_bypasses_non_target_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    helper = _load_inserted_conv_helper(
        patcher._patch_h3_vae_conv_source(CONV_SOURCE)
    )
    monkeypatch.setenv("SGLANG_ASCEND_PROFILE", "legacy_910_d801")
    cpu = _FakeTensor("cpu")
    cuda = _FakeTensor("cuda")
    npu = _FakeTensor("npu")
    padding = (1, 1, 1, 1, 0, 0)
    assert helper(cpu, padding, "reflect") is cpu
    assert helper(cuda, padding, "reflect") is cuda
    assert helper(npu, padding, "constant") is npu
    assert helper(npu, (0, 0, 0, 0, 1, 1), "reflect") is npu
    monkeypatch.setenv("SGLANG_ASCEND_PROFILE", "other")
    assert helper(npu, padding, "reflect") is npu


def test_vae_reflect_guard_casts_acl_nd_and_checks_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    helper = _load_inserted_conv_helper(
        patcher._patch_h3_vae_conv_source(CONV_SOURCE)
    )
    calls = []

    def cast(tensor, acl_format):
        calls.append((tensor, acl_format))
        return tensor

    _install_fake_npu_helper(monkeypatch, cast)
    monkeypatch.setenv("SGLANG_ASCEND_PROFILE", "legacy_910_d801")
    tensor = _FakeTensor("npu")
    assert helper(tensor, (1, 1, 1, 1, 0, 0), "reflect") is tensor
    assert calls == [(tensor, 2)]

    def bad_cast(tensor, acl_format):
        return _FakeTensor("npu", shape=(9, 9, 9), dtype=tensor.dtype)

    _install_fake_npu_helper(monkeypatch, bad_cast)
    with pytest.raises(RuntimeError, match="changed tensor metadata"):
        helper(tensor, (1, 1, 1, 1, 0, 0), "reflect")


def test_vae_downsample_patch_reuses_acl_nd_helper_and_is_idempotent() -> None:
    patched = patcher._patch_h3_vae_downsample_source(VAE_CNN_SOURCE)
    assert (
        "from .conv import BaseConv3d, _legacy910_nd_for_spatial_reflect_pad"
        in patched
    )
    assert patched.count(
        "x = _legacy910_nd_for_spatial_reflect_pad(x, pad, self.pad_mode)"
    ) == 1
    assert patcher._patch_h3_vae_downsample_source(patched) == patched
    with pytest.raises(RuntimeError, match="exactly one Downsample3D"):
        patcher._patch_h3_vae_downsample_source(
            VAE_CNN_SOURCE.replace("mode=self.pad_mode", "mode='constant'")
        )


def test_qwen_position_ids_patch_is_targeted_and_idempotent() -> None:
    patched = patcher._patch_qwen3vl_position_ids_source(QWEN_SOURCE)
    assert patched.count("position_ids[1:].clone(") == 1
    assert "memory_format=torch.contiguous_format" in patched
    assert patcher._patch_qwen3vl_position_ids_source(patched) == patched
    with pytest.raises(RuntimeError, match="exactly one Qwen"):
        patcher._patch_qwen3vl_position_ids_source(
            QWEN_SOURCE.replace("position_ids[1:]", "position_ids[..., 1:]")
        )


def test_qwen_four_to_three_slice_reproduces_and_removes_offset_9216() -> None:
    position_ids = torch.arange(4 * 9216).reshape(4, 1, 9216)
    sliced = position_ids[1:]
    assert sliced.storage_offset() == 9216
    assert sliced.is_contiguous()
    assert sliced.contiguous().storage_offset() == 9216

    materialized = sliced.clone(memory_format=torch.contiguous_format)
    assert materialized.storage_offset() == 0
    assert materialized.is_contiguous()
    torch.testing.assert_close(materialized, sliced)


def test_qwen_vision_packed_segment_patch_is_targeted_and_idempotent() -> None:
    patched = patcher._patch_qwen_vl_vision_packed_segments_source(
        QWEN_VISION_SOURCE
    )
    assert patched.count("def _legacy910_zero_offset_packed_segment(") == 1
    assert "H3_910_QWEN_OFFSET_TRACE" in patched
    assert patched.count(
        "query_segment = _legacy910_zero_offset_packed_segment(query_segment)"
    ) == 1
    assert patcher._patch_qwen_vl_vision_packed_segments_source(patched) == patched
    with pytest.raises(RuntimeError, match="exactly one Qwen vision"):
        patcher._patch_qwen_vl_vision_packed_segments_source(
            QWEN_VISION_SOURCE.replace("query[start:stop]", "query[:]")
        )


def test_qwen_vision_zero_offset_helper_only_materializes_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patched = patcher._patch_qwen_vl_vision_packed_segments_source(
        QWEN_VISION_SOURCE
    )
    module = ast.parse(patched)
    node = next(
        item
        for item in module.body
        if isinstance(item, ast.FunctionDef)
        and item.name == "_legacy910_zero_offset_packed_segment"
    )
    namespace = {"os": os, "torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<helper>", "exec"), namespace)
    helper = namespace[node.name]

    class FakeSegment:
        def __init__(self, device_type: str, offset: int):
            self.device = SimpleNamespace(type=device_type)
            self._offset = offset
            self.clone_calls = 0

        def storage_offset(self):
            return self._offset

        def clone(self, *, memory_format):
            assert memory_format is torch.contiguous_format
            self.clone_calls += 1
            return FakeSegment(self.device.type, 0)

    monkeypatch.setenv("SGLANG_ASCEND_PROFILE", "legacy_910_d801")
    cpu = FakeSegment("cpu", 9216)
    zero = FakeSegment("npu", 0)
    shifted = FakeSegment("npu", 9216)
    assert helper(cpu) is cpu
    assert helper(zero) is zero
    materialized = helper(shifted)
    assert materialized.storage_offset() == 0
    assert shifted.clone_calls == 1


def test_vae_attention_patch_is_targeted_and_idempotent() -> None:
    source = '''# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

_FORCE_ROCM_MATH_SDPA = False


def _sdpa_attention(query, key, value):
    context = sdpa_kernel([SDPBackend.MATH]) if _FORCE_ROCM_MATH_SDPA else nullcontext()
    with context:
        return F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=0.0,
        ).transpose(1, 2)
'''
    patched = patcher._patch_h3_vae_attention_source(source)
    assert "def _legacy910_vae_math_attention(" in patched
    assert 'os.getenv("SGLANG_ASCEND_PROFILE") == "legacy_910_d801"' in patched
    assert 'query.device.type == "npu"' in patched
    assert patched.count("F.scaled_dot_product_attention(") == 1
    assert patcher._patch_h3_vae_attention_source(patched) == patched


def test_vae_math_attention_matches_torch_reference_on_cpu() -> None:
    namespace = {"os": os, "torch": torch}
    exec(patcher._H3_VAE_ATTENTION_SDPA_NEW, namespace)
    q, k, v = (
        torch.randn(2, 9, 4, 8, dtype=torch.float16) for _ in range(3)
    )
    actual = namespace["_legacy910_vae_math_attention"](q, k, v)
    scores = torch.matmul(
        q.transpose(1, 2), k.transpose(1, 2).transpose(-1, -2)
    ) * (8 ** -0.5)
    expected = torch.matmul(
        torch.softmax(scores, dim=-1), v.transpose(1, 2)
    ).transpose(1, 2).contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.is_contiguous()
    assert actual.storage_offset() == 0


def _vae_swiglu_source() -> str:
    return '''# SPDX-License-Identifier: Apache-2.0
import math

import torch
import torch.nn as nn
from diffusers.utils import logging

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class FeedForward(nn.Module):
    def __init__(self, use_gated=True, activation_fn="silu"):
        self.silu_and_mul = (
            SiluAndMul()
            if use_gated and activation_fn == "silu" and current_platform.is_npu()
            else None
        )

        self._compile_forward_enabled = _env_flag(
            "MINIMAX_H3_VAE_DECODER_VIT_FF_TORCH_COMPILE", "0"
        )

    def _forward_impl(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.use_gated:
            if (
                isinstance(self.act_fn, nn.SiLU)
                and (current_platform.is_cuda() or current_platform.is_rocm())
                and hidden_states.dtype in (torch.float16, torch.bfloat16)
                and hidden_states.is_contiguous()
                and hidden_states.shape[-1] % 32 == 0
            ):
                hidden_states = silu_and_mul_with_activation_rounding(hidden_states)
            elif self.silu_and_mul is not None:
                hidden_states = self.silu_and_mul(hidden_states)
            else:
                gate, hidden_states = hidden_states.chunk(2, dim=-1)
                hidden_states = self.act_fn(gate).mul_(hidden_states)
        return hidden_states
'''


def test_vae_swiglu_patch_is_targeted_fail_closed_and_idempotent() -> None:
    source = _vae_swiglu_source()
    patched = patcher._patch_h3_vae_swiglu_source(source)
    assert "def _legacy910_vae_unfused_silu_and_mul(" in patched
    assert 'hidden_states.device.type == "npu"' in patched
    assert 'os.getenv("SGLANG_ASCEND_PROFILE") == "legacy_910_d801"' in patched
    assert 'os.getenv("SGLANG_ASCEND_PROFILE") != "legacy_910_d801"' in patched
    assert "torch.ops.aten.sigmoid.default(gate)" in patched
    assert "torch.ops.aten.mul.Tensor(activated_gate, value)" in patched
    assert "and isinstance(self.act_fn, nn.SiLU)" in patched
    assert patcher._H3_VAE_SWIGLU_FACTORY_OLD not in patched
    assert patcher._H3_VAE_SWIGLU_COMPILE_OLD not in patched
    assert patcher._patch_h3_vae_swiglu_source(patched) == patched
    with pytest.raises(RuntimeError, match="SiluAndMul factory"):
        patcher._patch_h3_vae_swiglu_source(source.replace("SiluAndMul()", "Other()"))


def test_vae_unfused_swiglu_matches_silu_reference_on_cpu() -> None:
    namespace = {"torch": torch}
    exec(patcher._H3_VAE_SWIGLU_HELPER, namespace)
    helper = namespace["_legacy910_vae_unfused_silu_and_mul"]
    hidden = torch.randn(2, 17, 32, dtype=torch.float16)
    gate, value = hidden.chunk(2, dim=-1)
    expected = torch.nn.functional.silu(gate) * value
    actual = helper(hidden)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.is_contiguous()
    assert actual.storage_offset() == 0
    with pytest.raises(RuntimeError, match="requires FP16"):
        helper(hidden.float())
    with pytest.raises(RuntimeError, match="even gated last dimension"):
        helper(torch.randn(2, 17, 31, dtype=torch.float16))
    with pytest.raises(RuntimeError, match="contiguous zero-offset"):
        helper(torch.randn(2, 17, 32, dtype=torch.float16).transpose(0, 1))
    shifted = torch.randn(34, dtype=torch.float16)[2:]
    assert shifted.is_contiguous() and shifted.storage_offset() == 2
    with pytest.raises(RuntimeError, match="contiguous zero-offset"):
        helper(shifted)


def test_h3_audio_owner_patch_removes_world_tensor_broadcast() -> None:
    patched = patcher._patch_h3_audio_owner_only_source(DECODING_AUDIO_SOURCE)
    assert "broadcast_tensor_dict(audio_payload" not in patched
    assert "owner_status = world_group.broadcast_object" in patched
    assert "torch.isfinite(latent_diag).all().item()" in patched
    assert "torch.isfinite(waveform_diag).all().item()" in patched
    assert "[H3-AUDIO-DIAG] latent" in patched
    assert "[H3-AUDIO-DIAG] waveform" in patched
    assert "audio_latent.new_empty" in patched
    assert "rank 0 materializes/saves the final OutputBatch" in patched
    assert patcher._patch_h3_audio_owner_only_source(patched) == patched


def test_vae_decode_stack_tiling_can_be_enabled_without_encoder_stack() -> None:
    source = '''        stack_tiling = self.stack_tiling and not (
            self.training and getattr(self.decoder, "mask_enabled", False)
        )
'''
    patched = patcher._patch_h3_vae_decode_stack_tiling_source(source)
    assert 'os.environ.get(\n            "H3_VAE_DECODE_STACK_TILING"' in patched
    assert "stack_tiling = self.stack_tiling" in patched
    assert "self.encoder" not in patched
    assert patcher._patch_h3_vae_decode_stack_tiling_source(patched) == patched


def test_vae_decode_stack_tiling_patch_fails_closed_on_source_drift() -> None:
    with pytest.raises(RuntimeError, match="decode stack-tiling marker"):
        patcher._patch_h3_vae_decode_stack_tiling_source(
            "        stack_tiling = always_batch_tiles\n"
        )


def test_final_latent_snapshot_is_opt_in_rank0_atomic_and_idempotent() -> None:
    source = '''import functools
from collections.abc import Mapping
from contextlib import nullcontext
import torch

class MiniMaxH3DecodingStage(DecodingStage):
    def forward(self, batch, server_args):
        visual_latent = batch.latents
        audio_latent = batch.audio_latents
        if audio_latent.ndim != 3:
            raise ValueError(
                "batch.audio_latents must be [audio_channel, latent_dim, T]"
            )
'''
    patched = patcher._patch_h3_final_latent_snapshot_source(source)
    assert 'os.environ.get("H3_SAVE_FINAL_LATENTS_DIR")' in patched
    assert "world_group.rank_in_group != 0" in patched
    assert "refusing to overwrite H3 final latent artifact" in patched
    assert 'if request_id == "unknown-request":' in patched
    assert "os.replace(temp_path, final_path)" in patched
    assert '"schema": "minimax-h3-final-latents/v1"' in patched
    assert "visual_latent.detach().to(\"cpu\").clone()" in patched
    assert "audio_latent.detach().to(\"cpu\").clone()" in patched
    assert patched.index("_maybe_save_h3_final_latents(\n            batch") > patched.index(
        "if audio_latent.ndim != 3"
    )
    assert patcher._patch_h3_final_latent_snapshot_source(patched) == patched


def test_final_latent_snapshot_patch_fails_closed_on_source_drift() -> None:
    source = '''import functools
from collections.abc import Mapping
from contextlib import nullcontext
import torch

class MiniMaxH3DecodingStage(DecodingStage):
    pass
'''
    with pytest.raises(RuntimeError, match="final latent call marker"):
        patcher._patch_h3_final_latent_snapshot_source(source)


def test_offload_copy_profiler_is_opt_in_and_idempotent() -> None:
    source = '''import bisect
import torch

class LayerwiseOffloadManager:
    def prefetch_layer(self, layer_idx):
        if layer_idx not in self._consolidated_cpu_weights:
            return
        if self.copy_stream is not None:
            pass
        self._gpu_layers.add(layer_idx)

    @torch.compiler.disable
    def release_layer(self, layer_idx):
        pass
'''
    patched = patcher._patch_h3_offload_copy_profiler_source(source)
    assert 'os.environ.get("H3_OFFLOAD_COPY_PROFILE", "0") == "1"' in patched
    assert patched.count("torch.get_device_module().synchronize()") == 2
    assert "[H3-OFFLOAD-COPY]" in patched
    assert "h3_profile_bytes = sum(" in patched
    assert patcher._patch_h3_offload_copy_profiler_source(patched) == patched


def test_offload_copy_profiler_fails_closed_on_source_drift() -> None:
    with pytest.raises(RuntimeError, match="offload profiler markers"):
        patcher._patch_h3_offload_copy_profiler_source(
            "import bisect\nclass LayerwiseOffloadManager: pass\n"
        )


def _exact_gemm_offload_fixture() -> str:
    return '''import os
import re
import torch

logger = init_logger(__name__)

class LayerwiseOffloadManager:
    def _initialize_layer_weights(self) -> None:
        self._named_parameters = dict(self.model.named_parameters())
        self._named_buffers = dict(self.model.named_buffers())

        layer_groups = {}
        for layer_idx, dtype_to_params in layer_groups.items():
            self._consolidated_cpu_weights[layer_idx] = {}
            self._strided_cpu_weights[layer_idx] = {}
            self._weight_metadata[layer_idx] = {}

            for dtype, weights in dtype_to_params.items():
                contiguous_weights = []
                for name, weight in weights:
                    local_weight = self._to_local_tensor(weight)
                    if local_weight.is_contiguous():
                        contiguous_weights.append((name, weight, local_weight))
                        continue

                cpu_buffer = torch.empty(1)
                self._consolidated_cpu_weights[layer_idx][dtype] = cpu_buffer

    def _finalize_initialization(self) -> None:
        pass

    def prefetch_layer(self, layer_idx):
        with ctx:
            for name, meta in self._weight_metadata[layer_idx].items():
                target = self.get_target_with_name(name)
                if meta.get("preserve_strides", False):
                    pass
'''


def _exact_gemm_linear_fixture() -> str:
    return '''from abc import abstractmethod

import torch

logger = init_logger(__name__)

class LinearBase:
    def __init__(self, params_dtype, quant_config, prefix):
        self.params_dtype = params_dtype
        self.quant_config = quant_config
        self.prefix = prefix
        if quant_config is None:
            self.quant_method = make_unquantized()

class ColumnParallelLinear(LinearBase):
    def forward(self, input_):
        bias = self.bias if not self.skip_bias_add else None
        assert self.quant_method is not None
        output_parallel = self.quant_method.apply(self, input_, bias)
        if self.gather_output:
            output = gather(output_parallel)
        else:
            output = output_parallel
        return output, None

class MergedColumnParallelLinear(ColumnParallelLinear):
    pass

class RowParallelLinear(LinearBase):
    def forward(self, input_):
        if self.input_is_parallel:
            input_parallel = input_
        else:
            input_parallel = input_.contiguous()
        assert self.quant_method is not None
        bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        output_parallel = self.quant_method.apply(self, input_parallel, bias=bias_)
        if self.reduce_results and self.tp_size > 1:
            output = tensor_model_parallel_all_reduce(output_parallel)
        else:
            output = output_parallel
        return output, None
'''


def test_exact_gemm_layout_patches_are_strict_idempotent_and_parseable() -> None:
    offload_source = _exact_gemm_offload_fixture()
    offload_patched = patcher._patch_h3_exact_gemm_layout_offload_source(
        offload_source
    )
    assert "_H3_910_EXACT_GEMM_LAYOUT_SPECS" in offload_patched
    assert '"_h3_910_exact_gemm_layout"' in offload_patched
    assert "self._h3_910_exact_gemm_layouts[name]" in offload_patched
    assert "h3_exact_layout = self._h3_910_exact_gemm_layouts.get(name)" in offload_patched
    assert "tensor.transpose(0, 1).contiguous()" in offload_patched
    assert "[H3-EXACT-GEMM-LAYOUT]" in offload_patched
    assert "h3_exact_layout_count += 1" in offload_patched
    assert (
        patcher._patch_h3_exact_gemm_layout_offload_source(offload_patched)
        == offload_patched
    )
    ast.parse(offload_patched)

    linear_source = _exact_gemm_linear_fixture()
    linear_patched = patcher._patch_h3_exact_gemm_layout_linear_source(linear_source)
    assert "import os" in linear_patched
    assert "_h3_910_exact_gemm_matmul" in linear_patched
    assert "_H3_910_EXACT_GEMM_DISPATCH_COUNTS" in linear_patched
    assert "[H3-EXACT-GEMM-DISPATCH]" in linear_patched
    assert linear_patched.count("h3_exact_output =") == 2
    assert "output = torch.matmul(input_, layer.weight)" in linear_patched
    assert (
        patcher._patch_h3_exact_gemm_layout_linear_source(linear_patched)
        == linear_patched
    )
    ast.parse(linear_patched)


def test_exact_gemm_layout_linear_helper_matches_bias_free_linear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patched = patcher._patch_h3_exact_gemm_layout_linear_source(
        _exact_gemm_linear_fixture()
    )
    logger = SimpleNamespace(info=lambda *_args, **_kwargs: None)
    method_type = type(
        "UnquantizedLinearMethod",
        (),
        {"apply": lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("generic apply consumed a tagged exact weight")
        )},
    )
    namespace = {
        "init_logger": lambda _name: logger,
        "make_unquantized": method_type,
        "gather": lambda value: value,
        "tensor_model_parallel_all_reduce": lambda value: value,
    }
    exec(compile(patched, "linear.py", "exec"), namespace)
    monkeypatch.setenv("H3_910_EXACT_GEMM_LAYOUT", "1")
    original_weight = torch.randn(7, 5, dtype=torch.float16)
    transformed_weight = torch.nn.Parameter(
        original_weight.transpose(0, 1).contiguous(), requires_grad=False
    )
    transformed_weight._h3_910_exact_gemm_layout = "transposed_nd"
    layer = namespace["MergedColumnParallelLinear"].__new__(
        namespace["MergedColumnParallelLinear"]
    )
    layer.prefix = "blocks.24.attn.qkv_proj"
    layer.weight = transformed_weight
    layer.quant_config = None
    layer.quant_method = method_type()
    layer.output_size_per_partition = 7
    layer.output_partition_sizes = [3, 4]
    layer.gather_output = False
    layer.bias = None
    layer.skip_bias_add = False
    x = torch.randn(11, 5, dtype=torch.float16)
    actual = namespace["_h3_910_exact_gemm_matmul"](layer, x, None)
    expected = torch.nn.functional.linear(x, original_weight)
    assert torch.equal(actual, expected)
    inherited, inherited_bias = layer.forward(x)
    assert inherited_bias is None
    assert torch.equal(inherited, expected)
    assert namespace["_H3_910_EXACT_GEMM_DISPATCH_COUNTS"][(11, "attn.qkv_proj")] == 2

    offset_input_backing = torch.empty(12, 5, dtype=torch.float16)
    offset_input = offset_input_backing[1:]
    assert offset_input.is_contiguous()
    assert offset_input.storage_offset() == 5
    with pytest.raises(RuntimeError, match=r"input_offset=5 .*weight_offset=0"):
        namespace["_h3_910_exact_gemm_matmul"](layer, offset_input, None)

    offset_weight_backing = torch.empty(
        transformed_weight.numel() + 16, dtype=torch.float16
    )
    offset_weight_view = offset_weight_backing[16:].view_as(transformed_weight)
    offset_weight_view.copy_(transformed_weight)
    offset_weight = torch.nn.Parameter(offset_weight_view, requires_grad=False)
    offset_weight._h3_910_exact_gemm_layout = "transposed_nd"
    layer.weight = offset_weight
    assert layer.weight.is_contiguous()
    assert layer.weight.storage_offset() == 16
    aligned_offset_output = namespace["_h3_910_exact_gemm_matmul"](
        layer, x, None
    )
    assert torch.equal(aligned_offset_output, expected)

    unaligned_weight_backing = torch.empty(
        transformed_weight.numel() + 1, dtype=torch.float16
    )
    unaligned_weight_view = unaligned_weight_backing[1:].view_as(
        transformed_weight
    )
    unaligned_weight_view.copy_(transformed_weight)
    unaligned_weight = torch.nn.Parameter(
        unaligned_weight_view, requires_grad=False
    )
    unaligned_weight._h3_910_exact_gemm_layout = "transposed_nd"
    layer.weight = unaligned_weight
    assert layer.weight.storage_offset() == 1
    with pytest.raises(
        RuntimeError,
        match=r"input_offset=0 .*weight_offset=1 weight_offset_bytes=2",
    ):
        namespace["_h3_910_exact_gemm_matmul"](layer, x, None)
    layer.weight = transformed_weight

    layer.prefix = "token_refiner.blocks.0.attn.qkv_proj"
    with pytest.raises(RuntimeError, match="unexpected prefix"):
        namespace["_h3_910_exact_gemm_matmul"](layer, x, None)
    del transformed_weight._h3_910_exact_gemm_layout
    layer.prefix = "token_refiner.blocks.0.attn.qkv_proj"
    assert namespace["_h3_910_exact_gemm_matmul"](layer, x, None) is None
    layer.prefix = "blocks.24.attn.qkv_proj"
    with pytest.raises(RuntimeError, match="layout marker missing"):
        namespace["_h3_910_exact_gemm_matmul"](layer, x, None)

    row_weight = torch.nn.Parameter(
        original_weight.transpose(0, 1).contiguous(), requires_grad=False
    )
    row_weight._h3_910_exact_gemm_layout = "transposed_nd"
    row = namespace["RowParallelLinear"].__new__(namespace["RowParallelLinear"])
    row.prefix = "blocks.24.mlp.fc2"
    row.weight = row_weight
    row.quant_config = None
    row.quant_method = method_type()
    row.output_size_per_partition = 7
    row.input_is_parallel = True
    row.reduce_results = True
    row.tp_rank = 0
    row.tp_size = 1
    row.bias = None
    row.skip_bias_add = False
    row_output, row_bias = row.forward(x)
    assert row_bias is None
    assert torch.equal(row_output, expected)
    assert namespace["_H3_910_EXACT_GEMM_DISPATCH_COUNTS"][(11, "mlp.fc2")] == 1


def test_exact_gemm_layout_patches_fail_closed_on_source_drift() -> None:
    with pytest.raises(RuntimeError, match="offload weight anchor"):
        patcher._patch_h3_exact_gemm_layout_offload_source(
            _exact_gemm_offload_fixture().replace(
                "local_weight = self._to_local_tensor(weight)",
                "local_weight = fetch_weight(weight)",
            )
        )
    with pytest.raises(RuntimeError, match="linear column anchor"):
        patcher._patch_h3_exact_gemm_layout_linear_source(
            _exact_gemm_linear_fixture().replace(
                "output_parallel = self.quant_method.apply(self, input_, bias)",
                "output_parallel = project(input_)",
            )
        )


def test_h3_usp_profiler_is_targeted_idempotent_and_fail_closed() -> None:
    source = '''def _minimax_h3_attention_core_impl(attention, q, k, v, ulysses_active):
    if ulysses_active:
        q, k, v = _usp_input_all_to_all_packed_qkv(q, k, v)
    out = attention._attention_impl.forward_varlen(q, k, v)
    if ulysses_active:
        out = _usp_output_all_to_all(out[None], head_dim=2)[0]
    return out
'''
    patched = patcher._patch_h3_usp_profile_source(source)
    assert 'tracker.profile_key(attention.prefix, "usp_input_all_to_all")' in patched
    assert 'tracker.profile_key(attention.prefix, "usp_output_all_to_all")' in patched
    assert patcher._patch_h3_usp_profile_source(patched) == patched
    with pytest.raises(RuntimeError, match="USP profiler markers"):
        patcher._patch_h3_usp_profile_source(source.replace("out[None]", "out.unsqueeze(0)"))


def test_h3_manifest_filter_forward_is_targeted_idempotent_and_fail_closed() -> None:
    source = '''    if manifest_requested:
        loaded = maybe_load_h3_tp8_manifest_component(
            model, component=manifest_component
        )
        if loaded is None:
            raise RuntimeError("H3 TP8 manifest request unexpectedly fell back")
'''
    patched = patcher._patch_h3_manifest_filter_forward_source(source)
    assert "checkpoint_key_filter=checkpoint_key_filter" in patched
    assert patcher._patch_h3_manifest_filter_forward_source(patched) == patched
    with pytest.raises(RuntimeError, match="filter-forward marker"):
        patcher._patch_h3_manifest_filter_forward_source(
            source.replace("component=manifest_component", "component=component_name")
        )


def test_h3_adaln_rebuild_casts_checkpoint_shards_to_runtime_dtype() -> None:
    source = '''        tp_size = get_tp_world_size()
        tp_rank = get_tp_rank() if tp_size > 1 else 0

        with ExitStack() as stack:
            handles = [
                stack.enter_context(safe_open(f, framework="pt", device=str(device)))
                for f in self.weight_files
            ]
            index = {name: h for h in handles for name in h.keys()}

            def read_shard(name: str, out_features: int) -> torch.Tensor:
                if tp_size == 1:
                    return index[name].get_tensor(name)
                shard = out_features // tp_size
                start = tp_rank * shard
                return index[name].get_slice(name)[start : start + shard]
'''
    patched = patcher._patch_h3_adaln_rebuild_dtype_source(source)
    assert "compute_dtype = slots[0][2].dtype" in patched
    assert "return tensor.to(dtype=compute_dtype)" in patched
    assert patcher._patch_h3_adaln_rebuild_dtype_source(patched) == patched
    with pytest.raises(RuntimeError, match="rebuild dtype marker"):
        patcher._patch_h3_adaln_rebuild_dtype_source(
            source.replace("get_tp_world_size()", "tp_world_size()")
        )


def test_h3_dit_step_context_is_targeted_idempotent_and_fail_closed() -> None:
    source = '''from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

def _forward_dit(self, model, call_kwargs, step_index, *, batch):
        with set_forward_context(
            current_timestep=step_index,
            attn_metadata=None,
            forward_batch=batch,
        ):
            runner = self._maybe_get_bcg_runner(model)
            if runner is None:
                return model(**call_kwargs)
            return self._bcg_run(runner, call_kwargs, model)
'''
    patched = patcher._patch_h3_dit_step_context_source(source)
    assert "get_rank_work_tracker" in patched
    assert "get_rank_work_tracker().step_context(step_index)" in patched
    assert patcher._patch_h3_dit_step_context_source(patched) == patched
    with pytest.raises(RuntimeError, match="step-context marker"):
        patcher._patch_h3_dit_step_context_source(
            source.replace("return model(**call_kwargs)", "return model.forward(**call_kwargs)")
        )


def test_h3_denoise_hbm_gate_is_collective_exact_and_idempotent() -> None:
    source = '''from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

_REF2VA_VIDEO_CHAINS = {
    "video.reference_preserve",
}

class Stage:
    def _forward_dit(self, model, call_kwargs, step_index, *, batch):
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            set_forward_context,
        )

        with (
            set_forward_context(
                current_timestep=step_index,
                attn_metadata=None,
                forward_batch=batch,
            ),
            get_rank_work_tracker().step_context(step_index),
        ):
            runner = self._maybe_get_bcg_runner(model)
            if runner is None:
                return model(**call_kwargs)
            return self._bcg_run(runner, call_kwargs, model)
'''
    patched = patcher._patch_h3_denoise_hbm_gate_source(source)
    for marker in (
        'os.getenv("H3_910_DENOISE_HBM_GATE", "0") != "1"',
        '"H3_910_DENOISE_WORKSPACE_BYTES"',
        '"H3_910_DENOISE_SAFETY_BYTES"',
        '"H3_910_DENOISE_MAX_PACKED_ROWS"',
        "torch.npu.mem_get_info()",
        "get_tp_group().cpu_group",
        "dist.ReduceOp.MIN",
        "dist.ReduceOp.MAX",
        'diagnostic("h3.denoise_hbm_gate"',
        "if step_index == 0:",
        "_h3_denoise_hbm_gate(call_kwargs)",
    ):
        assert marker in patched
    assert "text/image/audio rows exceed packed sequence length" in patched
    assert "prompt_embeds rows must equal packed text rows" in patched
    assert patcher._patch_h3_denoise_hbm_gate_source(patched) == patched


def test_h3_denoise_hbm_gate_fails_closed_on_partial_or_drifted_source() -> None:
    with pytest.raises(RuntimeError, match="partial MiniMax H3 denoise HBM gate"):
        patcher._patch_h3_denoise_hbm_gate_source(
            '"h3.denoise_hbm_gate"\nH3_910_DENOISE_HBM_GATE\n'
        )
    with pytest.raises(RuntimeError, match="HBM gate helper marker"):
        patcher._patch_h3_denoise_hbm_gate_source(
            "from collections.abc import Mapping\nimport torch\n"
        )


def test_h3_denoise_boundary_trace_is_opt_in_exact_and_idempotent() -> None:
    source = '''from __future__ import annotations

import os
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Callable

import torch

def _diagnostic_tensor_stats(tensor: torch.Tensor) -> dict[str, Any]:
    return {"shape": list(tensor.shape)}

@torch.inference_mode()
def _minimax_h3_update_target_rows_(
    state: torch.Tensor,
):
    pass

def minimax_h3_denoise_loop():
    audio_telemetry = None
    if os.getenv("H3_AUDIO_DENOISE_TELEMETRY", "0") == "1":
        audio_telemetry = {"steps": []}
    for step in range(num_steps):
        step_cm = step_profiler(step) if step_profiler is not None else nullcontext()
        with step_cm:
            s_v = sigmas_video[step]
            s_a = sigmas_audio[step]
            with torch.inference_mode():
                mv_video_t = v_video.float()
                mv_audio_t = v_audio[audio_target_slice].float()
                audio_velocity_stats = (
                    _diagnostic_tensor_stats(mv_audio_t)
                    if audio_telemetry is not None
                    else None
                )

                video_target = video_rows[video_target_slice]
                audio_target = audio_rows[audio_target_slice]
                if audio_telemetry is not None:
                    audio_telemetry["steps"].append(
                        {
                            "step": int(step),
                            "video_sigma": float(s_v),
                            "audio_sigma": float(s_a),
                            "audio_velocity": audio_velocity_stats,
                            "audio_target_after": _diagnostic_tensor_stats(audio_target),
                        }
                    )
            if on_step is not None:
                on_step(step, video_rows, audio_rows)

    return video_rows, audio_rows
'''
    patched = patcher._patch_h3_denoise_boundary_trace_source(source)
    assert "import hashlib" in patched
    assert "_h3_boundary_tensor_digest" in patched
    assert 'os.getenv("H3_DENOISE_BOUNDARY_TRACE", "0") == "1"' in patched
    assert '"initial_video_input"' in patched
    assert '"video_velocity"' in patched
    assert '"video_target_after"' in patched
    assert '"h3.denoise_boundary_trace"' in patched
    assert patcher._patch_h3_denoise_boundary_trace_source(patched) == patched


def test_h3_denoise_boundary_trace_fails_closed_on_source_drift() -> None:
    with pytest.raises(RuntimeError, match="trace import marker"):
        patcher._patch_h3_denoise_boundary_trace_source("import sys\n")


def test_h3_dit_forward_snapshot_is_exact_opt_in_and_idempotent() -> None:
    source = '''from __future__ import annotations

import os
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Callable

import torch

@torch.inference_mode()
def _minimax_h3_update_target_rows_(
    state: torch.Tensor,
):
    pass

def minimax_h3_denoise_loop(
    *,
    on_step: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None,
    step_profiler: Callable[[int], AbstractContextManager] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    for step in range(num_steps):
        step_cm = step_profiler(step) if step_profiler is not None else nullcontext()
        with step_cm:
            s_v = sigmas_video[step]
            s_a = sigmas_audio[step]
            fk = positive.forward_kwargs(
                video_rows=video_rows,
                audio_rows=audio_rows,
                step_timesteps=timestep_plan[step],
            )
            with torch.inference_mode():
                mv_video_t = v_video.float()
                mv_audio_t = v_audio[audio_target_slice].float()
                # The in-place scheduler update reuses both velocity tensors
                audio_velocity_stats = None
                if audio_telemetry is not None:
                    audio_telemetry["steps"].append(
                        {
                            "step": int(step),
                            "video_sigma": float(s_v),
                            "audio_sigma": float(s_a),
                            "audio_velocity": audio_velocity_stats,
                            "audio_target_after": _diagnostic_tensor_stats(audio_target),
                        }
                    )
    return video_rows, audio_rows
'''
    patched = patcher._patch_h3_dit_forward_snapshot_source(source)
    for marker in (
        '"minimax-h3-dit-forward-snapshot/v1"',
        'os.getenv("H3_DIT_FORWARD_SNAPSHOT_DIR", "")',
        'os.getenv("H3_DIT_FORWARD_SNAPSHOT_STEP", "0")',
        "_h3_snapshot_cpu_clone",
        "_h3_write_forward_snapshot",
        '"raw_video_velocity"',
        '"raw_audio_velocity"',
        '"video_target_after"',
        "allow_forward_snapshot",
        "snapshot_request_id",
        "os.replace(temporary, target)",
        "snapshot_keys = tuple(sorted(fk))",
    ):
        assert marker in patched
    assert patcher._patch_h3_dit_forward_snapshot_source(patched) == patched


def test_h3_dit_forward_snapshot_stage_skips_warmup() -> None:
    source = '''                    step_profiler=partial(
                        self._profile_denoising_step,
                        batch=batch,
                    ),
                )
'''
    patched = patcher._patch_h3_dit_snapshot_stage_source(source)
    assert "snapshot_request_id=str(batch.request_id)" in patched
    assert "allow_forward_snapshot=not batch.is_warmup" in patched
    assert patcher._patch_h3_dit_snapshot_stage_source(patched) == patched


def test_h3_dit_forward_snapshot_fails_closed_on_source_drift() -> None:
    with pytest.raises(RuntimeError, match="snapshot import marker"):
        patcher._patch_h3_dit_forward_snapshot_source("import sys\n")
    with pytest.raises(RuntimeError, match="snapshot stage call marker"):
        patcher._patch_h3_dit_snapshot_stage_source("unrelated()\n")


def test_h3_dit_outer_step_profile_is_targeted_idempotent_and_fail_closed() -> None:
    source = '''        with tracker.host_timed("dit.embed_total"), tracker.timed("dit.embed_total"):
            embed()
        with tracker.host_timed("dit.final_layer"), tracker.timed("dit.final_layer"):
            final()
        with tracker.host_timed("dit.output_postprocess"), tracker.timed(
            "dit.output_postprocess"
        ):
            postprocess()
'''
    patched = patcher._patch_h3_dit_outer_step_profile_source(source)
    for name in ("dit.embed_total", "dit.final_layer", "dit.output_postprocess"):
        assert f'tracker.step_timed("{name}")' in patched
    assert patcher._patch_h3_dit_outer_step_profile_source(patched) == patched
    with pytest.raises(RuntimeError, match="outer step-profile marker"):
        patcher._patch_h3_dit_outer_step_profile_source(
            source.replace("dit.final_layer", "dit.final")
        )


def test_h3_block_gap_profile_is_exact_idempotent_and_fail_closed() -> None:
    source = '''class MiniMaxH3DiTBlock:
    def forward(self, x, *, adaln_input, adaln_params=None):
        if adaln_params is None:
            if self.adaln_proj is None:
                raise ValueError("MiniMax H3 AdaLN cache parameters are required")
            adaln_params = self.adaln_proj(adaln_input)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = adaln_params
        # Cache-DiT retains the inputs to its Fn and Mn block ranges. Only the
        # first gated residual writes to that tensor; the second one operates on
        # a block-local buffer.
        residual_dtype = (
            _FP32_DTYPE if _use_legacy910_fp32_residual() else _BF16_DTYPE
        )
        residual = x.to(dtype=residual_dtype, copy=False)
        h = self.norm1(residual)
        h = _modulate_scale_shift(
            h, shift_msa, scale_msa, combined_indices, dtype=_BF16_DTYPE
        )
        h = self.attn(
            h,
            rope_cache=rope_cache,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            ulysses_active=ulysses_active,
            ring_active=ring_active,
        )
        x = _modulate_gate(
            residual,
            gate_msa,
            h,
            combined_indices,
            dtype=residual_dtype,
            allow_inplace=not self.preserve_input_for_cache_dit,
        )

        residual = x
        h = self.norm2(x)
        h = _modulate_scale_shift(
            h, shift_mlp, scale_mlp, combined_indices, dtype=_BF16_DTYPE
        )
        h = self.mlp(h)
        # `residual` is block-local here (see above), so this stays in-place
        # even while Cache-DiT is attached.
        return _modulate_gate(
            residual,
            gate_mlp,
            h,
            combined_indices,
            dtype=residual_dtype,
        )
'''
    patched = patcher._patch_h3_block_gap_profile_source(source)
    for name in (
        "adaln_proj",
        "residual_cast",
        "norm1",
        "modulate_msa",
        "gate_msa",
        "norm2",
        "modulate_mlp",
        "gate_mlp",
    ):
        assert f'tracker.profile_key(self.prefix, "{name}")' in patched
    assert "out = _modulate_gate(" in patched
    assert patched.rstrip().endswith("return out")
    assert patcher._patch_h3_block_gap_profile_source(patched) == patched
    with pytest.raises(RuntimeError, match="block-gap profiler marker"):
        patcher._patch_h3_block_gap_profile_source(
            source.replace("h = self.norm1(residual)", "h = norm1(residual)")
        )


def test_h3_modulation_inner_profile_is_targeted_idempotent_and_fail_closed() -> None:
    source = '''_FP32_DTYPE = torch.float32

def _modulate_scale_shift(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Apply indexed affine modulation, reusing disposable CUDA BF16 input."""
    return (
        x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)
    ).to(dtype)


def _modulate_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
    *,
    dtype: torch.dtype,
    allow_inplace: bool = True,
) -> torch.Tensor:
    return (x + gate.index_select(0, indices) * other).to(dtype)


def _silu_mul(
    hidden,
):
    return hidden


class MiniMaxH3DiTBlock:
    def forward(self, h, residual, combined_indices):
        with tracker.timed(tracker.profile_key(self.prefix, "modulate_msa")):
            h = _modulate_scale_shift(
                h, shift_msa, scale_msa, combined_indices, dtype=_BF16_DTYPE
            )
        with tracker.timed(tracker.profile_key(self.prefix, "gate_msa")):
            x = _modulate_gate(
                residual,
                gate_msa,
                h,
                combined_indices,
                dtype=residual_dtype,
                allow_inplace=not self.preserve_input_for_cache_dit,
            )
        with tracker.timed(tracker.profile_key(self.prefix, "modulate_mlp")):
            h = _modulate_scale_shift(
                h, shift_mlp, scale_mlp, combined_indices, dtype=_BF16_DTYPE
            )
        with tracker.timed(tracker.profile_key(self.prefix, "gate_mlp")):
            out = _modulate_gate(
                residual,
                gate_mlp,
                h,
                combined_indices,
                dtype=residual_dtype,
            )
'''
    patched = patcher._patch_h3_modulation_inner_profile_source(source)

    assert '_MODULATION_PROFILE_ENV = "H3_910_MODULATION_PROFILE"' in patched
    assert "diagnostic_once_factory" in patched
    assert '"scale_index_select"' in patched
    assert '"shift_index_select"' in patched
    assert '"gate_index_select"' in patched
    assert '"residual_add"' in patched
    assert patched.count("del selected_scale") == 1
    assert patched.count("del factor") == 1
    assert patched.count("del selected_gate") == 1
    assert patched.count("profile_prefix=tracker.profile_key") == 4
    assert (
        "if not _modulation_profile_enabled() or profile_prefix is None:" in patched
    )
    ast.parse(patched)
    assert patcher._patch_h3_modulation_inner_profile_source(patched) == patched

    with pytest.raises(RuntimeError, match="gate fallback marker"):
        patcher._patch_h3_modulation_inner_profile_source(
            source.replace("def _silu_mul(", "def _silu_other(")
        )


def test_h3_embed_step_profile_is_targeted_idempotent_and_fail_closed() -> None:
    source = '''class Model:
    def _embed(self):
        """Build embeddings.

        Returns (decoder_input [S_local, H] bf16, t_emb [M, t_dim] fp32).
        """
        # BCG pads the prompt tensor only to stabilize its input signature.
        text_len = 1

        local_seq_len = row_stop - row_start
        trusted_layout = local_embedding_layout is not None

        write_rows = embeddings.index_copy_ if trusted_layout else embeddings.index_add_
        write_text()

        # latent embedders stay fp32; only rows owned by this SP rank are
        # projected, then cast during scattering into the bf16 sequence
        if img_row_ids.numel():
            write_video()

        if audio_row_ids.numel():
            write_audio()

        t_emb = self._time_embedding(unique_timesteps)
        return embeddings, t_emb

    def forward(self):
            self.materialize_mps_non_layer_weights(*_MPS_EMBED_WEIGHT_PREFIXES)
            img_pos = img_pos.to(device)
            audio_pos = audio_pos.to(device)
            text_pos = text_pos.to(device)
'''
    patched = patcher._patch_h3_embed_step_profile_source(source)
    for name in (
        "dit.embed.text_prepare",
        "dit.embed.layout_alloc",
        "dit.embed.text_scatter",
        "dit.embed.video",
        "dit.embed.audio",
        "dit.embed.timestep",
        "dit.embed.materialize_weights",
        "dit.embed.positions_to_device",
    ):
        assert f'tracker.step_timed("{name}")' in patched
    assert patcher._patch_h3_embed_step_profile_source(patched) == patched
    with pytest.raises(RuntimeError, match="embed (segment|timestep) marker"):
        patcher._patch_h3_embed_step_profile_source(
            source.replace(
                "t_emb = self._time_embedding(unique_timesteps)",
                "t_emb = time_embedding(unique_timesteps)",
            )
        )


def test_h3_video_projection_profile_is_exact_idempotent_and_fail_closed() -> None:
    source = '''class Model:
    def __init__(self):
        self.video_patch_proj = ColumnParallelLinear(
            arch.latents_dim
            * arch.patch_size[0]
            * arch.patch_size[1]
            * arch.patch_size[2],
            arch.hidden_size,
            bias=True,
            gather_output=True,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix="video_patch_proj",
        )

    def _embed(self):
        with tracker.step_timed("dit.embed.video"):
            if img_row_ids.numel():
                x_rows = (
                    x.view(-1, x.shape[-1])
                    .index_select(0, img_global_ids)
                    .to(_FP32_DTYPE)
                )
                video_embed, _ = self.video_patch_proj(x_rows)
                write_rows(
                    0,
                    img_row_ids,
                    video_embed.to(_BF16_DTYPE),
                )
'''
    patched = patcher._patch_h3_video_projection_profile_source(source)
    assert "gather_output=False" in patched
    assert "video_embed_local, _ = self.video_patch_proj(x_rows)" in patched
    assert "tp_group=self.video_patch_proj.tp_group" in patched
    for name in (
        "dit.embed.video.prepare_rows",
        "dit.embed.video.local_gemm",
        "dit.embed.video.tp_all_gather",
        "dit.embed.video.cast_only",
        "dit.embed.video.scatter_only",
    ):
        assert f'tracker.step_timed("{name}")' in patched
    assert "video_embed_runtime = video_embed.to(_BF16_DTYPE)" in patched
    assert "img_row_ids,\n                        video_embed_runtime," in patched
    assert "del video_embed_runtime" in patched
    assert patcher._patch_h3_video_projection_profile_source(patched) == patched

    with pytest.raises(RuntimeError, match="video projection constructor"):
        patcher._patch_h3_video_projection_profile_source(
            source.replace("gather_output=True", "gather_output=False", 1)
        )
    with pytest.raises(RuntimeError, match="video projection forward"):
        patcher._patch_h3_video_projection_profile_source(
            source.replace(
                "video_embed, _ = self.video_patch_proj(x_rows)",
                "video_embed = project_video(x_rows)",
            )
        )


def test_h3_segmented_video_layout_patch_is_strict_and_idempotent() -> None:
    source = '''def _build_local_embedding_layout():
    def local_ids(pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        source_ids = torch.nonzero(
            (pos >= row_start) & (pos < row_stop),
            as_tuple=False,
        ).view(-1)
        return source_ids.to(device), pos.index_select(0, source_ids).to(device)

    text_source_start = min(row_start, int(text_pos.shape[0]))
    text_source_stop = min(row_stop, int(text_pos.shape[0]))
    _, img_global_ids = local_ids(img_pos)
    _, audio_global_ids = local_ids(audio_pos)
    return {
        "text_source_start": text_source_start,
        "text_source_stop": text_source_stop,
        "img_global_ids": img_global_ids,
        "img_row_ids": img_global_ids - row_start,
        "audio_global_ids": audio_global_ids,
        "audio_row_ids": audio_global_ids - row_start,
    }
'''
    patched = patcher._patch_h3_contiguous_video_layout_source(source)
    assert "strictly_increasing" in patched
    assert '"img_row_slices": img_row_slices' in patched
    assert '"img_row_slice_start": img_slice_start' in patched
    assert "overlaps_text or overlaps_audio" in patched
    assert patcher._patch_h3_contiguous_video_layout_source(patched) == patched

    with pytest.raises(RuntimeError, match="local-ids marker"):
        patcher._patch_h3_contiguous_video_layout_source(
            source.replace("def local_ids", "def locate_ids")
        )


def test_h3_segmented_video_layout_matches_sparse_row_order() -> None:
    source_path = (
        Path(__file__).parents[2]
        / "vendor"
        / "sglang"
        / "python"
        / "sglang"
        / "multimodal_gen"
        / "runtime"
        / "pipelines_core"
        / "stages"
        / "model_specific_stages"
        / "minimax_h3"
        / "denoise_loop.py"
    )
    module = ast.parse(source_path.read_text(encoding="utf-8"))
    function = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_build_local_embedding_layout"
    )
    namespace = {"torch": torch, "Any": object}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source_path), "exec"), namespace)
    build_layout = namespace["_build_local_embedding_layout"]

    layout = build_layout(
        seq_len=16,
        text_pos=torch.tensor([0, 1], dtype=torch.long),
        img_pos=torch.tensor([2, 3, 7, 8], dtype=torch.long),
        audio_pos=torch.tensor([12, 13], dtype=torch.long),
        world_size=1,
        rank=0,
        device=torch.device("cpu"),
    )
    assert layout["img_row_slices"] == ((0, 2, 2, 4), (2, 4, 7, 9))
    assert layout["img_row_slice_start"] == -1
    assert layout["img_row_slice_stop"] == -1

    rows = torch.randn(4, 7, dtype=torch.float16)
    sparse = torch.zeros(16, 7, dtype=torch.float16)
    segmented = sparse.clone()
    sparse.index_copy_(0, layout["img_row_ids"], rows)
    for source_start, source_stop, slice_start, slice_stop in layout["img_row_slices"]:
        segmented[slice_start:slice_stop].copy_(rows[source_start:source_stop])
    assert torch.equal(sparse, segmented)


def test_h3_segmented_video_layout_falls_back_on_overlap_or_reordering() -> None:
    source_path = (
        Path(__file__).parents[2]
        / "vendor"
        / "sglang"
        / "python"
        / "sglang"
        / "multimodal_gen"
        / "runtime"
        / "pipelines_core"
        / "stages"
        / "model_specific_stages"
        / "minimax_h3"
        / "denoise_loop.py"
    )
    module = ast.parse(source_path.read_text(encoding="utf-8"))
    function = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_build_local_embedding_layout"
    )
    namespace = {"torch": torch, "Any": object}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source_path), "exec"), namespace)
    build_layout = namespace["_build_local_embedding_layout"]

    overlap = build_layout(
        seq_len=16,
        text_pos=torch.tensor([0, 1], dtype=torch.long),
        img_pos=torch.tensor([2, 3, 7, 8], dtype=torch.long),
        audio_pos=torch.tensor([8, 12], dtype=torch.long),
        world_size=1,
        rank=0,
        device=torch.device("cpu"),
    )
    assert overlap["img_row_slices"] == ()

    reordered = build_layout(
        seq_len=16,
        text_pos=torch.tensor([0, 1], dtype=torch.long),
        img_pos=torch.tensor([2, 7, 3, 8], dtype=torch.long),
        audio_pos=torch.tensor([12, 13], dtype=torch.long),
        world_size=1,
        rank=0,
        device=torch.device("cpu"),
    )
    assert reordered["img_row_slices"] == ()


def test_h3_audio_slice_layout_and_scatter_are_targeted_and_idempotent() -> None:
    layout_source = '''    img_global_ids, img_row_ids, img_row_slices = local_rows(img_pos)
    audio_global_ids, audio_row_ids, _ = local_rows(audio_pos)
    if img_row_slices:
        text_rows = text_source_stop - text_source_start
        for _, _, slice_start, slice_stop in img_row_slices:
            img_global_start = row_start + slice_start
            img_global_stop = row_start + slice_stop
            overlaps_text = slice_start < text_rows
            overlaps_audio = bool(
                (
                    (audio_pos >= img_global_start)
                    & (audio_pos < img_global_stop)
                ).any().item()
            )
            if overlaps_text or overlaps_audio:
                img_row_slices = ()
                break
    img_slice_start = img_row_slices[0][2] if len(img_row_slices) == 1 else -1
    return {
        "audio_global_ids": audio_global_ids,
        "audio_row_ids": audio_row_ids,
    }
'''
    layout_patched = patcher._patch_h3_audio_slice_layout_source(layout_source)
    assert "audio_global_ids, audio_row_ids, audio_row_slices" in layout_patched
    assert "overlaps_video" in layout_patched
    assert '"audio_row_slices": audio_row_slices' in layout_patched
    assert patcher._patch_h3_audio_slice_layout_source(layout_patched) == layout_patched

    model_source = '''            img_row_slices: tuple[tuple[int, int, int, int], ...] = ()
            if local_embedding_layout is None:
                pass
            else:
                audio_global_ids = local_embedding_layout["audio_global_ids"]
                audio_row_ids = local_embedding_layout["audio_row_ids"]

            use_video_slice_copy = (
                trusted_layout
            )
            tracker.diagnostic_once(
                "dit.embed.video.scatter_layout",
                {
                    "trusted_layout": trusted_layout,
                    "contiguous": img_row_slice_start >= 0,
                    "segment_count": len(img_row_slices),
                    "segmented": len(img_row_slices) > 1,
                    "slice_copy_enabled": use_video_slice_copy,
                    "row_count": int(img_row_ids.numel()),
                    "slice_start": img_row_slice_start,
                    "slice_stop": img_row_slice_stop,
                    "slices": [list(item) for item in img_row_slices],
                },
            )

        with tracker.step_timed("dit.embed.text_scatter"):
            pass

        with tracker.step_timed("dit.embed.audio"):
            if audio_row_ids.numel():
                audio_rows = (
                    audio_x.view(-1, audio_x.shape[-1])
                    .index_select(0, audio_global_ids)
                    .to(_FP32_DTYPE)
                )
                audio_embed, _ = self.audio_patch_proj(audio_rows)
                write_rows(
                    0,
                    audio_row_ids,
                    audio_embed.to(_BF16_DTYPE),
                )
'''
    model_patched = patcher._patch_h3_audio_slice_copy_source(model_source)
    assert "H3_910_AUDIO_EMBED_SLICE_COPY" in model_patched
    assert '"dit.embed.audio.scatter_layout"' in model_patched
    assert "audio_embed_runtime[source_start:source_stop]" in model_patched
    assert patcher._patch_h3_audio_slice_copy_source(model_patched) == model_patched


def test_h3_audio_segment_copy_matches_unique_index_copy() -> None:
    rows = torch.randn(7, 13, dtype=torch.float16)
    indices = torch.tensor([3, 4, 5, 9, 10, 14, 15], dtype=torch.long)
    slices = ((0, 3, 3, 6), (3, 5, 9, 11), (5, 7, 14, 16))
    sparse = torch.zeros(20, 13, dtype=torch.float16)
    segmented = sparse.clone()
    sparse.index_copy_(0, indices, rows)
    for source_start, source_stop, slice_start, slice_stop in slices:
        segmented[slice_start:slice_stop].copy_(rows[source_start:source_stop])
    assert torch.equal(sparse, segmented)


def test_h3_video_segment_copy_is_opt_in_exact_and_falls_back() -> None:
    source = '''class Model:
    def _embed(self):
            if local_embedding_layout is None:
                direct_layout()
            else:
                text_source_start = int(local_embedding_layout["text_source_start"])
                img_global_ids = local_embedding_layout["img_global_ids"]
                img_row_ids = local_embedding_layout["img_row_ids"]
                audio_global_ids = local_embedding_layout["audio_global_ids"]
                audio_row_ids = local_embedding_layout["audio_row_ids"]

                with tracker.step_timed("dit.embed.video.scatter_only"):
                    write_rows(
                        0,
                        img_row_ids,
                        video_embed_runtime,
                    )
'''
    patched = patcher._patch_h3_video_slice_copy_source(source)
    assert 'os.getenv("H3_910_VIDEO_EMBED_SLICE_COPY", "0") == "1"' in patched
    assert "sum(item[1] - item[0] for item in img_row_slices)" in patched
    assert "video_embed_runtime[source_start:source_stop]" in patched
    assert '"segment_count": len(img_row_slices)' in patched
    assert "else:\n                        write_rows(" in patched
    assert patcher._patch_h3_video_slice_copy_source(patched) == patched

    destination_index = torch.randn(11, 7, dtype=torch.float16)
    destination_slice = destination_index.clone()
    rows = torch.randn(4, 7, dtype=torch.float16)
    indices = torch.arange(3, 7, dtype=torch.long)
    destination_index.index_copy_(0, indices, rows)
    destination_slice[3:7].copy_(rows)
    assert torch.equal(destination_index, destination_slice)

    destination_index = torch.randn(11, 7, dtype=torch.float16)
    destination_segments = destination_index.clone()
    rows = torch.randn(4, 7, dtype=torch.float16)
    indices = torch.tensor([1, 2, 7, 8], dtype=torch.long)
    segments = ((0, 2, 1, 3), (2, 4, 7, 9))
    destination_index.index_copy_(0, indices, rows)
    for source_start, source_stop, slice_start, slice_stop in segments:
        destination_segments[slice_start:slice_stop].copy_(
            rows[source_start:source_stop]
        )
    assert torch.equal(destination_index, destination_segments)

    with pytest.raises(RuntimeError, match="scatter marker"):
        patcher._patch_h3_video_slice_copy_source(
            source.replace("write_rows(", "write_sparse_rows(")
        )


def test_h3_video_slice_copy_is_the_legacy_manager_default() -> None:
    root = Path(__file__).parents[1]
    serve = (root / "scripts/serve_tp8_legacy910.sh").read_text(encoding="utf-8")
    manager = (root / "scripts/manage_h3_partition.sh").read_text(encoding="utf-8")
    expected = 'H3_910_VIDEO_EMBED_SLICE_COPY="${H3_910_VIDEO_EMBED_SLICE_COPY:-1}"'
    assert expected in serve
    assert expected in manager
    assert 'H3_NUMA_BIND="${H3_NUMA_BIND:-1}"' in manager
    assert "H3_910_VIDEO_EMBED_SLICE_COPY must be 0 or 1" in serve


def test_h3_video_local_replication_is_opt_in_exact_and_idempotent() -> None:
    source = '''class Model:
    def __init__(self):
        self.video_patch_proj = ColumnParallelLinear(
            arch.latents_dim
            * arch.patch_size[0]
            * arch.patch_size[1]
            * arch.patch_size[2],
            arch.hidden_size,
            bias=True,
            gather_output=False,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix="video_patch_proj",
        )
        self.audio_patch_proj = ColumnParallelLinear(

    def post_load_weights(self):
        if self.adaln_cache is not None:
            self.adaln_cache.load(self.video_patch_proj.weight.device)

    def _time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        return timesteps

    def _embed(self):
                with tracker.step_timed("dit.embed.video.local_gemm"):
                    video_embed_local, _ = self.video_patch_proj(x_rows)
                with tracker.step_timed("dit.embed.video.tp_all_gather"):
                    video_embed = tensor_model_parallel_all_gather(
                        video_embed_local,
                        tp_group=self.video_patch_proj.tp_group,
                    )

    def forward(self):
            with tracker.step_timed("dit.embed.materialize_weights"):
                self.materialize_mps_non_layer_weights(*_MPS_EMBED_WEIGHT_PREFIXES)
            with tracker.step_timed("dit.embed.positions_to_device"):
                pass
'''
    patched = patcher._patch_h3_video_local_replication_source(source)
    assert 'os.getenv("H3_910_VIDEO_PATCH_LOCAL_REPLICATE", "0") != "1"' in patched
    assert "dim=0" in patched
    assert "full_weight.narrow" in patched
    assert ".clone()" in patched
    assert "zip(weights, biases, strict=True)" in patched
    assert "if video_embed is None" in patched
    assert "replica_exact_check" in patched
    assert "torch.equal(video_embed, reference_video)" in patched
    assert "is not bitwise exact" in patched
    assert "self._prepare_video_patch_local_replica()\n\n    def _prepare" not in patched
    assert (
        "self.materialize_mps_non_layer_weights(*_MPS_EMBED_WEIGHT_PREFIXES)\n"
        "                # post_load_weights still observes CPU tensors"
    ) in patched
    assert patcher._patch_h3_video_local_replication_source(patched) == patched

    torch.manual_seed(2101)
    x_rows = torch.randn(9, 6, dtype=torch.float32)
    weights = tuple(torch.randn(4, 6, dtype=torch.float32) for _ in range(8))
    biases = tuple(torch.randn(4, dtype=torch.float32) for _ in range(8))
    original_rank_order = torch.cat(
        [
            torch.nn.functional.linear(x_rows, weight, bias)
            for weight, bias in zip(weights, biases, strict=True)
        ],
        dim=-1,
    )
    replicated_rank_order = torch.cat(
        [
            torch.nn.functional.linear(x_rows, weight.clone(), bias.clone())
            for weight, bias in zip(weights, biases, strict=True)
        ],
        dim=-1,
    )
    assert torch.equal(original_rank_order, replicated_rank_order)

    with pytest.raises(RuntimeError, match="replica forward marker"):
        patcher._patch_h3_video_local_replication_source(
            source.replace(
                "video_embed_local, _ = self.video_patch_proj(x_rows)",
                "video_embed_local = project_video(x_rows)",
            )
        )


def test_h3_video_local_replication_stays_disabled_by_default() -> None:
    root = Path(__file__).parents[1]
    serve = (root / "scripts/serve_tp8_legacy910.sh").read_text(encoding="utf-8")
    manager = (root / "scripts/manage_h3_partition.sh").read_text(encoding="utf-8")
    expected = (
        'H3_910_VIDEO_PATCH_LOCAL_REPLICATE='
        '"${H3_910_VIDEO_PATCH_LOCAL_REPLICATE:-0}"'
    )
    assert expected in serve
    assert expected in manager
    assert "H3_910_VIDEO_PATCH_LOCAL_REPLICATE must be 0 or 1" in serve


def test_h3_timestep_embedding_cache_is_exact_keyed_bounded_and_idempotent() -> None:
    source = '''class Model:
    def __init__(self):
        self._video_patch_replication_checked = False
        self.audio_patch_proj = ColumnParallelLinear(

    def post_load_weights(self):
        if self.adaln_cache is not None:
            self.adaln_cache.load(self.video_patch_proj.weight.device)

    def _prepare_video_patch_local_replica(self) -> None:
        pass

    def _time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        if self.adaln_t_table is None:
            assert self.time_embedder is not None
            return self.time_embedder(timesteps)

        grid = self.adaln_t_table.shape[0]
        position = timesteps.to(_FP32_DTYPE).clamp(0, 1) * (grid - 1)
        lower = position.floor().clamp(max=grid - 2).to(torch.long)
        fraction = (position - lower).unsqueeze(-1)
        lower_value = self.adaln_t_table.index_select(0, lower)
        upper_value = self.adaln_t_table.index_select(0, lower + 1)
        return torch.lerp(lower_value, upper_value, fraction)
'''
    patched = patcher._patch_h3_timestep_embedding_cache_source(source)
    assert 'os.getenv("H3_910_TIMESTEP_EMBED_CACHE", "0")' in patched
    assert "1 <= timestep_cache_capacity <= 512" in patched
    assert "bits = _plan_key(timesteps_fp32)" in patched
    assert "timesteps_fp32.device.index" in patched
    assert "len(bits)" in patched
    assert "self._timestep_embedding_cache.pop(cache_key, None)" in patched
    assert "cached, cached_guard = cached_entry" in patched
    assert "torch.equal(cached, cached_guard)" in patched
    assert "cached timestep embedding was mutated" in patched
    assert "self._timestep_embedding_cache[cache_key] = (cached, cached_guard)" in patched
    assert "(out, out.detach().clone())" in patched
    assert "oldest_key = next(iter(self._timestep_embedding_cache))" in patched
    assert "torch.is_grad_enabled()" in patched
    assert '"dit.embed.timestep_cache"' in patched
    assert "self._timestep_embedding_cache.clear()" in patched
    assert patcher._patch_h3_timestep_embedding_cache_source(patched) == patched

    with pytest.raises(RuntimeError, match="partial.*timestep embedding cache"):
        patcher._patch_h3_timestep_embedding_cache_source(
            patched.replace("_plan_key(timesteps_fp32)", "approximate_key(timesteps_fp32)")
        )


def test_h3_timestep_embedding_cache_and_shape_warmup_are_production_defaults() -> None:
    root = Path(__file__).parents[1]
    serve = (root / "scripts/serve_tp8_legacy910.sh").read_text(encoding="utf-8")
    manager = (root / "scripts/manage_h3_partition.sh").read_text(encoding="utf-8")
    flag = 'H3_910_TIMESTEP_EMBED_CACHE="${H3_910_TIMESTEP_EMBED_CACHE:-1}"'
    capacity = (
        'H3_910_TIMESTEP_EMBED_CACHE_MAX_ENTRIES='
        '"${H3_910_TIMESTEP_EMBED_CACHE_MAX_ENTRIES:-256}"'
    )
    assert flag in serve
    assert flag in manager
    assert capacity in serve
    assert capacity in manager
    assert "H3_910_TIMESTEP_EMBED_CACHE must be 0 or 1" in serve
    assert "H3_910_TIMESTEP_EMBED_CACHE_MAX_ENTRIES must not exceed 512" in serve
    warmup_mode = 'H3_WARMUP_MODE="${H3_WARMUP_MODE:-server}"'
    warmup_shapes = (
        'H3_WARMUP_RESOLUTIONS="${H3_WARMUP_RESOLUTIONS:-${warmup_resolutions_default}}"'
    )
    assert warmup_mode in serve
    assert warmup_mode in manager
    assert warmup_shapes in serve
    assert warmup_shapes in manager


def test_h3_final_adaln_cache_is_exact_keyed_guarded_and_idempotent() -> None:
    source = '''class MiniMaxH3FinalLayer:
    def __init__(self):
        self.adaln_proj = MiniMaxH3AdalnProj()
        self.video_out = ColumnParallelLinear(
            video_width,
        )
        self.audio_out = ColumnParallelLinear(
            audio_width,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        inverse_indices: torch.Tensor,
        adaln_params: tuple[torch.Tensor, ...] | None = None,
        diagnostic_row_ids: torch.Tensor | None = None,
    ):
        if adaln_params is None:
            if self.adaln_proj is None:
                raise ValueError("required")
            adaln_params = self.adaln_proj(adaln_input)

class Model:
    def post_load_weights(self):
        self._timestep_embedding_cache_misses = 0

    def _prepare_video_patch_local_replica(self) -> None:
        pass

    def run(self):
            video_logits, audio_logits = self.final_layer(
                hidden,
                adaln_input=adaln_input,
                inverse_indices=block_inverse,
                adaln_params=(
                    None
                    if adaln_cache_plan_index is None
                    else self.adaln_cache.final(
                        adaln_cache_plan_index,
                        adaln_input.shape[0],
                    )
                ),
                diagnostic_row_ids=(
                    audio_diagnostic_row_ids
                ),
            )
'''
    patched = patcher._patch_h3_final_adaln_exact_cache_source(source)
    assert 'os.getenv("H3_910_FINAL_ADALN_CACHE", "0")' in patched
    assert "1 <= exact_cache_capacity <= 256" in patched
    assert "exact_adaln_cache_key: tuple[int, ...] | None" in patched
    assert "_plan_key(unique_timesteps.view(-1).to(_FP32_DTYPE))" in patched
    assert "self._exact_adaln_cache.pop(exact_key, None)" in patched
    assert "torch.equal(value, guard)" in patched
    assert "cached final AdaLN output was mutated" in patched
    assert "return tuple(value.detach().clone() for value in cached)" in patched
    assert "self.final_layer.clear_exact_adaln_cache()" in patched
    assert '"dit.final_adaln_cache"' in patched
    assert patcher._patch_h3_final_adaln_exact_cache_source(patched) == patched

    with pytest.raises(RuntimeError, match="partial.*final AdaLN exact cache"):
        patcher._patch_h3_final_adaln_exact_cache_source(
            patched.replace("cached final AdaLN output was mutated", "changed")
        )


def _h3_text_stage_cache_fixture() -> str:
    return '''import torch

class Req:
    pass

class Stage:
    def __init__(self, text_encoder, tokenizer, processor):
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.processor = processor

    def _encode_from_plan(self, batch: Req, plan) -> None:
        encode_ids = self.text_encoder.encode_ids
        positive_ids = torch.tensor([1])
        embeddings = {
                        "hidden_states": encode_ids(positive_ids),
        }

    def _first_multimodal(self, encode_ids, pos_ids, pixel_values):
        pos_hidden = encode_ids(
            pos_ids,
            pixel_values=pixel_values,
        )
        return pos_hidden

    def _second_multimodal(self, encode_ids, pos_ids, pixel_values):
        pos_hidden = encode_ids(
            pos_ids,
            pixel_values=pixel_values,
        )
        return pos_hidden
'''


def _h3_visual_stage_cache_fixture() -> str:
    return '''import torch

class Req:
    pass

class Stage:
    def __init__(self, video_vae, vae_arch_config):
        self.video_vae = video_vae
        self.vae_arch_config = vae_arch_config

    def _encode_keyframes_from_plan(self, batch: Req, plan, routed) -> None:
        for image in routed:
                rows = minimax_h3_encode_keyframe_cond_rows(
                    self.video_vae,
                    image,
                    self.vae_arch_config,
                )

    def _encode_reference_images(self, images):
        for image in images:
            rows = minimax_h3_encode_keyframe_cond_rows(
                self.video_vae,
                image,
                self.vae_arch_config,
            )
        return rows
'''


def _exec_h3_cache_fixture(source: str, *, visual: bool = False):
    cache_results = []
    tracker = SimpleNamespace(
        cache_results=cache_results,
        diagnostic=lambda *_args, **_kwargs: None,
        text_presentation_cache_result=cache_results.append,
        keyframe_rows_cache_result=lambda hit, *, encoder_called: cache_results.append(
            (hit, encoder_called)
        ),
    )
    source = source.replace(
        '''        from sglang.multimodal_gen.runtime.distributed.rank_work_tracker import (
            get_rank_work_tracker,
        )
''',
        '''        get_rank_work_tracker = lambda: _tracker
''',
    )
    if visual:
        source = source.replace(
            '''        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.keyframe_encoding import (
            MINIMAX_H3_KEYFRAME_ENCODE_SEED,
            MINIMAX_H3_KEYFRAME_PATCH_SIZE,
        )
''',
            '''        MINIMAX_H3_KEYFRAME_ENCODE_SEED = 42
        MINIMAX_H3_KEYFRAME_PATCH_SIZE = (1, 2, 2)
''',
        )
    namespace = {"_tracker": tracker}
    exec(compile(source, "<h3-cache-fixture>", "exec"), namespace)
    stage_type = namespace["Stage"]
    stage_type._test_tracker = tracker
    return stage_type


def test_h3_text_presentation_cache_is_content_exact_bounded_and_isolated(
    monkeypatch,
) -> None:
    monkeypatch.setenv("H3_910_TEXT_PRESENTATION_CACHE", "1")
    monkeypatch.setenv("H3_910_TEXT_PRESENTATION_CACHE_MAX_ENTRIES", "2")
    source = patcher._patch_h3_text_presentation_cache_source(
        _h3_text_stage_cache_fixture()
    )
    ast.parse(source)
    assert patcher._patch_h3_text_presentation_cache_source(source) == source
    assert "minimax-h3-presentation-cache-v2" in source
    assert "_h3_text_cache_model_signature" in source
    assert "_h3_all_ranks_have_text_cache_entry" in source
    assert "dist.ReduceOp.MIN" in source
    assert "get_tp_group().cpu_group" in source
    assert 'device="cpu"' in source
    assert "group=control_group" in source
    assert "collective_hit" in source
    assert "tracker.text_presentation_cache_result(collective_hit)" in source
    assert "copy=True" in source
    assert '.to("cpu").contiguous().clone()' in source
    assert "H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES" in source
    assert "H3_910_TEXT_PRESENTATION_CACHE_MAX_SINGLE_ENTRY_BYTES" in source
    assert "oversize_bypasses" in source
    assert "corruptions" in source

    class Encoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([2.0]))
            self.device = torch.device("cpu")

        def encode_ids(self, input_ids, **kwargs):
            return input_ids.float()

    Stage = _exec_h3_cache_fixture(source)
    encoder = Encoder()
    stage = Stage(encoder, object(), object())
    calls = 0

    def encode_ids(input_ids, **kwargs):
        nonlocal calls
        calls += 1
        return input_ids.float() + kwargs.get("pixel_values", 0).float()

    ids_a = torch.tensor([1, 2], dtype=torch.int64)
    pixels = torch.tensor([0.25, 0.5], dtype=torch.float32)
    first = stage._h3_cached_encode_ids(
        encode_ids, ids_a, pixel_values=pixels
    )
    expected = first.clone()
    first.add_(1000)
    second = stage._h3_cached_encode_ids(
        encode_ids, ids_a.clone(), pixel_values=pixels.clone()
    )
    assert torch.equal(second, expected)
    assert calls == 1
    assert Stage._test_tracker.cache_results == [False, True]
    assert all(
        entry[0].device.type == "cpu" for entry in stage._h3_text_cache.values()
    )

    changed_pixels = pixels.clone()
    changed_pixels[0] += 1
    stage._h3_cached_encode_ids(
        encode_ids, ids_a, pixel_values=changed_pixels
    )
    stage._h3_cached_encode_ids(
        encode_ids, torch.tensor([9, 9]), pixel_values=pixels
    )
    assert len(stage._h3_text_cache) == 2
    stage._h3_cached_encode_ids(
        encode_ids, ids_a, pixel_values=pixels
    )
    assert calls == 4

    cache_key = stage._h3_text_cache_key(ids_a, pixel_values=pixels)
    stage._h3_text_cache[cache_key][0].add_(1)
    stage._h3_cached_encode_ids(encode_ids, ids_a, pixel_values=pixels)
    assert calls == 5
    assert stage._h3_text_cache_corruptions == 1
    assert Stage._test_tracker.cache_results[-1] is False

    with torch.no_grad():
        encoder.weight.add_(1)
    stage._h3_cached_encode_ids(
        encode_ids, ids_a, pixel_values=pixels
    )
    assert calls == 6
    assert len(stage._h3_text_cache) == 1

    monkeypatch.setenv("H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES", "64")
    monkeypatch.setenv("H3_910_TEXT_PRESENTATION_CACHE_MAX_SINGLE_ENTRY_BYTES", "1")
    oversize_stage = Stage(Encoder(), object(), object())
    oversize_calls = 0

    def oversize_encode(input_ids, **kwargs):
        nonlocal oversize_calls
        oversize_calls += 1
        return input_ids.float()

    oversize_stage._h3_cached_encode_ids(oversize_encode, ids_a)
    oversize_stage._h3_cached_encode_ids(oversize_encode, ids_a)
    assert oversize_calls == 2
    assert Stage._test_tracker.cache_results[-2:] == [False, False]
    assert oversize_stage._h3_text_cache_oversize_bypasses == 2
    assert len(oversize_stage._h3_text_cache) == 0

    with pytest.raises(RuntimeError, match="partial MiniMax H3 text"):
        patcher._patch_h3_text_presentation_cache_source(
            source.replace("collective_hit", "rank_local_hit")
        )


def test_h3_visual_keyframe_cache_is_content_exact_bounded_and_isolated(
    monkeypatch,
) -> None:
    Image = pytest.importorskip("PIL.Image")
    monkeypatch.setenv("H3_910_KEYFRAME_ROWS_CACHE", "1")
    monkeypatch.setenv("H3_910_KEYFRAME_ROWS_CACHE_MAX_ENTRIES", "2")
    source = patcher._patch_h3_visual_keyframe_cache_source(
        _h3_visual_stage_cache_fixture()
    )
    ast.parse(source)
    assert patcher._patch_h3_visual_keyframe_cache_source(source) == source
    assert "minimax-h3-keyframe-rows-cache-v3" in source
    assert "_h3_keyframe_cache_model_signature" in source
    assert "MINIMAX_H3_KEYFRAME_ENCODE_SEED" in source
    assert "MINIMAX_H3_KEYFRAME_PATCH_SIZE" in source
    assert "_h3_all_ranks_have_keyframe_cache_entry" in source
    assert "dist.ReduceOp.MIN" in source
    assert "get_tp_group().cpu_group" in source
    assert 'device="cpu"' in source
    assert "group=control_group" in source
    assert 'getattr(self.video_vae, "parallel_tiling", False)' not in source
    assert "threading.RLock" in source
    assert "_h3_encode_keyframe_rows_preserving_rng" in source
    assert "torch.random.get_rng_state()" in source
    assert "npu.get_rng_state()" in source
    assert "npu.set_rng_state(npu_rng_state)" in source
    assert "tracker.keyframe_rows_cache_result" in source
    assert 'condition_identity="fl2va_keyframe"' in source
    assert 'condition_identity="ref2va_reference_image"' in source
    assert "H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES" in source
    assert "H3_910_KEYFRAME_ROWS_CACHE_MAX_SINGLE_ENTRY_BYTES" in source
    assert "oversize_bypasses" in source
    assert "corruptions" in source

    class VideoVAE(torch.nn.Module):
        parallel_tiling = False

        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([1.0]))

    Stage = _exec_h3_cache_fixture(source, visual=True)
    vae = VideoVAE()
    stage = Stage(
        vae,
        SimpleNamespace(latent_channels=24, latents_mean=(0.0,), latents_std=(1.0,)),
    )
    calls = 0

    def encode_rows(_vae, image, _config):
        nonlocal calls
        calls += 1
        torch.rand(1)
        return torch.tensor(list(image.tobytes()), dtype=torch.float32).reshape(-1, 3)

    image_a = Image.new("RGB", (2, 2), color=(1, 2, 3))
    torch.manual_seed(20260824)
    rng_before = torch.random.get_rng_state().clone()
    first = stage._h3_cached_keyframe_rows(encode_rows, image_a)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    expected = first.clone()
    first.add_(1000)
    second = stage._h3_cached_keyframe_rows(encode_rows, image_a.copy())
    assert torch.equal(second, expected)
    assert calls == 1
    assert Stage._test_tracker.cache_results[-2:] == [(False, True), (True, False)]
    assert second.device.type == "cpu" and second.dtype == torch.float32

    keyframe_key = stage._h3_keyframe_cache_key(image_a, "fl2va_keyframe")
    reference_key = stage._h3_keyframe_cache_key(
        image_a, "ref2va_reference_image"
    )
    assert keyframe_key != reference_key

    image_b = image_a.copy()
    image_b.putpixel((0, 0), (9, 9, 9))
    stage._h3_cached_keyframe_rows(encode_rows, image_b)
    stage._h3_cached_keyframe_rows(
        encode_rows, Image.new("RGB", (2, 2), color=(4, 5, 6))
    )
    assert len(stage._h3_keyframe_cache) == 2
    stage._h3_cached_keyframe_rows(encode_rows, image_a)
    assert calls == 4

    cache_key = stage._h3_keyframe_cache_key(image_a)
    stage._h3_keyframe_cache[cache_key][0].add_(1)
    stage._h3_cached_keyframe_rows(encode_rows, image_a)
    assert calls == 5
    assert stage._h3_keyframe_cache_corruptions == 1

    with torch.no_grad():
        vae.weight.add_(1)
    stage._h3_cached_keyframe_rows(encode_rows, image_a)
    assert calls == 6
    assert len(stage._h3_keyframe_cache) == 1

    monkeypatch.setenv("H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES", "64")
    monkeypatch.setenv("H3_910_KEYFRAME_ROWS_CACHE_MAX_SINGLE_ENTRY_BYTES", "1")
    oversize_stage = Stage(
        VideoVAE(),
        SimpleNamespace(
            latent_channels=24,
            latents_mean=(0.0,),
            latents_std=(1.0,),
        ),
    )
    oversize_calls = 0

    def oversize_encode(_vae, image, _config):
        nonlocal oversize_calls
        oversize_calls += 1
        return torch.tensor(list(image.tobytes()), dtype=torch.float32).reshape(-1, 3)

    oversize_stage._h3_cached_keyframe_rows(oversize_encode, image_a)
    oversize_stage._h3_cached_keyframe_rows(oversize_encode, image_a)
    assert oversize_calls == 2
    assert oversize_stage._h3_keyframe_cache_oversize_bypasses == 2
    assert len(oversize_stage._h3_keyframe_cache) == 0

    with pytest.raises(RuntimeError, match="partial MiniMax H3 keyframe"):
        patcher._patch_h3_visual_keyframe_cache_source(
            source.replace("MINIMAX_H3_KEYFRAME_PATCH_SIZE", "KEYFRAME_PATCH_SIZE")
        )


def test_h3_stage_exact_caches_are_opt_in_with_bounded_capacities() -> None:
    root = Path(__file__).parents[1]
    serve = (root / "scripts/serve_tp8_legacy910.sh").read_text(encoding="utf-8")
    manager = (root / "scripts/manage_h3_partition.sh").read_text(encoding="utf-8")
    defaults = (
        'H3_910_TEXT_PRESENTATION_CACHE="${H3_910_TEXT_PRESENTATION_CACHE:-1}"',
        'H3_910_TEXT_PRESENTATION_CACHE_MAX_ENTRIES="${H3_910_TEXT_PRESENTATION_CACHE_MAX_ENTRIES:-8}"',
        'H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES="${H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES:-2147483648}"',
        'H3_910_TEXT_PRESENTATION_CACHE_MAX_SINGLE_ENTRY_BYTES="${H3_910_TEXT_PRESENTATION_CACHE_MAX_SINGLE_ENTRY_BYTES:-536870912}"',
        'H3_910_KEYFRAME_ROWS_CACHE="${H3_910_KEYFRAME_ROWS_CACHE:-0}"',
        'H3_910_KEYFRAME_ROWS_CACHE_MAX_ENTRIES="${H3_910_KEYFRAME_ROWS_CACHE_MAX_ENTRIES:-32}"',
        'H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES="${H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES:-1073741824}"',
        'H3_910_KEYFRAME_ROWS_CACHE_MAX_SINGLE_ENTRY_BYTES="${H3_910_KEYFRAME_ROWS_CACHE_MAX_SINGLE_ENTRY_BYTES:-134217728}"',
    )
    for default in defaults:
        assert default in serve
        assert default in manager
    assert "H3_910_TEXT_PRESENTATION_CACHE must be 0 or 1" in serve
    assert "H3_910_TEXT_PRESENTATION_CACHE_MAX_ENTRIES must not exceed 32" in serve
    assert "H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES must not exceed 17179869184" in serve
    assert "H3_910_TEXT_PRESENTATION_CACHE_MAX_SINGLE_ENTRY_BYTES must not exceed H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES" in serve
    assert "H3_910_KEYFRAME_ROWS_CACHE must be 0 or 1" in serve
    assert "H3_910_KEYFRAME_ROWS_CACHE_MAX_ENTRIES must not exceed 128" in serve
    assert "H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES must not exceed 8589934592" in serve
    assert "H3_910_KEYFRAME_ROWS_CACHE_MAX_SINGLE_ENTRY_BYTES must not exceed H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES" in serve


def test_h3_audio_owner_patch_migrates_pre_diag_owner_only_source() -> None:
    source = f"before\n{patcher._H3_AUDIO_OWNER_PRE_DIAG}after\n"
    patched = patcher._patch_h3_audio_owner_only_source(source)
    assert patcher._H3_AUDIO_OWNER_PRE_DIAG not in patched
    assert "[H3-AUDIO-DIAG] latent" in patched
    assert "[H3-AUDIO-DIAG] waveform" in patched
    assert "torch.isfinite(latent_diag).all().item()" in patched
    assert "torch.isfinite(waveform_diag).all().item()" in patched
    assert patcher._patch_h3_audio_owner_only_source(patched) == patched


def test_h3_audio_owner_patch_fails_closed_on_source_drift() -> None:
    drifted = DECODING_AUDIO_SOURCE.replace(
        "audio_payload = self._decode_audio(audio_latent, server_args)",
        "audio_payload = decode_audio(audio_latent)",
    )
    with pytest.raises(RuntimeError, match="exactly one MiniMax H3 audio"):
        patcher._patch_h3_audio_owner_only_source(drifted)


def test_fail_closed_executor_has_terminal_stage_rendezvous() -> None:
    source = (
        Path(__file__).parents[2]
        / "vendor/sglang/python/sglang/multimodal_gen/runtime/"
        "pipelines_core/executors/parallel_executor.py"
    ).read_text(encoding="utf-8")
    assert 'failure.checkpoint(f"{stage_name}:complete")' in source
    assert source.index('failure.checkpoint(f"{stage_name}:complete")') < source.index(
        "return result"
    )


def test_h3_warmup_duration_patch_is_targeted_idempotent_and_fail_closed() -> None:
    source = '''        self.target = {
            "short_edge": 768,
            "aspect_ratio": "16:9",
            "duration_seconds": 5.0,
        }
'''
    patched = patcher._patch_h3_warmup_duration_source(source)
    assert '"duration_seconds": float(server_args.warmup_duration_seconds),' in patched
    assert patcher._patch_h3_warmup_duration_source(patched) == patched
    with pytest.raises(RuntimeError, match="synthetic warmup duration marker"):
        patcher._patch_h3_warmup_duration_source(source.replace("5.0", "4.0"))


H3_SAMPLE_WARMUP_SOURCE = '''import os
from typing import Any


class MiniMaxH3SamplingParams:
    def prepare_synthetic_warmup_request_for_queue(
        self, req: Any, server_args: Any
    ) -> None:
        selected_variant = getattr(server_args, "model_variant", None)
        if selected_variant is not None:
            selected_partition = str(selected_variant).strip().lower()
        else:
            selected_path = server_args.model_subfolder or server_args.model_path
            selected_partition = os.path.basename(
                os.path.normpath(str(selected_path))
            ).lower()

        if selected_partition == "ref2va":
            image_path = req.image_path
            if isinstance(image_path, list):
                if not image_path:
                    raise ValueError(
                        "MiniMax H3 Ref2VA synthetic warmup requires an image"
                    )
                image_path = image_path[0]
            if not isinstance(image_path, str) or not image_path:
                raise ValueError("MiniMax H3 Ref2VA synthetic warmup requires an image")
            task = "ref2va"
            conditions = [
                {
                    "type": "image",
                    "uri": image_path,
                    "role": "reference",
                }
            ]
        else:
            task = "t2va"
            conditions = []

        self.task = task
        self.conditions = conditions
        self.target = {
            "short_edge": 768,
            "aspect_ratio": "16:9",
            "duration_seconds": float(server_args.warmup_duration_seconds),
        }
'''


def test_h3_fl2va_warmup_profile_is_opt_in_exact_and_idempotent() -> None:
    patched = patcher._patch_h3_fl2va_warmup_profile_source(
        H3_SAMPLE_WARMUP_SOURCE
    )

    assert 'from pathlib import Path' in patched
    assert 'os.environ.get("H3_WARMUP_PROFILE", "synthetic")' in patched
    assert 'warmup_profile == "fl2va_context_ir"' in patched
    assert '"H3_WARMUP_CONTEXT_IR_PATH"' in patched
    assert '"H3_WARMUP_FIRST_FRAME_PATH"' in patched
    assert '"H3_WARMUP_LAST_FRAME_PATH"' in patched
    assert '"role": "keyframe"' in patched
    assert '"frame_index": 0' in patched
    assert '"frame_index": -1' in patched
    assert 'req.prompt = prompt' in patched
    assert 'req.extra["h3_warmup_profile"] = warmup_profile' in patched
    assert 'req.extra.pop("h3_force_synthetic_warmup", False)' in patched
    assert '"aspect_ratio": warmup_aspect_ratio' in patched
    assert 'if warmup_profile == "fl2va_context_ir" and req.height > req.width' in patched
    assert patcher._patch_h3_fl2va_warmup_profile_source(patched) == patched
    ast.parse(patched)


def test_h3_fl2va_warmup_profile_fails_closed_on_source_drift() -> None:
    drifted = H3_SAMPLE_WARMUP_SOURCE.replace('task = "t2va"', 'task = "text2video"')
    with pytest.raises(RuntimeError, match="synthetic warmup partition marker"):
        patcher._patch_h3_fl2va_warmup_profile_source(drifted)


H3_WARMUP_BUILDER_SOURCE = '''from copy import copy


def build_warmup_reqs(server_args, return_warmup_result=False, server_based_warmup=False):
    warmup_reqs = []
    for _ in (0,):
        for _ in (0,):
            req = make_req()
            req.sampling_params.prepare_synthetic_warmup_request_for_queue(
                req, server_args
            )
            if return_warmup_result:
                req.extra["return_warmup_result"] = True
            if server_based_warmup:
                req.extra["server_based_warmup"] = True
            warmup_reqs.append(req)
    return warmup_reqs
'''


def test_h3_two_phase_warmup_builder_is_opt_in_and_idempotent() -> None:
    patched = patcher._patch_h3_two_phase_warmup_builder_source(
        H3_WARMUP_BUILDER_SOURCE
    )

    assert "import os" in patched
    assert "from copy import copy, deepcopy" in patched
    assert 'os.environ.get("H3_WARMUP_PROFILE", "synthetic")' in patched
    assert 'synthetic_req.extra["h3_force_synthetic_warmup"] = True' in patched
    assert "profile_reqs.insert(0, synthetic_req)" in patched
    assert "for profile_req in profile_reqs" in patched
    assert patcher._patch_h3_two_phase_warmup_builder_source(patched) == patched
    ast.parse(patched)


def test_h3_two_phase_warmup_builder_fails_closed_on_source_drift() -> None:
    drifted = H3_WARMUP_BUILDER_SOURCE.replace(
        "warmup_reqs.append(req)", "append_warmup(req)"
    )
    with pytest.raises(RuntimeError, match="warmup builder append marker"):
        patcher._patch_h3_two_phase_warmup_builder_source(drifted)
