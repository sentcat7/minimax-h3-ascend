# Legacy Ascend 910 profile keeps MiniMax-H3 on FP16 and must not import
# CUDA/Triton-only quantization registrations during module initialization.
from __future__ import annotations

import os
from typing import Literal, get_args

from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)

_LEGACY_910 = os.getenv("SGLANG_ASCEND_PROFILE", "").strip().lower() in {
    "legacy_910",
    "legacy_910_d801",
}

if _LEGACY_910:
    QuantizationMethods = Literal["none"]
    QUANTIZATION_METHODS: list[str] = list(get_args(QuantizationMethods))
    _CUSTOMIZED_METHOD_TO_QUANT_CONFIG: dict[str, type[QuantizationConfig]] = {}

    def register_quantization_config(quantization: str):
        def _wrapper(quant_config_cls):
            raise RuntimeError(
                "Quantization is disabled for legacy Ascend 910 MiniMax-H3 FP16 mode"
            )
        return _wrapper

    def get_quantization_config(quantization: str) -> type[QuantizationConfig]:
        raise RuntimeError(
            "Quantization is disabled for legacy Ascend 910 MiniMax-H3 FP16 mode"
        )
else:
    from sglang.multimodal_gen.runtime.layers.quantization.bitsandbytes import (
        BitsAndBytesConfig,
    )
    from sglang.multimodal_gen.runtime.layers.quantization.configs.kitchen_int8_config import (
        KitchenInt8Config,
    )
    from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
    from sglang.multimodal_gen.runtime.layers.quantization.modelopt_fp8 import (
        ModelOptFp8Config as ModelOptFp8DiffusionConfig,
    )
    from sglang.multimodal_gen.runtime.layers.quantization.modelopt_quant import (
        ModelOptFp4Config,
        ModelOptFp8Config,
    )
    from sglang.multimodal_gen.runtime.layers.quantization.modelslim import ModelSlimConfig
    from sglang.multimodal_gen.runtime.layers.quantization.mxfp4 import Mxfp4Config
    from sglang.multimodal_gen.runtime.layers.quantization.mxfp4_npu import NPUMXFP4Config
    from sglang.multimodal_gen.runtime.layers.quantization.mxfp8_npu import MXFP8Config

    QuantizationMethods = Literal[
        "fp8", "modelopt", "modelopt_fp8", "modelopt_fp4", "bitsandbytes",
        "modelslim", "mxfp8", "mxfp4", "mxfp4_npu", "kitchen_int8",
    ]
    QUANTIZATION_METHODS: list[str] = list(get_args(QuantizationMethods))
    _CUSTOMIZED_METHOD_TO_QUANT_CONFIG = {
        "modelopt": ModelOptFp8DiffusionConfig,
        "modelopt_fp8": ModelOptFp8Config,
        "modelopt_fp4": ModelOptFp4Config,
        "bitsandbytes": BitsAndBytesConfig,
        "modelslim": ModelSlimConfig,
        "fp8": Fp8Config,
        "mxfp4": Mxfp4Config,
        "mxfp8": MXFP8Config,
        "mxfp4_npu": NPUMXFP4Config,
        "kitchen_int8": KitchenInt8Config,
    }

    def register_quantization_config(quantization: str):
        def _wrapper(quant_config_cls):
            if quantization in QUANTIZATION_METHODS:
                raise ValueError(f"The quantization method `{quantization}` already exists.")
            if not issubclass(quant_config_cls, QuantizationConfig):
                raise ValueError("The quantization config must subclass QuantizationConfig.")
            _CUSTOMIZED_METHOD_TO_QUANT_CONFIG[quantization] = quant_config_cls
            QUANTIZATION_METHODS.append(quantization)
            return quant_config_cls
        return _wrapper

    def get_quantization_config(quantization: str) -> type[QuantizationConfig]:
        if quantization not in QUANTIZATION_METHODS:
            raise ValueError(f"Invalid quantization method: {quantization}")
        return _CUSTOMIZED_METHOD_TO_QUANT_CONFIG[quantization]

__all__ = [
    "QuantizationMethods", "QuantizationConfig", "get_quantization_config",
    "QUANTIZATION_METHODS", "register_quantization_config",
]
