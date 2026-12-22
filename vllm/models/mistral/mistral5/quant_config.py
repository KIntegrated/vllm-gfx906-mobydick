# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantization config for Mistral 5."""

from typing import Any

import torch

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.modelopt import build_linear_method
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.platforms import current_platform


class Mistral5QuantConfig(QuantizationConfig):
    """Packed MXFP4 routed experts, with the other linears in MXFP8 or BF16.

    Linears that checkpoints never quantize are built without a quant config.
    """

    def __init__(self, mxfp8_linears: bool) -> None:
        super().__init__()
        self.mxfp8_linears = mxfp8_linears

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "mistral5"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        from vllm.platforms.rocm import on_gfx906

        # gfx906 has no usable bf16 path, so its kernels run fp16.
        if on_gfx906():
            return [torch.bfloat16, torch.float16]
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 90

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Mistral5QuantConfig":
        return cls(config["mxfp8_linears"])

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            if current_platform.is_rocm():
                from vllm.platforms.rocm import on_gfx906

                if on_gfx906():
                    # gfx906 has no matrix cores, so upstream's ROCm MXFP4
                    # backends cannot run. Use the fork's dot2/dot4 kernels,
                    # which read the packed checkpoint layout directly.
                    from vllm.model_executor.layers.quantization.gfx906_mxfp4 import (
                        Gfx906Mxfp4MoEMethod,
                    )

                    limit = getattr(
                        layer.moe_config, "activation_clamped_relu2_limit", None
                    )
                    return Gfx906Mxfp4MoEMethod(
                        layer.moe_config, clamp_scale=float(limit or 16.0)
                    )
                from vllm.models.mistral.mistral5.amd import (
                    mxfp4_routed_experts as rocm_mxfp4,
                )

                return rocm_mxfp4.MistralMxfp4Mxfp8MoEMethod(layer.moe_config)
            return Mxfp4MoEMethod(layer.moe_config)
        if isinstance(layer, LinearBase):
            if self.mxfp8_linears:
                return build_linear_method(self, "MXFP8", prefix)
            import os

            if (
                os.environ.get("VLLM_GFX906_W4A8", "0") == "1"
                and current_platform.is_rocm()
            ):
                from vllm.platforms.rocm import on_gfx906

                if on_gfx906():
                    from vllm.model_executor.layers.quantization.gfx906_w4a8 import (
                        Gfx906W4A8LinearMethod,
                    )

                    return Gfx906W4A8LinearMethod()
            return UnquantizedLinearMethod()
        return None
