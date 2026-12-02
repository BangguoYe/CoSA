"""PEFT-like CoSA: frozen base output plus a scale correction.

PEQA is the old internal name for Full; LoRSA is the old name for Rank-k.
Tensor names and numerical operation order follow the experimental code.
"""
from __future__ import annotations

import functools
import math
from typing import Any, Optional

import torch
import torch.nn as nn
from peft.tuners.lora.layer import LoraLayer
from peft.tuners.tuners_utils import check_adapters_to_merge

from cosa.parameterizations import (
    SCALE_METHOD_LORSA, SCALE_METHOD_PEQA,
    SCALE_PARAMETERIZATION_POSITIVE_EXP,
    SCALE_PARAMETERIZATION_BOUNDED_POSITIVE,
    SCALE_PARAMETERIZATIONS,
)
from cosa.backends.bnb import BnbScaleAdapterFunction

import bitsandbytes as bnb


def _make_scale_delta(method: str, lora_A: nn.Module, lora_B: nn.Module) -> torch.Tensor:
    if method == SCALE_METHOD_LORSA:
        return lora_B.weight @ lora_A.weight
    if method == SCALE_METHOD_PEQA:
        return lora_A.weight
    raise ValueError(f"Unknown scale adapter method: {method}")


class IdentityNoParams(nn.Module):
    def forward(self, x):  # pragma: no cover - PEQA never calls this as a layer.
        return x


class ScaleAdapterLinear(torch.nn.Module, LoraLayer):
    """Adapt a quantized linear layer through its group scales.

    The quantization block size determines the scale-grid shape. PEQA (Full)
    stores a direct field, while LoRSA (Rank-k) stores its A/B factors.
    A zero field gives a multiplier of one and preserves the initial output.
    The BNB function handles the correction and its backward pass; NF4 codes
    remain frozen.
    """
    default_scale_adapter_method = SCALE_METHOD_LORSA

    def __init__(
        self,
        base_layer: torch.nn.Module,
        adapter_name: str,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        init_lora_weights: bool = True,
        use_rslora: bool = False,
        use_dora: bool = False,
        use_alora: bool = False,
        lora_bias: bool = False,
        scale_parameterization: str | None = None,
        scale_log_bound: float | None = None,
        lora_config=None,
        **kwargs,
    ) -> None:
        if use_dora or use_alora or lora_bias:
            raise ValueError("LoRSA/PEQA scale adapters do not support DoRA, aLoRA, or lora_bias.")

        super().__init__()
        LoraLayer.__init__(self, base_layer)
        self.fan_in_fan_out = False

        method = getattr(lora_config, "scale_adapter_method", self.default_scale_adapter_method)
        method = str(method).lower()
        if method not in {SCALE_METHOD_LORSA, SCALE_METHOD_PEQA}:
            raise ValueError(f"Unknown scale adapter method: {method}")

        self.scale_adapter_method = method
        parameterization = scale_parameterization
        if parameterization is None:
            parameterization = getattr(
                lora_config, "scale_parameterization", SCALE_PARAMETERIZATION_POSITIVE_EXP
            )
        parameterization = str(parameterization).lower()
        if parameterization not in SCALE_PARAMETERIZATIONS:
            raise ValueError(f"Unknown scale parameterization: {parameterization}")
        self.scale_parameterization = parameterization
        self.scale_log_bound = scale_log_bound
        if self.scale_log_bound is None:
            self.scale_log_bound = getattr(lora_config, "scale_log_bound", None)
        if self.scale_parameterization == SCALE_PARAMETERIZATION_BOUNDED_POSITIVE:
            if self.scale_log_bound is None or float(self.scale_log_bound) <= 0.0:
                raise ValueError("bounded_positive_tanh requires scale_log_bound > 0")
            self.scale_log_bound = float(self.scale_log_bound)
        self.scale_adapter_backend = "bnb"
        self.block_size = 64
        self.quant_axis = 1
        self.scale_shape: tuple[int, int] = (0, 0)

        self._active_adapter = adapter_name
        self.update_layer(
            adapter_name,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            init_lora_weights=init_lora_weights,
            use_rslora=use_rslora,
        )

    def update_layer(
        self,
        adapter_name,
        r,
        lora_alpha,
        lora_dropout,
        init_lora_weights,
        use_rslora,
        **kwargs,
    ):
        if r <= 0:
            raise ValueError(f"`r` should be a positive integer value but the value passed is {r}")
        if use_rslora:
            raise ValueError("RS-LoRA scaling is not defined for LoRSA/PEQA scale adapters.")

        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        if lora_dropout > 0.0:
            dropout_layer = nn.Dropout(p=lora_dropout)
        else:
            dropout_layer = nn.Identity()
        self.lora_dropout[adapter_name] = dropout_layer

        base_layer = self.get_base_layer()
        quant_state = base_layer.weight.quant_state
        self.block_size = int(quant_state.blocksize)
        # Each output row has its own groups of 64 input weights.
        n_rows = self.out_features
        n_cols = self.in_features // self.block_size
        self.scale_shape = (n_rows, n_cols)

        if self.scale_adapter_method == SCALE_METHOD_LORSA:
            self.lora_A[adapter_name] = nn.Linear(n_cols, r, bias=False)
            self.lora_B[adapter_name] = nn.Linear(r, n_rows, bias=False)
        else:
            self.lora_A[adapter_name] = nn.Linear(n_cols, n_rows, bias=False)
            self.lora_B[adapter_name] = IdentityNoParams()

        self.lora_bias[adapter_name] = False
        self.use_dora[adapter_name] = False
        self.use_rslora[adapter_name] = False
        self.scaling[adapter_name] = lora_alpha / r

        self.reset_scale_adapter_parameters(adapter_name, init_lora_weights)
        self._move_adapter_to_device_of_base_layer(adapter_name)
        self.set_adapter(self.active_adapters, inference_mode=kwargs.get("inference_mode", False))


    def reset_scale_adapter_parameters(self, adapter_name, init_lora_weights):
        if init_lora_weights is False:
            return
        if self.scale_adapter_method == SCALE_METHOD_PEQA:
            nn.init.zeros_(self.lora_A[adapter_name].weight)
            return

        if init_lora_weights is True:
            nn.init.kaiming_uniform_(self.lora_A[adapter_name].weight, a=math.sqrt(5))
        elif isinstance(init_lora_weights, str) and init_lora_weights.lower() == "gaussian":
            nn.init.normal_(self.lora_A[adapter_name].weight, std=1 / self.r[adapter_name])
        else:
            raise ValueError(f"Unknown initialization init_lora_weights={init_lora_weights!r}")
        nn.init.zeros_(self.lora_B[adapter_name].weight)

    def merge(self, safe_merge: bool = False, adapter_names: Optional[list[str]] = None) -> None:
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if adapter_names:
            raise NotImplementedError(
                "Use cosa.bake_scales(model) to export learned group scales. "
                "PEFT merge_and_unload() cannot merge CoSA scale fields."
            )

    def unmerge(self) -> None:
        if self.merged:
            raise NotImplementedError("Baked CoSA scales cannot be unmerged")

    def get_delta_weight(self, adapter):
        return _make_scale_delta(self.scale_adapter_method, self.lora_A[adapter], self.lora_B[adapter])

    def _mixed_batch_forward(
        self, x: torch.Tensor, *args: Any,
        adapter_names: list[str], **kwargs: Any,
    ) -> torch.Tensor:
        raise NotImplementedError("Mixed adapter batches are not supported for LoRSA/PEQA scale adapters.")

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        self._check_forward_args(x, *args, **kwargs)
        adapter_names = kwargs.pop("adapter_names", None)

        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            return self.base_layer(x, *args, **kwargs)
        if adapter_names is not None:
            return self._mixed_batch_forward(x, *args, adapter_names=adapter_names, **kwargs)
        if self.merged:
            return self.base_layer(x, *args, **kwargs)

        result = self.base_layer(x, *args, **kwargs)
        result = result.clone()

        for active_adapter in self.active_adapters:
            if active_adapter not in self.lora_A.keys():
                continue

            lora_A = self.lora_A[active_adapter]
            lora_B = self.lora_B[active_adapter]
            dropout = self.lora_dropout[active_adapter]
            scaling = self.scaling[active_adapter]

            requires_conversion = not torch.is_autocast_enabled()
            if requires_conversion:
                expected_dtype = result.dtype
                x = self._cast_input_dtype(x, lora_A.weight.dtype)

            x_dropped = dropout(x.to(lora_A.weight.dtype))
            scale_delta = _make_scale_delta(self.scale_adapter_method, lora_A, lora_B)

            weight = self.get_base_layer().weight
            output = BnbScaleAdapterFunction.apply(
                x_dropped,
                scale_delta,
                weight,
                weight.quant_state,
                self.block_size,
                scaling,
                self.scale_parameterization,
                self.scale_log_bound,
            )

            if requires_conversion:
                output = output.to(expected_dtype)
            result = result + output

        return result

    def extra_repr(self) -> str:
        return (
            f"method={self.scale_adapter_method}, backend={self.scale_adapter_backend}, "
            f"scale_shape={self.scale_shape}, block_size={self.block_size}, quant_axis={self.quant_axis}, "
            f"scale_parameterization={self.scale_parameterization}, "
            f"scale_log_bound={self.scale_log_bound}"
        )


class LoRSAScaleAdapterLinear(ScaleAdapterLinear):
    default_scale_adapter_method = SCALE_METHOD_LORSA


class PEQAScaleAdapterLinear(ScaleAdapterLinear):
    default_scale_adapter_method = SCALE_METHOD_PEQA


def get_custom_module_mapping(
    method: str = SCALE_METHOD_LORSA,
    scale_parameterization: str = SCALE_PARAMETERIZATION_POSITIVE_EXP,
    scale_log_bound: float | None = None,
) -> dict[type[nn.Module], Any]:
    method = str(method).lower()
    if method == SCALE_METHOD_LORSA:
        adapter_cls = LoRSAScaleAdapterLinear
    elif method == SCALE_METHOD_PEQA:
        adapter_cls = PEQAScaleAdapterLinear
    else:
        raise ValueError(f"Unknown scale adapter method: {method}")

    configured_adapter_cls = functools.partial(
        adapter_cls,
        scale_parameterization=scale_parameterization,
        scale_log_bound=scale_log_bound,
    )
    return {bnb.nn.Linear4bit: configured_adapter_cls}
