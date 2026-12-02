"""Opt-in single-branch scale training with packed codes, no coefficient cache."""
import torch
from torch import nn
from cosa.backends.packed_nf4 import PackedLinearFunction, compute_dtype
from cosa.backends.quant_state import expanded_scales, with_scales
from cosa.parameterizations import scale_multiplier_from_delta


def validate_reference(layer):
    import bitsandbytes as bnb
    base = layer.get_base_layer()
    if not isinstance(base, bnb.nn.Linear4bit):
        raise ValueError("Packed CoSA requires a BNB Linear4bit base")
    state = base.weight.quant_state
    if state is None or state.quant_type != "nf4" or state.blocksize != 64:
        raise ValueError("Packed CoSA requires initialized NF4/group64 weights")
    if base.in_features % 64 or tuple(state.shape) != (base.out_features, base.in_features):
        raise ValueError("Packed CoSA requires complete groups in every weight row")
    if base.weight.data.dtype != torch.uint8 or base.weight.data.numel() * 2 != base.in_features * base.out_features:
        raise ValueError("Packed CoSA requires uint8 packed NF4 codes")
    if not base.weight.data.is_contiguous() or state.code.numel() != 16:
        raise ValueError("Packed CoSA requires contiguous codes and the 16-entry codebook")
    if layer.active_adapters != ["default"] or set(layer.lora_A) != {"default"}:
        raise ValueError("Packed CoSA supports one adapter named default")
    if layer.disable_adapters or layer.merged:
        raise ValueError("Convert an enabled, unmerged adapter")
    if layer.use_dora.get("default", False) or layer.use_rslora.get("default", False):
        raise ValueError("DoRA and RS-LoRA are outside the Packed CoSA protocol")
    if getattr(layer, "lora_bias", {}).get("default", False):
        raise ValueError("Packed CoSA does not support adapter factor biases")
    return base


class PackedBaseLinear(nn.Module):
    def __init__(self, reference_layer):
        super().__init__()
        base = validate_reference(reference_layer)
        self.base_layer = base  # Retained for strict reference binding and export.
        state = base.weight.quant_state
        self.shape = (base.out_features, base.in_features)
        self.in_features, self.out_features = base.in_features, base.out_features
        # Packed data shares storage with base.weight; no duplicate code allocation.
        self.register_buffer("packed", base.weight.data, persistent=False)
        self.register_buffer("code", state.code.detach().float().contiguous(), persistent=False)
        scales = expanded_scales(state).reshape(base.out_features, -1)
        self.register_buffer("scale_reference", scales.clone().contiguous(), persistent=False)
        self.reference_nested = bool(state.nested)
        # Retaining a BNB module for export must not retain a second scale copy.
        # The decoded values are unchanged. Keep the original compression
        # flag for the scale-export report.
        normalized_state = with_scales(state, self.scale_reference)
        base.weight.quant_state = normalized_state
        if hasattr(base, "quant_state"):
            base.quant_state = normalized_state
        self.kappa = float(reference_layer.scaling["default"])

    def linear(self, inputs, scales):
        output = PackedLinearFunction.apply(
            inputs.to(compute_dtype(inputs)), scales, self.packed, self.code,
            self.base_layer.bias, self.shape)
        return output.to(inputs.dtype)


class PackedScaleLinear(PackedBaseLinear):
    def __init__(self, reference_layer, config):
        super().__init__(reference_layer)
        dropout = reference_layer.lora_dropout["default"]
        if isinstance(dropout, nn.Dropout) and dropout.p:
            raise ValueError("Packed CoSA cannot preserve correction-only dropout; use peft")
        self.config = config
        # Reuse the original relative field/factors and their FP32 optimizer leaves.
        self.lora_A = reference_layer.lora_A.to(torch.float32)
        self.lora_B = reference_layer.lora_B.to(torch.float32)

    def effective_scales(self):
        field = self.lora_A["default"].weight
        if self.config.mode == "rank":
            field = self.lora_B["default"].weight @ field
        multiplier = scale_multiplier_from_delta(
            field.float(), self.kappa, self.config.scale_map, self.config.scale_log_bound)
        return self.scale_reference * multiplier

    def forward(self, inputs):
        return self.linear(inputs, self.effective_scales())

