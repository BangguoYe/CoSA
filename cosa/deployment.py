"""Absorb CoSA scales into native BNB groups without changing packed codes."""
import torch

from cosa.backends.quant_state import expanded_scales, tensor_digest, with_scales
from cosa.layers.packed import PackedScaleLinear
from cosa.layers.peft import ScaleAdapterLinear, _make_scale_delta
from cosa.parameterizations import scale_multiplier_from_delta


def effective_scales(layer):
    if isinstance(layer, PackedScaleLinear):
        return layer.effective_scales()
    adapter = layer.active_adapters[0]
    field = _make_scale_delta(
        layer.scale_adapter_method, layer.lora_A[adapter], layer.lora_B[adapter]
    )
    multiplier = scale_multiplier_from_delta(
        field.detach().float(), layer.scaling[adapter],
        layer.scale_parameterization, layer.scale_log_bound,
    )
    reference = expanded_scales(layer.get_base_layer().weight.quant_state)
    if reference.numel() != multiplier.numel():
        raise ValueError("Scale field does not align with native quantizer groups")
    return reference.reshape(multiplier.shape) * multiplier


def unwrap_task_heads(model):
    """Retain trained classifier tensors when discarding PEFT scaffolding."""
    for name, layer in list(model.named_modules()):
        if type(layer).__name__ != "ModulesToSaveWrapper":
            continue
        if set(layer.modules_to_save) != {"default"}:
            raise ValueError("Only a single default task head is supported")
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        setattr(parent, child_name, layer.modules_to_save["default"])
    return model


def unwrap_peft(model):
    from peft import PeftModel
    if isinstance(model, PeftModel):
        model = model.get_base_model()
    model = unwrap_task_heads(model)
    if hasattr(model, "peft_config"):
        delattr(model, "peft_config")
    # The exported model no longer contains trainable CoSA modules.
    for key in ("cosa_config", "cosa_target_modules", "cosa_task_type", "cosa_modules_to_save"):
        if hasattr(model, key):
            delattr(model, key)
    return model


@torch.no_grad()
def bake_scales(model, require_positive=False):
    """Return a pure quantized model plus an audit report.

    Nested scale statistics are expanded into FP32. Quantized code bytes remain
    identical. BF16 two-branch and baked forwards can differ by rounding.
    """
    targets = []
    for name, layer in model.named_modules():
        if not isinstance(layer, (ScaleAdapterLinear, PackedScaleLinear)):
            continue
        scales = effective_scales(layer).detach().float().reshape(-1)
        if not torch.isfinite(scales).all():
            raise ValueError(f"Non-finite scales at {name}")
        if require_positive and (scales <= 0).any():
            raise ValueError(f"Non-positive scales at {name}")
        base = layer.base_layer
        if scales.numel() != base.weight.quant_state.absmax.numel():
            raise ValueError(f"Non-native scale grouping at {name}")
        if isinstance(layer, PackedScaleLinear):
            reference_nested = layer.reference_nested
        else:
            reference_nested = bool(base.weight.quant_state.nested)
        targets.append((name, base, scales, reference_nested))
    if not targets:
        raise ValueError("No CoSA scale layers to bake")

    report = []
    for name, base, scales, reference_nested in targets:
        before = tensor_digest(base.weight.data)
        old_state = base.weight.quant_state
        base.weight.quant_state = with_scales(old_state, scales)
        # Params4bit also exposes this compatibility alias in some BNB versions.
        if hasattr(base, "quant_state"):
            base.quant_state = base.weight.quant_state
        after = tensor_digest(base.weight.data)
        if before != after:
            raise RuntimeError(f"Packed codes changed during baking at {name}")
        parent_name, _, child_name = name.rpartition(".")
        setattr(model.get_submodule(parent_name), child_name, base)
        report.append({
            "layer": name,
            "packed_code_sha256": after,
            "nested_statistics_expanded": reference_nested,
            "minimum_scale": float(scales.min()),
            "maximum_scale": float(scales.max()),
        })
    model = unwrap_peft(model)
    model.requires_grad_(False)
    return model.eval(), report
