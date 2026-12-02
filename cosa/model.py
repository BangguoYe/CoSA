"""Inject CoSA with shared initialization, parameters, and scale maps."""

import bitsandbytes as bnb
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import LoraLayer
from torch import nn

from cosa.config import CoSAConfig
from cosa.layers.packed import PackedScaleLinear, validate_reference
from cosa.layers.peft import ScaleAdapterLinear, get_custom_module_mapping


def _validate_targets(model, target_modules):
    """Validate targets before PEFT can inject weight LoRA into a plain Linear."""
    if not isinstance(target_modules, (list, tuple)) or not target_modules:
        raise ValueError("target_modules must be a nonempty list of module names")
    if any(not isinstance(name, str) or not name for name in target_modules):
        raise ValueError("Every target module name must be a nonempty string")
    if hasattr(model, "peft_config"):
        raise ValueError("Supply a quantized model before adapter injection")

    matched = set()
    for name, layer in model.named_modules():
        selected = [
            target for target in target_modules
            if name == target or name.endswith("." + target)
        ]
        if not selected:
            continue
        if not isinstance(layer, bnb.nn.Linear4bit):
            raise ValueError(f"Target {name} must be a quantized BNB Linear4bit")
        state = layer.weight.quant_state
        if state is None or state.quant_type != "nf4" or state.blocksize != 64:
            raise ValueError(f"Target {name} requires initialized NF4/group64 weights")
        if layer.in_features % 64 or tuple(state.shape) != (layer.out_features, layer.in_features):
            raise ValueError(f"Target {name} requires complete NF4 groups in each row")
        if layer.weight.dtype != torch.uint8 or layer.weight.numel() * 2 != layer.in_features * layer.out_features:
            raise ValueError(f"Target {name} requires uint8 packed NF4 storage")
        if not layer.weight.is_contiguous() or state.code.numel() != 16:
            raise ValueError(f"Target {name} has an unsupported packed layout")
        matched.update(selected)
    missing = set(target_modules) - matched
    if missing:
        raise ValueError(f"Target modules were not found: {sorted(missing)}")


def _use_packed_layers(model, config):
    """Convert scale layers and remove dispatch wrappers while retaining task heads."""
    base = model.get_base_model()
    targets = []
    heads = []
    for name, layer in base.named_modules():
        if type(layer).__name__ == "ModulesToSaveWrapper":
            if (
                set(layer.modules_to_save) != {"default"}
                or layer.active_adapter != "default"
                or layer.disable_adapters
            ):
                raise ValueError("Packed CoSA requires one enabled default task head")
            heads.append((name, layer.modules_to_save["default"]))
        if not isinstance(layer, LoraLayer):
            continue
        if not isinstance(layer, ScaleAdapterLinear):
            raise ValueError("Only CoSA scale layers can use this conversion")
        validate_reference(layer)
        dropout = layer.lora_dropout["default"]
        if isinstance(dropout, nn.Dropout) and dropout.p:
            raise ValueError("Packed CoSA requires dropout=0")
        targets.append((name, layer))

    trainable_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
    training = model.training
    for name, layer in targets:
        parent, _, child = name.rpartition(".")
        setattr(base.get_submodule(parent), child, PackedScaleLinear(layer, config))
    for name, head in heads:
        parent, _, child = name.rpartition(".")
        setattr(base.get_submodule(parent), child, head)

    for key in ("cosa_config", "cosa_target_modules", "cosa_task_type", "cosa_modules_to_save"):
        setattr(base, key, getattr(model, key))
    if hasattr(base, "peft_config"):
        delattr(base, "peft_config")
    trainable_after = sum(p.numel() for p in base.parameters() if p.requires_grad)
    if trainable_after != trainable_before:
        raise RuntimeError("Packed conversion changed the trainable parameter count")
    return base.train(training)


def get_cosa_model(model, config, target_modules, task_type=None, modules_to_save=None):
    """Freeze the quantized backbone and attach trainable CoSA scale parameters.

    Args:
        model: A quantized model, already placed and prepared for k-bit training.
        config: Full/Rank-k, implementation, and scale-map choices.
        target_modules: Projection names or suffixes, e.g. ['q_proj', 'v_proj'].
        task_type: 'CAUSAL_LM', 'SEQ_CLS', or None for a generic model.
        modules_to_save: Additional trainable modules, e.g. ['classifier'].

    Build the optimizer after this call. 'peft' returns a PEFT wrapper; 'packed'
    returns the underlying model with optimized scale layers and retained heads.
    """
    if not isinstance(config, CoSAConfig):
        raise TypeError("config must be a CoSAConfig")
    _validate_targets(model, target_modules)
    options = {
        "r": config.rank,
        "lora_alpha": config.alpha,
        "lora_dropout": config.dropout,
        "target_modules": list(target_modules),
        "modules_to_save": modules_to_save,
        "bias": "none",
    }
    if task_type is not None:
        options["task_type"] = task_type
    peft_config = LoraConfig(**options)
    peft_config.scale_adapter_method = config.historical_method
    peft_config.scale_parameterization = config.scale_map
    peft_config.scale_log_bound = config.scale_log_bound
    peft_config._register_custom_module(get_custom_module_mapping(
        config.historical_method, config.scale_map, config.scale_log_bound
    ))
    result = get_peft_model(model, peft_config)
    result.cosa_config = config
    result.cosa_target_modules = list(target_modules)
    result.cosa_task_type = task_type
    result.cosa_modules_to_save = modules_to_save
    if config.implementation == "packed":
        result = _use_packed_layers(result, config)
    return result
