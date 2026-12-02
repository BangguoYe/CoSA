"""Small, strict, safe-tensor checkpoints for BOTH CoSA implementations.

All trainable fields/factors and task heads are saved. Optimizer state belongs
to the caller; the exact packed codes and reference scales bind each checkpoint.
"""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from cosa.backends.quant_state import quantized_reference_digest
from cosa.config import CoSAConfig
from cosa.model import get_cosa_model


def save_adapter(model, directory):
    """Save trainable scale parameters and task heads without backbone weights.

    cosa_config.json records the parameterization and a reference digest.
    Loading requires the matching quantized starting model, including its
    codes and reference scales.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            # Clone to avoid shared-storage errors in safetensors; skip frozen tensors.
            state[name] = parameter.detach().cpu().contiguous().clone()
    if not state:
        raise ValueError("The model has no trainable parameters to save")
    metadata = {
        "format_version": 1,
        "config": model.cosa_config.to_dict(),
        "target_modules": model.cosa_target_modules,
        "task_type": model.cosa_task_type,
        "modules_to_save": model.cosa_modules_to_save,
        "quantized_reference_sha256": quantized_reference_digest(model),
        "parameter_names": sorted(state),
    }
    save_file(state, str(directory / "cosa_adapter.safetensors"))
    (directory / "cosa_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def load_adapter(base_model, directory, is_trainable=True):
    """Rebuild from the saved configuration and validate before copying tensors.

    is_trainable=False freezes the model and selects evaluation mode.
    Optimizer and scheduler states are managed separately by the caller.
    """
    directory = Path(directory)
    metadata = json.loads((directory / "cosa_config.json").read_text())
    if metadata["format_version"] != 1:
        raise ValueError("Unsupported CoSA checkpoint version")
    model = get_cosa_model(
        base_model, CoSAConfig(**metadata["config"]),
        metadata["target_modules"], metadata["task_type"],
        metadata["modules_to_save"],
    )
    actual_digest = quantized_reference_digest(model)
    if actual_digest != metadata["quantized_reference_sha256"]:
        raise ValueError("The supplied base has different packed codes or reference scales")
    state = load_file(str(directory / "cosa_adapter.safetensors"), device="cpu")
    parameters = dict(model.named_parameters())
    expected = {name for name, value in parameters.items() if value.requires_grad}
    if set(state) != expected or set(state) != set(metadata["parameter_names"]):
        raise ValueError("Missing or unexpected trainable tensors in the checkpoint")
    for name, tensor in state.items():
        if parameters[name].shape != tensor.shape:
            raise ValueError(f"Shape mismatch at {name}")
    # Validate every key and shape before copying, including saved task heads.
    with torch.no_grad():
        for name, tensor in state.items():
            parameter = parameters[name]
            parameter.copy_(tensor.to(parameter.device, parameter.dtype))
    if not is_trainable:
        model.requires_grad_(False)
        model.eval()
    return model

