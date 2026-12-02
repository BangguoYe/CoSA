"""Read or replace BNB scales without re-quantizing the weight codes."""
import hashlib

import torch
import bitsandbytes as bnb
from bitsandbytes.functional import QuantState


def expanded_scales(state):
    if not state.nested:
        return state.absmax.detach().float()
    if state.state2 is None or state.offset is None:
        raise ValueError("Nested quantization is missing state2 or offset")
    values = bnb.functional.dequantize_blockwise(state.absmax, state.state2)
    return values.float() + state.offset.to(values.device)


def with_scales(state, scales, dtype=None):
    if scales.numel() != state.absmax.numel():
        raise ValueError("Scale count does not match the original quantization groups")
    if dtype is None:
        dtype = state.dtype
    return QuantState(
        absmax=scales.detach().reshape(-1).float().contiguous(),
        shape=state.shape,
        code=state.code,
        blocksize=state.blocksize,
        quant_type=state.quant_type,
        dtype=dtype,
    )


def tensor_digest(tensor):
    data = tensor.detach().contiguous().cpu()
    raw = data.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def quantized_reference_digest(model):
    """Bind a small adapter checkpoint to the exact codes AND reference scales."""
    digest = hashlib.sha256()
    found = 0
    for name, layer in model.named_modules():
        if not isinstance(layer, bnb.nn.Linear4bit):
            continue
        found += 1
        state = layer.weight.quant_state
        digest.update(name.encode())
        digest.update(tensor_digest(layer.weight.data).encode())
        digest.update(tensor_digest(expanded_scales(state)).encode())
        digest.update(tensor_digest(state.code).encode())
        digest.update(str((state.shape, state.blocksize, state.quant_type)).encode())
    if found == 0:
        raise ValueError("No supported quantized reference layers found")
    return digest.hexdigest()
