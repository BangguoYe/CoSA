"""Packed NF4 autograd core for CoSA scale adaptation.

CUDA kernels are imported only on first CUDA execution. CPU execution is a
small mathematical reference for verification, not a performance implementation.
No decoded coefficient matrix is retained between operations. CUDA training
still materializes a temporary weight and, for CoSA, a temporary weight gradient.
"""
import torch
from torch.nn import functional as F


def compute_dtype(inputs):
    if inputs.is_cuda and torch.is_autocast_enabled():
        return torch.get_autocast_gpu_dtype()
    if inputs.device.type == "cpu" and torch.is_autocast_cpu_enabled():
        return torch.get_autocast_cpu_dtype()
    return inputs.dtype


def reference_decode(packed, scales, code, shape, dtype):
    """Decode actual BNB nibble order; this reference allocates dense temporaries."""
    raw = packed.reshape(-1)
    indices = torch.stack((raw >> 4, raw & 15), dim=-1).reshape(-1)
    values = code[indices[:shape[0] * shape[1]].long()].float()
    return (values.reshape(-1, 64) * scales.reshape(-1, 1)).reshape(shape).to(dtype)


def decode(packed, scales, code, shape, dtype):
    if packed.device.type == "cpu":
        return reference_decode(packed, scales, code, shape, dtype)
    from cosa.backends.triton_nf4 import decode_cuda
    return decode_cuda(packed, scales, code, shape, dtype)


def scale_gradient(packed, code, weight_gradient, scales):
    if packed.device.type == "cpu":
        # Independent of reference_decode: only a transient CPU test oracle.
        raw = packed.reshape(-1)
        indices = torch.stack((raw >> 4, raw & 15), dim=-1).reshape(-1)
        coeff = code[indices[:weight_gradient.numel()].long()].float()
        return (weight_gradient.float().reshape(-1, 64) *
                coeff.reshape(-1, 64)).sum(-1).reshape_as(scales)
    from cosa.backends.triton_nf4 import scale_gradient_cuda
    return scale_gradient_cuda(packed, code, weight_gradient, scales)


class PackedLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, scales, packed, code, bias, shape):
        weight = decode(packed, scales, code, shape, inputs.dtype)
        ctx.scale_trainable = ctx.needs_input_grad[1]
        if ctx.scale_trainable:
            ctx.save_for_backward(inputs, scales, packed, code)
        else:
            # Frozen scales need neither dW nor saved input activations.
            ctx.save_for_backward(scales, packed, code)
        ctx.shape = shape
        return F.linear(inputs, weight, None if bias is None else bias.to(inputs.dtype))

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.scale_trainable:
            inputs, scales, packed, code = ctx.saved_tensors
        else:
            scales, packed, code = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        grad_input = grad_scales = grad_bias = None
        # Disable autocast here: the explicit forward compute dtype defines GEMMs.
        with torch.autocast(grad_output.device.type, enabled=False):
            if ctx.needs_input_grad[0]:
                weight = decode(packed, scales, code, ctx.shape, grad_output.dtype)
                grad_input = grad_output @ weight
                del weight
            if ctx.scale_trainable:
                grad_weight = (grad_output.reshape(-1, grad_output.shape[-1]).T @
                               inputs.reshape(-1, inputs.shape[-1]).to(grad_output.dtype))
                grad_scales = scale_gradient(packed, code, grad_weight, scales)
            if ctx.needs_input_grad[4]:
                grad_bias = grad_output.reshape(-1, grad_output.shape[-1]).sum(0)
        return grad_input, grad_scales, None, None, grad_bias, None
