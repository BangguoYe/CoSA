"""CUDA-only NF4/group64 kernels adapted from the controlled shared backend."""
import torch
try:
    import triton
    import triton.language as tl
except ImportError as exc:
    raise ImportError(
        "Packed CoSA CUDA execution requires Triton; "
        "run python -m pip install -r requirements.txt"
    ) from exc


@triton.jit
def _decode(Q, S, C, W, N: tl.constexpr, B: tl.constexpr):
    # Q stores two code indices per byte; even positions use the high nibble.
    # S has one scale per 64 weights, and C is the 16-entry NF4 codebook.
    i = tl.program_id(0) * B + tl.arange(0, B)
    q = tl.load(Q + i // 2, i < N, other=0).to(tl.int32)
    k = tl.where(i % 2 == 0, q >> 4, q & 15)
    coefficient = tl.load(C + k)
    scale = tl.load(S + i // 64, i < N, other=0)
    tl.store(W + i, coefficient * scale, i < N)


@triton.jit
def _scale_grad(Q, C, GW, GS, GROUPS: tl.constexpr, R: tl.constexpr,
                BF16: tl.constexpr):
    # Each program handles R groups. Sum dW * C(q) over each group's 64 weights
    # to obtain dS without keeping a full decoded coefficient matrix.
    group = tl.program_id(0) * R + tl.arange(0, R)
    i = group[:, None] * 64 + tl.arange(0, 64)[None, :]
    q = tl.load(Q + i // 2, group[:, None] < GROUPS, other=0).to(tl.int32)
    k = tl.where(i % 2 == 0, q >> 4, q & 15)
    coefficient = tl.load(C + k)
    gradient = tl.load(GW + i, group[:, None] < GROUPS, other=0)
    if BF16:
        # Exact BF16 widening compatible with older A100 driver/PTX toolchains.
        raw = gradient.to(tl.uint16, bitcast=True)
        value = (raw.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    else:
        value = gradient.to(tl.float32)
    tl.store(GS + group, tl.sum(value * coefficient, 1), group < GROUPS)


def decode_cuda(packed, scales, code, shape, dtype):
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Packed CoSA supports BF16 or FP32 compute, not FP16")
    output = torch.empty(shape, device=packed.device, dtype=dtype)
    _decode[(triton.cdiv(output.numel(), 4096),)](
        packed, scales, code, output, output.numel(), 4096)
    return output


def scale_gradient_cuda(packed, code, weight_gradient, scales):
    if weight_gradient.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Packed CoSA supports BF16 or FP32 weight gradients")
    output = torch.empty_like(scales)
    _scale_grad[(triton.cdiv(scales.numel(), 16),)](
        packed, code, weight_gradient, output, scales.numel(), 16,
        weight_gradient.dtype == torch.bfloat16)
    return output
