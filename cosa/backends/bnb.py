"""Historical two-branch bitsandbytes correction and its original backward.

The BF16 casts and multiplication order are deliberate reproduction details.
"""
import torch
import torch.nn.functional as F
import bitsandbytes as bnb

from cosa.parameterizations import _correction_factor_and_derivative

class BnbScaleAdapterFunction(torch.autograd.Function):
    """Compute the BNB scale-correction branch and its custom gradients.

    The frozen base layer supplies its usual output. This function computes
    a linear correction with W_dequant * (scale_multiplier - 1), without
    making the dense weight a trainable parameter. Backward reduces gradients
    within each quantization group onto the scale grid. Neither the packed
    codes nor the reference quantization state receive gradients.
    """
    @staticmethod
    @torch.cuda.amp.custom_fwd(cast_inputs=torch.bfloat16)
    def forward(ctx, x, scale_delta, weight_4bit, quant_state, block_size, scaling, parameterization, scale_log_bound):
        compute_dtype = x.dtype
        w_fp = bnb.functional.dequantize_4bit(weight_4bit, quant_state).to(compute_dtype)

        correction, _ = _correction_factor_and_derivative(
            scale_delta.float(), scaling, parameterization, scale_log_bound
        )
        # Expand the [out, groups] field to [out, in] for elementwise correction.
        delta_up = torch.repeat_interleave(correction.to(compute_dtype), block_size, dim=1)
        if delta_up.shape[1] != w_fp.shape[1]:
            delta_up = delta_up[:, : w_fp.shape[1]]

        delta_w = w_fp * delta_up
        output = F.linear(x, delta_w)

        ctx.save_for_backward(x.detach(), scale_delta.detach())
        ctx.weight_4bit = weight_4bit
        ctx.quant_state = quant_state
        ctx.block_size = block_size
        ctx.scaling = scaling
        ctx.parameterization = parameterization
        ctx.scale_log_bound = scale_log_bound
        return output

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, grad_output):
        x, scale_delta = ctx.saved_tensors
        block_size = ctx.block_size
        scaling = ctx.scaling
        parameterization = ctx.parameterization
        scale_log_bound = ctx.scale_log_bound

        compute_dtype = grad_output.dtype
        x = x.to(compute_dtype)
        scale_delta = scale_delta.to(compute_dtype)
        w_fp = bnb.functional.dequantize_4bit(ctx.weight_4bit, ctx.quant_state).to(compute_dtype)

        grad_x = grad_delta = None
        if ctx.needs_input_grad[0]:
            correction, _ = _correction_factor_and_derivative(
                scale_delta.float(), scaling, parameterization, scale_log_bound
            )
            delta_up = torch.repeat_interleave(correction.to(compute_dtype), block_size, dim=1)
            if delta_up.shape[1] != w_fp.shape[1]:
                delta_up = delta_up[:, : w_fp.shape[1]]
            grad_x = grad_output @ (w_fp * delta_up)

        if ctx.needs_input_grad[1]:
            # Compute dW, apply the map derivative, then reduce each quantization group.
            grad_out_2d = grad_output.reshape(-1, grad_output.shape[-1])
            x_2d = x.reshape(-1, x.shape[-1])
            grad_delta_w = grad_out_2d.T @ x_2d
            _, derivative = _correction_factor_and_derivative(
                scale_delta.float(), scaling, parameterization, scale_log_bound
            )
            derivative_up = torch.repeat_interleave(
                derivative.to(compute_dtype), block_size, dim=1
            )
            if derivative_up.shape[1] != w_fp.shape[1]:
                derivative_up = derivative_up[:, : w_fp.shape[1]]
            grad_delta_up = grad_delta_w * w_fp * derivative_up

            num_blocks = scale_delta.shape[1]
            # Pad an incomplete final group with zeros before reduction.
            expected_in = num_blocks * block_size
            if expected_in > grad_delta_up.shape[1]:
                grad_delta_up = F.pad(grad_delta_up, (0, expected_in - grad_delta_up.shape[1]))
            grad_delta = grad_delta_up.view(scale_delta.shape[0], num_blocks, block_size).sum(dim=2)

        return grad_x, grad_delta, None, None, None, None, None, None


