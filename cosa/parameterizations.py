"""Scale maps shared by both implementations; kappa is applied exactly once."""
from __future__ import annotations

import torch

SCALE_METHOD_LORSA = "lorsa"
SCALE_METHOD_PEQA = "peqa"
SCALE_PARAMETERIZATION_POSITIVE_EXP = "positive_exp"
SCALE_PARAMETERIZATION_BOUNDED_POSITIVE = "bounded_positive_tanh"
SCALE_PARAMETERIZATION_LEGACY_LINEAR = "legacy_linear"
SCALE_PARAMETERIZATIONS = {
    SCALE_PARAMETERIZATION_POSITIVE_EXP,
    SCALE_PARAMETERIZATION_BOUNDED_POSITIVE,
    SCALE_PARAMETERIZATION_LEGACY_LINEAR,
}

def scale_multiplier_from_delta(
    scale_delta: torch.Tensor,
    scaling: float,
    parameterization: str,
    scale_log_bound: float | None = None,
) -> torch.Tensor:
    """Map scale fields to multipliers; a zero field must give exactly one.

    Let z = scaling * scale_delta:
      legacy_linear:         1 + z (signed scales are allowed)
      positive_exp:          exp(z)
      bounded_positive_tanh: exp(b * tanh(z / b))，b = scale_log_bound

    Inputs and outputs are scale grids with shape [out, groups].
    scaling = alpha/rank is applied here once; callers must not apply it again.
    """
    parameterization = str(parameterization).lower()
    if parameterization == SCALE_PARAMETERIZATION_POSITIVE_EXP:
        return torch.exp(scale_delta * float(scaling))
    if parameterization == SCALE_PARAMETERIZATION_BOUNDED_POSITIVE:
        if scale_log_bound is None or float(scale_log_bound) <= 0.0:
            raise ValueError("bounded_positive_tanh requires scale_log_bound > 0")
        bound = float(scale_log_bound)
        z = scale_delta * float(scaling)
        return torch.exp(bound * torch.tanh(z / bound))
    if parameterization == SCALE_PARAMETERIZATION_LEGACY_LINEAR:
        return 1.0 + scale_delta * float(scaling)
    raise ValueError(f"Unknown scale parameterization: {parameterization}")


def _correction_factor_and_derivative(
    scale_delta: torch.Tensor,
    scaling: float,
    parameterization: str,
    scale_log_bound: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    multiplier = scale_multiplier_from_delta(
        scale_delta, scaling, parameterization, scale_log_bound
    )
    correction = multiplier - 1.0
    if parameterization == SCALE_PARAMETERIZATION_POSITIVE_EXP:
        derivative = multiplier * float(scaling)
    elif parameterization == SCALE_PARAMETERIZATION_BOUNDED_POSITIVE:
        bound = float(scale_log_bound)
        tanh_value = torch.tanh(scale_delta * float(scaling) / bound)
        derivative = multiplier * float(scaling) * (1.0 - tanh_value.square())
    else:
        derivative = torch.full_like(scale_delta, float(scaling))
    return correction, derivative


