"""Code-Conditioned Scale Adaptation for Quantized Foundation Models."""

from cosa.config import CoSAConfig
from cosa.model import get_cosa_model
from cosa.checkpoint import load_adapter, save_adapter
from cosa.deployment import bake_scales

__version__ = "0.2.0"
__all__ = [
    "CoSAConfig",
    "get_cosa_model",
    "save_adapter",
    "load_adapter",
    "bake_scales",
]
