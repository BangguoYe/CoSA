"""CoSA configuration; the caller manages model loading, data, and training."""
from dataclasses import asdict, dataclass
import math


@dataclass
class CoSAConfig:
    """Choose Full/Rank-k and PEFT-like/packed execution.

    The main controls are mode, implementation, rank, and alpha.
    Packed execution reconstructs weights from NF4 codes and current scales.
    Both implementations optimize the same relative scale field or factors.
    """

    # Full learns the entire scale field; rank factorizes that field as B @ A.
    mode: str = "full"
    # peft adds a correction to the base output; packed uses one effective weight.
    implementation: str = "peft"
    coordinate: str = "relative"
    # Full also uses alpha/rank as its coefficient, without reducing field size.
    rank: int = 8
    alpha: float = 16.0
    # Dropout affects the PEFT correction only; packed requires zero dropout.
    dropout: float = 0.0
    # The paper defaults to the bounded map; HumanEval Base uses legacy_linear.
    # Choices: bounded_positive_tanh, legacy_linear, positive_exp.
    scale_map: str = "bounded_positive_tanh"
    # For the bounded map, log(3) gives multipliers in (1/3, 3).
    scale_log_bound: float = math.log(3.0)

    def __post_init__(self):
        if self.mode not in {"full", "rank"}:
            raise ValueError("mode must be 'full' or 'rank'")
        if self.implementation not in {"peft", "packed"}:
            raise ValueError("implementation must be 'peft' or 'packed'")
        if self.coordinate not in {"relative"}:
            raise ValueError("Only relative optimizer coordinates are supported")
        if not isinstance(self.rank, int) or isinstance(self.rank, bool) or self.rank <= 0:
            raise ValueError("rank must be a positive integer")
        if not math.isfinite(self.alpha) or self.alpha == 0:
            raise ValueError("rank must be positive and alpha finite and nonzero")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")
        if self.scale_map not in {
            "legacy_linear", "positive_exp", "bounded_positive_tanh"
        }:
            raise ValueError("Unknown scale_map")
        if self.scale_map == "bounded_positive_tanh":
            if not math.isfinite(self.scale_log_bound) or self.scale_log_bound <= 0:
                raise ValueError("The bounded map needs a finite positive log bound")
        if self.implementation == "packed" and self.dropout != 0:
            raise ValueError(
                "Single-branch packed execution requires dropout=0. "
                "Use implementation='peft' for historical correction-only dropout."
            )

    @property
    def historical_method(self):
        """Preserve experimental tensor names; the public modes are Full and Rank-k."""
        if self.mode == "full":
            return "peqa"
        return "lorsa"

    @property
    def kappa(self):
        # Apply the coefficient once: s = s_ref * map(kappa * field).
        return self.alpha / self.rank

    def to_dict(self):
        return asdict(self)
