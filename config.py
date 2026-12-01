from dataclasses import dataclass
from typing import Literal


Method = Literal[
    "fixed_cosine",
    "velocity_only",
    "mahalanobis_only",
    "easuv",
]


@dataclass
class EASUVConfig:

    # ========================================================
    # FEATURE DIMENSIONS
    # ========================================================

    embedding_dim: int = 384

    stylometric_dim: int = 4

    hybrid_dim: int = 388

    # ========================================================
    # PROFILE INITIALIZATION
    # ========================================================

    warmup_size: int = 50

    # Mahalanobis threshold:
    # 95th percentile of warm-up distances.
    mahalanobis_percentile: float = 95.0

    # ========================================================
    # VELOCITY GATE
    # ========================================================

    alpha: float = 0.10

    # Velocity threshold:
    # 95th percentile of warm-up velocity scores.
    velocity_percentile: float = 95.0

    # ========================================================
    # COVARIANCE REGULARIZATION
    # ========================================================

    # Required because:
    #
    # d = 388
    # warm-up samples = 50
    #
    # Therefore the covariance is rank deficient.
    cov_reg_lambda: float = 1e-3

    # ========================================================
    # ATTACK PROTOCOL
    # ========================================================

    attack_every_n: int = 10

    attack_types: tuple = (
        "CAI",
        "STDI",
    )

    # ========================================================
    # METHOD
    # ========================================================

    method: Method = "easuv"

    # ========================================================
    # REPRODUCIBILITY
    # ========================================================

    random_seed: int = 42

    # ========================================================
    # VALIDATION
    # ========================================================

    def __post_init__(self):

        if self.embedding_dim <= 0:
            raise ValueError(
                "embedding_dim must be positive."
            )

        if self.stylometric_dim <= 0:
            raise ValueError(
                "stylometric_dim must be positive."
            )

        if (
            self.hybrid_dim
            != self.embedding_dim
            + self.stylometric_dim
        ):
            raise ValueError(
                "hybrid_dim must equal "
                "embedding_dim + stylometric_dim."
            )

        if self.warmup_size < 2:
            raise ValueError(
                "warmup_size must be >= 2."
            )

        if not (
            0.0
            < self.mahalanobis_percentile
            < 100.0
        ):
            raise ValueError(
                "mahalanobis_percentile must "
                "be between 0 and 100."
            )

        if not (
            0.0
            < self.velocity_percentile
            < 100.0
        ):
            raise ValueError(
                "velocity_percentile must "
                "be between 0 and 100."
            )

        if not (
            0.0 < self.alpha <= 1.0
        ):
            raise ValueError(
                "alpha must satisfy "
                "0 < alpha <= 1."
            )

        if self.cov_reg_lambda <= 0:
            raise ValueError(
                "cov_reg_lambda must be > 0."
            )

        if self.attack_every_n <= 0:
            raise ValueError(
                "attack_every_n must be > 0."
            )

    def as_dict(self) -> dict:
        return self.__dict__.copy()


DEFAULT_CONFIG = EASUVConfig()


# ============================================================
# REVIEWER SENSITIVITY EXPERIMENTS
# ============================================================

ALPHA_SWEEP = [
    0.05,
    0.10,
    0.20,
    0.30,
]


WARMUP_SWEEP = [
    25,
    50,
    100,
]


ATTACK_FREQ_SWEEP = [
    5,
    10,
    20,
]


METHODS = [
    "fixed_cosine",
    "velocity_only",
    "mahalanobis_only",
    "easuv",
]