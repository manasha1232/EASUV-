from dataclasses import dataclass

import numpy as np


@dataclass
class GateResult:
    velocity_score: float
    mahalanobis_score: float
    velocity_pass: bool
    mahalanobis_pass: bool

    @property
    def trusted(self) -> bool:
        """
        EASUV dual gate.

        A message is trusted only when BOTH gates pass.
        Therefore, a message is rejected when either gate fails.
        """
        return self.velocity_pass and self.mahalanobis_pass


def velocity_score(
    x: np.ndarray,
    centroid: np.ndarray,
) -> float:
    """
    Cosine-distance velocity.

    d_v = 1 - cosine_similarity(x, centroid)

    Lower values indicate greater similarity to the current
    user profile.
    """

    x = np.asarray(x, dtype=np.float64)
    centroid = np.asarray(centroid, dtype=np.float64)

    x_norm = np.linalg.norm(x)
    centroid_norm = np.linalg.norm(centroid)

    if x_norm == 0.0 or centroid_norm == 0.0:
        return 1.0

    cosine_similarity = float(
        np.dot(x, centroid)
        / (x_norm * centroid_norm)
    )

    # Numerical protection.
    cosine_similarity = np.clip(
        cosine_similarity,
        -1.0,
        1.0,
    )

    return float(1.0 - cosine_similarity)


def mahalanobis_score(
    x: np.ndarray,
    mean: np.ndarray,
    cov_inv: np.ndarray,
) -> float:
    """
    Mahalanobis distance:

        D_M(x) =
        sqrt((x - mu)^T Sigma^-1 (x - mu))

    cov_inv is computed once during warm-up and reused online.
    """

    x = np.asarray(x, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    cov_inv = np.asarray(cov_inv, dtype=np.float64)

    diff = x - mean

    # Compute quadratic form.
    val = float(
        diff @ cov_inv @ diff
    )

    # Numerical round-off can occasionally produce
    # a tiny negative value.
    if val < 0.0:
        val = 0.0

    return float(np.sqrt(val))


def evaluate_dual_gate(
    x: np.ndarray,
    centroid: np.ndarray,
    mean: np.ndarray,
    cov_inv: np.ndarray,
    t_v: float,
    t_m: float,
) -> GateResult:
    """
    Evaluate both EASUV gates.

    Velocity gate:
        dv <= t_v

    Mahalanobis gate:
        dm <= t_m

    Both conditions must hold for the message to be trusted.
    """

    dv = velocity_score(
        x,
        centroid,
    )

    dm = mahalanobis_score(
        x,
        mean,
        cov_inv,
    )

    velocity_pass = (
        dv <= t_v
    )

    mahalanobis_pass = (
        dm <= t_m
    )

    return GateResult(
        velocity_score=dv,
        mahalanobis_score=dm,
        velocity_pass=velocity_pass,
        mahalanobis_pass=mahalanobis_pass,
    )


def evaluate_fixed_cosine(
    x: np.ndarray,
    fixed_centroid: np.ndarray,
    threshold: float,
) -> bool:
    """
    Fixed-cosine baseline.

    The centroid remains frozen at its warm-up value.
    """

    return (
        velocity_score(
            x,
            fixed_centroid,
        )
        <= threshold
    )