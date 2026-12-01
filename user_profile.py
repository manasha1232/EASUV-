from dataclasses import dataclass

import numpy as np

from config import EASUVConfig


@dataclass
class UserProfile:
    """
    State associated with ONE user's evolving profile.

    EASUV maintains:

        mean
            Warm-up mean used by the structural gate.

        cov_inv
            Regularized inverse covariance.
            Computed ONCE during warm-up.

        centroid
            EWMA centroid used by the velocity gate.

        fixed_centroid
            Frozen warm-up centroid used by the fixed-cosine baseline.

        t_v
            Velocity-gate threshold.

        t_m
            Mahalanobis-gate threshold.
    """

    config: EASUVConfig

    mean: np.ndarray = None
    cov_inv: np.ndarray = None

    centroid: np.ndarray = None
    fixed_centroid: np.ndarray = None

    t_v: float = None
    t_m: float = None

    n_accepted: int = 0

    # --------------------------------------------------------
    # INITIALIZATION
    # --------------------------------------------------------

    def initialize_from_warmup(
        self,
        warmup_vectors: np.ndarray,
    ):
        """
        Initialize the user profile using only legitimate
        warm-up messages.

        Warm-up messages are NOT included in evaluation metrics.
        """

        cfg = self.config

        warmup_vectors = np.asarray(
            warmup_vectors,
            dtype=np.float64,
        )

        if warmup_vectors.ndim != 2:
            raise ValueError(
                "warmup_vectors must be a 2-D array."
            )

        n_samples, dimension = (
            warmup_vectors.shape
        )

        if n_samples < 2:
            raise ValueError(
                "At least two warm-up samples are required."
            )

        # ----------------------------------------------------
        # Mean
        # ----------------------------------------------------

        self.mean = (
            warmup_vectors.mean(
                axis=0
            )
        )

        # Fixed centroid for baseline.
        self.fixed_centroid = (
            self.mean.copy()
        )

        # Adaptive centroid starts from same warm-up mean.
        self.centroid = (
            self.mean.copy()
        )

        # ----------------------------------------------------
        # Covariance
        # ----------------------------------------------------

        # With d=388 and only 50 warm-up samples,
        # the empirical covariance is rank deficient.
        #
        # We therefore:
        #
        #   1. calculate covariance
        #   2. add lambda*I
        #   3. use pinv
        #
        # This makes the structural gate numerically stable.

        cov = np.cov(
            warmup_vectors,
            rowvar=False,
        )

        cov = np.asarray(
            cov,
            dtype=np.float64,
        )

        # Handle one-dimensional covariance defensively.
        if cov.ndim == 0:
            cov = np.array(
                [[float(cov)]],
                dtype=np.float64,
            )

        elif cov.ndim == 1:
            cov = np.diag(cov)

        # Ensure expected dimensionality.
        if cov.shape != (
            dimension,
            dimension,
        ):
            raise ValueError(
                "Covariance matrix shape mismatch: "
                f"expected {(dimension, dimension)}, "
                f"got {cov.shape}"
            )

        # ----------------------------------------------------
        # Symmetrize covariance
        # ----------------------------------------------------

        cov = (
            cov + cov.T
        ) / 2.0

        # ----------------------------------------------------
        # Regularization
        # ----------------------------------------------------

        lambda_reg = float(
            cfg.cov_reg_lambda
        )

        if lambda_reg <= 0:
            raise ValueError(
                "cov_reg_lambda must be > 0."
            )

        cov_reg = (
            cov
            + lambda_reg
            * np.eye(
                dimension,
                dtype=np.float64,
            )
        )

        # Symmetrize again after regularization.
        cov_reg = (
            cov_reg + cov_reg.T
        ) / 2.0

        # ----------------------------------------------------
        # Stable pseudo-inverse
        # ----------------------------------------------------

        self.cov_inv = np.linalg.pinv(
            cov_reg,
            rcond=1e-10,
        )

        # Symmetrize inverse as well.
        self.cov_inv = (
            self.cov_inv
            + self.cov_inv.T
        ) / 2.0

        # ----------------------------------------------------
        # Threshold calibration
        # ----------------------------------------------------

        from gates import (
            velocity_score,
            mahalanobis_score,
        )

        # Velocity distances.
        warmup_velocities = np.array(
            [
                velocity_score(
                    vector,
                    self.fixed_centroid,
                )
                for vector in warmup_vectors
            ],
            dtype=np.float64,
        )

        # Mahalanobis distances.
        warmup_mahalanobis = np.array(
            [
                mahalanobis_score(
                    vector,
                    self.mean,
                    self.cov_inv,
                )
                for vector in warmup_vectors
            ],
            dtype=np.float64,
        )

        # ----------------------------------------------------
        # Remove only non-finite numerical values
        # ----------------------------------------------------

        warmup_velocities = (
            warmup_velocities[
                np.isfinite(
                    warmup_velocities
                )
            ]
        )

        warmup_mahalanobis = (
            warmup_mahalanobis[
                np.isfinite(
                    warmup_mahalanobis
                )
            ]
        )

        if len(warmup_velocities) == 0:
            raise ValueError(
                "No valid warm-up velocity scores."
            )

        if len(warmup_mahalanobis) == 0:
            raise ValueError(
                "No valid warm-up Mahalanobis scores."
            )

        # ----------------------------------------------------
        # Thresholds
        # ----------------------------------------------------

        self.t_v = float(
            np.percentile(
                warmup_velocities,
                cfg.velocity_percentile,
            )
        )

        self.t_m = float(
            np.percentile(
                warmup_mahalanobis,
                cfg.mahalanobis_percentile,
            )
        )

        # ----------------------------------------------------
        # Safety checks
        # ----------------------------------------------------

        if not np.isfinite(self.t_v):
            raise ValueError(
                f"Invalid velocity threshold: {self.t_v}"
            )

        if not np.isfinite(self.t_m):
            raise ValueError(
                f"Invalid Mahalanobis threshold: {self.t_m}"
            )

        # Thresholds must not be negative.
        self.t_v = max(
            self.t_v,
            0.0,
        )

        self.t_m = max(
            self.t_m,
            0.0,
        )

        self.n_accepted = (
            n_samples
        )

        # ----------------------------------------------------
        # Diagnostics
        # ----------------------------------------------------

        print(
            "[profile] "
            f"warmup={n_samples}, "
            f"dimension={dimension}, "
            f"t_v={self.t_v:.6f}, "
            f"t_m={self.t_m:.6f}"
        )

    # --------------------------------------------------------
    # EWMA UPDATE
    # --------------------------------------------------------

    def update_ewma(
        self,
        x: np.ndarray,
    ):
        """
        Update the adaptive centroid only when the message
        has been trusted.

        C_(t+1) =
            alpha*x +
            (1-alpha)*C_t
        """

        alpha = float(
            self.config.alpha
        )

        if not (
            0.0 < alpha <= 1.0
        ):
            raise ValueError(
                "alpha must satisfy 0 < alpha <= 1."
            )

        x = np.asarray(
            x,
            dtype=np.float64,
        )

        self.centroid = (
            alpha * x
            + (1.0 - alpha)
            * self.centroid
        )

        self.n_accepted += 1