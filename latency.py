"""
latency.py
----------
Reviewer #3: "The computational overhead of the Mahalanobis distance
calculation, particularly the covariance matrix inversion, is not
discussed, and including latency measurements would help demonstrate
suitability for real-time deployment."

Measures each pipeline stage SEPARATELY so the paper can report exactly
where time goes, and explicitly confirms the covariance inversion is paid
once (at warm-up), not on the online per-message path.
"""

import time
from typing import List

import numpy as np
import pandas as pd

from config import EASUVConfig
from features import SemanticEncoder, _stylometric_features
from gates import evaluate_dual_gate, mahalanobis_score, velocity_score
from user_profile import UserProfile


def _time_block(fn, n_repeats: int = 100):
    times = []
    for _ in range(n_repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000.0)  # ms
    return np.mean(times), np.std(times)


def measure_latency(
    sample_texts: List[str],
    cfg: EASUVConfig,
    encoder: SemanticEncoder,
    n_repeats: int = 100,
) -> pd.DataFrame:
    """
    sample_texts: a handful of representative messages (doesn't need to be huge --
    we're timing per-message cost, repeated n_repeats times each).
    Returns a tidy table: component, mean_ms, std_ms -- matches the exact
    table shape requested in the review notes.
    """
    text = sample_texts[0]

    # --- Embedding generation ---
    embed_mean, embed_std = _time_block(lambda: encoder.encode([text]), n_repeats)

    # --- Stylometric extraction ---
    sty_mean, sty_std = _time_block(lambda: _stylometric_features(text), n_repeats)

    # --- Build a warm-up profile once (this pays the O(d^3) covariance
    #     inversion ONE TIME -- timed separately, NOT part of per-message cost) ---
    warmup_vecs = np.random.RandomState(0).normal(size=(cfg.warmup_size, cfg.hybrid_dim)).astype(np.float32)
    prof = UserProfile(config=cfg)

    init_mean, init_std = _time_block(
        lambda: UserProfile(config=cfg).initialize_from_warmup(warmup_vecs), n_repeats=10
    )
    prof.initialize_from_warmup(warmup_vecs)

    x = np.random.RandomState(1).normal(size=cfg.hybrid_dim).astype(np.float32)

    # --- Velocity gate (online, per message) ---
    vel_mean, vel_std = _time_block(lambda: velocity_score(x, prof.centroid), n_repeats)

    # --- Mahalanobis gate (online, per message -- uses PRECOMPUTED cov_inv) ---
    maha_mean, maha_std = _time_block(
        lambda: mahalanobis_score(x, prof.mean, prof.cov_inv), n_repeats
    )

    total_online_mean = embed_mean + sty_mean + vel_mean + maha_mean
    total_online_std = float(np.sqrt(embed_std**2 + sty_std**2 + vel_std**2 + maha_std**2))

    rows = [
        {"component": "MiniLM embedding", "mean_latency_ms": embed_mean, "std_ms": embed_std},
        {"component": "Stylometric extraction", "mean_latency_ms": sty_mean, "std_ms": sty_std},
        {"component": "Velocity gate", "mean_latency_ms": vel_mean, "std_ms": vel_std},
        {"component": "Mahalanobis gate (online)", "mean_latency_ms": maha_mean, "std_ms": maha_std},
        {"component": "Total (per-message, online path)", "mean_latency_ms": total_online_mean, "std_ms": total_online_std},
        {
            "component": f"Covariance inversion (ONE-TIME, at warm-up, d={cfg.hybrid_dim})",
            "mean_latency_ms": init_mean,
            "std_ms": init_std,
        },
    ]
    return pd.DataFrame(rows)
