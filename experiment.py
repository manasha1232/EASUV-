"""
experiment.py
-------------
Runs ONE (method, config) combination over ALL victim streams and returns a
tidy results table (Sec 8 of review notes: save every result, don't just print).

Methods (Experiment 2 / the most important ablation Reviewer #3 asked for):
  - fixed_cosine       : centroid frozen at warm-up mean, cosine distance only
  - velocity_only       : EWMA-adaptive centroid, cosine distance only
  - mahalanobis_only    : structural gate only, no velocity check
  - easuv               : full dual gate (velocity AND mahalanobis), Sec III.E
"""

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


from attacks import StreamEntry
from config import EASUVConfig
from features import SemanticEncoder, build_hybrid_features
from gates import evaluate_dual_gate, mahalanobis_score, velocity_score
from user_profile import UserProfile
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)


def _score_message(method: str, x: np.ndarray, prof: UserProfile, cfg: EASUVConfig):
    """
    Returns (anomaly_score, trusted) for one message under one method.
    anomaly_score is continuous and higher = more anomalous (used for ROC-AUC);
    trusted is the binary accept/reject decision (used to decide whether the
    profile gets updated).
    """
    if method == "fixed_cosine":
        dv = velocity_score(x, prof.fixed_centroid)
        return dv, dv <= prof.t_v

    if method == "velocity_only":
        dv = velocity_score(x, prof.centroid)
        return dv, dv <= prof.t_v

    if method == "mahalanobis_only":
        dm = mahalanobis_score(x, prof.mean, prof.cov_inv)
        return dm, dm <= prof.t_m

    if method == "easuv":
        gr = evaluate_dual_gate(x, prof.centroid, prof.mean, prof.cov_inv, prof.t_v, prof.t_m)
        # Combined anomaly score for ROC-AUC: how far past its OWN threshold is
        # the worse-offending gate (paper: "rejected if EITHER gate exceeds
        # its threshold" -> use the max normalized excess).
        score = max(gr.velocity_score / prof.t_v, gr.mahalanobis_score / prof.t_m)
        return score, gr.trusted

    raise ValueError(f"Unknown method: {method}")


def run_single_experiment(
    method: str,
    cfg: EASUVConfig,
    streams: Dict[str, List[StreamEntry]],
    encoder: SemanticEncoder,
) -> pd.DataFrame:
    """Returns one row per (author, message) with attack label, score, decision."""
    rows = []

    for author_id, stream in streams.items():
        texts = [e.text for e in stream]
        hfv = build_hybrid_features(texts, encoder)

        warmup_vecs = hfv[: cfg.warmup_size]
        prof = UserProfile(config=cfg)
        prof.initialize_from_warmup(warmup_vecs)

        for entry, x in zip(stream[cfg.warmup_size :], hfv[cfg.warmup_size :]):
            score, trusted = _score_message(method, x, prof, cfg)

            rows.append(
                {
                    "method": method,
                    "author": author_id,
                    "alpha": cfg.alpha,
                    "warmup": cfg.warmup_size,
                    "attack_every_n": cfg.attack_every_n,
                    "is_attack": int(entry.is_attack),
                    "attack_type": entry.attack_type,  # "" | "CAI" | "STDI"
                    "score": score,
                    "trusted": trusted,
                }
            )

            # Only EASUV / velocity_only adapt their centroid, and only on trust
            # (paper Eq. 13-14: profile update happens iff message is trusted).
            if trusted and method in ("velocity_only", "easuv"):
                prof.update_ewma(x)

    return pd.DataFrame(rows)


def compute_roc_auc_table(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Per (method, author, attack_type) ROC-AUC, using is_attack as label and
    score as the anomaly score. Non-attacked ("") rows are excluded from the
    per-attack-type breakdown but included as the negative class within each
    attack-type comparison (label 0 = legitimate, mixed in for that AUC calc).
    """
    out = []
    for method in results_df["method"].unique():
        m_df = results_df[results_df["method"] == method]
        for author in m_df["author"].unique():
            a_df = m_df[m_df["author"] == author]
            legit = a_df[a_df["is_attack"] == 0]
            for attack_type in ("CAI", "STDI"):
                atk = a_df[a_df["attack_type"] == attack_type]
                if len(atk) == 0:
                    continue
                subset = pd.concat([legit, atk])
                if subset["is_attack"].nunique() < 2:
                    continue  # can't compute AUC with only one class
                auc = roc_auc_score(subset["is_attack"], subset["score"])
                out.append(
                    {
                        "method": method,
                        "author": author,
                        "attack_type": attack_type,
                        "roc_auc": auc,
                        "alpha": a_df["alpha"].iloc[0],
                        "warmup": a_df["warmup"].iloc[0],
                        "attack_every_n": a_df["attack_every_n"].iloc[0],
                    }
                )
    return pd.DataFrame(out)
def compute_binary_metrics(results_df):
    """
    Calculate binary classification metrics.

    Attack = positive class
    Legitimate = negative class

    trusted=True  -> legitimate prediction
    trusted=False -> attack prediction
    """

    df = results_df.copy()

    # Prediction:
    # trusted=False means predicted attack
    # trusted=True means predicted legitimate
    df["predicted_attack"] = (
        ~df["trusted"]
    ).astype(int)

    y_true = df["is_attack"].astype(int)
    y_pred = df["predicted_attack"].astype(int)

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def summarize(auc_df: pd.DataFrame, group_cols=("method", "attack_type")) -> pd.DataFrame:
    """Mean +/- std, median, min, max -- Sec 12 of review notes (Reviewer #1: 'more cross validation')."""
    return (
        auc_df.groupby(list(group_cols))["roc_auc"]
        .agg(mean="mean", std="std", median="median", min="min", max="max", n="count")
        .reset_index()
    )
