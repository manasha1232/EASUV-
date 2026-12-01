"""
run_experiments.py
------------------

Complete EASUV experiment suite.

Experiments:
1. Main EASUV reproduction
2. Ablation
3. Alpha sensitivity
4. Warm-up sensitivity
5. Latency / computational overhead
6. Attack-frequency robustness
7. Per-gate contribution

Diagnostic mode:
--diagnose

Only real datasets + real all-MiniLM-L12-v2 results
should be used in the paper.
"""

import argparse
import os

import pandas as pd

import data_loader

from attacks import build_all_streams

from config import (
    ALPHA_SWEEP,
    ATTACK_FREQ_SWEEP,
    METHODS,
    WARMUP_SWEEP,
    EASUVConfig,
)

from experiment import (
    compute_roc_auc_table,
    run_single_experiment,
    summarize,
)

from features import (
    SemanticEncoder,
    build_hybrid_features,
)

from gates import evaluate_dual_gate

from user_profile import UserProfile

from latency import measure_latency


OUT_DIR = "results"


# ============================================================
# DATA LOADING
# ============================================================

def load_data(args):

    if args.use_synthetic:

        print(
            "[data] Using SYNTHETIC data -- "
            "pipeline testing only."
        )

        authors = data_loader.load_synthetic_authors(
            n_authors=12
        )

        spam = data_loader.load_synthetic_spam()

        return authors, spam

    print(
        "[data] Loading Blog Authorship Corpus "
        f"({'auto-download' if args.blog_dir is None else args.blog_dir}) ..."
    )

    authors = data_loader.load_blog_authorship_corpus(
        args.blog_dir,
        n_authors=12,
    )

    print(
        "[data] Loading UCI SMS Spam Collection "
        f"({'auto-download' if args.sms_path is None else args.sms_path}) ..."
    )

    spam = data_loader.load_uci_sms_spam(
        args.sms_path
    )

    return authors, spam


# ============================================================
# EXPERIMENT 1
# ============================================================

def experiment_1_main(
    authors,
    spam,
    encoder,
    out_dir,
):

    print(
        "\n=== Experiment 1: Main EASUV reproduction ==="
    )

    cfg = EASUVConfig()

    streams = build_all_streams(
        authors,
        spam,
        cfg.warmup_size,
        cfg.attack_every_n,
    )

    results = run_single_experiment(
        "easuv",
        cfg,
        streams,
        encoder,
    )

    auc = compute_roc_auc_table(
        results
    )

    summary = summarize(
        auc,
        group_cols=("attack_type",),
    )

    print(
        summary.to_string(
            index=False
        )
    )

    results.to_csv(
        os.path.join(
            out_dir,
            "exp1_main_raw.csv",
        ),
        index=False,
    )

    summary.to_csv(
        os.path.join(
            out_dir,
            "exp1_main_summary.csv",
        ),
        index=False,
    )

    return summary


# ============================================================
# EXPERIMENT 2
# ============================================================

def experiment_2_ablation(
    authors,
    spam,
    encoder,
    out_dir,
):

    print(
        "\n=== Experiment 2: Ablation "
        "(fixed_cosine / velocity_only / "
        "mahalanobis_only / easuv) ==="
    )

    cfg = EASUVConfig()

    streams = build_all_streams(
        authors,
        spam,
        cfg.warmup_size,
        cfg.attack_every_n,
    )

    all_results = []

    for method in METHODS:

        df = run_single_experiment(
            method,
            cfg,
            streams,
            encoder,
        )

        all_results.append(
            df
        )

    combined = pd.concat(
        all_results,
        ignore_index=True,
    )

    auc = compute_roc_auc_table(
        combined
    )

    summary = summarize(
        auc,
        group_cols=(
            "method",
            "attack_type",
        ),
    )

    print(
        summary.to_string(
            index=False
        )
    )

    combined.to_csv(
        os.path.join(
            out_dir,
            "exp2_ablation_raw.csv",
        ),
        index=False,
    )

    summary.to_csv(
        os.path.join(
            out_dir,
            "exp2_ablation_summary.csv",
        ),
        index=False,
    )

    return summary


# ============================================================
# EXPERIMENT 3
# ============================================================

def experiment_3_alpha_sweep(
    authors,
    spam,
    encoder,
    out_dir,
):

    print(
        "\n=== Experiment 3: Alpha sensitivity ==="
    )

    summaries = []

    for alpha in ALPHA_SWEEP:

        cfg = EASUVConfig(
            alpha=alpha
        )

        streams = build_all_streams(
            authors,
            spam,
            cfg.warmup_size,
            cfg.attack_every_n,
        )

        results = run_single_experiment(
            "easuv",
            cfg,
            streams,
            encoder,
        )

        auc = compute_roc_auc_table(
            results
        )

        summary = summarize(
            auc,
            group_cols=(
                "alpha",
                "attack_type",
            ),
        )

        summaries.append(
            summary
        )

    out = pd.concat(
        summaries,
        ignore_index=True,
    )

    print(
        out.to_string(
            index=False
        )
    )

    out.to_csv(
        os.path.join(
            out_dir,
            "exp3_alpha_sweep.csv",
        ),
        index=False,
    )

    return out


# ============================================================
# EXPERIMENT 4
# ============================================================

def experiment_4_warmup_sweep(
    authors,
    spam,
    encoder,
    out_dir,
):

    print(
        "\n=== Experiment 4: Warm-up size sensitivity ==="
    )

    summaries = []

    for warmup in WARMUP_SWEEP:

        cfg = EASUVConfig(
            warmup_size=warmup
        )

        streams = build_all_streams(
            authors,
            spam,
            cfg.warmup_size,
            cfg.attack_every_n,
        )

        results = run_single_experiment(
            "easuv",
            cfg,
            streams,
            encoder,
        )

        auc = compute_roc_auc_table(
            results
        )

        summary = summarize(
            auc,
            group_cols=(
                "warmup",
                "attack_type",
            ),
        )

        summaries.append(
            summary
        )

    out = pd.concat(
        summaries,
        ignore_index=True,
    )

    print(
        out.to_string(
            index=False
        )
    )

    out.to_csv(
        os.path.join(
            out_dir,
            "exp4_warmup_sweep.csv",
        ),
        index=False,
    )

    return out


# ============================================================
# EXPERIMENT 5
# ============================================================

def experiment_5_latency(
    authors,
    encoder,
    out_dir,
):

    print(
        "\n=== Experiment 5: "
        "Latency / computational overhead ==="
    )

    cfg = EASUVConfig()

    sample_texts = next(
        iter(authors.values())
    )[:5]

    table = measure_latency(
        sample_texts,
        cfg,
        encoder,
        n_repeats=50,
    )

    print(
        table.to_string(
            index=False
        )
    )

    table.to_csv(
        os.path.join(
            out_dir,
            "exp5_latency.csv",
        ),
        index=False,
    )

    return table


# ============================================================
# EXPERIMENT 6
# ============================================================

def experiment_6_attack_rate_robustness(
    authors,
    spam,
    encoder,
    out_dir,
):

    print(
        "\n=== Experiment 6 (extra): "
        "Attack-frequency robustness ==="
    )

    summaries = []

    for freq in ATTACK_FREQ_SWEEP:

        cfg = EASUVConfig(
            attack_every_n=freq
        )

        streams = build_all_streams(
            authors,
            spam,
            cfg.warmup_size,
            cfg.attack_every_n,
        )

        results = run_single_experiment(
            "easuv",
            cfg,
            streams,
            encoder,
        )

        auc = compute_roc_auc_table(
            results
        )

        summary = summarize(
            auc,
            group_cols=(
                "attack_every_n",
                "attack_type",
            ),
        )

        summaries.append(
            summary
        )

    out = pd.concat(
        summaries,
        ignore_index=True,
    )

    print(
        out.to_string(
            index=False
        )
    )

    out.to_csv(
        os.path.join(
            out_dir,
            "exp6_attack_rate_robustness.csv",
        ),
        index=False,
    )

    return out


# ============================================================
# EXPERIMENT 7
# PER-GATE CONTRIBUTION
# ============================================================

def experiment_7_gate_contribution(
    authors,
    spam,
    encoder,
    out_dir,
    diagnose=False,
):

    print(
        "\n=== Experiment 7 (extra): "
        "Per-gate contribution by attack type ==="
    )

    cfg = EASUVConfig()

    streams = build_all_streams(
        authors,
        spam,
        cfg.warmup_size,
        cfg.attack_every_n,
    )

    rows = []

    # Number of diagnostic examples to print
    diagnostic_count = 0
    max_diagnostics = 30

    # --------------------------------------------------------
    # EACH AUTHOR
    # --------------------------------------------------------

    for author_id, stream in streams.items():

        texts = [
            entry.text
            for entry in stream
        ]

        hfv = build_hybrid_features(
            texts,
            encoder,
        )

        # ----------------------------------------------------
        # WARM-UP
        # ----------------------------------------------------

        warmup_vecs = hfv[
            :cfg.warmup_size
        ]

        prof = UserProfile(
            config=cfg
        )

        prof.initialize_from_warmup(
            warmup_vecs
        )

        # ----------------------------------------------------
        # ONLINE MESSAGES
        # ----------------------------------------------------

        for entry, x in zip(
            stream[cfg.warmup_size:],
            hfv[cfg.warmup_size:],
        ):

            gr = evaluate_dual_gate(
                x,
                prof.centroid,
                prof.mean,
                prof.cov_inv,
                prof.t_v,
                prof.t_m,
            )

            # =================================================
            # CORRECT DIAGNOSTIC LOCATION
            # =================================================

            if (
                diagnose
                and diagnostic_count
                < max_diagnostics
            ):

                print(
                    f"[diagnostic] "
                    f"author={author_id} "
                    f"attack={entry.attack_type or 'LEGIT'} "
                    f"is_attack={entry.is_attack} "
                    f"dv={gr.velocity_score:.6f} "
                    f"tv={prof.t_v:.6f} "
                    f"dm={gr.mahalanobis_score:.6f} "
                    f"tm={prof.t_m:.6f} "
                    f"v_pass={gr.velocity_pass} "
                    f"m_pass={gr.mahalanobis_pass} "
                    f"trusted={gr.trusted}"
                )

                diagnostic_count += 1

            # =================================================
            # GATE CONTRIBUTION
            # =================================================

            velocity_catches = (
                not gr.velocity_pass
            )

            mahalanobis_catches = (
                not gr.mahalanobis_pass
            )

            if (
                velocity_catches
                and mahalanobis_catches
            ):

                category = "both"

            elif (
                velocity_catches
                and not mahalanobis_catches
            ):

                category = "velocity_only"

            elif (
                not velocity_catches
                and mahalanobis_catches
            ):

                category = "mahalanobis_only"

            else:

                category = "neither"

            rows.append(
                {
                    "author": author_id,

                    "attack_type":
                        entry.attack_type,

                    "is_attack":
                        int(entry.is_attack),

                    "velocity_score":
                        gr.velocity_score,

                    "mahalanobis_score":
                        gr.mahalanobis_score,

                    "velocity_threshold":
                        prof.t_v,

                    "mahalanobis_threshold":
                        prof.t_m,

                    "velocity_catches":
                        int(
                            velocity_catches
                        ),

                    "mahalanobis_catches":
                        int(
                            mahalanobis_catches
                        ),

                    "gate_category":
                        category,

                    "trusted":
                        int(gr.trusted),
                }
            )

            # =================================================
            # PROFILE UPDATE
            # =================================================

            if gr.trusted:

                prof.update_ewma(x)

    # ========================================================
    # RAW DATA
    # ========================================================

    raw = pd.DataFrame(
        rows
    )

    # ========================================================
    # ATTACKS ONLY
    # ========================================================

    attacks = raw[
        raw["is_attack"] == 1
    ].copy()

    # ========================================================
    # COUNTS
    # ========================================================

    categories = [
        "velocity_only",
        "mahalanobis_only",
        "both",
        "neither",
    ]

    complete_rows = []

    for attack_type in [
        "CAI",
        "STDI",
    ]:

        attack_rows = attacks[
            attacks["attack_type"]
            == attack_type
        ]

        total = len(
            attack_rows
        )

        for category in categories:

            count = len(
                attack_rows[
                    attack_rows[
                        "gate_category"
                    ]
                    == category
                ]
            )

            percentage = (
                100.0 * count / total
                if total > 0
                else 0.0
            )

            complete_rows.append(
                {
                    "attack_type":
                        attack_type,

                    "gate_category":
                        category,

                    "count":
                        count,

                    "percentage":
                        percentage,

                    "total_attacks":
                        total,
                }
            )

    summary = pd.DataFrame(
        complete_rows
    )

    # ========================================================
    # PRINT SUMMARY
    # ========================================================

    print(
        "\n--- Gate contribution by attack type ---"
    )

    print(
        summary.to_string(
            index=False
        )
    )

    # ========================================================
    # PIVOT
    # ========================================================

    pivot = (
        summary
        .pivot(
            index="attack_type",
            columns="gate_category",
            values="percentage",
        )
        .reset_index()
    )

    for category in categories:

        if category not in pivot.columns:

            pivot[category] = 0.0

    pivot = pivot[
        [
            "attack_type",
            "velocity_only",
            "mahalanobis_only",
            "both",
            "neither",
        ]
    ]

    print(
        "\n--- Gate contribution percentages ---"
    )

    print(
        pivot.to_string(
            index=False
        )
    )

    # ========================================================
    # SAVE
    # ========================================================

    raw.to_csv(
        os.path.join(
            out_dir,
            "exp7_gate_contribution_raw.csv",
        ),
        index=False,
    )

    summary.to_csv(
        os.path.join(
            out_dir,
            "exp7_gate_contribution.csv",
        ),
        index=False,
    )

    pivot.to_csv(
        os.path.join(
            out_dir,
            "exp7_gate_contribution_percent.csv",
        ),
        index=False,
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run the complete EASUV "
            "experiment suite."
        )
    )

    parser.add_argument(
        "--use-synthetic",
        action="store_true",
        help=(
            "Use synthetic data for testing only."
        ),
    )

    parser.add_argument(
        "--blog-dir",
        type=str,
        default=None,
        help=(
            "Local Blog Authorship Corpus directory."
        ),
    )

    parser.add_argument(
        "--sms-path",
        type=str,
        default=None,
        help=(
            "Local SMSSpamCollection file."
        ),
    )

    parser.add_argument(
        "--skip-real-embedder",
        action="store_true",
        help=(
            "Use fallback embeddings for testing only."
        ),
    )

    parser.add_argument(
        "--only-exp7",
        action="store_true",
        help=(
            "Run only Experiment 7."
        ),
    )

    parser.add_argument(
        "--diagnose",
        action="store_true",
        help=(
            "Print velocity/Mahalanobis scores "
            "and thresholds for the first "
            "30 evaluated messages."
        ),
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    os.makedirs(
        OUT_DIR,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # DATA
    # --------------------------------------------------------

    authors, spam = load_data(
        args
    )

    # --------------------------------------------------------
    # ENCODER
    # --------------------------------------------------------

    encoder = SemanticEncoder(
        use_real_model=(
            not args.skip_real_embedder
        )
    )

    # --------------------------------------------------------
    # ONLY EXP 7
    # --------------------------------------------------------

    if args.only_exp7:

        experiment_7_gate_contribution(
            authors,
            spam,
            encoder,
            OUT_DIR,
            diagnose=args.diagnose,
        )

        print(
            "\nExperiment 7 complete."
        )

        print(
            f"Results saved to ./{OUT_DIR}/"
        )

        return

    # --------------------------------------------------------
    # ALL EXPERIMENTS
    # --------------------------------------------------------

    experiment_1_main(
        authors,
        spam,
        encoder,
        OUT_DIR,
    )

    experiment_2_ablation(
        authors,
        spam,
        encoder,
        OUT_DIR,
    )

    experiment_3_alpha_sweep(
        authors,
        spam,
        encoder,
        OUT_DIR,
    )

    experiment_4_warmup_sweep(
        authors,
        spam,
        encoder,
        OUT_DIR,
    )

    experiment_5_latency(
        authors,
        encoder,
        OUT_DIR,
    )

    experiment_6_attack_rate_robustness(
        authors,
        spam,
        encoder,
        OUT_DIR,
    )

    experiment_7_gate_contribution(
        authors,
        spam,
        encoder,
        OUT_DIR,
        diagnose=args.diagnose,
    )

    print(
        f"\nAll results saved to ./{OUT_DIR}/"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()