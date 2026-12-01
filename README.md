# EASUV Experiment Code — Reviewer Response Package

This is a from-scratch, modular implementation of the EASUV pipeline described
in your paper, built specifically to produce the experiments Reviewer #3
asked for (and to let you sanity-check the gate logic ambiguity flagged
against Reviewer #1/#3's comments). No original code was available, so
**treat this as a reference implementation to diff against your real code**,
not a drop-in replacement — variable names, exact preprocessing, and any
custom tokenization in your original pipeline may differ.

## Files

| File | What it does |
|---|---|
| `config.py` | Single `EASUVConfig` object — every parameter (alpha, warm-up, thresholds) in one place, so a sensitivity sweep is a one-line change. |
| `features.py` | Hybrid Feature Vector: MiniLM 384-D embedding + 4-D stylometric vector (Table I), concatenated to 388-D. Falls back to an offline hashing embedder if `sentence-transformers`/model weights aren't reachable — **swap to the real encoder before generating paper numbers**. |
| `gates.py` | Velocity gate (Eq. 9-10) + Mahalanobis gate (Eq. 11-12), evaluated **independently** — see the architecture note below. |
| `profile.py` | Per-user state: warm-up initialization, **one-time** regularized covariance inversion (`pinv`, not `inv`), EWMA centroid update. |
| `attacks.py` | Low-and-slow injection protocol (Sec IV.D): attack every N positions after warm-up, alternating CAI/STDI. |
| `data_loader.py` | Loaders for the real Blog Authorship Corpus / UCI SMS Spam Collection, plus a synthetic fallback for offline pipeline testing. |
| `experiment.py` | Runs one (method, config) combination, computes per-author / per-attack-type ROC-AUC. |
| `latency.py` | Component-by-component timing (embedding, stylometric, velocity, Mahalanobis, one-time covariance inversion). |
| `run_experiments.py` | Orchestrates all 7 experiments and saves CSVs to `results/`. |


### Where the auto-downloaded data comes from

| Dataset | Source URL | Notes |
|---|---|---|
| Blog Authorship Corpus | `http://www.cs.biu.ac.il/~koppel/blogs/blogs.zip` | Original per-author XML archive — the Hugging Face mirror (`barilan/blog_authorship_corpus`) strips the author ID and can't be used for per-author profile timelines, so it's not used here. |
| UCI SMS Spam Collection | `https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip` | Official UCI static download (dataset id 228). |

Both are cached under `~/.cache/easuv_data/` after the first successful run.
If a download fails (blocked network, source moved, firewall, etc.), the
script raises a clear `RuntimeError` telling you what happened rather than
silently substituting other data — at that point either fix network access,
or download the files manually and pass `--blog-dir` / `--sms-path` at the
local copies (see option 3 below).

```bash
# 3. Already have the datasets downloaded yourself? Point at them directly:
python run_experiments.py --blog-dir /path/to/blogs --sms-path /path/to/SMSSpamCollection
```

**I could not test the live downloads myself** — the sandbox I built this in
only has network access to package registries (pypi/npm/github), not to
`cs.biu.ac.il` or `archive.ics.uci.edu`. I verified both URLs are the current,
official, working links (fetched their pages directly), and the download/
extract/error-handling logic is exercised and passes in the sandbox up to the
network block itself — but you should watch the first real run on your own
machine to confirm it downloads cleanly end to end.

## Known simplifications vs. a production system

- `mean`/`cov_inv` for the Mahalanobis gate are fixed at warm-up and not
  re-estimated online — this matches the paper text as written, but if your
  real code updates them incrementally, that's another divergence worth
  checking with Experiment 2.
- The CAI attacker-victim pairing here is a deterministic round-robin over
  the 12 authors, not necessarily the same pairing your original experiments
  used — re-running Experiment 1 on your real pairing is what will let you
  compare directly against your already-published 0.890 / 0.799 numbers.
- Covariance regularization (`cov_reg_lambda = 1e-3`) is a reasonable
  default given 50 warm-up samples in 388 dimensions, but wasn't specified
  in your paper — if your original code used plain `inv()` with no
  regularization, note that in the paper (or switch to this version and
  re-report, since unregularized inversion of a rank-deficient covariance
  matrix is numerically unstable and worth disclosing either way).
