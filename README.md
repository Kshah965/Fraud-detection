
# Real-Time Transaction Fraud & Anomaly Detection System

A near-real-time detection pipeline that flags suspicious financial
transactions using both explainable rule-based checks and unsupervised
machine learning — built to catch abnormal activity as it happens, not
after the fact.

## What this project does

Most transaction monitoring is either manual or purely reactive. This
project builds an automated system that watches a stream of transactions
and flags two kinds of "abnormal":

- **Per-user anomalies** — a specific account behaving unlike its own
  normal pattern (an unusual amount, an unusual burst of activity, an
  unusual failure rate)
- **System-wide anomalies** — the whole platform behaving unusually (a
  sudden spike in volume or failures, which could mean a coordinated
  attack, a bug, or an outage)

It uses two detection approaches side by side, deliberately, so they can be
compared against each other:
- **Rule-based heuristics** — fast, explainable math (z-scores, rolling
  velocity, failure ratios) that acts as an always-on first line of defense
- **Unsupervised machine learning** — Isolation Forest and Local Outlier
  Factor, which learn what "normal" looks like from the data itself instead
  of being told exact rules, so they can catch patterns the rules don't
  anticipate

## Current status

The core pipeline is fully built and validated end-to-end:

| Component | Status |
|---|---|
| Rolling statistics engine (per-user + system-wide) | ✅ Built & tested |
| Rule-based detection layer | ✅ Built & tested |
| Feature engineering pipeline | ✅ Built & tested |
| Isolation Forest model | ✅ Trained & tuned |
| Local Outlier Factor model | ✅ Trained & tuned |
| Alert manager (severity tiers, cooldown/dedupe) | ✅ Built & tested |
| Evaluation framework (precision/recall/F1/PR-AUC) | ✅ Built & tested |
| Multiple data source loaders | ✅ Built & tested |
| Real production data connection | ⏳ Not yet — see Roadmap |
| API layer (ingest + expose alerts) | ⏳ Not yet — see Roadmap |

**Current results** (on a synthetic transaction dataset with injected
anomalies, used to validate the pipeline before real data is connected):

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| Rule-based baseline | 0.38 | 0.71 | 0.49 |
| Isolation Forest | 0.91 | 0.65 | **0.76** |
| Local Outlier Factor | 0.56 | 0.60 | 0.58 |

## What I'm aiming to achieve

1. **Connect real transaction data** — the pipeline currently runs on a
   synthetic generator plus loaders shaped to match real data formats
   (a public fraud dataset, and the actual production schema), so the swap
   to live data shouldn't require touching the detection logic itself.
2. **Build an API layer** — one side to pull real transactions in
   (polling or a direct data connection), another to expose alerts out to
   a dashboard.
3. **Tighten evaluation rigor** — move threshold tuning off the test set
   and onto a proper validation split, for an honestly out-of-sample
   performance number.
4. **Explore an online-learning layer** — so the system can adapt as new
   confirmed cases come in, without needing full retrains.

## How it works

```
Raw transactions (CSV or live source)
        │
        ▼
Loader — reshapes whatever format the source uses into one common schema
        │
        ▼
Feature engineering — turns raw fields into model-ready numeric features
        │
        ├──▶ Rule-based checks (z-score, velocity, system spike, failure ratio)
        ├──▶ Isolation Forest  (trained model, scores each transaction)
        └──▶ Local Outlier Factor (trained model, scores each transaction)
        │
        ▼
Alert Manager — combines all three signals into one severity level,
                suppresses repeat alerts within a cooldown window
        │
        ▼
Evaluation — precision/recall/F1, PR-AUC, and model-overlap analysis
```

**A key design rule enforced throughout the codebase**: every check
compares a transaction against rolling state *before* that transaction
updates the state, never after. Checking after updating means a
transaction gets compared against a baseline that already includes itself
— this was tested and confirmed to make a naive implementation of the
z-score check almost incapable of ever firing, since the anomaly inflates
its own "normal range" at the same time it's being measured against it.

## Project structure

```
config.py                        — every tunable threshold/setting, in one place
data/
  generator.py                   — synthetic transaction generator with injected anomalies
  loader.py                      — loader for the PaySim public fraud dataset
  loader_bank_api.py              — loader for the real transaction API schema
  export_to_bank_api_format.py    — reshapes synthetic data into that schema, for testing
features/
  rolling_stats.py                — per-user & system-wide rolling state engine
  preprocessing.py                — feature engineering, encoding, scaling, train/test split
models/
  rules_baseline.py                — z-score, velocity, system-spike, failure-ratio checks
  isolation_forest_model.py, lof_model.py — ML model training/scoring
alerting/
  alert_manager.py                 — severity tiers, alert cooldown/dedupe
evaluation/
  metrics.py, plots.py             — precision/recall/F1/PR-AUC, score/PR/timeline plots
pipeline.py                        — orchestrates the full pipeline end-to-end
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate      # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Running it

```bash
python3 -m data.generator     # generate the synthetic dataset
python3 pipeline.py           # run the full pipeline end-to-end
```

This prints progress through 7 stages — data loading, feature engineering,
model training, a simulated real-time event loop, evaluation metrics, and
finally generates the score-distribution, precision-recall, and
alert-timeline plots.

## Notable engineering decisions

A few things worth knowing if you're reviewing this codebase:

- **The ground-truth label (`is_anomaly`) only exists in synthetic/test
  data.** Real transaction data won't have it — the system is designed to
  run entirely unsupervised in production, using the rule-based layer and
  the ML anomaly scores, not a trained classifier.
- **Feature engineering runs once on the full dataset before the
  train/test split**, not separately per split — this keeps each user's
  rolling history continuous across the split boundary instead of
  artificially resetting at the start of the test set.
- **LOF's `n_neighbors` was deliberately not tuned to its highest-scoring
  value.** Testing showed that past a certain point, LOF's flagged
  transactions started heavily overlapping with Isolation Forest's (up to
  79% overlap at very high neighbor counts) — at that point it stops being
  a meaningfully different detector and becomes a slower, redundant copy of
  the other model. The chosen value keeps a substantial F1 improvement
  while preserving genuine diversity between the two models.
- **PII handling**: the real-data loader hashes customer phone
  numbers/account identifiers by default rather than storing them in plain
  text, since per-user grouping only needs a consistent identifier, not the
  raw value.

## Known limitations

- Threshold tuning currently uses the test set's own labels to pick the
  best-F1 cutoff, which is an optimistic simplification — a proper setup
  would tune on a held-out validation split and touch the test set only
  once, at the end.
- No online/incremental learning yet — models are retrained in full rather
  than updating continuously as new data arrives.
- Not yet connected to a live data source or exposed via an API.

## Data sources

Three interchangeable sources, all normalized into the same schema so
nothing downstream needs to change based on where the data came from:
1. **Synthetic generator** — full control over ground truth, used to build
   and validate the pipeline logic
2. **PaySim** (public dataset) — real fraud labels, different schema
3. **Bank/mobile-money transaction API format** — matches the real
   production data shape; no ground-truth labels, since real data doesn't
   have them