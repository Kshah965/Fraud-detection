# Real-Time Transaction Fraud & Anomaly Detection System

A near-real-time detection pipeline that flags suspicious financial
transactions using both explainable rule-based checks and unsupervised
machine learning — built to catch abnormal activity as it happens, not
after the fact.

## What this project does

Most transaction monitoring is either manual or purely reactive. This
project builds an automated system that watches a stream of transactions
and flags two kinds of "abnormal":

- **Per-user anomalies** — an account behaving unlike its own normal
  pattern (unusual amount, burst of activity, spike in failures)
- **System-wide anomalies** — the whole platform behaving unusually (a
  sudden spike in volume or failures — a coordinated attack, a bug, or an
  outage)

Two detection approaches run side by side, deliberately, so they can be
compared:
- **Rule-based heuristics** — fast, explainable math (z-scores, rolling
  velocity, failure ratios) acting as an always-on first line of defense
- **Unsupervised machine learning** — Isolation Forest and Local Outlier
  Factor, which learn what "normal" looks like from the data itself
  instead of being told exact rules, catching patterns the rules don't
  anticipate

## Current status

| Component | Status |
|---|---|
| Rolling statistics engine (per-user + system-wide) | ✅ Built & tested |
| Rule-based detection layer | ✅ Built & tested |
| Feature engineering pipeline | ✅ Built & tested |
| Isolation Forest model | ✅ Trained & tuned |
| Local Outlier Factor model | ✅ Trained & tuned |
| Alert manager (severity tiers, cooldown/dedupe) | ✅ Built & tested |
| Evaluation framework (precision/recall/F1/PR-AUC, model overlap) | ✅ Built & tested |
| Multiple data source loaders (synthetic, PaySim, bank API) | ✅ Built & tested |
| Real production data connection | ⏳ Not yet — see Roadmap |
| API layer (ingest + expose alerts) | ⏳ Not yet — see Roadmap |

**Current results** (on a synthetic transaction dataset with injected
anomalies, used to validate the pipeline before real data is connected):

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| Rule-based baseline | ~0.21–0.38 | ~0.57–0.71 | ~0.30–0.49 |
| Isolation Forest | ~0.83–0.91 | ~0.50–0.65 | **~0.63–0.76** |
| Local Outlier Factor | ~0.56–0.88 | ~0.48–0.60 | ~0.58–0.62 |

*(Ranges reflect run-to-run variance — LOF and the synthetic generator's
injected bursts aren't fully seeded, so exact numbers shift slightly
between runs of `pipeline.py`.)*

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
transaction gets compared against a baseline that already includes
itself — confirmed in testing to make a naive z-score check almost
incapable of ever firing, since the anomaly inflates its own "normal
range" at the same time it's being measured against it.

## Project structure

```
config.py                        — every tunable threshold/setting, in one place
data/
  generator.py                   — synthetic transaction generator with injected anomalies
  loader.py                      — loader for the PaySim public fraud dataset
  loader_bank_api.py              — loader for the real bank/mobile-money transaction API schema
features/
  rolling_stats.py                — per-user & system-wide rolling state engine
  preprocessing.py                — feature engineering, encoding, scaling, train/test split
models/
  rules_baseline.py                — z-score, velocity, system-spike, failure-ratio checks
  isolation_forest_model.py, lof_model.py — ML model training/scoring
alerting/
  alert_manager.py                 — severity tiers, alert cooldown/dedupe
evaluation/
  metrics.py, plots.py             — precision/recall/F1/PR-AUC, score/PR/timeline/overlap plots
pipeline.py                        — orchestrates the full pipeline end-to-end
tests/                              — unit tests for rolling stats, rules baseline, alert manager
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate      # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Running it

```bash
python3 pipeline.py           # generates synthetic data on first run, then runs the full pipeline
```

By default this runs on the synthetic dataset (auto-generated into
`data/dummy_transactions.csv` if it doesn't exist yet). To run against
PaySim or a bank-API-shaped CSV instead, change `dataset_type` in
`pipeline.py`'s `__main__` block to `"paysim"` or `"bank_api"` (and place
the corresponding CSV under `data/raw/` — see the docstrings in
`data/loader.py` / `data/loader_bank_api.py` for the expected columns).

This prints progress through 7 stages — data loading, feature
engineering, model training, a simulated real-time event loop,
evaluation metrics, and finally generates 5 plots (score distributions,
PR curves, model agreement matrix, alert timeline) into `eval_plots/`.

Run the test suite with:

```bash
pytest tests/
```

## Notable engineering decisions

- **The ground-truth label (`is_anomaly`) only exists in synthetic/test
  data.** Real transaction data won't have it — the system is designed to
  run entirely unsupervised in production, using the rule-based layer and
  the ML anomaly scores, not a trained classifier.
- **Feature engineering runs once on the full dataset before the
  train/test split**, not separately per split — this keeps each user's
  rolling history continuous across the split boundary instead of
  artificially resetting at the start of the test set.
- **LOF's `n_neighbors` was deliberately not tuned to its highest-scoring
  value.** Past a certain point, LOF's flagged transactions started
  heavily overlapping with Isolation Forest's (up to 79% overlap at very
  high neighbor counts) — at that point it stops being a meaningfully
  different detector and becomes a slower, redundant copy of the other
  model. The chosen value keeps a substantial F1 improvement while
  preserving genuine diversity between the two models.
- **PII handling**: the bank-API loader hashes customer phone
  numbers/account identifiers by default rather than storing them in
  plain text, since per-user grouping only needs a consistent identifier,
  not the raw value.

## Known limitations

- Threshold tuning currently uses the test set's own labels to pick the
  best-F1 cutoff, which is an optimistic simplification — a proper setup
  would tune on a held-out validation split and touch the test set only
  once, at the end.
- No online/incremental learning yet — models are retrained in full
  rather than updating continuously as new data arrives.
- The system-wide baseline (`GlobalRollingState`) is a flat EWMA, not
  seasonality-aware — predictable daily/weekly traffic ramps can
  temporarily register as false spikes until it catches up.
- Not yet connected to a live data source or exposed via an API.

## Data sources

Three interchangeable sources, all normalized into the same schema so
nothing downstream needs to change based on where the data came from:
1. **Synthetic generator** (`data/generator.py`) — full control over
   ground truth, used to build and validate the pipeline logic
2. **PaySim** (`data/loader.py`, public dataset) — real fraud labels,
   different native schema
3. **Bank/mobile-money transaction API format** (`data/loader_bank_api.py`)
   — matches the real production data shape; no ground-truth labels,
   since real data doesn't have them

## What I'm aiming to achieve next

1. **Connect real transaction data** — swap the synthetic generator for a
   live feed without touching the detection logic itself.
2. **Build an API layer** — one side to pull real transactions in
   (polling or a direct data connection), another to expose alerts out to
   a dashboard.
3. **Tighten evaluation rigor** — move threshold tuning off the test set
   and onto a proper validation split, for an honestly out-of-sample
   performance number.
4. **Explore an online-learning layer** — so the system can adapt as new
   confirmed cases come in, without needing full retrains.