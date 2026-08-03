# Real-Time Transaction Fraud & Anomaly Detection System

A near-real-time detection pipeline that flags suspicious financial transactions using both explainable rule-based checks and unsupervised machine learning.

## What this project does

Watches a stream of transactions and flags two kinds of abnormal activity:
- **Per-user anomalies** — an account behaving unlike its own normal pattern (unusual amount, burst of activity, spike in failures)
- **System-wide anomalies** — the whole platform behaving unusually (sudden volume/failure spikes)

Two detection approaches run side by side, deliberately, so they can be compared:
- **Rule-based heuristics** — z-scores, rolling velocity, failure ratios; fast and fully explainable
- **Unsupervised machine learning** — Isolation Forest and Local Outlier Factor, learning what "normal" looks like from the data itself instead of fixed rules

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
| Dashboard | ✅ Built (Streamlit) |
| Real production data connection | ⏳ Not yet — see Roadmap |
| API layer (ingest + expose alerts) | ⏳ Not yet — see Roadmap |

**Current results** (synthetic dataset, injected anomalies, used to validate the pipeline before real data is connected):

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| Rule-based baseline | ~0.38 | ~0.71 | ~0.49 |
| Isolation Forest | ~0.87–0.97 | ~0.55–0.67 | **~0.68–0.79** |
| Local Outlier Factor | ~0.56–0.83 | ~0.36–0.63 | ~0.50–0.71 |

*(Ranges reflect run-to-run variance from the synthetic generator's randomized anomaly injection.)*

## How it works

```
Raw transactions (CSV, synthetic generator on first run)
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

**Key design rule enforced throughout**: every check compares a transaction against rolling state *before* that transaction updates the state, never after — checking after updating means comparing a transaction to a baseline that already includes itself, which was confirmed in testing to make a naive z-score check almost incapable of ever firing.

## Project structure

```
config.py                        — every tunable threshold/setting, in one place
data/
  generator.py                   — synthetic transaction generator with injected anomalies
features/
  rolling_stats.py                — per-user & system-wide rolling state engine
  preprocessing.py                — feature engineering, encoding, scaling, train/test split
models/
  rules_baseline.py                — z-score, velocity, system-spike, failure-ratio checks
  isolation_forest_model.py, lof_model.py — ML model training/scoring
alerting/
  alert_manager.py                 — severity tiers, alert cooldown/dedupe
evaluation/
  metrics.py, plots.py             — precision/recall/F1/PR-AUC, score/PR/agreement/timeline plots
pipeline.py                        — orchestrates the full pipeline end-to-end
dashboard.py                       — Streamlit dashboard for the alert log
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
python3 pipeline.py
```
Generates synthetic data into `data/dummy_transactions.csv` on first run (subsequent runs reuse it — delete the file to regenerate). Prints progress through 7 stages and saves 5 plots (score distributions, PR curves, model agreement matrix, alert timeline) into `eval_plots/`.

**Dashboard:**
```bash
streamlit run dashboard.py
```
Reads `data/alerts_log.csv` (exported automatically at the end of `pipeline.py`).

**Tests:**
```bash
pytest tests/
```

## Notable engineering decisions

- **`is_anomaly` only exists in synthetic data.** Real transaction data won't have it — the system is designed to run entirely unsupervised in production, using the rule-based layer and ML anomaly scores, not a trained classifier.
- **Feature engineering runs once on the full dataset before the train/test split**, keeping each user's rolling history continuous across the split boundary instead of resetting at the start of the test set.
- **LOF's `n_neighbors` was deliberately not tuned to its highest-scoring value.** Past a certain point, LOF's flagged transactions started heavily overlapping with Isolation Forest's — at that point it stops being a meaningfully different detector. The chosen value keeps a strong F1 improvement while preserving genuine diversity between the two models.

## Known limitations

- Threshold tuning currently uses the test set's own labels to pick the best-F1 cutoff — an optimistic simplification; a proper setup tunes on a held-out validation split and touches the test set only once.
- No online/incremental learning yet — models retrain in full rather than updating continuously.
- The system-wide baseline (`GlobalRollingState`) is a flat EWMA, not seasonality-aware — predictable daily/weekly traffic ramps can temporarily register as false spikes.
- Not yet connected to a live data source or exposed via an API.

## What's next

1. Connect real transaction data, swapping the generator for a live feed without touching detection logic
2. Build an API layer — one side to pull real transactions in, another to expose alerts out
3. Move threshold tuning onto a proper validation split
4. Explore an online-learning layer so the system adapts without full retrains