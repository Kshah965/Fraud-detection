# Real-Time Transaction Anomaly & Fraud Detection System (Prototype)

## Setup

```bash
python3 -m venv venv
source venv/bin/activate      # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Data sources

Three interchangeable data sources, all normalized to the same common schema
(`transaction_id, user_id, timestamp, amount, transaction_type, status,
endpoint, latency_ms, is_anomaly`):

1. **`data/generator.py`** — synthetic data generator, the current default/working
   source. Run `python3 -m data.generator` to produce `data/dummy_transactions.csv`.
   Has full schema + injected ground-truth anomalies (amount spikes, velocity
   bursts, system-wide spikes) — best for developing/testing pipeline logic.
2. **`data/loader.py`** — loads the Kaggle PaySim dataset (`ealaxi/paysim1`) if
   you want real fraud labels. Place the CSV at `data/raw/paysim.csv`. No
   status/endpoint/latency fields in this source (see docstring).
3. **`data/loader_bank_api.py`** — loads the real bank/mobile-money transaction
   API schema (PAN/Mobile, Target, Transaction Amount, Response Code, etc.).
   No ground truth label in this source — unsupervised path only. See its
   docstring for the PII handling (user IDs are hashed by default) and the
   judgment calls made mapping fields onto the common schema.

`pipeline.py` currently points at `data/generator.py`'s output by default.

## Running it

```bash
python3 -m data.generator   # generate/refresh the dataset
python3 pipeline.py         # run the full pipeline end-to-end
```

Expect ~7 steps to print, ending in a metrics comparison
(Rules Baseline / Isolation Forest / LOF) and 4 plot windows.

**Sanity check the fixes are in place**: Rules Baseline should show recall
around **0.70+**. If it's near 0, something didn't get copied over correctly
(see "Fixed issues" below).

To test the bank API loader against a small fake sample (no real data needed yet):
```bash
python3 -m data.loader_bank_api
```

## Project structure

```
config.py                        - all tunable constants
data/
  generator.py                   - synthetic data + injected anomalies
  loader.py                      - PaySim loader
  loader_bank_api.py              - real bank/mobile-money API loader
features/
  rolling_stats.py                - per-user & global rolling state engine
  preprocessing.py                - feature engineering, encoding, scaling, split
models/
  rules_baseline.py                - z-score, velocity, system-spike, failure-ratio checks
  isolation_forest_model.py, lof_model.py
alerting/
  alert_manager.py                 - severity tiers, cooldown, dedupe
evaluation/
  metrics.py, plots.py             - precision/recall/F1/PR-AUC, comparisons
pipeline.py                        - orchestrates everything end-to-end
```

## Fixed issues (worth knowing about / mentioning in your report)

Found and fixed by actually running the pipeline against real data, not just
reading the code:

- **Z-score self-cancellation bug**: checking a transaction's amount *after*
  updating rolling state with that same transaction caused the z-score to
  mathematically cap at ~1.5 regardless of how extreme the spike was — it
  could never cross the threshold. Fixed by checking before updating state.
  Confirmed: rules baseline recall went from 0.00 → 0.71.
- **Silent row misalignment**: `engineer_features` re-sorted by timestamp
  alone at the end, which broke ties (duplicate timestamps) differently than
  the original split order — confirmed 80/6323 test rows landed in the wrong
  position, silently misattributing ML scores to the wrong transaction. Fixed
  via `sort_index()` instead of re-sorting by a value that can tie.
- **Unused failure signal**: `status` (success/failed) is ~36x more common
  as "failed" among labeled anomalies than normal transactions, but wasn't
  fed to the ML models or checked by any rule. Added `is_failed` as an ML
  feature and `check_failure_ratio` as a new rule.

## Notes

- `is_anomaly` is ground truth for **evaluation only** — never feed it into
  the models as a training feature.
- Real backend/frontend integration (C# API, React dashboard) comes after
  this prototype is validated — not in scope yet.
