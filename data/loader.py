"""
Loader for the PaySim dataset ("Synthetic Financial Datasets For Fraud
Detection", Kaggle: ealaxi/paysim1) — maps its native columns onto the common
transaction schema the rest of the pipeline expects:

    transaction_id, user_id, timestamp, amount, transaction_type,
    status, endpoint, latency_ms, is_anomaly

PaySim's native columns:
    step            - hour number since simulation start (1..744, i.e. 31 days)
    type            - PAYMENT / TRANSFER / CASH_OUT / CASH_IN / DEBIT
    amount
    nameOrig        - origin account id  -> our user_id
    oldbalanceOrg, newbalanceOrig
    nameDest        - destination account id (customer or merchant)
    oldbalanceDest, newbalanceDest
    isFraud         - ground truth        -> our is_anomaly
    isFlaggedFraud  - the simulation's own naive rule-based flag (NOT our
                      model's output — kept only for reference/comparison)

Known limitations to note in your write-up:
  - PaySim has no real "status"/success-failure field, so `status` is set to
    'success' for every row here. Any rules-baseline check that depends on
    failure ratio will have no signal on this dataset.
  - There's no endpoint or latency data either — both are left as None.
    Drop or ignore those features when working with this dataset; they'll
    come back once/if real API/log data is connected.
  - The balance fields (oldbalanceOrg, newbalanceOrig, etc.) make fraud in
    this dataset easier to catch than real-world fraud typically is (fraud
    transactions here tend to zero out the origin account). Worth a caveat
    in the report: results here likely overstate real-world performance.
"""

from datetime import datetime, timedelta

import pandas as pd

REQUIRED_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
]

# Arbitrary simulation start date, only used to turn `step` (hours since
# start) into an actual datetime so rolling-window/time-based logic has
# something real to work with.
SIMULATION_START = datetime(2026, 1, 1)


def load_paysim(csv_path: str = "data/raw/paysim.csv", nrows: int = None) -> pd.DataFrame:
    """
    Load the raw PaySim CSV and validate it has the columns we expect.
    `nrows` lets you load a subset while developing, since the full file is
    ~6.3M rows and can be slow to iterate against.
    """
    df = pd.read_csv(csv_path, nrows=nrows)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV at {csv_path} is missing expected PaySim columns: {missing}. "
            f"Double check you downloaded the right dataset (ealaxi/paysim1)."
        )
    return df


def transform_to_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map PaySim's native columns onto the common schema used by
    features/rolling_stats.py, models/, and evaluation/.
    """
    out = pd.DataFrame()
    out["transaction_id"] = df.index.astype(str)
    out["user_id"] = df["nameOrig"]
    out["timestamp"] = df["step"].apply(lambda h: SIMULATION_START + timedelta(hours=int(h)))
    out["amount"] = df["amount"]
    out["transaction_type"] = df["type"]
    out["status"] = "success"          # PaySim has no real status field — see module docstring
    out["endpoint"] = None             # not present in this dataset
    out["latency_ms"] = None           # not present in this dataset
    out["is_anomaly"] = df["isFraud"]  # ground truth — evaluation only, never a model feature

    # Kept for optional feature engineering later (not part of the core
    # schema, but genuinely predictive in this dataset — see docstring caveat):
    out["_oldbalanceOrg"] = df["oldbalanceOrg"]
    out["_newbalanceOrig"] = df["newbalanceOrig"]
    out["_oldbalanceDest"] = df["oldbalanceDest"]
    out["_newbalanceDest"] = df["newbalanceDest"]

    return out.sort_values("timestamp").reset_index(drop=True)


def load_dataset(csv_path: str = "data/raw/paysim.csv", nrows: int = None) -> pd.DataFrame:
    """Convenience wrapper: load + transform in one call."""
    raw = load_paysim(csv_path, nrows=nrows)
    return transform_to_schema(raw)


if __name__ == "__main__":
    data = load_dataset(nrows=1000)  # small slice for a quick sanity check
    print(data.head())
    print("\nShape:", data.shape)
    print("\nFraud rate in this slice:", data["is_anomaly"].mean())
