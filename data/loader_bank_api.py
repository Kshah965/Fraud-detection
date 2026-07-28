"""
Loader for the real bank/mobile-money transaction API schema:

    PAN / Mobile | Target | Transaction Amount | Customer Name |
    Response Code | Merchant / Vendor ID | Currency | Source Account |
    Destination Account | Transaction Source

...plus a timestamp, which will come from a separate API call — pass its
column name via `timestamp_col`, or split date/time columns via
`date_col`/`time_col` if it arrives as two separate fields.

Maps onto the common schema used by the rest of the pipeline:
    transaction_id, user_id, timestamp, amount, transaction_type,
    status, endpoint, latency_ms, is_anomaly

Design notes / limitations to carry into your report:
  - No transaction_id in the source data — one is generated from the row
    index. If the real API has a natural unique ID field once you see more
    of it, prefer that instead (less fragile than index-based IDs, which
    shift if rows are ever reordered or filtered upstream).
  - No latency field — same gap as the other two datasets we tried. Left
    as None; drop/ignore latency-based features when using this source.
  - No ground truth label — same as the Kaggle bank dataset. Unsupervised
    path only (rules baseline + Isolation Forest + LOF), same as the rest
    of the project plan.
  - transaction_type is mapped from `Target` and endpoint from
    `Transaction Source` as a first pass — once you see more real values for
    these fields, sanity check that mapping actually makes sense; it's a
    judgment call based on only one example row so far.
  - Response Code is parsed as success only when the leading code is '000'
    or the string contains "success" (case-insensitive) — this is a common
    ISO8583-style convention, but confirm against real failure examples
    once you have some, the same way we flagged for the raw Kibana logs.

PII handling: PAN/Mobile and Customer Name are directly identifying.
  - Customer Name is dropped entirely by default — not needed for detection.
  - PAN/Mobile is hashed by default (hash_user_ids=True) before being used
    as user_id, so grouping/velocity logic still works (same number always
    hashes to the same value) without the raw number sitting in your
    dataframe, notebooks, or git history. Set hash_user_ids=False only if
    you've explicitly confirmed with your supervisor that raw values are
    fine to work with locally.
"""

import hashlib

import pandas as pd

REQUIRED_COLUMNS = [
    "pan_mobile", "target", "transaction_amount", "customer_name",
    "response_code", "merchant_vendor_id", "currency",
    "source_account", "destination_account", "transaction_source",
]


def _normalize_column_name(col: str) -> str:
    c = col.strip().lower()
    c = c.replace('/', ' ')
    c = ' '.join(c.split())  # collapse repeated whitespace
    c = c.replace(' ', '_')
    return c


def _parse_status(response_code_raw) -> str:
    code_str = str(response_code_raw).strip()
    leading_token = code_str.split()[0] if code_str else code_str
    if leading_token == '000' or 'success' in code_str.lower():
        return 'success'
    return 'failed'


def _hash_id(value, length: int = 16) -> str:
    return hashlib.sha256(str(value).encode()).hexdigest()[:length]


def load_bank_api_csv(
    csv_path: str,
    timestamp_col: str = None,
    date_col: str = None,
    time_col: str = None,
    hash_user_ids: bool = True,
) -> pd.DataFrame:
    """
    Load the raw CSV and validate/normalize its columns. Pass exactly one of:
    `timestamp_col` (a single combined datetime column), or both `date_col`
    and `time_col` (two separate columns to combine).
    """
    df = pd.read_csv(csv_path)
    df = df.rename(columns={c: _normalize_column_name(c) for c in df.columns})

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV at {csv_path} is missing expected columns after normalization: {missing}. "
            f"Columns found: {list(df.columns)}. Check header names match the documented schema."
        )

    if timestamp_col:
        df['_timestamp'] = pd.to_datetime(df[timestamp_col])
    elif date_col and time_col:
        df['_timestamp'] = pd.to_datetime(
            df[date_col].astype(str) + ' ' + df[time_col].astype(str)
        )
    else:
        raise ValueError(
            "No timestamp source given. Pass timestamp_col=... (single column) or "
            "date_col=..., time_col=... (two columns) once you have the date/time "
            "fields from the other API."
        )

    return transform_to_schema(df, hash_user_ids=hash_user_ids)


def transform_to_schema(df: pd.DataFrame, hash_user_ids: bool = True) -> pd.DataFrame:
    out = pd.DataFrame()
    out["transaction_id"] = df.index.astype(str)  # see docstring — swap for a real ID if one exists

    if hash_user_ids:
        out["user_id"] = df["pan_mobile"].apply(_hash_id)
    else:
        out["user_id"] = df["pan_mobile"].astype(str)

    out["timestamp"] = df["_timestamp"]
    out["amount"] = pd.to_numeric(df["transaction_amount"], errors="coerce")
    out["transaction_type"] = df["target"]                # judgment call — see docstring
    out["status"] = df["response_code"].apply(_parse_status)
    out["endpoint"] = df["transaction_source"]             # judgment call — see docstring
    out["latency_ms"] = None                               # not present in this source
    # Real production data has no ground truth. Test fixtures (e.g. from
    # export_to_bank_api_format.py) DO carry an is_anomaly column for
    # evaluation purposes — preserve it if present, default to None otherwise.
    out["is_anomaly"] = df["is_anomaly"] if "is_anomaly" in df.columns else None

    # Kept for optional feature engineering / investigation later, not part
    # of the core schema:
    out["_currency"] = df["currency"]
    out["_merchant_vendor_id"] = df["merchant_vendor_id"]
    out["_source_account"] = df["source_account"]
    out["_destination_account"] = df["destination_account"]

    n_bad_amount = out["amount"].isna().sum()
    if n_bad_amount:
        print(f"Warning: {n_bad_amount} rows had a transaction_amount that couldn't be parsed as numeric.")

    return out.sort_values("timestamp").reset_index(drop=True)


if __name__ == "__main__":
    # Quick manual test against data/raw/bank_api_sample_TESTONLY.csv
    data = load_bank_api_csv(
        "data/raw/bank_api_sample_TESTONLY.csv",
        timestamp_col="timestamp",
    )
    print(data.head())
    print("\nShape:", data.shape)
    print("\nStatus breakdown:\n", data["status"].value_counts())