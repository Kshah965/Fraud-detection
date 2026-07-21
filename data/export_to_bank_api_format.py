"""
Exports the common-schema dataset (from data/generator.py) OUTWARD into the
raw bank/mobile-money API column format described by the supervisor, so
data/loader_bank_api.py can be stress-tested at realistic scale (thousands
of rows, real injected anomaly patterns) instead of only against a 50-row
toy sample.

This is a TESTING utility only — real production data won't have an
is_anomaly column. It's kept here purely so you can validate detection
accuracy on this bigger, realistically-shaped fixture before real data
arrives. Drop it when real data is wired in.

Column mapping (reverse of loader_bank_api.py):
    user_id          -> PAN / Mobile (a consistent fake phone number per user)
    (generated)      -> Customer Name (a consistent fake name per user)
    amount           -> Transaction Amount
    transaction_type -> Target
    status           -> Response Code ('success' -> '000 (Success)',
                        'failed' -> a random real-looking failure code)
    endpoint         -> Transaction Source
    (generated)      -> Merchant / Vendor ID, Currency, Source/Destination Account
    timestamp        -> timestamp (kept as-is; loader accepts this directly
                        via timestamp_col, or you can split it into separate
                        date/time columns to test that path instead)
    is_anomaly       -> is_anomaly (kept for testing only — see docstring)
"""

import hashlib
import pandas as pd
import numpy as np

FAILURE_CODES = ["051 (Insufficient Funds)", "091 (Timeout)", "096 (System Error)", "057 (Not Permitted)"]
TARGETS = {"purchase": "YAYA", "p2p_transfer": "BANK", "recurring": "AIRTIME"}
MERCHANTS = ["YAYAPAYMENT", "CBEBIRR", "SAFARIPAY", "ETHIOTEL"]


def _consistent_fake_value(seed_value: str, choices=None, kind: str = "phone"):
    """Deterministic fake value per user_id — same user always maps to the
    same fake identifier, so per-user grouping stays meaningful."""
    h = int(hashlib.sha256(str(seed_value).encode()).hexdigest(), 16)
    if kind == "phone":
        return f"2547{(h % 90000000) + 10000000}"
    if kind == "name":
        first = ["Abel", "Shanice", "Meron", "Dawit", "Selam", "Yonas", "Hanna"][h % 7]
        last = ["BEDEWI", "TESFAYE", "GEBRE", "HAILU", "ALEMU"][h % 5]
        return f"{first} {last}"
    if kind == "account":
        return f"2305{(h % 900000000) + 100000000}"
    if kind == "choice" and choices:
        return choices[h % len(choices)]
    return str(h)


def export_to_bank_api_format(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["PAN / Mobile"] = df["user_id"].apply(lambda u: _consistent_fake_value(u, kind="phone"))
    out["Target"] = df["transaction_type"].map(TARGETS).fillna("OTHER")
    out["Transaction Amount"] = df["amount"]
    out["Customer Name"] = df["user_id"].apply(lambda u: _consistent_fake_value(u, kind="name"))

    def response_code(status):
        if status == "success":
            return "000 (Success)"
        h = int(hashlib.sha256(str(np.random.random()).encode()).hexdigest(), 16)
        return FAILURE_CODES[h % len(FAILURE_CODES)]
    out["Response Code"] = df["status"].apply(response_code)

    out["Merchant / Vendor ID"] = df["user_id"].apply(lambda u: _consistent_fake_value(u, choices=MERCHANTS, kind="choice"))
    out["Currency"] = "ETB"
    out["Source Account"] = df["user_id"].apply(lambda u: _consistent_fake_value(u, kind="account"))
    out["Destination Account"] = (df["user_id"] + df["transaction_id"]).apply(lambda u: _consistent_fake_value(u, kind="account"))
    out["Transaction Source"] = df["endpoint"].map({
        "/api/v1/checkout": "APP", "/api/v1/transfer": "WEB", "/api/v1/subscription": "USSD"
    }).fillna("APP")
    out["timestamp"] = df["timestamp"]

    # Testing-only column — see module docstring. Real data won't have this.
    out["is_anomaly"] = df["is_anomaly"]

    return out


if __name__ == "__main__":
    import os
    from data.generator import generate_dataset

    src_path = "data/dummy_transactions.csv"
    if not os.path.exists(src_path):
        generate_dataset(src_path)

    df = pd.read_csv(src_path, parse_dates=["timestamp"])
    exported = export_to_bank_api_format(df)

    out_path = "data/raw/bank_api_shaped_dummy.csv"
    exported.to_csv(out_path, index=False)
    print(f"Exported {len(exported)} rows to {out_path}")
    print(exported.head())