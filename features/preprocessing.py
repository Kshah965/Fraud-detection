"""
Preprocessing: turn raw transactions + rolling stats into a clean feature
matrix ready for the ML models (Isolation Forest, LOF).
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

from features.rolling_stats import RollingStatsManager
from config import SHORT_WINDOW_MIN, LONG_WINDOW_MIN


def add_rolling_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds velocity/rate features the ML models were previously missing:
    velocity_short, velocity_long (per-user transaction counts), failure_ratio_short
    (per-user), and global_rate_short (system-wide). Reuses RollingStatsManager
    — the same engine the rules baseline uses — rather than a separate pandas
    reimplementation, so this can't drift out of sync with validated logic.

    Call this ONCE on the FULL dataset before time_based_split, not per-split.
    Two reasons: (1) it eliminates the train/test boundary discontinuity that
    engineer_features has (each user's rolling history resets at the start of
    the test set otherwise), and (2) it's leakage-safe regardless, since each
    row's features are captured before that row updates state — strictly
    backward-looking, same causal guarantee as the live event loop.
    """
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    chrono = df.sort_values('timestamp')  # preserves original index labels

    mgr = RollingStatsManager()
    velocity_short, velocity_long, failure_ratio_short, global_rate_short = [], [], [], []

    for _, row in chrono.iterrows():
        txn = row.to_dict()
        user_state = mgr.get_user_state(txn['user_id'])

        velocity_short.append(user_state.velocity(SHORT_WINDOW_MIN, reference_time=txn['timestamp']) if user_state else 0)
        velocity_long.append(user_state.velocity(LONG_WINDOW_MIN, reference_time=txn['timestamp']) if user_state else 0)
        failure_ratio_short.append(user_state.failure_ratio(SHORT_WINDOW_MIN, reference_time=txn['timestamp']) if user_state else 0.0)
        global_rate_short.append(mgr.global_state.current_rate(SHORT_WINDOW_MIN, reference_time=txn['timestamp']))

        mgr.update(txn)  # update AFTER capturing — same no-self-leakage rule as rules_baseline.py

    chrono['velocity_short'] = velocity_short
    chrono['velocity_long'] = velocity_long
    chrono['failure_ratio_short'] = failure_ratio_short
    chrono['global_rate_short'] = global_rate_short

    return chrono.sort_index()  # restore caller's original row order


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the model-ready feature set per transaction: rolling counts, time
    since last transaction, amount z-score, temporal features, and a failure
    flag. NOTE: is_anomaly must never be included as a feature — evaluation
    only.
    """
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Sort by user+time to compute correct per-user rolling sequences.
    df = df.sort_values(by=['user_id', 'timestamp'])

    # 1. Temporal features
    df['hour_of_day'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek

    # 2. Time since last transaction per user
    df['time_since_last_tx'] = df.groupby('user_id')['timestamp'].diff().dt.total_seconds().fillna(86400)

    # 3. Rolling amount z-score per user (excludes the current row via .shift()
    #    so there's no leakage of the current transaction into its own baseline).
    #    min_periods=3 (not 1) avoids the same cold-start blowup we fixed in
    #    rolling_stats.py — a single prior data point isn't enough to trust a std dev.
    rolling_mean = df.groupby('user_id')['amount'].transform(
        lambda x: x.shift().rolling(window=10, min_periods=3).mean()
    )
    rolling_std = df.groupby('user_id')['amount'].transform(
        lambda x: x.shift().rolling(window=10, min_periods=3).std()
    )
    rolling_std = rolling_std.replace(0.0, 1.0)
    df['amount_zscore'] = ((df['amount'] - rolling_mean) / rolling_std).fillna(0.0)

    # 4. Failure signal as a numeric feature — status itself gets dropped
    #    later (non-numeric), but this preserves the signal. Worth keeping:
    #    failure rate was found to be ~36x higher among labeled anomalies
    #    than normal transactions in this dataset, so this is a genuinely
    #    important feature, not a formality.
    if 'status' in df.columns:
        df['is_failed'] = (df['status'] == 'failed').astype(int)

    df = df.replace([np.inf, -np.inf], 0.0)

    # 5. Restore original row order via the preserved index, NOT by
    #    re-sorting on timestamp. Re-sorting by timestamp alone breaks ties
    #    (duplicate timestamps) differently than however the caller's
    #    original ordering broke them — confirmed this causes real
    #    misalignment (80/6323 rows in testing) between this output and the
    #    caller's original dataframe order, silently corrupting downstream
    #    score-to-transaction attribution. sort_index() has no such
    #    ambiguity since index labels are unique.
    df = df.sort_index()

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical fields."""
    cols_to_encode = ['transaction_type', 'endpoint']
    existing_cols = [c for c in cols_to_encode if c in df.columns]

    encoded_df = pd.get_dummies(df, columns=existing_cols, drop_first=False)

    for col in encoded_df.columns:
        if encoded_df[col].dtype == bool:
            encoded_df[col] = encoded_df[col].astype(int)

    return encoded_df


def scale_features(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Fit StandardScaler on train only, apply to both train and test.
    `status` is dropped here (non-numeric) but its signal survives via the
    is_failed column added in engineer_features, which is NOT in drop_cols.

    Also drops any column starting with '_' — this is the convention both
    data/loader.py and data/loader_bank_api.py use for extra reference
    fields (e.g. _currency, _oldbalanceOrg) that are kept for optional
    investigation but aren't meant to be fed to the model as-is (they're
    non-numeric or would need their own explicit encoding first).
    """
    drop_cols = ['transaction_id', 'user_id', 'timestamp', 'status', 'is_anomaly']
    drop_cols += [c for c in train_df.columns if c.startswith('_')]

    X_train = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])
    X_test = test_df.drop(columns=[c for c in drop_cols if c in test_df.columns])

    X_train, X_test = X_train.align(X_test, join='left', axis=1, fill_value=0)

    # Some data sources don't provide every field (e.g. latency_ms is None
    # for the bank-api loader, which has no latency data at all) — an
    # entirely-null column breaks StandardScaler/LOF outright, so drop it
    # rather than let it silently poison every other feature via NaN.
    all_null_cols = [c for c in X_train.columns if X_train[c].isna().all()]
    if all_null_cols:
        print(f"Note: dropping columns with no data in this source: {all_null_cols}")
        X_train = X_train.drop(columns=all_null_cols)
        X_test = X_test.drop(columns=[c for c in all_null_cols if c in X_test.columns])

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(X_train)
    test_scaled = scaler.transform(X_test)

    return train_scaled, test_scaled, scaler


def time_based_split(df: pd.DataFrame, test_size: float = 0.2):
    """
    Split chronologically (NOT randomly) to avoid temporal leakage.
    Both splits get reset_index(drop=True) — this matters: downstream code
    scores test_df positionally against numpy arrays (iso_scores, lof_scores),
    so test_df's index must start at 0, not continue from train_df's range.
    """
    df = df.sort_values('timestamp').reset_index(drop=True)
    split_idx = int(len(df) * (1 - test_size))

    train_df = df.iloc[:split_idx].copy().reset_index(drop=True)
    test_df = df.iloc[split_idx:].copy().reset_index(drop=True)

    return train_df, test_df