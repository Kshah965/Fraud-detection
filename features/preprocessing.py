"""
Preprocessing Pipeline.

Transforms raw transactions and rolling statistics into a standardized 
feature matrix ready for machine learning consumption. Handles temporal 
feature engineering, categorical encoding, and leakage-safe scaling.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from features.rolling_stats import RollingStatsManager
from config import SHORT_WINDOW_MIN, LONG_WINDOW_MIN


def add_rolling_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies streaming rolling statistics (velocity and failure ratios) to the dataset.
    
    Executed globally prior to temporal splitting to maintain continuous user 
    histories. This approach is temporal-leakage safe as the state updates 
    are strictly backward-looking. 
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
    flag. 
    NOTE: is_anomaly must never be included as a feature — evaluation
    only.
    """
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Sort by user+time to compute correct per-user rolling sequences
    df = df.sort_values(by=['user_id', 'timestamp'])

    # 1. Temporal features
    df['hour_of_day'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek

    # 2. Time since last transaction per user
    df['time_since_last_tx'] = df.groupby('user_id')['timestamp'].diff().dt.total_seconds().fillna(86400)

    # 3. Rolling amount z-score per user (excludes the current row via .shift()
    #    so there's no leakage of the current transaction into its own baseline).
    rolling_mean = df.groupby('user_id')['amount'].transform(
        lambda x: x.shift().rolling(window=10, min_periods=3).mean()
    )
    rolling_std = df.groupby('user_id')['amount'].transform(
        lambda x: x.shift().rolling(window=10, min_periods=3).std()
    )
    rolling_std = rolling_std.replace(0.0, 1.0)
    df['amount_zscore'] = ((df['amount'] - rolling_mean) / rolling_std).fillna(0.0)

    if 'status' in df.columns:
        df['is_failed'] = (df['status'] == 'failed').astype(int)

    df = df.replace([np.inf, -np.inf], 0.0)

    # Restore original row order via the preserved index to ensure downstream array alignment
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
    Fits standard scaler on training data and applies to both train and test sets.
    Safely handles shape mismatches caused by one-hot encoding discrepancies.

    """
    drop_cols = ['transaction_id', 'user_id', 'timestamp', 'status', 'is_anomaly']
    drop_cols += [c for c in train_df.columns if c.startswith('_')]

    X_train = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])
    X_test = test_df.drop(columns=[c for c in drop_cols if c in test_df.columns])
    # Ensure Train and Test have identical columns post-encoding

    X_train, X_test = X_train.align(X_test, join='left', axis=1, fill_value=0)

    # Some data sources don't provide every field 
    # Drop entirely null columns (e.g., missing latency data) to prevent scaler corruption
    all_null_cols = [c for c in X_train.columns if X_train[c].isna().all()]
    if all_null_cols:
        X_train = X_train.drop(columns=all_null_cols)
        X_test = X_test.drop(columns=[c for c in all_null_cols if c in X_test.columns])

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(X_train)
    test_scaled = scaler.transform(X_test)

    return train_scaled, test_scaled, scaler


def time_based_split(df: pd.DataFrame, test_size: float = 0.2):
   
    """
    Performs a chronological train/test split to prevent temporal data leakage.
    Resets indices to align with zero-indexed prediction arrays downstream.
    """
    df = df.sort_values('timestamp').reset_index(drop=True)
    split_idx = int(len(df) * (1 - test_size))

    train_df = df.iloc[:split_idx].copy().reset_index(drop=True)
    test_df = df.iloc[split_idx:].copy().reset_index(drop=True)

    return train_df, test_df