"""
Preprocessing: turn raw transactions + rolling stats into a clean feature
matrix ready for the ML models (Isolation Forest, LOF).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import LONG_WINDOW_MIN, SHORT_WINDOW_MIN
from features.rolling_stats import RollingStatsManager


def add_rolling_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add rolling velocity and failure ratio features to the dataframe.
    models need txn counts and failure ratios to detect anomalies, so we compute them here
    computes each rows stats before updating rolling state
    then restores the original rows. checks HOW FAST txn are coming in and how many are failing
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

        mgr.update(txn) 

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
    how unusual is this transaction's details? checks amount and times. 

    """
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    
    df = df.sort_values(by=['user_id', 'timestamp'])

    
    df['hour_of_day'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek

    # Time since last transaction per user
    df['time_since_last_tx'] = df.groupby('user_id')['timestamp'].diff().dt.total_seconds().fillna(86400)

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
    Fit StandardScaler on train only,
    Normalization of data and scale it and return format that will be fed directly into the ML models. 
    also removes Null columns 
    """
    drop_cols = ['transaction_id', 'user_id', 'timestamp', 'status', 'is_anomaly']
    drop_cols += [c for c in train_df.columns if c.startswith('_')]

    X_train = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])
    X_test = test_df.drop(columns=[c for c in drop_cols if c in test_df.columns])

    X_train, X_test = X_train.align(X_test, join='left', axis=1, fill_value=0)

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
    This is important for time-series data like transactions, where future data cannot be used to predict the past
    """
    df = df.sort_values('timestamp').reset_index(drop=True)
    split_idx = int(len(df) * (1 - test_size))

    train_df = df.iloc[:split_idx].copy().reset_index(drop=True)
    test_df = df.iloc[split_idx:].copy().reset_index(drop=True)

    return train_df, test_df