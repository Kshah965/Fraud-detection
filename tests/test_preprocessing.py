"""
Tests for features/preprocessing.py — focused on the two behaviors that
were actually bugs during development: row-order preservation in
engineer_features(), and the index reset in time_based_split() (which
caused a real IndexError before it was fixed).
"""

from datetime import datetime, timedelta
import pandas as pd
import pytest

from features.preprocessing import engineer_features, time_based_split


def make_transactions(n=20, with_duplicate_timestamps=False):
    base = datetime(2026, 1, 1, 10, 0)
    rows = []
    for i in range(n):
        ts = base + timedelta(minutes=0 if with_duplicate_timestamps and i % 2 else i)
        rows.append({
            'transaction_id': str(i),
            'user_id': f'U_{i % 3:03d}',
            'timestamp': ts,
            'amount': 10.0 + i,
            'transaction_type': 'purchase',
            'status': 'success',
            'endpoint': '/api/checkout',
            'is_anomaly': 0,
        })
    return pd.DataFrame(rows)


def test_engineer_features_preserves_row_order_with_duplicate_timestamps():
    """Regression test: an earlier version restored row order by re-sorting
    on timestamp, which broke ties (duplicate timestamps) differently than
    the caller's original order — confirmed this silently misaligned rows
    in testing. sort_index() should make this impossible."""
    df = make_transactions(n=20, with_duplicate_timestamps=True)
    result = engineer_features(df.copy())

    assert (df['transaction_id'].values == result['transaction_id'].values).all()


def test_engineer_features_adds_expected_columns():
    df = make_transactions(n=10)
    result = engineer_features(df)

    for col in ['hour_of_day', 'day_of_week', 'time_since_last_tx', 'amount_zscore', 'is_failed']:
        assert col in result.columns


def test_time_based_split_resets_index_on_both_halves():
    """Regression test: train_df/test_df must both start at index 0 —
    downstream code scores test_df positionally against numpy score
    arrays, so a continuing index caused a real IndexError before this
    was fixed."""
    df = make_transactions(n=50)
    train_df, test_df = time_based_split(df, test_size=0.2)

    assert train_df.index[0] == 0
    assert test_df.index[0] == 0


def test_time_based_split_is_chronological_not_random():
    df = make_transactions(n=50)
    train_df, test_df = time_based_split(df, test_size=0.2)

    assert train_df['timestamp'].max() <= test_df['timestamp'].min()


def test_time_based_split_respects_test_size():
    df = make_transactions(n=100)
    train_df, test_df = time_based_split(df, test_size=0.2)

    assert len(test_df) == 20
    assert len(train_df) == 80