"""
Tests for models/rules_baseline.py — focused on the behaviors that were
actually bugs at some point during development, so a regression would be
caught here.
"""

from datetime import datetime, timedelta

from features.rolling_stats import UserRollingState
from models.rules_baseline import (
    check_amount_zscore,
    check_failure_ratio,
    check_velocity_spike,
)


def make_transaction(ts, amount=10.0, status='success'):
    return {'timestamp': ts, 'amount': amount, 'status': status}


def _warmed_up_state(base_time, amount=10.0):
    state = UserRollingState(user_id='u1')
    for i in range(10):
        state.update(make_transaction(base_time + timedelta(minutes=i), amount=amount))
    return state


def test_check_amount_zscore_catches_high_amounts():
    base_time = datetime(2026, 1, 1, 10, 0)
    state = _warmed_up_state(base_time)
    assert check_amount_zscore(state, amount=1000.0) is True


def test_check_amount_zscore_catches_low_amounts_too():
    """Regression test: an earlier version only checked score > threshold,
    missing abnormally LOW amounts entirely (relevant since velocity-burst
    anomalies in this project tend to use small amounts)."""
    base_time = datetime(2026, 1, 1, 10, 0)
    state = _warmed_up_state(base_time, amount=100.0)
    assert check_amount_zscore(state, amount=0.01) is True


def test_check_amount_zscore_ignores_normal_amounts():
    base_time = datetime(2026, 1, 1, 10, 0)
    state = _warmed_up_state(base_time, amount=10.0)
    assert check_amount_zscore(state, amount=11.0) is False


def test_check_velocity_spike_detects_burst():
    state = UserRollingState(user_id='u1')
    base_time = datetime(2026, 1, 1, 10, 0)

    # Build up an hour of normal, sparse activity first
    for i in range(5):
        state.update(make_transaction(base_time + timedelta(minutes=i * 12)))

    burst_time = base_time + timedelta(minutes=60)
    for i in range(6):
        state.update(make_transaction(burst_time + timedelta(seconds=i * 10)))

    assert check_velocity_spike(state, timestamp=burst_time + timedelta(seconds=60)) is True


def test_check_failure_ratio_requires_minimum_transactions():
    """A single failed transaction alone shouldn't trigger this check —
    MIN_TXNS_FOR_FAILURE_CHECK exists specifically to avoid that noise."""
    state = UserRollingState(user_id='u1')
    base_time = datetime(2026, 1, 1, 10, 0)
    state.update(make_transaction(base_time, status='failed'))

    assert check_failure_ratio(state, timestamp=base_time) is False


def test_check_failure_ratio_flags_high_failure_rate():
    state = UserRollingState(user_id='u1')
    base_time = datetime(2026, 1, 1, 10, 0)
    for i, status in enumerate(['failed', 'failed', 'failed', 'success']):
        state.update(make_transaction(base_time + timedelta(minutes=i), status=status))

    assert check_failure_ratio(state, timestamp=base_time + timedelta(minutes=3)) is True