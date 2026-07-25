"""
Tests for features/rolling_stats.py — focused on the two behaviors that
actually matter here: the cold-start guard (a known bug we fixed) and
correct time-windowed counting.
"""

from datetime import datetime, timedelta
import pytest

from features.rolling_stats import UserRollingState, GlobalRollingState


def make_transaction(ts, amount=10.0, status='success'):
    return {'timestamp': ts, 'amount': amount, 'status': status}


def test_zscore_returns_zero_before_warmup():
    """A user with only 1 transaction shouldn't get a confident z-score —
    without this guard, a single data point can make a normal amount look
    like an extreme outlier (see README's "Notable engineering decisions")."""
    state = UserRollingState(user_id='u1')
    state.update(make_transaction(datetime(2026, 1, 1, 10, 0), amount=10.0))

    assert state.zscore(500.0) == 0.0


def test_zscore_detects_outlier_after_warmup():
    """Once there's enough history, a genuinely unusual amount should score high."""
    state = UserRollingState(user_id='u1')
    base_time = datetime(2026, 1, 1, 10, 0)
    for i in range(10):
        state.update(make_transaction(base_time + timedelta(minutes=i), amount=10.0))

    assert abs(state.zscore(500.0)) > 3.0


def test_velocity_counts_only_within_window():
    """velocity() should only count transactions inside the requested window,
    not the user's full history. Queried using the most recent transaction's
    own timestamp, matching how the pipeline actually calls this."""
    state = UserRollingState(user_id='u1')
    base_time = datetime(2026, 1, 1, 10, 0)

    state.update(make_transaction(base_time))
    state.update(make_transaction(base_time + timedelta(minutes=2)))
    state.update(make_transaction(base_time + timedelta(minutes=60)))  # well outside a 5-min window

    count = state.velocity(window_minutes=5, reference_time=base_time + timedelta(minutes=60))
    assert count == 1


def test_failure_ratio_computes_correctly():
    state = UserRollingState(user_id='u1')
    base_time = datetime(2026, 1, 1, 10, 0)

    state.update(make_transaction(base_time, status='failed'))
    state.update(make_transaction(base_time + timedelta(minutes=1), status='failed'))
    state.update(make_transaction(base_time + timedelta(minutes=2), status='success'))

    ratio = state.failure_ratio(window_minutes=5, reference_time=base_time + timedelta(minutes=2))
    assert ratio == pytest.approx(2 / 3)


def test_global_state_tracks_system_wide_rate():
    global_state = GlobalRollingState()
    base_time = datetime(2026, 1, 1, 10, 0)

    for i in range(5):
        global_state.update(make_transaction(base_time + timedelta(seconds=i * 10)))

    rate = global_state.current_rate(window_minutes=5, reference_time=base_time + timedelta(minutes=1))
    assert rate == 5