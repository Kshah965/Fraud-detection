"""
Rules/statistics baseline layer — z-score, velocity, system-spike, and
failure-ratio thresholding. Not machine learning, but the always-on first
line of defense and the baseline the ML models get compared against.

IMPORTANT — call order requirement: every check in this module must be
called BEFORE state_manager.update() runs for the current transaction, not
after. Checking after update() means a transaction gets compared against a
baseline that already includes itself, which self-cancels the z-score check
in particular (confirmed: caps out around ~1.5 regardless of how extreme
the spike is, never crossing typical thresholds). All checks read state
only — they don't maintain any state of their own.
"""

from config import (
    Z_SCORE_THRESHOLD,
    VELOCITY_MULTIPLIER,
    SYSTEM_SPIKE_MULTIPLIER,
    SHORT_WINDOW_MIN,
    LONG_WINDOW_MIN,
    FAILURE_RATIO_THRESHOLD,
    MIN_TXNS_FOR_FAILURE_CHECK,
)


def check_amount_zscore(user_state, amount: float) -> bool:
    """
    Return True if this amount is anomalous relative to the user's own
    history — in EITHER direction (abnormally high OR abnormally low).
    user_state.zscore() handles the cold-start guard internally, returning
    0.0 until there's enough history to be confident.
    """
    if not user_state:
        return False
    return abs(user_state.zscore(amount)) > Z_SCORE_THRESHOLD


def check_velocity_spike(user_state, timestamp) -> bool:
    """
    Return True if the user's recent (short-window) transaction rate is far
    above what their own longer-window activity would predict.

    `timestamp` must be the current transaction's timestamp, passed
    explicitly — this must be called BEFORE state_manager.update() for the
    current transaction, using this timestamp as reference_time, not the
    default (self.last_seen), to get a correct "as of now" window.
    """
    if not user_state:
        return False

    long_count = user_state.velocity(LONG_WINDOW_MIN, reference_time=timestamp)
    short_count = user_state.velocity(SHORT_WINDOW_MIN, reference_time=timestamp)

    if long_count == 0:
        return False

    typical_short_count = long_count / (LONG_WINDOW_MIN / SHORT_WINDOW_MIN)

    # Require a minimum absolute count too, so a user going from 0->1
    # transactions isn't flagged as "infinite" growth.
    return short_count >= 4 and short_count > (typical_short_count * VELOCITY_MULTIPLIER)


def check_system_spike(global_state, timestamp) -> bool:
    """
    Return True if current system-wide short-window volume is far above the
    expected baseline (GlobalRollingState.expected_rate — a flat EWMA
    baseline, not yet time-of-day aware; see project plan's "future work").
    Must be called with the current transaction's timestamp, before update().
    """
    if not global_state:
        return False

    current_volume = global_state.current_rate(SHORT_WINDOW_MIN, reference_time=timestamp)
    expected_long_volume = global_state.expected_rate()

    if expected_long_volume <= 0:
        return False

    expected_short_volume = expected_long_volume / (LONG_WINDOW_MIN / SHORT_WINDOW_MIN)

    return current_volume >= 20 and current_volume > (expected_short_volume * SYSTEM_SPIKE_MULTIPLIER)


def check_failure_ratio(user_state, timestamp) -> bool:
    """
    Return True if this user's recent failure rate is unusually high.
    Requires at least MIN_TXNS_FOR_FAILURE_CHECK recent transactions before
    flagging, so one failed transaction out of one attempt doesn't trigger it.
    """
    if not user_state:
        return False

    recent_count = user_state.velocity(SHORT_WINDOW_MIN, reference_time=timestamp)
    if recent_count < MIN_TXNS_FOR_FAILURE_CHECK:
        return False

    return user_state.failure_ratio(SHORT_WINDOW_MIN, reference_time=timestamp) > FAILURE_RATIO_THRESHOLD
