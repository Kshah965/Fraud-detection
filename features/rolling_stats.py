"""
Rolling statistics engine — maintains per-user and global state that updates
as new transactions arrive, without needing to recompute over full history
each time.

Design: each state object keeps a deque of recent (timestamp, ...) tuples
covering the longest window we care about (LONG_WINDOW_MIN). Shorter windows
are computed by filtering that same deque, so we only ever store one rolling
buffer per entity, not one per window size.
"""

from collections import deque
from datetime import timedelta

from config import LONG_WINDOW_MIN, EWMA_ALPHA


class UserRollingState:
    """
    Tracks one user's rolling stats: EWMA mean/std of amount (for z-scoring
    new amounts), a rolling transaction history (for velocity + failure
    ratio at any window size up to LONG_WINDOW_MIN), and time since last
    transaction.
    """

    def __init__(self, user_id, min_history_for_zscore: int = 5, min_std_floor: float = 1.0):
        self.user_id = user_id
        self.ewma_mean = None
        self.ewma_var = 0.0
        self.history = deque()  # (timestamp, amount, status)
        self.last_seen = None
        self.seconds_since_last = None  # gap before the most recent update()
        self.n_seen = 0
        # Guards against the cold-start problem: with very few prior
        # transactions, the EWMA variance estimate is unstable and can
        # collapse near zero, making completely normal amounts look like
        # extreme outliers. zscore() returns 0 (not confident) until the
        # user has at least min_history_for_zscore transactions, and the
        # std dev is floored at min_std_floor to avoid division blow-ups
        # even after warm-up.
        self.min_history_for_zscore = min_history_for_zscore
        self.min_std_floor = min_std_floor

    def update(self, transaction: dict):
        """Update rolling state with a new transaction for this user."""
        ts = transaction['timestamp']
        amount = transaction['amount']
        status = transaction.get('status', 'success')

        self.seconds_since_last = (
            (ts - self.last_seen).total_seconds() if self.last_seen is not None else None
        )

        # EWMA mean/variance update (standard exponential smoothing form).
        if self.ewma_mean is None:
            self.ewma_mean = amount
            self.ewma_var = 0.0
        else:
            diff = amount - self.ewma_mean
            self.ewma_mean += EWMA_ALPHA * diff
            self.ewma_var = (1 - EWMA_ALPHA) * (self.ewma_var + EWMA_ALPHA * diff ** 2)

        self.history.append((ts, amount, status))
        self._prune(ts)
        self.last_seen = ts
        self.n_seen += 1

    def _prune(self, current_time, max_window_minutes: int = LONG_WINDOW_MIN):
        cutoff = current_time - timedelta(minutes=max_window_minutes)
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

    def zscore(self, amount: float) -> float:
        """
        Return how many std devs `amount` is from this user's EWMA baseline.
        Returns 0.0 (not confident) until the user has enough history to
        make the estimate meaningful — see min_history_for_zscore.
        """
        if self.ewma_mean is None or self.n_seen < self.min_history_for_zscore:
            return 0.0
        std = max(self.ewma_var ** 0.5, self.min_std_floor)
        return (amount - self.ewma_mean) / std

    def velocity(self, window_minutes: int, reference_time=None) -> int:
        """Return transaction count in the last `window_minutes` for this user."""
        ref = reference_time or self.last_seen
        if ref is None:
            return 0
        cutoff = ref - timedelta(minutes=window_minutes)
        return sum(1 for ts, _, _ in self.history if ts >= cutoff)

    def failure_ratio(self, window_minutes: int, reference_time=None) -> float:
        """Return the fraction of this user's transactions that failed in the window."""
        ref = reference_time or self.last_seen
        if ref is None:
            return 0.0
        cutoff = ref - timedelta(minutes=window_minutes)
        recent_statuses = [s for ts, _, s in self.history if ts >= cutoff]
        if not recent_statuses:
            return 0.0
        return sum(1 for s in recent_statuses if s == 'failed') / len(recent_statuses)


class GlobalRollingState:
    """
    Tracks system-wide rolling stats: overall volume and failure rate, plus
    an expected baseline for volume comparison.

    NOTE: expected_rate() here is a simple slow-moving EWMA of the long-window
    count — it is NOT yet time-of-day/day-of-week aware. That's the
    "seasonality-aware baseline" stretch goal from the project plan. Until
    that's built, expect this baseline to lag behind predictable daily
    patterns (e.g. it will look like a false "spike" every morning when
    business-hours traffic ramps up, until it catches up).
    """

    def __init__(self, baseline_alpha: float = 0.05):
        self.history = deque()  # (timestamp, status)
        self.last_seen = None
        self._baseline_alpha = baseline_alpha
        self._expected_rate = None

    def update(self, transaction: dict):
        ts = transaction['timestamp']
        status = transaction.get('status', 'success')
        self.history.append((ts, status))
        self._prune(ts)
        self.last_seen = ts

        # Slowly adapt the baseline using the current long-window rate as a sample.
        current_long_rate = self.current_rate(LONG_WINDOW_MIN)
        if self._expected_rate is None:
            self._expected_rate = current_long_rate
        else:
            self._expected_rate += self._baseline_alpha * (current_long_rate - self._expected_rate)

    def _prune(self, current_time, max_window_minutes: int = LONG_WINDOW_MIN):
        cutoff = current_time - timedelta(minutes=max_window_minutes)
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

    def current_rate(self, window_minutes: int, reference_time=None) -> int:
        ref = reference_time or self.last_seen
        if ref is None:
            return 0
        cutoff = ref - timedelta(minutes=window_minutes)
        return sum(1 for ts, _ in self.history if ts >= cutoff)

    def current_failure_rate(self, window_minutes: int, reference_time=None) -> float:
        ref = reference_time or self.last_seen
        if ref is None:
            return 0.0
        cutoff = ref - timedelta(minutes=window_minutes)
        recent_statuses = [s for ts, s in self.history if ts >= cutoff]
        if not recent_statuses:
            return 0.0
        return sum(1 for s in recent_statuses if s == 'failed') / len(recent_statuses)

    def expected_rate(self) -> float:
        """Expected long-window transaction count, based on a slow EWMA baseline."""
        return self._expected_rate if self._expected_rate is not None else 0.0


class RollingStatsManager:
    """
    Convenience wrapper used by the pipeline/replay loop: holds one
    UserRollingState per user plus a single GlobalRollingState, and routes
    each incoming transaction to both.
    """

    def __init__(self):
        self.users: dict[str, UserRollingState] = {}
        self.global_state = GlobalRollingState()

    def update(self, transaction: dict):
        user_id = transaction['user_id']
        if user_id not in self.users:
            self.users[user_id] = UserRollingState(user_id)
        self.users[user_id].update(transaction)
        self.global_state.update(transaction)

    def get_user_state(self, user_id):
        return self.users.get(user_id)
