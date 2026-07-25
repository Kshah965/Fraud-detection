"""
Rolling statistics engine.

Maintains per-user and global state that updates as new transactions arrive, 
without needing to recompute over full history. Uses sliding windows and 
Exponentially Weighted Moving Averages (EWMA) for memory efficiency.
"""

from collections import deque
from datetime import timedelta

from config import LONG_WINDOW_MIN, EWMA_ALPHA


class UserRollingState:
    """
    Tracks a single user's rolling statistics, including EWMA amount baseline 
    and transaction velocity within configured time windows.
    """

    def __init__(self, user_id, min_history_for_zscore: int = 5, min_std_floor: float = 1.0):
        self.user_id = user_id
        self.ewma_mean = None
        self.ewma_var = 0.0
        self.history = deque()  # Stores tuples of (timestamp, amount, status)
        self.last_seen = None
        self.seconds_since_last = None
        self.n_seen = 0
        
        # Safeguards against division-by-zero or extreme variance on new accounts
        self.min_history_for_zscore = min_history_for_zscore
        self.min_std_floor = min_std_floor

    def update(self, transaction: dict):
        """Update rolling state with a new transaction for this user."""
        ts = transaction['timestamp']
        amount = transaction['amount']
        status = transaction.get('status', 'success')

        if self.last_seen:
            self.seconds_since_last = (ts - self.last_seen).total_seconds()

        # Standard exponential smoothing for mean and variance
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
        """Removes transactions that fall outside the maximum tracking window."""
        cutoff = current_time - timedelta(minutes=max_window_minutes)
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

    def zscore(self, amount: float) -> float:
        """
        Calculates the z-score of an amount relative to the user's history.
        Returns 0.0 if the user lacks sufficient history to form a baseline.
        """
        if self.ewma_mean is None or self.n_seen < self.min_history_for_zscore:
            return 0.0
            
        std = max(self.ewma_var ** 0.5, self.min_std_floor)
        return (amount - self.ewma_mean) / std

    def velocity(self, window_minutes: int, reference_time=None) -> int:
        """Returns the transaction count within the specified time window."""
        ref = reference_time or self.last_seen
        if not ref:
            return 0
            
        cutoff = ref - timedelta(minutes=window_minutes)
        return sum(1 for ts, _, _ in self.history if ts >= cutoff)

    def failure_ratio(self, window_minutes: int, reference_time=None) -> float:
        """Returns the failure rate percentage within the specified time window."""
        ref = reference_time or self.last_seen
        if not ref:
            return 0.0
            
        cutoff = ref - timedelta(minutes=window_minutes)
        recent_statuses = [s for ts, _, s in self.history if ts >= cutoff]
        
        if not recent_statuses:
            return 0.0
        return sum(1 for s in recent_statuses if s == 'failed') / len(recent_statuses)


class GlobalRollingState:
    """
    Tracks system-wide rolling statistics to establish baseline volume 
    and detect global traffic anomalies.
    
    Limitation: The `expected_rate` baseline currently uses a single, continuous 
    Exponentially Weighted Moving Average (EWMA). It is not seasonality-aware. 
    Consequently, predictable daily traffic ramps (like morning business hours) 
    may temporarily register as false spikes until the EWMA catches up. 
    
    Future Plan: Implement time-bucketing (e.g., maintaining a separate 
    EWMA state for "Monday 8 AM" vs. "Sunday 2 AM") to account for natural 
    traffic seasonality.
    """

    def __init__(self, baseline_alpha: float = 0.05):
        self.history = deque()  # (timestamp, status)
        self.last_seen = None
        self._baseline_alpha = baseline_alpha
        self._expected_rate = None

    def update(self, transaction: dict):
        """Updates global state and recalculates the expected volume baseline."""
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
        """Removes global transactions that fall outside the tracking window."""
        cutoff = current_time - timedelta(minutes=max_window_minutes)
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

    def current_rate(self, window_minutes: int, reference_time=None) -> int:
        """Returns the total system volume within the specified time window."""
        ref = reference_time or self.last_seen
        if not ref:
            return 0
            
        cutoff = ref - timedelta(minutes=window_minutes)
        return sum(1 for ts, _ in self.history if ts >= cutoff)

    def current_failure_rate(self, window_minutes: int, reference_time=None) -> float:
        """Returns the total system failure rate within the specified time window."""
        ref = reference_time or self.last_seen
        if not ref:
            return 0.0
        cutoff = ref - timedelta(minutes=window_minutes)
        recent_statuses = [s for ts, s in self.history if ts >= cutoff]
        if not recent_statuses:
            return 0.0
        return sum(1 for s in recent_statuses if s == 'failed') / len(recent_statuses)

    def expected_rate(self) -> float:
        """Returns the EWMA expected baseline transaction volume."""
        return self._expected_rate if self._expected_rate is not None else 0.0


class RollingStatsManager:
    """
    Convenience wrapper used by the pipeline/replay loop: holds one
    UserRollingState per user plus a single GlobalRollingState, and routes
    each incoming transaction to both.
    
    Central router that updates both global and per-user rolling states.

    """

    def __init__(self):
        self.users: dict[str, UserRollingState] = {}
        self.global_state = GlobalRollingState()

    def update(self, transaction: dict):
        """Routes a single transaction to the appropriate state trackers."""
        user_id = transaction['user_id']
        if user_id not in self.users:
            self.users[user_id] = UserRollingState(user_id)
        self.users[user_id].update(transaction)
        self.global_state.update(transaction)

    def get_user_state(self, user_id):
        """Retrieves the rolling state for a specific user."""
        return self.users.get(user_id)
