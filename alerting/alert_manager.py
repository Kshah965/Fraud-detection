from datetime import datetime

try:
    from config import ALERT_COOLDOWN_SECONDS
except ModuleNotFoundError:
    ALERT_COOLDOWN_SECONDS = 3600

SEVERITY_RANK = {'watch': 1, 'warning': 2, 'critical': 3}


class AlertManager:
    def __init__(self, if_threshold: float = 0.0, lof_threshold: float = 1.5):
        self._last_alert_time = {}
        self.alert_log = []
        # Defaults match the old hardcoded values, but pass in
        # find_best_threshold()'s tuned values for consistency with
        # whatever thresholds evaluation actually used.
        self.if_threshold = if_threshold
        self.lof_threshold = lof_threshold

    def raise_alert(self, alert_type: str, user_id: str, severity: str, timestamp: datetime, details: dict = None):
        if severity == 'normal':
            return

        alert_key = (user_id, alert_type)
        is_suppressed = False

        if alert_key in self._last_alert_time:
            last_time, last_severity = self._last_alert_time[alert_key]
            time_since_last = (timestamp - last_time).total_seconds()
            escalating = SEVERITY_RANK[severity] > SEVERITY_RANK[last_severity]
            if time_since_last < ALERT_COOLDOWN_SECONDS and not escalating:
                is_suppressed = True

        status = 'suppressed_by_cooldown' if is_suppressed else 'fired'

        if not is_suppressed:
            self._last_alert_time[alert_key] = (timestamp, severity)

        self.alert_log.append({
            'timestamp': timestamp,
            'user_id': user_id,
            'alert_type': alert_type,
            'severity': severity,
            'status': status,
            'details': details or {}
        })

    def combine_scores(self, rules_flag: bool, if_score: float, lof_score: float) -> str:
        if_anomalous = if_score > self.if_threshold
        lof_anomalous = lof_score > self.lof_threshold

        ml_flags_count = sum([if_anomalous, lof_anomalous])

        if rules_flag and ml_flags_count >= 1:
            return 'critical'
        elif rules_flag or ml_flags_count == 2:
            return 'warning'
        elif ml_flags_count == 1:
            return 'watch'
        else:
            return 'normal'