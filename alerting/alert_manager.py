from datetime import datetime

from config import ALERT_COOLDOWN_SECONDS

SEVERITY_RANK = {'watch': 1, 'warning': 2, 'critical': 3}


class AlertManager:
    def __init__(self, if_threshold: float = 0.0, lof_threshold: float = 1.5):
        # State tracking: {(user_id, alert_type): (last_timestamp, last_severity)}
        self._last_alert_time = {}
        self.alert_log = []
        self.if_threshold = if_threshold
        self.lof_threshold = lof_threshold

    def raise_alert(self, alert_type: str, user_id: str, severity: str, timestamp: datetime, details: dict = None):
        """
        Logs an alert and manages cooldown suppression and severity escalation.

        Logic:
            - Ignores 'normal' severity alerts.
            - Suppresses duplicate alerts for the same user/type within cooldown period.
            - Bypasses cooldown if the severity escalates to a higher rank.
        """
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

        if is_suppressed:
            status = 'suppressed_by_cooldown'
        else:
            status = 'fired'
            self._last_alert_time[alert_key] = (timestamp, severity)

        self.alert_log.append({
            'timestamp': timestamp,
            'user_id': user_id,
            'alert_type': alert_type,
            'severity': severity,
            'status': status,
            'details': details if details is not None else {}
        })

    def combine_scores(self, rules_flag: bool, if_score: float, lof_score: float) -> str:
        """
        Evaluates rule flags and ML anomaly scores to determine alert severity.

        Logic:
            - 'critical': Rule flagged AND at least 1 ML model flagged.
            - 'warning' : Rule flagged OR both ML models flagged.
            - 'watch'   : Exactly 1 ML model flagged.
            - 'normal'  : No flags or anomalies detected.
        """
        if_anomalous = if_score > self.if_threshold
        lof_anomalous = lof_score > self.lof_threshold

        ml_flags_count = if_anomalous + lof_anomalous

        if rules_flag and ml_flags_count >= 1:
            return 'critical'
        elif rules_flag or ml_flags_count == 2:
            return 'warning'
        elif ml_flags_count == 1:
            return 'watch'
        else:
            return 'normal'