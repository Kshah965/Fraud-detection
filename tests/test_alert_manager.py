"""
Tests for alerting/alert_manager.py — focused on the cooldown/escalation
behavior (the trickiest logic in this file) and the severity tiers in
combine_scores.
"""

from datetime import datetime, timedelta

from alerting.alert_manager import AlertManager


def test_raise_alert_fires_on_first_occurrence():
    manager = AlertManager()
    manager.raise_alert('velocity', 'u1', 'watch', datetime(2026, 1, 1, 10, 0))

    assert len(manager.alert_log) == 1
    assert manager.alert_log[0]['status'] == 'fired'


def test_raise_alert_suppressed_within_cooldown_same_severity():
    """A second alert of the same severity, shortly after the first, should
    be suppressed rather than spamming the log."""
    manager = AlertManager()
    t0 = datetime(2026, 1, 1, 10, 0)

    manager.raise_alert('velocity', 'u1', 'watch', t0)
    manager.raise_alert('velocity', 'u1', 'watch', t0 + timedelta(seconds=30))

    assert manager.alert_log[1]['status'] == 'suppressed_by_cooldown'


def test_raise_alert_escalation_bypasses_cooldown():
    """A more severe alert should fire even while still inside the cooldown
    window started by a less severe one — this was a deliberate fix so a
    'critical' never gets silently swallowed by an earlier 'watch'."""
    manager = AlertManager()
    t0 = datetime(2026, 1, 1, 10, 0)

    manager.raise_alert('velocity', 'u1', 'watch', t0)
    manager.raise_alert('velocity', 'u1', 'critical', t0 + timedelta(seconds=30))

    assert manager.alert_log[1]['status'] == 'fired'
    assert manager.alert_log[1]['severity'] == 'critical'


def test_raise_alert_ignores_normal_severity():
    manager = AlertManager()
    manager.raise_alert('velocity', 'u1', 'normal', datetime(2026, 1, 1, 10, 0))

    assert len(manager.alert_log) == 0


def test_combine_scores_critical_when_rules_and_ml_agree():
    manager = AlertManager(if_threshold=0.0, lof_threshold=1.5)
    severity = manager.combine_scores(rules_flag=True, if_score=0.5, lof_score=0.0)
    assert severity == 'critical'


def test_combine_scores_watch_with_single_ml_flag_only():
    manager = AlertManager(if_threshold=0.0, lof_threshold=1.5)
    severity = manager.combine_scores(rules_flag=False, if_score=0.5, lof_score=0.0)
    assert severity == 'watch'


def test_combine_scores_normal_when_nothing_flagged():
    manager = AlertManager(if_threshold=0.0, lof_threshold=1.5)
    severity = manager.combine_scores(rules_flag=False, if_score=-0.1, lof_score=0.0)
    assert severity == 'normal'