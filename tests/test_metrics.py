"""
Tests for evaluation/metrics.py — pure functions, straightforward to test
against known inputs/outputs.
"""

import numpy as np

from evaluation.metrics import compute_metrics, find_best_threshold, model_overlap, compare_to_baseline


def test_compute_metrics_perfect_predictions():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 1, 1]
    result = compute_metrics(y_true, y_pred)

    assert result['precision'] == 1.0
    assert result['recall'] == 1.0
    assert result['f1'] == 1.0


def test_compute_metrics_no_positives_predicted():
    """Should return 0s, not raise/warn-crash, when a model flags nothing."""
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 0, 0]
    result = compute_metrics(y_true, y_pred)

    assert result['precision'] == 0.0
    assert result['recall'] == 0.0


def test_find_best_threshold_separates_clean_scores():
    """With clearly separated scores, the best threshold should sit between
    the two clusters and achieve perfect F1."""
    y_true = [0, 0, 0, 1, 1, 1]
    scores = [0.1, 0.2, 0.15, 0.8, 0.9, 0.85]

    result = find_best_threshold(y_true, scores)

    assert result['f1'] > 0.999
    assert 0.2 <= result['threshold'] <= 0.8


def test_model_overlap_counts_correctly():
    if_flags = [1, 1, 0, 0, 1]
    lof_flags = [1, 0, 1, 0, 1]

    result = model_overlap(if_flags, lof_flags)

    assert result['both'] == 2      # indices 0, 4
    assert result['if_only'] == 1   # index 1
    assert result['lof_only'] == 1  # index 2
    assert result['neither'] == 1   # index 3


def test_compare_to_baseline_computes_deltas():
    ml_metrics = {'precision': 0.9, 'recall': 0.6, 'f1': 0.72}
    baseline_metrics = {'precision': 0.4, 'recall': 0.7, 'f1': 0.5}

    deltas = compare_to_baseline(ml_metrics, baseline_metrics)

    assert deltas['precision'] == 0.5
    assert deltas['recall'] == -0.1
    assert abs(deltas['f1'] - 0.22) < 1e-6