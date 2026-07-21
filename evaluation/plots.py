"""
Visualizations for the results write-up: score distributions, precision-recall
curves, and an alert timeline overlaying detections against ground truth.
"""

import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc
import pandas as pd
import numpy as np


def plot_score_distribution(scores, is_anomaly, title="Anomaly Score Distribution"):
    """
    Histogram of anomaly scores, split by true label, to see separation quality.
    Uses a log scale on the y-axis to account for extreme class imbalance.
    """
    scores = np.array(scores)
    is_anomaly = np.array(is_anomaly)

    plt.figure(figsize=(10, 6))
    plt.hist(scores[is_anomaly == 0], bins=50, alpha=0.5, label='Normal', color='blue', log=True)
    plt.hist(scores[is_anomaly == 1], bins=50, alpha=0.5, label='Anomaly', color='red', log=True)

    plt.title(title)
    plt.xlabel('Anomaly Score')
    plt.ylabel('Frequency (Log Scale)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_pr_curves(y_true, model_scores_dict):
    """
    Plots multiple Precision-Recall curves on the same graph for model comparison.

    Args:
        y_true: Array of ground truth labels (0 for normal, 1 for anomaly)
        model_scores_dict: Dictionary formatted as {'Model Name': array_of_scores}
                            Scores must already be oriented so higher = more anomalous
                            (both isolation_forest_model.py and lof_model.py already
                            invert sklearn's raw decision_function output for this).
    """
    plt.figure(figsize=(10, 8))
    colors = ['purple', 'teal', 'darkorange', 'navy']

    for (label, scores), color in zip(model_scores_dict.items(), colors):
        precision, recall, _ = precision_recall_curve(y_true, scores)
        pr_auc = auc(recall, precision)

        plt.plot(recall, precision, color=color, lw=2,
                 label=f"{label} (AUC = {pr_auc:.3f})")

    plt.title('Precision-Recall Curve Comparison (IF vs LOF)')
    plt.xlabel('Recall (True Positive Rate)')
    plt.ylabel('Precision (Positive Predictive Value)')
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_alert_timeline(df, alert_log):
    """
    Timeline plot: transaction volume over time, with injected ground-truth
    anomaly windows marked, and system alerts overlaid as indicators.
    """
    plt.figure(figsize=(15, 6))

    df_plot = df.copy()
    df_plot['timestamp'] = pd.to_datetime(df_plot['timestamp'])
    hourly_volume = df_plot.set_index('timestamp').resample('1h').size()

    plt.plot(hourly_volume.index, hourly_volume.values, color='lightgray',
             linewidth=2, label='Normal Transaction Volume')

    anomalies = df_plot[df_plot['is_anomaly'] == 1]
    if not anomalies.empty:
        plt.scatter(anomalies['timestamp'], [0] * len(anomalies),
                    color='red', marker='|', alpha=0.5, label='Actual Anomalies (Ground Truth)')

    if alert_log:
        fired_alerts = [a for a in alert_log if a.get('status') == 'fired']
        if fired_alerts:
            alert_times = [pd.to_datetime(a['timestamp']) for a in fired_alerts]
            y_level = hourly_volume.max() * 1.05
            plt.scatter(alert_times, [y_level] * len(alert_times),
                        color='orange', marker='v', s=100, label='System Alerts Fired')

    plt.title('Alert System Performance Timeline')
    plt.xlabel('Date')
    plt.ylabel('Hourly Transaction Count')
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.show()
