"""
Visualizations for the results write-up: score distributions, precision-recall
curves, model agreement matrices, and an alert timeline overlaying detections
against ground truth.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, precision_recall_curve

# Directory where output plots will be stored
OUTPUT_DIR = "eval_plots"


def plot_score_distribution(scores, is_anomaly, title="Anomaly Score Distribution", filename="score_distribution.png"):
    """
    Histogram of anomaly scores split by true label to assess separation quality.
    Saves the output image to the eval_plots/ directory.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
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

    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"Saved plot: {save_path}")
    plt.close()


def plot_pr_curves(y_true, model_scores_dict, filename="pr_curves.png"):
    """
    Plots Precision-Recall curves for multiple models on a single graph and saves to file.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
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

    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"Saved plot: {save_path}")
    plt.close()


def plot_agreement_matrix(overlap_dict: dict, filename="model_agreement_matrix.png"):
    """
    Visualizes the 2x2 Model Agreement Matrix between Isolation Forest and LOF.

    Args:
        overlap_dict (dict): Dictionary output from evaluation.model_overlap() containing
                             'both', 'if_only', 'lof_only', and 'neither'.
        filename (str): Target PNG image filename.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Format data into a 2x2 array matching IF (rows) vs LOF (columns)
    matrix = np.array([
        [overlap_dict.get('both', 0), overlap_dict.get('if_only', 0)],
        [overlap_dict.get('lof_only', 0), overlap_dict.get('neither', 0)]
    ])

    labels = [
        ['Both Flagged\n(High Consensus)', 'IF Only\n(Global Outliers)'],
        ['LOF Only\n(Local Outliers)', 'Neither Flagged\n(Normal Traffic)']
    ]

    # Format numerical counts with custom cell labels
    annot_matrix = np.empty((2, 2), dtype=object)
    for i in range(2):
        for j in range(2):
            annot_matrix[i, j] = f"{labels[i][j]}\n\nCount: {matrix[i, j]:,}"

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=annot_matrix,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=['LOF Flagged (1)', 'LOF Normal (0)'],
        yticklabels=['IF Flagged (1)', 'IF Normal (0)']
    )

    plt.title("Inter-Model Agreement Matrix (Isolation Forest vs. LOF)")
    plt.ylabel("Isolation Forest Output")
    plt.xlabel("Local Outlier Factor Output")

    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"Saved plot: {save_path}")
    plt.close()


def plot_alert_timeline(df, alert_log, filename="alert_timeline.png"):
    """
    Plots transaction volume over time overlaid with actual anomalies and system alerts.
    Saves the resulting timeline image to file.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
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

    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"Saved plot: {save_path}")
    plt.close()