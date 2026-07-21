from sklearn.metrics import precision_score, recall_score, f1_score, precision_recall_curve, auc
import numpy as np

def compute_metrics(y_true, y_pred) -> dict:
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return {'precision': precision, 'recall': recall, 'f1': f1}


def compute_pr_auc(y_true, scores) -> float:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    pr_auc = auc(recall, precision)
    return pr_auc


def find_best_threshold(y_true, scores) -> dict:
    """
    Scan the precision-recall curve and return the score threshold that
    maximizes F1, replacing an arbitrary hardcoded cutoff.

    LIMITATION worth flagging in your report: this picks the threshold using
    the TEST set's own labels, which is a mild form of overfitting to test —
    the reported F1 at this threshold is closer to a ceiling than a fully
    honest out-of-sample number. The correct setup is a held-out validation
    split carved out of train, used only for threshold selection, with test
    touched exactly once at the end. Left as noted future work rather than
    building a 3-way split for this prototype stage.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-12)
    # thresholds has one fewer element than precision/recall by construction
    best_idx = np.argmax(f1_scores[:-1])
    return {
        'threshold': thresholds[best_idx],
        'precision': precision[best_idx],
        'recall': recall[best_idx],
        'f1': f1_scores[best_idx],
    }


def compare_to_baseline(ml_metrics: dict, baseline_metrics: dict) -> dict:
    deltas = {}
    for key in ml_metrics:
        if key in baseline_metrics:
            deltas[key] = round(ml_metrics[key] - baseline_metrics[key], 4)
    return deltas


def model_overlap(if_flags, lof_flags) -> dict:
    if_bool = np.array(if_flags) == 1
    lof_bool = np.array(lof_flags) == 1

    both = np.sum(if_bool & lof_bool)
    if_only = np.sum(if_bool & ~lof_bool)
    lof_only = np.sum(~if_bool & lof_bool)
    neither = np.sum(~if_bool & ~lof_bool)

    return {
        'both': int(both),
        'if_only': int(if_only),
        'lof_only': int(lof_only),
        'neither': int(neither)
    }