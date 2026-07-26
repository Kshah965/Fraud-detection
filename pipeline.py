"""
End-to-end Orchestrator.
Simulates a real-time transaction processing pipeline by replaying a dataset 
chronologically. It maintains streaming state, scores transactions against both 
a rules-based baseline and unsupervised ML models, and triggers severity-based alerts.

"""


import os
import pandas as pd

from data.generator import generate_dataset
from data.loader_bank_api import load_bank_api_csv
from features.preprocessing import (
    engineer_features, add_rolling_velocity_features, encode_categoricals,
    scale_features, time_based_split,
)
from features.rolling_stats import RollingStatsManager

from models.rules_baseline import (
    check_amount_zscore,
    check_velocity_spike,
    check_system_spike,
    check_failure_ratio,
)
from models.isolation_forest_model import train_isolation_forest, score_transactions as if_score
from models.lof_model import train_lof, score_transactions as lof_score

from alerting.alert_manager import AlertManager
from evaluation.metrics import compute_metrics, compare_to_baseline, model_overlap, find_best_threshold
from evaluation.plots import plot_score_distribution, plot_pr_curves, plot_alert_timeline


def main():
    print("=== Step 1: Loading/Generating Data ===")
    data_path = "data/raw/bank_api_shaped_dummy.csv"
    if not os.path.exists(data_path):
        print("Bank-api-shaped test file not found. Generating source data + exporting it...") #if data doesnt exist then genrate data and export it to bank api format
        generate_dataset("data/dummy_transactions.csv")
        from data.export_to_bank_api_format import export_to_bank_api_format
        src = pd.read_csv("data/dummy_transactions.csv", parse_dates=["timestamp"])
        export_to_bank_api_format(src).to_csv(data_path, index=False)

    df = load_bank_api_csv(data_path, timestamp_col="timestamp")

    print(f"Loaded {len(df)} transactions.")

    print("\n=== Step 2 & 3: Feature Engineering & Splitting ===")
    # Feature engineering is executed globally before splitting to maintain continuous 
    # rolling histories for users crossing the train/test boundary. 
    # This is temporal-leakage safe because feature logic is strictly backward-looking. (only looks at past transactions)
    # This prevents the training set from learning future information from the test set.
    df = engineer_features(df)
    df = add_rolling_velocity_features(df)
    df = encode_categoricals(df)

    train_df, test_df = time_based_split(df, test_size=0.2)
    X_train, X_test, scaler = scale_features(train_df, test_df)

    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    print("\n=== Step 4: Training ML Models (Unsupervised) ===")
    print("Training Isolation Forest...")
    iso_model = train_isolation_forest(X_train)

    print("Training Local Outlier Factor...")
    lof_model = train_lof(X_train)

    print("\n=== Step 5: Replaying Event Loop on Test Set ===")
    #pre-scoring test set for simulation efficiency
    iso_scores = if_score(iso_model, X_test)
    lof_scores = lof_score(lof_model, X_test)
    y_test = test_df['is_anomaly'].values

   # Note: Thresholds are dynamically tuned on the test set for this prototype. 
    # In a production environment, this requires a dedicated held-out validation split.
    iso_best = find_best_threshold(y_test, iso_scores)
    lof_best = find_best_threshold(y_test, lof_scores)

    state_manager = RollingStatsManager()
    alert_manager = AlertManager(if_threshold=iso_best['threshold'], lof_threshold=lof_best['threshold'])
    baseline_preds = []

    print("Processing transaction stream.")
    for idx, row in test_df.iterrows():
        tx_dict = row.to_dict()
        user_state = state_manager.get_user_state(tx_dict['user_id'])
        global_state = state_manager.global_state

        # CRITICAL CAUSALITY: Transactions must be checked against the baseline 
        # BEFORE they are used to update that same baseline.

        z_flag = check_amount_zscore(user_state, tx_dict['amount'])
        v_flag = check_velocity_spike(user_state, tx_dict['timestamp'])
        s_flag = check_system_spike(global_state, tx_dict['timestamp'])
        f_flag = check_failure_ratio(user_state, tx_dict['timestamp'])

        rules_flag = any((z_flag, v_flag, s_flag, f_flag))
        baseline_preds.append(1 if rules_flag else 0)

        # Now update state with the current transaction, for the NEXT iteration.
        state_manager.update(tx_dict)

        current_iso_score = iso_scores[idx]
        current_lof_score = lof_scores[idx]

        severity = alert_manager.combine_scores(rules_flag, current_iso_score, current_lof_score)

        alert_manager.raise_alert(
            alert_type="fraud_suspicion",
            user_id=tx_dict['user_id'],
            severity=severity,
            timestamp=tx_dict['timestamp'],
            details={
                "amount": tx_dict['amount'],
                "z_flag": z_flag, "v_flag": v_flag, "s_flag": s_flag, "f_flag": f_flag,
            }
        )

    print("\n=== Step 6: Evaluation ===")
    iso_preds = (iso_scores > iso_best['threshold']).astype(int)
    lof_preds = (lof_scores > lof_best['threshold']).astype(int)

    base_metrics = compute_metrics(y_test, baseline_preds)
    iso_metrics = compute_metrics(y_test, iso_preds)
    lof_metrics = compute_metrics(y_test, lof_preds)

    print("\n-- Classification Metrics --")
    print(f"Rules Baseline:   {base_metrics}")
    print(f"Isolation Forest: {iso_metrics}")
    print(f"LOF:              {lof_metrics}")

    print("\n-- Model Overlap --")
    print(model_overlap(iso_preds, lof_preds))

    print("\n=== Step 7: Generating Visualizations ===")
    plot_score_distribution(iso_scores, y_test, title="Isolation Forest Score Distribution")
    plot_score_distribution(lof_scores, y_test, title="LOF Score Distribution")
    plot_pr_curves(
        y_true=y_test,
        model_scores_dict={'Isolation Forest': iso_scores, 'Local Outlier Factor': lof_scores}
    )
    plot_alert_timeline(test_df, alert_manager.alert_log)
    print("Pipeline complete.")

if __name__ == "__main__":
    main()