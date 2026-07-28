"""
End-to-end Orchestrator.
Simulates a real-time transaction processing pipeline by replaying a dataset 
chronologically. It maintains streaming state, scores transactions against both 
a rules-based baseline and unsupervised ML models, and triggers severity-based alerts.
"""

import os

import pandas as pd

# Alerting & Evaluation
from alerting.alert_manager import AlertManager

# Data Loaders & Generator
from data.generator import generate_dataset
from data.loader import load_dataset as load_paysim_dataset
from data.loader_bank_api import load_bank_api_csv
from evaluation.metrics import (
    compare_to_baseline,
    compute_metrics,
    find_best_threshold,
    model_overlap,
)
from evaluation.plots import (
    plot_agreement_matrix,
    plot_alert_timeline,
    plot_pr_curves,
    plot_score_distribution,
)

# Feature Engineering
from features.preprocessing import (
    add_rolling_velocity_features,
    encode_categoricals,
    engineer_features,
    scale_features,
    time_based_split,
)
from features.rolling_stats import RollingStatsManager
from models.isolation_forest_model import score_transactions as if_score
from models.isolation_forest_model import train_isolation_forest
from models.lof_model import score_transactions as lof_score
from models.lof_model import train_lof

# Models
from models.rules_baseline import (
    check_amount_zscore,
    check_failure_ratio,
    check_system_spike,
    check_velocity_spike,
)


def main(dataset_type: str = "synthetic"):
    """basic pipleline: load data or generate if doesnt exist.
    after loading feature engineering- (get the user patterns) then 
    split the data into train and test sets 
     train the models then test then evaluate i.e plots raise alert if needed """
    print(f"=== Step 1: Loading Data (Source: {dataset_type.upper()}) ===")
    
    if dataset_type == "paysim":
        paysim_path = "data/raw/paysim.csv"
        if not os.path.exists(paysim_path):
            raise FileNotFoundError(f"PaySim file not found at '{paysim_path}'. Place paysim.csv in data/raw/")
        df = load_paysim_dataset(paysim_path)

    elif dataset_type == "bank_api":
        # For raw Bank API CSVs containing pan_mobile, transaction_amount, target, etc.
        data_path = "data/raw/bank_api_sample_TESTONLY.csv"
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Bank API sample file not found at '{data_path}'.")
        df = load_bank_api_csv(data_path, timestamp_col="timestamp")

    else:
        # Default: Synthetic Generated Dataset (already formatted in core schema)
        data_path = "data/dummy_transactions.csv"
        if not os.path.exists(data_path):
            print("Synthetic dataset not found. Generating dummy transactions...")
            generate_dataset(data_path)
        
        df = pd.read_csv(data_path, parse_dates=["timestamp"])

    print(f"Loaded {len(df)} transactions.")

    print("\n=== Step 2 & 3: Feature Engineering & Splitting ===")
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
    iso_scores = if_score(iso_model, X_test)
    lof_scores = lof_score(lof_model, X_test)
    y_test = test_df['is_anomaly'].values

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

        # Evaluate rules BEFORE state updates to preserve causality
        z_flag = check_amount_zscore(user_state, tx_dict['amount'])
        v_flag = check_velocity_spike(user_state, tx_dict['timestamp'])
        s_flag = check_system_spike(global_state, tx_dict['timestamp'])
        f_flag = check_failure_ratio(user_state, tx_dict['timestamp'])

        rules_flag = any((z_flag, v_flag, s_flag, f_flag))
        baseline_preds.append(1 if rules_flag else 0)

        # Update user state with the current transaction for future lookups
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

    overlap_stats = model_overlap(iso_preds, lof_preds)
    print("\n-- Model Overlap Matrix --")
    print(overlap_stats)

    print("\n=== Step 7: Generating Visualizations ===")
    # 1. Isolation Forest Distribution
    plot_score_distribution(
        scores=iso_scores, 
        is_anomaly=y_test, 
        title="Isolation Forest Anomaly Score Distribution",
        filename="iso_forest_score_distribution.png"  # Explicit filename
    )
    
    # 2. LOF Distribution
    plot_score_distribution(
        scores=lof_scores, 
        is_anomaly=y_test, 
        title="Local Outlier Factor Anomaly Score Distribution",
        filename="lof_score_distribution.png"         # Explicit filename
    )

    # 3. Precision-Recall Curves Comparison
    plot_pr_curves(
        y_true=y_test,
        model_scores_dict={
            'Isolation Forest': iso_scores, 
            'Local Outlier Factor': lof_scores
        },
        filename="pr_curves.png"
    )

    # 4. Model Agreement Matrix Heatmap
    plot_agreement_matrix(
        overlap_dict=overlap_stats,
        filename="model_agreement_matrix.png"
    )

    # 5. Alert Performance Timeline
    plot_alert_timeline(
        df=test_df, 
        alert_log=alert_manager.alert_log,
        filename="alert_timeline.png"
    )

    print("\nPipeline execution complete! All 5 plots saved in 'eval_plots/'.")

if __name__ == "__main__":
    # Options: "synthetic", "paysim", or "bank_api"
    main(dataset_type="synthetic")