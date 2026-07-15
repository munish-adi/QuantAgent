"""Unit tests for training and evaluation modeling code."""

import os
from datetime import datetime, timedelta

import pandas as pd

from cwq_pipeline.modeling.evaluate import evaluate_test_fold, save_fold_metrics
from cwq_pipeline.modeling.train import train_fold_models


def test_train_and_evaluate_workflow(tmp_path):
    """Test full training and evaluation cycle for a mock fold."""
    models_dir = tmp_path / "models"
    metrics_path = tmp_path / "fold_metrics.csv"

    # 1. Create a dummy training dataset (pooled)
    # We must have enough data for 80/20 train/val split (e.g., 50 rows)
    pd.core.common.random_state(42)

    train_data = {
        "timestamp": [datetime(2026, 1, 1) + timedelta(hours=i) for i in range(50)],
        "symbol": ["NIFTY_50"] * 25 + ["RELIANCE"] * 25,
        "simulation_id": ["sim_1"] * 25 + ["sim_2"] * 25,
        "hour_of_day": [10] * 50,
        "weekday": [1] * 50,
        "is_month_end": [0] * 50,
        "session": ["Asia"] * 50,
        "minutes_since_last_macro_event": [30.0] * 50,
        "minutes_to_next_macro_event": [60.0] * 50,
        "last_event_surprise_z": [0.5] * 50,
        "in_event_blackout_window": [0] * 50,
        "macro_data_stale": [0] * 50,
        "pnl": [
            -50.0 + i * 2.0 for i in range(50)
        ],  # mixture of positive and negative P&L
    }
    train_df = pd.DataFrame(train_data)

    # Dummy test dataset
    test_data = {
        "timestamp": [datetime(2026, 1, 3) + timedelta(hours=i) for i in range(10)],
        "symbol": ["NIFTY_50"] * 5 + ["RELIANCE"] * 5,
        "simulation_id": ["sim_1"] * 5 + ["sim_2"] * 5,
        "hour_of_day": [10] * 10,
        "weekday": [3] * 10,
        "is_month_end": [0] * 10,
        "session": ["Asia"] * 10,
        "minutes_since_last_macro_event": [30.0] * 10,
        "minutes_to_next_macro_event": [60.0] * 10,
        "last_event_surprise_z": [0.5] * 10,
        "in_event_blackout_window": [0] * 10,
        "macro_data_stale": [0] * 10,
        "pnl": [-10.0 + i * 2.0 for i in range(10)],
    }
    test_df = pd.DataFrame(test_data)

    feature_cols = [
        "symbol",
        "simulation_id",
        "hour_of_day",
        "weekday",
        "is_month_end",
        "session",
        "minutes_since_last_macro_event",
        "minutes_to_next_macro_event",
        "last_event_surprise_z",
        "in_event_blackout_window",
        "macro_data_stale",
    ]

    # 2. Train models
    reg_info, clf_info = train_fold_models(
        train_df=train_df,
        fold_idx=0,
        feature_cols=feature_cols,
        seed=42,
        models_dir=str(models_dir),
    )

    assert reg_info["type"] in ["xgboost", "lightgbm"]
    assert clf_info["type"] in ["xgboost", "lightgbm"]
    assert os.path.exists(reg_info["path"])
    assert os.path.exists(clf_info["path"])

    # 3. Evaluate models
    test_preds, fold_metrics = evaluate_test_fold(
        test_df=test_df,
        fold_idx=0,
        feature_cols=feature_cols,
        models_dir=str(models_dir),
    )

    assert len(test_preds) == 10
    assert "pred_pnl" in test_preds.columns
    assert "pred_win_rate" in test_preds.columns

    assert fold_metrics["fold_idx"] == 0
    assert "rmse" in fold_metrics
    assert "auc" in fold_metrics
    assert isinstance(fold_metrics["act_pnl_hour_10"], float)
    assert "pred_pnl_hour_10" in fold_metrics

    # 4. Save fold metrics
    save_fold_metrics([fold_metrics], str(metrics_path))
    assert os.path.exists(metrics_path)
    loaded_metrics = pd.read_csv(metrics_path)
    assert len(loaded_metrics) == 1
    assert loaded_metrics.iloc[0]["rmse"] == fold_metrics["rmse"]
