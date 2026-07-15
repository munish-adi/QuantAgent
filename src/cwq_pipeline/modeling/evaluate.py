"""Evaluates out-of-sample predictions on test folds and logs performance metrics."""

import logging
import os
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from cwq_pipeline.modeling.train import preprocess_features

logger = logging.getLogger("evaluate")


def evaluate_test_fold(
    test_df: pd.DataFrame,
    fold_idx: int,
    feature_cols: List[str],
    models_dir: str = "reports/models",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Perform OOS inference and calculate metrics for a single fold.

    Args:
        test_df: Out-of-sample test DataFrame.
        fold_idx: Integer fold index.
        feature_cols: Feature columns used for training.
        models_dir: Directory where models are saved.

    Returns:
        Tuple of:
          - DataFrame containing test records with predictions appended.
          - Dict containing fold summary performance and hourly stats.
    """
    logger.info(f"Evaluating fold {fold_idx} on {len(test_df)} test rows...")

    # Load models
    reg_path = os.path.join(models_dir, f"fold_{fold_idx}_regression.joblib")
    clf_path = os.path.join(models_dir, f"fold_{fold_idx}_classification.joblib")

    if not os.path.exists(reg_path) or not os.path.exists(clf_path):
        raise FileNotFoundError(
            f"Trained models not found for fold {fold_idx}. Expected paths: {reg_path}, {clf_path}"
        )

    reg_model = joblib.load(reg_path)
    clf_model = joblib.load(clf_path)

    # Preprocess and predict
    X_test = preprocess_features(test_df, feature_cols)
    y_true_reg = test_df["pnl"].values
    y_true_clf = (y_true_reg > 0).astype(int)

    pred_pnl = reg_model.predict(X_test)
    pred_win_rate = clf_model.predict_proba(X_test)[:, 1]

    # Create output dataframe
    test_df_preds = test_df.copy()
    test_df_preds["pred_pnl"] = pred_pnl
    test_df_preds["pred_win_rate"] = pred_win_rate
    test_df_preds["fold_idx"] = fold_idx

    # Calculate standard metrics
    rmse = float(np.sqrt(mean_squared_error(y_true_reg, pred_pnl)))
    mae = float(mean_absolute_error(y_true_reg, pred_pnl))
    r2 = float(r2_score(y_true_reg, pred_pnl))

    if len(np.unique(y_true_clf)) > 1:
        auc = float(roc_auc_score(y_true_clf, pred_win_rate))
    else:
        auc = 0.5

    # Reconstruct model recommendations within the test fold to count chosen trades
    cell_grps = test_df_preds.groupby(["hour_of_day", "weekday", "symbol", "simulation_id"])
    mean_preds = cell_grps["pred_pnl"].mean().reset_index()
    if not mean_preds.empty:
        best_idx = mean_preds.groupby(["hour_of_day", "weekday", "symbol"])["pred_pnl"].idxmax()
        best_recs = mean_preds.loc[best_idx][["hour_of_day", "weekday", "symbol", "simulation_id"]]
        best_recs.rename(columns={"simulation_id": "rec_sim_id"}, inplace=True)

        test_merged = pd.merge(test_df_preds, best_recs, on=["hour_of_day", "weekday", "symbol"], how="left")
        model_trades = test_merged[test_merged["simulation_id"] == test_merged["rec_sim_id"]]

        num_days = len(pd.to_datetime(test_df["timestamp"]).dt.date.unique())
        num_symbols = len(test_df["symbol"].unique())
        if num_days > 0 and num_symbols > 0:
            trades_per_symbol_per_day = len(model_trades) / (num_symbols * num_days)
        else:
            trades_per_symbol_per_day = 0.0
    else:
        trades_per_symbol_per_day = 0.0

    fold_metrics = {
        "fold_idx": fold_idx,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "auc": auc,
        "test_trades": len(test_df),
        "trades_per_symbol_per_day": trades_per_symbol_per_day,
    }

    # Aggregate predicted vs. actual P&L per hour slot
    # NSE hours of day are normally 9, 10, 11, 12, 13, 14, 15
    for hr in range(9, 16):
        hour_mask = test_df_preds["hour_of_day"] == hr
        if hour_mask.any():
            avg_act = float(test_df_preds.loc[hour_mask, "pnl"].mean())
            avg_pred = float(test_df_preds.loc[hour_mask, "pred_pnl"].mean())
        else:
            avg_act = 0.0
            avg_pred = 0.0
        fold_metrics[f"act_pnl_hour_{hr}"] = avg_act
        fold_metrics[f"pred_pnl_hour_{hr}"] = avg_pred

    logger.info(
        f"Fold {fold_idx} OOS Evaluation: RMSE={rmse:.4f}, MAE={mae:.4f}, AUC={auc:.4f}"
    )

    return test_df_preds, fold_metrics


def save_fold_metrics(metrics_list: List[Dict[str, Any]], output_path: str) -> None:
    """Save the aggregated fold performance metrics list to a CSV file.

    Args:
        metrics_list: List of fold metrics dictionaries.
        output_path: Path to the output CSV file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.DataFrame(metrics_list)
    df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(df)} fold metrics rows to {output_path}")
