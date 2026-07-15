"""Trains quantitative machine learning models (XGBoost/LightGBM) using walk-forward validation."""

import logging
import os
from typing import Any, Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error, roc_auc_score

logger = logging.getLogger("train")


def preprocess_features(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """Ensure categorical columns have 'category' dtype for LightGBM/XGBoost.

    Args:
        df: Input features DataFrame.
        feature_cols: List of column names to keep.

    Returns:
        DataFrame with category types casted.
    """
    df_out = df[feature_cols].copy()

    # Cast known categorical features
    cat_cols = ["symbol", "simulation_id", "session"]
    for col in cat_cols:
        if col in df_out.columns:
            df_out[col] = df_out[col].astype("category")

    return df_out


def train_fold_models(
    train_df: pd.DataFrame,
    fold_idx: int,
    feature_cols: List[str],
    seed: int = 42,
    models_dir: str = "reports/models",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train regression (P&L) and classification (is_win) models on a single fold.

    Performs a nested temporal validation split (80% train, 20% validation) to
    compare XGBoost vs LightGBM and selects the model with the best validation performance.

    Args:
        train_df: Chronological training DataFrame.
        fold_idx: Integer fold index.
        feature_cols: Feature columns for training.
        seed: Random seed.
        models_dir: Directory where models will be saved.

    Returns:
        Tuple of (regression_winner, classification_winner) info dicts.
    """
    os.makedirs(models_dir, exist_ok=True)
    logger.info(f"Training fold {fold_idx} on {len(train_df)} rows...")

    # Prepare features and targets
    X = preprocess_features(train_df, feature_cols)
    y_reg = train_df["pnl"]
    y_clf = (train_df["pnl"] > 0).astype(int)

    # Chronological validation split (last 20% of train set)
    split_idx = int(len(train_df) * 0.8)
    X_tr, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
    y_tr_reg, y_val_reg = y_reg.iloc[:split_idx], y_reg.iloc[split_idx:]
    y_tr_clf, y_val_clf = y_clf.iloc[:split_idx], y_clf.iloc[split_idx:]

    # ================= REGRESSION (Expected P&L) =================
    # 1. XGBoost Regression
    xgb_reg = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.05,
        random_state=seed,
        enable_categorical=True,
    )
    xgb_reg.fit(X_tr, y_tr_reg)
    xgb_reg_pred = xgb_reg.predict(X_val)
    xgb_reg_mse = mean_squared_error(y_val_reg, xgb_reg_pred)

    # 2. LightGBM Regression
    lgb_reg = lgb.LGBMRegressor(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.05,
        random_state=seed,
        verbosity=-1,
    )
    lgb_reg.fit(X_tr, y_tr_reg)
    lgb_reg_pred = lgb_reg.predict(X_val)
    lgb_reg_mse = mean_squared_error(y_val_reg, lgb_reg_pred)

    # Choose winner (lower MSE)
    if xgb_reg_mse <= lgb_reg_mse:
        reg_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.05,
            random_state=seed,
            enable_categorical=True,
        )
        reg_model.fit(X, y_reg)
        reg_winner_type = "xgboost"
        reg_winner_score = xgb_reg_mse
    else:
        reg_model = lgb.LGBMRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.05,
            random_state=seed,
            verbosity=-1,
        )
        reg_model.fit(X, y_reg)
        reg_winner_type = "lightgbm"
        reg_winner_score = lgb_reg_mse

    # ================= CLASSIFICATION (Win Rate) =================
    # 1. XGBoost Classification
    xgb_clf = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.05,
        random_state=seed,
        enable_categorical=True,
        eval_metric="logloss",
    )
    xgb_clf.fit(X_tr, y_tr_clf)

    # Handle single-class edge case in validation set
    if len(np.unique(y_val_clf)) > 1:
        xgb_clf_pred = xgb_clf.predict_proba(X_val)[:, 1]
        xgb_clf_auc = roc_auc_score(y_val_clf, xgb_clf_pred)
    else:
        xgb_clf_auc = 0.5  # default/dummy score

    # 2. LightGBM Classification
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.05,
        random_state=seed,
        verbosity=-1,
    )
    lgb_clf.fit(X_tr, y_tr_clf)

    if len(np.unique(y_val_clf)) > 1:
        lgb_clf_pred = lgb_clf.predict_proba(X_val)[:, 1]
        lgb_clf_auc = roc_auc_score(y_val_clf, lgb_clf_pred)
    else:
        lgb_clf_auc = 0.5

    # Choose winner (higher ROC-AUC)
    if xgb_clf_auc >= lgb_clf_auc:
        clf_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.05,
            random_state=seed,
            enable_categorical=True,
            eval_metric="logloss",
        )
        clf_model.fit(X, y_clf)
        clf_winner_type = "xgboost"
        clf_winner_score = xgb_clf_auc
    else:
        clf_model = lgb.LGBMClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.05,
            random_state=seed,
            verbosity=-1,
        )
        clf_model.fit(X, y_clf)
        clf_winner_type = "lightgbm"
        clf_winner_score = lgb_clf_auc

    # Save models
    reg_path = os.path.join(models_dir, f"fold_{fold_idx}_regression.joblib")
    clf_path = os.path.join(models_dir, f"fold_{fold_idx}_classification.joblib")
    joblib.dump(reg_model, reg_path)
    joblib.dump(clf_model, clf_path)

    logger.info(
        f"Fold {fold_idx} Regression Winner: {reg_winner_type} (Val MSE={reg_winner_score:.4f})"
    )
    logger.info(
        f"Fold {fold_idx} Classification Winner: {clf_winner_type} (Val AUC={clf_winner_score:.4f})"
    )

    reg_info = {
        "type": reg_winner_type,
        "score": float(reg_winner_score),
        "path": reg_path,
    }
    clf_info = {
        "type": clf_winner_type,
        "score": float(clf_winner_score),
        "path": clf_path,
    }

    return reg_info, clf_info
