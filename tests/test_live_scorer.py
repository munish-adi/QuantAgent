"""Unit tests for the near-real-time live scoring monitoring engine."""

import os

import joblib
import numpy as np
import pandas as pd
import pytest

from cwq_pipeline.database.db_manager import DBManager
from cwq_pipeline.live.live_scorer import (
    check_nse_market_open,
    fetch_latest_prices,
    find_latest_fold_models,
    run_live_inference_cycle,
)


class MockModel:
    def predict(self, x):
        return np.zeros(len(x))

    def predict_proba(self, x):
        # return 2 columns for binary classification
        return np.ones((len(x), 2)) * 0.5


def test_find_latest_fold_models(tmp_path):
    """Verify that find_latest_fold_models correctly identifies fold indices and ages."""
    models_dir = tmp_path / "models"
    os.makedirs(models_dir, exist_ok=True)

    # 1. Test directory not found
    with pytest.raises(FileNotFoundError):
        find_latest_fold_models(models_dir=str(tmp_path / "missing"))

    # 2. Test empty directory
    with pytest.raises(FileNotFoundError):
        find_latest_fold_models(models_dir=str(models_dir))

    # 3. Create mock model files
    reg_file = models_dir / "fold_5_regression.joblib"
    clf_file = models_dir / "fold_5_classification.joblib"
    reg_file.write_text("dummy reg model content")
    clf_file.write_text("dummy clf model content")

    fold_idx, reg_path, clf_path, age_days = find_latest_fold_models(
        models_dir=str(models_dir)
    )

    assert fold_idx == 5
    assert "fold_5_regression.joblib" in reg_path
    assert "fold_5_classification.joblib" in clf_path
    assert age_days >= 0.0


def test_check_nse_market_open():
    """Verify that check_nse_market_open returns consistent boolean values."""
    is_open, msg = check_nse_market_open()
    # It must return a boolean status and a text message
    assert isinstance(is_open, bool)
    assert isinstance(msg, str)


def test_fetch_latest_prices_mock(monkeypatch):
    """Verify that fetch_latest_prices generates simulated prices in offline/sample mode."""
    monkeypatch.setenv("DATA_SOURCE", "sample")
    symbols = ["NIFTY_50", "RELIANCE"]

    prices = fetch_latest_prices(symbols)
    assert len(prices) == 2
    assert "NIFTY_50" in prices
    assert "RELIANCE" in prices

    timestamp, price = prices["NIFTY_50"]
    assert isinstance(timestamp, pd.Timestamp)
    assert 21000.0 <= price <= 23000.0


def test_run_live_inference_cycle(tmp_path, monkeypatch):
    """Verify end-to-end live scoring cycle database saves."""
    test_db = tmp_path / "test_live.sqlite"
    db = DBManager(f"sqlite:///{test_db}")
    db.init_db()

    # Create dummy models directory inside temp path
    models_dir = tmp_path / "models"
    os.makedirs(models_dir, exist_ok=True)

    dummy_reg = MockModel()
    dummy_clf = MockModel()

    joblib.dump(dummy_reg, models_dir / "fold_21_regression.joblib")
    joblib.dump(dummy_clf, models_dir / "fold_21_classification.joblib")

    # Mock find_latest_fold_models to point to our temp models folder
    monkeypatch.setattr(
        "cwq_pipeline.live.live_scorer.find_latest_fold_models",
        lambda *args, **kwargs: (
            21,
            str(models_dir / "fold_21_regression.joblib"),
            str(models_dir / "fold_21_classification.joblib"),
            0.0,
        ),
    )

    # Force sample source to prevent real yfinance network downloads
    monkeypatch.setenv("DATA_SOURCE", "sample")

    config = {
        "db_url": f"sqlite:///{test_db}",
        "symbols": ["NIFTY_50", "RELIANCE"],
        "blackout_window_minutes": 15,
        "max_macro_proximity_minutes": 1440,
        "merge_asof_tolerance_days": 45,
    }

    # Run live scoring cycle
    run_live_inference_cycle(db, config)

    # Check predictions table in SQLite
    conn = db.engine.connect()
    df = pd.read_sql("SELECT * FROM live_predictions", conn)
    conn.close()

    assert not df.empty
    assert len(df) == 2
    assert set(df["symbol"]) == {"NIFTY_50", "RELIANCE"}
    assert "recommended_sim_id" in df.columns
    assert "predicted_pnl" in df.columns
    assert "confidence" in df.columns
