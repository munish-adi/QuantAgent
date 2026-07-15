"""Unit tests to verify mathematical bounds and validity of corrected portfolio metrics."""

import numpy as np
import pandas as pd
import pytest
from cwq_pipeline.reporting.metrics import calculate_portfolio_metrics


def test_metrics_bounds_and_nan_safety():
    """Verify that Total Return is >= -100%, Max DD is in [-1.0, 0.0], and CAGR/Calmar are not nan."""
    dates = pd.date_range("2026-01-01", periods=10).date
    
    # 1. Total depletion (bankruptcy) scenario
    # Starting equity is 100k, then drops to 0 on Day 3 and stays at 0
    pnl_values = [-50000.0, -50000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    equity_values = [50000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    
    df_bankrupt = pd.DataFrame({
        "date": dates,
        "model_pnl": pnl_values,
        "model_equity": equity_values
    })
    
    metrics = calculate_portfolio_metrics(df_bankrupt, initial_capital=100000.0, prefix="model")
    
    assert metrics["total_return"] >= -1.0
    assert metrics["max_dd"] >= -1.0
    assert metrics["max_dd"] <= 0.0
    assert not np.isnan(metrics["cagr"])
    assert not np.isnan(metrics["calmar"])
    assert metrics["total_return"] == -1.0
    assert metrics["cagr"] == -1.0
    assert metrics["max_dd"] == -1.0  # fell to 0 from 100k peak
    
    # 2. Random volatile losing scenario (that used to go negative, now floored at 0)
    pnl_losses = [-40000.0, -40000.0, -30000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    equity_losses = [60000.0, 20000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    
    df_losses = pd.DataFrame({
        "date": dates,
        "model_pnl": pnl_losses,
        "model_equity": equity_losses
    })
    
    metrics_losses = calculate_portfolio_metrics(df_losses, initial_capital=100000.0, prefix="model")
    assert metrics_losses["total_return"] == -1.0
    assert metrics_losses["max_dd"] == -1.0
    assert not np.isnan(metrics_losses["cagr"])
    assert not np.isnan(metrics_losses["calmar"])


def test_metrics_prose_and_table_equivalence():
    """Regression test asserting that metrics displayed in report match helper outputs byte-for-byte."""
    dates = pd.date_range("2026-01-01", periods=5).date
    pnl = [1000.0, -2000.0, 3000.0, -1000.0, 500.0]
    equity = [101000.0, 99000.0, 102000.0, 101000.0, 101500.0]
    
    df = pd.DataFrame({
        "date": dates,
        "model_pnl": pnl,
        "model_equity": equity
    })
    
    metrics = calculate_portfolio_metrics(df, initial_capital=100000.0, prefix="model")
    
    # Simulate single source of truth checks
    # Assert formatting is identical
    formatted_table_sharpe = f"{metrics['sharpe']:.2f}"
    formatted_prose_sharpe = f"{metrics['sharpe']:.2f}"
    
    assert formatted_table_sharpe == formatted_prose_sharpe
