"""Unit tests for performance metrics calculations."""

import pandas as pd
import pytest

from cwq_pipeline.reporting.metrics import (
    calculate_hit_rate,
    calculate_portfolio_metrics,
)


def test_calculate_portfolio_metrics():
    """Verify that portfolio metrics (returns, Sharpe, Max Drawdown) are computed correctly."""
    # Let's create 10 days of returns
    # Total initial capital: 100,000
    # Day 1: +1,000 P&L
    # Day 2: -500 P&L
    # Day 3: +2,000 P&L
    # Day 4: -1,000 P&L
    # Day 5 to 10: +500 P&L each
    pnl_values = [
        1000.0,
        -500.0,
        2000.0,
        -1000.0,
        500.0,
        500.0,
        500.0,
        500.0,
        500.0,
        500.0,
    ]

    dates = [pd.to_datetime(f"2026-01-{i + 1:02d}").date() for i in range(10)]

    equity = 100000.0
    equity_values = []
    for pnl in pnl_values:
        equity += pnl
        equity_values.append(equity)

    df = pd.DataFrame(
        {"date": dates, "model_pnl": pnl_values, "model_equity": equity_values}
    )

    metrics = calculate_portfolio_metrics(df, initial_capital=100000.0, prefix="model")

    # Verification
    assert metrics["total_return"] == pytest.approx(4500.0 / 100000.0)
    assert metrics["sharpe"] > 0.0
    assert metrics["sortino"] > 0.0

    # Max drawdown check
    # Peak was after Day 3 (102,500), Day 4 fell to 101,500
    # Drawdown = (101,500 - 102,500) / 102,500 = -1000 / 102,500 = -0.009756
    assert metrics["max_dd"] == pytest.approx(-1000.0 / 102500.0)
    assert metrics["calmar"] > 0.0


def test_calculate_hit_rate():
    """Verify that hit rate computes wins / total ratio."""
    df = pd.DataFrame({"pnl": [10.0, -5.0, 15.0, 0.0, 2.0]})
    # Wins are: 10.0, 15.0, 2.0 (3 wins out of 5 trades)
    assert calculate_hit_rate(df) == 0.6
