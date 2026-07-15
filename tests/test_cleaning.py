"""Unit tests for trade cleaning and deduplication logic."""

from datetime import datetime, timedelta

import pandas as pd

from cwq_pipeline.features.cleaning import clean_trades, deduplicate_trades


def test_deduplicate_trades_conservation():
    """Test that 500ms sliding deduplication conserves total quantity and P&L, and aggregates correctly."""
    base_time = datetime(2026, 1, 1, 10, 0, 0)

    # 4 trades for same account, symbol, and simulation
    # Trade 1: base_time
    # Trade 2: base_time + 300ms (merge with 1)
    # Trade 3: base_time + 499ms (merge with 1, total diff 499ms <= 500ms)
    # Trade 4: base_time + 600ms (outside 500ms window from first start, starts new group)
    trades_data = [
        {
            "timestamp": base_time,
            "account_id": "acct_1",
            "symbol": "NIFTY_50",
            "direction": "BUY",
            "quantity": 10.0,
            "price": 22000.0,
            "pnl": 100.0,
            "simulation_id": "sim_1",
        },
        {
            "timestamp": base_time + timedelta(milliseconds=300),
            "account_id": "acct_1",
            "symbol": "NIFTY_50",
            "direction": "BUY",
            "quantity": 20.0,
            "price": 22010.0,
            "pnl": 200.0,
            "simulation_id": "sim_1",
        },
        {
            "timestamp": base_time + timedelta(milliseconds=499),
            "account_id": "acct_1",
            "symbol": "NIFTY_50",
            "direction": "BUY",
            "quantity": 30.0,
            "price": 22020.0,
            "pnl": 300.0,
            "simulation_id": "sim_1",
        },
        {
            "timestamp": base_time + timedelta(milliseconds=600),
            "account_id": "acct_1",
            "symbol": "NIFTY_50",
            "direction": "BUY",
            "quantity": 40.0,
            "price": 22050.0,
            "pnl": 400.0,
            "simulation_id": "sim_1",
        },
    ]

    df = pd.DataFrame(trades_data)
    df_dedup = deduplicate_trades(df, window_ms=500)

    # We expect exactly 2 trades after deduplication:
    # Group 1: Trades 1, 2, 3 (timestamp = base_time, quantity = 60, pnl = 600)
    # Group 2: Trade 4 (timestamp = base_time + 600ms, quantity = 40, pnl = 400)
    assert len(df_dedup) == 2

    # Verification of quantities
    assert df_dedup.loc[0, "quantity"] == 60.0
    assert df_dedup.loc[1, "quantity"] == 40.0

    # Verification of P&L
    assert df_dedup.loc[0, "pnl"] == 600.0
    assert df_dedup.loc[1, "pnl"] == 400.0

    # Verification of timestamps
    assert df_dedup.loc[0, "timestamp"] == base_time
    assert df_dedup.loc[1, "timestamp"] == base_time + timedelta(milliseconds=600)

    # Verification of VWAP
    # Expected VWAP for group 1 = (10*22000 + 20*22010 + 30*22020) / 60
    # = (220000 + 440200 + 660600) / 60 = 1320800 / 60 = 22013.3333
    expected_vwap = (10 * 22000.0 + 20 * 22010.0 + 30 * 22020.0) / 60.0
    assert abs(df_dedup.loc[0, "price"] - expected_vwap) < 1e-4
    assert df_dedup.loc[1, "price"] == 22050.0

    # Conservation of total quantity & P&L checks (asserted inside deduplicate_trades)
    assert df_dedup["quantity"].sum() == df["quantity"].sum()
    assert df_dedup["pnl"].sum() == df["pnl"].sum()


def test_clean_trades_filtering():
    """Test cleaning trades applies account allow-list and time parsing correctly."""
    base_time = datetime(2026, 1, 1, 10, 0, 0)
    trades_data = [
        {
            "timestamp": base_time,
            "account_id": "acct_1",
            "symbol": "NIFTY_50",
            "direction": "BUY",
            "quantity": 10.0,
            "price": 22000.0,
            "pnl": 100.0,
            "simulation_id": "sim_1",
        },
        {
            "timestamp": base_time,
            "account_id": "acct_2",  # Should be filtered out
            "symbol": "NIFTY_50",
            "direction": "BUY",
            "quantity": 20.0,
            "price": 22010.0,
            "pnl": 200.0,
            "simulation_id": "sim_1",
        },
    ]

    df = pd.DataFrame(trades_data)
    df_clean = clean_trades(df, account_allow_list=["acct_1"])

    assert len(df_clean) == 1
    assert df_clean.iloc[0]["account_id"] == "acct_1"
