"""Unit tests for NSE regular trading session hours validation."""

from datetime import datetime

import pandas as pd
import pytest

from cwq_pipeline.features.time_features import validate_nse_session_hours


def test_validate_nse_session_hours_success():
    """Test that trades within 09:15 - 15:30 IST on weekdays pass validation."""
    # 09:15 IST on Monday 2026-01-05 is 03:45 UTC
    t1 = datetime(2026, 1, 5, 3, 45, 0)
    # 15:30 IST on Monday 2026-01-05 is 10:00 UTC
    t2 = datetime(2026, 1, 5, 10, 0, 0)
    # 12:00 IST on Monday 2026-01-05 is 06:30 UTC
    t3 = datetime(2026, 1, 5, 6, 30, 0)

    trades_data = [
        {
            "timestamp": t1,
            "account_id": "acct_1",
            "symbol": "NIFTY_50",
            "direction": "BUY",
            "quantity": 10.0,
            "price": 22000.0,
            "pnl": 100.0,
            "simulation_id": "sim_1",
        },
        {
            "timestamp": t2,
            "account_id": "acct_1",
            "symbol": "NIFTY_50",
            "direction": "BUY",
            "quantity": 20.0,
            "price": 22000.0,
            "pnl": 100.0,
            "simulation_id": "sim_1",
        },
        {
            "timestamp": t3,
            "account_id": "acct_1",
            "symbol": "NIFTY_50",
            "direction": "BUY",
            "quantity": 30.0,
            "price": 22000.0,
            "pnl": 100.0,
            "simulation_id": "sim_1",
        },
    ]

    df = pd.DataFrame(trades_data)
    # This should not raise any exceptions
    validate_nse_session_hours(df)


def test_validate_nse_session_hours_early_fail():
    """Test that a trade at 09:14:59 IST (03:44:59 UTC) fails validation."""
    t_early = datetime(2026, 1, 5, 3, 44, 59)
    df = pd.DataFrame(
        [
            {
                "timestamp": t_early,
                "account_id": "acct_1",
                "symbol": "NIFTY_50",
                "direction": "BUY",
                "quantity": 10.0,
                "price": 22000.0,
                "pnl": 100.0,
                "simulation_id": "sim_1",
            }
        ]
    )
    with pytest.raises(ValueError, match="outside NSE regular session hours"):
        validate_nse_session_hours(df)


def test_validate_nse_session_hours_late_fail():
    """Test that a trade at 15:30:01 IST (10:00:01 UTC) fails validation."""
    t_late = datetime(2026, 1, 5, 10, 0, 1)
    df = pd.DataFrame(
        [
            {
                "timestamp": t_late,
                "account_id": "acct_1",
                "symbol": "NIFTY_50",
                "direction": "BUY",
                "quantity": 10.0,
                "price": 22000.0,
                "pnl": 100.0,
                "simulation_id": "sim_1",
            }
        ]
    )
    with pytest.raises(ValueError, match="outside NSE regular session hours"):
        validate_nse_session_hours(df)


def test_validate_nse_session_hours_weekend_fail():
    """Test that a trade on Saturday fails validation."""
    # Saturday 2026-01-03 12:00 IST is 06:30 UTC
    t_sat = datetime(2026, 1, 3, 6, 30, 0)
    df = pd.DataFrame(
        [
            {
                "timestamp": t_sat,
                "account_id": "acct_1",
                "symbol": "NIFTY_50",
                "direction": "BUY",
                "quantity": 10.0,
                "price": 22000.0,
                "pnl": 100.0,
                "simulation_id": "sim_1",
            }
        ]
    )
    with pytest.raises(ValueError, match="executed on weekends"):
        validate_nse_session_hours(df)
