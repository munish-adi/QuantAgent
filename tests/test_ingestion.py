"""Unit tests for ingestion modules and database layer."""

import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from cwq_pipeline.database.db_manager import DBManager
from cwq_pipeline.ingestion.apify_macro_scraper import get_macro_events
from cwq_pipeline.ingestion.mock_macro_source import generate_mock_macro_events
from cwq_pipeline.ingestion.trade_log_loader import (
    generate_synthetic_trades,
    load_trade_logs,
)


@pytest.fixture
def temp_db_url(tmp_path) -> str:
    """Fixture providing a temporary SQLite database URL."""
    db_file = tmp_path / "test_pipeline.sqlite"
    return f"sqlite:///{db_file}"


def test_db_manager_lifecycle(temp_db_url):
    """Test initializing DB, saving records, and fetching tables."""
    db = DBManager(temp_db_url)
    db.init_db()

    # 1. Test saving empty df does not raise
    db.save_dataframe(pd.DataFrame(), "trades")

    # 2. Test saving and loading macro events
    now_utc = datetime.now(ZoneInfo("UTC")).replace(tzinfo=None)
    macro_df = pd.DataFrame(
        [
            {
                "event_id": "test_cpi_1",
                "event_name": "US CPI YoY",
                "category": "CPI",
                "event_time_utc": now_utc,
                "event_time_est": now_utc - timedelta(hours=5),
                "actual": 3.1,
                "forecast": 3.0,
                "previous": 3.2,
                "surprise": 0.1,
                "surprise_z": 0.5,
            }
        ]
    )

    db.save_dataframe(macro_df, "macro_events")
    loaded_macro = db.get_macro_events_df()
    assert len(loaded_macro) == 1
    assert loaded_macro.iloc[0]["event_id"] == "test_cpi_1"
    assert loaded_macro.iloc[0]["category"] == "CPI"
    assert abs((loaded_macro.iloc[0]["event_time_utc"] - now_utc).total_seconds()) < 1.0

    # 3. Test saving and loading trades
    trade_df = pd.DataFrame(
        [
            {
                "timestamp": now_utc,
                "account_id": "acct_nifty_50_001",
                "symbol": "NIFTY_50",
                "direction": "BUY",
                "quantity": 10.0,
                "price": 22000.0,
                "pnl": -12.5,
                "simulation_id": "sim_ma10_sl0.5_sz1",
            }
        ]
    )

    db.save_dataframe(trade_df, "trades")
    loaded_trades = db.get_trades_df()
    assert len(loaded_trades) == 1
    assert loaded_trades.iloc[0]["account_id"] == "acct_nifty_50_001"
    assert loaded_trades.iloc[0]["symbol"] == "NIFTY_50"

    # 4. Clear tables test
    db.clear_tables()
    assert len(db.get_trades_df()) == 0
    assert len(db.get_macro_events_df()) == 0


def test_mock_macro_generator():
    """Test generating mock macroeconomic calendar events."""
    end = datetime.now()
    start = end - timedelta(days=90)
    df = generate_mock_macro_events(start, end, seed=42)

    assert not df.empty
    expected_cols = [
        "event_id",
        "event_name",
        "category",
        "event_time_utc",
        "event_time_est",
        "actual",
        "forecast",
        "previous",
        "surprise",
        "surprise_z",
    ]
    for col in expected_cols:
        assert col in df.columns

    # Verify time order
    assert (df["event_time_utc"].diff().dropna() >= timedelta(0)).all()


def test_apify_scraper_fallback():
    """Test apify calendar fetch fallback is triggered when APIFY_TOKEN is missing."""
    if "APIFY_TOKEN" in os.environ:
        del os.environ["APIFY_TOKEN"]

    end = datetime.now()
    start = end - timedelta(days=30)
    # This should automatically warn and fall back to generating mock events
    df = get_macro_events(start, end)
    assert not df.empty
    assert "event_id" in df.columns


def test_trade_log_loader_generation():
    """Test generating and loading synthetic trades."""
    end = datetime.now()
    start = end - timedelta(days=15)
    symbols = ["RELIANCE", "TCS"]

    # Generate synthetic trades directly
    df = generate_synthetic_trades(
        symbols=symbols,
        accounts_per_symbol=2,
        start_date=start,
        end_date=end,
        seed=42,
    )

    assert not df.empty
    # Columns checking
    req_cols = [
        "timestamp",
        "account_id",
        "symbol",
        "direction",
        "quantity",
        "price",
        "pnl",
        "simulation_id",
    ]
    for col in req_cols:
        assert col in df.columns

    # Accounts limit checking
    accounts = df["account_id"].unique()
    assert len(accounts) == 4  # 2 accounts * 2 symbols
    for acct in accounts:
        assert "_".join(acct.split("_")[1:-1]).upper() in symbols

    # Check timestamps are naive (tz is None)
    assert df["timestamp"].dt.tz is None

    # Load trades through loader function (sample mode)
    loaded_df = load_trade_logs(
        data_source="sample",
        symbols=symbols,
        accounts_per_symbol=2,
        start_date=start,
        end_date=end,
        seed=42,
    )
    assert len(loaded_df) == len(df)
