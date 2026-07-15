"""Unit tests for macro event feature engineering and leakage guard."""

from datetime import datetime

import pandas as pd

from cwq_pipeline.features.macro_features import compute_macro_features


def test_compute_macro_features():
    """Test joining macro events and trades to compute proximity and surprise features without lookahead leakage."""
    # We have 3 macro events:
    # Event 1: US CPI YoY at 2026-01-01 13:30 UTC, surprise = 0.5
    # Event 2: US FOMC Rate at 2026-01-01 19:00 UTC, surprise = -0.25
    # Event 3: US NFP at 2026-01-02 13:30 UTC, surprise = 1.2
    macro_data = [
        {
            "event_id": "cpi_1",
            "event_name": "US CPI YoY",
            "category": "CPI",
            "event_time_utc": datetime(2026, 1, 1, 13, 30, 0),
            "event_time_est": datetime(2026, 1, 1, 8, 30, 0),
            "actual": 3.1,
            "forecast": 2.6,
            "previous": 3.0,
            "surprise": 0.5,
            "surprise_z": 0.5,
        },
        {
            "event_id": "fomc_1",
            "event_name": "US FOMC Rate",
            "category": "FOMC",
            "event_time_utc": datetime(2026, 1, 1, 19, 0, 0),
            "event_time_est": datetime(2026, 1, 1, 14, 0, 0),
            "actual": 5.25,
            "forecast": 5.5,
            "previous": 5.25,
            "surprise": -0.25,
            "surprise_z": -1.0,
        },
    ]
    macro_df = pd.DataFrame(macro_data)

    # We place trades at different timestamps:
    # Trade 1: 2026-01-01 12:00 UTC (before any macro event)
    # Trade 2: 2026-01-01 13:40 UTC (10 mins after CPI) -> in blackout window
    # Trade 3: 2026-01-01 18:50 UTC (10 mins before FOMC) -> in blackout window, surprise should be CPI surprise (0.5), NOT FOMC surprise (-1.0)
    # Trade 4: 2026-01-05 12:00 UTC (long after any event) -> stale
    trades_data = [
        {
            "timestamp": datetime(2026, 1, 1, 12, 0, 0),
            "symbol": "NIFTY_50",
            "quantity": 10.0,
            "price": 22000.0,
            "pnl": 100.0,
            "account_id": "acct_1",
            "simulation_id": "sim_1",
        },
        {
            "timestamp": datetime(2026, 1, 1, 13, 40, 0),
            "symbol": "NIFTY_50",
            "quantity": 10.0,
            "price": 22000.0,
            "pnl": 100.0,
            "account_id": "acct_1",
            "simulation_id": "sim_1",
        },
        {
            "timestamp": datetime(2026, 1, 1, 18, 50, 0),
            "symbol": "NIFTY_50",
            "quantity": 10.0,
            "price": 22000.0,
            "pnl": 100.0,
            "account_id": "acct_1",
            "simulation_id": "sim_1",
        },
        {
            "timestamp": datetime(2026, 1, 5, 12, 0, 0),
            "symbol": "NIFTY_50",
            "quantity": 10.0,
            "price": 22000.0,
            "pnl": 100.0,
            "account_id": "acct_1",
            "simulation_id": "sim_1",
        },
    ]
    trades_df = pd.DataFrame(trades_data)

    res = compute_macro_features(
        trades_df=trades_df,
        macro_df=macro_df,
        blackout_window_minutes=15,
        max_macro_proximity_minutes=1440,  # 24 hours
        merge_asof_tolerance_days=10,
    )

    # 1. Trade 1 check:
    # No past event, next event is CPI (at 13:30, i.e., 90 minutes away)
    assert res.iloc[0]["minutes_since_last_macro_event"] == 999999.0
    assert res.iloc[0]["minutes_to_next_macro_event"] == 90.0
    assert res.iloc[0]["last_event_surprise_z"] == 0.0
    assert res.iloc[0]["in_event_blackout_window"] == 0
    assert res.iloc[0]["macro_data_stale"] == 1

    # 2. Trade 2 check:
    # Past event: CPI (at 13:30, i.e., 10 minutes ago)
    # Next event: FOMC (at 19:00, i.e., 320 minutes away)
    assert res.iloc[1]["minutes_since_last_macro_event"] == 10.0
    assert res.iloc[1]["minutes_to_next_macro_event"] == 320.0
    assert res.iloc[1]["last_event_surprise_z"] == 0.5
    assert res.iloc[1]["in_event_blackout_window"] == 1
    assert res.iloc[1]["macro_data_stale"] == 0

    # 3. Trade 3 check (Leakage Guard Check!):
    # Past event: CPI (at 13:30, i.e., 320 minutes ago)
    # Next event: FOMC (at 19:00, i.e., 10 minutes away)
    # MUST NOT leak FOMC surprise! Last surprise must be CPI surprise (0.5).
    assert res.iloc[2]["minutes_since_last_macro_event"] == 320.0
    assert res.iloc[2]["minutes_to_next_macro_event"] == 10.0
    assert res.iloc[2]["last_event_surprise_z"] == 0.5  # Crucial Leakage Test
    assert res.iloc[2]["in_event_blackout_window"] == 1
    assert res.iloc[2]["macro_data_stale"] == 0

    # 4. Trade 4 check (Staleness Check!):
    # Past event was FOMC on Jan 1, current is Jan 5 (4 days ago > 1 day proximity limit)
    assert res.iloc[3]["minutes_since_last_macro_event"] > 1440
    assert res.iloc[3]["macro_data_stale"] == 1
