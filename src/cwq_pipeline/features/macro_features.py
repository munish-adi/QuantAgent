"""Computes macro proximity features and joins macro events with trade logs."""

import logging

import pandas as pd

logger = logging.getLogger("macro_features")


def compute_macro_features(
    trades_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    blackout_window_minutes: int = 15,
    max_macro_proximity_minutes: int = 4320,  # 3 days
    merge_asof_tolerance_days: int = 45,
) -> pd.DataFrame:
    """Join trades and macro events to compute macro-aware features.

    Features created:
      - minutes_since_last_macro_event
      - minutes_to_next_macro_event
      - last_event_surprise_z
      - in_event_blackout_window (boolean)
      - macro_data_stale (boolean)

    Args:
        trades_df: Cleaned trades DataFrame (contains 'timestamp').
        macro_df: Macroeconomic events DataFrame (contains 'event_time_utc').
        blackout_window_minutes: Blackout buffer in minutes around releases.
        max_macro_proximity_minutes: Threshold above which macro data is considered stale.
        merge_asof_tolerance_days: Max window to search for matching macro events.

    Returns:
        DataFrame containing joined records with quantitative macro features.
    """
    if trades_df.empty:
        return trades_df.copy()

    df_trades = trades_df.sort_values(by="timestamp").copy()

    if macro_df.empty:
        logger.warning(
            "Macro events DataFrame is empty. Filling macro features with defaults."
        )
        df_trades["minutes_since_last_macro_event"] = 999999.0
        df_trades["minutes_to_next_macro_event"] = 999999.0
        df_trades["last_event_surprise_z"] = 0.0
        df_trades["in_event_blackout_window"] = 0  # int boolean
        df_trades["macro_data_stale"] = 1  # stale
        return df_trades

    # Sort macro events by event_time_utc
    df_macro = macro_df.sort_values(by="event_time_utc").copy()
    df_macro["macro_timestamp"] = df_macro["event_time_utc"]

    # We need to run two merge_asof operations:
    # 1. Backward join: find the most recent macro event in the past (event_time_utc <= trade_timestamp)
    # 2. Forward join: find the nearest next macro event in the future (event_time_utc >= trade_timestamp)

    # Tolerances
    past_tolerance = pd.Timedelta(days=merge_asof_tolerance_days)
    future_tolerance = pd.Timedelta(days=merge_asof_tolerance_days)

    # 1. Backward Join (Past Events)
    # direction='backward' matches the nearest event_time_utc <= timestamp
    df_past = pd.merge_asof(
        df_trades,
        df_macro[["macro_timestamp", "surprise_z", "event_name", "category"]].rename(
            columns={
                "macro_timestamp": "past_event_time",
                "surprise_z": "last_event_surprise_z",
                "event_name": "past_event_name",
                "category": "past_event_category",
            }
        ),
        left_on="timestamp",
        right_on="past_event_time",
        direction="backward",
        tolerance=past_tolerance,
    )

    # 2. Forward Join (Future Events)
    # direction='forward' matches the nearest event_time_utc >= timestamp
    df_future = pd.merge_asof(
        df_trades,
        df_macro[["macro_timestamp", "event_name", "category"]].rename(
            columns={
                "macro_timestamp": "next_event_time",
                "event_name": "next_event_name",
                "category": "next_event_category",
            }
        ),
        left_on="timestamp",
        right_on="next_event_time",
        direction="forward",
        tolerance=future_tolerance,
    )

    # Combine columns
    df_past["next_event_time"] = df_future["next_event_time"]
    df_past["next_event_name"] = df_future["next_event_name"]
    df_past["next_event_category"] = df_future["next_event_category"]

    # Calculate time differences in minutes
    # Since past_event_time <= timestamp:
    time_since = (
        df_past["timestamp"] - df_past["past_event_time"]
    ).dt.total_seconds() / 60.0
    # Since next_event_time >= timestamp:
    time_to = (
        df_past["next_event_time"] - df_past["timestamp"]
    ).dt.total_seconds() / 60.0

    # Handle NaNs (when no events are within tolerance)
    df_past["minutes_since_last_macro_event"] = time_since.fillna(999999.0)
    df_past["minutes_to_next_macro_event"] = time_to.fillna(999999.0)

    # Surprise z-score of the last event (fillna with 0.0)
    df_past["last_event_surprise_z"] = df_past["last_event_surprise_z"].fillna(0.0)

    # Blackout Window: absolute minutes to either past or next is <= blackout_window_minutes
    in_blackout = (
        df_past["minutes_since_last_macro_event"] <= blackout_window_minutes
    ) | (df_past["minutes_to_next_macro_event"] <= blackout_window_minutes)
    df_past["in_event_blackout_window"] = in_blackout.astype(int)

    # Staleness: if the last event occurred more than max_macro_proximity_minutes ago (or no event found)
    stale = df_past["minutes_since_last_macro_event"] > max_macro_proximity_minutes
    df_past["macro_data_stale"] = stale.astype(int)

    # Drop intermediate columns that are not needed
    cols_to_drop = ["past_event_time", "next_event_time"]
    df_final = df_past.drop(columns=[c for c in cols_to_drop if c in df_past.columns])

    return df_final
