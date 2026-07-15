"""Cleans trade logs, including sliding window deduplication, filtering, and timezone handling."""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("cleaning")


def _assign_rolling_groups(timestamps: pd.Series, window_ms: int) -> np.ndarray:
    """Assign group IDs to timestamps based on a rolling sliding window.

    A new group starts when a timestamp is more than window_ms after the
    start timestamp of the current group.

    Args:
        timestamps: Series of datetime64[ns].
        window_ms: Sliding window size in milliseconds.

    Returns:
        Array of integer group IDs.
    """
    times = timestamps.values
    if len(times) == 0:
        return np.array([], dtype=int)

    window_ns = np.timedelta64(window_ms, "ms").astype("timedelta64[ns]").astype(int)
    times_ns = times.astype("datetime64[ns]").astype(int)

    group_ids = np.zeros(len(times_ns), dtype=int)
    current_group_id = 0
    group_start = times_ns[0]
    group_ids[0] = current_group_id

    for i in range(1, len(times_ns)):
        if times_ns[i] - group_start <= window_ns:
            group_ids[i] = current_group_id
        else:
            current_group_id += 1
            group_start = times_ns[i]
            group_ids[i] = current_group_id

    return group_ids


def deduplicate_trades(df: pd.DataFrame, window_ms: int = 500) -> pd.DataFrame:
    """Deduplicate trade fills within a rolling sliding window per account, symbol, and simulation.

    Aggregates co-occurring fills into one logical trade. Conserves total quantity and P&L.

    Args:
        df: Input trades DataFrame.
        window_ms: Sliding window in milliseconds (default 500ms).

    Returns:
        Deduplicated DataFrame.
    """
    if df.empty:
        return df.copy()

    logger.info(f"Deduplicating {len(df)} trades with rolling window {window_ms}ms...")

    # Sort to ensure timestamps are chronological
    df_sorted = df.sort_values(by="timestamp").copy()

    # Assign group IDs per account_id, symbol, and simulation_id
    groups = df_sorted.groupby(
        ["account_id", "symbol", "simulation_id"], group_keys=False
    )

    # We assign a unique group key combining the groupby fields and the rolling group ID
    df_sorted["_rolling_grp"] = groups["timestamp"].transform(
        lambda x: _assign_rolling_groups(x, window_ms)
    )

    # Create the final aggregation key
    df_sorted["_agg_key"] = (
        df_sorted["account_id"]
        + "_"
        + df_sorted["symbol"]
        + "_"
        + df_sorted["simulation_id"]
        + "_"
        + df_sorted["_rolling_grp"].astype(str)
    )

    # Perform vectorized aggregation
    df_sorted["_price_qty"] = df_sorted["price"] * df_sorted["quantity"]

    df_agg = (
        df_sorted.groupby("_agg_key")
        .agg(
            timestamp=pd.NamedAgg(column="timestamp", aggfunc="min"),
            account_id=pd.NamedAgg(column="account_id", aggfunc="first"),
            symbol=pd.NamedAgg(column="symbol", aggfunc="first"),
            direction=pd.NamedAgg(column="direction", aggfunc="first"),
            quantity=pd.NamedAgg(column="quantity", aggfunc="sum"),
            _price_qty=pd.NamedAgg(column="_price_qty", aggfunc="sum"),
            pnl=pd.NamedAgg(column="pnl", aggfunc="sum"),
            simulation_id=pd.NamedAgg(column="simulation_id", aggfunc="first"),
        )
        .reset_index(drop=True)
    )

    # Calculate VWAP
    df_agg["price"] = df_agg["_price_qty"] / df_agg["quantity"]

    # If quantity is 0 (should not happen for real trades), fallback to mean price of the group
    zero_q_mask = df_agg["quantity"] == 0
    if zero_q_mask.any():
        mean_prices = df_sorted.groupby("_agg_key")["price"].mean()
        df_agg.loc[zero_q_mask, "price"] = df_agg.loc[zero_q_mask, "_agg_key"].map(
            mean_prices
        )

    # Clean temporary column
    df_agg = df_agg.drop(columns=["_price_qty"])

    # Reorder columns to match original
    orig_cols = [c for c in df.columns if c in df_agg.columns]
    df_agg = df_agg[orig_cols]

    # Sort chronologically again
    df_agg = df_agg.sort_values(by="timestamp").reset_index(drop=True)

    # Conservation checks
    q_diff = abs(df["quantity"].sum() - df_agg["quantity"].sum())
    pnl_diff = abs(df["pnl"].sum() - df_agg["pnl"].sum())

    assert q_diff < 1e-4, f"Quantity conservation failed: diff={q_diff}"
    assert pnl_diff < 1e-2, f"P&L conservation failed: diff={pnl_diff}"

    logger.info(f"Deduplicated trades from {len(df)} to {len(df_agg)} rows.")
    return df_agg


def clean_trades(
    df: pd.DataFrame,
    account_allow_list: Optional[List[str]] = None,
    dedup_window_ms: int = 500,
) -> pd.DataFrame:
    """Clean trade logs: apply account filter, timezone localizations, and deduplication.

    Args:
        df: Input raw trades DataFrame.
        account_allow_list: Optional list of account IDs to keep.
        dedup_window_ms: Milliseconds window for trade deduplication.

    Returns:
        Cleaned trades DataFrame.
    """
    if df.empty:
        return df.copy()

    # 1. Filter accounts if list is provided
    if account_allow_list:
        logger.info(
            f"Filtering trades on allow-list of {len(account_allow_list)} accounts."
        )
        df_filtered = df[df["account_id"].isin(account_allow_list)].copy()
    else:
        df_filtered = df.copy()

    # 2. Assert and enforce naive UTC timezone alignment
    df_filtered["timestamp"] = pd.to_datetime(df_filtered["timestamp"])
    if df_filtered["timestamp"].dt.tz is not None:
        df_filtered["timestamp"] = (
            df_filtered["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)
        )

    # 3. Deduplicate rolling transactions
    df_cleaned = deduplicate_trades(df_filtered, window_ms=dedup_window_ms)

    return df_cleaned
