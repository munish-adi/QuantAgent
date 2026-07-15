"""Computes time-based features and validates trading session constraints."""

import logging
from datetime import time
from zoneinfo import ZoneInfo

import pandas as pd

logger = logging.getLogger("time_features")


def compute_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute time features (hour, weekday, month-end, overlap session) from UTC timestamps.

    Args:
        df: Input DataFrame with 'timestamp' column (in UTC).

    Returns:
        DataFrame with added time feature columns.
    """
    if df.empty:
        return df.copy()

    df_out = df.copy()

    # Enforce UTC timezone first, then convert to Asia/Kolkata
    utc_time = pd.to_datetime(df_out["timestamp"])
    if utc_time.dt.tz is None:
        utc_time = utc_time.dt.tz_localize("UTC")
    else:
        utc_time = utc_time.dt.tz_convert("UTC")

    # Localize to IST
    ist_tz = ZoneInfo("Asia/Kolkata")
    ist_time = utc_time.dt.tz_convert(ist_tz)

    df_out["timestamp_ist"] = ist_time.dt.tz_localize(None)
    df_out["hour_of_day"] = ist_time.dt.hour
    df_out["weekday"] = ist_time.dt.weekday  # Monday=0, Sunday=6
    df_out["is_month_end"] = ist_time.dt.is_month_end.astype(int)

    # Compute Session Buckets (based on UTC hour)
    # Asia: 00:00 - 08:00 UTC
    # London: 08:00 - 13:00 UTC (before US open)
    # London-US Overlap: 13:00 - 16:30 UTC
    # US: 16:30 - 21:00 UTC
    # Other: 21:00 - 24:00 UTC
    utc_hours = utc_time.dt.hour + utc_time.dt.minute / 60.0

    def get_session(hr: float) -> str:
        if 0.0 <= hr < 8.0:
            return "Asia"
        elif 8.0 <= hr < 13.0:
            return "London"
        elif 13.0 <= hr < 16.5:
            return "London-US Overlap"
        elif 16.5 <= hr < 21.0:
            return "US"
        else:
            return "Other"

    # Vectorized or mapped application of session
    df_out["session"] = [get_session(hr) for hr in utc_hours]

    return df_out


def validate_nse_session_hours(df: pd.DataFrame) -> None:
    """Validate that all trades fall strictly within NSE regular session hours (09:15 - 15:30 IST) on weekdays.

    Raises:
        ValueError if any trade is outside regular session hours.
    """
    if df.empty:
        return

    # Check if we already have timestamp_ist, otherwise compute it
    if "timestamp_ist" not in df.columns:
        df_temp = compute_time_features(df)
        ist_time = df_temp["timestamp_ist"]
        weekday = df_temp["weekday"]
    else:
        ist_time = df["timestamp_ist"]
        weekday = df["weekday"]

    # Weekday check (0-4 are Mon-Fri, 5-6 are Sat-Sun)
    weekend_mask = weekday >= 5
    if weekend_mask.any():
        num_violations = weekend_mask.sum()
        violation_samples = df[weekend_mask].head(3)
        raise ValueError(
            f"Validation failed: Found {num_violations} trades executed on weekends. "
            f"Samples:\n{violation_samples}"
        )

    # Time of day check: 09:15 to 15:30 IST
    ist_times = ist_time.dt.time
    start_time = time(9, 15)
    end_time = time(15, 30)

    outside_hours = (ist_times < start_time) | (ist_times > end_time)

    if outside_hours.any():
        num_violations = outside_hours.sum()
        violation_samples = df[outside_hours].head(3)
        # Add local time in string formatting for debugging
        violation_str = "\n".join(
            [
                f"Row {idx}: Symbol={row['symbol']}, Account={row['account_id']}, Time={ist_times.loc[idx]}"
                for idx, row in violation_samples.iterrows()
            ]
        )
        raise ValueError(
            f"Validation failed: Found {num_violations} trades executed outside NSE regular session hours (09:15-15:30 IST).\n"
            f"Violations:\n{violation_str}"
        )

    logger.info(
        "NSE session validation passed. All trades fall within 09:15 - 15:30 IST."
    )
    return
