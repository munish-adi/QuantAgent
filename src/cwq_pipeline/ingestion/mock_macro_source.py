"""Mock macroeconomic source to generate synthetic macro events for offline pipeline runs."""

import logging
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

logger = logging.getLogger("mock_macro_source")


def generate_mock_macro_events(
    start_date: datetime, end_date: datetime, seed: int = 42
) -> pd.DataFrame:
    """Generate a realistic synthetic calendar of CPI, FOMC, and NFP events.

    Args:
        start_date: Starting datetime of the window.
        end_date: Ending datetime of the window.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame containing mock macroeconomic calendar events.
    """
    logger.info(
        f"Generating mock macro events between {start_date.date()} and {end_date.date()}..."
    )
    np.random.seed(seed)

    events = []
    current_date = start_date.date()
    end_date_only = end_date.date()

    # Timezones
    utc_tz = ZoneInfo("UTC")
    est_tz = ZoneInfo("America/New_York")

    # Cadence tracking
    # NFP on 1st Friday of the month
    # CPI on the 12th of the month (or next weekday)
    # FOMC every 6 weeks (42 days) starting from start_date
    fomc_next = start_date.date() + timedelta(days=14)

    while current_date <= end_date_only:
        # 1. NFP: First Friday of the month
        if current_date.weekday() == 4 and current_date.day <= 7:
            # Event time: 08:30 EST
            est_dt = datetime.combine(current_date, time(8, 30), tzinfo=est_tz)
            utc_dt = est_dt.astimezone(utc_tz)

            forecast = float(np.round(np.random.normal(180, 50), 1))
            surprise_z = float(np.round(np.random.normal(0, 1), 2))
            actual = float(np.round(forecast + surprise_z * 40, 1))
            previous = float(np.round(np.random.normal(200, 45), 1))

            events.append(
                {
                    "event_id": f"mock_nfp_{current_date.strftime('%Y%m%d')}",
                    "event_name": "US Non-Farm Payrolls (NFP)",
                    "category": "NFP",
                    "event_time_utc": utc_dt.replace(tzinfo=None),
                    "event_time_est": est_dt.replace(tzinfo=None),
                    "actual": actual,
                    "forecast": forecast,
                    "previous": previous,
                    "surprise": actual - forecast,
                    "surprise_z": surprise_z,
                }
            )

        # 2. CPI: 12th of the month (or next weekday if weekend)
        if current_date.day == 12:
            event_day = current_date
            if event_day.weekday() == 5:  # Saturday -> Monday 14th
                event_day = event_day + timedelta(days=2)
            elif event_day.weekday() == 6:  # Sunday -> Monday 13th
                event_day = event_day + timedelta(days=1)

            # If we shifted and it's current_date, or it fell on weekday
            if event_day == current_date:
                est_dt = datetime.combine(current_date, time(8, 30), tzinfo=est_tz)
                utc_dt = est_dt.astimezone(utc_tz)

                forecast = float(np.round(np.random.normal(3.1, 0.5), 1))
                surprise_z = float(np.round(np.random.normal(0, 1), 2))
                actual = float(np.round(forecast + surprise_z * 0.2, 1))
                previous = float(np.round(np.random.normal(3.2, 0.4), 1))

                events.append(
                    {
                        "event_id": f"mock_cpi_{current_date.strftime('%Y%m%d')}",
                        "event_name": "US CPI YoY",
                        "category": "CPI",
                        "event_time_utc": utc_dt.replace(tzinfo=None),
                        "event_time_est": est_dt.replace(tzinfo=None),
                        "actual": actual,
                        "forecast": forecast,
                        "previous": previous,
                        "surprise": actual - forecast,
                        "surprise_z": surprise_z,
                    }
                )

        # 3. FOMC: Every 6 weeks (Wednesday)
        if current_date == fomc_next:
            # Event time: 14:00 EST
            est_dt = datetime.combine(current_date, time(14, 0), tzinfo=est_tz)
            utc_dt = est_dt.astimezone(utc_tz)

            forecast = float(np.round(np.random.normal(5.25, 0.5), 2))
            surprise_z = float(np.round(np.random.normal(0, 1), 2))
            # Rates usually move in 0.25bps intervals or not at all
            surprise_raw = int(np.round(surprise_z * 0.15 * 4)) * 0.25
            actual = float(np.round(forecast + surprise_raw, 2))
            previous = float(np.round(np.random.normal(5.0, 0.5), 2))

            events.append(
                {
                    "event_id": f"mock_fomc_{current_date.strftime('%Y%m%d')}",
                    "event_name": "US Federal Funds Rate Decision",
                    "category": "FOMC",
                    "event_time_utc": utc_dt.replace(tzinfo=None),
                    "event_time_est": est_dt.replace(tzinfo=None),
                    "actual": actual,
                    "forecast": forecast,
                    "previous": previous,
                    "surprise": actual - forecast,
                    "surprise_z": surprise_z,
                }
            )
            fomc_next = current_date + timedelta(days=42)

        current_date += timedelta(days=1)

    df = pd.DataFrame(events)
    logger.info(f"Generated {len(df)} mock macro events.")
    return df
