"""Scrapes macroeconomic events from Apify, with offline fallback logic."""

import logging
import os
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd
from apify_client import ApifyClient

from cwq_pipeline.ingestion.mock_macro_source import generate_mock_macro_events

logger = logging.getLogger("apify_macro_scraper")


def get_macro_events(
    start_date: datetime,
    end_date: datetime,
    apify_token: Optional[str] = None,
    actor_id: Optional[str] = None,
) -> pd.DataFrame:
    """Fetch macroeconomic events from Apify, falling back to mock if credentials are missing.

    Args:
        start_date: Begin datetime.
        end_date: End datetime.
        apify_token: Apify token override (otherwise read from env).
        actor_id: Apify actor ID override (otherwise read from env or default).

    Returns:
        DataFrame containing normalized macroeconomic events.
    """
    token = apify_token or os.getenv("APIFY_TOKEN")
    actor = actor_id or os.getenv("APIFY_ACTOR_ID", "apify/investing-economic-calendar")

    if not token:
        logger.warning(
            "APIFY_TOKEN is not set. Falling back to mock macroeconomic event generator."
        )
        return generate_mock_macro_events(start_date, end_date)

    logger.info(f"Connecting to Apify with actor {actor}...")
    try:
        client = ApifyClient(token)
        # Call the actor. Note: different economic calendar actors have different inputs.
        # This is a generic call. For Forex/Investing calendars, we pass start/end date.
        run_input = {
            "startDate": start_date.strftime("%Y-%m-%d"),
            "endDate": end_date.strftime("%Y-%m-%d"),
            "importance": ["high", "medium"],  # typical calendar filters
        }
        run = client.actor(actor).call(run_input=run_input)
        dataset_items = list(client.dataset(run["defaultDatasetId"]).iterate_items())

        if not dataset_items:
            logger.warning("Apify actor returned 0 items. Falling back to mock events.")
            return generate_mock_macro_events(start_date, end_date)

        logger.info(f"Successfully retrieved {len(dataset_items)} events from Apify.")
        df = pd.DataFrame(dataset_items)

        # Normalize columns based on typical investing calendar structure
        return _normalize_apify_data(df, start_date, end_date)

    except Exception as e:
        logger.error(
            f"Failed to scrape from Apify due to error: {e}. Falling back to mock events."
        )
        return generate_mock_macro_events(start_date, end_date)


def _normalize_apify_data(
    df: pd.DataFrame, start_date: datetime, end_date: datetime
) -> pd.DataFrame:
    """Normalize fields from Apify scraped events into canonical database schema.

    Args:
        df: Scraped raw DataFrame.
        start_date: Start date for clipping.
        end_date: End date for clipping.

    Returns:
        Normalized DataFrame.
    """
    # Create empty canonical DataFrame in case of failure
    canonical_cols = [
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

    normalized_events = []
    utc_tz = ZoneInfo("UTC")
    est_tz = ZoneInfo("America/New_York")

    # Attempt to locate common date/time, name, and value fields
    time_col = next(
        (c for c in df.columns if "time" in c.lower() or "date" in c.lower()), None
    )
    name_col = next(
        (
            c
            for c in df.columns
            if "name" in c.lower() or "title" in c.lower() or "event" in c.lower()
        ),
        None,
    )
    actual_col = next((c for c in df.columns if "actual" in c.lower()), None)
    forecast_col = next(
        (c for c in df.columns if "forecast" in c.lower() or "consensus" in c.lower()),
        None,
    )
    prev_col = next((c for c in df.columns if "prev" in c.lower()), None)
    cat_col = next(
        (c for c in df.columns if "cat" in c.lower() or "indicator" in c.lower()), None
    )

    for i, row in df.iterrows():
        try:
            # 1. Parse raw datetime
            raw_time_val = row.get(time_col) if time_col else None
            if not raw_time_val:
                continue

            # Parse string or timestamp
            if isinstance(raw_time_val, (int, float)):
                dt = datetime.fromtimestamp(raw_time_val, tz=utc_tz)
            else:
                # String parse (handle ISO strings or clean dates)
                dt = pd.to_datetime(raw_time_val)
                if dt.tzinfo is None:
                    dt = dt.tz_localize("UTC")
                else:
                    dt = dt.astimezone(utc_tz)

            # Check date range bounds
            if not (start_date.date() <= dt.date() <= end_date.date()):
                continue

            event_time_utc = dt.replace(tzinfo=None)
            event_time_est = dt.astimezone(est_tz).replace(tzinfo=None)

            name = str(row.get(name_col, "Unknown Event"))
            category = str(row.get(cat_col, "GENERAL")) if cat_col else "GENERAL"

            # Parse numeric actual/forecast/previous
            def parse_num(val) -> Optional[float]:
                if pd.isna(val) or val is None:
                    return None
                try:
                    # Strip standard suffixes (%, K, M, etc.)
                    s = str(val).strip().replace("%", "").replace(",", "")
                    if s.endswith("K") or s.endswith("k"):
                        return float(s[:-1]) * 1000
                    if s.endswith("M") or s.endswith("m"):
                        return float(s[:-1]) * 1000000
                    return float(s)
                except ValueError:
                    return None

            actual = parse_num(row.get(actual_col))
            forecast = parse_num(row.get(forecast_col))
            previous = parse_num(row.get(prev_col))

            surprise = None
            if actual is not None and forecast is not None:
                surprise = actual - forecast

            normalized_events.append(
                {
                    "event_id": f"scraped_{i}_{dt.strftime('%Y%m%d')}",
                    "event_name": name,
                    "category": category,
                    "event_time_utc": event_time_utc,
                    "event_time_est": event_time_est,
                    "actual": actual,
                    "forecast": forecast,
                    "previous": previous,
                    "surprise": surprise,
                    "surprise_z": 0.0,  # to be computed globally grouped by event
                }
            )
        except Exception as e:
            logger.debug(f"Row normalization failed: {e}")
            continue

    if not normalized_events:
        logger.warning(
            "Apify calendar normalization resulted in empty calendar. Fallback to mock."
        )
        return generate_mock_macro_events(start_date, end_date)

    res_df = pd.DataFrame(normalized_events)

    # Compute surprise_z grouped by event name
    for name, group in res_df.groupby("event_name"):
        surprises = group["surprise"].dropna()
        if len(surprises) > 1:
            mean_val = surprises.mean()
            std_val = surprises.std()
            if std_val > 1e-6:
                z_scores = (group["surprise"] - mean_val) / std_val
                res_df.loc[group.index, "surprise_z"] = z_scores.round(2)
            else:
                res_df.loc[group.index, "surprise_z"] = 0.0
        else:
            res_df.loc[group.index, "surprise_z"] = 0.0

    # Fill NaN values with 0.0 for compatibility
    res_df["surprise_z"] = res_df["surprise_z"].fillna(0.0)

    return res_df[canonical_cols]
