"""Unit tests for time feature calculations."""

from datetime import datetime

import pandas as pd

from cwq_pipeline.features.time_features import compute_time_features


def test_compute_time_features():
    """Test converting UTC timestamps to IST and computing correct hours, weekdays, and session overlaps."""
    # Monday 2026-01-05 06:30 UTC
    # Local IST: Monday 2026-01-05 12:00
    # Expected: hour=12, weekday=0 (Monday), session="London" (06:30 UTC = 6.5)
    t1 = datetime(2026, 1, 5, 6, 30, 0)

    # Monday 2026-01-05 14:00 UTC
    # Local IST: Monday 2026-01-05 19:30
    # Expected: hour=19, weekday=0, session="US" (14:00 UTC = 14.0)
    t2 = datetime(2026, 1, 5, 14, 0, 0)

    # Sunday 2026-01-04 22:00 UTC
    # Local IST: Monday 2026-01-05 03:30 (crosses date boundary!)
    # Expected: hour=3, weekday=0 (Monday), session="Asia" (22:00 UTC = 22.0)
    t3 = datetime(2026, 1, 4, 22, 0, 0)

    df = pd.DataFrame([{"timestamp": t1}, {"timestamp": t2}, {"timestamp": t3}])
    res = compute_time_features(df)

    assert len(res) == 3
    # Check IST conversion
    assert res.iloc[0]["hour_of_day"] == 12
    assert res.iloc[0]["weekday"] == 0
    assert (
        res.iloc[0]["session"] == "Asia"
    )  # Wait, let's check UTC hour 6.30: 0.0 <= hr < 8.0 -> "Asia". Yes!

    assert res.iloc[1]["hour_of_day"] == 19
    assert res.iloc[1]["weekday"] == 0
    assert (
        res.iloc[1]["session"] == "London-US Overlap"
    )  # 14.0 UTC -> 13.0 <= hr < 16.5 -> "London-US Overlap". Correct!

    assert res.iloc[2]["hour_of_day"] == 3
    assert res.iloc[2]["weekday"] == 0  # Crucial date rollover check
    assert (
        res.iloc[2]["session"] == "Other"
    )  # 22.0 UTC -> 21.0 <= hr -> "Other". Correct!
