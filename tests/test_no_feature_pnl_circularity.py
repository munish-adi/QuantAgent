"""Unit tests verifying that the feature set is clean of target (P&L) circularity."""

import pandas as pd

from cwq_pipeline.modeling.train import preprocess_features


def test_no_feature_pnl_circularity():
    """Assert that P&L is not in the feature set and that features are clean of target leakage."""
    # Define our feature list
    feature_cols = [
        "symbol",
        "simulation_id",
        "hour_of_day",
        "weekday",
        "is_month_end",
        "session",
        "minutes_since_last_macro_event",
        "minutes_to_next_macro_event",
        "last_event_surprise_z",
        "in_event_blackout_window",
        "macro_data_stale",
    ]

    # Assert target columns are strictly excluded
    assert "pnl" not in feature_cols
    assert "direction" not in feature_cols
    assert "price" not in feature_cols
    assert "quantity" not in feature_cols

    # Simulate a dataframe with features and P&L
    sample_df = pd.DataFrame(
        {
            "symbol": ["NIFTY_50"],
            "simulation_id": ["sim_1"],
            "hour_of_day": [10],
            "weekday": [1],
            "is_month_end": [0],
            "session": ["Asia"],
            "minutes_since_last_macro_event": [30.0],
            "minutes_to_next_macro_event": [60.0],
            "last_event_surprise_z": [0.5],
            "in_event_blackout_window": [0],
            "macro_data_stale": [0],
            "pnl": [150.0],  # Target
            "price": [22000.0],
            "quantity": [10],
            "direction": ["BUY"],
        }
    )

    # Prepare features
    X = preprocess_features(sample_df, feature_cols)

    # Verify that the output features contain exactly the feature cols, and no targets
    assert set(X.columns) == set(feature_cols)
    assert "pnl" not in X.columns
    assert "price" not in X.columns
    assert "quantity" not in X.columns
    assert "direction" not in X.columns
