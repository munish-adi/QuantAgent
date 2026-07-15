"""Unit tests verifying walk-forward validation splitter leakage and fold count constraints."""

from datetime import datetime, timedelta

import pandas as pd

from cwq_pipeline.modeling.walk_forward import WalkForwardSplitter


def test_walk_forward_no_leakage_and_min_folds():
    """Verify that WalkForwardSplitter produces >= 10 folds and has zero leakages between train/test splits."""
    # Create 180 days of sample trade logs
    base_time = datetime(2026, 1, 1, 9, 30, 0)
    timestamps = []

    # Generate daily timestamps
    for day in range(180):
        # We put 10 rows per day to simulate trade counts
        for row in range(10):
            timestamps.append(
                base_time + timedelta(days=day) + timedelta(minutes=row * 30)
            )

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "pnl": [1.0] * len(timestamps),
            "symbol": ["NIFTY_50"] * len(timestamps),
        }
    )

    # Initialize splitter
    # 30d train, 7d test, 7d step, 2h embargo
    splitter = WalkForwardSplitter(
        train_days=30, test_days=7, step_days=7, embargo_hours=2
    )

    folds = list(splitter.split(df))

    # Assert fold count >= 10 (since 180 days with 7 days step should produce ~20 folds)
    # (180 - 30 - 7) / 7 + 1 = 143 / 7 + 1 = 20.4 -> 21 folds.
    assert len(folds) >= 10, f"Expected at least 10 folds, got {len(folds)}"

    for fold_idx, (train_df, test_df) in enumerate(folds):
        assert not train_df.empty, f"Fold {fold_idx}: train set is empty"
        assert not test_df.empty, f"Fold {fold_idx}: test set is empty"

        max_train_time = train_df["timestamp"].max()
        min_test_time = test_df["timestamp"].min()

        # Strict leakage guard: max train time + embargo_hours <= min test time
        embargo_delta = timedelta(hours=2)
        assert max_train_time + embargo_delta <= min_test_time, (
            f"Fold {fold_idx} leakage detected: max_train={max_train_time}, "
            f"min_test={min_test_time}, diff={min_test_time - max_train_time}"
        )

        # Cross-fold verification: train indices and test indices should never overlap
        train_set_keys = set(train_df.index)
        test_set_keys = set(test_df.index)
        overlap = train_set_keys.intersection(test_set_keys)
        assert len(overlap) == 0, (
            f"Fold {fold_idx} contains overlapping indices between train and test: {overlap}"
        )
