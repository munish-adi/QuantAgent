"""Walk-Forward validation splitter with Purged K-Fold style embargo support."""

import logging
from datetime import timedelta
from typing import Generator, Tuple

import pandas as pd

logger = logging.getLogger("walk_forward")


class WalkForwardSplitter:
    """Performs walk-forward splits on chronological DataFrames with embargo parameters."""

    def __init__(
        self,
        train_days: int = 30,
        test_days: int = 7,
        step_days: int = 7,
        embargo_hours: int = 2,
    ) -> None:
        """Initialize the WalkForwardSplitter.

        Args:
            train_days: Length of the training window in days.
            test_days: Length of the testing window in days.
            step_days: Step size to slide forward in days.
            embargo_hours: Gap hours between train and test to prevent leakage.
        """
        self.train_days = train_days
        self.test_days = test_days
        self.step_days = step_days
        self.embargo_hours = embargo_hours

    def split(
        self, df: pd.DataFrame
    ) -> Generator[Tuple[pd.DataFrame, pd.DataFrame], None, None]:
        """Generate out-of-sample splits from the input DataFrame.

        Args:
            df: Chronological DataFrame containing a 'timestamp' column.

        Yields:
            Tuple of (train_df, test_df).
        """
        if df.empty:
            logger.warning("Empty DataFrame passed to WalkForwardSplitter.")
            return

        # Sort chronological copy
        df_sorted = df.sort_values(by="timestamp").copy()

        min_time = df_sorted["timestamp"].min()
        max_time = df_sorted["timestamp"].max()

        train_start = min_time
        fold_idx = 0

        while True:
            train_end = train_start + timedelta(days=self.train_days)
            test_start = train_end + timedelta(hours=self.embargo_hours)
            test_end = test_start + timedelta(days=self.test_days)

            # Termination condition: if the testing period extends past the end of our dataset
            if test_start >= max_time:
                break

            # Filter indices
            train_mask = (df_sorted["timestamp"] >= train_start) & (
                df_sorted["timestamp"] < train_end
            )
            test_mask = (df_sorted["timestamp"] >= test_start) & (
                df_sorted["timestamp"] < test_end
            )

            train_fold = df_sorted[train_mask]
            test_fold = df_sorted[test_mask]

            # Only yield if both train and test partitions contain records
            if not train_fold.empty and not test_fold.empty:
                logger.info(
                    f"Yielding Fold {fold_idx}: Train {train_start.date()} to {train_end.date()}, "
                    f"Test {test_start.date()} to {test_end.date()}"
                )
                yield train_fold, test_fold
                fold_idx += 1

            # Slide forward
            train_start += timedelta(days=self.step_days)
