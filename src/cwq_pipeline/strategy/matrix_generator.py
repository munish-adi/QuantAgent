"""Generates recommendation heatmaps of the best simulation permutations per hour and weekday slot."""

import logging
import os
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger("matrix_generator")


def generate_recommendation_matrix(
    predictions_df: pd.DataFrame,
    symbol: Optional[str] = None,
    min_trades_per_cell: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Identify the optimal strategy permutation per (hour_of_day, weekday) cell based on predicted P&L.

    Cells with total trades below min_trades_per_cell are masked (marked for gray-out).

    Args:
        predictions_df: OOS predictions DataFrame containing 'symbol', 'hour_of_day',
                       'weekday', 'simulation_id', 'pred_pnl', 'pred_win_rate', 'pnl'.
        symbol: Optional symbol filter. If None, pools across all symbols.
        min_trades_per_cell: Threshold below which cell is masked.

    Returns:
        Tuple of:
          - pivoted_pnl: DataFrame grid of best predicted P&Ls.
          - pivoted_sims: DataFrame grid of chosen simulation IDs.
          - pivoted_mask: DataFrame grid of booleans (True if masked due to thin data).
    """
    df = predictions_df.copy()
    if symbol is not None:
        df = df[df["symbol"] == symbol]

    if df.empty:
        logger.warning(f"No predictions found for matrix generation (symbol={symbol}).")
        # Return empty frames indexed by hour/weekday
        hours = list(range(9, 16))
        days = list(range(5))
        empty = pd.DataFrame(np.nan, index=hours, columns=days)
        return empty, empty, pd.DataFrame(True, index=hours, columns=days)

    # 1. Group by hour, weekday, and simulation_id to get average predicted metrics and trade counts
    grouped = (
        df.groupby(["hour_of_day", "weekday", "simulation_id"])
        .agg(
            pred_pnl=("pred_pnl", "mean"),
            pred_win_rate=("pred_win_rate", "mean"),
            trade_count=("pnl", "count"),
        )
        .reset_index()
    )

    # 2. Compute total trade count per (hour_of_day, weekday) cell across all permutations
    cell_counts = (
        df.groupby(["hour_of_day", "weekday"])["pnl"]
        .count()
        .reset_index(name="total_trades")
    )

    # 3. Find the best simulation per cell (highest predicted P&L)
    best_idx = grouped.groupby(["hour_of_day", "weekday"])["pred_pnl"].idxmax()
    best_sims = grouped.loc[best_idx].copy()

    # Join total trade counts
    best_sims = pd.merge(
        best_sims, cell_counts, on=["hour_of_day", "weekday"], how="left"
    )

    # Mark mask based on min_trades_per_cell
    best_sims["is_masked"] = best_sims["total_trades"] < min_trades_per_cell

    # 4. Create grids (pivoting)
    # Target hours: 9 to 15; days: 0 to 4 (Mon-Fri)
    hours = list(range(9, 16))
    days = list(range(5))

    pivoted_pnl = best_sims.pivot(
        index="hour_of_day", columns="weekday", values="pred_pnl"
    )
    pivoted_sims = best_sims.pivot(
        index="hour_of_day", columns="weekday", values="simulation_id"
    )
    pivoted_mask = best_sims.pivot(
        index="hour_of_day", columns="weekday", values="is_masked"
    )

    # Reindex to ensure consistent shape
    pivoted_pnl = pivoted_pnl.reindex(index=hours, columns=days).fillna(np.nan)
    pivoted_sims = pivoted_sims.reindex(index=hours, columns=days).fillna("N/A")
    pivoted_mask = pivoted_mask.reindex(index=hours, columns=days).fillna(True)

    return pivoted_pnl, pivoted_sims, pivoted_mask


def plot_recommendation_heatmap(
    pivoted_pnl: pd.DataFrame,
    pivoted_sims: pd.DataFrame,
    pivoted_mask: pd.DataFrame,
    title: str,
    output_path: str,
) -> None:
    """Plot and save a recommendation heatmap, coloring masked cells in gray.

    Args:
        pivoted_pnl: Grid of predicted expected P&Ls.
        pivoted_sims: Grid of optimal simulation IDs.
        pivoted_mask: Grid indicating whether cell has thin data.
        title: Title of the chart.
        output_path: Path to save the PNG file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Weekdays mapping
    days_labels = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    hours_labels = [f"{hr:02d}:00" for hr in pivoted_pnl.index]

    plt.figure(figsize=(12, 8))
    sns.set_theme(style="white")

    # Create annotations: Chosen Sim \n Expected P&L
    annot = np.empty(pivoted_pnl.shape, dtype=object)
    for r in range(pivoted_pnl.shape[0]):
        for c in range(pivoted_pnl.shape[1]):
            sim = pivoted_sims.iloc[r, c]
            pnl_val = pivoted_pnl.iloc[r, c]
            is_masked = pivoted_mask.iloc[r, c]

            if is_masked or sim == "N/A":
                annot[r, c] = "Insufficient\nData"
            else:
                # Strip prefix for cleaner display
                short_sim = sim.replace("sim_", "")
                annot[r, c] = f"{short_sim}\n₹{pnl_val:.1f}"

    # We plot the unmasked cells with color, and draw masked cells in gray
    # Mask out the thin cells for the main colored heatmap
    plot_data = pivoted_pnl.copy()
    plot_data[pivoted_mask] = np.nan

    # Plot colored heatmap
    cmap = sns.diverging_palette(20, 130, as_cmap=True)  # Red to Green
    ax = sns.heatmap(
        plot_data,
        annot=annot,
        fmt="",
        cmap=cmap,
        center=0.0,
        cbar_kws={"label": "Predicted Expected P&L (₹)"},
        linewidths=0.5,
        linecolor="#dddddd",
        square=True,
        xticklabels=days_labels,
        yticklabels=hours_labels,
    )

    # Overlay gray color on the masked cells
    # We can draw gray rectangles over the masked cells
    for r in range(pivoted_pnl.shape[0]):
        for c in range(pivoted_pnl.shape[1]):
            if pivoted_mask.iloc[r, c]:
                rect = plt.Rectangle(
                    (c, r),
                    1,
                    1,
                    fill=True,
                    color="#e0e0e0",
                    edgecolor="#dddddd",
                    linewidth=0.5,
                    zorder=1,
                )
                ax.add_patch(rect)
                # Re-add annotation text for masked cell so it is visible on top of the gray rectangle
                ax.text(
                    c + 0.5,
                    r + 0.5,
                    "Insufficient\nData",
                    ha="center",
                    va="center",
                    color="#888888",
                    fontsize=9,
                    zorder=2,
                )

    plt.title(title, fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Day of Week", fontsize=12)
    plt.ylabel("Hour of Day (IST)", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Saved recommendation heatmap to {output_path}")
