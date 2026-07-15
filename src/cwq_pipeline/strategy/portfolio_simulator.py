"""Simulates out-of-sample portfolio performance and compares model-selected vs baseline strategies."""

import logging
import os
from datetime import datetime
from typing import List

import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger("portfolio_simulator")


def _simulate_equity_for_strategy(
    trades_df: pd.DataFrame,
    symbols: List[str],
    capital_per_symbol: float,
    all_dates: List[object],
    date_to_fold: dict,
) -> tuple:
    """Simulates the compounded equity curve for a single strategy.

    Returns a tuple of (pnl_series, equity_series) indexed by all_dates.
    """
    total_capital = capital_per_symbol * len(symbols)

    if trades_df.empty:
        # Return static equity curves if no trades occurred
        pnl_s = pd.Series(0.0, index=all_dates)
        eq_s = pd.Series(total_capital, index=all_dates)
        return pnl_s, eq_s

    # Pre-aggregate PnL by (date, symbol)
    pnl_grouped = trades_df.groupby(["date", "symbol"])["pnl"].sum().reset_index()
    pnl_map = pnl_grouped.set_index(["date", "symbol"])["pnl"].to_dict()

    symbol_equity = {}
    symbol_exhausted = {}
    current_fold = None

    portfolio_equity = total_capital
    equity_curve = []
    pnl_curve = []

    for dt in all_dates:
        fold_idx = date_to_fold[dt]

        # Reset/rebalance at the start of a fold
        if fold_idx != current_fold:
            current_fold = fold_idx
            # We start each fold with capital_per_symbol per symbol
            for sym in symbols:
                symbol_equity[sym] = capital_per_symbol
                symbol_exhausted[sym] = False
            prev_fold_portfolio_equity = total_capital

        current_fold_portfolio_equity = 0.0
        for sym in symbols:
            if symbol_exhausted[sym]:
                symbol_equity[sym] = 0.0
                continue

            sym_pnl = pnl_map.get((dt, sym), 0.0)
            new_eq = symbol_equity[sym] + sym_pnl
            if new_eq <= 0.0:
                symbol_equity[sym] = 0.0
                symbol_exhausted[sym] = True
            else:
                symbol_equity[sym] = new_eq

        current_fold_portfolio_equity = sum(symbol_equity.values())

        # Compute portfolio return for this day
        if prev_fold_portfolio_equity > 0.0:
            daily_ret = (current_fold_portfolio_equity / prev_fold_portfolio_equity) - 1.0
        else:
            daily_ret = 0.0

        prev_fold_portfolio_equity = current_fold_portfolio_equity

        # Compound the main portfolio equity
        prev_portfolio_equity = portfolio_equity
        portfolio_equity = portfolio_equity * (1.0 + daily_ret)

        if portfolio_equity < 0.0:
            portfolio_equity = 0.0

        equity_curve.append(portfolio_equity)
        pnl_curve.append(portfolio_equity - prev_portfolio_equity)

    return pd.Series(pnl_curve, index=all_dates), pd.Series(equity_curve, index=all_dates)


def simulate_portfolio_returns(
    predictions_df: pd.DataFrame,
    baseline_sim_id: str = "sim_ma10_sl1.0_sz1",
    capital_per_symbol: float = 100000.0,
) -> pd.DataFrame:
    """Simulate out-of-sample equity curves for the model-selected strategy and baseline.

    For each fold and (hour_of_day, weekday) cell, select the best permutation
    according to the model's predicted expected P&L. Sum the actual P&Ls of the chosen
    permutation and compare it against the baseline.

    Args:
        predictions_df: Out-of-sample predictions DataFrame containing 'fold_idx',
                       'timestamp', 'symbol', 'hour_of_day', 'weekday',
                       'simulation_id', 'pred_pnl', 'pnl'.
        baseline_sim_id: The simulation ID to use as default baseline.
        capital_per_symbol: Capital allocated to each symbol (INR).

    Returns:
        DataFrame indexed by date, containing cumulative equity curves.
    """
    logger.info("Running out-of-sample portfolio simulation...")
    df = predictions_df.copy()

    # Check if baseline simulation exists in dataset
    available_sims = df["simulation_id"].unique()
    if baseline_sim_id not in available_sims:
        baseline_sim_id = available_sims[0]
        logger.warning(
            f"Baseline simulation {baseline_sim_id} not found. "
            f"Falling back to first available: {baseline_sim_id}"
        )

    # 1. Determine the best simulation for each (fold_idx, hour_of_day, weekday, symbol)
    # We aggregate predictions on each cell to find the best permutation
    cell_groups = df.groupby(
        ["fold_idx", "hour_of_day", "weekday", "symbol", "simulation_id"]
    )
    mean_preds = cell_groups["pred_pnl"].mean().reset_index()

    # Get simulation with max predicted P&L for each cell in that fold
    best_sim_idx = mean_preds.groupby(["fold_idx", "hour_of_day", "weekday", "symbol"])[
        "pred_pnl"
    ].idxmax()
    best_recs = mean_preds.loc[best_sim_idx][
        ["fold_idx", "hour_of_day", "weekday", "symbol", "simulation_id"]
    ]
    best_recs.rename(columns={"simulation_id": "recommended_sim_id"}, inplace=True)

    # 2. Map recommendations back to the trade log to select the model-selected P&L
    df_with_recs = pd.merge(
        df, best_recs, on=["fold_idx", "hour_of_day", "weekday", "symbol"], how="left"
    )

    # Filter trades representing actual selections
    model_trades_mask = (
        df_with_recs["simulation_id"] == df_with_recs["recommended_sim_id"]
    )
    model_trades = df_with_recs[model_trades_mask].copy()

    # Filter baseline trades
    baseline_trades_mask = df_with_recs["simulation_id"] == baseline_sim_id
    baseline_trades = df_with_recs[baseline_trades_mask].copy()

    # 3. Dynamic compounded simulation
    # Ensure date columns
    df["date"] = df["timestamp"].dt.date
    model_trades["date"] = model_trades["timestamp"].dt.date
    baseline_trades["date"] = baseline_trades["timestamp"].dt.date

    # All dates in the entire backtest, sorted
    all_dates = sorted(df["date"].unique())
    unique_symbols = sorted(df["symbol"].unique())
    num_symbols = len(unique_symbols)
    total_capital = capital_per_symbol * num_symbols

    # Map date -> fold_idx
    # Group by date and take the first fold_idx
    date_to_fold = df.groupby("date")["fold_idx"].first().to_dict()

    # Run compounded simulations
    model_pnl_series, model_equity_series = _simulate_equity_for_strategy(
        model_trades, unique_symbols, capital_per_symbol, all_dates, date_to_fold
    )

    baseline_pnl_series, baseline_equity_series = _simulate_equity_for_strategy(
        baseline_trades, unique_symbols, capital_per_symbol, all_dates, date_to_fold
    )

    # Build aligned daily dataframe
    daily_aligned = pd.DataFrame(index=all_dates)
    daily_aligned["date"] = all_dates
    daily_aligned["model_pnl"] = model_pnl_series.values
    daily_aligned["model_equity"] = model_equity_series.values
    daily_aligned["baseline_pnl"] = baseline_pnl_series.values
    daily_aligned["baseline_equity"] = baseline_equity_series.values

    # Calculate cumulative returns and returns
    daily_aligned["model_cum_pnl"] = daily_aligned["model_pnl"].cumsum()
    daily_aligned["baseline_cum_pnl"] = daily_aligned["baseline_pnl"].cumsum()

    daily_aligned["model_return"] = daily_aligned["model_equity"] / total_capital - 1.0
    daily_aligned["baseline_return"] = (
        daily_aligned["baseline_equity"] / total_capital - 1.0
    )

    logger.info(
        f"Portfolio simulation finished. Total return model: {daily_aligned['model_return'].iloc[-1] * 100:.2f}%, "
        f"baseline: {daily_aligned['baseline_return'].iloc[-1] * 100:.2f}%"
    )

    return daily_aligned


def plot_equity_curves(
    equity_df: pd.DataFrame,
    fold_boundaries: List[datetime],
    output_path: str,
) -> None:
    """Plot and save the comparison of equity curves between model-selected and baseline strategies.

    Args:
        equity_df: Daily aligned equity DataFrame.
        fold_boundaries: List of dates marking fold boundaries.
        output_path: Path to save the PNG file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.figure(figsize=(12, 6))
    plt.plot(
        equity_df["date"],
        equity_df["model_equity"] / 1000.0,
        label="Model-Selected Strategy",
        color="#2ca02c",
        linewidth=2,
    )
    plt.plot(
        equity_df["date"],
        equity_df["baseline_equity"] / 1000.0,
        label="Baseline (Fixed sim)",
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.5,
    )

    # Draw shaded regions for out-of-sample fold boundaries
    # Convert fold boundary dates to match x-axis
    sorted_dates = sorted(equity_df["date"].tolist())
    if sorted_dates:
        min_date, max_date = sorted_dates[0], sorted_dates[-1]
        for b_dt in fold_boundaries:
            b_date = b_dt.date() if isinstance(b_dt, datetime) else b_dt
            if min_date <= b_date <= max_date:
                plt.axvline(
                    b_date,
                    color="#cccccc",
                    linestyle=":",
                    alpha=0.8,
                    zorder=1,
                )

    plt.title(
        "Out-of-Sample Portfolio Equity Curve Comparison",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Portfolio Value (k INR)", fontsize=12)
    plt.legend(loc="upper left", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Saved equity curve comparison to {output_path}")
