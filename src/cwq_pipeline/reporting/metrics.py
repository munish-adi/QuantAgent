"""Calculates quantitative performance metrics for trading strategy evaluation."""

import logging
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger("metrics")


def calculate_portfolio_metrics(
    daily_df: pd.DataFrame,
    initial_capital: float,
    prefix: str = "model",
) -> Dict[str, float]:
    """Calculate Sharpe, Sortino, Calmar, Max Drawdown, CAGR, and returns for a strategy.

    Args:
        daily_df: DataFrame containing date index and '<prefix>_pnl' or '<prefix>_equity' columns.
        initial_capital: The total starting capital of the portfolio.
        prefix: Strategy prefix ('model' or 'baseline').

    Returns:
        Dict of quantitative metrics.
    """
    pnl_col = f"{prefix}_pnl"
    equity_col = f"{prefix}_equity"

    if daily_df.empty or pnl_col not in daily_df.columns:
        return {
            "total_return": 0.0,
            "cagr": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
        }

    df = daily_df.sort_values(by="date").copy()
    dates = pd.to_datetime(df["date"])

    # Calculate daily returns from compounded equity curve
    equity_series = df[equity_col].values
    daily_returns = np.zeros(max(len(equity_series) - 1, 0))
    for i in range(len(daily_returns)):
        prev_eq = equity_series[i]
        curr_eq = equity_series[i + 1]
        if prev_eq > 0.0:
            daily_returns[i] = (curr_eq / prev_eq) - 1.0
        else:
            daily_returns[i] = 0.0

    total_days = len(df)
    if total_days <= 1:
        return {
            "total_return": 0.0,
            "cagr": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
        }

    # Elapsed years
    calendar_days = (dates.max() - dates.min()).days
    years = max(calendar_days / 365.25, 1.0 / 252.0)

    # 1. Total Return
    final_equity = equity_series[-1]
    total_return = (final_equity / initial_capital) - 1.0

    # 2. CAGR
    cagr = (final_equity / initial_capital) ** (1.0 / years) - 1.0

    # 3. Sharpe Ratio (annualized, assuming 252 trading days/year)
    mean_ret = daily_returns.mean()
    std_ret = daily_returns.std(ddof=1)
    if std_ret > 1e-6:
        sharpe = (mean_ret / std_ret) * np.sqrt(252.0)
    else:
        sharpe = 0.0

    # 4. Sortino Ratio (annualized, downside deviation only)
    downside_returns = daily_returns[daily_returns < 0.0]
    if len(downside_returns) > 1:
        downside_std = downside_returns.std(ddof=1)
        if downside_std > 1e-6:
            sortino = (mean_ret / downside_std) * np.sqrt(252.0)
        else:
            sortino = 0.0
    else:
        sortino = 0.0

    # 5. Max Drawdown
    cum_max = np.maximum.accumulate(equity_series)
    # Prevent division by zero
    cum_max = np.where(cum_max == 0, 1.0, cum_max)
    drawdowns = (equity_series - cum_max) / cum_max
    max_dd = float(drawdowns.min())

    # 6. Calmar Ratio
    if abs(max_dd) > 1e-6:
        calmar = cagr / abs(max_dd)
    else:
        calmar = 0.0

    return {
        "total_return": float(total_return),
        "cagr": float(cagr),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_dd": float(max_dd),
        "calmar": float(calmar),
    }


def calculate_hit_rate(trades_df: pd.DataFrame) -> float:
    """Calculate the hit rate (win rate) of trades.

    Args:
        trades_df: DataFrame of trades containing 'pnl'.

    Returns:
        Winning trades count / total trades.
    """
    if trades_df.empty:
        return 0.0
    wins = (trades_df["pnl"] > 0).sum()
    return float(wins / len(trades_df))


def calculate_rolling_sharpe(
    daily_df: pd.DataFrame,
    window_days: int = 30,
    initial_capital: float = 100000.0,
    prefix: str = "model",
) -> pd.Series:
    """Calculate the rolling Sharpe ratio series over time.

    Args:
        daily_df: DataFrame containing P&L columns.
        window_days: Rolling window size.
        initial_capital: Initial capital allocated.
        prefix: Strategy prefix ('model' or 'baseline').

    Returns:
        Series containing the rolling Sharpe ratio values.
    """
    pnl_col = f"{prefix}_pnl"
    if daily_df.empty or pnl_col not in daily_df.columns:
        return pd.Series(dtype=float)

    df = daily_df.sort_values(by="date").copy()
    equity_col = f"{prefix}_equity"
    equity_series = df[equity_col].values

    # Calculate daily returns from compounded equity curve
    daily_returns_vals = np.zeros(len(equity_series))
    for i in range(1, len(equity_series)):
        prev_eq = equity_series[i - 1]
        curr_eq = equity_series[i]
        if prev_eq > 0.0:
            daily_returns_vals[i] = (curr_eq / prev_eq) - 1.0
        else:
            daily_returns_vals[i] = 0.0

    daily_returns = pd.Series(daily_returns_vals, index=df.index)

    rolling_mean = daily_returns.rolling(window=window_days, min_periods=5).mean()
    rolling_std = daily_returns.rolling(window=window_days, min_periods=5).std()

    rolling_sharpe = (rolling_mean / rolling_std) * np.sqrt(252.0)
    return rolling_sharpe.fillna(0.0)


def calculate_drawdown_series(
    daily_df: pd.DataFrame,
    prefix: str = "model",
) -> pd.Series:
    """Calculate the drawdown series (underwater equity curve percentage) over time.

    Args:
        daily_df: DataFrame containing equity columns.
        prefix: Strategy prefix ('model' or 'baseline').

    Returns:
        Series containing the drawdown values.
    """
    equity_col = f"{prefix}_equity"
    if daily_df.empty or equity_col not in daily_df.columns:
        return pd.Series(dtype=float)

    df = daily_df.sort_values(by="date").copy()
    equity_series = df[equity_col].values
    cum_max = np.maximum.accumulate(equity_series)
    cum_max = np.where(cum_max == 0, 1.0, cum_max)
    drawdowns = (equity_series - cum_max) / cum_max
    return pd.Series(drawdowns, index=df.index)
