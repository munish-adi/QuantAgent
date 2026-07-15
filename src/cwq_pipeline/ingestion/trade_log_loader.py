"""Loads and generates historical trade logs with simulation features for multi-account testing."""

import logging
from datetime import datetime, time, timedelta
from typing import List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

logger = logging.getLogger("trade_log_loader")


def generate_synthetic_trades(
    symbols: List[str],
    accounts_per_symbol: int,
    start_date: datetime,
    end_date: datetime,
    seed: int = 42,
    commission_bps: float = 3.0,
    slippage_bps: float = 5.0,
    jitter_ms_range: List[int] = [0, 800],
    min_holding_period_minutes: float = 15.0,
) -> pd.DataFrame:
    """Generate synthetic trading logs for testing and local runs.

    Trades are simulated strictly within the NSE regular trading window (09:15 - 15:30 IST)
    on weekdays. Timestamps are localized to Asia/Kolkata first, then stored in UTC.

    Args:
        symbols: List of trading symbols.
        accounts_per_symbol: Number of accounts per symbol.
        start_date: Start date.
        end_date: End date.
        seed: Random seed.
        commission_bps: Commission in basis points.
        slippage_bps: Slippage in basis points.
        jitter_ms_range: Jitter range [min_ms, max_ms] for execution latencies.
        min_holding_period_minutes: Min holding buffer to suppress noise/overtrading.

    Returns:
        DataFrame of generated trades.
    """
    logger.info("Generating synthetic trade logs...")
    np.random.seed(seed)

    # Timezones
    ist_tz = ZoneInfo("Asia/Kolkata")
    utc_tz = ZoneInfo("UTC")

    # Define strategy permutations
    permutations = [
        "sim_ma10_sl0.5_sz1",
        "sim_ma20_sl0.5_sz1",
        "sim_ma10_sl1.0_sz1",
        "sim_ma20_sl1.0_sz1",
        "sim_ma10_sl0.5_sz2",
        "sim_ma20_sl0.5_sz2",
    ]

    # Add default baselines if missing
    for base_id in ["sim_ma10_sl1.0_sz1"]:
        if base_id not in permutations:
            permutations.append(base_id)

    trades = []
    current_date = start_date.date()
    end_date_only = end_date.date()

    # Create account IDs
    accounts = []
    for sym in symbols:
        for a_idx in range(accounts_per_symbol):
            accounts.append(f"acct_{sym.lower()}_{a_idx + 1:03d}")

    # Walk through each day
    while current_date <= end_date_only:
        # Weekdays only (0 = Monday, 4 = Friday)
        if current_date.weekday() < 5:
            # Generate 2-5 trades per day for each account & permutation
            for acct in accounts:
                sym = "_".join(acct.split("_")[1:-1]).upper()  # Extract symbol name

                for sim_id in permutations:
                    num_trades = np.random.randint(1, 4)  # 1 to 3 trades
                    candidates = []
                    for _ in range(num_trades):
                        # Random hour between 09:15 and 15:29 IST
                        trade_hour = np.random.randint(9, 16)
                        if trade_hour == 9:
                            trade_minute = np.random.randint(15, 60)
                        elif trade_hour == 15:
                            trade_minute = np.random.randint(0, 30)
                        else:
                            trade_minute = np.random.randint(0, 60)

                        trade_second = np.random.randint(0, 60)
                        trade_microsecond = np.random.randint(0, 1000000)

                        # Create time in IST timezone
                        ist_time = time(
                            trade_hour,
                            trade_minute,
                            trade_second,
                            trade_microsecond,
                        )
                        ist_dt = datetime.combine(current_date, ist_time, tzinfo=ist_tz)

                        # Add latency jitter
                        jitter_ms = np.random.randint(
                            jitter_ms_range[0], jitter_ms_range[1] + 1
                        )
                        ist_dt = ist_dt + timedelta(milliseconds=jitter_ms)

                        # Check if jitter pushed it out of market hours, clip if so
                        market_close = datetime.combine(
                            current_date, time(15, 30), tzinfo=ist_tz
                        )
                        if ist_dt > market_close:
                            ist_dt = market_close - timedelta(
                                milliseconds=np.random.randint(1, 100)
                            )

                        # Convert to UTC
                        utc_dt = ist_dt.astimezone(utc_tz)

                        direction = "BUY" if np.random.rand() > 0.5 else "SELL"
                        quantity = float(np.random.choice([10, 50, 100, 200]))

                        # Base price simulation
                        base_price = {
                            "NIFTY_50": 22000.0,
                            "RELIANCE": 2500.0,
                            "TCS": 3800.0,
                            "INFY": 1500.0,
                            "HDFCBANK": 1400.0,
                        }.get(sym, 1000.0)

                        # Add random price drift around base
                        price = float(
                            np.round(base_price * (1 + np.random.normal(0, 0.02)), 2)
                        )

                        # Simulate gross P&L (some configurations perform slightly better)
                        # Let sim_ma10_sl0.5_sz2 have a slightly positive edge
                        edge = 0.0005 if sim_id == "sim_ma10_sl0.5_sz2" else -0.0002
                        price_change_pct = np.random.normal(edge, 0.015)
                        gross_pnl = quantity * price * price_change_pct

                        # Calculate transaction costs
                        notional = quantity * price
                        comm_cost = notional * (commission_bps / 10000.0)
                        slip_cost = notional * (slippage_bps / 10000.0)
                        txn_costs = comm_cost + slip_cost

                        # P&L = gross_pnl - transaction_costs
                        pnl = float(np.round(gross_pnl - txn_costs, 2))

                        candidates.append(
                            (
                                utc_dt,
                                direction,
                                quantity,
                                price,
                                pnl,
                            )
                        )

                    # Sort candidates by time and apply holding period suppression
                    candidates.sort(key=lambda x: x[0])
                    last_exit_time = None
                    for cand in candidates:
                        cand_time = cand[0]
                        if last_exit_time is not None:
                            diff_mins = (cand_time - last_exit_time).total_seconds() / 60.0
                            if diff_mins < min_holding_period_minutes:
                                continue

                        trades.append(
                            {
                                "timestamp": cand[0].replace(tzinfo=None),
                                "account_id": acct,
                                "symbol": sym,
                                "direction": cand[1],
                                "quantity": cand[2],
                                "price": cand[3],
                                "pnl": cand[4],
                                "simulation_id": sim_id,
                            }
                        )
                        last_exit_time = cand_time

        current_date += timedelta(days=1)

    df = pd.DataFrame(trades)
    logger.info(f"Generated {len(df)} synthetic trade records.")
    return df


def load_trade_logs(
    file_path: Optional[str] = None,
    data_source: str = "live",
    symbols: List[str] = None,
    accounts_per_symbol: int = 3,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    seed: int = 42,
    commission_bps: float = 3.0,
    slippage_bps: float = 5.0,
    jitter_ms_range: List[int] = [0, 800],
    min_holding_period_minutes: float = 15.0,
) -> pd.DataFrame:
    """Load trade logs from a file or generate synthetic logs based on settings.

    Args:
        file_path: Optional path to trade CSV/Parquet log file.
        data_source: Overriding flag ('live' vs 'sample').
        symbols: List of symbols.
        accounts_per_symbol: Accounts count.
        start_date: Start datetime.
        end_date: End datetime.
        seed: Random seed.
        commission_bps: Commission in bps.
        slippage_bps: Slippage in bps.
        jitter_ms_range: Latency jitter in ms.
        min_holding_period_minutes: Min holding buffer.

    Returns:
        DataFrame containing trade logs.
    """
    if symbols is None:
        symbols = ["NIFTY_50", "RELIANCE", "TCS", "INFY", "HDFCBANK"]

    if start_date is None:
        start_date = datetime.now() - timedelta(days=180)
    if end_date is None:
        end_date = datetime.now()

    # Use sample data generator if explicitly requested or if no file is provided
    if data_source == "sample" or not file_path:
        logger.info(
            f"Loading trades in '{data_source}' source mode (generating mock trades)."
        )
        return generate_synthetic_trades(
            symbols=symbols,
            accounts_per_symbol=accounts_per_symbol,
            start_date=start_date,
            end_date=end_date,
            seed=seed,
            commission_bps=commission_bps,
            slippage_bps=slippage_bps,
            jitter_ms_range=jitter_ms_range,
            min_holding_period_minutes=min_holding_period_minutes,
        )

    # Otherwise, read the file
    logger.info(f"Reading trade logs from file: {file_path}")
    if file_path.endswith(".parquet"):
        df = pd.read_parquet(file_path)
    else:
        df = pd.read_csv(file_path)

    # Verify standard columns
    req_cols = [
        "timestamp",
        "account_id",
        "symbol",
        "direction",
        "quantity",
        "price",
        "pnl",
        "simulation_id",
    ]
    for col in req_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required trade log column: {col}")

    # Standardize timezones to naive UTC datetimes
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if df["timestamp"].dt.tzinfo is not None:
        df["timestamp"] = df["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)

    return df
