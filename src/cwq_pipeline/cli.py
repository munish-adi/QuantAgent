"""Main command-line interface for running the quantitative trading pipeline."""

import argparse
import logging
import logging.config
import os
import sys
from datetime import datetime, timedelta
from typing import List

import pandas as pd
import yaml

from cwq_pipeline.database.db_manager import DBManager
from cwq_pipeline.features.cleaning import clean_trades
from cwq_pipeline.features.macro_features import compute_macro_features
from cwq_pipeline.features.time_features import (
    compute_time_features,
    validate_nse_session_hours,
)
from cwq_pipeline.ingestion.apify_macro_scraper import get_macro_events
from cwq_pipeline.ingestion.trade_log_loader import load_trade_logs
from cwq_pipeline.modeling.evaluate import evaluate_test_fold, save_fold_metrics
from cwq_pipeline.modeling.train import train_fold_models
from cwq_pipeline.modeling.walk_forward import WalkForwardSplitter
from cwq_pipeline.reporting.dashboard_server import serve_dashboard
from cwq_pipeline.reporting.report_builder import build_evaluation_report
from cwq_pipeline.strategy.matrix_generator import (
    generate_recommendation_matrix,
    plot_recommendation_heatmap,
)
from cwq_pipeline.strategy.portfolio_simulator import (
    plot_equity_curves,
    simulate_portfolio_returns,
)

logger = logging.getLogger("cli")


def load_config() -> dict:
    """Load config/pipeline.yaml configuration file."""
    config_path = "config/pipeline.yaml"
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_logging() -> None:
    """Setup logging using config/logging.yaml configuration."""
    logging_path = "config/logging.yaml"
    if os.path.exists(logging_path):
        with open(logging_path, "r") as f:
            log_config = yaml.safe_load(f)
            logging.config.dictConfig(log_config)
    else:
        logging.basicConfig(level=logging.INFO)


def run_ingest(config: dict) -> None:
    """Run Ingestion Phase: fetch macro calendar and load/simulate trades, save to database."""
    logger.info("Starting INGESTION phase...")
    db = DBManager(config["db_url"])
    db.init_db()
    db.clear_tables()

    # Define 180 days range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=180)

    # 1. Macro Calendar Scrape / Mock
    logger.info("Ingesting macroeconomic events...")
    macro_df = get_macro_events(start_date=start_date, end_date=end_date)
    db.save_dataframe(macro_df, "macro_events")

    # 2. Trade Log Loader / Jitter Simulation
    logger.info("Ingesting and simulating multi-account trade logs...")
    data_source_override = os.getenv("DATA_SOURCE", config.get("data_source", "live"))

    trades_df = load_trade_logs(
        file_path=os.getenv("TRADE_LOG_PATH"),
        data_source=data_source_override,
        symbols=config["symbols"],
        accounts_per_symbol=config["accounts_per_symbol"],
        start_date=start_date,
        end_date=end_date,
        seed=config["random_seed"],
        commission_bps=config["commission_bps"],
        slippage_bps=config["slippage_bps"],
        jitter_ms_range=config["fill_latency_jitter_ms"],
        min_holding_period_minutes=config.get("min_holding_period_minutes", 15.0),
    )
    db.save_dataframe(trades_df, "trades")
    logger.info("INGESTION phase complete.")


def run_features(config: dict) -> None:
    """Run Feature Engineering Phase: cleaning, time features, macro features, save feature matrix."""
    logger.info("Starting FEATURE ENGINEERING phase...")
    db = DBManager(config["db_url"])

    # 1. Fetch raw datasets from database
    trades_df = db.get_trades_df()
    macro_df = db.get_macro_events_df()

    if trades_df.empty:
        raise ValueError("No trades found in database. Run ingestion phase first.")

    # 2. Cleaning: account filtering and 500ms sliding trade deduplication
    logger.info("Cleaning and deduplicating trades...")
    cleaned_trades = clean_trades(
        trades_df,
        account_allow_list=None,  # keep all accounts or configure if needed
        dedup_window_ms=config["dedup_window_ms"],
    )

    # 3. Time Features & Market Hours Validation
    logger.info("Calculating time features and validating NSE session hours...")
    timed_trades = compute_time_features(cleaned_trades)

    # Strictly validate regular NSE sessions (09:15 - 15:30 IST)
    validate_nse_session_hours(timed_trades)

    # 4. Macro Proximity Features & merge_asof Join
    logger.info("Calculating macro proximity features...")
    feature_matrix = compute_macro_features(
        trades_df=timed_trades,
        macro_df=macro_df,
        blackout_window_minutes=config["blackout_window_minutes"],
        max_macro_proximity_minutes=config["max_macro_proximity_minutes"],
        merge_asof_tolerance_days=config["merge_asof_tolerance_days"],
    )

    # Save to SQLite table 'feature_matrix' and export Parquet
    logger.info("Saving quantitative feature matrix...")
    with db.engine.begin() as conn:
        feature_matrix.to_sql("feature_matrix", conn, if_exists="replace", index=False)

    os.makedirs("data/processed", exist_ok=True)
    feature_matrix.to_parquet("data/processed/feature_matrix.parquet", index=False)
    logger.info("FEATURE ENGINEERING phase complete.")


def run_modeling(config: dict) -> None:
    """Run Modeling Phase: Purged chronological Walk-Forward splits, model training, and OOS evaluation."""
    logger.info("Starting MODELING phase...")
    db = DBManager(config["db_url"])

    # Load feature matrix from database
    feature_matrix = pd.read_sql("SELECT * FROM feature_matrix", db.engine)
    feature_matrix["timestamp"] = pd.to_datetime(feature_matrix["timestamp"])
    feature_matrix["timestamp_ist"] = pd.to_datetime(feature_matrix["timestamp_ist"])

    # Define model features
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

    # Initialize walk forward splitter
    wf_config = config["walk_forward"]
    splitter = WalkForwardSplitter(
        train_days=wf_config["train_days"],
        test_days=wf_config["test_days"],
        step_days=wf_config["step_days"],
        embargo_hours=wf_config["embargo_hours"],
    )

    folds = list(splitter.split(feature_matrix))
    if len(folds) < wf_config["min_folds"]:
        raise ValueError(
            f"Folds count {len(folds)} is below the minimum threshold of {wf_config['min_folds']}. "
            "Verify walk-forward parameters or increase the duration of historical trade logs."
        )

    all_fold_preds = []
    all_fold_metrics = []

    # Iterate folds
    for fold_idx, (train_df, test_df) in enumerate(folds):
        # 1. Train pooled regression and classification models for this fold
        train_fold_models(
            train_df=train_df,
            fold_idx=fold_idx,
            feature_cols=feature_cols,
            seed=config["random_seed"],
        )

        # 2. Evaluate out-of-sample on test fold
        test_preds, fold_metrics = evaluate_test_fold(
            test_df=test_df,
            fold_idx=fold_idx,
            feature_cols=feature_cols,
        )

        all_fold_preds.append(test_preds)
        all_fold_metrics.append(fold_metrics)

    # 3. Concatenate and save predictions and metrics
    oos_predictions = pd.concat(all_fold_preds, ignore_index=True)
    with db.engine.begin() as conn:
        oos_predictions.to_sql(
            "oos_predictions", conn, if_exists="replace", index=False
        )

    os.makedirs("reports/metrics", exist_ok=True)
    oos_predictions.to_csv("reports/metrics/oos_predictions.csv", index=False)
    save_fold_metrics(all_fold_metrics, "reports/metrics/fold_metrics.csv")
    logger.info("MODELING phase complete.")


def run_strategy(config: dict) -> None:
    """Run Strategy Phase: pivot recommendations, save heatmaps, run portfolio returns simulation and plot."""
    logger.info("Starting STRATEGY phase...")
    DBManager(config["db_url"])

    # Load OOS predictions
    predictions_df = pd.read_csv("reports/metrics/oos_predictions.csv")
    predictions_df["timestamp"] = pd.to_datetime(predictions_df["timestamp"])

    # 1. Generate Heatmaps
    logger.info("Generating strategy heatmaps...")
    # Per symbol heatmaps
    for sym in config["symbols"]:
        piv_pnl, piv_sims, piv_mask = generate_recommendation_matrix(
            predictions_df,
            symbol=sym,
            min_trades_per_cell=config["min_trades_per_cell"],
        )
        plot_recommendation_heatmap(
            pivoted_pnl=piv_pnl,
            pivoted_sims=piv_sims,
            pivoted_mask=piv_mask,
            title=f"Optimal Strategy Selection Matrix - {sym}",
            output_path=f"reports/figures/strategy_matrix_heatmap_{sym}.png",
        )

    # Pooled aggregate heatmap
    agg_pnl, agg_sims, agg_mask = generate_recommendation_matrix(
        predictions_df, symbol=None, min_trades_per_cell=config["min_trades_per_cell"]
    )
    plot_recommendation_heatmap(
        pivoted_pnl=agg_pnl,
        pivoted_sims=agg_sims,
        pivoted_mask=agg_mask,
        title="Optimal Strategy Selection Matrix - Pooled Aggregate",
        output_path="reports/figures/strategy_matrix_heatmap_aggregate.png",
    )

    # 2. Portfolio Returns Simulation
    logger.info("Simulating portfolio equity curve compared against baseline...")
    # Choose first sim in grid as default baseline
    baseline_id = "sim_ma10_sl1.0_sz1"
    daily_returns = simulate_portfolio_returns(
        predictions_df=predictions_df,
        baseline_sim_id=baseline_id,
        capital_per_symbol=config["capital_per_symbol"],
    )

    daily_returns.to_csv("reports/metrics/daily_returns.csv", index=False)

    # Shaded lines for fold boundaries (extract distinct test start dates)
    fold_boundaries = sorted(
        predictions_df.groupby("fold_idx")["timestamp"].min().tolist()
    )

    plot_equity_curves(
        equity_df=daily_returns,
        fold_boundaries=fold_boundaries,
        output_path="reports/figures/equity_curve_comparison.png",
    )
    logger.info("STRATEGY phase complete.")


def run_report(config: dict) -> None:
    """Run Report Phase: build evaluations report and sync README block."""
    logger.info("Starting REPORT compilation phase...")
    build_evaluation_report(
        daily_returns_path="reports/metrics/daily_returns.csv",
        fold_metrics_path="reports/metrics/fold_metrics.csv",
        output_report_path="reports/evaluation_report.md",
        readme_path="README.md",
        capital_per_symbol=config["capital_per_symbol"],
        symbols_list=config["symbols"],
    )
    logger.info("REPORT compilation phase complete.")


def main(args: List[str] = sys.argv[1:]) -> int:
    setup_logging()

    parser = argparse.ArgumentParser(description="CrowdWisdom Quant Pipeline CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Single command runs
    subparsers.add_parser(
        "ingest-macro", help="Scrape/mock macro calendar events and save to DB"
    )
    subparsers.add_parser(
        "ingest-trades", help="Simulate/load trade logs and save to DB"
    )
    subparsers.add_parser(
        "build-features", help="Clean trade logs and build feature matrix"
    )
    subparsers.add_parser("train", help="Run walk-forward validation and train models")
    subparsers.add_parser(
        "generate-matrix", help="Pivot optimal recommendations and export heatmaps"
    )
    subparsers.add_parser(
        "simulate", help="Simulate portfolio return curves against baseline"
    )
    subparsers.add_parser(
        "report", help="Render final evaluation report and sync README results"
    )
    dash_parser = subparsers.add_parser(
        "dashboard", help="Start the interactive quant web dashboard"
    )
    dash_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to run the dashboard server on",
    )

    # Live scoring subcommand
    live_parser = subparsers.add_parser(
        "live-score", help="Run near-real-time model inference"
    )
    live_parser.add_argument(
        "--once", action="store_true", help="Run live inference once and exit"
    )

    # Workflow controller
    run_parser = subparsers.add_parser("run", help="Execute the pipeline stages")
    run_parser.add_argument(
        "--phase",
        choices=[
            "all",
            "scaffold",
            "ingest",
            "features",
            "modeling",
            "strategy",
            "report",
        ],
        default="all",
        help="Phase to run (default: all)",
    )

    parsed_args = parser.parse_args(args)

    try:
        config = load_config()
    except Exception as e:
        logger.error(f"Failed to load configurations: {e}")
        return 1

    cmd = parsed_args.command

    if cmd == "ingest-macro" or cmd == "ingest-trades":
        # Both require schema setup and database initialization
        run_ingest(config)
    elif cmd == "build-features":
        run_features(config)
    elif cmd == "train":
        run_modeling(config)
    elif cmd == "generate-matrix" or cmd == "simulate":
        run_strategy(config)
    elif cmd == "report":
        run_report(config)
    elif cmd == "dashboard":
        serve_dashboard(port=parsed_args.port)
    elif cmd == "live-score":
        from cwq_pipeline.live.live_scorer import run_live_scoring

        run_live_scoring(once=parsed_args.once)
    elif cmd == "run":
        phase = parsed_args.phase
        logger.info(f"Running pipeline with controller target: {phase}")
        db = DBManager(config["db_url"])
        db.init_db()
        config_snapshot = yaml.dump(config)

        try:
            db.log_pipeline_state("running", config_snapshot)
            if phase == "all":
                run_ingest(config)
                run_features(config)
                run_modeling(config)
                run_strategy(config)
                run_report(config)
            elif phase == "ingest":
                run_ingest(config)
            elif phase == "features":
                run_features(config)
            elif phase == "modeling":
                run_modeling(config)
            elif phase == "strategy":
                run_strategy(config)
            elif phase == "report":
                run_report(config)
            db.log_pipeline_state("completed", config_snapshot)
        except Exception as e:
            db.log_pipeline_state("failed", config_snapshot)
            logger.error(f"Pipeline target {phase} failed: {e}")
            raise

    logger.info("Pipeline command executed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
