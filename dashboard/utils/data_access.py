import os
import sqlite3

import pandas as pd
import streamlit as st
import yaml

DB_PATH = "pipeline_db.sqlite"


@st.cache_data
def load_config() -> dict:
    """Load configuration from config/pipeline.yaml."""
    if not os.path.exists("config/pipeline.yaml"):
        return {}
    with open("config/pipeline.yaml", "r") as f:
        return yaml.safe_load(f)


def get_db_connection():
    """Establish a direct sqlite3 connection."""
    return sqlite3.connect(DB_PATH)


@st.cache_data(ttl=60)
def fetch_pipeline_state() -> dict:
    """Fetch the latest pipeline run status and configuration snapshot."""
    if not os.path.exists(DB_PATH):
        return {
            "status": "never_run",
            "last_run_timestamp": "None",
            "config_snapshot": "",
        }

    conn = get_db_connection()
    try:
        df = pd.read_sql("SELECT * FROM pipeline_states ORDER BY id DESC LIMIT 1", conn)
        if not df.empty:
            row = df.iloc[0]
            return {
                "status": row["status"],
                "last_run_timestamp": row["last_run_timestamp"],
                "config_snapshot": row["config_snapshot"],
            }
    except Exception:
        pass
    finally:
        conn.close()

    return {"status": "never_run", "last_run_timestamp": "None", "config_snapshot": ""}


@st.cache_data(ttl=300)
def fetch_trades(limit: int = 1000) -> pd.DataFrame:
    """Fetch raw trades from the database."""
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
    conn = get_db_connection()
    try:
        df = pd.read_sql(
            f"SELECT * FROM trades ORDER BY timestamp DESC LIMIT {limit}", conn
        )
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    except Exception:
        return pd.DataFrame()
    finally:
        conn.close()


@st.cache_data(ttl=300)
def fetch_macro_events() -> pd.DataFrame:
    """Fetch all macro calendar events from the database."""
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
    conn = get_db_connection()
    try:
        df = pd.read_sql(
            "SELECT * FROM macro_events ORDER BY event_time_utc DESC", conn
        )
        if not df.empty:
            df["event_time_utc"] = pd.to_datetime(df["event_time_utc"])
            df["event_time_est"] = pd.to_datetime(df["event_time_est"])
        return df
    except Exception:
        return pd.DataFrame()
    finally:
        conn.close()


@st.cache_data(ttl=300)
def fetch_fold_metrics() -> pd.DataFrame:
    """Fetch the fold performance metrics."""
    fold_csv = "reports/metrics/fold_metrics.csv"
    if os.path.exists(fold_csv):
        return pd.read_csv(fold_csv)
    return pd.DataFrame()


@st.cache_data(ttl=120)
def fetch_daily_returns() -> pd.DataFrame:
    """Fetch daily returns for equity curve comparison."""
    returns_csv = "reports/metrics/daily_returns.csv"
    if os.path.exists(returns_csv):
        return pd.read_csv(returns_csv)
    return pd.DataFrame()


@st.cache_data(ttl=300)
def fetch_oos_predictions() -> pd.DataFrame:
    """Fetch out-of-sample predictions dataframe."""
    predictions_csv = "reports/metrics/oos_predictions.csv"
    if os.path.exists(predictions_csv):
        df = pd.read_csv(predictions_csv)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    return pd.DataFrame()


@st.cache_data(ttl=15)
def fetch_live_predictions(limit: int = 100) -> pd.DataFrame:
    """Fetch recent live near-real-time predictions from database."""
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
    conn = get_db_connection()
    try:
        df = pd.read_sql(
            f"SELECT * FROM live_predictions ORDER BY timestamp DESC LIMIT {limit}",
            conn,
        )
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    except Exception:
        return pd.DataFrame()
    finally:
        conn.close()
