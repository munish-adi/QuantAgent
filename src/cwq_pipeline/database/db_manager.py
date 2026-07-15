"""Database manager to handle database engine creation, sessions, and bulk ingestion."""

import logging
from contextlib import contextmanager
from typing import Generator

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from cwq_pipeline.database.models import Base

logger = logging.getLogger("db_manager")


class DBManager:
    """Manages database lifecycle and bulk operations."""

    def __init__(self, db_url: str) -> None:
        """Initialize the DBManager.

        Args:
            db_url: Connection string (e.g., sqlite:///pipeline_db.sqlite).
        """
        self.db_url = db_url
        self.engine = create_engine(self.db_url, echo=False)
        self.session_factory = sessionmaker(bind=self.engine)
        logger.info(f"Initialized DBManager with database URL: {self.db_url}")

    def init_db(self) -> None:
        """Create all tables in the schema if they do not exist."""
        logger.info("Initializing database schema...")
        Base.metadata.create_all(self.engine)
        logger.info("Database schema initialized successfully.")

    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        """Provide a transactional scope around a series of operations."""
        session = self.session_factory()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Transaction failed, rolled back: {e}")
            raise
        finally:
            session.close()

    def get_trades_df(self) -> pd.DataFrame:
        """Fetch all trades from the database as a Pandas DataFrame.

        Returns:
            DataFrame containing all trades.
        """
        logger.info("Fetching trades from database...")
        query = "SELECT * FROM trades"
        df = pd.read_sql(query, self.engine)
        # Parse datetime columns explicitly
        if not df.empty and "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def get_macro_events_df(self) -> pd.DataFrame:
        """Fetch all macro events from the database as a Pandas DataFrame.

        Returns:
            DataFrame containing all macro events.
        """
        logger.info("Fetching macro events from database...")
        query = "SELECT * FROM macro_events"
        df = pd.read_sql(query, self.engine)
        if not df.empty:
            if "event_time_utc" in df.columns:
                df["event_time_utc"] = pd.to_datetime(df["event_time_utc"])
            if "event_time_est" in df.columns:
                df["event_time_est"] = pd.to_datetime(df["event_time_est"])
        return df

    def save_dataframe(self, df: pd.DataFrame, table_name: str) -> None:
        """Bulk save a Pandas DataFrame to a database table.

        Args:
            df: DataFrame to save.
            table_name: Target table name ('trades' or 'macro_events').
        """
        if df.empty:
            logger.warning(f"Attempted to save empty DataFrame to {table_name}.")
            return

        logger.info(f"Saving {len(df)} rows to table '{table_name}'...")
        with self.engine.begin() as conn:
            df.to_sql(table_name, conn, if_exists="append", index=False)
        logger.info(f"Successfully saved to '{table_name}'.")

    def clear_tables(self) -> None:
        """Delete all data from tables."""
        logger.info("Clearing all data from database tables...")
        with self.session_scope() as session:
            session.execute(Base.metadata.tables["trades"].delete())
            session.execute(Base.metadata.tables["macro_events"].delete())
            if "pipeline_states" in Base.metadata.tables:
                session.execute(Base.metadata.tables["pipeline_states"].delete())
            if "live_predictions" in Base.metadata.tables:
                session.execute(Base.metadata.tables["live_predictions"].delete())
        logger.info("Tables cleared.")

    def log_pipeline_state(self, status: str, config_snapshot: str) -> None:
        """Log the current state and parameters snapshot of a pipeline run.

        Args:
            status: Status of the run (running, completed, failed).
            config_snapshot: YAML string of configuration parameters.
        """
        import datetime

        from cwq_pipeline.database.models import PipelineState

        logger.info(f"Logging pipeline state: status={status}")
        with self.session_scope() as session:
            state = PipelineState(
                last_run_timestamp=datetime.datetime.utcnow(),
                status=status,
                config_snapshot=config_snapshot,
            )
            session.add(state)

    def get_latest_pipeline_state(self) -> dict:
        """Get the latest pipeline execution status.

        Returns:
            Dictionary containing latest timestamp, status, and config snapshot (or default values).
        """
        query = "SELECT * FROM pipeline_states ORDER BY id DESC LIMIT 1"
        try:
            df = pd.read_sql(query, self.engine)
            if not df.empty:
                row = df.iloc[0]
                return {
                    "last_run_timestamp": pd.to_datetime(row["last_run_timestamp"]),
                    "status": row["status"],
                    "config_snapshot": row["config_snapshot"],
                }
        except Exception as e:
            logger.warning(f"Failed to fetch latest pipeline state: {e}")

        return {
            "last_run_timestamp": None,
            "status": "never_run",
            "config_snapshot": "",
        }
