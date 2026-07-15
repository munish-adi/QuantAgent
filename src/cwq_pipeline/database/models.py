"""SQLAlchemy ORM model definitions for the database layer."""

from sqlalchemy import Column, DateTime, Float, Integer, String
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class MacroEvent(Base):
    """SQLAlchemy model representing a macroeconomic event."""

    __tablename__ = "macro_events"

    event_id = Column(String, primary_key=True)
    event_name = Column(String, nullable=False)
    category = Column(String)
    event_time_utc = Column(DateTime, nullable=False, index=True)
    event_time_est = Column(DateTime, nullable=False)
    actual = Column(Float)
    forecast = Column(Float)
    previous = Column(Float)
    surprise = Column(Float)
    surprise_z = Column(Float)

    def __repr__(self) -> str:
        return f"<MacroEvent(id={self.event_id}, name={self.event_name}, time_utc={self.event_time_utc})>"


class Trade(Base):
    """SQLAlchemy model representing a trade execution record."""

    __tablename__ = "trades"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    account_id = Column(String, nullable=False, index=True)
    symbol = Column(String, nullable=False, index=True)
    direction = Column(String, nullable=False)
    quantity = Column(Float, nullable=False)
    price = Column(Float, nullable=False)
    pnl = Column(Float, nullable=False)
    simulation_id = Column(String, nullable=False, index=True)

    def __repr__(self) -> str:
        return (
            f"<Trade(id={self.id}, time={self.timestamp}, sym={self.symbol}, "
            f"qty={self.quantity}, pnl={self.pnl}, sim={self.simulation_id})>"
        )


class PipelineState(Base):
    """SQLAlchemy model representing the pipeline execution status and parameters configuration."""

    __tablename__ = "pipeline_states"

    id = Column(Integer, primary_key=True, autoincrement=True)
    last_run_timestamp = Column(DateTime, nullable=False)
    status = Column(String, nullable=False)
    config_snapshot = Column(String, nullable=False)

    def __repr__(self) -> str:
        return f"<PipelineState(id={self.id}, time={self.last_run_timestamp}, status={self.status})>"


class LivePrediction(Base):
    """SQLAlchemy model representing a near-real-time model inference recommendation."""

    __tablename__ = "live_predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    symbol = Column(String, nullable=False, index=True)
    recommended_sim_id = Column(String, nullable=False)
    predicted_pnl = Column(Float, nullable=False)
    confidence = Column(
        Float, nullable=False
    )  # Win probability (classification prediction)
    last_macro_event_name = Column(String)
    minutes_since_last_macro = Column(Float)
    realized_pnl = Column(
        Float, nullable=True
    )  # Populated via shadow tracking once actual returns close

    def __repr__(self) -> str:
        return (
            f"<LivePrediction(id={self.id}, time={self.timestamp}, sym={self.symbol}, "
            f"rec_sim={self.recommended_sim_id}, predicted_pnl={self.predicted_pnl})>"
        )
