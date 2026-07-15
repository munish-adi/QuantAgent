-- Schema initialization for CrowdWisdom Quant Pipeline

DROP TABLE IF EXISTS macro_events;
CREATE TABLE macro_events (
    event_id TEXT PRIMARY KEY,
    event_name TEXT NOT NULL,
    category TEXT,
    event_time_utc TIMESTAMP NOT NULL,
    event_time_est TIMESTAMP NOT NULL,
    actual REAL,
    forecast REAL,
    previous REAL,
    surprise REAL,
    surprise_z REAL
);

CREATE INDEX idx_macro_events_time ON macro_events(event_time_utc);

DROP TABLE IF EXISTS trades;
CREATE TABLE trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TIMESTAMP NOT NULL,
    account_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    quantity REAL NOT NULL,
    price REAL NOT NULL,
    pnl REAL NOT NULL,
    simulation_id TEXT NOT NULL
);

CREATE INDEX idx_trades_composite ON trades(timestamp, account_id, symbol);
CREATE INDEX idx_trades_sim ON trades(simulation_id);
