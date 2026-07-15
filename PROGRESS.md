# CrowdWisdom Quant Pipeline — Development Progress

This file serves as a chronological record of the pipeline implementation. No phase is marked done until `make test` passes successfully.

## Development Checklist

- [x] **Phase 1: Scaffold**
  - [x] Git setup, pyproject.toml, Makefile, configuration files, schema.sql
  - [x] Module skeleton tree & empty modules with typing/docstrings
  - [x] Running setup, linting, and first test run
- [x] **Phase 2: Ingestion & Database Layer**
  - [x] Implement SQLAlchemy database Models and Manager (`models.py`, `db_manager.py`)
  - [x] Implement offline mock macro event generator (`mock_macro_source.py`)
  - [x] Implement Apify calendar scraper (`apify_macro_scraper.py`)
  - [x] Implement multi-account, multi-permutation trade simulation and CSV loader (`trade_log_loader.py`)
  - [x] Write DB and loader unit tests
- [x] **Phase 3: Feature Engineering**
  - [x] Implement 500ms sliding trade deduplication (`cleaning.py`) conserving volume & P&L
  - [x] Implement IST-based time features and regular NSE session checks (`time_features.py`)
  - [x] Implement macro features: surprise, proximity, blackout windows, staleness (`macro_features.py`)
  - [x] Write feature engineering and leak/tz/session unit tests
- [x] **Phase 4: Modeling & Walk-Forward Validation**
  - [x] Implement Walk-Forward Splitter with purging and embargo hours (`walk_forward.py`)
  - [x] Implement pooled training (LightGBM/XGBoost native categorical symbol support) (`train.py`)
  - [x] Implement OOS validation metrics and save predictions (`evaluate.py`)
  - [x] Write walk-forward validation and circularity/leakage unit tests
- [x] **Phase 5: Strategy Layer**
  - [x] Implement recommendation matrix heatmap generator (`matrix_generator.py`)
  - [x] Implement portfolio returns out-of-sample simulation (`portfolio_simulator.py`)
  - [x] Write strategy layer unit tests
- [x] **Phase 6: Reporting & Auto-Sync**
  - [x] Implement performance calculation module (`metrics.py`)
  - [x] Implement Markdown/PDF report compilation (`report_builder.py`)
  - [x] Implement programmatic auto-sync of results to `README.md`
- [x] **Phase 7: Polish & Submission**
  - [x] Configure CI/CD YAML for GitHub Actions
  - [x] Write E2E smoke tests utilizing sample data
  - [x] Ensure test coverage exceeds 80%
  - [x] Draft demo video shot list (`scripts/record_demo.md`)
  - [x] Perform self-review and verify checklist
- [/] **Phase 8: Interactive Dashboard (Streamlit)**
  - [ ] Add Streamlit, Plotly, yfinance, apscheduler dependencies
  - [ ] Create dashboard framework and utils (data_access.py, charts.py)
  - [ ] Implement Overview, Calendar, Trade Logs, Walk-Forward folds, Strategy Matrix, and Equity Curve pages
- [/] **Phase 9: Near-Real-Time Live Scoring Mode**
  - [ ] Update SQLite schema to support pipeline state & live predictions
  - [ ] Implement yfinance data puller, feature engineering, and frozen-model inference
  - [ ] Add live-scoring page with banner warning, shadow tracking, and market-closed checks

## Build Notes & Log

### 2026-07-14
- Approved implementation plan to build Streamlit dashboard (Phase 8) and near-real-time live scoring mode (Phase 9).
- Initiated schema extensions and Streamlit setup.

### 2026-07-13
- Initiated repository scaffolding.
- Wrote `pyproject.toml`, `Makefile`, `.env.example`, `config/pipeline.yaml`, `config/logging.yaml`, `db/schema.sql`, and `PROGRESS.md`.
