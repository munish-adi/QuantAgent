# Quantitative Pipeline Demo Video — Shot List & Script

**Duration:** ~3–5 minutes
**Target Audience:** Quantitative Engineering Hiring Team / Gilad (CEO)

---

## Shot List & Script

### Scene 1: Introduction & Architecture (0:00 - 0:45)
*   **Visual:** Show the repository root structure and `README.md` containing the Mermaid architecture diagram.
*   **Audio/Narrative:** 
    > "Hi, I'm presenting the CrowdWisdom Quant Pipeline. The system is designed to dynamically optimize strategy selection per hour and weekday slot by training cross-sectional walk-forward models and comparing expected expected P&L. I'll walk you through the end-to-end execution of this pipeline."

### Scene 2: Scaffold, Setup & Configuration (0:45 - 1:15)
*   **Visual:** Show the `config/pipeline.yaml` configuration file and explain the parameters (e.g. `random_seed: 42`, `embargo_hours: 2`, `min_folds: 10`).
*   **Audio/Narrative:** 
    > "Everything in the pipeline is parameter-driven via this YAML configuration file. Reproducibility is pinned using seed 42. Setting up the environment is fully automated using `make setup`, which installs all pinned dependencies in editable mode."

### Scene 3: Data Ingestion & Database Population (1:15 - 2:00)
*   **Visual:** Terminal showing execution of `python -m cwq_pipeline.cli ingest-macro` and `ingest-trades`. Open a DB browser or execute a select query to show records in the `trades` and `macro_events` tables.
*   **Audio/Narrative:** 
    > "First, we run the ingestion phase. If `APIFY_TOKEN` is unset, the system logs a warning and falls back to our robust mock macro calendar generator. Fills are loaded and simulated across 3 accounts per symbol, accounting for basis point commissions, slippage, and latency jitter before writing directly to SQLite."

### Scene 4: Feature Engineering & Cleaning (2:00 - 2:45)
*   **Visual:** Terminal showing `python -m cwq_pipeline.cli build-features`. Code view showing the VWAP sliding deduplication inside `src/cwq_pipeline/features/cleaning.py`.
*   **Audio/Narrative:** 
    > "Next is feature engineering. We run a rolling 500ms sliding trade deduplication that consolidates multiple fills and conserves total quantity and P&L. Time features are calculated in IST, and we run session-boundary checks rejecting any weekend or out-of-bounds trades. Finally, a merge_asof backward and forward join builds macro proximity features with zero look-ahead bias."

### Scene 5: Model Training & Out-of-Sample Walk-Forward splits (2:45 - 3:30)
*   **Visual:** Terminal showing `python -m cwq_pipeline.cli train`. Show logs indicating models training over 22 folds.
*   **Audio/Narrative:** 
    > "Now we trigger model training. We implement a rigorous Purged Walk-Forward splitter with a 2-hour embargo gap. For each fold, we run a nested validation split to select the winning estimator between XGBoost and LightGBM. Symbols and simulations are treated as native categorical features. Model weights are serialized to reports/models/, and OOS statistics are logged."

### Scene 6: Heatmaps & Portfolio Return Simulation (3:30 - 4:15)
*   **Visual:** Show the output charts `reports/figures/strategy_matrix_heatmap_aggregate.png` and `reports/figures/equity_curve_comparison.png`.
*   **Audio/Narrative:** 
    > "The strategy layer pivots out-of-sample predictions, ranking permutations strictly on predicted expected P&L. Cells with thin data are grayed out. The simulator models an out-of-sample portfolio against a fixed baseline. We see here the capital-weighted equity curve comparison, which demonstrates our model outperforming the baseline."

### Scene 7: Evaluation Report & README Auto-Sync (4:15 - 5:00)
*   **Visual:** Show the compiled `reports/evaluation_report.md` and the root `README.md` to highlight the synced quantitative results table.
*   **Audio/Narrative:** 
    > "Finally, the report compilation phase aggregates all Sharpe, Sortino, and Max Drawdown metrics across folds, generating our evaluation report and programmatically syncing the results table in the main README.md. This completes the quantitative intern take-home pipeline. Thank you!"
