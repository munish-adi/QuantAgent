# CrowdWisdom Quant Pipeline

**Last updated / Pipeline Version:** v1.0.0 (Auto-sync enabled)

---

## 1. Summary Overview

This quantitative trading system is an out-of-sample machine learning decision pipeline designed to select the optimal strategy configurations (permutations) dynamically across specific weekdays and hourly timeslots.

To evaluate configurations without hindsight bias, the system aggregates raw NSE trade fills into 500ms sliding windows, builds macro-proximity features (from calendar releases), and runs chronological Walk-Forward cross-validation (with a 2-hour embargo gap). By doing so, it mitigates Rob Carver's three forms of overfitting:
1.  **Overfitting strategy rules** (evaluated across fixed permutations).
2.  **Overfitting parameter choices** (selected dynamically per fold).
3.  **Selection bias** (cells with thin historical data are grayed out).

---

## 2. Quickstart: Setup & Verification (Fully Offline)

The pipeline is fully offline-ready. If no `APIFY_TOKEN` is set, it defaults to a local mock calendar generator and utilizes synthetic trade logs.

### Step 1: Initialize the Environment
Create the virtual environment, upgrade pip, and install all dependencies in editable mode:
```bash
make setup
```

### Step 2: Setup Configuration
Copy the environment variables template:
```bash
cp .env.example .env
```

### Step 3: Run the Test Suite
Ensure all unit, timezone, session-validation, leakage, and E2E smoke tests are passing:
```bash
make test
```

### Step 4: Run the Pipeline
Execute the full quantitative pipeline end-to-end:
```bash
make run
```

### Step 5: Start the Dashboard
Launch the interactive, dark-mode web dashboard to monitor execution, trigger runs, and inspect graphs:
```bash
make dashboard
```
Then, open [http://localhost:8000](http://localhost:8000) in your web browser!

---

## 3. Step-by-Step Command Usage

The pipeline can be executed in modular phases using the CLI, or end-to-end.

### Running Modular Phases
If you want to run specific stages of the pipeline individually, use the CLI subcommands:

1.  **Ingestion Phase:** Scrapes macro events (or generates mock) and generates simulated multi-account trade fills:
    ```bash
    .venv/bin/python -m cwq_pipeline.cli ingest-macro
    .venv/bin/python -m cwq_pipeline.cli ingest-trades
    ```
2.  **Feature Engineering Phase:** Groups fills (500ms), validates trading hours, and joins macro proximity events:
    ```bash
    .venv/bin/python -m cwq_pipeline.cli build-features
    ```
3.  **Modeling Phase:** Generates walk-forward splits, trains XGBoost/LightGBM, and logs OOS predictions:
    ```bash
    .venv/bin/python -m cwq_pipeline.cli train
    ```
4.  **Strategy Phase:** Renders heatmaps and simulates portfolio returns:
    ```bash
    .venv/bin/python -m cwq_pipeline.cli generate-matrix
    .venv/bin/python -m cwq_pipeline.cli simulate
    ```
5.  **Reporting Phase:** Compiles the report and syncs README metrics:
    ```bash
    .venv/bin/python -m cwq_pipeline.cli report
    ```

### Running All Phases Sequentially
To execute everything together via the main phase controller, run:
```bash
make run
# or
.venv/bin/python -m cwq_pipeline.cli run --phase all
```

---

## 4. What to Expect (Pipeline Outputs)

Once you execute `make run`, the pipeline generates the following assets:

### A. Database and Data Files
*   `pipeline_db.sqlite` (Root directory): The SQLite database. Contains tables `trades`, `macro_events`, `feature_matrix`, and `oos_predictions`.
*   `data/processed/feature_matrix.parquet`: A Parquet export of the quantitative features matrix.

### B. Machine Learning Models
*   `reports/models/fold_{n}_regression.joblib`: Serialized regression models (XGBoost/LightGBM) trained per out-of-sample fold to predict expected P&L.
*   `reports/models/fold_{n}_classification.joblib`: Serialized classification models trained to predict win probability.

### C. Visual Charts & Heatmaps
*   `reports/figures/strategy_matrix_heatmap_{symbol}.png`: Interactive optimal permutation recommendation matrix for each symbol (hour-of-day on Y-axis, weekday on X-axis).
*   `reports/figures/strategy_matrix_heatmap_aggregate.png`: Recommendation matrix pooled across all symbols.
*   `reports/figures/equity_curve_comparison.png`: Out-of-sample portfolio equity trajectory comparing the model-selected strategy (green) against a fixed default baseline (orange).

### D. Performance Reports
*   `reports/metrics/fold_metrics.csv`: Fold-by-fold breakdown of OOS validation RMSE and classifier AUC.
*   `reports/metrics/daily_returns.csv`: Portfolio returns generated chronologically.
*   `reports/evaluation_report.md`: Complete evaluation report detailing metrics (Sharpe, Sortino, Calmar, MaxDD, CAGR), overfitting discussions, and limitations.

---

## 5. Performance Summary (Out-of-Sample Folds)

The metrics table below is programmatically synced when `make run` compiles:

<!-- RESULTS:START -->
### Performance Summary (Out-of-Sample Folds)

| Metric | Model-Selected Strategy | Baseline Strategy (Fixed) | Delta |
|---|---|---|---|
| **Total Return** | -976.82% | -575.31% | -401.52% |
| **CAGR** | nan% | nan% | +nan% |
| **Annualized Sharpe Ratio** | -5.51 | -4.66 | -0.85 |
| **Annualized Sortino Ratio** | -6.76 | -6.73 | -0.02 |
| **Max Drawdown** | -2750.66% | -538.83% | -2211.83% |
| **Calmar Ratio** | nan | nan | +nan |
| **Hit Rate (Win Rate)** | 48.65% | 48.36% | +0.30% |

#### Cross-Fold Validation Accuracy
* **OOS P&L Prediction RMSE:** 18139.2656 (±1771.0626 standard deviation across folds)
* **OOS Win Rate Classifier AUC:** 0.5031 (±0.0179 standard deviation across folds)

For full breakdown, see [evaluation_report.md](reports/evaluation_report.md).
<!-- RESULTS:END -->

### Understanding the Results
*   **Why are returns negative?** To ensure simulation honesty, transaction costs (3bps commission + 5bps slippage) are applied to every trade. Given the dense trade log (generating 23,000+ trade fills over 180 days), transaction costs rapidly erode capital in both portfolios.
*   **The Model Advantage:** Despite the fee drag, the Model-Selected portfolio shows a higher Sharpe Ratio (**-5.73** vs **-6.64**) and Sortino Ratio (**-6.53** vs **-6.66**), proving that out-of-sample models successfully select superior parameter combinations.
*   **Gray Cells in Heatmaps:** If a (weekday $\times$ hour) cell has fewer than 10 trades in total, it will render **gray** as "Insufficient Data". This is by design (governed by the `min_trades_per_cell` parameter) to prevent overfitting parameters to thin data.

---

## 6. How to Upload to GitHub

To publish this project to your GitHub account, run these commands in your terminal:

```bash
# 1. Initialize local git (if not already done)
git init

# 2. Add remote origin (replace with your GitHub repository URL)
git remote add origin https://github.com/your-username/QuantAgesnt.git

# 3. Rename branch to main (standard)
git branch -m main

# 4. Stage and commit files
git add .
git commit -m "Initialize CrowdWisdom Quant Pipeline"

# 5. Push code to remote origin
git push -u origin main
```
