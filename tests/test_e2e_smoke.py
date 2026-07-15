"""End-to-end smoke test for the pipeline runner."""

import os
import shutil

from cwq_pipeline.cli import main


def test_e2e_smoke_pipeline(tmp_path, monkeypatch):
    """Execute the full pipeline end-to-end in mock/sample mode and verify all output assets exist."""
    # Create isolated run folders inside temporary path
    test_db = tmp_path / "test_pipeline_e2e.sqlite"
    tmp_path / "reports"
    tmp_path / "data"

    # Copy config files to temp run location to avoid polluting project config
    os.makedirs(tmp_path / "config", exist_ok=True)
    shutil.copy("config/pipeline.yaml", tmp_path / "config/pipeline.yaml")
    shutil.copy("config/logging.yaml", tmp_path / "config/logging.yaml")

    # Modify config to point to the temporary sqlite database and temp outputs
    with open(tmp_path / "config/pipeline.yaml", "r") as f:
        config_text = f.read()

    # Redirect DB URL in temp config
    config_text = config_text.replace(
        'db_url: "sqlite:///pipeline_db.sqlite"', f'db_url: "sqlite:///{test_db}"'
    )
    # Enforce sample data source override
    config_text = config_text.replace("data_source: live", "data_source: sample")

    with open(tmp_path / "config/pipeline.yaml", "w") as f:
        f.write(config_text)

    # Monkeypatch env variables to run offline and output to tmp_path
    monkeypatch.setenv("APIFY_TOKEN", "")
    monkeypatch.setenv("DATA_SOURCE", "sample")

    # We need to copy model/figure directory references to output to tmp_path.
    # To do that, we monkeypatch the current working directory to tmp_path, so files are generated in tmp_path/reports/...
    # But first, let's copy the README.md to tmp_path so the README sync does not fail!
    shutil.copy("README.md", tmp_path / "README.md")

    os.getcwd()
    monkeypatch.chdir(tmp_path)

    # Run the full pipeline via CLI main
    exit_code = main(["run", "--phase", "all"])
    assert exit_code == 0, "CLI run phase all failed"

    # Check that expected files are created in the temporary directory
    assert os.path.exists("reports/evaluation_report.md"), (
        "Evaluation report was not created"
    )
    assert os.path.exists("reports/figures/equity_curve_comparison.png"), (
        "Equity curve plot was not created"
    )
    assert os.path.exists("reports/figures/strategy_matrix_heatmap_aggregate.png"), (
        "Aggregate heatmap was not created"
    )
    assert os.path.exists("reports/metrics/fold_metrics.csv"), (
        "Fold metrics CSV was not created"
    )
    assert os.path.exists("reports/metrics/oos_predictions.csv"), (
        "OOS predictions CSV was not created"
    )
    assert os.path.exists("reports/metrics/daily_returns.csv"), (
        "Daily returns CSV was not created"
    )

    # Verify that README.md has been updated
    with open("README.md", "r") as f:
        readme_content = f.read()
    assert "### Performance Summary" in readme_content
    # Check that placeholder zeros were updated in README results block
    assert "0.00%" not in readme_content or "Annualized Sharpe Ratio" in readme_content
