"""Unit tests for the strategy layer (matrix generation and portfolio simulation)."""

import pandas as pd

from cwq_pipeline.strategy.matrix_generator import generate_recommendation_matrix
from cwq_pipeline.strategy.portfolio_simulator import simulate_portfolio_returns


def test_generate_recommendation_matrix_ranking():
    """Verify that matrix selection ranks by P&L and masks cells below the threshold."""
    # Create sample predictions
    # We will have one cell (hour=10, weekday=1) with 15 trades (should not be masked)
    # We will have another cell (hour=11, weekday=2) with 5 trades (should be masked)
    data = []

    # Cell 1 (hour 10, weekday 1) - 15 trades
    # We have two simulations: sim_1 (better P&L) and sim_2 (worse P&L)
    for i in range(15):
        data.append(
            {
                "fold_idx": 0,
                "timestamp": pd.to_datetime("2026-01-05 10:00:00"),  # Monday
                "symbol": "NIFTY_50",
                "hour_of_day": 10,
                "weekday": 1,  # Tuesday in pandas dt (Monday is 0, Tuesday is 1)
                "simulation_id": "sim_1",
                "pred_pnl": 500.0,
                "pred_win_rate": 0.6,
                "pnl": 510.0,
            }
        )
        data.append(
            {
                "fold_idx": 0,
                "timestamp": pd.to_datetime("2026-01-05 10:00:00"),
                "symbol": "NIFTY_50",
                "hour_of_day": 10,
                "weekday": 1,
                "simulation_id": "sim_2",
                "pred_pnl": 200.0,
                "pred_win_rate": 0.5,
                "pnl": 190.0,
            }
        )

    # Cell 2 (hour 11, weekday 2) - 5 trades
    for i in range(5):
        data.append(
            {
                "fold_idx": 0,
                "timestamp": pd.to_datetime("2026-01-07 11:00:00"),  # Wednesday
                "symbol": "NIFTY_50",
                "hour_of_day": 11,
                "weekday": 2,
                "simulation_id": "sim_1",
                "pred_pnl": 400.0,
                "pred_win_rate": 0.55,
                "pnl": 410.0,
            }
        )

    predictions_df = pd.DataFrame(data)

    pivoted_pnl, pivoted_sims, pivoted_mask = generate_recommendation_matrix(
        predictions_df, symbol="NIFTY_50", min_trades_per_cell=10
    )

    # Verify grid shapes: 9 to 15 (7 rows), 0 to 4 (5 columns)
    assert pivoted_pnl.shape == (7, 5)

    # Verify Cell 1: optimal sim is sim_1 (predicted 500 > 200), not masked
    assert pivoted_sims.loc[10, 1] == "sim_1"
    assert pivoted_pnl.loc[10, 1] == 500.0
    assert not pivoted_mask.loc[10, 1]

    # Verify Cell 2: optimal sim is sim_1, but masked (5 trades < 10 threshold)
    assert pivoted_sims.loc[11, 2] == "sim_1"
    assert pivoted_mask.loc[11, 2]


def test_simulate_portfolio_returns():
    """Verify that portfolio returns simulate correctly against baseline."""
    # Create sample trades for 2 folds
    data = []

    # Fold 0
    # Monday 2026-01-05
    # Cell 10, 0: Model recommends sim_1 (pred_pnl 300) over sim_2 (pred_pnl 100)
    for sim in ["sim_ma10_sl1.0_sz1", "sim_ma20_sl1.0_sz1"]:
        pnl_val = 200.0 if sim == "sim_ma10_sl1.0_sz1" else 50.0
        pred_val = 300.0 if sim == "sim_ma10_sl1.0_sz1" else 100.0
        data.append(
            {
                "fold_idx": 0,
                "timestamp": pd.to_datetime("2026-01-05 10:00:00"),
                "symbol": "NIFTY_50",
                "hour_of_day": 10,
                "weekday": 0,
                "simulation_id": sim,
                "pred_pnl": pred_val,
                "pnl": pnl_val,
            }
        )

    predictions_df = pd.DataFrame(data)

    res = simulate_portfolio_returns(
        predictions_df,
        baseline_sim_id="sim_ma20_sl1.0_sz1",
        capital_per_symbol=100000.0,
    )

    # Check output structure
    assert "model_equity" in res.columns
    assert "baseline_equity" in res.columns
    assert "model_return" in res.columns

    # Verify model selected the better sim (sim_ma10_sl1.0_sz1, pnl 200)
    # Baseline selected sim_ma20_sl1.0_sz1 (pnl 50)
    # Total initial capital for 1 symbol = 100,000
    assert res["model_equity"].iloc[-1] == 100000.0 + 200.0
    assert res["baseline_equity"].iloc[-1] == 100000.0 + 50.0
