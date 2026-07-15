import pandas as pd
import streamlit as st

from dashboard.utils.charts import build_equity_comparison
from dashboard.utils.data_access import (
    fetch_daily_returns,
    fetch_oos_predictions,
    load_config,
)

st.set_page_config(page_title="Portfolio Equity Curves", page_icon="💰", layout="wide")

st.title("Out-of-Sample Portfolio Return Curve & Drawdowns")

returns_df = fetch_daily_returns()
preds_df = fetch_oos_predictions()
config = load_config()

if returns_df.empty or preds_df.empty:
    st.info("No daily returns data found. Run the strategy simulation phase first.")
else:
    capital_per_symbol = config.get("capital_per_symbol", 100000.0)
    symbols = preds_df["symbol"].unique().tolist()

    # Selector for individual symbol vs aggregate
    st.subheader("Toggle Curve View Mode")
    view_mode = st.selectbox(
        "Select Curve Focus:",
        ["Capital-Weighted Aggregate Portfolio"] + sorted(symbols),
    )

    # Determine fold boundaries for shading (extract minimum test date of each fold)
    fold_boundaries = sorted(preds_df.groupby("fold_idx")["timestamp"].min().tolist())

    if view_mode == "Capital-Weighted Aggregate Portfolio":
        st.write(
            "Displaying aggregate capital-weighted portfolio performance across all 5 instruments:"
        )
        fig = build_equity_comparison(returns_df, fold_boundaries)
        st.plotly_chart(fig, use_container_width=True)
    else:
        # Construct daily returns for the selected symbol dynamically
        st.write(f"Displaying performance for symbol focus: **{view_mode}**")

        sym_preds = preds_df[preds_df["symbol"] == view_mode].copy()
        sym_preds["date"] = sym_preds["timestamp"].dt.date

        # Recommendations
        cell_grps = sym_preds.groupby(
            ["fold_idx", "hour_of_day", "weekday", "simulation_id"]
        )
        mean_preds = cell_grps["pred_pnl"].mean().reset_index()
        best_idx = mean_preds.groupby(["fold_idx", "hour_of_day", "weekday"])[
            "pred_pnl"
        ].idxmax()
        best_recs = mean_preds.loc[best_idx][
            ["fold_idx", "hour_of_day", "weekday", "simulation_id"]
        ]
        best_recs.rename(columns={"simulation_id": "rec_sim_id"}, inplace=True)

        sym_merged = pd.merge(
            sym_preds, best_recs, on=["fold_idx", "hour_of_day", "weekday"], how="left"
        )

        # Extract model vs baseline trades
        baseline_id = "sim_ma10_sl1.0_sz1"
        m_trades = sym_merged[
            sym_merged["simulation_id"] == sym_merged["rec_sim_id"]
        ].copy()
        b_trades = sym_merged[sym_merged["simulation_id"] == baseline_id].copy()

        m_daily = m_trades.groupby("date")["pnl"].sum().reset_index(name="model_pnl")
        b_daily = b_trades.groupby("date")["pnl"].sum().reset_index(name="baseline_pnl")

        sym_daily = pd.merge(m_daily, b_daily, on="date", how="outer").fillna(0.0)
        sym_daily = sym_daily.sort_values(by="date").reset_index(drop=True)

        sym_daily["model_equity"] = capital_per_symbol + sym_daily["model_pnl"].cumsum()
        sym_daily["baseline_equity"] = (
            capital_per_symbol + sym_daily["baseline_pnl"].cumsum()
        )

        fig = build_equity_comparison(sym_daily, fold_boundaries)
        st.plotly_chart(fig, use_container_width=True)
