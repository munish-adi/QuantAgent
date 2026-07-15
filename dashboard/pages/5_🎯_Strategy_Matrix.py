import streamlit as st

from cwq_pipeline.strategy.matrix_generator import generate_recommendation_matrix
from dashboard.utils.charts import build_strategy_heatmap
from dashboard.utils.data_access import fetch_oos_predictions, load_config

st.set_page_config(
    page_title="Strategy Recommendation Matrix", page_icon="🎯", layout="wide"
)

st.title("Strategy Recommendation Matrices")
st.write(
    "Select an instrument below to view the optimal strategy configuration predicted by the models. "
    "Muted cells marked with an '❌' represent timeslots with insufficient historical trade fills "
    "(governed by the `min_trades_per_cell` parameter), grayed out to avoid parameter overfitting."
)

preds_df = fetch_oos_predictions()
config = load_config()

if preds_df.empty:
    st.info("No prediction records found. Run the modeling phase first.")
else:
    min_trades = config.get("min_trades_per_cell", 10)

    # Symbol selector
    symbols = ["Pooled Aggregate"] + sorted(preds_df["symbol"].unique().tolist())
    selected_symbol = st.selectbox("Select Symbol:", symbols)

    symbol_arg = None if selected_symbol == "Pooled Aggregate" else selected_symbol

    # Generate matrix
    pivoted_pnl, pivoted_sims, pivoted_mask = generate_recommendation_matrix(
        preds_df, symbol=symbol_arg, min_trades_per_cell=min_trades
    )

    # Plotly heatmap
    fig = build_strategy_heatmap(pivoted_pnl, pivoted_sims, pivoted_mask)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Cell Inspector Panel
    st.subheader("Interactive Cell Inspector")
    st.write(
        "Select coordinates to inspect the recommended parameters and underlying trade executions:"
    )

    col_hr, col_day = st.columns(2)
    with col_hr:
        available_hours = sorted(pivoted_pnl.index.tolist())
        selected_hour = st.selectbox(
            "Select Hour of Day (IST):",
            available_hours,
            format_func=lambda h: f"{h:02d}:00",
        )
    with col_day:
        day_mapping = {
            0: "Monday",
            1: "Tuesday",
            2: "Wednesday",
            3: "Thursday",
            4: "Friday",
        }
        available_days = sorted(pivoted_pnl.columns.tolist())
        selected_day = st.selectbox(
            "Select Weekday:",
            available_days,
            format_func=lambda d: day_mapping.get(d, str(d)),
        )

    # Get cell details
    rec_sim = pivoted_sims.loc[selected_hour, selected_day]
    is_masked = pivoted_mask.loc[selected_hour, selected_day]
    expected_pnl = pivoted_pnl.loc[selected_hour, selected_day]

    # Filter underlying trades for details
    cell_trades = preds_df[
        (preds_df["hour_of_day"] == selected_hour)
        & (preds_df["weekday"] == selected_day)
    ]
    if symbol_arg:
        cell_trades = cell_trades[cell_trades["symbol"] == symbol_arg]

    st.markdown(
        f"#### Coordinates: Hour `{selected_hour:02d}:00` | Weekday `{day_mapping[selected_day]}`"
    )

    if is_masked:
        st.warning(
            f"⚠️ **Cell Grayed Out:** This cell contains only {len(cell_trades.groupby(['timestamp', 'symbol']).first())} distinct trade periods, "
            f"which is below the threshold of `{min_trades}`. Parameter selection was deactivated to prevent overfitting."
        )
    else:
        st.success(
            f"✅ **Recommendation:** `{rec_sim}` | **Expected Predicted P&L:** ₹{expected_pnl:,.2f}"
        )

        # Display underlying trades
        st.write(
            "Underlying trade executions for the recommended strategy permutation in this cell:"
        )
        rec_trades = cell_trades[cell_trades["simulation_id"] == rec_sim].copy()

        if not rec_trades.empty:
            display_cols = [
                "timestamp",
                "symbol",
                "direction",
                "quantity",
                "price",
                "pnl",
                "fold_idx",
            ]
            st.dataframe(
                rec_trades[display_cols].sort_values(by="timestamp", ascending=False),
                use_container_width=True,
            )
        else:
            st.info(
                "No trades executed inside the recommended configuration for this validation slice."
            )
