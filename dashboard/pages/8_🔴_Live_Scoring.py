import plotly.express as px
import streamlit as st

from cwq_pipeline.live.live_scorer import (
    check_nse_market_open,
    find_latest_fold_models,
    run_live_scoring,
)
from dashboard.utils.data_access import fetch_live_predictions, load_config

st.set_page_config(page_title="Live Scoring Monitor", page_icon="🔴", layout="wide")

st.title("Near-Real-Time Live Scoring Monitor")

# 1. Warning Banner
st.warning(
    "⚠️ **Research Monitoring Disclaimer:** Live inference recommendations are evaluated using frozen "
    "parameters trained on historical walk-forward folds. This engine does **not** retrain model weights "
    "in real-time and is **not** connected to any brokerage order execution layers. For research auditing only."
)

config = load_config()

# 2. Check Model Age
try:
    latest_fold, reg_path, clf_path, age_days = find_latest_fold_models()
    max_age_days = config.get("live_mode", {}).get("max_model_age_days", 14)

    if age_days > max_age_days:
        st.error(
            f"🚨 **Model Stale Warning:** The active walk-forward models were trained {age_days:.1f} days ago, "
            f"which exceeds the maximum age threshold of {max_age_days} days. Please rerun walk-forward "
            "parameter optimization to refresh checkpoints."
        )
    else:
        st.info(
            f"✅ **Model Freshness:** Active models are from Fold {latest_fold} (trained {age_days:.1f} days ago, "
            f"below safety limit of {max_age_days} days)."
        )
except Exception as e:
    st.error(f"Failed to verify model freshness: {e}")

# 3. Market State & Single Shot Trigger
is_open, market_msg = check_nse_market_open()
state_col, trigger_col = st.columns([3, 1])

with state_col:
    if is_open:
        st.success(f"🟢 **NSE Market Status:** {market_msg}")
    else:
        st.error(f"🔴 **NSE Market Status:** {market_msg}")

with trigger_col:
    if st.button("Trigger Live Scoring Once", key="btn-trigger-live"):
        with st.spinner("Executing live scoring inference..."):
            try:
                run_live_scoring(once=True)
                st.success("Scored successfully!")
                st.rerun()
            except Exception as ex:
                st.error(f"Live scoring cycle failed: {ex}")

st.markdown("---")

# 4. Fetch Live predictions from database
live_df = fetch_live_predictions(limit=100)

if live_df.empty:
    st.info(
        "No live recommendations logged in database yet. "
        "Click the 'Trigger Live Scoring Once' button above to generate mock/live recommendations."
    )
else:
    # Display current recommended settings per symbol (most recent row for each symbol)
    st.subheader("Current Parameter Recommendations")

    current_recs = (
        live_df.sort_values(by="timestamp").groupby("symbol").last().reset_index()
    )

    display_recs = current_recs[
        [
            "symbol",
            "timestamp",
            "recommended_sim_id",
            "predicted_pnl",
            "confidence",
            "last_macro_event_name",
            "minutes_since_last_macro",
        ]
    ].rename(
        columns={
            "symbol": "Symbol",
            "timestamp": "Timestamp (UTC)",
            "recommended_sim_id": "Recommended Sim ID",
            "predicted_pnl": "Expected Predicted P&L",
            "confidence": "Win Probability",
            "last_macro_event_name": "Closest Macro Event",
            "minutes_since_last_macro": "Minutes Since Release",
        }
    )
    st.dataframe(display_recs, use_container_width=True)

    # 5. Shadow Tracking Chart
    st.subheader("Live Shadow Tracking Performance")
    st.write(
        "Realized returns are computed 15 minutes after recommendations. The chart below tracks the cumulative "
        "shadow trading performance of the recommended simulations over time (representing net P&L after transaction fees):"
    )

    # Calculate cumulative realized returns
    audited_df = (
        live_df[live_df["realized_pnl"].notnull()].sort_values(by="timestamp").copy()
    )

    if audited_df.empty:
        st.info(
            "No audited shadow returns recorded yet. Realized return logs require a 15-minute wait buffer."
        )
    else:
        # Calculate cumulative realized P&L per symbol and overall
        audited_df["cumulative_pnl"] = audited_df.groupby("symbol")[
            "realized_pnl"
        ].cumsum()

        fig = px.line(
            audited_df,
            x="timestamp",
            y="cumulative_pnl",
            color="symbol",
            labels={"timestamp": "Time", "cumulative_pnl": "Cumulative P&L (INR)"},
            title="Cumulative Shadow Tracking P&L (Audit Log)",
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Detailed Live Inference Audit Trail")
        st.write("Displaying audit trail of recent near-real-time calls:")
        st.dataframe(live_df, use_container_width=True)
