import os

import pandas as pd
import streamlit as st

from dashboard.utils.data_access import fetch_trades

st.set_page_config(page_title="Trade Logs", page_icon="📈", layout="wide")

st.title("Raw Trade Log Explorer")

trades_df = fetch_trades(limit=50000)

if trades_df.empty:
    st.info("No trades found in database. Run ingestion phase first.")
else:
    # 1. Audit Conservation check panel
    st.subheader("Deduplication Conservation Check Audit")

    # Check if processed features parquet exists
    processed_parquet_path = "data/processed/feature_matrix.parquet"
    if os.path.exists(processed_parquet_path):
        try:
            processed_df = pd.read_parquet(processed_parquet_path)

            raw_qty = trades_df["quantity"].sum()
            raw_pnl = trades_df["pnl"].sum()

            proc_qty = processed_df["quantity"].sum()
            # Net P&L in feature matrix is simply sum(pnl)
            proc_pnl = processed_df["pnl"].sum()

            qty_match = abs(raw_qty - proc_qty) < 1e-2
            pnl_match = abs(raw_pnl - proc_pnl) < 1e-2

            col1, col2 = st.columns(2)
            with col1:
                st.metric(
                    "Raw vs Deduplicated Fills Volume",
                    f"{raw_qty:,.1f} Fills",
                    delta=f"{proc_qty - raw_qty:,.1f} diff",
                )
                if qty_match:
                    st.success(
                        "✅ Total quantity volume conserved (Sum of Qty matches exactly)"
                    )
                else:
                    st.error("❌ Quantity mismatch detected in feature matrix mapping")
            with col2:
                st.metric(
                    "Raw vs Deduplicated net P&L (INR)",
                    f"₹{raw_pnl:,.2f}",
                    delta=f"₹{proc_pnl - raw_pnl:,.2f} diff",
                )
                if pnl_match:
                    st.success(
                        "✅ Total net portfolio P&L conserved (Sum of P&L matches exactly)"
                    )
                else:
                    st.error("❌ P&L mismatch detected in feature matrix mapping")
        except Exception as e:
            st.warning(f"Failed to load processed Parquet for conservation audit: {e}")
    else:
        st.info(
            "Run feature engineering pipeline to generate processed feature metrics for conservation checking."
        )

    st.markdown("---")

    # 2. Filtering
    st.subheader("Filter Trade Logs")
    symbol_filter = st.multiselect(
        "Symbols:",
        sorted(trades_df["symbol"].unique().tolist()),
        default=sorted(trades_df["symbol"].unique().tolist()),
    )
    account_filter = st.multiselect(
        "Accounts:",
        sorted(trades_df["account_id"].unique().tolist()),
        default=sorted(trades_df["account_id"].unique().tolist()),
    )

    filtered_df = trades_df.copy()
    if symbol_filter:
        filtered_df = filtered_df[filtered_df["symbol"].isin(symbol_filter)]
    if account_filter:
        filtered_df = filtered_df[filtered_df["account_id"].isin(account_filter)]

    # Limit search results
    limit_num = st.selectbox("Display Limit:", [500, 1000, 5000], index=0)

    st.write(
        f"Displaying top {min(len(filtered_df), limit_num)} of {len(filtered_df)} matches:"
    )
    st.dataframe(filtered_df.head(limit_num), use_container_width=True)
