import streamlit as st

from dashboard.utils.charts import build_gantt_fold_chart
from dashboard.utils.data_access import fetch_fold_metrics, fetch_oos_predictions

st.set_page_config(page_title="Walk-Forward Folds", page_icon="🔀", layout="wide")

st.title("Walk-Forward Cross-Validation Timeline & Metrics")

preds_df = fetch_oos_predictions()
fold_df = fetch_fold_metrics()

if preds_df.empty or fold_df.empty:
    st.info("No fold evaluations found. Run the modeling and strategy phases first.")
else:
    # 1. Gantt Timeline Plot
    st.subheader("Fold Separation Gantt Chart")
    st.write(
        "The Gantt chart below demonstrates the chronological partition of data. "
        "Notice the 2-hour embargo gap (represented in red) separating the training window (blue) "
        "from the out-of-sample test window (green), which strictly prevents target leakage."
    )
    gantt_fig = build_gantt_fold_chart(preds_df)
    st.plotly_chart(gantt_fig, use_container_width=True)

    st.markdown("---")

    # 2. Folds Metrics table
    st.subheader("Per-Fold Metrics Breakdown")
    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Mean Out-of-Sample Regression RMSE",
            f"{fold_df['rmse'].mean():.4f}",
            delta=f"±{fold_df['rmse'].std():.4f} std",
        )
    with col2:
        st.metric(
            "Mean Out-of-Sample Classification AUC",
            f"{fold_df['auc'].mean():.4f}",
            delta=f"±{fold_df['auc'].std():.4f} std",
        )

    st.write("Out-of-sample fold metrics list:")
    st.dataframe(
        fold_df.rename(
            columns={
                "fold_idx": "Fold Index",
                "rmse": "Regression RMSE",
                "auc": "Classification AUC",
                "test_trades": "Test Trades Count",
            }
        ),
        use_container_width=True,
    )
