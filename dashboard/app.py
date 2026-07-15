import streamlit as st

st.set_page_config(
    page_title="CrowdWisdom Quant Explorer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("CrowdWisdom Quant Pipeline Dashboard")
st.write(
    "Welcome to the interactive CrowdWisdom Quant Pipeline Dashboard. "
    "Use the sidebar navigation to explore different stages of the quantitative trading pipeline, "
    "from historical database logs to near-real-time live scoring monitoring."
)

st.markdown("""
### Repository Summary & Guide

*   **1. 📊 Overview:** View the overall status of the pipeline, run timestamps, configurations, and data freshness.
*   **2. 📅 Macro Calendar:** Browse macroeconomic releases, surprise metrics, and forecast vs. actual splits.
*   **3. 📈 Trade Logs:** Inspect raw simulated multi-account trade logs and verify fill quantity / P&L conservation checks.
*   **4. 🔀 Walk-Forward Folds:** Visualize the chronological walk-forward fold schedule, training windows, and embargo boundaries.
*   **5. 🎯 Strategy Matrix:** Interact with dynamic Plotly recommendation heatmaps and click cells to view trade details.
*   **6. 💰 Equity Curve:** Compare the dynamic model-selected strategy performance against baseline curves with fold shading.
*   **7. 📄 Evaluation Report:** Review the complete compiled performance report matching Rob Carver's mitigations.
*   **8. 🔴 Live Scoring:** Audit live near-real-time inference metrics on frozen models with shadow-tracking analytics.
""")
