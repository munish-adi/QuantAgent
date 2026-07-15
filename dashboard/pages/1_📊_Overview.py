import streamlit as st

from dashboard.utils.data_access import (
    fetch_macro_events,
    fetch_pipeline_state,
    fetch_trades,
    load_config,
)

st.set_page_config(page_title="Pipeline Overview", page_icon="📊", layout="wide")

st.title("Pipeline Execution Overview")

# Fetch latest database status
state = fetch_pipeline_state()
config = load_config()

# Metrics Row 1: Execution Status
status_col, time_col, trades_fresh_col, macro_fresh_col = st.columns(4)

with status_col:
    status = state["status"].upper()
    if status == "COMPLETED":
        st.success(f"Pipeline Status: {status}")
    elif status == "RUNNING":
        st.warning(f"Pipeline Status: {status}")
    elif status == "FAILED":
        st.error(f"Pipeline Status: {status}")
    else:
        st.info("Pipeline Status: NEVER RUN")

with time_col:
    st.metric("Last Run Timestamp", str(state["last_run_timestamp"]))

# Compute data freshness
trades_df = fetch_trades(limit=5)
macro_df = fetch_macro_events()

with trades_fresh_col:
    if not trades_df.empty:
        newest_trade = trades_df["timestamp"].max()
        st.metric("Newest Trade Fills (UTC)", newest_trade.strftime("%Y-%m-%d %H:%M"))
    else:
        st.metric("Newest Trade Fills (UTC)", "None")

with macro_fresh_col:
    if not macro_df.empty:
        newest_macro = macro_df["event_time_utc"].max()
        st.metric("Newest Macro Event (UTC)", newest_macro.strftime("%Y-%m-%d %H:%M"))
    else:
        st.metric("Newest Macro Event (UTC)", "None")

st.markdown("---")

# Render active configuration snapshot
st.subheader("Active Configuration Snapshot")
st.write(
    "The configurations below represent the settings specified in `config/pipeline.yaml` "
    "used for features computation and model training:"
)

if config:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Random Seed:** `{config.get('random_seed', 42)}`")
        st.markdown(f"**Target Symbols:** {config.get('symbols', [])}")
        st.markdown(
            f"**Accounts Per Symbol:** `{config.get('accounts_per_symbol', 3)}`"
        )
        st.markdown(
            f"**Deduplication Window:** `{config.get('dedup_window_ms', 500)} ms`"
        )
        st.markdown(
            f"**Blackout Window:** `{config.get('blackout_window_minutes', 15)} minutes`"
        )
    with col2:
        st.markdown(f"**Commission (bps):** `{config.get('commission_bps', 3)}`")
        st.markdown(f"**Slippage (bps):** `{config.get('slippage_bps', 5)}`")
        wf_cfg = config.get("walk_forward", {})
        st.markdown(
            f"**Walk-Forward Window:** Train `{wf_cfg.get('train_days', 30)}d` / "
            f"Test `{wf_cfg.get('test_days', 7)}d` / Embargo `{wf_cfg.get('embargo_hours', 2)}h`"
        )
        st.markdown(f"**Minimum Folds required:** `{wf_cfg.get('min_folds', 10)}`")
else:
    st.warning("No configuration YAML found. Verify pipeline scaffolding.")
