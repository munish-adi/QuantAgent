import streamlit as st

from dashboard.utils.charts import build_surprise_scatter
from dashboard.utils.data_access import fetch_macro_events

st.set_page_config(page_title="Macro Calendar", page_icon="📅", layout="wide")

st.title("Macroeconomic Event Calendar")

macro_df = fetch_macro_events()

if macro_df.empty:
    st.info("No macro events found in database. Run ingestion phase first.")
else:
    # Surprise scatter plot
    fig = build_surprise_scatter(macro_df)
    st.plotly_chart(fig, use_container_width=True)

    # Filter section
    st.subheader("Filter Economic Calendar Releases")
    event_names = ["All"] + sorted(macro_df["event_name"].unique().tolist())
    selected_event = st.selectbox("Filter by Release Type:", event_names)

    # Date range filter
    min_date = macro_df["event_time_utc"].min().date()
    max_date = macro_df["event_time_utc"].max().date()
    start_date, end_date = st.slider(
        "Select Release Date Range:", min_date, max_date, (min_date, max_date)
    )

    # Apply filters
    filtered_df = macro_df.copy()
    if selected_event != "All":
        filtered_df = filtered_df[filtered_df["event_name"] == selected_event]

    filtered_df = filtered_df[
        (filtered_df["event_time_utc"].dt.date >= start_date)
        & (filtered_df["event_time_utc"].dt.date <= end_date)
    ]

    st.write(f"Displaying {len(filtered_df)} macroeconomic calendar releases:")
    # Render table nicely
    display_cols = [
        "event_name",
        "category",
        "event_time_utc",
        "actual",
        "forecast",
        "previous",
        "surprise",
        "surprise_z",
    ]
    st.dataframe(filtered_df[display_cols], use_container_width=True)
