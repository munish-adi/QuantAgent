import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def build_gantt_fold_chart(preds_df: pd.DataFrame) -> go.Figure:
    """Build a Gantt timeline chart representing the chronological walk-forward folds.

    Train, embargo, and test intervals are visualized per fold.
    """
    if preds_df.empty:
        return go.Figure()

    folds = sorted(preds_df["fold_idx"].unique())
    data = []

    for fold in folds:
        fold_df = preds_df[preds_df["fold_idx"] == fold]
        test_start = fold_df["timestamp"].min()
        test_end = fold_df["timestamp"].max()

        # Reconstruct boundaries based on configuration (30d train, 2h embargo)
        train_start = test_start - pd.Timedelta(days=30)
        train_end = test_start - pd.Timedelta(hours=2)

        data.append(
            dict(
                Fold=f"Fold {fold}",
                Start=train_start,
                End=train_end,
                Phase="Training (30 Days)",
            )
        )
        data.append(
            dict(
                Fold=f"Fold {fold}",
                Start=train_end,
                End=test_start,
                Phase="Embargo Gap (2 Hours)",
            )
        )
        data.append(
            dict(
                Fold=f"Fold {fold}",
                Start=test_start,
                End=test_end,
                Phase="Out-of-Sample Test (7 Days)",
            )
        )

    df_gantt = pd.DataFrame(data)

    fig = px.timeline(
        df_gantt,
        x_start="Start",
        x_end="End",
        y="Fold",
        color="Phase",
        color_discrete_map={
            "Training (30 Days)": "#3b82f6",
            "Embargo Gap (2 Hours)": "#ef4444",
            "Out-of-Sample Test (7 Days)": "#10b981",
        },
        title="Walk-Forward Chronological Cross-Validation Timeline",
    )

    fig.update_yaxes(categoryorder="category descending")
    fig.update_layout(
        template="plotly_dark",
        xaxis_title="Date",
        yaxis_title="Fold Index",
        margin=dict(l=50, r=30, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    return fig


def build_surprise_scatter(macro_df: pd.DataFrame) -> go.Figure:
    """Build a scatter plot of macro calendar surprise z-scores over time."""
    if macro_df.empty:
        return go.Figure()

    # Split into scheduled (actual is Null) and realized
    realized_df = macro_df[macro_df["actual"].notnull()].copy()
    scheduled_df = macro_df[macro_df["actual"].isnull()].copy()

    fig = go.Figure()

    if not realized_df.empty:
        fig.add_trace(
            go.Scatter(
                x=realized_df["event_time_utc"],
                y=realized_df["surprise_z"],
                mode="markers",
                name="Realized (Surprise Z)",
                marker=dict(
                    size=10,
                    color=realized_df["surprise_z"],
                    colorscale="Bluered",
                    showscale=True,
                    colorbar=dict(title="Z-Score", x=1.02),
                ),
                hovertemplate="<b>%{text}</b><br>Time: %{x}<br>Surprise Z: %{y:.2f}<extra></extra>",
                text=realized_df["event_name"],
            )
        )

    if not scheduled_df.empty:
        fig.add_trace(
            go.Scatter(
                x=scheduled_df["event_time_utc"],
                y=[0] * len(scheduled_df),
                mode="markers",
                name="Scheduled Releases",
                marker=dict(size=8, color="#94a3b8", symbol="diamond"),
                hovertemplate="<b>%{text}</b><br>Time: %{x}<br>Status: Scheduled<extra></extra>",
                text=scheduled_df["event_name"],
            )
        )

    fig.update_layout(
        template="plotly_dark",
        title="Economic Releases & Surprise Z-Scores Over Time",
        xaxis_title="Release Date (UTC)",
        yaxis_title="Surprise Z-Score",
        margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )

    return fig


def build_strategy_heatmap(
    pivoted_pnl: pd.DataFrame, pivoted_sims: pd.DataFrame, pivoted_mask: pd.DataFrame
) -> go.Figure:
    """Build an interactive strategy recommendation heatmap with insufficient data masks."""
    # Convert heatmaps to standard forms
    y_labels = [f"{h:02d}:00" for h in pivoted_pnl.index]
    x_labels = ["Mon", "Tue", "Wed", "Thu", "Fri"]

    # Fill NaNs/grayed values
    pivoted_pnl.values.copy()

    # We want to represent hover text containing the recommended simulation and total trade fills
    hover_text = []
    for r in range(len(pivoted_pnl)):
        row_hovers = []
        for c in range(len(pivoted_pnl.columns)):
            is_masked = pivoted_mask.iloc[r, c]
            rec_sim = pivoted_sims.iloc[r, c]
            pnl_val = pivoted_pnl.iloc[r, c]

            if is_masked:
                row_hovers.append(
                    f"Hour: {y_labels[r]}<br>Day: {x_labels[c]}<br>Status: Grayed Out<br>Reason: Insufficient Trade Fills (< 10)"
                )
            else:
                row_hovers.append(
                    f"Hour: {y_labels[r]}<br>Day: {x_labels[c]}<br>Rec Sim: {rec_sim}<br>Exp P&L: ₹{pnl_val:,.2f}"
                )
        hover_text.append(row_hovers)

    # In Plotly, we can color masked values grey by setting them to NaN and setting a nan_color
    pnl_masked = pivoted_pnl.where(~pivoted_mask, None)

    fig = go.Figure(
        data=go.Heatmap(
            z=pnl_masked.values,
            x=x_labels,
            y=y_labels,
            text=hover_text,
            hoverinfo="text",
            colorscale="RdYlGn",
            colorbar=dict(title="Exp P&L"),
            connectgaps=False,
        )
    )

    # Add overlay text annotations of recommended simulations in cells that are not masked
    for r in range(len(pivoted_pnl)):
        for c in range(len(pivoted_pnl.columns)):
            if not pivoted_mask.iloc[r, c]:
                sim_name = (
                    pivoted_sims.iloc[r, c]
                    .replace("sim_ma", "MA")
                    .replace("_sl", " SL")
                    .replace("_sz", " SZ")
                )
                fig.add_annotation(
                    x=x_labels[c],
                    y=y_labels[r],
                    text=sim_name,
                    showarrow=False,
                    font=dict(color="black", size=9, family="Arial"),
                )
            else:
                fig.add_annotation(
                    x=x_labels[c],
                    y=y_labels[r],
                    text="❌",
                    showarrow=False,
                    font=dict(color="#64748b", size=10),
                )

    fig.update_layout(
        template="plotly_dark",
        title="Optimal Strategy Selection Heatmap Grid",
        xaxis_title="Weekday",
        yaxis_title="Hour of Day (IST)",
        margin=dict(l=40, r=40, t=50, b=40),
    )

    return fig


def build_equity_comparison(
    returns_df: pd.DataFrame, fold_boundaries: list = None
) -> go.Figure:
    """Build a dual-subplot comparing Model vs Baseline cumulative equity and synchronized drawdown subplots."""
    if returns_df.empty:
        return go.Figure()

    df = returns_df.sort_values(by="date").copy()
    dates = pd.to_datetime(df["date"])

    # Calculate Drawdowns
    model_equity = df["model_equity"].values
    baseline_equity = df["baseline_equity"].values

    model_max = np.maximum.accumulate(model_equity)
    model_max = np.where(model_max == 0, 1.0, model_max)
    model_dd = (model_equity - model_max) / model_max

    baseline_max = np.maximum.accumulate(baseline_equity)
    baseline_max = np.where(baseline_max == 0, 1.0, baseline_max)
    baseline_dd = (baseline_equity - baseline_max) / baseline_max

    # Create subplots
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("Cumulative Portfolio Value (INR)", "Portfolio Drawdown (%)"),
        row_heights=[0.7, 0.3],
    )

    # Subplot 1: Equity Curves
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=model_equity,
            name="Model-Selected Strategy",
            line=dict(color="#10b981", width=2.5),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=baseline_equity,
            name="Baseline Strategy",
            line=dict(color="#f59e0b", width=1.5, dash="dash"),
        ),
        row=1,
        col=1,
    )

    # Subplot 2: Drawdowns
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=model_dd * 100.0,
            name="Model Drawdown",
            line=dict(color="#10b981", width=1.5),
            fill="tozeroy",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=baseline_dd * 100.0,
            name="Baseline Drawdown",
            line=dict(color="#f59e0b", width=1.0, dash="dash"),
        ),
        row=2,
        col=1,
    )

    # Shaded boundary lines for folds
    if fold_boundaries:
        for b_dt in fold_boundaries:
            b_date = b_dt.date() if isinstance(b_dt, datetime.datetime) else b_dt
            fig.add_vline(
                x=b_date, line_width=1, line_dash="dot", line_color="#475569", row="all"
            )

    fig.update_layout(
        template="plotly_dark",
        height=600,
        margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )

    fig.update_yaxes(title_text="INR Value", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown %", row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)

    return fig
