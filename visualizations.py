"""Графики: Plotly для интерактива + Seaborn для календарного хитмапа."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

matplotlib.use("Agg")

WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def equity_curve(df: pd.DataFrame) -> go.Figure:
    eq = df["profit"].cumsum()
    x = df["close_time"] if "close_time" in df.columns and df["close_time"].notna().any() else df.index
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x, y=eq, mode="lines+markers", name="Equity",
            line=dict(color="#1f77b4", width=2),
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="grey")
    fig.update_layout(
        title="Equity curve",
        xaxis_title="Дата",
        yaxis_title="Накопленная прибыль",
        height=420,
    )
    return fig


def drawdown_chart(df: pd.DataFrame) -> go.Figure:
    eq = df["profit"].cumsum()
    peak = eq.cummax()
    dd = eq - peak
    x = df["close_time"] if "close_time" in df.columns and df["close_time"].notna().any() else df.index
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=x, y=dd, fill="tozeroy", name="Drawdown", line=dict(color="#d62728"))
    )
    fig.update_layout(title="Просадка (Drawdown)", height=320, yaxis_title="Просадка")
    return fig


def profit_by_weekday(stats: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        stats, x="weekday", y="total_profit", color="total_profit",
        color_continuous_scale="RdYlGn", title="Прибыль по дням недели",
    )
    fig.update_layout(height=380, xaxis_title="День", yaxis_title="Прибыль")
    return fig


def winrate_by_weekday(stats: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        stats, x="weekday", y="win_rate", color="win_rate",
        color_continuous_scale="RdYlGn", title="Win rate по дням недели (%)",
    )
    fig.update_layout(height=380, xaxis_title="День", yaxis_title="Win rate, %")
    fig.add_hline(y=50, line_dash="dash", line_color="grey")
    return fig


def hour_heatmap(df: pd.DataFrame) -> go.Figure:
    if "hour" not in df.columns or "weekday" not in df.columns:
        return go.Figure()
    pivot = df.pivot_table(
        index="weekday", columns="hour", values="profit", aggfunc="sum", fill_value=0
    )
    pivot = pivot.reindex([d for d in WEEKDAY_ORDER if d in pivot.index])
    fig = px.imshow(
        pivot,
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
        aspect="auto",
        title="Heatmap: прибыль по дню недели и часу",
    )
    fig.update_layout(height=400, xaxis_title="Час", yaxis_title="День")
    return fig


def rr_scatter(df: pd.DataFrame) -> go.Figure:
    if "rr_ratio" not in df.columns:
        return go.Figure()
    sub = df.dropna(subset=["rr_ratio"])
    if sub.empty:
        return go.Figure().update_layout(
            title="Reward/Risk vs Прибыль (нет данных по SL/TP)"
        )
    fig = px.scatter(
        sub, x="rr_ratio", y="profit", color="symbol",
        hover_data=["open_time", "side", "volume"] if "open_time" in sub.columns else None,
        title="Reward/Risk vs прибыль сделки",
    )
    fig.add_hline(y=0, line_dash="dash", line_color="grey")
    return fig


def profit_distribution(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(df, x="profit", nbins=40, title="Распределение прибыли по сделкам")
    fig.add_vline(x=0, line_dash="dash", line_color="grey")
    fig.update_layout(height=380)
    return fig


def monte_carlo_chart(paths: np.ndarray) -> go.Figure:
    if paths.size == 0:
        return go.Figure()
    median = np.median(paths, axis=0)
    p5 = np.quantile(paths, 0.05, axis=0)
    p95 = np.quantile(paths, 0.95, axis=0)
    x = np.arange(len(median))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=p95, mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=x, y=p5, mode="lines", line=dict(width=0),
            fill="tonexty", name="5% – 95%", fillcolor="rgba(31,119,180,0.2)",
        )
    )
    fig.add_trace(
        go.Scatter(x=x, y=median, mode="lines", name="Медиана", line=dict(color="#1f77b4"))
    )
    fig.update_layout(
        title="Monte Carlo: альтернативные траектории equity",
        xaxis_title="№ сделки", yaxis_title="Накопленная прибыль", height=400,
    )
    return fig


def daily_heatmap_seaborn(df: pd.DataFrame):
    """Календарная карта прибыли по дням (Seaborn)."""
    if "open_time" not in df.columns or df["open_time"].isna().all():
        return None
    tmp = df.copy()
    tmp["month"] = tmp["open_time"].dt.to_period("M").astype(str)
    tmp["day"] = tmp["open_time"].dt.day
    pivot = tmp.pivot_table(index="month", columns="day", values="profit", aggfunc="sum")
    if pivot.empty:
        return None
    fig, ax = plt.subplots(figsize=(14, max(3, 0.55 * len(pivot))))
    sns.heatmap(
        pivot, cmap="RdYlGn", center=0, ax=ax, linewidths=0.3, linecolor="white",
        cbar_kws={"label": "Прибыль"},
    )
    ax.set_title("Календарная карта прибыли")
    ax.set_xlabel("День месяца")
    ax.set_ylabel("Месяц")
    plt.tight_layout()
    return fig
