"""Расчёт KPI и агрегаций по сделкам."""

from __future__ import annotations

import numpy as np
import pandas as pd


def kpi_summary(df: pd.DataFrame) -> dict:
    n = len(df)
    if n == 0:
        return {}

    profits = df["profit"]
    wins = profits[profits > 0]
    losses = profits[profits < 0]

    win_rate = (len(wins) / n) * 100
    expectancy = float(profits.mean())
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0

    gross_profit = float(wins.sum())
    gross_loss = float(-losses.sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf

    std = float(profits.std(ddof=1)) if n > 1 else 0.0
    sharpe = (expectancy / std) * np.sqrt(252) if std > 0 else 0.0

    eq = profits.cumsum()
    peak = eq.cummax()
    max_dd = float((eq - peak).min())

    return {
        "trades": n,
        "win_rate": win_rate,
        "expectancy": expectancy,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": profit_factor,
        "total_profit": float(profits.sum()),
        "sharpe": sharpe,
        "max_drawdown": max_dd,
    }


def by_weekday(df: pd.DataFrame) -> pd.DataFrame:
    if "weekday_num" not in df.columns:
        return pd.DataFrame()
    return (
        df.groupby(["weekday_num", "weekday"])
        .agg(
            trades=("profit", "size"),
            win_rate=("is_win", lambda s: 100 * s.mean()),
            total_profit=("profit", "sum"),
            avg_profit=("profit", "mean"),
        )
        .reset_index()
        .sort_values("weekday_num")
    )


def by_hour(df: pd.DataFrame) -> pd.DataFrame:
    if "hour" not in df.columns:
        return pd.DataFrame()
    return (
        df.groupby("hour")
        .agg(
            trades=("profit", "size"),
            win_rate=("is_win", lambda s: 100 * s.mean()),
            total_profit=("profit", "sum"),
        )
        .reset_index()
    )


def by_symbol(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("symbol")
        .agg(
            trades=("profit", "size"),
            win_rate=("is_win", lambda s: 100 * s.mean()),
            total_profit=("profit", "sum"),
            avg_profit=("profit", "mean"),
        )
        .reset_index()
        .sort_values("total_profit", ascending=False)
    )


def bootstrap_win_rate(
    df: pd.DataFrame, n_samples: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Bootstrap-доверительный интервал для win rate в %."""
    rng = np.random.default_rng(seed)
    wins = df["is_win"].to_numpy()
    n = len(wins)
    if n == 0:
        return (0.0, 0.0)
    samples = rng.choice(wins, size=(n_samples, n), replace=True).mean(axis=1) * 100
    return float(np.quantile(samples, alpha / 2)), float(np.quantile(samples, 1 - alpha / 2))


def monte_carlo_equity(
    df: pd.DataFrame, n_paths: int = 300, horizon: int | None = None, seed: int = 0
) -> np.ndarray:
    """Перетасовка истории сделок: матрица [n_paths × horizon] с накопленной прибылью."""
    rng = np.random.default_rng(seed)
    profits = df["profit"].to_numpy()
    if len(profits) == 0:
        return np.zeros((n_paths, 0))
    horizon = horizon or len(profits)
    sampled = rng.choice(profits, size=(n_paths, horizon), replace=True)
    return np.cumsum(sampled, axis=1)
