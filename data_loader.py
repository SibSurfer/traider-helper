"""Загрузка и нормализация CSV-отчёта MetaTrader."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd


COLUMN_RENAME = {
    "Время": "open_time",
    "Время.1": "close_time",
    "Позиция": "position",
    "Символ": "symbol",
    "Тип": "side",
    "Объем": "volume",
    "Объём": "volume",
    "Цена": "open_price",
    "Цена.1": "close_price",
    "S / L": "sl",
    "S/L": "sl",
    "T / P": "tp",
    "T/P": "tp",
    "Комиссия": "commission",
    "Своп": "swap",
    "Прибыль": "profit",
    # English fallbacks (на случай экспорта на английском)
    "Time": "open_time",
    "Time.1": "close_time",
    "Symbol": "symbol",
    "Type": "side",
    "Volume": "volume",
    "Price": "open_price",
    "Price.1": "close_price",
    "Commission": "commission",
    "Swap": "swap",
    "Profit": "profit",
}


def read_metatrader_csv(file) -> pd.DataFrame:
    """Читает CSV/TSV отчёт MetaTrader, автоопределяя кодировку и разделитель."""
    if hasattr(file, "read"):
        raw = file.read()
    else:
        with open(file, "rb") as f:
            raw = f.read()
    if isinstance(raw, str):
        raw = raw.encode("utf-8")

    best = None
    best_score = -1
    for enc in ("utf-8-sig", "utf-8", "cp1251", "utf-16"):
        for sep in ("\t", ";", ","):
            try:
                tmp = pd.read_csv(io.BytesIO(raw), sep=sep, encoding=enc, engine="python")
            except Exception:
                continue
            score = sum(1 for c in tmp.columns if str(c).strip() in COLUMN_RENAME)
            if score > best_score and tmp.shape[1] >= 5:
                best_score = score
                best = tmp

    if best is None or best_score == 0:
        raise ValueError(
            "Не удалось распознать формат. Ожидается CSV из MetaTrader с колонками "
            "Время, Символ, Тип, Объем, Цена, Прибыль и т.д."
        )
    return _normalize(best)


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns=COLUMN_RENAME)

    for col in ("open_time", "close_time"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    for col in ("volume", "open_price", "close_price", "sl", "tp", "commission", "swap", "profit"):
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col]
                .astype(str)
                .str.replace(",", ".", regex=False)
                .str.replace(r"\s+", "", regex=True),
                errors="coerce",
            )

    if "side" in df.columns:
        df["side"] = df["side"].astype(str).str.lower().str.strip()

    if "profit" not in df.columns:
        raise ValueError("В CSV не найдена колонка 'Прибыль' / 'Profit'.")

    df = df.dropna(subset=["profit"]).reset_index(drop=True)
    return _enrich(df)


def _enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "open_time" in df.columns and df["open_time"].notna().any():
        df = df.sort_values("open_time").reset_index(drop=True)
        df["weekday"] = df["open_time"].dt.day_name()
        df["weekday_num"] = df["open_time"].dt.weekday
        df["hour"] = df["open_time"].dt.hour
        df["date"] = df["open_time"].dt.date

    if "close_time" in df.columns and "open_time" in df.columns:
        df["duration_min"] = (df["close_time"] - df["open_time"]).dt.total_seconds() / 60

    df["is_win"] = (df["profit"] > 0).astype(int)

    if {"sl", "open_price"}.issubset(df.columns):
        risk = (df["open_price"] - df["sl"]).abs()
        df["risk_pts"] = risk.where(df["sl"] > 0)
    if {"tp", "open_price"}.issubset(df.columns):
        reward = (df["tp"] - df["open_price"]).abs()
        df["reward_pts"] = reward.where(df["tp"] > 0)
    if "risk_pts" in df.columns and "reward_pts" in df.columns:
        df["rr_ratio"] = df["reward_pts"] / df["risk_pts"].replace(0, np.nan)

    df["cum_profit"] = df["profit"].cumsum()
    return df


def make_sample_df(n: int = 140, seed: int = 42) -> pd.DataFrame:
    """Демо-данные с искусственными биасами по символам и часам — чтобы ML видел сигнал."""
    rng = np.random.default_rng(seed)
    symbols = ["GOLD", "SILVER", "BITCOIN", "BRENT", "EURUSD"]
    sym_bias = {"GOLD": 1.5, "SILVER": 0.6, "BITCOIN": -2.5, "BRENT": 0.0, "EURUSD": 0.4}
    sides = ["buy", "sell"]
    side_bias = {"buy": 0.3, "sell": -0.1}

    start = pd.Timestamp("2025-12-01 09:00")
    open_offsets = np.sort(rng.integers(0, 24 * 130, n))
    open_times = [start + pd.Timedelta(hours=int(h)) for h in open_offsets]

    rows = []
    for ot in open_times:
        sym = str(rng.choice(symbols))
        side = str(rng.choice(sides))
        vol = float(rng.choice([0.01, 0.05, 0.1, 0.3]))
        op = round(float(rng.uniform(50, 5000)), 2)
        # европейская сессия лучше азиатской
        hour_bonus = 0.8 if 9 <= ot.hour <= 17 else -0.4
        profit = round(float(rng.normal(sym_bias[sym] + side_bias[side] + hour_bonus, 8)), 2)
        sl = round(op - 5 if side == "buy" else op + 5, 2)
        tp = round(op + 8 if side == "buy" else op - 8, 2)
        cp = round(op + (profit / max(vol, 0.001) / 100), 2)
        dur = int(rng.integers(5, 240))
        rows.append(
            {
                "open_time": ot,
                "close_time": ot + pd.Timedelta(minutes=dur),
                "position": int(rng.integers(100000000, 999999999)),
                "symbol": sym,
                "side": side,
                "volume": vol,
                "open_price": op,
                "sl": sl,
                "tp": tp,
                "close_price": cp,
                "commission": 0.0,
                "swap": 0.0,
                "profit": profit,
            }
        )
    return _enrich(pd.DataFrame(rows))
