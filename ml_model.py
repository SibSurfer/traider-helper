"""Логистическая регрессия: P(сделка прибыльная) по признакам сделки."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUM_FEATS = ["volume", "hour", "weekday_num", "duration_min"]
CAT_FEATS = ["symbol", "side"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame(index=df.index)
    for col in NUM_FEATS:
        if col in df.columns:
            feats[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CAT_FEATS:
        if col in df.columns:
            feats[col] = df[col].astype(str)
    if "duration_min" in feats.columns:
        feats["duration_min"] = feats["duration_min"].fillna(feats["duration_min"].median())
    return feats.fillna(0)


def train_logreg(df: pd.DataFrame, test_size: float = 0.25, seed: int = 42) -> dict:
    X = build_features(df)
    y = df["is_win"]

    if y.nunique() < 2:
        return {"error": "Все сделки одного класса (только wins или только losses) — модели нечему учиться."}
    if len(df) < 30:
        return {"error": f"Слишком мало сделок ({len(df)}). Нужно минимум 30."}

    cat_cols = [c for c in CAT_FEATS if c in X.columns]
    num_cols = [c for c in NUM_FEATS if c in X.columns]

    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    pipe = Pipeline(
        [
            ("pre", pre),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    pipe.fit(X_tr, y_tr)

    proba = pipe.predict_proba(X_te)[:, 1]
    pred = pipe.predict(X_te)

    auc = float(roc_auc_score(y_te, proba))
    fpr, tpr, _ = roc_curve(y_te, proba)
    cm = confusion_matrix(y_te, pred)

    feat_names = pipe.named_steps["pre"].get_feature_names_out()
    coefs = pipe.named_steps["clf"].coef_[0]
    importance = (
        pd.DataFrame({"feature": feat_names, "coef": coefs})
        .assign(abs_coef=lambda d: d["coef"].abs())
        .sort_values("abs_coef", ascending=False)
        .drop(columns="abs_coef")
        .reset_index(drop=True)
    )

    return {
        "model": pipe,
        "auc": auc,
        "roc": (fpr, tpr),
        "confusion_matrix": cm,
        "importance": importance,
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "accuracy": float((pred == y_te).mean()),
    }


def predict_trade(
    model: Pipeline,
    symbol: str,
    side: str,
    volume: float,
    hour: int,
    weekday_num: int,
    duration_min: float = 60.0,
) -> float:
    row = pd.DataFrame(
        [
            {
                "volume": float(volume),
                "hour": int(hour),
                "weekday_num": int(weekday_num),
                "duration_min": float(duration_min),
                "symbol": str(symbol),
                "side": str(side),
            }
        ]
    )
    return float(model.predict_proba(row)[0, 1])
