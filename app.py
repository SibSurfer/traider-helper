import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics as A
import ml_model as M
import visualizations as V
from data_loader import make_sample_df, read_metatrader_csv

st.set_page_config(page_title="Trader Dashboard", layout="wide", page_icon="📈")

st.title("📈 Дашборд трейдера — анализ MetaTrader-отчёта")
st.caption(
    "Загрузите CSV-отчёт из MetaTrader (или используйте демо-данные), "
    "чтобы получить статистику сделок, equity curve, win rate по дням недели "
    "и предсказание вероятности прибыли по логистической регрессии."
)


with st.sidebar:
    st.header("Данные")
    uploaded = st.file_uploader("CSV из MetaTrader", type=["csv", "tsv", "txt"])
    use_sample = st.checkbox("Использовать демо-данные", value=uploaded is None)
    st.markdown("---")
    st.markdown(
        "**Совет:** в MetaTrader → История счёта → правый клик → "
        "*Отчёт* → CSV. Поддерживаются разделители TAB / `;` / `,` "
        "и кодировки UTF-8 / CP1251 / UTF-16."
    )


@st.cache_data(show_spinner=False)
def _load(uploaded_bytes: bytes | None, use_sample: bool):
    if uploaded_bytes is not None:
        return read_metatrader_csv(io.BytesIO(uploaded_bytes))
    if use_sample:
        return make_sample_df()
    return None


raw_bytes = uploaded.getvalue() if uploaded else None
try:
    df = _load(raw_bytes, use_sample)
except Exception as e:
    st.error(f"Не удалось прочитать CSV: {e}")
    st.stop()

if df is None or df.empty:
    st.info("Загрузите CSV или включите демо-данные в боковой панели.")
    st.stop()


with st.sidebar:
    st.markdown("---")
    st.header("Фильтры")
    symbols = sorted(df["symbol"].dropna().unique().tolist())
    sym_sel = st.multiselect("Инструменты", symbols, default=symbols)

    sides = sorted(df["side"].dropna().unique().tolist()) if "side" in df.columns else []
    side_sel = st.multiselect("Тип", sides, default=sides) if sides else None

    if "open_time" in df.columns and df["open_time"].notna().any():
        min_d = df["open_time"].min().date()
        max_d = df["open_time"].max().date()
        date_range = st.date_input(
            "Период", value=(min_d, max_d), min_value=min_d, max_value=max_d
        )
    else:
        date_range = None

mask = df["symbol"].isin(sym_sel)
if side_sel is not None:
    mask &= df["side"].isin(side_sel)
if date_range and isinstance(date_range, tuple) and len(date_range) == 2:
    mask &= (df["open_time"].dt.date >= date_range[0]) & (
        df["open_time"].dt.date <= date_range[1]
    )
fdf = df[mask].reset_index(drop=True)

if fdf.empty:
    st.warning("После применения фильтров не осталось сделок.")
    st.stop()


tab_overview, tab_time, tab_rr, tab_trades, tab_ml = st.tabs(
    ["📊 Обзор", "🗓 Время", "🎯 R:R и распределения", "📋 Сделки и теги", "🤖 ML-предсказание"]
)


with tab_overview:
    k = A.kpi_summary(fdf)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Сделок", k["trades"])
    c2.metric("Win rate", f"{k['win_rate']:.1f}%")
    c3.metric("Мат. ожидание / сделку", f"{k['expectancy']:.2f}")
    c4.metric("Итог", f"{k['total_profit']:.2f}")

    c5, c6, c7, c8 = st.columns(4)
    pf = k["profit_factor"]
    c5.metric("Profit factor", f"{pf:.2f}" if np.isfinite(pf) else "∞")
    c6.metric("Avg win", f"{k['avg_win']:.2f}")
    c7.metric("Avg loss", f"{k['avg_loss']:.2f}")
    c8.metric("Max drawdown", f"{k['max_drawdown']:.2f}")

    lo, hi = A.bootstrap_win_rate(fdf)
    st.caption(f"Bootstrap 95% доверительный интервал win rate: [{lo:.1f}%; {hi:.1f}%]")

    st.plotly_chart(V.equity_curve(fdf), use_container_width=True)
    st.plotly_chart(V.drawdown_chart(fdf), use_container_width=True)

    st.subheader("По инструментам")
    sym_stats = A.by_symbol(fdf)
    st.dataframe(
        sym_stats.style.format(
            {"win_rate": "{:.1f}%", "total_profit": "{:.2f}", "avg_profit": "{:.2f}"}
        ),
        use_container_width=True,
    )


with tab_time:
    wd = A.by_weekday(fdf)
    if not wd.empty:
        c1, c2 = st.columns(2)
        c1.plotly_chart(V.profit_by_weekday(wd), use_container_width=True)
        c2.plotly_chart(V.winrate_by_weekday(wd), use_container_width=True)

    st.plotly_chart(V.hour_heatmap(fdf), use_container_width=True)

    st.subheader("Календарная карта (Seaborn)")
    sns_fig = V.daily_heatmap_seaborn(fdf)
    if sns_fig is not None:
        st.pyplot(sns_fig)
    else:
        st.info("Недостаточно данных для календарной карты.")

    st.subheader("Статистика по дню недели")
    if not wd.empty:
        st.dataframe(
            wd[["weekday", "trades", "win_rate", "total_profit", "avg_profit"]].style.format(
                {"win_rate": "{:.1f}%", "total_profit": "{:.2f}", "avg_profit": "{:.2f}"}
            ),
            use_container_width=True,
        )


with tab_rr:
    st.plotly_chart(V.rr_scatter(fdf), use_container_width=True)
    st.plotly_chart(V.profit_distribution(fdf), use_container_width=True)

    st.subheader("Monte Carlo: альтернативные траектории equity")
    n_paths = st.slider("Количество путей", 50, 1000, 300, step=50)
    paths = A.monte_carlo_equity(fdf, n_paths=n_paths)
    st.plotly_chart(V.monte_carlo_chart(paths), use_container_width=True)
    st.caption(
        "Бутстрап-перетасовка истории сделок: показывает разброс возможных "
        "equity-кривых при том же распределении прибыли."
    )


with tab_trades:
    st.subheader("Список сделок — редактируйте теги прямо в таблице")

    if "custom_cols" not in st.session_state:
        st.session_state.custom_cols = {}
    if "custom_values" not in st.session_state:
        st.session_state.custom_values = {}

    PRESETS = {
        "—": None,
        "long/short": ["long", "short"],
        "пробой/разворот/импульс": ["пробой", "разворот", "импульс"],
        "trend/range": ["trend", "range"],
        "scalp/swing/position": ["scalp", "swing", "position"],
        "A+/A/B/C setup": ["A+", "A", "B", "C"],
    }

    with st.expander("➕ Добавить пользовательскую колонку"):
        new_name = st.text_input("Название", value="strategy", key="new_col_name")
        new_preset = st.selectbox("Пресет значений", list(PRESETS.keys()))
        new_default = st.text_input("Значение по умолчанию", value="")
        if st.button("Добавить колонку"):
            if not new_name:
                st.warning("Введите название.")
            elif new_name in fdf.columns or new_name in st.session_state.custom_cols:
                st.warning("Такая колонка уже существует.")
            else:
                st.session_state.custom_cols[new_name] = {
                    "preset": new_preset,
                    "default": new_default,
                }
                st.session_state.custom_values[new_name] = [new_default] * len(fdf)
                st.rerun()

    if st.session_state.custom_cols:
        with st.expander("✏️ Переименовать / удалить колонки", expanded=False):
            for cname in list(st.session_state.custom_cols.keys()):
                cols = st.columns([4, 3, 1])
                renamed = cols[0].text_input(
                    "Имя", value=cname, key=f"rename_{cname}", label_visibility="collapsed"
                )
                cols[1].write(f"Пресет: *{st.session_state.custom_cols[cname]['preset']}*")
                if cols[2].button("✕", key=f"del_{cname}"):
                    st.session_state.custom_cols.pop(cname, None)
                    st.session_state.custom_values.pop(cname, None)
                    st.rerun()
                if renamed and renamed != cname and renamed not in st.session_state.custom_cols:
                    st.session_state.custom_cols[renamed] = st.session_state.custom_cols.pop(cname)
                    st.session_state.custom_values[renamed] = st.session_state.custom_values.pop(cname)
                    st.rerun()

    edit_df = fdf.copy()
    for cname in st.session_state.custom_cols.keys():
        vals = st.session_state.custom_values.get(cname, [])
        if len(vals) != len(edit_df):
            default = st.session_state.custom_cols[cname]["default"]
            vals = (vals + [default] * len(edit_df))[: len(edit_df)]
            st.session_state.custom_values[cname] = vals
        edit_df[cname] = vals

    column_config = {}
    for cname, meta in st.session_state.custom_cols.items():
        opts = PRESETS.get(meta["preset"])
        if opts:
            column_config[cname] = st.column_config.SelectboxColumn(cname, options=opts)

    show_cols = [
        c
        for c in [
            "open_time", "close_time", "symbol", "side", "volume",
            "open_price", "close_price", "sl", "tp",
            "profit", "risk_pts", "reward_pts", "rr_ratio", "duration_min",
        ]
        if c in edit_df.columns
    ] + list(st.session_state.custom_cols.keys())

    edited = st.data_editor(
        edit_df[show_cols],
        column_config=column_config,
        num_rows="fixed",
        use_container_width=True,
        height=500,
        key="trades_editor",
    )

    for cname in st.session_state.custom_cols.keys():
        if cname in edited.columns:
            st.session_state.custom_values[cname] = edited[cname].tolist()

    csv_bytes = edited.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Скачать CSV с тегами", csv_bytes, "trades_tagged.csv", "text/csv"
    )

    for cname in st.session_state.custom_cols.keys():
        if cname not in edited.columns:
            continue
        st.subheader(f"Статистика по «{cname}»")
        tmp = edited[[cname, "profit"]].copy()
        tmp["is_win"] = (tmp["profit"] > 0).astype(int)
        stat = (
            tmp.groupby(cname)
            .agg(
                trades=("profit", "size"),
                win_rate=("is_win", lambda s: 100 * s.mean()),
                total_profit=("profit", "sum"),
                avg_profit=("profit", "mean"),
            )
            .reset_index()
            .sort_values("total_profit", ascending=False)
        )
        st.dataframe(
            stat.style.format(
                {"win_rate": "{:.1f}%", "total_profit": "{:.2f}", "avg_profit": "{:.2f}"}
            ),
            use_container_width=True,
        )


with tab_ml:
    st.subheader("Логистическая регрессия: P(сделка прибыльная)")
    st.caption(
        "Признаки: символ, тип (buy/sell), объём (лот), час входа, день недели, длительность."
    )

    res = M.train_logreg(fdf)
    if "error" in res:
        st.warning(res["error"])
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("ROC AUC", f"{res['auc']:.3f}")
        c2.metric("Accuracy (test)", f"{res['accuracy']:.2%}")
        c3.metric("Train / Test", f"{res['n_train']} / {res['n_test']}")

        fpr, tpr = res["roc"]
        roc_fig = go.Figure()
        roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"AUC={res['auc']:.3f}"))
        roc_fig.add_trace(
            go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines",
                line=dict(dash="dash", color="grey"), showlegend=False,
            )
        )
        roc_fig.update_layout(title="ROC curve", xaxis_title="FPR", yaxis_title="TPR", height=380)

        cm = res["confusion_matrix"]
        cm_fig = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["pred loss", "pred win"],
                y=["actual loss", "actual win"],
                text=cm,
                texttemplate="%{text}",
                colorscale="Blues",
            )
        )
        cm_fig.update_layout(title="Confusion matrix", height=380)

        c1, c2 = st.columns(2)
        c1.plotly_chart(roc_fig, use_container_width=True)
        c2.plotly_chart(cm_fig, use_container_width=True)

        st.subheader("Влияние признаков (коэффициенты)")
        st.caption("Положительный коэф. — признак повышает вероятность прибыльной сделки.")
        st.dataframe(
            res["importance"].head(15).style.format({"coef": "{:+.3f}"}),
            use_container_width=True,
        )

        st.markdown("---")
        st.subheader("Предсказание для новой сделки")
        c1, c2, c3 = st.columns(3)
        sym_in = c1.selectbox("Символ", sorted(fdf["symbol"].unique()))
        side_in = c2.selectbox(
            "Тип",
            sorted(fdf["side"].unique()) if "side" in fdf.columns else ["buy"],
        )
        vol_in = c3.number_input("Объём", value=0.01, step=0.01, min_value=0.01)
        c4, c5, c6 = st.columns(3)
        hour_in = c4.slider("Час входа", 0, 23, 12)
        wd_in = c5.selectbox(
            "День недели",
            list(range(7)),
            format_func=lambda i: ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"][i],
        )
        dur_in = c6.number_input("Длительность, мин", value=60, min_value=1)

        prob = M.predict_trade(res["model"], sym_in, side_in, vol_in, hour_in, wd_in, dur_in)
        st.metric("Вероятность прибыльной сделки", f"{prob * 100:.1f}%")
        st.caption(
            "⚠️ Модель основана на исторических данных одного трейдера и не учитывает "
            "рыночный контекст — это оценка склонности, а не торговый сигнал."
        )


st.sidebar.markdown("---")
st.sidebar.caption("Pet-project · Streamlit · Pandas · scikit-learn · Plotly · Seaborn")
