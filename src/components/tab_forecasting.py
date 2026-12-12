from __future__ import annotations

import pandas as pd
import streamlit as st

from src.business_logic.forecaster import generate_baseline_and_seasonal_forecast
from src.config.settings import (
    DEFAULT_FORECAST_DAYS,
    DEFAULT_PAYDAY_END,
    DEFAULT_PAYDAY_START,
    DEFAULT_RECENCY_WEIGHT,
    MAX_FORECAST_DAYS,
    MIN_FORECAST_DAYS,
    RAMADAN_PHASES,
)
from src.services.benchmark_assistant import get_advisory_market_benchmarks


def render_tab_forecasting() -> None:
    st.subheader("2. Baseline & 4-Phase Ramadan Seasonal Forecasting Engine")

    df_active = st.session_state.get("df_active")
    if df_active is None or df_active.empty:
        st.warning("Please ingest and validate historical data in Tab 1 first.")
        return

    c1, c2, c3, c4 = st.columns(4)
    horizon_days = c1.number_input(
        "Forecast Horizon (Days)",
        min_value=MIN_FORECAST_DAYS,
        max_value=MAX_FORECAST_DAYS,
        value=DEFAULT_FORECAST_DAYS,
        step=1,
        help="Use 365 for a full-year projection (e.g., Full Year 2027).",
    )
    training_window = c2.selectbox(
        "Training Window (BR-01)",
        ["24-Month Recency Weighted", "Last 12 Months"],
        help="Use 24-Month Recency Weighted when forecasting a full 365-day annual cycle.",
    )
    recency_weight = c3.number_input(
        "Year 2 Recency Weight",
        min_value=1.0,
        max_value=10.0,
        value=DEFAULT_RECENCY_WEIGHT,
        step=0.5,
    )
    payday_start = c4.number_input(
        "Payday Start Day", min_value=1, max_value=31, value=DEFAULT_PAYDAY_START
    )
    payday_end = st.number_input(
        "Payday End Day", min_value=1, max_value=28, value=DEFAULT_PAYDAY_END
    )

    st.session_state["payday_start"] = int(payday_start)
    st.session_state["payday_end"] = int(payday_end)

    st.markdown("### 4-Phase Ramadan & Idul Fitri Seasonal Calendar (`BR-07`, `BR-08`)")
    st.caption(
        "When `Double Day` or `Payday` falls inside a Ramadan phase, campaign uplift multiplies "
        "on top of the Ramadan-Adjusted Base rather than a Normal Day baseline. "
        "Ensure both historical years and target forecast year (e.g., 2027) are listed."
    )
    default_cal = st.session_state.get(
        "seasonal_calendar_df",
        pd.DataFrame(
            columns=[
                "year",
                "seasonal_phase",
                "start_date",
                "end_date",
                "manual_uplift_adj_pct",
                "market_benchmark_note",
            ]
        ),
    )
    edited_cal = st.data_editor(
        default_cal,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "year": st.column_config.NumberColumn(
                "Year", min_value=2020, max_value=2035, step=1, format="%d", required=True
            ),
            "seasonal_phase": st.column_config.SelectboxColumn(
                "Seasonal Phase", options=RAMADAN_PHASES, required=True
            ),
            "start_date": st.column_config.DateColumn(
                "Start Date", format="YYYY-MM-DD", required=True
            ),
            "end_date": st.column_config.DateColumn(
                "End Date", format="YYYY-MM-DD", required=True
            ),
            "manual_uplift_adj_pct": st.column_config.NumberColumn(
                "Manual Uplift Adj (e.g. 0.05 = +5%)", step=0.01, format="%.2f", default=0.0
            ),
            "market_benchmark_note": st.column_config.TextColumn("Market Benchmark Note"),
        },
        key="seasonal_cal_editor",
    )
    st.session_state["seasonal_calendar_df"] = edited_cal

    with st.expander("Advisory Open-Source Market Benchmark Assistant (`BR-09`)", expanded=False):
        st.caption(
            "Strictly advisory open-source macro references. Values do NOT auto-overwrite your forecast; "
            "apply desired adjustments explicitly in `manual_uplift_adj_pct` above."
        )
        st.dataframe(get_advisory_market_benchmarks(), use_container_width=True)

    if st.button("Run Baseline & Seasonal Forecast Engine", type="primary"):
        with st.spinner("Training recency-weighted model on active entities..."):
            res = generate_baseline_and_seasonal_forecast(
                df_active=df_active,
                seasonal_calendar_df=edited_cal,
                horizon_days=int(horizon_days),
                training_window=training_window,
                recency_weight=float(recency_weight),
                payday_start=int(payday_start),
                payday_end=int(payday_end),
            )
            st.session_state["forecast_output"] = res

    res = st.session_state.get("forecast_output")
    if res is not None:
        k1, k2, k3 = st.columns(3)
        k1.metric("Backtest Overall WAPE", f"{res.overall_wape:.2f}%")
        k2.metric("Backtest Overall MAPE", f"{res.overall_mape:.2f}%")
        k3.metric("Cold-Start Pairs (<30 Days, BR-05)", f"{len(res.cold_start_pairs)}")

        if res.cold_start_pairs:
            st.info(
                f"Active pairs excluded from ML baseline due to <30 actual days (`BR-05`): "
                f"{res.cold_start_pairs}. Add manual projections in Tab 3."
            )

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown("**Learned Seasonal Phase Multipliers (Active History)**")
            st.dataframe(
                pd.DataFrame(
                    [{"Phase": k, "Multiplier": v} for k, v in res.phase_multipliers.items()]
                ),
                use_container_width=True,
            )
        with col_m2:
            st.markdown("**Warehouse Backtest Accuracy**")
            st.dataframe(res.warehouse_metrics, use_container_width=True)
