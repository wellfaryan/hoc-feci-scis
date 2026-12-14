from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class EvaluationReport:
    """Comprehensive comparative accuracy report across segments and calendar regimes."""

    overall_summary: pd.DataFrame
    calendar_tag_metrics: pd.DataFrame
    ramadan_phase_metrics: pd.DataFrame
    customer_metrics: pd.DataFrame
    warehouse_metrics: pd.DataFrame
    monthly_metrics: pd.DataFrame
    fold_details: pd.DataFrame


def compute_forecast_metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """
    Compute WAPE (%), MAE, and Forecast Bias (%) on aligned arrays.
    Bias (%) = sum(pred - actual) / sum(actual) * 100 (positive = over-forecast).
    """
    act = np.asarray(actual, dtype=np.float64)
    prd = np.asarray(pred, dtype=np.float64)
    if act.size == 0:
        return {"WAPE_Pct": 0.0, "MAE": 0.0, "Bias_Pct": 0.0, "Total_Actual": 0.0, "Total_Pred": 0.0}

    total_actual = float(np.sum(act))
    total_pred = float(np.sum(prd))
    abs_err = float(np.sum(np.abs(act - prd)))
    mae = float(np.mean(np.abs(act - prd)))

    if total_actual > 0.0:
        wape = (abs_err / total_actual) * 100.0
        bias = ((total_pred - total_actual) / total_actual) * 100.0
    else:
        wape = 0.0
        bias = 0.0

    return {
        "WAPE_Pct": round(wape, 2),
        "MAE": round(mae, 2),
        "Bias_Pct": round(bias, 2),
        "Total_Actual": round(total_actual, 2),
        "Total_Pred": round(total_pred, 2),
    }


def _evaluate_by_group(
    eval_df: pd.DataFrame,
    group_cols: list[str],
    rename_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    if eval_df.empty:
        return pd.DataFrame()

    rows: list[dict] = []
    for keys, grp in eval_df.groupby(group_cols, observed=True, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base_row = {col: val for col, val in zip(group_cols, keys)}
        if rename_map:
            base_row = {rename_map.get(k, k): v for k, v in base_row.items()}

        m_exist = compute_forecast_metrics(grp["Actual_Orders"].values, grp["Existing_Pred"].values)
        m_tfm = compute_forecast_metrics(grp["Actual_Orders"].values, grp["TimesFM_Pred"].values)

        base_row.update(
            {
                "Actual_Orders": int(round(m_exist["Total_Actual"])),
                "Existing_WAPE_Pct": m_exist["WAPE_Pct"],
                "TimesFM_WAPE_Pct": m_tfm["WAPE_Pct"],
                "WAPE_Delta_Pct": round(m_tfm["WAPE_Pct"] - m_exist["WAPE_Pct"], 2),
                "Existing_MAE": m_exist["MAE"],
                "TimesFM_MAE": m_tfm["MAE"],
                "Existing_Bias_Pct": m_exist["Bias_Pct"],
                "TimesFM_Bias_Pct": m_tfm["Bias_Pct"],
            }
        )
        rows.append(base_row)

    return pd.DataFrame(rows)


def evaluate_shadow_predictions(eval_df: pd.DataFrame) -> EvaluationReport:
    """
    Evaluate Existing Engine vs TimesFM 2.5 on identical dates, entities, and calendar tags.

    Expected columns in eval_df:
    ['Date', 'Warehouse', 'Brand', 'Channel', 'Seasonal_Phase', 'Calendar_Tag',
     'Actual_Orders', 'Existing_Pred', 'TimesFM_Pred'] (plus optional 'Fold').
    """
    if eval_df is None or eval_df.empty:
        empty = pd.DataFrame()
        return EvaluationReport(
            overall_summary=empty,
            calendar_tag_metrics=empty,
            ramadan_phase_metrics=empty,
            customer_metrics=empty,
            warehouse_metrics=empty,
            monthly_metrics=empty,
            fold_details=empty,
        )

    df = eval_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df["Year_Month"] = df["Date"].dt.strftime("%Y-%m")

    m_exist = compute_forecast_metrics(df["Actual_Orders"].values, df["Existing_Pred"].values)
    m_tfm = compute_forecast_metrics(df["Actual_Orders"].values, df["TimesFM_Pred"].values)

    overall_summary = pd.DataFrame(
        [
            {
                "Engine": "Existing Engine (Default)",
                "WAPE_Pct": m_exist["WAPE_Pct"],
                "MAE": m_exist["MAE"],
                "Bias_Pct": m_exist["Bias_Pct"],
                "Total_Actual": int(round(m_exist["Total_Actual"])),
                "Total_Predicted": int(round(m_exist["Total_Pred"])),
            },
            {
                "Engine": "TimesFM 2.5 (Shadow)",
                "WAPE_Pct": m_tfm["WAPE_Pct"],
                "MAE": m_tfm["MAE"],
                "Bias_Pct": m_tfm["Bias_Pct"],
                "Total_Actual": int(round(m_tfm["Total_Actual"])),
                "Total_Predicted": int(round(m_tfm["Total_Pred"])),
            },
        ]
    )

    calendar_tag_metrics = _evaluate_by_group(df, ["Calendar_Tag"])
    ramadan_phase_metrics = _evaluate_by_group(df, ["Seasonal_Phase"])
    customer_metrics = _evaluate_by_group(df, ["Brand"], rename_map={"Brand": "Customer_Brand"})
    warehouse_metrics = _evaluate_by_group(df, ["Warehouse"])
    monthly_metrics = _evaluate_by_group(df, ["Year_Month"])

    if "Fold" in df.columns:
        fold_details = _evaluate_by_group(df, ["Fold"])
    else:
        fold_details = pd.DataFrame()

    return EvaluationReport(
        overall_summary=overall_summary,
        calendar_tag_metrics=calendar_tag_metrics,
        ramadan_phase_metrics=ramadan_phase_metrics,
        customer_metrics=customer_metrics,
        warehouse_metrics=warehouse_metrics,
        monthly_metrics=monthly_metrics,
        fold_details=fold_details,
    )


def run_rolling_origin_backtest(
    df_active: pd.DataFrame,
    seasonal_calendar_df: pd.DataFrame | None,
    fold_horizon_days: int = 14,
    n_folds: int = 2,
    training_window: str = "24-Month Recency Weighted",
    recency_weight: float = 3.0,
    payday_start: int = 25,
    payday_end: int = 2,
    timesfm_context_length: int = 512,
    timesfm_batch_size: int = 32,
) -> EvaluationReport:
    """
    Perform strict leak-free rolling-origin backtesting comparing Existing Engine vs TimesFM 2.5.
    For each fold k, training data is strictly truncated at cutoff_date = max_date - k * fold_horizon_days,
    and forecasts are generated only for (cutoff_date + 1 .. cutoff_date + fold_horizon_days).
    """
    from src.business_logic.forecaster import generate_baseline_and_seasonal_forecast

    if df_active is None or df_active.empty:
        return evaluate_shadow_predictions(pd.DataFrame())

    df = df_active.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    max_date = df["date"].max()
    min_date = df["date"].min()
    total_span_days = (max_date - min_date).days + 1

    # Ensure at least 45 days of history remain before the earliest fold cutoff
    max_possible_folds = max(0, (total_span_days - 45) // max(1, fold_horizon_days))
    actual_folds = min(int(n_folds), max_possible_folds)
    if actual_folds <= 0:
        return evaluate_shadow_predictions(pd.DataFrame())

    fold_frames: list[pd.DataFrame] = []
    for fold_idx in range(actual_folds, 0, -1):
        test_end = max_date - pd.Timedelta(days=(fold_idx - 1) * fold_horizon_days)
        test_start = test_end - pd.Timedelta(days=fold_horizon_days - 1)
        train_cutoff = test_start - pd.Timedelta(days=1)

        # Strict cutoff: zero future data leakage
        train_slice = df.loc[df["date"] <= train_cutoff].copy()
        test_slice = df.loc[(df["date"] >= test_start) & (df["date"] <= test_end)].copy()
        if train_slice.empty or test_slice.empty:
            continue

        # Run Shadow Mode on truncated history
        res = generate_baseline_and_seasonal_forecast(
            df_active=train_slice,
            seasonal_calendar_df=seasonal_calendar_df,
            horizon_days=fold_horizon_days,
            training_window=training_window,
            recency_weight=recency_weight,
            payday_start=payday_start,
            payday_end=payday_end,
            batch_by_warehouse=True,
            engine_mode="Model Comparison (Shadow Mode)",
            timesfm_context_length=timesfm_context_length,
            timesfm_batch_size=timesfm_batch_size,
            run_rolling_backtest=False,
        )

        if res.daily_forecast.empty or res.shadow_forecast is None or res.shadow_forecast.empty:
            continue

        actual_grp = (
            test_slice.groupby(["date", "warehouse", "brand", "channel"], as_index=False)["total_order"]
            .sum()
            .rename(
                columns={
                    "date": "Date",
                    "warehouse": "Warehouse",
                    "brand": "Brand",
                    "channel": "Channel",
                    "total_order": "Actual_Orders",
                }
            )
        )
        actual_grp["Date"] = pd.to_datetime(actual_grp["Date"]).dt.normalize()

        base_pred = res.daily_forecast[
            [
                "Date",
                "Warehouse",
                "Brand",
                "Channel",
                "Seasonal_Phase",
                "Calendar_Tag",
                "Total_Forecast_Orders",
            ]
        ].rename(columns={"Total_Forecast_Orders": "Existing_Pred"})

        tfm_pred = res.shadow_forecast[
            ["Date", "Warehouse", "Brand", "Channel", "Total_Forecast_Orders"]
        ].rename(columns={"Total_Forecast_Orders": "TimesFM_Pred"})

        merged = base_pred.merge(
            tfm_pred, on=["Date", "Warehouse", "Brand", "Channel"], how="inner"
        ).merge(
            actual_grp, on=["Date", "Warehouse", "Brand", "Channel"], how="left"
        )
        merged["Actual_Orders"] = merged["Actual_Orders"].fillna(0.0)
        merged["Fold"] = f"Fold {actual_folds - fold_idx + 1} ({test_start.strftime('%Y-%m-%d')}..{test_end.strftime('%Y-%m-%d')})"
        fold_frames.append(merged)

    if not fold_frames:
        return evaluate_shadow_predictions(pd.DataFrame())

    all_eval = pd.concat(fold_frames, ignore_index=True)
    return evaluate_shadow_predictions(all_eval)