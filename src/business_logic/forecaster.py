from __future__ import annotations

from dataclasses import dataclass
import gc
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.business_logic.calendar_engine import classify_gregorian_tag, map_ramadan_phases
from src.config.settings import COLD_START_MIN_DAYS, DEFAULT_RECENCY_WEIGHT, RAMADAN_PHASES


@dataclass
class ForecastOutput:
    daily_forecast: pd.DataFrame
    overall_wape: float
    overall_mape: float
    warehouse_metrics: pd.DataFrame
    cold_start_pairs: list[tuple[str, str]]
    phase_multipliers: dict[str, float]
    event_multipliers: dict[str, float]


def _compute_error_metrics(actual: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    total_actual = float(np.sum(actual))
    wape = float(np.sum(np.abs(actual - pred)) / total_actual * 100.0) if total_actual > 0 else 0.0
    non_zero = actual > 0
    mape = (
        float(np.mean(np.abs((actual[non_zero] - pred[non_zero]) / actual[non_zero])) * 100.0)
        if np.any(non_zero)
        else 0.0
    )
    return round(wape, 2), round(mape, 2)


def generate_baseline_and_seasonal_forecast(
    df_active: pd.DataFrame,
    seasonal_calendar_df: pd.DataFrame | None,
    horizon_days: int = 30,
    training_window: str = "24-Month Recency Weighted",
    recency_weight: float = DEFAULT_RECENCY_WEIGHT,
    payday_start: int = 25,
    payday_end: int = 2,
    batch_by_warehouse: bool = True,
) -> ForecastOutput:
    """
    Train recency-weighted baseline model strictly on df_active, enforce 30-day cold-start,
    and apply 4-phase Ramadan + Double Day/Payday overlap dominance (BR-01, BR-02, BR-05, BR-07, BR-08).
    """
    empty_cols = [
        "Date",
        "Warehouse",
        "Brand",
        "Channel",
        "Seasonal_Phase",
        "Calendar_Tag",
        "Baseline_Orders",
        "Seasonal_Uplift",
        "Campaign_Uplift",
        "New_Client_Orders",
        "Total_Forecast_Orders",
    ]
    if df_active is None or df_active.empty:
        return ForecastOutput(
            daily_forecast=pd.DataFrame(columns=empty_cols),
            overall_wape=0.0,
            overall_mape=0.0,
            warehouse_metrics=pd.DataFrame(columns=["Warehouse", "WAPE_Pct", "MAPE_Pct"]),
            cold_start_pairs=[],
            phase_multipliers={p: 1.0 for p in RAMADAN_PHASES},
            event_multipliers={"Normal Day": 1.0, "Payday": 1.0, "Double Day": 1.0},
        )

    df = df_active[["date", "warehouse", "brand", "channel", "total_order"]].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["total_order"] = df["total_order"].astype(np.float32)
    max_hist_date = df["date"].max()

    # Apply training window cutoff (BR-01)
    if training_window == "Last 12 Months":
        cutoff_date = max_hist_date - pd.Timedelta(days=364)
        df_train_scope = df.loc[df["date"] >= cutoff_date].copy()
    else:
        df_train_scope = df.copy()
    del df

    # Check 30-day cold-start rule per (warehouse, brand) (BR-05)
    pair_day_counts = df_train_scope.groupby(["warehouse", "brand"])["date"].nunique()
    eligible_pairs = set(pair_day_counts[pair_day_counts >= COLD_START_MIN_DAYS].index.tolist())
    cold_start_pairs = sorted(
        pair_day_counts[pair_day_counts < COLD_START_MIN_DAYS].index.tolist()
    )

    df_eligible = df_train_scope[
        df_train_scope.set_index(["warehouse", "brand"]).index.isin(eligible_pairs)
    ].copy()
    del df_train_scope

    if df_eligible.empty:
        return ForecastOutput(
            daily_forecast=pd.DataFrame(columns=empty_cols),
            overall_wape=0.0,
            overall_mape=0.0,
            warehouse_metrics=pd.DataFrame(columns=["Warehouse", "WAPE_Pct", "MAPE_Pct"]),
            cold_start_pairs=cold_start_pairs,
            phase_multipliers={p: 1.0 for p in RAMADAN_PHASES},
            event_multipliers={"Normal Day": 1.0, "Payday": 1.0, "Double Day": 1.0},
        )

    # Aggregate to Warehouse x Brand x Channel x Date grain (DEC-002)
    daily_grp = (
        df_eligible.groupby(["date", "warehouse", "brand", "channel"], as_index=False)["total_order"]
        .sum()
    )
    del df_eligible
    daily_grp["total_order"] = daily_grp["total_order"].astype(np.float32)

    # Use category dtype on dimension keys to save RAM during cross-join
    series_keys = daily_grp[["warehouse", "brand", "channel"]].drop_duplicates().copy()
    for col in ["warehouse", "brand", "channel"]:
        series_keys[col] = series_keys[col].astype("category")
        daily_grp[col] = daily_grp[col].astype(series_keys[col].dtype)

    # Complete missing dates per active series with 0 so daily rate is unbiased
    all_dates = pd.date_range(daily_grp["date"].min(), max_hist_date, freq="D")
    grid = series_keys.merge(pd.DataFrame({"date": all_dates}), how="cross")
    panel = grid.merge(daily_grp, on=["date", "warehouse", "brand", "channel"], how="left")
    del grid, daily_grp
    panel["total_order"] = panel["total_order"].fillna(0.0).astype(np.float32)

    # Tag Gregorian calendar & 4-phase Ramadan on historical panel (compute per unique date first)
    unique_hist_dates = pd.DataFrame({"date": all_dates})
    unique_hist_dates["calendar_tag"] = classify_gregorian_tag(
        unique_hist_dates["date"], payday_start, payday_end
    ).astype("category")
    hist_phases, _ = map_ramadan_phases(unique_hist_dates["date"], seasonal_calendar_df)
    unique_hist_dates["seasonal_phase"] = pd.Series(hist_phases, index=unique_hist_dates.index).astype("category")
    unique_hist_dates["dow"] = unique_hist_dates["date"].dt.dayofweek.astype(np.int8)

    year2_start = max_hist_date - pd.Timedelta(days=364)
    unique_hist_dates["sample_weight"] = np.where(
        unique_hist_dates["date"] >= year2_start, np.float32(recency_weight), np.float32(1.0)
    )

    panel = panel.merge(unique_hist_dates, on="date", how="left")

    # 1. Learn historical 4-phase Ramadan multipliers relative to Regular Season
    regular_mask = panel["seasonal_phase"] == "Regular Season"
    reg_w_mean = (
        np.average(panel.loc[regular_mask, "total_order"], weights=panel.loc[regular_mask, "sample_weight"])
        if regular_mask.any()
        else 1.0
    )
    reg_w_mean = max(float(reg_w_mean), 1e-6)

    phase_multipliers: dict[str, float] = {"Regular Season": 1.0}
    for phase in RAMADAN_PHASES:
        p_mask = panel["seasonal_phase"] == phase
        if p_mask.any():
            p_mean = float(
                np.average(panel.loc[p_mask, "total_order"], weights=panel.loc[p_mask, "sample_weight"])
            )
            phase_multipliers[phase] = max(0.1, round(p_mean / reg_w_mean, 4))
        else:
            phase_multipliers[phase] = 1.0

    # 2. Deseasonalize by Ramadan phase, then learn Double Day & Payday multipliers
    panel["hist_phase_mult"] = (
        panel["seasonal_phase"].astype(str).map(phase_multipliers).fillna(1.0).astype(np.float32)
    )
    panel["deseasonalized_orders"] = (panel["total_order"] / panel["hist_phase_mult"]).astype(np.float32)

    norm_mask = panel["calendar_tag"] == "Normal Day"
    norm_w_mean = (
        np.average(
            panel.loc[norm_mask, "deseasonalized_orders"],
            weights=panel.loc[norm_mask, "sample_weight"],
        )
        if norm_mask.any()
        else 1.0
    )
    norm_w_mean = max(float(norm_w_mean), 1e-6)

    event_multipliers: dict[str, float] = {"Normal Day": 1.0}
    for tag in ["Payday", "Double Day"]:
        t_mask = panel["calendar_tag"] == tag
        if t_mask.any():
            t_mean = float(
                np.average(
                    panel.loc[t_mask, "deseasonalized_orders"],
                    weights=panel.loc[t_mask, "sample_weight"],
                )
            )
            event_multipliers[tag] = max(0.5, round(t_mean / norm_w_mean, 4))
        else:
            event_multipliers[tag] = 1.0

    # 3. Clean Normal-Day, Regular-Season baseline rate per series x day-of-week + recent trend
    panel["hist_event_mult"] = (
        panel["calendar_tag"].astype(str).map(event_multipliers).fillna(1.0).astype(np.float32)
    )
    panel["clean_base"] = (panel["deseasonalized_orders"] / panel["hist_event_mult"]).astype(np.float32)

    # Weighted DOW profile per (warehouse, brand, channel)
    panel["weighted_clean"] = (panel["clean_base"] * panel["sample_weight"]).astype(np.float32)
    dow_stats = (
        panel.groupby(["warehouse", "brand", "channel", "dow"], observed=True, as_index=False)
        .agg(w_sum=("weighted_clean", "sum"), w_tot=("sample_weight", "sum"))
    )
    dow_stats["dow_base_rate"] = (dow_stats["w_sum"] / dow_stats["w_tot"].clip(lower=1e-6)).astype(np.float32)
    dow_stats = dow_stats.drop(columns=["w_sum", "w_tot"])

    # Trend slope adjustment on recent 90 days via Ridge regression per series
    recent_cutoff = max_hist_date - pd.Timedelta(days=89)
    recent_panel = panel.loc[panel["date"] >= recent_cutoff, ["warehouse", "brand", "channel", "date", "clean_base"]].copy()
    recent_panel["t_idx"] = (recent_panel["date"] - recent_cutoff).dt.days.astype(np.float32)

    trend_rows: list[tuple[str, str, str, float]] = []
    for key, grp in recent_panel.groupby(["warehouse", "brand", "channel"], observed=True):
        if len(grp) >= 14 and float(grp["clean_base"].mean()) > 0:
            X = grp[["t_idx"]].values
            y = grp["clean_base"].values
            model = Ridge(alpha=100.0)
            model.fit(X, y)
            mean_y = float(np.mean(y))
            daily_growth = float(model.coef_[0]) / max(mean_y, 1e-6)
            trend_val = float(np.clip(daily_growth, -0.002, 0.003))
        else:
            trend_val = 0.0
        trend_rows.append((str(key[0]), str(key[1]), str(key[2]), trend_val))
    del recent_panel

    trend_df = pd.DataFrame(trend_rows, columns=["warehouse", "brand", "channel", "trend_rate"])
    trend_df["trend_rate"] = trend_df["trend_rate"].astype(np.float32)

    # Backtest evaluation on last 30 days (or available window)
    bt_start = max_hist_date - pd.Timedelta(days=min(29, len(all_dates) - 1))
    bt_panel = panel.loc[panel["date"] >= bt_start].merge(
        dow_stats,
        on=["warehouse", "brand", "channel", "dow"],
        how="left",
    )
    # Fixed multiplication operators (previously accidentally turned into '-' signs)
    bt_panel["bt_pred"] = (
        bt_panel["dow_base_rate"]
        * bt_panel["hist_phase_mult"]
        * bt_panel["hist_event_mult"]
    ).astype(np.float32)

    overall_wape, overall_mape = _compute_error_metrics(
        bt_panel["total_order"].values, bt_panel["bt_pred"].values
    )

    wh_metric_rows = []
    for wh, w_grp in bt_panel.groupby("warehouse", observed=True):
        w_wape, w_mape = _compute_error_metrics(
            w_grp["total_order"].values, w_grp["bt_pred"].values
        )
        wh_metric_rows.append({"Warehouse": str(wh), "WAPE_Pct": w_wape, "MAPE_Pct": w_mape})
    wh_metrics_df = pd.DataFrame(wh_metric_rows)

    del panel, bt_panel
    gc.collect()

    # 4. Generate Future Daily Forecast Grid (batched by warehouse when enabled to prevent OOM)
    future_dates = pd.date_range(
        max_hist_date + pd.Timedelta(days=1), periods=int(horizon_days), freq="D"
    )
    future_cal_df = pd.DataFrame({"Date": future_dates})
    future_cal_df["dow"] = future_cal_df["Date"].dt.dayofweek.astype(np.int8)
    future_cal_df["step_ahead"] = (future_cal_df["Date"] - max_hist_date).dt.days.clip(upper=60).astype(np.float32)
    future_cal_df["Calendar_Tag"] = classify_gregorian_tag(
        future_cal_df["Date"], payday_start, payday_end
    )
    fut_phases, fut_adj = map_ramadan_phases(future_cal_df["Date"], seasonal_calendar_df)
    future_cal_df["Seasonal_Phase"] = fut_phases
    future_cal_df["manual_adj"] = np.asarray(fut_adj, dtype=np.float32)
    future_cal_df["hist_phase_mult"] = (
        future_cal_df["Seasonal_Phase"].map(phase_multipliers).fillna(1.0).astype(np.float32)
    )
    future_cal_df["seasonal_index"] = (
        future_cal_df["hist_phase_mult"] * (1.0 + future_cal_df["manual_adj"])
    ).clip(lower=0.0).astype(np.float32)
    future_cal_df["event_mult"] = (
        future_cal_df["Calendar_Tag"].map(event_multipliers).fillna(1.0).astype(np.float32)
    )
    future_cal_df = future_cal_df.drop(columns=["manual_adj", "hist_phase_mult"])

    # Prepare lookup table with string keys for clean merging per warehouse batch
    series_lookup = series_keys.astype({"warehouse": str, "brand": str, "channel": str}).merge(
        trend_df, on=["warehouse", "brand", "channel"], how="left"
    )
    series_lookup["trend_rate"] = series_lookup["trend_rate"].fillna(0.0).astype(np.float32)

    dow_lookup = dow_stats.astype({"warehouse": str, "brand": str, "channel": str})

    if batch_by_warehouse:
        wh_groups = [grp for _, grp in series_lookup.groupby("warehouse")]
    else:
        wh_groups = [series_lookup]

    out_parts: list[pd.DataFrame] = []
    for wh_series in wh_groups:
        fut_grid = wh_series.merge(future_cal_df, how="cross")
        fut_grid = fut_grid.merge(
            dow_lookup,
            on=["warehouse", "brand", "channel", "dow"],
            how="left",
        )
        fut_grid["dow_base_rate"] = fut_grid["dow_base_rate"].fillna(0.0).astype(np.float32)

        normal_baseline = fut_grid["dow_base_rate"] * (
            1.0 + fut_grid["trend_rate"] * fut_grid["step_ahead"]
        ).clip(lower=0.5)

        ramadan_adjusted_base = normal_baseline * fut_grid["seasonal_index"]
        calendar_adjusted_base = ramadan_adjusted_base * fut_grid["event_mult"]
        non_ramadan_calendar_base = normal_baseline * fut_grid["event_mult"]

        fut_grid["Baseline_Orders"] = np.rint(non_ramadan_calendar_base).astype(np.int32)
        total_cal_seasonal = np.rint(calendar_adjusted_base).astype(np.int32)
        fut_grid["Seasonal_Uplift"] = (total_cal_seasonal - fut_grid["Baseline_Orders"]).astype(np.int32)
        fut_grid["Campaign_Uplift"] = np.int32(0)
        fut_grid["New_Client_Orders"] = np.int32(0)
        fut_grid["Total_Forecast_Orders"] = np.maximum(
            fut_grid["Baseline_Orders"] + fut_grid["Seasonal_Uplift"], 0
        ).astype(np.int32)

        part = fut_grid.rename(
            columns={"warehouse": "Warehouse", "brand": "Brand", "channel": "Channel"}
        )[empty_cols].copy()
        out_parts.append(part)

        del fut_grid, normal_baseline, ramadan_adjusted_base, calendar_adjusted_base, non_ramadan_calendar_base
        gc.collect()

    out_df = (
        pd.concat(out_parts, ignore_index=True)
        .sort_values(["Date", "Warehouse", "Brand", "Channel"])
        .reset_index(drop=True)
    )
    del out_parts
    gc.collect()

    return ForecastOutput(
        daily_forecast=out_df,
        overall_wape=overall_wape,
        overall_mape=overall_mape,
        warehouse_metrics=wh_metrics_df,
        cold_start_pairs=cold_start_pairs,
        phase_multipliers=phase_multipliers,
        event_multipliers=event_multipliers,
    )
