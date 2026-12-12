from __future__ import annotations

from dataclasses import dataclass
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

    df = df_active.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    max_hist_date = df["date"].max()

    # Apply training window cutoff (BR-01)
    if training_window == "Last 12 Months":
        cutoff_date = max_hist_date - pd.Timedelta(days=364)
        df_train_scope = df.loc[df["date"] >= cutoff_date].copy()
    else:
        df_train_scope = df.copy()

    # Check 30-day cold-start rule per (warehouse, brand) (BR-05)
    pair_day_counts = df_train_scope.groupby(["warehouse", "brand"])["date"].nunique()
    eligible_pairs = set(pair_day_counts[pair_day_counts >= COLD_START_MIN_DAYS].index.tolist())
    cold_start_pairs = sorted(
        pair_day_counts[pair_day_counts < COLD_START_MIN_DAYS].index.tolist()
    )

    df_eligible = df_train_scope[
        df_train_scope.set_index(["warehouse", "brand"]).index.isin(eligible_pairs)
    ].copy()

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

    # Complete missing dates per active series with 0 so daily rate is unbiased
    all_dates = pd.date_range(daily_grp["date"].min(), max_hist_date, freq="D")
    series_keys = daily_grp[["warehouse", "brand", "channel"]].drop_duplicates()
    grid = (
        series_keys.assign(_k=1)
        .merge(pd.DataFrame({"date": all_dates, "_k": 1}), on="_k")
        .drop(columns=["_k"])
    )
    panel = grid.merge(daily_grp, on=["date", "warehouse", "brand", "channel"], how="left")
    panel["total_order"] = panel["total_order"].fillna(0.0)

    # Tag Gregorian calendar & 4-phase Ramadan on historical panel
    panel["calendar_tag"] = classify_gregorian_tag(panel["date"], payday_start, payday_end)
    panel["seasonal_phase"], _ = map_ramadan_phases(panel["date"], seasonal_calendar_df)
    panel["dow"] = panel["date"].dt.dayofweek

    # Sample weights: Year 2 (last 365 days) gets recency_weight vs 1.0 for Year 1 (BR-01)
    year2_start = max_hist_date - pd.Timedelta(days=364)
    panel["sample_weight"] = np.where(panel["date"] >= year2_start, float(recency_weight), 1.0)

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
    panel["hist_phase_mult"] = panel["seasonal_phase"].map(phase_multipliers).fillna(1.0)
    panel["deseasonalized_orders"] = panel["total_order"] / panel["hist_phase_mult"]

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
    panel["hist_event_mult"] = panel["calendar_tag"].map(event_multipliers).fillna(1.0)
    panel["clean_base"] = panel["deseasonalized_orders"] / panel["hist_event_mult"]

    # Weighted DOW profile per (warehouse, brand, channel)
    panel["weighted_clean"] = panel["clean_base"] * panel["sample_weight"]
    dow_stats = (
        panel.groupby(["warehouse", "brand", "channel", "dow"], as_index=False)
        .agg(w_sum=("weighted_clean", "sum"), w_tot=("sample_weight", "sum"))
    )
    dow_stats["dow_base_rate"] = dow_stats["w_sum"] / dow_stats["w_tot"].clip(lower=1e-6)

    # Trend slope adjustment on recent 90 days via Ridge regression per series
    recent_cutoff = max_hist_date - pd.Timedelta(days=89)
    recent_panel = panel.loc[panel["date"] >= recent_cutoff].copy()
    recent_panel["t_idx"] = (recent_panel["date"] - recent_cutoff).dt.days

    trend_factors: dict[tuple[str, str, str], float] = {}
    for key, grp in recent_panel.groupby(["warehouse", "brand", "channel"]):
        if len(grp) >= 14 and grp["clean_base"].mean() > 0:
            X = grp[["t_idx"]].values
            y = grp["clean_base"].values
            model = Ridge(alpha=100.0)
            model.fit(X, y)
            mean_y = float(np.mean(y))
            daily_growth = float(model.coef_[0]) / max(mean_y, 1e-6)
            # Clamp daily growth to conservative bounds [-0.2%, +0.3% per day]
            trend_factors[key] = float(np.clip(daily_growth, -0.002, 0.003))
        else:
            trend_factors[key] = 0.0

    # Backtest evaluation on last 30 days (or available window)
    bt_start = max_hist_date - pd.Timedelta(days=min(29, len(all_dates) - 1))
    bt_panel = panel.loc[panel["date"] >= bt_start].merge(
        dow_stats[["warehouse", "brand", "channel", "dow", "dow_base_rate"]],
        on=["warehouse", "brand", "channel", "dow"],
        how="left",
    )
    bt_panel["bt_pred"] = (
        bt_panel["dow_base_rate"]
        * bt_panel["hist_phase_mult"]
        * bt_panel["hist_event_mult"]
    )
    overall_wape, overall_mape = _compute_error_metrics(
        bt_panel["total_order"].values, bt_panel["bt_pred"].values
    )

    wh_metric_rows = []
    for wh, w_grp in bt_panel.groupby("warehouse"):
        w_wape, w_mape = _compute_error_metrics(
            w_grp["total_order"].values, w_grp["bt_pred"].values
        )
        wh_metric_rows.append({"Warehouse": wh, "WAPE_Pct": w_wape, "MAPE_Pct": w_mape})
    wh_metrics_df = pd.DataFrame(wh_metric_rows)

    # 4. Generate Future Daily Forecast Grid
    future_dates = pd.date_range(
        max_hist_date + pd.Timedelta(days=1), periods=int(horizon_days), freq="D"
    )
    fut_grid = (
        series_keys.assign(_k=1)
        .merge(pd.DataFrame({"Date": future_dates, "_k": 1}), on="_k")
        .drop(columns=["_k"])
    )
    fut_grid["dow"] = fut_grid["Date"].dt.dayofweek
    fut_grid["step_ahead"] = (fut_grid["Date"] - max_hist_date).dt.days
    fut_grid = fut_grid.merge(
        dow_stats[["warehouse", "brand", "channel", "dow", "dow_base_rate"]],
        on=["warehouse", "brand", "channel", "dow"],
        how="left",
    )
    fut_grid["dow_base_rate"] = fut_grid["dow_base_rate"].fillna(0.0)
    fut_grid["trend_rate"] = fut_grid.apply(
        lambda r: trend_factors.get((r["warehouse"], r["brand"], r["channel"]), 0.0),
        axis=1,
    )
    fut_grid["normal_baseline"] = fut_grid["dow_base_rate"] * (
        1.0 + fut_grid["trend_rate"] * fut_grid["step_ahead"].clip(upper=60)
    ).clip(lower=0.5)

    fut_grid["Calendar_Tag"] = classify_gregorian_tag(
        fut_grid["Date"], payday_start, payday_end
    )
    fut_grid["Seasonal_Phase"], fut_grid["manual_adj"] = map_ramadan_phases(
        fut_grid["Date"], seasonal_calendar_df
    )

    # BR-08: Seasonal Base Dominance (Ramadan x Double Day / Payday Overlap)
    fut_grid["hist_phase_mult"] = fut_grid["Seasonal_Phase"].map(phase_multipliers).fillna(1.0)
    fut_grid["seasonal_index"] = (
        fut_grid["hist_phase_mult"] * (1.0 + fut_grid["manual_adj"])
    ).clip(lower=0.0)
    fut_grid["event_mult"] = fut_grid["Calendar_Tag"].map(event_multipliers).fillna(1.0)

    # Step 1: Ramadan-Adjusted Base Potential
    fut_grid["ramadan_adjusted_base"] = fut_grid["normal_baseline"] * fut_grid["seasonal_index"]
    # Step 2: Calendar-Adjusted Base (Double Day / Payday multiplies on top of Ramadan Base)
    fut_grid["calendar_adjusted_base"] = fut_grid["ramadan_adjusted_base"] * fut_grid["event_mult"]
    # Non-Ramadan Calendar Base (for clean decomposition of Baseline vs Seasonal Uplift)
    fut_grid["non_ramadan_calendar_base"] = fut_grid["normal_baseline"] * fut_grid["event_mult"]

    fut_grid["Baseline_Orders"] = fut_grid["non_ramadan_calendar_base"].round().astype(int)
    fut_grid["Total_Calendar_Seasonal"] = fut_grid["calendar_adjusted_base"].round().astype(int)
    fut_grid["Seasonal_Uplift"] = (
        fut_grid["Total_Calendar_Seasonal"] - fut_grid["Baseline_Orders"]
    )
    fut_grid["Campaign_Uplift"] = 0
    fut_grid["New_Client_Orders"] = 0
    fut_grid["Total_Forecast_Orders"] = (
        fut_grid["Baseline_Orders"] + fut_grid["Seasonal_Uplift"]
    ).clip(lower=0)

    out_df = fut_grid.rename(
        columns={"warehouse": "Warehouse", "brand": "Brand", "channel": "Channel"}
    )[empty_cols].sort_values(["Date", "Warehouse", "Brand", "Channel"]).reset_index(drop=True)

    return ForecastOutput(
        daily_forecast=out_df,
        overall_wape=overall_wape,
        overall_mape=overall_mape,
        warehouse_metrics=wh_metrics_df,
        cold_start_pairs=cold_start_pairs,
        phase_multipliers=phase_multipliers,
        event_multipliers=event_multipliers,
    )