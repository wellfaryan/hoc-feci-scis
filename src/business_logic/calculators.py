from __future__ import annotations

import math
import numpy as np
import pandas as pd


def calculate_manpower_plan(
    forecast_df: pd.DataFrame,
    manpower_params_df: pd.DataFrame,
) -> pd.DataFrame:
    """Line-based packing capacity & interactive gap simulation per Warehouse x Date (BR-06A)."""
    cols = [
        "Date",
        "Week",
        "Warehouse",
        "Seasonal_Phase",
        "Calendar_Tag",
        "Total_Forecast_Orders",
        "Target_Processed_Pct",
        "Target_Orders",
        "Active_Packing_Lines",
        "Available_MP",
        "MP_Per_Line",
        "Prod_Per_Hour_Per_Line",
        "Effective_Work_Hours",
        "Effective_Lines_Base",
        "Existing_Capacity",
        "Initial_Order_Gap",
        "Capacity_Status",
        "Adj_Packing_Lines",
        "Adj_MP",
        "Adj_Work_Hours",
        "Adj_Target_Pct",
        "Effective_Lines_Adj",
        "Adjusted_Capacity",
        "Adj_Target_Orders",
        "Remaining_Gap",
        "Adjusted_Status",
        "Required_MP_For_Adj_Lines",
    ]
    if forecast_df is None or forecast_df.empty:
        return pd.DataFrame(columns=cols)

    wh_daily = (
        forecast_df.groupby(["Date", "Warehouse"], as_index=False)
        .agg(
            Total_Forecast_Orders=("Total_Forecast_Orders", "sum"),
            Seasonal_Phase=("Seasonal_Phase", "first"),
            Calendar_Tag=("Calendar_Tag", "first"),
        )
    )

    params = manpower_params_df.copy() if manpower_params_df is not None else pd.DataFrame()
    defaults = {
        "prod_per_hour_per_line": 60.0,
        "mp_per_line": 4,
        "available_mp": 20,
        "active_packing_lines": 5,
        "effective_work_hours": 8.0,
        "target_processed_pct": 1.0,
        "adj_packing_lines": 0,
        "adj_mp": 0,
        "adj_work_hours": 0.0,
        "adj_target_pct": 0.0,
    }
    for k, v in defaults.items():
        if k not in params.columns:
            params[k] = v
        params[k] = pd.to_numeric(params[k], errors="coerce").fillna(v)

    merged = wh_daily.merge(params, left_on="Warehouse", right_on="warehouse", how="left")
    for k, v in defaults.items():
        merged[k] = merged[k].fillna(v)

    rows = []
    for r in merged.to_dict(orient="records"):
        mp_per_line = max(1, int(r["mp_per_line"]))
        active_lines = max(0, int(r["active_packing_lines"]))
        avail_mp = max(0, int(r["available_mp"]))
        prod_hr = max(0.0, float(r["prod_per_hour_per_line"]))
        work_hrs = max(0.0, float(r["effective_work_hours"]))
        target_pct = float(r["target_processed_pct"])
        if target_pct > 1.5:
            target_pct /= 100.0

        eff_lines_base = min(active_lines, math.floor(avail_mp / mp_per_line))
        existing_cap = eff_lines_base * prod_hr * work_hrs
        target_orders = math.ceil(float(r["Total_Forecast_Orders"]) * target_pct)
        initial_gap = round(target_orders - existing_cap, 1)
        cap_status = "SHORTAGE" if initial_gap > 0 else "OK"

        # Adjustments
        adj_lines_delta = int(r["adj_packing_lines"])
        adj_mp_delta = int(r["adj_mp"])
        adj_hrs_delta = float(r["adj_work_hours"])
        adj_tgt_delta = float(r["adj_target_pct"])
        if abs(adj_tgt_delta) > 1.5:
            adj_tgt_delta /= 100.0

        adj_total_lines = max(0, active_lines + adj_lines_delta)
        adj_total_mp = max(0, avail_mp + adj_mp_delta)
        eff_lines_adj = min(adj_total_lines, math.floor(adj_total_mp / mp_per_line))
        adj_hours = max(0.0, work_hrs + adj_hrs_delta)
        adj_target_pct = max(0.0, target_pct + adj_tgt_delta)

        adj_cap = eff_lines_adj * prod_hr * adj_hours
        adj_target_orders = math.ceil(float(r["Total_Forecast_Orders"]) * adj_target_pct)
        rem_gap = round(adj_target_orders - adj_cap, 1)
        adj_status = "SHORTAGE" if rem_gap > 0 else "OK"
        req_mp_adj = eff_lines_adj * mp_per_line

        dt_val = pd.to_datetime(r["Date"])
        rows.append(
            {
                "Date": dt_val,
                "Week": dt_val.strftime("%Y-W%V"),
                "Warehouse": r["Warehouse"],
                "Seasonal_Phase": r["Seasonal_Phase"],
                "Calendar_Tag": r["Calendar_Tag"],
                "Total_Forecast_Orders": int(r["Total_Forecast_Orders"]),
                "Target_Processed_Pct": round(target_pct, 4),
                "Target_Orders": target_orders,
                "Active_Packing_Lines": active_lines,
                "Available_MP": avail_mp,
                "MP_Per_Line": mp_per_line,
                "Prod_Per_Hour_Per_Line": prod_hr,
                "Effective_Work_Hours": work_hrs,
                "Effective_Lines_Base": eff_lines_base,
                "Existing_Capacity": round(existing_cap, 1),
                "Initial_Order_Gap": initial_gap,
                "Capacity_Status": cap_status,
                "Adj_Packing_Lines": adj_lines_delta,
                "Adj_MP": adj_mp_delta,
                "Adj_Work_Hours": adj_hrs_delta,
                "Adj_Target_Pct": round(adj_tgt_delta, 4),
                "Effective_Lines_Adj": eff_lines_adj,
                "Adjusted_Capacity": round(adj_cap, 1),
                "Adj_Target_Orders": adj_target_orders,
                "Remaining_Gap": rem_gap,
                "Adjusted_Status": adj_status,
                "Required_MP_For_Adj_Lines": req_mp_adj,
            }
        )

    return pd.DataFrame(rows, columns=cols)


def calculate_cogs_projections(
    forecast_df: pd.DataFrame,
    cogs_params_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Calculate Daily, Weekly, and Monthly 5-component COGS split by Baseline vs Seasonal/Campaign (BR-06B)."""
    if forecast_df is None or forecast_df.empty:
        empty = pd.DataFrame()
        return {"daily": empty, "weekly": empty, "monthly": empty}

    wb_daily = (
        forecast_df.groupby(["Date", "Warehouse", "Brand"], as_index=False)
        .agg(
            Baseline_Orders=("Baseline_Orders", "sum"),
            Seasonal_Uplift=("Seasonal_Uplift", "sum"),
            Campaign_Uplift=("Campaign_Uplift", "sum"),
            New_Client_Orders=("New_Client_Orders", "sum"),
            Total_Forecast_Orders=("Total_Forecast_Orders", "sum"),
        )
    )
    wb_daily["Incremental_Orders"] = (
        wb_daily["Seasonal_Uplift"]
        + wb_daily["Campaign_Uplift"]
        + wb_daily["New_Client_Orders"]
    )

    params = cogs_params_df.copy() if cogs_params_df is not None else pd.DataFrame()
    rate_defaults = {
        "mp_cost_dl_idl": 2500.0,
        "rental_cost": 800.0,
        "packaging_cost": 1200.0,
        "depre_cost": 300.0,
        "claim_cost": 200.0,
    }
    for col, val in rate_defaults.items():
        if col not in params.columns:
            params[col] = val
        params[col] = pd.to_numeric(params[col], errors="coerce").fillna(val)

    if {"warehouse", "brand"}.issubset(params.columns) and not params.empty:
        merged = wb_daily.merge(
            params[["warehouse", "brand"] + list(rate_defaults.keys())],
            left_on=["Warehouse", "Brand"],
            right_on=["warehouse", "brand"],
            how="left",
        ).drop(columns=["warehouse", "brand"])
    else:
        merged = wb_daily.copy()
        for col, val in rate_defaults.items():
            merged[col] = val

    for col, val in rate_defaults.items():
        merged[col] = merged[col].fillna(val)

    merged["Unit_Total_COGS"] = sum(merged[c] for c in rate_defaults)
    merged["MP_Cost_DL_IDL"] = merged["Total_Forecast_Orders"] * merged["mp_cost_dl_idl"]
    merged["Rental_Cost"] = merged["Total_Forecast_Orders"] * merged["rental_cost"]
    merged["Packaging_Cost"] = merged["Total_Forecast_Orders"] * merged["packaging_cost"]
    merged["Depre_Cost"] = merged["Total_Forecast_Orders"] * merged["depre_cost"]
    merged["Claim_Cost"] = merged["Total_Forecast_Orders"] * merged["claim_cost"]
    merged["Baseline_COGS"] = merged["Baseline_Orders"] * merged["Unit_Total_COGS"]
    merged["Incremental_COGS"] = merged["Incremental_Orders"] * merged["Unit_Total_COGS"]
    merged["Total_COGS"] = (
        merged["MP_Cost_DL_IDL"]
        + merged["Rental_Cost"]
        + merged["Packaging_Cost"]
        + merged["Depre_Cost"]
        + merged["Claim_Cost"]
    )

    dt_col = pd.to_datetime(merged["Date"])
    merged["Week"] = dt_col.dt.strftime("%Y-W%V")
    merged["Month"] = dt_col.dt.strftime("%Y-%m")

    value_cols = [
        "Baseline_Orders",
        "Incremental_Orders",
        "Total_Forecast_Orders",
        "MP_Cost_DL_IDL",
        "Rental_Cost",
        "Packaging_Cost",
        "Depre_Cost",
        "Claim_Cost",
        "Baseline_COGS",
        "Incremental_COGS",
        "Total_COGS",
    ]

    daily_out = merged[["Date", "Warehouse", "Brand"] + value_cols].copy()
    weekly_out = merged.groupby(["Week", "Warehouse", "Brand"], as_index=False)[value_cols].sum()
    monthly_out = merged.groupby(["Month", "Warehouse", "Brand"], as_index=False)[value_cols].sum()

    return {"daily": daily_out, "weekly": weekly_out, "monthly": monthly_out}


def _largest_remainder_round(exact_values: np.ndarray, target_sum: int) -> np.ndarray:
    """Allocate integer counts that reconcile 100% with target_sum."""
    if len(exact_values) == 0:
        return np.array([], dtype=int)
    floored = np.floor(exact_values).astype(int)
    remainder = int(target_sum - np.sum(floored))
    if remainder > 0:
        fracs = exact_values - floored
        order = np.argsort(-fracs)
        floored[order[:remainder]] += 1
    elif remainder < 0:
        fracs = exact_values - floored
        order = np.argsort(fracs)
        for idx in order:
            if remainder == 0:
                break
            if floored[idx] > 0:
                floored[idx] -= 1
                remainder += 1
    return floored


def allocate_courier_service(
    forecast_df: pd.DataFrame,
    df_active: pd.DataFrame,
    scenarios_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Split Warehouse x Brand x Channel x Date orders across Courier x Service Type
    with exact integer reconciliation and Idul Fitri Cut-Off flags (BR-06B, BR-07).
    """
    cols = [
        "Date",
        "Warehouse",
        "Brand",
        "Channel",
        "Seasonal_Phase",
        "Idul_Fitri_Cutoff_Flag",
        "Courier",
        "Service_Type",
        "Share_Pct",
        "Allocated_Orders",
    ]
    if forecast_df is None or forecast_df.empty:
        return pd.DataFrame(columns=cols)

    # Build recent 90-day active historical shares per (Warehouse, Brand, Channel) and fallback (Warehouse, Channel)
    brand_shares: dict[tuple[str, str, str], pd.DataFrame] = {}
    wh_ch_shares: dict[tuple[str, str], pd.DataFrame] = {}

    if df_active is not None and not df_active.empty:
        hist = df_active.copy()
        hist["date"] = pd.to_datetime(hist["date"])
        recent_cut = hist["date"].max() - pd.Timedelta(days=89)
        recent = hist.loc[hist["date"] >= recent_cut]
        if recent.empty:
            recent = hist

        wbc = recent.groupby(["warehouse", "brand", "channel", "courier", "service_type"], as_index=False)["total_order"].sum()
        for (w, b, c), grp in wbc.groupby(["warehouse", "brand", "channel"]):
            tot = grp["total_order"].sum()
            if tot > 0:
                g = grp[["courier", "service_type", "total_order"]].copy()
                g["share"] = g["total_order"] / tot
                brand_shares[(w, b, c)] = g[["courier", "service_type", "share"]]

        wc = recent.groupby(["warehouse", "channel", "courier", "service_type"], as_index=False)["total_order"].sum()
        for (w, c), grp in wc.groupby(["warehouse", "channel"]):
            tot = grp["total_order"].sum()
            if tot > 0:
                g = grp[["courier", "service_type", "total_order"]].copy()
                g["share"] = g["total_order"] / tot
                wh_ch_shares[(w, c)] = g[["courier", "service_type", "share"]]

    # Benchmark courier brand map from scenarios
    benchmark_map: dict[tuple[str, str], str] = {}
    if scenarios_df is not None and not scenarios_df.empty and "benchmark_courier_brand" in scenarios_df.columns:
        for r in scenarios_df.to_dict(orient="records"):
            bm = str(r.get("benchmark_courier_brand", "") or "").strip()
            if bm:
                benchmark_map[(str(r.get("warehouse", "")).strip(), str(r.get("brand", "")).strip())] = bm

    default_fallback = pd.DataFrame(
        [{"courier": "Standard 3PL", "service_type": "Regular", "share": 1.0}]
    )

    out_rows = []
    for row in forecast_df.to_dict(orient="records"):
        w = row["Warehouse"]
        b = row["Brand"]
        c = row["Channel"]
        tot_orders = int(row["Total_Forecast_Orders"])
        phase = str(row["Seasonal_Phase"])
        cutoff_flag = "YES - H-7 to H+2 Restriction" if phase == "Idul Fitri Cut-Off" else "No"

        share_df = brand_shares.get((w, b, c))
        if share_df is None and (w, b) in benchmark_map:
            bm_brand = benchmark_map[(w, b)]
            share_df = brand_shares.get((w, bm_brand, c))
        if share_df is None:
            share_df = wh_ch_shares.get((w, c), default_fallback)

        exact_alloc = share_df["share"].values * tot_orders
        int_alloc = _largest_remainder_round(exact_alloc, tot_orders)

        for idx, s_row in enumerate(share_df.to_dict(orient="records")):
            out_rows.append(
                {
                    "Date": row["Date"],
                    "Warehouse": w,
                    "Brand": b,
                    "Channel": c,
                    "Seasonal_Phase": phase,
                    "Idul_Fitri_Cutoff_Flag": cutoff_flag,
                    "Courier": s_row["courier"],
                    "Service_Type": s_row["service_type"],
                    "Share_Pct": round(float(s_row["share"]) * 100.0, 2),
                    "Allocated_Orders": int(int_alloc[idx]),
                }
            )

    return pd.DataFrame(out_rows, columns=cols)