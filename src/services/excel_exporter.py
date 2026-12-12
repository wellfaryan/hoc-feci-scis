from __future__ import annotations

from io import BytesIO
import pandas as pd


def build_7_tab_excel_workbook(
    daily_forecast: pd.DataFrame,
    manpower_plan: pd.DataFrame,
    cogs_dict: dict[str, pd.DataFrame],
    courier_alloc: pd.DataFrame,
    non_active_audit: pd.DataFrame,
    status_df: pd.DataFrame,
    scenarios_df: pd.DataFrame,
    seasonal_cal_df: pd.DataFrame,
    manpower_params_df: pd.DataFrame,
    cogs_params_df: pd.DataFrame,
    wape: float,
    mape: float,
) -> bytes:
    """Export formatted 7-tab .xlsx workbook per FEAT-005."""
    output = BytesIO()

    total_orders = int(daily_forecast["Total_Forecast_Orders"].sum()) if not daily_forecast.empty else 0
    base_orders = int(daily_forecast["Baseline_Orders"].sum()) if not daily_forecast.empty else 0
    seasonal_orders = int(daily_forecast["Seasonal_Uplift"].sum()) if not daily_forecast.empty else 0
    campaign_orders = int(daily_forecast["Campaign_Uplift"].sum()) if not daily_forecast.empty else 0
    new_client_orders = int(daily_forecast["New_Client_Orders"].sum()) if not daily_forecast.empty else 0
    total_cogs = (
        float(cogs_dict["daily"]["Total_COGS"].sum())
        if cogs_dict and not cogs_dict["daily"].empty
        else 0.0
    )
    shortage_days = (
        int((manpower_plan["Capacity_Status"] == "SHORTAGE").sum())
        if not manpower_plan.empty
        else 0
    )
    non_active_count = len(non_active_audit) if non_active_audit is not None else 0
    non_active_hist_orders = (
        int(non_active_audit["Historical_Total_Orders"].sum())
        if non_active_audit is not None and not non_active_audit.empty
        else 0
    )

    exec_summary_df = pd.DataFrame(
        [
            {"Metric": "Total Forecasted Orders (Active Pairs Only)", "Value": total_orders},
            {"Metric": "Baseline Orders", "Value": base_orders},
            {"Metric": "Ramadan Seasonal Uplift Orders", "Value": seasonal_orders},
            {"Metric": "Campaign Uplift Orders", "Value": campaign_orders},
            {"Metric": "New Client Orders", "Value": new_client_orders},
            {"Metric": "Backtest Overall WAPE (%)", "Value": wape},
            {"Metric": "Backtest Overall MAPE (%)", "Value": mape},
            {"Metric": "Total Projected 5-Component COGS (IDR)", "Value": round(total_cogs, 2)},
            {"Metric": "Warehouse-Days with Initial Manpower Shortage", "Value": shortage_days},
            {"Metric": "Excluded Non-Active Warehouse x Brand Pairs", "Value": non_active_count},
            {"Metric": "Non-Active Historical Volume Excluded (Orders)", "Value": non_active_hist_orders},
        ]
    )

    # Combine Daily, Weekly, Monthly COGS cleanly on COGS_Projection sheet
    cogs_daily = cogs_dict.get("daily", pd.DataFrame()).copy()
    cogs_weekly = cogs_dict.get("weekly", pd.DataFrame()).copy()
    cogs_monthly = cogs_dict.get("monthly", pd.DataFrame()).copy()

    if not cogs_daily.empty:
        cogs_daily.insert(0, "Granularity", "Daily")
        cogs_daily = cogs_daily.rename(columns={"Date": "Period"})
        cogs_daily["Period"] = pd.to_datetime(cogs_daily["Period"]).dt.strftime("%Y-%m-%d")
    if not cogs_weekly.empty:
        cogs_weekly.insert(0, "Granularity", "Weekly")
        cogs_weekly = cogs_weekly.rename(columns={"Week": "Period"})
    if not cogs_monthly.empty:
        cogs_monthly.insert(0, "Granularity", "Monthly")
        cogs_monthly = cogs_monthly.rename(columns={"Month": "Period"})

    cogs_combined = pd.concat([cogs_monthly, cogs_weekly, cogs_daily], ignore_index=True)

    # Format Date columns as YYYY-MM-DD strings for clean Excel opening
    df_daily_out = daily_forecast.copy()
    if not df_daily_out.empty:
        df_daily_out["Date"] = pd.to_datetime(df_daily_out["Date"]).dt.strftime("%Y-%m-%d")

    df_mp_out = manpower_plan.copy()
    if not df_mp_out.empty:
        df_mp_out["Date"] = pd.to_datetime(df_mp_out["Date"]).dt.strftime("%Y-%m-%d")

    df_cour_out = courier_alloc.copy()
    if not df_cour_out.empty:
        df_cour_out["Date"] = pd.to_datetime(df_cour_out["Date"]).dt.strftime("%Y-%m-%d")

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        exec_summary_df.to_excel(writer, sheet_name="Executive_Summary", index=False)
        df_daily_out.to_excel(writer, sheet_name="Daily_Order_Forecast", index=False)
        df_mp_out.to_excel(writer, sheet_name="Manpower_Plan", index=False)
        cogs_combined.to_excel(writer, sheet_name="COGS_Projection", index=False)
        df_cour_out.to_excel(writer, sheet_name="Courier_Allocation", index=False)
        non_active_audit.to_excel(writer, sheet_name="Non_Active_Audit_Log", index=False)

        # Tab 7: Scenario_Assumptions_Log (stacked blocks with clear section headers)
        sheet7 = "Scenario_Assumptions_Log"
        row_cursor = 0
        sections = [
            ("SECTION 1: PLANNED SCENARIOS & EXECUTION STATUS", scenarios_df),
            ("SECTION 2: BRAND x WAREHOUSE GOVERNANCE STATUS", status_df),
            ("SECTION 3: 4-PHASE RAMADAN SEASONAL CALENDAR", seasonal_cal_df),
            ("SECTION 4: MANPOWER MASTER PARAMETERS", manpower_params_df),
            ("SECTION 5: 5-COMPONENT COGS RATES (IDR / ORDER)", cogs_params_df),
        ]
        for title, sec_df in sections:
            pd.DataFrame({title: []}).to_excel(
                writer, sheet_name=sheet7, startrow=row_cursor, index=False
            )
            row_cursor += 1
            if sec_df is not None and not sec_df.empty:
                sec_df.to_excel(writer, sheet_name=sheet7, startrow=row_cursor, index=False)
                row_cursor += len(sec_df) + 3
            else:
                row_cursor += 2

    return output.getvalue()