from __future__ import annotations

from io import BytesIO
import openpyxl

from src.business_logic.calculators import (
    allocate_courier_service,
    calculate_cogs_projections,
    calculate_manpower_plan,
)
from src.business_logic.forecaster import generate_baseline_and_seasonal_forecast
from src.business_logic.governance import (
    compute_non_active_audit_log,
    partition_active_non_active,
    sync_brand_warehouse_status,
)
from src.business_logic.scenarios import apply_scenarios_with_governance
from src.business_logic.validation import validate_and_clean_historical
from src.services.excel_exporter import build_7_tab_excel_workbook


def test_full_pipeline_and_7_tab_excel_export(sample_bundle):
    raw_hist, cfg = sample_bundle
    val_res = validate_and_clean_historical(raw_hist)
    assert val_res.is_valid

    status_df = sync_brand_warehouse_status(
        val_res.df, cfg["Brand_Warehouse_Status"], cfg["Planned_Scenarios"]
    )
    df_act, _ = partition_active_non_active(val_res.df, status_df)
    audit_df = compute_non_active_audit_log(val_res.df, status_df)
    assert "LegacyGadgets" in audit_df["Brand"].values

    f_out = generate_baseline_and_seasonal_forecast(
        df_active=df_act,
        seasonal_calendar_df=cfg["Seasonal_Calendar"],
        horizon_days=30,
    )
    assert "LegacyGadgets" not in f_out.daily_forecast["Brand"].values

    scen_res = apply_scenarios_with_governance(
        base_forecast_df=f_out.daily_forecast,
        scenarios_df=cfg["Planned_Scenarios"],
        status_df=status_df,
        seasonal_calendar_df=cfg["Seasonal_Calendar"],
    )
    final_df = scen_res.forecast_df
    assert "FreshBite ID" in final_df["Brand"].values

    mp_df = calculate_manpower_plan(final_df, cfg["Manpower_Params"])
    cogs_dict = calculate_cogs_projections(final_df, cfg["COGS_Params"])
    cour_df = allocate_courier_service(final_df, df_act, cfg["Planned_Scenarios"])

    xlsx_bytes = build_7_tab_excel_workbook(
        daily_forecast=final_df,
        manpower_plan=mp_df,
        cogs_dict=cogs_dict,
        courier_alloc=cour_df,
        non_active_audit=audit_df,
        status_df=status_df,
        scenarios_df=scen_res.applied_scenarios,
        seasonal_cal_df=cfg["Seasonal_Calendar"],
        manpower_params_df=cfg["Manpower_Params"],
        cogs_params_df=cfg["COGS_Params"],
        wape=f_out.overall_wape,
        mape=f_out.overall_mape,
    )
    wb = openpyxl.load_workbook(BytesIO(xlsx_bytes))
    expected_tabs = [
        "Executive_Summary",
        "Daily_Order_Forecast",
        "Manpower_Plan",
        "COGS_Projection",
        "Courier_Allocation",
        "Non_Active_Audit_Log",
        "Scenario_Assumptions_Log",
    ]
    assert wb.sheetnames == expected_tabs