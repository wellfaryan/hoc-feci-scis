from __future__ import annotations

import pandas as pd
from src.business_logic.calculators import (
    allocate_courier_service,
    calculate_cogs_projections,
    calculate_manpower_plan,
)


def test_manpower_shortage_and_adjustment():
    f_df = pd.DataFrame(
        [{"Date": pd.Timestamp("2026-12-12"), "Warehouse": "WH-1", "Brand": "B1", "Channel": "Shopee", "Seasonal_Phase": "Regular Season", "Calendar_Tag": "Double Day", "Total_Forecast_Orders": 2000}]
    )
    mp_params = pd.DataFrame(
        [{"warehouse": "WH-1", "prod_per_hour_per_line": 50.0, "mp_per_line": 4, "available_mp": 16, "active_packing_lines": 4, "effective_work_hours": 8.0, "target_processed_pct": 1.0, "adj_packing_lines": 1, "adj_mp": 4, "adj_work_hours": 2.0, "adj_target_pct": 0.0}]
    )
    mp_df = calculate_manpower_plan(f_df, mp_params)
    # Base capacity = 4 * 50 * 8 = 1600 -> Shortage of 400
    assert mp_df.iloc[0]["Capacity_Status"] == "SHORTAGE"
    assert mp_df.iloc[0]["Initial_Order_Gap"] == 400.0
    # Adjusted capacity = 5 * 50 * 10 = 2500 -> OK
    assert mp_df.iloc[0]["Adjusted_Status"] == "OK"


def test_cogs_and_courier_exact_reconciliation():
    f_df = pd.DataFrame(
        [{"Date": pd.Timestamp("2026-12-12"), "Warehouse": "WH-1", "Brand": "B1", "Channel": "Shopee", "Seasonal_Phase": "Idul Fitri Cut-Off", "Calendar_Tag": "Normal Day", "Baseline_Orders": 80, "Seasonal_Uplift": 10, "Campaign_Uplift": 13, "New_Client_Orders": 0, "Total_Forecast_Orders": 103}]
    )
    cogs = calculate_cogs_projections(f_df, pd.DataFrame())
    assert cogs["daily"].iloc[0]["Total_COGS"] == 103 * 5000.0

    hist = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-12-01"), "warehouse": "WH-1", "brand": "B1", "channel": "Shopee", "courier": "SPX", "service_type": "Regular", "total_order": 70},
            {"date": pd.Timestamp("2026-12-01"), "warehouse": "WH-1", "brand": "B1", "channel": "Shopee", "courier": "J&T", "service_type": "Regular", "total_order": 30},
        ]
    )
    cour = allocate_courier_service(f_df, hist)
    assert cour["Allocated_Orders"].sum() == 103
    assert "YES" in cour.iloc[0]["Idul_Fitri_Cutoff_Flag"]