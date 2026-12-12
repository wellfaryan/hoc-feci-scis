from __future__ import annotations

import pandas as pd
from src.business_logic.forecaster import generate_baseline_and_seasonal_forecast


def test_ramadan_double_day_overlap_dominance():
    dates = pd.date_range("2026-01-01", "2026-03-31", freq="D")
    rows = []
    for d in dates:
        in_ram = pd.Timestamp("2026-03-01") <= d <= pd.Timestamp("2026-03-20")
        is_dd = d.day == d.month
        val = 100 * (1.5 if in_ram else 1.0) * (2.0 if is_dd else 1.0)
        rows.append(
            {
                "date": d,
                "warehouse": "WH-1",
                "brand": "BrandA",
                "channel": "Shopee",
                "courier": "SPX",
                "service_type": "Regular",
                "total_order": int(val),
            }
        )
    df = pd.DataFrame(rows)
    cal = pd.DataFrame(
        [{"year": 2027, "seasonal_phase": "Ramadan", "start_date": "2026-04-01", "end_date": "2026-04-10", "manual_uplift_adj_pct": 0.10}]
    )
    out = generate_baseline_and_seasonal_forecast(df, cal, horizon_days=10)
    # 2026-04-04 is both Ramadan and Double Day (4.4)
    dd_ram_row = out.daily_forecast[out.daily_forecast["Date"] == pd.Timestamp("2026-04-04")].iloc[0]
    assert dd_ram_row["Seasonal_Phase"] == "Ramadan"
    assert dd_ram_row["Calendar_Tag"] == "Double Day"
    assert dd_ram_row["Seasonal_Uplift"] > 0
    assert dd_ram_row["Total_Forecast_Orders"] > dd_ram_row["Baseline_Orders"]