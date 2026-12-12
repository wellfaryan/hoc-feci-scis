from __future__ import annotations

import numpy as np
import pandas as pd


def generate_sample_dataset_and_config() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Generate a realistic 24-month historical dataset and 5-sheet operational master config."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", "2026-12-10", freq="D")

    combos = [
        ("WH-JKT-01", "GlowSkin ID", "Shopee", "SPX Express", "Regular", 180),
        ("WH-JKT-01", "GlowSkin ID", "TikTok", "J&T Express", "Regular", 140),
        ("WH-JKT-01", "GlowSkin ID", "Shopee", "GoSend", "Instant", 35),
        ("WH-JKT-01", "UrbanWear", "Shopee", "SPX Express", "Regular", 120),
        ("WH-JKT-01", "UrbanWear", "Tokopedia", "SiCepat", "Regular", 80),
        ("WH-SBY-01", "GlowSkin ID", "Shopee", "J&T Express", "Regular", 110),
        ("WH-SBY-01", "HomeLiving Co", "Lazada", "LEX ID", "Regular", 95),
        # Churned / Non-Active Brand for audit demonstration
        ("WH-SBY-01", "LegacyGadgets", "Shopee", "J&T Express", "Regular", 70),
    ]

    records = []
    for d in dates:
        is_year2 = d.year == 2026
        growth = 1.38 if is_year2 else 1.0
        is_double_day = d.day == d.month
        is_payday = (d.day >= 25) or (d.day <= 2)

        # Ramadan 2025 (~Mar 1 - Mar 30) & Ramadan 2026 (~Feb 18 - Mar 19)
        in_ramadan = (
            (pd.Timestamp("2025-03-01") <= d <= pd.Timestamp("2025-03-30"))
            or (pd.Timestamp("2026-02-18") <= d <= pd.Timestamp("2026-03-19"))
        )
        in_cutoff = (
            (pd.Timestamp("2025-03-24") <= d <= pd.Timestamp("2025-04-02"))
            or (pd.Timestamp("2026-03-13") <= d <= pd.Timestamp("2026-03-22"))
        )

        phase_mult = 1.45 if in_ramadan else (0.55 if in_cutoff else 1.0)
        event_mult = 1.85 if is_double_day else (1.35 if is_payday else 1.0)
        tag = "Double Day" if is_double_day else ("Payday" if is_payday else "Normal Day")

        for wh, brand, ch, cour, srv, base_vol in combos:
            # LegacyGadgets stopped operating after 2026-06-30
            if brand == "LegacyGadgets" and d > pd.Timestamp("2026-06-30"):
                continue
            noise = rng.normal(1.0, 0.08)
            orders = max(0, int(round(base_vol * growth * phase_mult * event_mult * noise)))
            records.append(
                {
                    "date": d.strftime("%Y-%m-%d"),
                    "warehouse": wh,
                    "brand": brand,
                    "channel": ch,
                    "courier": cour,
                    "service_type": srv,
                    "total_order": orders,
                    "campaign_tag": tag,
                }
            )

    hist_df = pd.DataFrame(records)

    master_config = {
        "Brand_Warehouse_Status": pd.DataFrame(
            [
                {"warehouse": "WH-JKT-01", "brand": "GlowSkin ID", "status": "Active", "effective_non_active_date": None, "notes": "Core active brand"},
                {"warehouse": "WH-JKT-01", "brand": "UrbanWear", "status": "Active", "effective_non_active_date": None, "notes": ""},
                {"warehouse": "WH-SBY-01", "brand": "GlowSkin ID", "status": "Active", "effective_non_active_date": None, "notes": ""},
                {"warehouse": "WH-SBY-01", "brand": "HomeLiving Co", "status": "Active", "effective_non_active_date": None, "notes": ""},
                {"warehouse": "WH-SBY-01", "brand": "LegacyGadgets", "status": "Non Active", "effective_non_active_date": "2026-07-01", "notes": "Contract ended Q2 2026"},
            ]
        ),
        "Manpower_Params": pd.DataFrame(
            [
                {
                    "warehouse": "WH-JKT-01",
                    "prod_per_hour_per_line": 45.0,
                    "mp_per_line": 4,
                    "available_mp": 20,
                    "active_packing_lines": 5,
                    "effective_work_hours": 8.0,
                    "target_processed_pct": 1.0,
                    "adj_packing_lines": 0,
                    "adj_mp": 0,
                    "adj_work_hours": 0.0,
                    "adj_target_pct": 0.0,
                },
                {
                    "warehouse": "WH-SBY-01",
                    "prod_per_hour_per_line": 40.0,
                    "mp_per_line": 4,
                    "available_mp": 12,
                    "active_packing_lines": 3,
                    "effective_work_hours": 8.0,
                    "target_processed_pct": 1.0,
                    "adj_packing_lines": 0,
                    "adj_mp": 0,
                    "adj_work_hours": 0.0,
                    "adj_target_pct": 0.0,
                },
            ]
        ),
        "COGS_Params": pd.DataFrame(
            [
                {"warehouse": "WH-JKT-01", "brand": "GlowSkin ID", "mp_cost_dl_idl": 2400.0, "rental_cost": 750.0, "packaging_cost": 1100.0, "depre_cost": 250.0, "claim_cost": 150.0},
                {"warehouse": "WH-JKT-01", "brand": "UrbanWear", "mp_cost_dl_idl": 2600.0, "rental_cost": 800.0, "packaging_cost": 1300.0, "depre_cost": 250.0, "claim_cost": 200.0},
                {"warehouse": "WH-SBY-01", "brand": "GlowSkin ID", "mp_cost_dl_idl": 2200.0, "rental_cost": 650.0, "packaging_cost": 1100.0, "depre_cost": 220.0, "claim_cost": 150.0},
                {"warehouse": "WH-SBY-01", "brand": "HomeLiving Co", "mp_cost_dl_idl": 3100.0, "rental_cost": 950.0, "packaging_cost": 1800.0, "depre_cost": 300.0, "claim_cost": 250.0},
                {"warehouse": "WH-JKT-01", "brand": "FreshBite ID", "mp_cost_dl_idl": 2500.0, "rental_cost": 800.0, "packaging_cost": 1200.0, "depre_cost": 250.0, "claim_cost": 180.0},
            ]
        ),
        "Planned_Scenarios": pd.DataFrame(
            [
                {
                    "scenario_id": "SCN-001",
                    "scenario_type": "Livestream Activity",
                    "brand": "GlowSkin ID",
                    "warehouse": "WH-JKT-01",
                    "start_date": "2026-12-12",
                    "end_date": "2026-12-14",
                    "uplift_mode": "Percentage",
                    "uplift_value": 25.0,
                    "channel_split": "Shopee:60;TikTok:40",
                    "benchmark_courier_brand": "",
                },
                {
                    "scenario_id": "SCN-002",
                    "scenario_type": "New Client Onboarding",
                    "brand": "FreshBite ID",
                    "warehouse": "WH-JKT-01",
                    "start_date": "2026-12-15",
                    "end_date": "2027-01-09",
                    "uplift_mode": "Number",
                    "uplift_value": 150.0,
                    "channel_split": "Shopee:70;TikTok:30",
                    "benchmark_courier_brand": "GlowSkin ID",
                },
            ]
        ),
        "Seasonal_Calendar": pd.DataFrame(
            [
                {"year": 2026, "seasonal_phase": "Pra-Ramadan", "start_date": "2026-02-01", "end_date": "2026-02-17", "manual_uplift_adj_pct": 0.0, "market_benchmark_note": "Pre-Ramadan pantry & fashion restock"},
                {"year": 2026, "seasonal_phase": "Ramadan", "start_date": "2026-02-18", "end_date": "2026-03-12", "manual_uplift_adj_pct": 0.0, "market_benchmark_note": "Peak Ramadan e-commerce surge"},
                {"year": 2026, "seasonal_phase": "Idul Fitri Cut-Off", "start_date": "2026-03-13", "end_date": "2026-03-22", "manual_uplift_adj_pct": 0.0, "market_benchmark_note": "H-7 to H+2 intercity courier cut-off"},
                {"year": 2026, "seasonal_phase": "Pasca-Ramadan", "start_date": "2026-03-23", "end_date": "2026-04-05", "manual_uplift_adj_pct": 0.0, "market_benchmark_note": "Post-holiday normalization"},
                {"year": 2027, "seasonal_phase": "Pra-Ramadan", "start_date": "2027-01-22", "end_date": "2027-02-07", "manual_uplift_adj_pct": 0.05, "market_benchmark_note": "2027 Hijri shift early Feb"},
                {"year": 2027, "seasonal_phase": "Ramadan", "start_date": "2027-02-08", "end_date": "2027-03-02", "manual_uplift_adj_pct": 0.05, "market_benchmark_note": "Advisory +5% macro e-commerce lift"},
                {"year": 2027, "seasonal_phase": "Idul Fitri Cut-Off", "start_date": "2027-03-03", "end_date": "2027-03-12", "manual_uplift_adj_pct": 0.0, "market_benchmark_note": "H-7 to H+2 courier restriction window"},
                {"year": 2027, "seasonal_phase": "Pasca-Ramadan", "start_date": "2027-03-13", "end_date": "2027-03-26", "manual_uplift_adj_pct": 0.0, "market_benchmark_note": "Post-Idul Fitri recovery"},
            ]
        ),
    }

    return hist_df, master_config