from __future__ import annotations

import sys
import types
import numpy as np
import pandas as pd

from src.business_logic.forecaster import generate_baseline_and_seasonal_forecast
from src.business_logic.governance import (
    compute_non_active_audit_log,
    partition_active_non_active,
    sync_brand_warehouse_status,
)
from src.business_logic.model_evaluator import run_rolling_origin_backtest


def _build_synthetic_history() -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", "2026-03-31", freq="D")
    rows = []
    for d in dates:
        in_ram = pd.Timestamp("2026-03-01") <= d <= pd.Timestamp("2026-03-20")
        is_dd = d.day == d.month
        val = 120 * (1.4 if in_ram else 1.0) * (1.8 if is_dd else 1.0)
        rows.append(
            {
                "date": d,
                "warehouse": "Aladdin Medan",
                "brand": "Herborist",
                "channel": "Shopee",
                "courier": "SPX",
                "service_type": "Regular",
                "total_order": int(round(val)),
            }
        )
        # Cold-start brand (<30 days) to verify BR-05 preservation
        if d >= pd.Timestamp("2026-03-20"):
            rows.append(
                {
                    "date": d,
                    "warehouse": "Aladdin Medan",
                    "brand": "NewColdBrand",
                    "channel": "Shopee",
                    "courier": "SPX",
                    "service_type": "Regular",
                    "total_order": 50,
                }
            )
    return pd.DataFrame(rows)


def _install_mock_timesfm(monkeypatch, constant_base: float = 115.0):
    class MockTimesFM25:
        @classmethod
        def from_pretrained(cls, checkpoint_id: str):
            return cls()

        def compile(self, config):
            pass

        def forecast(self, horizon: int, inputs: list[np.ndarray]):
            preds = np.full((len(inputs), horizon), constant_base, dtype=np.float32)
            return preds, None

    fake_timesfm = types.ModuleType("timesfm")
    fake_timesfm.TimesFM_2p5_200M_torch = MockTimesFM25
    fake_timesfm.ForecastConfig = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "timesfm", fake_timesfm)


def test_default_engine_exact_equivalence_and_governance():
    hist = _build_synthetic_history()
    status_df = sync_brand_warehouse_status(hist)
    df_active, _ = partition_active_non_active(hist, status_df)
    audit_df = compute_non_active_audit_log(hist, status_df)
    assert audit_df.empty

    cal = pd.DataFrame(
        [
            {
                "year": 2026,
                "seasonal_phase": "Ramadan",
                "start_date": "2026-04-01",
                "end_date": "2026-04-10",
                "manual_uplift_adj_pct": 0.05,
            }
        ]
    )

    out_default = generate_baseline_and_seasonal_forecast(
        df_active=df_active,
        seasonal_calendar_df=cal,
        horizon_days=14,
        engine_mode="Existing Engine (Default)",
    )

    assert out_default.engine_used == "Existing Engine (Default)"
    assert out_default.shadow_forecast is None
    assert out_default.timesfm_diagnostics is None
    assert ("Aladdin Medan", "NewColdBrand") in out_default.cold_start_pairs
    assert list(out_default.daily_forecast.columns) == [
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


def test_shadow_mode_preserves_authoritative_output_and_applies_seasonality_once(monkeypatch):
    _install_mock_timesfm(monkeypatch, constant_base=110.0)
    hist = _build_synthetic_history()
    cal = pd.DataFrame(
        [
            {
                "year": 2026,
                "seasonal_phase": "Ramadan",
                "start_date": "2026-04-01",
                "end_date": "2026-04-10",
                "manual_uplift_adj_pct": 0.10,
            }
        ]
    )

    out_existing = generate_baseline_and_seasonal_forecast(
        df_active=hist,
        seasonal_calendar_df=cal,
        horizon_days=10,
        engine_mode="Existing Engine (Default)",
    )
    out_shadow = generate_baseline_and_seasonal_forecast(
        df_active=hist,
        seasonal_calendar_df=cal,
        horizon_days=10,
        engine_mode="Model Comparison (Shadow Mode)",
    )

    # Authoritative daily_forecast in Shadow Mode MUST match Existing Engine identically
    pd.testing.assert_frame_equal(out_existing.daily_forecast, out_shadow.daily_forecast)
    assert out_shadow.shadow_forecast is not None
    assert not out_shadow.shadow_forecast.empty

    # Verify Double Day + Ramadan overlap (2026-04-04) applies uplift on shadow forecast
    dd_row = out_shadow.shadow_forecast[
        out_shadow.shadow_forecast["Date"] == pd.Timestamp("2026-04-04")
    ].iloc[0]
    assert dd_row["Seasonal_Phase"] == "Ramadan"
    assert dd_row["Calendar_Tag"] == "Double Day"
    assert dd_row["Seasonal_Uplift"] > 0
    assert dd_row["Total_Forecast_Orders"] > dd_row["Baseline_Orders"]


def test_rolling_origin_backtest_comparison(monkeypatch):
    _install_mock_timesfm(monkeypatch, constant_base=118.0)
    hist = _build_synthetic_history()
    report = run_rolling_origin_backtest(
        df_active=hist,
        seasonal_calendar_df=None,
        fold_horizon_days=7,
        n_folds=2,
    )
    assert not report.overall_summary.empty
    assert set(report.overall_summary["Engine"]) == {
        "Existing Engine (Default)",
        "TimesFM 2.5 (Shadow)",
    }
    assert not report.calendar_tag_metrics.empty
    assert not report.warehouse_metrics.empty