from __future__ import annotations

import sys
import types
import numpy as np
import pandas as pd

from src.services.timesfm_adapter import TimesFM25Adapter, check_timesfm_environment


def _make_sample_clean_panel(days: int = 45, n_series: int = 2) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=days, freq="D")
    rows = []
    for s in range(n_series):
        for i, d in enumerate(dates):
            rows.append(
                {
                    "warehouse": f"WH-{s+1}",
                    "brand": "BrandA",
                    "channel": "Shopee",
                    "date": d,
                    "clean_base": float(100 + (i % 7) * 5),
                }
            )
    return pd.DataFrame(rows)


def test_missing_dependency_triggers_graceful_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "timesfm", None)
    avail, msg = check_timesfm_environment()
    assert avail is False
    assert "not available" in msg.lower() or "failed" in msg.lower()

    adapter = TimesFM25Adapter(use_streamlit_cache=False)
    panel = _make_sample_clean_panel(days=40)
    future_dates = pd.date_range("2026-02-10", periods=10, freq="D")
    res = adapter.forecast_clean_baseline(panel, future_dates)

    assert res.forecast_df is None
    assert res.diagnostics.used_fallback is True
    assert res.diagnostics.fallback_reason is not None


def test_insufficient_history_triggers_fallback(monkeypatch):
    fake_timesfm = types.ModuleType("timesfm")
    fake_timesfm.TimesFM_2p5_200M_torch = object()
    monkeypatch.setitem(sys.modules, "timesfm", fake_timesfm)

    adapter = TimesFM25Adapter(min_history_days=30, use_streamlit_cache=False)
    panel = _make_sample_clean_panel(days=20)  # < 30 days
    future_dates = pd.date_range("2026-01-21", periods=7, freq="D")
    res = adapter.forecast_clean_baseline(panel, future_dates)

    assert res.forecast_df is None
    assert res.diagnostics.used_fallback is True
    assert "minimum history" in (res.diagnostics.fallback_reason or "").lower()


def test_model_load_failure_triggers_fallback(monkeypatch):
    class FailingModel:
        @classmethod
        def from_pretrained(cls, checkpoint_id: str):
            raise RuntimeError("Simulated HuggingFace download failure")

    fake_timesfm = types.ModuleType("timesfm")
    fake_timesfm.TimesFM_2p5_200M_torch = FailingModel
    fake_timesfm.ForecastConfig = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "timesfm", fake_timesfm)

    adapter = TimesFM25Adapter(use_streamlit_cache=False)
    panel = _make_sample_clean_panel(days=40)
    future_dates = pd.date_range("2026-02-10", periods=10, freq="D")
    res = adapter.forecast_clean_baseline(panel, future_dates)

    assert res.forecast_df is None
    assert res.diagnostics.used_fallback is True
    assert "failed to load" in (res.diagnostics.fallback_reason or "").lower()


def test_invalid_forecast_nan_or_wrong_shape_triggers_fallback(monkeypatch):
    class InvalidOutputModel:
        @classmethod
        def from_pretrained(cls, checkpoint_id: str):
            return cls()

        def compile(self, config):
            pass

        def forecast(self, horizon: int, inputs: list[np.ndarray]):
            # Return NaN values to test strict validation
            bad = np.full((len(inputs), horizon), np.nan, dtype=np.float32)
            return bad, None

    fake_timesfm = types.ModuleType("timesfm")
    fake_timesfm.TimesFM_2p5_200M_torch = InvalidOutputModel
    fake_timesfm.ForecastConfig = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "timesfm", fake_timesfm)

    adapter = TimesFM25Adapter(use_streamlit_cache=False)
    panel = _make_sample_clean_panel(days=40, n_series=2)
    future_dates = pd.date_range("2026-02-10", periods=10, freq="D")
    res = adapter.forecast_clean_baseline(panel, future_dates)

    assert res.forecast_df is None
    assert res.diagnostics.used_fallback is True
    assert "nan or inf" in (res.diagnostics.fallback_reason or "").lower()


def test_valid_inference_clamps_negatives_and_aligns_dates(monkeypatch):
    class ValidMockModel:
        @classmethod
        def from_pretrained(cls, checkpoint_id: str):
            return cls()

        def compile(self, config):
            pass

        def forecast(self, horizon: int, inputs: list[np.ndarray]):
            out = np.tile(np.linspace(-5.0, 120.0, horizon, dtype=np.float32), (len(inputs), 1))
            return out, None

    fake_timesfm = types.ModuleType("timesfm")
    fake_timesfm.TimesFM_2p5_200M_torch = ValidMockModel
    fake_timesfm.ForecastConfig = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "timesfm", fake_timesfm)

    adapter = TimesFM25Adapter(batch_size=1, use_streamlit_cache=False)
    panel = _make_sample_clean_panel(days=45, n_series=2)
    future_dates = pd.date_range("2026-02-15", periods=12, freq="D")
    res = adapter.forecast_clean_baseline(panel, future_dates)

    assert res.forecast_df is not None
    assert res.diagnostics.used_fallback is False
    assert len(res.forecast_df) == 2 * 12
    assert (res.forecast_df["timesfm_normal_baseline"] >= 0.0).all()
    assert set(res.forecast_df["Date"]) == set(future_dates)