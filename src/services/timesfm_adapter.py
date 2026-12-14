from __future__ import annotations

from dataclasses import dataclass, field
import logging
import time
from typing import Any

import numpy as np
import pandas as pd

try:
    import streamlit as st
except ImportError:  # pragma: no cover
    st = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_ID = "google/timesfm-2.5-200m-pytorch"


@dataclass
class TimesFMExecutionDiagnostics:
    """Diagnostic telemetry for every TimesFM 2.5 inference run."""

    requested: bool
    available: bool
    used_fallback: bool
    checkpoint_id: str
    device: str
    series_count: int
    horizon_days: int
    context_length: int
    batch_size: int
    load_time_sec: float = 0.0
    inference_time_sec: float = 0.0
    fallback_reason: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class TimesFMAdapterResult:
    """Validated output returned by TimesFM25Adapter."""

    forecast_df: pd.DataFrame | None
    diagnostics: TimesFMExecutionDiagnostics


def check_timesfm_environment() -> tuple[bool, str]:
    """Verify whether torch and timesfm 2.5 PyTorch runtime are importable."""
    try:
        import torch  # noqa: F401
    except Exception as exc:
        return False, f"PyTorch is not installed or failed to import: {exc}"

    try:
        import timesfm  # noqa: F401

        if not hasattr(timesfm, "TimesFM_2p5_200M_torch"):
            return (
                False,
                "Installed 'timesfm' package does not expose TimesFM_2p5_200M_torch "
                "(requires TimesFM >= 2.5 from google-research/timesfm).",
            )
    except Exception as exc:
        return False, f"TimesFM package is not available: {exc}"

    return True, "OK"


def _load_and_compile_timesfm_model(
    checkpoint_id: str,
    max_context: int,
    max_horizon: int,
) -> Any:
    """Internal loader for TimesFM 2.5 200M PyTorch on CPU."""
    import torch
    import timesfm

    # Ensure CPU-safe execution on environments without CUDA
    if not torch.cuda.is_available():
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(checkpoint_id)
    config = timesfm.ForecastConfig(
        max_context=int(max_context),
        max_horizon=int(max_horizon),
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=True,
        fix_quantile_crossing=True,
    )
    model.compile(config)
    return model


if st is not None:

    @st.cache_resource(show_spinner=False)
    def _cached_timesfm_model(
        checkpoint_id: str,
        max_context: int,
        max_horizon: int,
    ) -> Any:
        return _load_and_compile_timesfm_model(checkpoint_id, max_context, max_horizon)

else:

    def _cached_timesfm_model(
        checkpoint_id: str,
        max_context: int,
        max_horizon: int,
    ) -> Any:
        return _load_and_compile_timesfm_model(checkpoint_id, max_context, max_horizon)


class TimesFM25Adapter:
    """
    Non-invasive adapter for Google TimesFM 2.5 (google/timesfm-2.5-200m-pytorch).
    Guarantees lazy initialization, CPU compatibility, strict output validation,
    and automatic fallback signaling so existing business logic is never disrupted.
    """

    def __init__(
        self,
        checkpoint_id: str = DEFAULT_CHECKPOINT_ID,
        context_length: int = 512,
        batch_size: int = 32,
        min_history_days: int = 30,
        use_streamlit_cache: bool = True,
    ) -> None:
        self.checkpoint_id = checkpoint_id
        self.context_length = max(32, int(context_length))
        self.batch_size = max(1, int(batch_size))
        self.min_history_days = max(1, int(min_history_days))
        self.use_streamlit_cache = use_streamlit_cache

    @staticmethod
    def _align_bucket(value: int, step: int = 128, minimum: int = 128) -> int:
        """Round up context/horizon to patch-friendly buckets to minimize recompilation."""
        val = max(minimum, int(value))
        return ((val + step - 1) // step) * step

    def _get_model(self, max_context: int, max_horizon: int) -> tuple[Any, float]:
        t0 = time.perf_counter()
        if self.use_streamlit_cache and st is not None:
            model = _cached_timesfm_model(self.checkpoint_id, max_context, max_horizon)
        else:
            model = _load_and_compile_timesfm_model(self.checkpoint_id, max_context, max_horizon)
        return model, round(time.perf_counter() - t0, 4)

    def forecast_clean_baseline(
        self,
        history_panel: pd.DataFrame,
        future_dates: pd.DatetimeIndex,
        value_col: str = "clean_base",
    ) -> TimesFMAdapterResult:
        """
        Generate deseasonalized daily baseline forecasts per (warehouse, brand, channel).

        Parameters
        ----------
        history_panel : pd.DataFrame
            Must contain columns ['warehouse', 'brand', 'channel', 'date', value_col]
            covering contiguous daily dates up to max_hist_date for eligible active series.
        future_dates : pd.DatetimeIndex
            Exact contiguous future dates to forecast.
        value_col : str
            Column containing deseasonalized & event-normalized demand ('clean_base').

        Returns
        -------
        TimesFMAdapterResult
            Contains DataFrame with ['warehouse', 'brand', 'channel', 'Date', 'timesfm_normal_baseline']
            when successful, or forecast_df=None with diagnostics.used_fallback=True on failure.
        """
        horizon_days = len(future_dates)
        diagnostics = TimesFMExecutionDiagnostics(
            requested=True,
            available=False,
            used_fallback=True,
            checkpoint_id=self.checkpoint_id,
            device="cpu",
            series_count=0,
            horizon_days=horizon_days,
            context_length=self.context_length,
            batch_size=self.batch_size,
        )

        if horizon_days <= 0:
            diagnostics.fallback_reason = "Horizon days must be >= 1."
            return TimesFMAdapterResult(forecast_df=None, diagnostics=diagnostics)

        required_cols = {"warehouse", "brand", "channel", "date", value_col}
        if history_panel is None or history_panel.empty or not required_cols.issubset(history_panel.columns):
            diagnostics.fallback_reason = "Invalid or empty historical panel supplied to TimesFM adapter."
            return TimesFMAdapterResult(forecast_df=None, diagnostics=diagnostics)

        is_avail, env_msg = check_timesfm_environment()
        diagnostics.available = is_avail
        if not is_avail:
            diagnostics.fallback_reason = env_msg
            logger.warning("TimesFM fallback triggered: %s", env_msg)
            return TimesFMAdapterResult(forecast_df=None, diagnostics=diagnostics)

        # Prepare per-series 1D numpy arrays sorted chronologically
        df_sorted = history_panel[["warehouse", "brand", "channel", "date", value_col]].copy()
        df_sorted["warehouse"] = df_sorted["warehouse"].astype(str)
        df_sorted["brand"] = df_sorted["brand"].astype(str)
        df_sorted["channel"] = df_sorted["channel"].astype(str)
        df_sorted["date"] = pd.to_datetime(df_sorted["date"]).dt.normalize()
        df_sorted = df_sorted.sort_values(["warehouse", "brand", "channel", "date"])

        series_keys: list[tuple[str, str, str]] = []
        series_inputs: list[np.ndarray] = []

        for key, grp in df_sorted.groupby(["warehouse", "brand", "channel"], sort=True):
            vals = grp[value_col].to_numpy(dtype=np.float32)
            if len(vals) < self.min_history_days:
                diagnostics.warnings.append(
                    f"Series {key} skipped (<{self.min_history_days} days: {len(vals)})."
                )
                continue
            if not np.all(np.isfinite(vals)):
                vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
                diagnostics.warnings.append(f"Non-finite values sanitized in series {key}.")
            vals = np.maximum(vals, 0.0)
            trimmed = vals[-self.context_length :]
            series_keys.append((str(key[0]), str(key[1]), str(key[2])))
            series_inputs.append(trimmed)

        diagnostics.series_count = len(series_inputs)
        if not series_inputs:
            diagnostics.fallback_reason = (
                f"No active series met minimum history requirement ({self.min_history_days} days)."
            )
            return TimesFMAdapterResult(forecast_df=None, diagnostics=diagnostics)

        max_actual_ctx = max(len(arr) for arr in series_inputs)
        compiled_ctx = self._align_bucket(min(self.context_length, max_actual_ctx), step=128, minimum=128)
        compiled_hor = self._align_bucket(horizon_days, step=128, minimum=128)

        try:
            import torch

            diagnostics.device = "cuda" if torch.cuda.is_available() else "cpu"
            model, load_sec = self._get_model(compiled_ctx, compiled_hor)
            diagnostics.load_time_sec = load_sec
        except Exception as exc:
            diagnostics.fallback_reason = f"Failed to load/compile TimesFM model ({self.checkpoint_id}): {exc}"
            logger.exception("TimesFM model loading failed.")
            return TimesFMAdapterResult(forecast_df=None, diagnostics=diagnostics)

        # Batched inference
        t_inf0 = time.perf_counter()
        all_preds: list[np.ndarray] = []
        try:
            for start_idx in range(0, len(series_inputs), self.batch_size):
                batch_inputs = series_inputs[start_idx : start_idx + self.batch_size]
                point_forecast, _ = model.forecast(
                    horizon=int(horizon_days),
                    inputs=batch_inputs,
                )
                preds_arr = np.asarray(point_forecast, dtype=np.float32)
                if preds_arr.ndim == 1:
                    preds_arr = preds_arr.reshape(1, -1)
                if preds_arr.shape != (len(batch_inputs), horizon_days):
                    raise ValueError(
                        f"Unexpected TimesFM output shape {preds_arr.shape}; "
                        f"expected {(len(batch_inputs), horizon_days)}."
                    )
                if not np.all(np.isfinite(preds_arr)):
                    raise ValueError("TimesFM produced NaN or Inf values in point forecast.")

                # Enforce strict non-negative demand
                preds_arr = np.maximum(preds_arr, 0.0)
                all_preds.append(preds_arr)
        except Exception as exc:
            diagnostics.inference_time_sec = round(time.perf_counter() - t_inf0, 4)
            diagnostics.fallback_reason = f"TimesFM inference/validation failed: {exc}"
            logger.exception("TimesFM inference failed.")
            return TimesFMAdapterResult(forecast_df=None, diagnostics=diagnostics)

        diagnostics.inference_time_sec = round(time.perf_counter() - t_inf0, 4)
        pred_matrix = np.vstack(all_preds)

        # Build date-aligned output DataFrame
        n_series = len(series_keys)
        norm_future_dates = pd.to_datetime(future_dates).normalize()
        if len(norm_future_dates) != horizon_days:
            diagnostics.fallback_reason = "Future dates length mismatch after normalization."
            return TimesFMAdapterResult(forecast_df=None, diagnostics=diagnostics)

        wh_col = np.repeat([k[0] for k in series_keys], horizon_days)
        br_col = np.repeat([k[1] for k in series_keys], horizon_days)
        ch_col = np.repeat([k[2] for k in series_keys], horizon_days)
        dt_col = np.tile(norm_future_dates.to_numpy(), n_series)
        val_col = pred_matrix.reshape(-1).astype(np.float32)

        out_df = pd.DataFrame(
            {
                "warehouse": wh_col,
                "brand": br_col,
                "channel": ch_col,
                "Date": pd.to_datetime(dt_col),
                "timesfm_normal_baseline": val_col,
            }
        )

        # Final structural alignment verification
        expected_rows = n_series * horizon_days
        if len(out_df) != expected_rows or out_df["timesfm_normal_baseline"].isna().any():
            diagnostics.fallback_reason = "Output alignment verification failed."
            return TimesFMAdapterResult(forecast_df=None, diagnostics=diagnostics)

        diagnostics.used_fallback = False
        return TimesFMAdapterResult(forecast_df=out_df, diagnostics=diagnostics)