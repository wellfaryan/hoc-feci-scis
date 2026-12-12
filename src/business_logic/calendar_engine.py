from __future__ import annotations

import pandas as pd

from src.config.settings import DEFAULT_PAYDAY_END, DEFAULT_PAYDAY_START


def classify_gregorian_tag(
    dates: pd.Series,
    payday_start: int = DEFAULT_PAYDAY_START,
    payday_end: int = DEFAULT_PAYDAY_END,
) -> pd.Series:
    """Classify dates into Double Day, Payday, or Normal Day (BR-02)."""
    dt = pd.to_datetime(dates)
    is_double_day = dt.dt.day == dt.dt.month

    if payday_start <= payday_end:
        is_payday = (dt.dt.day >= payday_start) & (dt.dt.day <= payday_end)
    else:
        is_payday = (dt.dt.day >= payday_start) | (dt.dt.day <= payday_end)

    tags = pd.Series("Normal Day", index=dates.index, dtype="object")
    tags.loc[is_payday] = "Payday"
    tags.loc[is_double_day] = "Double Day"
    return tags


def map_ramadan_phases(
    dates: pd.Series,
    seasonal_calendar_df: pd.DataFrame | None,
) -> tuple[pd.Series, pd.Series]:
    """Map dates to 4 Ramadan phases and their manual_uplift_adj_pct (BR-07)."""
    dt = pd.to_datetime(dates).dt.normalize()
    phases = pd.Series("Regular Season", index=dates.index, dtype="object")
    manual_adj = pd.Series(0.0, index=dates.index, dtype="float64")

    if seasonal_calendar_df is None or seasonal_calendar_df.empty:
        return phases, manual_adj

    cal = seasonal_calendar_df.copy()
    cal["start_dt"] = pd.to_datetime(cal["start_date"], errors="coerce").dt.normalize()
    cal["end_dt"] = pd.to_datetime(cal["end_date"], errors="coerce").dt.normalize()
    cal = cal.dropna(subset=["start_dt", "end_dt"])

    for row in cal.to_dict(orient="records"):
        mask = (dt >= row["start_dt"]) & (dt <= row["end_dt"])
        phases.loc[mask] = str(row["seasonal_phase"]).strip()
        adj_val = float(row.get("manual_uplift_adj_pct", 0.0) or 0.0)
        # Support either decimal (0.10) or percentage points if entered > 2.0
        if abs(adj_val) > 2.0:
            adj_val = adj_val / 100.0
        manual_adj.loc[mask] = adj_val

    return phases, manual_adj