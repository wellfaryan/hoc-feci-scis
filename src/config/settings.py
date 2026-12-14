from __future__ import annotations

MANDATORY_HISTORICAL_COLUMNS: list[str] = [
    "date",
    "warehouse",
    "brand",
    "channel",
    "courier",
    "service_type",
    "total_order",
]

DIMENSION_COLUMNS: list[str] = [
    "warehouse",
    "brand",
    "channel",
    "courier",
    "service_type",
]

RAMADAN_PHASES: list[str] = [
    "Pra-Ramadan",
    "Ramadan",
    "Idul Fitri Cut-Off",
    "Pasca-Ramadan",
]

SCENARIO_TYPES: list[str] = [
    "New Product Launch",
    "Livestream Activity",
    "New Client Onboarding",
]

COGS_COMPONENT_COLS: list[str] = [
    "mp_cost_dl_idl",
    "rental_cost",
    "packaging_cost",
    "depre_cost",
    "claim_cost",
]

COLD_START_MIN_DAYS: int = 30
DEFAULT_RECENCY_WEIGHT: float = 3.0
DEFAULT_PAYDAY_START: int = 25
DEFAULT_PAYDAY_END: int = 2


FORECAST_HORIZON_PRESETS: dict[str, int] = {
    "30 Days (Monthly Ops)": 30,
    "90 Days (Quarterly Plan)": 90,
    "180 Days (Semester Plan)": 180,
    "365 Days (Full Year 2027)": 365,
    "Custom Days": 0,
}

# Optional TimesFM 2.5 Integration Settings (Non-Invasive)
FORECAST_ENGINES: list[str] = [
    "Existing Engine (Default)",
    "Model Comparison (Shadow Mode)",
    "TimesFM 2.5",
]
DEFAULT_FORECAST_ENGINE: str = "Existing Engine (Default)"
TIMESFM_CHECKPOINT_ID: str = "google/timesfm-2.5-200m-pytorch"
TIMESFM_DEFAULT_CONTEXT_LENGTH: int = 512
TIMESFM_DEFAULT_BATCH_SIZE: int = 32
