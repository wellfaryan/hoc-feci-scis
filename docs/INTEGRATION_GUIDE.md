# TimesFM 2.5 Non-Invasive Integration Guide — HOC-FECI-SCIS

## 1. Source Attribution & Licensing
- **Upstream Model & Documentation**: Google Research TimesFM (`google-research/timesfm`), checkpoint `google/timesfm-2.5-200m-pytorch`.
- **License**: Apache License 2.0 (preserved verbatim in `docs/timesfm/LICENSE`).
- **Reference Documentation**: Preserved in `docs/timesfm/` (`README.md`, `SKILL.md`, `api_reference.md`, `data_preparation.md`, `system_requirements.md`).

## 2. Architectural Design
The integration uses a decoupled **Adapter + Shadow Mode** pattern (`src/services/timesfm_adapter.py`) so that `hoc-feci-scis` remains 100% functional even if `torch` or `timesfm` is absent:
1. **Default Authority**: `Existing Engine (Default)` remains the default and authoritative engine. When selected, zero TimesFM code is executed.
2. **Deseasonalized Candidate Input**: TimesFM 2.5 receives `clean_base` (`total_order / hist_phase_mult / hist_event_mult`) rather than raw `total_order`.
3. **No Double-Counting**: TimesFM predicts only the deseasonalized normal baseline (`timesfm_normal_baseline`). Authoritative 4-phase Ramadan (`BR-07`) and Double Day/Payday dominance (`BR-08`) multipliers are applied afterward via `_apply_seasonal_and_calendar_layers()`.
4. **Automatic Fallback**: Any missing package, checkpoint download failure, NaN/Inf output, shape mismatch, or timeout triggers an immediate fallback to the Existing Engine with full diagnostic logging.

## 3. Protected Business Rules
The following rules in `hoc-feci-scis` are strictly untouched:
- **BR-01**: Training window cutoff (`24-Month Recency Weighted` vs `Last 12 Months`).
- **BR-02 & BR-08**: Gregorian calendar classification (`Double Day`, `Payday`, `Normal Day`) and Ramadan overlap dominance.
- **BR-05**: Minimum 30 distinct historical days per `(warehouse, brand)` pair (`COLD_START_MIN_DAYS = 30`).
- **BR-07**: 4-phase Ramadan seasonality (`Pra-Ramadan`, `Ramadan`, `Idul Fitri Cut-Off`, `Pasca-Ramadan`) and manual uplift adjustments.
- **BR-10 & BR-11**: Active vs Non-Active entity partitioning and Non-Active churn audit log.
- **Downstream Schema**: `ForecastOutput.daily_forecast` retains its exact 11-column structure for Scenarios, Manpower, 5-component COGS, Courier Allocation, and 7-tab `.xlsx` export.

## 4. Promotion Criteria (Shadow Mode -> Production)
TimesFM 2.5 should only be promoted over the Existing Engine when rolling-origin backtesting (`src/business_logic/model_evaluator.py`) empirically proves:
- Lower overall `WAPE` and `MAE` without systematic positive/negative `Bias_Pct` drift.
- Superior or equivalent accuracy across `Normal Day`, `Payday`, `Double Day`, and all 4 Ramadan phases.
- Stable memory and latency within target deployment hardware limits.