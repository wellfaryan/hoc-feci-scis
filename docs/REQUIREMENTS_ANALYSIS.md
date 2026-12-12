# Requirements Analysis & Traceability Matrix

## 1. Classification Summary
- **Mandatory (P0):** `FR-001`, `FR-002`, `FR-003`, `FR-005`, `FR-006`, `FR-007`, `FR-008`, `FR-009`, `FR-010`, `FR-011`, `FR-012`, `FR-014`
- **Important (P1):** `FR-004`, `FR-013`
- **Future Enhancement (Phase 2):** Sub-item COGS BOM rate formulas, live WMS/OMS API sync, multi-user RBAC authentication.

## 2. Requirement Traceability Matrix

| Req ID | PRD Requirement | Priority | Implementation Module | Test Case | Status |
|---|---|---|---|---|---|
| FR-001 | Validate uploaded `.xlsx`/`.csv` schema, strip `Grand Total`, block invalid dates/negative orders (`VAL-01`–`VAL-05`) | Mandatory | `src/business_logic/validation.py` | `tests/unit/test_validation.py` | Implemented |
| FR-002 | Configurable training window (`24-Month Recency Weighted` vs `Last 12 Months`, `BR-01`) | Mandatory | `src/business_logic/forecaster.py` | `tests/unit/test_forecaster_and_overlap.py` | Implemented |
| FR-003 | Auto-classify `Double Day`, `Payday`, `Normal Day` & generate daily active forecasts (`BR-02`) | Mandatory | `src/business_logic/calendar_engine.py`, `forecaster.py` | `tests/unit/test_forecaster_and_overlap.py` | Implemented |
| FR-004 | Historical backtest error metrics (WAPE & MAPE overall and per warehouse) | Important | `src/business_logic/forecaster.py` | `tests/unit/test_forecaster_and_overlap.py` | Implemented |
| FR-005 | Interactive scenario builder (*New Product Launch*, *Livestream Activity*, *New Client Onboarding*) | Mandatory | `src/business_logic/scenarios.py`, `src/components/tab_scenarios.py` | `tests/integration/test_end_to_end_pipeline.py` | Implemented |
| FR-006 | Enforce `Number` mode for New Clients & 100% channel split sum (`BR-03`, `BR-04`) | Mandatory | `src/business_logic/scenarios.py` | `tests/integration/test_end_to_end_pipeline.py` | Implemented |
| FR-007 | Enforce 30-day actual history threshold before ML baseline modeling (`BR-05`) | Mandatory | `src/business_logic/forecaster.py` | `tests/unit/test_forecaster_and_overlap.py` | Implemented |
| FR-008 | Line-based packing capacity calculator, shortage flags & interactive adjustments (`BR-06A`) | Mandatory | `src/business_logic/calculators.py` | `tests/unit/test_calculators.py` | Implemented |
| FR-009 | Daily, weekly, monthly 5-component COGS split by Baseline vs Seasonal/Campaign (`BR-06B`) | Mandatory | `src/business_logic/calculators.py` | `tests/unit/test_calculators.py` | Implemented |
| FR-010 | Courier & Service-Type allocation with largest-remainder rounding & `Idul Fitri Cut-Off` flag | Mandatory | `src/business_logic/calculators.py` | `tests/unit/test_calculators.py` | Implemented |
| FR-011 | Interactive Plotly dashboard & 7-tab `.xlsx` workbook export | Mandatory | `src/components/tab_dashboard.py`, `src/services/excel_exporter.py` | `tests/integration/test_end_to_end_pipeline.py` | Implemented |
| FR-012 | 4-phase Ramadan mapping (`Pra-Ramadan`, `Ramadan`, `Idul Fitri Cut-Off`, `Pasca-Ramadan`), `manual_uplift_adj_pct`, & Ramadan-base dominance (`BR-07`, `BR-08`) | Mandatory | `src/business_logic/calendar_engine.py`, `forecaster.py` | `tests/unit/test_forecaster_and_overlap.py` | Implemented |
| FR-013 | Advisory open-source Market Benchmark Assistant (`BR-09`) | Important | `src/services/benchmark_assistant.py` | `tests/integration/test_end_to_end_pipeline.py` | Implemented |
| FR-014 | `Warehouse × Brand` `Active`/`Non Active` governance, Master Override, & `Non_Active_Audit_Log` (`BR-10`, `BR-11`) | Mandatory | `src/business_logic/governance.py`, `scenarios.py` | `tests/unit/test_governance.py` | Implemented |