# Feature-to-Architecture Mapping

- **FEAT-001 (Ingestion, Validation & Governance):** `validation.py` (`VAL-01`–`VAL-05`) -> `governance.py` (`BR-10`, `BR-11`) -> `tab_ingestion.py`
- **FEAT-002 (Calendar & Baseline Engine):** `calendar_engine.py` (`BR-02`, `BR-07`) -> `forecaster.py` (`BR-01`, `BR-05`, `BR-08`) -> `tab_forecasting.py`
- **FEAT-003 (Ad-Hoc Campaign & New Client Simulator):** `scenarios.py` (`BR-03`, `BR-04`, `BR-10`) -> `tab_scenarios.py`
- **FEAT-004 (Manpower, 5-Component COGS & Courier Calculator):** `calculators.py` (`BR-06A`, `BR-06B`) -> `tab_operations.py`
- **FEAT-005 (Dashboard & 7-Tab Excel Export):** `tab_dashboard.py` + `excel_exporter.py`
- **FEAT-006 (4-Phase Ramadan & Market Benchmark Assistant):** `calendar_engine.py` + `forecaster.py` + `benchmark_assistant.py`