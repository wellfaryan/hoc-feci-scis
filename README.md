# Order & Operational Demand Forecasting Mini App (v1.3)

Interactive Python/Streamlit application for end-to-end e-commerce and fulfillment demand planning, `Warehouse × Brand` Active/Non-Active governance, 4-phase Ramadan & Gregorian calendar overlap modeling, ad-hoc scenario simulation, and downstream Manpower, 5-Component COGS, and Courier allocation.

## Key Features
- **Pre-Flight Data Validation (`VAL-01`–`VAL-05`):** Automatic schema checks, `Grand Total` stripping, date integrity verification, negative order blocking, and whitespace hygiene.
- **`Warehouse × Brand` Governance (`BR-10`, `BR-11`):** Isolates `Non Active` pairs from ML training, scenario execution (Master Override), and operational calculators while logging historical volume drop percentages in `Non_Active_Audit_Log`.
- **4-Phase Ramadan & Calendar Engine (`BR-01`, `BR-02`, `BR-07`, `BR-08`):** Models `Pra-Ramadan`, `Ramadan`, `Idul Fitri Cut-Off` (`H-7` to `H+2`), and `Pasca-Ramadan`, enforcing Ramadan-base dominance when `Double Day` or `Payday` overlaps with Ramadan.
- **Ad-Hoc Campaign & New Client Simulator (`BR-03`–`BR-05`):** Simulates *New Product Launch*, *Livestream Activity*, and *New Client Onboarding* with channel % splits and a 30-day cold-start guard.
- **Operational Downstream Calculators (`BR-06A`, `BR-06B`):** Line-level packing capacity simulator with live shortage gap adjustments, Daily/Weekly/Monthly 5-component COGS (`MP Cost DL+IDL`, `Rental`, `Packaging`, `Depre`, `Claim`), and exact-reconciling `Courier × Service Type` allocations.
- **7-Tab Excel Export:** Generates `Executive_Summary`, `Daily_Order_Forecast`, `Manpower_Plan`, `COGS_Projection`, `Courier_Allocation`, `Non_Active_Audit_Log`, and `Scenario_Assumptions_Log`.

## Local Setup & Execution

```bash

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py

---
title: Hoc Feci Scis
emoji: 🚀
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---
