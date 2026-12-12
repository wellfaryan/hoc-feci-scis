# Technical Decisions Log

1. **Architecture Separation:** Strict decoupling between Streamlit UI (`src/components/`), pure deterministic business logic (`src/business_logic/`), I/O & Excel formatting (`src/services/`), and configuration (`src/config/`).
2. **Vectorized Forecasting & Decomposition:** Uses vectorized Pandas/NumPy group aggregations with Ridge regression trend estimation and multiplicative seasonal/calendar factors so 24-month multi-warehouse datasets train and forecast in < 3 seconds.
3. **Exact Integer Reconciliation (`BR-06B`):** Courier × Service Type allocations apply the Largest Remainder (Hamilton) method per `(Date, Warehouse, Channel)` group so integer allocated orders reconcile 100% with `Total_Forecast_Orders`.
4. **Stateless Session Persistence:** Designed for Streamlit Community Cloud without requiring external database credentials; users can import/export their complete 5-sheet configuration and 7-tab output workbook at any time.