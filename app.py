from __future__ import annotations

import streamlit as st

from src.components.tab_dashboard import render_tab_dashboard
from src.components.tab_forecasting import render_tab_forecasting
from src.components.tab_ingestion import render_tab_ingestion
from src.components.tab_operations import render_tab_operations
from src.components.tab_scenarios import render_tab_scenarios

from src.utils.performance import track_performance


def main() -> None:

    st.set_page_config(
        page_title="Order & Operational Demand Forecasting Mini App",
        page_icon="📦",
        layout="wide",
    )

    st.title(
        "📦 Order & Operational Demand Forecasting Mini App (v1.3)"
    )

    st.caption(
        "End-to-End Demand Planning, Active/Non-Active Governance, "
        "4-Phase Ramadan Overlap Simulation & Downstream Manpower / "
        "5-Component COGS / Courier Calculator"
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Data & Governance",
            "2. Baseline & Ramadan Engine",
            "3. Campaign & New Client Simulator",
            "4. Manpower, COGS & Courier",
            "5. Executive Dashboard & Export",
        ]
    )

    with tab1:
        with track_performance("tab_ingestion"):
            render_tab_ingestion()

    with tab2:
        with track_performance("tab_forecasting"):
            render_tab_forecasting()

    with tab3:
        with track_performance("tab_scenarios"):
            render_tab_scenarios()

    with tab4:
        with track_performance("tab_operations"):
            render_tab_operations()

    with tab5:
        with track_performance("tab_dashboard"):
            render_tab_dashboard()


if __name__ == "__main__":
    with track_performance("full_app_execution"):
        main()
