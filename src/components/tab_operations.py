from __future__ import annotations

import pandas as pd
import streamlit as st

from src.business_logic.calculators import (
    allocate_courier_service,
    calculate_cogs_projections,
    calculate_manpower_plan,
)


def render_tab_operations() -> None:
    st.subheader("4. Manpower Line Capacity, 5-Component COGS & Courier Allocation")

    final_df = st.session_state.get("final_forecast_df")
    if final_df is None or final_df.empty:
        st.warning("Please generate a forecast in Tabs 2 & 3 first.")
        return

    warehouses = sorted(final_df["Warehouse"].unique().tolist())
    wb_pairs = final_df[["Warehouse", "Brand"]].drop_duplicates()

    # 1. Manpower Capacity & Interactive Gap Simulation (BR-06A)
    st.markdown("### 4A. Warehouse Packing Line Capacity & Shortage Gap Simulator (`BR-06A`)")
    default_mp = st.session_state.get("manpower_params_df")
    if default_mp is None or default_mp.empty:
        default_mp = pd.DataFrame(
            [
                {
                    "warehouse": w,
                    "prod_per_hour_per_line": 45.0,
                    "mp_per_line": 4,
                    "available_mp": 20,
                    "active_packing_lines": 5,
                    "effective_work_hours": 8.0,
                    "target_processed_pct": 1.0,
                    "adj_packing_lines": 0,
                    "adj_mp": 0,
                    "adj_work_hours": 0.0,
                    "adj_target_pct": 0.0,
                }
                for w in warehouses
            ]
        )

    edited_mp_params = st.data_editor(
        default_mp,
        num_rows="dynamic",
        use_container_width=True,
        key="mp_params_editor",
    )
    st.session_state["manpower_params_df"] = edited_mp_params

    mp_plan_df = calculate_manpower_plan(final_df, edited_mp_params)
    st.session_state["manpower_plan_df"] = mp_plan_df

    shortage_cnt = int((mp_plan_df["Capacity_Status"] == "SHORTAGE").sum())
    rem_shortage_cnt = int((mp_plan_df["Adjusted_Status"] == "SHORTAGE").sum())
    c1, c2 = st.columns(2)
    c1.metric("Initial Shortage Warehouse-Days", shortage_cnt)
    c2.metric("Post-Adjustment Shortage Warehouse-Days", rem_shortage_cnt)
    st.dataframe(mp_plan_df, use_container_width=True)

    # 2. 5-Component COGS Calculator (BR-06B)
    st.markdown("### 4B. 5-Component COGS Projection (`BR-06B`)")
    default_cogs = st.session_state.get("cogs_params_df")
    if default_cogs is None or default_cogs.empty:
        default_cogs = pd.DataFrame(
            [
                {
                    "warehouse": r["Warehouse"],
                    "brand": r["Brand"],
                    "mp_cost_dl_idl": 2500.0,
                    "rental_cost": 800.0,
                    "packaging_cost": 1200.0,
                    "depre_cost": 250.0,
                    "claim_cost": 150.0,
                }
                for r in wb_pairs.to_dict(orient="records")
            ]
        )

    edited_cogs_params = st.data_editor(
        default_cogs,
        num_rows="dynamic",
        use_container_width=True,
        key="cogs_params_editor",
    )
    st.session_state["cogs_params_df"] = edited_cogs_params

    cogs_dict = calculate_cogs_projections(final_df, edited_cogs_params)
    st.session_state["cogs_dict"] = cogs_dict

    cogs_view = st.radio("Select COGS Aggregation View", ["Monthly", "Weekly", "Daily"], horizontal=True)
    st.dataframe(cogs_dict[cogs_view.lower()], use_container_width=True)

    # 3. Courier & Service-Type Allocation (BR-06B, BR-07)
    st.markdown("### 4C. Courier & Service-Type Pickup Allocation (`Idul Fitri Cut-Off` Flagged)")
    courier_df = allocate_courier_service(
        forecast_df=final_df,
        df_active=st.session_state.get("df_active"),
        scenarios_df=st.session_state.get("scenarios_df"),
    )
    st.session_state["courier_alloc_df"] = courier_df
    st.dataframe(courier_df, use_container_width=True)