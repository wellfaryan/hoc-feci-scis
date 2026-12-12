from __future__ import annotations

import pandas as pd
import streamlit as st

from src.business_logic.scenarios import apply_scenarios_with_governance, parse_channel_split
from src.config.settings import DEFAULT_PAYDAY_END, DEFAULT_PAYDAY_START, SCENARIO_TYPES


def render_tab_scenarios() -> None:
    st.subheader("3. Ad-Hoc Campaign & New Client Scenario Simulator")

    forecast_out = st.session_state.get("forecast_output")
    if forecast_out is None:
        st.warning("Please run the Baseline & Seasonal Forecast Engine in Tab 2 first.")
        return

    scenarios_df = st.session_state.get(
        "scenarios_df",
        pd.DataFrame(
            columns=[
                "scenario_id",
                "scenario_type",
                "brand",
                "warehouse",
                "start_date",
                "end_date",
                "uplift_mode",
                "uplift_value",
                "channel_split",
                "benchmark_courier_brand",
            ]
        ),
    )

    with st.form("add_scenario_form"):
        st.markdown("**Add New Scenario (`BR-03`, `BR-04`)**")
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        scen_id = r1c1.text_input("Scenario ID", value=f"SCN-{len(scenarios_df) + 1:03d}")
        scen_type = r1c2.selectbox("Scenario Type", SCENARIO_TYPES)
        brand = r1c3.text_input("Brand Name", value="GlowSkin ID")
        warehouse = r1c4.text_input("Warehouse", value="WH-JKT-01")

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        start_d = r2c1.date_input("Start Date")
        end_d = r2c2.date_input("End Date")
        uplift_mode = r2c3.selectbox("Uplift Mode", ["Number", "Percentage"])
        uplift_val = r2c4.number_input("Uplift Value (+Orders/Day or +%)", min_value=0.0, value=100.0)

        r3c1, r3c2 = st.columns(2)
        ch_split = r3c1.text_input("Channel Split (% summing to 100)", value="Shopee:60;TikTok:40")
        bm_brand = r3c2.text_input("Benchmark Courier Brand (Optional for New Client)", value="")

        submitted = st.form_submit_button("Add Scenario")
        if submitted:
            if end_d < start_d:
                st.error("End Date must be on or after Start Date.")
            elif scen_type == "New Client Onboarding" and uplift_mode != "Number":
                st.error("New Client Onboarding requires 'Number' uplift mode (`BR-03`).")
            else:
                _, split_err = parse_channel_split(ch_split)
                if split_err:
                    st.error(split_err)
                else:
                    new_row = pd.DataFrame(
                        [
                            {
                                "scenario_id": scen_id.strip(),
                                "scenario_type": scen_type,
                                "brand": brand.strip(),
                                "warehouse": warehouse.strip(),
                                "start_date": start_d.strftime("%Y-%m-%d"),
                                "end_date": end_d.strftime("%Y-%m-%d"),
                                "uplift_mode": uplift_mode,
                                "uplift_value": float(uplift_val),
                                "channel_split": ch_split.strip(),
                                "benchmark_courier_brand": bm_brand.strip(),
                            }
                        ]
                    )
                    scenarios_df = pd.concat([scenarios_df, new_row], ignore_index=True)
                    st.session_state["scenarios_df"] = scenarios_df
                    st.success(f"Scenario '{scen_id}' added.")

    st.markdown("### Configured Scenarios Table")
    edited_scenarios = st.data_editor(
        scenarios_df,
        num_rows="dynamic",
        use_container_width=True,
        key="scenarios_editor",
    )
    st.session_state["scenarios_df"] = edited_scenarios

    exec_res = apply_scenarios_with_governance(
        base_forecast_df=forecast_out.daily_forecast,
        scenarios_df=edited_scenarios,
        status_df=st.session_state.get("status_df"),
        seasonal_calendar_df=st.session_state.get("seasonal_calendar_df"),
        payday_start=st.session_state.get("payday_start", DEFAULT_PAYDAY_START),
        payday_end=st.session_state.get("payday_end", DEFAULT_PAYDAY_END),
    )
    for w in exec_res.warnings:
        st.warning(w)

    st.session_state["final_forecast_df"] = exec_res.forecast_df
    st.session_state["applied_scenarios_df"] = exec_res.applied_scenarios
    st.metric(
        "Total Combined Forecast Orders (Active Entities)",
        f"{int(exec_res.forecast_df['Total_Forecast_Orders'].sum()):,}",
    )