                    raw = _read_uploaded_table(file_bytes, hist_file.name)
                    with track_performance("historical_validation"):
                        val_res = validate_and_clean_historical(raw)
                    if not val_res.is_valid:
                        for warning in val_res.warnings:
                            st.warning(warning)
                        for error in val_res.errors:
                            st.error(error)
                        st.stop()

                    st.session_state["raw_hist_df"] = val_res.df
                    st.session_state["val_warnings"] = val_res.warnings
                    st.session_state["historical_file_signature"] = file_signature
                    st.success("Historical dataset successfully validated.")
                except Exception as exc:
                    st.error(f"Failed to process historical data: {exc}")
                    st.stop()
            else:
                st.caption("Using previously validated historical data.")
        else:
            st.session_state.pop("historical_file_signature", None)

    with up_col2:
        cfg_file = st.file_uploader(
            "Upload Operational Master Config (Optional 5-Sheet .xlsx)",
            type=["xlsx"],
        )
        if cfg_file is not None:
            config_bytes = cfg_file.getvalue()
            config_signature = (cfg_file.name, sha256(config_bytes).hexdigest())

            if st.session_state.get("config_file_signature") != config_signature:
                try:
                    with track_performance("master_configuration_loading"):
                        sheet_map = {
                            "Brand_Warehouse_Status": "status_df",
                            "Manpower_Params": "manpower_params_df",
                            "COGS_Params": "cogs_params_df",
                            "Planned_Scenarios": "scenarios_df",
                            "Seasonal_Calendar": "seasonal_calendar_df",
                        }
                        loaded_config = {}
                        with pd.ExcelFile(BytesIO(config_bytes)) as xls:
                            for s_name, state_key in sheet_map.items():
                                if s_name in xls.sheet_names:
                                    loaded_config[state_key] = pd.read_excel(
                                        xls, sheet_name=s_name
                                    )
                        for state_key, dataframe in loaded_config.items():
                            st.session_state[state_key] = dataframe
                        st.session_state["config_file_signature"] = config_signature
                    st.success("Master configuration workbook loaded.")
                except Exception as exc:
                    st.error(f"Failed to load master configuration: {exc}")
                    st.stop()
            else:
                st.caption("Using previously loaded master configuration.")
        else:
            st.session_state.pop("config_file_signature", None)

    for w in st.session_state.get("val_warnings", []):
        st.warning(w)

    hist_df = st.session_state.get("raw_hist_df")
    if hist_df is None or hist_df.empty:
        st.info("Awaiting historical dataset upload or sample data load to proceed.")
        return

    # Sync Brand x Warehouse Governance (BR-10)
    synced_status = sync_brand_warehouse_status(
        hist_df=hist_df,
        status_df=st.session_state.get("status_df"),
        scenarios_df=st.session_state.get("scenarios_df"),
    )

    st.markdown("### Warehouse × Brand Active / Non-Active Governance (`BR-10`)")
    st.caption(
        "Unlisted pairs default to `Active`. Pairs marked `Non Active` are strictly excluded "
        "from ML training, scenario execution, and downstream calculators."
    )
    edited_status = st.data_editor(
        synced_status,
        width="stretch",
        num_rows="fixed",
        column_config={
            "status": st.column_config.SelectboxColumn(
                "Status", options=["Active", "Non Active"], required=True
            ),
        },
        key="status_editor",
    )
    st.session_state["status_df"] = edited_status

    df_active, df_non_active = partition_active_non_active(hist_df, edited_status)
    non_active_audit = compute_non_active_audit_log(hist_df, edited_status)
    st.session_state["df_active"] = df_active
    st.session_state["df_non_active"] = df_non_active
    st.session_state["non_active_audit_df"] = non_active_audit

    # Diagnostics & Churn Audit
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Validated Total Rows", f"{len(hist_df):,}")
    m2.metric("Active Training Rows", f"{len(df_active):,}")
    m3.metric("Excluded Non-Active Rows", f"{len(df_non_active):,}")
    m4.metric("Non-Active Pairs", f"{len(non_active_audit)}")

    if not non_active_audit.empty:
        st.markdown("### Non-Active Historical Volume Churn Audit (`BR-11`)")
        st.dataframe(non_active_audit, width="stretch")

    # Year 1 vs Year 2 Diagnostic on Active Data
    df_active_diag = df_active.copy()
    df_active_diag["Year"] = pd.to_datetime(df_active_diag["date"]).dt.year
    yoy = df_active_diag.groupby("Year", as_index=False)["total_order"].sum()
    if len(yoy) > 1:
        st.markdown("### Year 1 vs. Year 2+ Active Volume Shift Diagnostic (`BR-01`)")
        st.dataframe(yoy, width="stretch")
