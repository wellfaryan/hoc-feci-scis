from __future__ import annotations

from dataclasses import dataclass, field
import pandas as pd

from src.business_logic.calendar_engine import classify_gregorian_tag, map_ramadan_phases
from src.config.settings import DEFAULT_PAYDAY_END, DEFAULT_PAYDAY_START


@dataclass
class ScenarioExecutionResult:
    forecast_df: pd.DataFrame
    applied_scenarios: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def parse_channel_split(split_str: str) -> tuple[dict[str, float], str | None]:
    """Parse 'Shopee:50;TikTok:50' and enforce exact 100% sum (BR-03, BR-04)."""
    if not split_str or not str(split_str).strip():
        return {}, "Channel split cannot be empty."

    parts = [p.strip() for p in str(split_str).split(";") if p.strip()]
    splits: dict[str, float] = {}
    for part in parts:
        if ":" not in part:
            return {}, f"Invalid channel split token '{part}'. Expected 'Channel:Pct'."
        ch, pct_raw = part.split(":", 1)
        ch = ch.strip()
        if not ch:
            return {}, "Channel name in channel split cannot be empty."
        try:
            pct = float(pct_raw.strip())
        except ValueError:
            return {}, f"Invalid percentage '{pct_raw}' for channel '{ch}'."
        if pct < 0:
            return {}, f"Negative percentage '{pct}' is not allowed for channel '{ch}'."
        splits[ch] = splits.get(ch, 0.0) + pct

    total_pct = round(sum(splits.values()), 4)
    if abs(total_pct - 100.0) > 1e-3:
        return {}, f"Channel split percentages must sum to 100% (currently {total_pct}%)."

    return {k: v / 100.0 for k, v in splits.items()}, None


def apply_scenarios_with_governance(
    base_forecast_df: pd.DataFrame,
    scenarios_df: pd.DataFrame | None,
    status_df: pd.DataFrame | None,
    seasonal_calendar_df: pd.DataFrame | None = None,
    payday_start: int = DEFAULT_PAYDAY_START,
    payday_end: int = DEFAULT_PAYDAY_END,
) -> ScenarioExecutionResult:
    """
    Overlay ad-hoc campaigns and New Client Onboarding scenarios onto active forecast,
    enforcing Non-Active Master Override (BR-10) and BR-03/BR-04 rules.
    """
    df = base_forecast_df.copy()
    warnings: list[str] = []

    if scenarios_df is None or scenarios_df.empty:
        return ScenarioExecutionResult(
            forecast_df=df,
            applied_scenarios=pd.DataFrame(),
            warnings=[],
        )

    non_active_set: set[tuple[str, str]] = set()
    if status_df is not None and not status_df.empty:
        na_rows = status_df.loc[status_df["status"] == "Non Active"]
        non_active_set = set(
            zip(
                na_rows["warehouse"].astype(str).str.strip(),
                na_rows["brand"].astype(str).str.strip(),
            )
        )

    applied_records = []
    for scen in scenarios_df.to_dict(orient="records"):
        scen_id = str(scen.get("scenario_id", "")).strip()
        scen_type = str(scen.get("scenario_type", "")).strip()
        brand = str(scen.get("brand", "")).strip()
        warehouse = str(scen.get("warehouse", "")).strip()
        uplift_mode = str(scen.get("uplift_mode", "Number")).strip()
        uplift_val = float(scen.get("uplift_value", 0.0) or 0.0)

        # Master Override Check (BR-10)
        if (warehouse, brand) in non_active_set:
            warnings.append(
                f"Master Override (BR-10): Scenario '{scen_id}' targeting ({warehouse} × {brand}) "
                f"was automatically disabled because the pair is set to 'Non Active'."
            )
            scen_copy = dict(scen)
            scen_copy["execution_status"] = "Disabled (Non Active Master Override)"
            applied_records.append(scen_copy)
            continue

        start_dt = pd.to_datetime(scen.get("start_date"), errors="coerce")
        end_dt = pd.to_datetime(scen.get("end_date"), errors="coerce")
        if pd.isna(start_dt) or pd.isna(end_dt) or end_dt < start_dt:
            warnings.append(f"Scenario '{scen_id}' skipped due to invalid date range.")
            continue

        if scen_type == "New Client Onboarding" and uplift_mode != "Number":
            warnings.append(
                f"Scenario '{scen_id}' (New Client Onboarding) forced to 'Number' mode per BR-03."
            )
            uplift_mode = "Number"

        splits, split_err = parse_channel_split(str(scen.get("channel_split", "")))
        if split_err:
            warnings.append(f"Scenario '{scen_id}' skipped: {split_err}")
            continue

        scen_dates = pd.date_range(start_dt.normalize(), end_dt.normalize(), freq="D")

        if uplift_mode == "Percentage":
            pct_mult = uplift_val / 100.0
            for ch, ch_share in splits.items():
                mask = (
                    (df["Date"].isin(scen_dates))
                    & (df["Warehouse"] == warehouse)
                    & (df["Brand"] == brand)
                    & (df["Channel"] == ch)
                )
                if mask.any():
                    base_vol = df.loc[mask, "Baseline_Orders"] + df.loc[mask, "Seasonal_Uplift"]
                    add_orders = (base_vol * pct_mult).round().astype(int)
                    df.loc[mask, "Campaign_Uplift"] += add_orders
                else:
                    # Allocate across existing channels of that brand/warehouse if specific channel has no history
                    wh_b_mask = (
                        (df["Date"].isin(scen_dates))
                        & (df["Warehouse"] == warehouse)
                        & (df["Brand"] == brand)
                    )
                    if wh_b_mask.any():
                        day_totals = df.loc[wh_b_mask].groupby("Date")[["Baseline_Orders", "Seasonal_Uplift"]].sum().sum(axis=1)
                        new_rows = []
                        for d_val, tot_v in day_totals.items():
                            add_v = int(round(float(tot_v) * pct_mult * ch_share))
                            new_rows.append(
                                {
                                    "Date": d_val,
                                    "Warehouse": warehouse,
                                    "Brand": brand,
                                    "Channel": ch,
                                    "Seasonal_Phase": map_ramadan_phases(pd.Series([d_val]), seasonal_calendar_df)[0].iloc[0],
                                    "Calendar_Tag": classify_gregorian_tag(pd.Series([d_val]), payday_start, payday_end).iloc[0],
                                    "Baseline_Orders": 0,
                                    "Seasonal_Uplift": 0,
                                    "Campaign_Uplift": add_v,
                                    "New_Client_Orders": 0,
                                    "Total_Forecast_Orders": add_v,
                                }
                            )
                        if new_rows:
                            df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        else:
            # Absolute Number Mode (New Client Onboarding or Existing Brand +N daily orders)
            is_new_client = scen_type == "New Client Onboarding"
            target_col = "New_Client_Orders" if is_new_client else "Campaign_Uplift"

            # Restrict to forecast horizon dates if df is non-empty
            if not df.empty:
                min_f, max_f = df["Date"].min(), df["Date"].max()
                scen_dates = scen_dates[(scen_dates >= min_f) & (scen_dates <= max_f)]

            for d_val in scen_dates:
                s_phase = map_ramadan_phases(pd.Series([d_val]), seasonal_calendar_df)[0].iloc[0]
                c_tag = classify_gregorian_tag(pd.Series([d_val]), payday_start, payday_end).iloc[0]
                for ch, ch_share in splits.items():
                    add_orders = int(round(uplift_val * ch_share))
                    mask = (
                        (df["Date"] == d_val)
                        & (df["Warehouse"] == warehouse)
                        & (df["Brand"] == brand)
                        & (df["Channel"] == ch)
                    )
                    if mask.any():
                        df.loc[mask, target_col] += add_orders
                    else:
                        new_row = {
                            "Date": d_val,
                            "Warehouse": warehouse,
                            "Brand": brand,
                            "Channel": ch,
                            "Seasonal_Phase": s_phase,
                            "Calendar_Tag": c_tag,
                            "Baseline_Orders": 0,
                            "Seasonal_Uplift": 0,
                            "Campaign_Uplift": add_orders if not is_new_client else 0,
                            "New_Client_Orders": add_orders if is_new_client else 0,
                            "Total_Forecast_Orders": add_orders,
                        }
                        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

        scen_copy = dict(scen)
        scen_copy["execution_status"] = "Active / Applied"
        applied_records.append(scen_copy)

    if not df.empty:
        df["Total_Forecast_Orders"] = (
            df["Baseline_Orders"]
            + df["Seasonal_Uplift"]
            + df["Campaign_Uplift"]
            + df["New_Client_Orders"]
        ).clip(lower=0)
        df = df.sort_values(["Date", "Warehouse", "Brand", "Channel"]).reset_index(drop=True)

    return ScenarioExecutionResult(
        forecast_df=df,
        applied_scenarios=pd.DataFrame(applied_records),
        warnings=warnings,
    )