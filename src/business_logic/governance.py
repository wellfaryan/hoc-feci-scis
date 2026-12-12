from __future__ import annotations

import pandas as pd


def sync_brand_warehouse_status(
    hist_df: pd.DataFrame,
    status_df: pd.DataFrame | None = None,
    scenarios_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Sync all unique (warehouse, brand) pairs and default unlisted ones to Active (BR-10)."""
    pairs: set[tuple[str, str]] = set()

    if hist_df is not None and not hist_df.empty:
        for w, b in hist_df[["warehouse", "brand"]].drop_duplicates().itertuples(index=False):
            pairs.add((str(w).strip(), str(b).strip()))

    if scenarios_df is not None and not scenarios_df.empty:
        if {"warehouse", "brand"}.issubset(scenarios_df.columns):
            for w, b in (
                scenarios_df[["warehouse", "brand"]].dropna().drop_duplicates().itertuples(index=False)
            ):
                if str(w).strip() and str(b).strip():
                    pairs.add((str(w).strip(), str(b).strip()))

    existing_map: dict[tuple[str, str], dict] = {}
    if status_df is not None and not status_df.empty:
        for row in status_df.to_dict(orient="records"):
            key = (str(row.get("warehouse", "")).strip(), str(row.get("brand", "")).strip())
            if key[0] and key[1]:
                pairs.add(key)
                raw_status = str(row.get("status", "Active")).strip()
                norm_status = "Non Active" if raw_status.lower() in {"non active", "non-active", "inactive"} else "Active"
                existing_map[key] = {
                    "status": norm_status,
                    "effective_non_active_date": row.get("effective_non_active_date", None),
                    "notes": str(row.get("notes", "") or ""),
                }

    rows = []
    for w, b in sorted(pairs):
        meta = existing_map.get(
            (w, b),
            {"status": "Active", "effective_non_active_date": None, "notes": ""},
        )
        rows.append(
            {
                "warehouse": w,
                "brand": b,
                "status": meta["status"],
                "effective_non_active_date": meta["effective_non_active_date"],
                "notes": meta["notes"],
            }
        )

    return pd.DataFrame(
        rows,
        columns=["warehouse", "brand", "status", "effective_non_active_date", "notes"],
    )


def partition_active_non_active(
    hist_df: pd.DataFrame, status_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition historical dataset into df_active and df_non_active (BR-10)."""
    if status_df is None or status_df.empty:
        return hist_df.copy(), hist_df.iloc[0:0].copy()

    merged = hist_df.merge(
        status_df[["warehouse", "brand", "status"]],
        on=["warehouse", "brand"],
        how="left",
    )
    merged["status"] = merged["status"].fillna("Active")

    df_active = merged.loc[merged["status"] == "Active"].drop(columns=["status"]).reset_index(drop=True)
    df_non_active = merged.loc[merged["status"] == "Non Active"].drop(columns=["status"]).reset_index(drop=True)
    return df_active, df_non_active


def compute_non_active_audit_log(
    hist_df: pd.DataFrame, status_df: pd.DataFrame
) -> pd.DataFrame:
    """Compute historical churn volume and impact percentages for Non Active pairs (BR-11)."""
    cols = [
        "Warehouse",
        "Brand",
        "Status",
        "Effective_Non_Active_Date",
        "First_Active_Date",
        "Last_Active_Date",
        "Active_Days_Count",
        "Historical_Total_Orders",
        "Avg_Daily_Orders",
        "Warehouse_Churn_Impact_Pct",
        "Overall_Churn_Impact_Pct",
        "Notes",
    ]
    if status_df is None or status_df.empty or hist_df is None or hist_df.empty:
        return pd.DataFrame(columns=cols)

    non_active_pairs = status_df.loc[status_df["status"] == "Non Active"].copy()
    if non_active_pairs.empty:
        return pd.DataFrame(columns=cols)

    total_all_orders = float(hist_df["total_order"].sum())
    wh_totals = hist_df.groupby("warehouse")["total_order"].sum().to_dict()

    audit_rows = []
    for row in non_active_pairs.to_dict(orient="records"):
        w = row["warehouse"]
        b = row["brand"]
        sub = hist_df[(hist_df["warehouse"] == w) & (hist_df["brand"] == b)]
        pair_orders = float(sub["total_order"].sum()) if not sub.empty else 0.0
        distinct_days = int(sub["date"].nunique()) if not sub.empty else 0
        first_date = sub["date"].min().strftime("%Y-%m-%d") if not sub.empty else "N/A"
        last_date = sub["date"].max().strftime("%Y-%m-%d") if not sub.empty else "N/A"
        avg_daily = round(pair_orders / distinct_days, 2) if distinct_days > 0 else 0.0

        wh_total = float(wh_totals.get(w, 0.0))
        wh_impact = round((pair_orders / wh_total) * 100.0, 2) if wh_total > 0 else 0.0
        overall_impact = round((pair_orders / total_all_orders) * 100.0, 2) if total_all_orders > 0 else 0.0

        eff_date = row.get("effective_non_active_date")
        eff_str = str(eff_date)[:10] if pd.notna(eff_date) and str(eff_date).strip() else ""

        audit_rows.append(
            {
                "Warehouse": w,
                "Brand": b,
                "Status": "Non Active",
                "Effective_Non_Active_Date": eff_str,
                "First_Active_Date": first_date,
                "Last_Active_Date": last_date,
                "Active_Days_Count": distinct_days,
                "Historical_Total_Orders": int(round(pair_orders)),
                "Avg_Daily_Orders": avg_daily,
                "Warehouse_Churn_Impact_Pct": wh_impact,
                "Overall_Churn_Impact_Pct": overall_impact,
                "Notes": str(row.get("notes", "") or ""),
            }
        )

    return pd.DataFrame(audit_rows, columns=cols)