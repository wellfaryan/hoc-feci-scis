from __future__ import annotations

import pandas as pd
from src.business_logic.governance import (
    compute_non_active_audit_log,
    partition_active_non_active,
    sync_brand_warehouse_status,
)


def test_unlisted_pairs_default_active_and_partition_isolates_non_active():
    hist = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-01-01"), "warehouse": "WH-1", "brand": "ActiveBrand", "channel": "Shopee", "courier": "SPX", "service_type": "Regular", "total_order": 100},
            {"date": pd.Timestamp("2026-01-01"), "warehouse": "WH-1", "brand": "ChurnedBrand", "channel": "Shopee", "courier": "SPX", "service_type": "Regular", "total_order": 25},
        ]
    )
    status_in = pd.DataFrame(
        [{"warehouse": "WH-1", "brand": "ChurnedBrand", "status": "Non Active", "effective_non_active_date": "2026-02-01", "notes": "Churned"}]
    )
    synced = sync_brand_warehouse_status(hist, status_in)
    assert set(synced["status"]) == {"Active", "Non Active"}

    df_act, df_non = partition_active_non_active(hist, synced)
    assert len(df_act) == 1
    assert df_act.iloc[0]["brand"] == "ActiveBrand"
    assert len(df_non) == 1

    audit = compute_non_active_audit_log(hist, synced)
    assert len(audit) == 1
    assert audit.iloc[0]["Warehouse_Churn_Impact_Pct"] == 20.0
    assert audit.iloc[0]["Overall_Churn_Impact_Pct"] == 20.0