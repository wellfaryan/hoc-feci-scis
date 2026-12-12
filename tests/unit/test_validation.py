from __future__ import annotations

import pandas as pd
from src.business_logic.validation import validate_and_clean_historical


def test_val01_missing_column_blocks():
    df = pd.DataFrame({"date": ["2026-01-01"], "warehouse": ["WH-1"]})
    res = validate_and_clean_historical(df)
    assert not res.is_valid
    assert any("VAL-01" in e for e in res.errors)


def test_val02_strips_grand_total_with_warning():
    df = pd.DataFrame(
        [
            {"date": "2026-01-01", "warehouse": " WH-1 ", "brand": "BrandA", "channel": "Shopee", "courier": "SPX", "service_type": "Regular", "total_order": 50},
            {"date": "Grand Total", "warehouse": "", "brand": "", "channel": "", "courier": "", "service_type": "", "total_order": 50},
        ]
    )
    res = validate_and_clean_historical(df)
    assert res.is_valid
    assert res.stripped_rows_count == 1
    assert len(res.df) == 1
    assert res.df.loc[0, "warehouse"] == "WH-1"


def test_val04_blocks_negative_orders():
    df = pd.DataFrame(
        [
            {"date": "2026-01-01", "warehouse": "WH-1", "brand": "BrandA", "channel": "Shopee", "courier": "SPX", "service_type": "Regular", "total_order": -5},
        ]
    )
    res = validate_and_clean_historical(df)
    assert not res.is_valid
    assert any("VAL-04" in e for e in res.errors)