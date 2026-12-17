from __future__ import annotations

from dataclasses import dataclass, field
import pandas as pd

from src.config.settings import DIMENSION_COLUMNS, MANDATORY_HISTORICAL_COLUMNS


@dataclass
class ValidationResult:
    is_valid: bool
    df: pd.DataFrame = field(default_factory=pd.DataFrame)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stripped_rows_count: int = 0


def validate_and_clean_historical(raw_df: pd.DataFrame) -> ValidationResult:
    """Execute VAL-01 through VAL-05 pre-flight validation guards."""
    errors: list[str] = []
    warnings: list[str] = []

    if raw_df is None or raw_df.empty:
        return ValidationResult(is_valid=False, errors=["Uploaded dataset is empty."])

    df = raw_df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    # VAL-01: Mandatory Schema Check
    missing_cols = [c for c in MANDATORY_HISTORICAL_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(
            f"VAL-01 Schema Error: Missing mandatory columns: {', '.join(missing_cols)}"
        )
        return ValidationResult(is_valid=False, errors=errors)

    # VAL-02: Grand Total / Summary Row Stripping
    summary_pattern = r"^\s*(?:grand\s*total|total)\s*$"
    mask_summary = pd.Series(False, index=df.index)
    for check_col in ["date", "warehouse", "brand"]:
        mask_summary |= (
            df[check_col]
            .astype(str)
            .str.strip()
            .str.contains(summary_pattern, case=False, regex=True, na=False)
        )

    stripped_count = int(mask_summary.sum())
    if stripped_count > 0:
        df = df.loc[~mask_summary].copy()
        warnings.append(
            f"VAL-02 Notice: Automatically stripped {stripped_count} summary/Grand Total row(s)."
        )

    if df.empty:
        errors.append("Dataset contains no transactional rows after stripping summary rows.")
        return ValidationResult(is_valid=False, errors=errors, warnings=warnings)

    # VAL-03: Date Integrity Check
    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    invalid_date_mask = parsed_dates.isna()
    if invalid_date_mask.any():
        bad_indices = df.index[invalid_date_mask].tolist()[:10]
        errors.append(
            f"VAL-03 Date Error: Found {int(invalid_date_mask.sum())} invalid/null date(s) "
            f"at row indices {bad_indices}."
        )
    else:
        df["date"] = parsed_dates.dt.normalize()

    # VAL-04: Numeric & Non-Negative Order Check
    numeric_orders = pd.to_numeric(df["total_order"], errors="coerce")
    invalid_num_mask = numeric_orders.isna() | (numeric_orders < 0)
    if invalid_num_mask.any():
        bad_indices = df.index[invalid_num_mask].tolist()[:10]
        errors.append(
            f"VAL-04 Order Value Error: Found {int(invalid_num_mask.sum())} non-numeric, null, "
            f"or negative 'total_order' row(s) at indices {bad_indices}."
        )
    else:
        df["total_order"] = numeric_orders.round().astype(int)

    # VAL-05: Dimension Hygiene
    for col in DIMENSION_COLUMNS:
        null_dim = df[col].isna() | (df[col].astype(str).str.strip() == "") | (
            df[col].astype(str).str.strip().str.lower() == "nan"
        )
        if null_dim.any():
            bad_indices = df.index[null_dim].tolist()[:10]
            errors.append(
                f"VAL-05 Dimension Error: Column '{col}' has {int(null_dim.sum())} blank/null "
                f"value(s) at row indices {bad_indices}."
            )
        else:
            df[col] = df[col].astype(str).str.strip()

    if "campaign_tag" in df.columns:
        df["campaign_tag"] = df["campaign_tag"].fillna("").astype(str).str.strip()
    else:
        df["campaign_tag"] = ""

    if errors:
        return ValidationResult(
            is_valid=False,
            errors=errors,
            warnings=warnings,
            stripped_rows_count=stripped_count,
        )

    return ValidationResult(
        is_valid=True,
        df=df.reset_index(drop=True),
        errors=[],
        warnings=warnings,
        stripped_rows_count=stripped_count,
    )
