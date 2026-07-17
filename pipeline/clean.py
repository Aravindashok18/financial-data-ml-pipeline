"""Reusable cleaning pipeline: dedup -> normalize -> impute -> handle outliers.

Each step is a standalone function operating on a DataFrame and returning a
new DataFrame, so the pipeline can be composed, unit tested, and reused
independently of where the raw data came from.
"""
import numpy as np
import pandas as pd

REGION_CANONICAL = {
    "california": "California",
    "calif.": "California",
    "ca": "California",
    "texas": "Texas",
    "tx": "Texas",
    "new york": "New York",
    "ny": "New York",
    "florida": "Florida",
    "fl": "Florida",
    "illinois": "Illinois",
    "il": "Illinois",
    "ohio": "Ohio",
    "oh": "Ohio",
    "georgia": "Georgia",
    "ga": "Georgia",
    "washington": "Washington",
    "wa": "Washington",
}

NUMERIC_OUTLIER_BOUNDS = {
    "age": (18, 100),
    "loan_amount": (0, None),
    "annual_income": (0, None),
    "employment_length_years": (0, 60),
}


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows, then drop repeat applications for the same
    customer_id keeping the most recent one by application_date."""
    before = len(df)
    df = df.drop_duplicates()
    exact_dupes = before - len(df)

    df = df.sort_values("application_date").drop_duplicates(
        subset="customer_id", keep="last"
    )
    customer_dupes = before - exact_dupes - len(df)

    df.attrs["exact_duplicates_removed"] = exact_dupes
    df.attrs["customer_duplicates_removed"] = customer_dupes
    return df.reset_index(drop=True)


def _parse_currency(value) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = str(value).strip().replace("$", "").replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def _normalize_region(value) -> str:
    if pd.isna(value):
        return np.nan
    key = str(value).strip().lower()
    return REGION_CANONICAL.get(key, str(value).strip())


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["annual_income"] = df["annual_income"].map(_parse_currency)
    df["loan_amount"] = df["loan_amount"].map(_parse_currency)
    df["region"] = df["region"].map(_normalize_region)
    # format="mixed": each value may use a different date format (see
    # generate_data.DATE_FORMATS), so a single inferred format would coerce
    # otherwise-valid dates to NaT.
    df["application_date"] = pd.to_datetime(
        df["application_date"], errors="coerce", format="mixed"
    )
    df["loan_purpose"] = df["loan_purpose"].str.strip().str.lower()

    return df


def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Clip numeric columns to sane bounds and flag rows that needed it."""
    df = df.copy()
    flagged = pd.Series(False, index=df.index)

    for col, (low, high) in NUMERIC_OUTLIER_BOUNDS.items():
        series = df[col]
        out_of_bounds = pd.Series(False, index=df.index)
        if low is not None:
            out_of_bounds |= series < low
        if high is not None:
            out_of_bounds |= series > high
        flagged |= out_of_bounds.fillna(False)
        df[col] = series.clip(lower=low, upper=high)

    # IQR-based clipping for debt_to_income, which has no fixed domain bound
    q1, q3 = df["debt_to_income"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    flagged |= ((df["debt_to_income"] < lower) | (df["debt_to_income"] > upper)).fillna(False)
    df["debt_to_income"] = df["debt_to_income"].clip(lower=max(lower, 0), upper=upper)

    df["was_outlier_clipped"] = flagged
    df.attrs["outliers_clipped"] = int(flagged.sum())
    return df


def impute(df: pd.DataFrame) -> pd.DataFrame:
    """Median-impute numeric columns, mode-impute categoricals, and add a
    per-column missing-value indicator so imputation doesn't hide signal."""
    df = df.copy()
    numeric_cols = [
        "credit_score",
        "employment_length_years",
        "annual_income",
        "debt_to_income",
    ]
    categorical_cols = ["region"]

    missing_before = {}
    for col in numeric_cols:
        missing_before[col] = int(df[col].isna().sum())
        df[f"{col}_was_missing"] = df[col].isna()
        df[col] = df[col].fillna(df[col].median())

    for col in categorical_cols:
        missing_before[col] = int(df[col].isna().sum())
        df[f"{col}_was_missing"] = df[col].isna()
        df[col] = df[col].fillna(df[col].mode().iloc[0])

    df.attrs["missing_values_imputed"] = missing_before
    return df


def clean_pipeline(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Runs the full cleaning pipeline and returns the cleaned frame plus a
    summary of what was changed, for reporting."""
    stats = {"rows_in": len(raw_df)}

    df = normalize(raw_df)
    df = deduplicate(df)
    stats["exact_duplicates_removed"] = df.attrs.get("exact_duplicates_removed", 0)
    stats["customer_duplicates_removed"] = df.attrs.get("customer_duplicates_removed", 0)

    df = handle_outliers(df)
    stats["outliers_clipped"] = df.attrs.get("outliers_clipped", 0)

    df = impute(df)
    stats["missing_values_imputed"] = df.attrs.get("missing_values_imputed", {})

    stats["rows_out"] = len(df)
    return df, stats
