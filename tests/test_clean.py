import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.clean import clean_pipeline, deduplicate, handle_outliers, impute, normalize


def _sample_raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [1, 1, 2, 3, 3],
            "age": [35, 35, 250, 40, 40],
            "annual_income": ["$50,000.00", "$50,000.00", 60000.0, np.nan, np.nan],
            "credit_score": [700, 700, 650, np.nan, np.nan],
            "employment_length_years": [5.0, 5.0, 3.0, 2.0, 2.0],
            "loan_amount": ["$10,000.00", "$10,000.00", 20000.0, 15000.0, 15000.0],
            "previous_defaults": [0, 0, 1, 0, 0],
            "debt_to_income": [0.2, 0.2, 0.3, 0.25, 0.25],
            "region": ["california", "california", "CA", "Texas", "Texas"],
            "loan_purpose": ["auto", "auto", "medical", "auto", "auto"],
            "application_date": [
                "2023-01-01",
                "2023-01-01",
                "01/15/2023",
                "2023-02-01",
                "2023-02-02",
            ],
            "defaulted": [0, 0, 1, 0, 0],
        }
    )


def test_normalize_parses_currency_and_region():
    df = normalize(_sample_raw())
    assert df["annual_income"].iloc[0] == 50000.0
    assert df["region"].iloc[0] == "California"
    assert df["region"].iloc[2] == "California"


def test_deduplicate_removes_exact_and_customer_duplicates():
    df = normalize(_sample_raw())
    deduped = deduplicate(df)
    # customer 1's exact dupe collapses, and customer 3 keeps only the latest
    # application (2023-02-02), so we go from 5 rows to 3.
    assert len(deduped) == 3
    assert set(deduped["customer_id"]) == {1, 2, 3}
    kept_row = deduped[deduped["customer_id"] == 3].iloc[0]
    assert kept_row["application_date"] == pd.Timestamp("2023-02-02")


def test_handle_outliers_clips_implausible_age():
    df = normalize(_sample_raw())
    df = deduplicate(df)
    clipped = handle_outliers(df)
    assert clipped["age"].max() <= 100
    assert clipped["was_outlier_clipped"].sum() >= 1


def test_impute_fills_missing_and_flags_it():
    df = normalize(_sample_raw())
    df = deduplicate(df)
    df = handle_outliers(df)
    imputed = impute(df)
    assert imputed["credit_score"].isna().sum() == 0
    assert imputed["credit_score_was_missing"].sum() >= 1


def test_full_pipeline_runs_end_to_end():
    cleaned, stats = clean_pipeline(_sample_raw())
    assert stats["rows_in"] == 5
    assert stats["rows_out"] == len(cleaned)
    assert cleaned.isna().sum().sum() == 0
