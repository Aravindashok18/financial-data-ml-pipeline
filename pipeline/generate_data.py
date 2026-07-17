"""Synthesizes a messy 200K-row loan application dataset standing in for the
real financial dataset this pipeline was originally built against.

Deliberately injects the data quality problems the cleaning pipeline exists
to fix: exact and near duplicates, missing values, inconsistent string/date
formatting, and numeric outliers. The default risk label is generated from a
noisy logistic function of the underlying features, so a model trained on
the cleaned data has real signal to learn rather than pure noise.
"""
import numpy as np
import pandas as pd

REGIONS = ["California", "Texas", "New York", "Florida", "Illinois", "Ohio", "Georgia", "Washington"]
REGION_VARIANTS = {
    "California": ["California", "california", "CA", " California", "Calif."],
    "Texas": ["Texas", "texas", "TX", " Texas "],
    "New York": ["New York", "new york", "NY", "New York "],
    "Florida": ["Florida", "florida", "FL"],
    "Illinois": ["Illinois", "illinois", "IL"],
    "Ohio": ["Ohio", "ohio", "OH"],
    "Georgia": ["Georgia", "georgia", "GA"],
    "Washington": ["Washington", "washington", "WA"],
}
LOAN_PURPOSES = ["debt_consolidation", "home_improvement", "medical", "auto", "small_business", "education"]
DATE_FORMATS = ["%Y-%m-%d", "%m/%d/%Y", "%d-%m-%Y", "%b %d, %Y"]


def _messy_region(rng: np.random.Generator, region: str) -> str:
    variants = REGION_VARIANTS[region]
    return rng.choice(variants)


def _format_currency(rng: np.random.Generator, value: float) -> str:
    if rng.random() < 0.4:
        return f"${value:,.2f}"
    return f"{value:.2f}"


def _format_date(rng: np.random.Generator, date: pd.Timestamp) -> str:
    fmt = rng.choice(DATE_FORMATS)
    return date.strftime(fmt)


def generate(n_rows: int = 200_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    n_unique = int(n_rows * 0.94)  # remaining rows will be duplicates
    customer_id = np.arange(100_000, 100_000 + n_unique)

    age = rng.normal(42, 12, n_unique).round().astype(int)
    annual_income = rng.lognormal(mean=10.9, sigma=0.45, size=n_unique)
    credit_score = rng.normal(680, 75, n_unique).round().astype(int)
    employment_length = rng.gamma(shape=2.0, scale=3.5, size=n_unique).round(1)
    loan_amount = rng.lognormal(mean=9.5, sigma=0.6, size=n_unique)
    previous_defaults = rng.poisson(0.35, n_unique)
    debt_to_income = rng.beta(2, 6, n_unique) * 0.9
    region_idx = rng.integers(0, len(REGIONS), n_unique)
    purpose_idx = rng.integers(0, len(LOAN_PURPOSES), n_unique)
    app_dates = pd.Timestamp("2023-01-01") + pd.to_timedelta(
        rng.integers(0, 730, n_unique), unit="D"
    )

    # Noisy logistic signal for the default label so the cleaned data is
    # actually learnable, not just fitting to injected noise.
    z = (
        -6.0
        + 0.035 * (700 - credit_score)
        + 4.5 * debt_to_income
        + 0.55 * previous_defaults
        + 0.00002 * loan_amount
        - 0.05 * employment_length
        - 0.000006 * annual_income
        + rng.normal(0, 0.6, n_unique)
    )
    prob_default = 1 / (1 + np.exp(-z))
    defaulted = rng.binomial(1, prob_default)

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "age": age,
            "annual_income": annual_income,
            "credit_score": credit_score,
            "employment_length_years": employment_length,
            "loan_amount": loan_amount,
            "previous_defaults": previous_defaults,
            "debt_to_income": debt_to_income,
            "region": [REGIONS[i] for i in region_idx],
            "loan_purpose": [LOAN_PURPOSES[i] for i in purpose_idx],
            "application_date": app_dates,
            "defaulted": defaulted,
        }
    )

    # --- inject messiness (numeric outliers first, while columns are still
    # plain floats, before currency strings make them mixed-type) ---

    outlier_idx = rng.choice(len(df), size=int(len(df) * 0.003), replace=False)
    half = len(outlier_idx) // 2
    df.loc[outlier_idx[:half], "age"] = rng.integers(120, 200, size=half)
    df.loc[outlier_idx[half:], "loan_amount"] = -df.loc[outlier_idx[half:], "loan_amount"]

    # Inconsistent region casing/whitespace/abbreviations
    df["region"] = [
        _messy_region(rng, r) if rng.random() < 0.6 else r for r in df["region"]
    ]

    # Currency formatted as strings for a chunk of rows
    df["annual_income"] = [
        _format_currency(rng, v) if rng.random() < 0.35 else v
        for v in df["annual_income"]
    ]
    df["loan_amount"] = [
        _format_currency(rng, v) if rng.random() < 0.35 else v
        for v in df["loan_amount"]
    ]

    # Inconsistent date formatting
    df["application_date"] = [_format_date(rng, d) for d in df["application_date"]]

    # Missing values scattered across several columns
    for col, missing_rate in [
        ("credit_score", 0.04),
        ("employment_length_years", 0.06),
        ("annual_income", 0.03),
        ("region", 0.02),
        ("debt_to_income", 0.05),
    ]:
        mask = rng.random(len(df)) < missing_rate
        df.loc[mask, col] = np.nan

    # Exact duplicate rows (simulating repeated ingestion/export bugs)
    n_dupes = n_rows - n_unique
    dupe_rows = df.sample(n=n_dupes, replace=True, random_state=seed)
    df = pd.concat([df, dupe_rows], ignore_index=True)

    # Shuffle so duplicates aren't trivially adjacent
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    return df


if __name__ == "__main__":
    from pipeline.config import RAW_DATA_PATH

    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = generate()
    data.to_csv(RAW_DATA_PATH, index=False)
    print(f"Wrote {len(data):,} rows to {RAW_DATA_PATH}")
