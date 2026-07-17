# Findings: Loan Default Prediction Pipeline

Plain-language summary of what the pipeline found, written for a non-technical
reviewer.

## What we started with

A synthetic 200,000-row loan application export (`scripts/generate_data.py`)
built to mirror the real issues raw financial exports usually have:

- **12,000 exact duplicate rows** (6% of the file) — likely repeated exports
  or a retry bug upstream.
- **Missing values** in credit score (3.8%), employment length (5.6%), annual
  income (2.9%), debt-to-income ratio (4.8%), and region (1.9%).
- **Inconsistent formatting** — income and loan amount stored as both plain
  numbers and `"$50,000.00"`-style strings in the same column; region names
  mixed between `"California"`, `"california"`, `"CA"`, and `"Calif."`; dates
  in four different formats.
- **A handful of impossible values** — ages over 120, and a few negative
  loan amounts.

## What the cleaning pipeline did

`pipeline/clean.py` runs four steps, in order: normalize formats, deduplicate,
clip outliers, then impute missing values (with a `_was_missing` flag column
per field so imputation doesn't silently hide that a value was originally
absent).

On one run of the full 200K-row dataset:

| Step | Result |
|---|---|
| Rows in | 200,000 |
| Exact duplicates removed | 12,000 |
| Outlier values clipped | 6,219 |
| Missing values imputed | ~37,800 across 5 columns |
| Rows out | 188,000 |
| Cleaning + load time | ~2 seconds |

## What the model found

A random forest classifier (`pipeline/train.py`) was trained to predict
whether an applicant defaults, using the cleaned features plus the
missing-value flags. Because only 8.9% of applicants default in this
dataset, the model was trained with balanced class weights, and the decision
threshold was tuned on a held-out validation split (not the test set) to
maximize F1 rather than using the default 0.5 cutoff.

Measured on a held-out test set (`reports/metrics.json`, reproducible via
`python scripts/train_model.py`):

- **ROC AUC: 0.914** — the model ranks defaulters above non-defaulters well;
  given two random applicants, one who defaults and one who doesn't, it
  ranks the defaulter as riskier 91% of the time.
- **F1 score: 0.566** (precision 0.51, recall 0.63) at the tuned threshold —
  against an 8.9% base default rate, a model that just predicted "no one
  defaults" would score 0 on this metric, so this represents real, useful
  lift for flagging at-risk applications for manual review.

## Caveats

This is a synthetic dataset with a hand-built risk signal (credit score,
debt-to-income, prior defaults, loan size), so it's a reasonable proxy for
demonstrating the cleaning + modeling pipeline end to end, not a claim about
real-world loan default rates or model performance on real applicant data.
