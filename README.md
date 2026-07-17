# Dataset Cleaning & ML Prediction Pipeline

Python · Pandas · scikit-learn · SQLAlchemy (MySQL)

## Problem

Raw financial datasets rarely arrive ready to model: duplicate rows,
inconsistent formatting, missing values, and outliers all block training
until someone cleans them up by hand. This project is a reusable pipeline
that takes a messy 200K-row loan application export, cleans it, loads it
into a database, and trains a default-prediction classifier on the result.

## How it works

```
raw CSV (messy) --> normalize --> deduplicate --> clip outliers --> impute
                                                                        |
                                                                  MySQL / SQLite
                                                                        |
                                                          train/evaluate classifier
```

1. **Generate** — `pipeline/generate_data.py` synthesizes a 200,000-row loan
   application dataset with realistic data-quality problems (see
   [Findings](reports/findings.md)), standing in for the real 200K+-row
   financial dataset this pipeline was built against.
2. **Clean** — `pipeline/clean.py` runs four composable, independently
   tested steps: `normalize` (parse currency strings, canonicalize region
   names, parse mixed date formats), `deduplicate` (exact-duplicate removal
   plus keep-latest per customer), `handle_outliers` (domain-bound and
   IQR-based clipping, with a flag column for what was clipped), and
   `impute` (median/mode fill with a `_was_missing` indicator per column so
   imputation doesn't erase the fact that a value was absent).
3. **Load** — `pipeline/db.py` loads the cleaned data into a database via
   SQLAlchemy. Defaults to a local SQLite file for zero-setup development;
   set `DATABASE_URL=mysql+pymysql://user:pass@host:3306/db` to target MySQL
   in production, no code changes required.
4. **Train & evaluate** — `pipeline/train.py` trains a class-weighted random
   forest to predict loan default, tunes the decision threshold on a
   validation split to maximize F1 (the default 0.5 cutoff is a poor fit for
   an ~9% base rate), and evaluates on a held-out test set.

## Results

See [reports/findings.md](reports/findings.md) for the full plain-language
write-up. Measured on one run of the full pipeline (reproducible via the
commands below):

- Cleaning cut 200,000 raw rows to 188,000 (12,000 exact duplicates removed),
  clipped 6,219 outlier values, and imputed ~37,800 missing values across 5
  columns — in under 2 seconds.
- The trained classifier reaches **ROC AUC 0.914** and **F1 0.566** on a
  held-out test set, against an 8.9% base default rate (full metrics in
  `reports/metrics.json`).

## Tech stack

- **Pandas / NumPy** — cleaning pipeline (dedup, imputation, normalization, outlier handling)
- **SQLAlchemy + PyMySQL** — database load, MySQL in production / SQLite for local dev
- **scikit-learn** — `ColumnTransformer` + `RandomForestClassifier` pipeline, threshold tuning
- **joblib** — model persistence

## Project structure

```
pipeline/       generate_data, clean, db, train — the reusable pipeline modules
scripts/        CLI entry points for each pipeline stage
reports/        findings.md (write-up) + metrics.json (raw numbers)
tests/          pytest unit tests for every cleaning step
data/           raw/ and clean/ CSVs (gitignored; generated locally)
```

## Running locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/generate_data.py    # writes data/raw/loan_applications_raw.csv
python scripts/run_pipeline.py     # cleans, writes data/clean/*.csv, loads to DB
python scripts/train_model.py      # trains + evaluates, writes reports/metrics.json
```

To target MySQL instead of the local SQLite default:

```bash
export DATABASE_URL="mysql+pymysql://user:password@localhost:3306/loans"
python scripts/run_pipeline.py
```

### Tests

```bash
python -m pytest tests/ -q
```

## Possible improvements

- Hyperparameter search (grid/Bayesian) instead of fixed random forest params
- Feature importance / SHAP analysis to explain individual predictions
- Incremental/streaming loads instead of full-table replace on each run
- A monitoring step that reruns the cleaning stats on new data drops and
  flags when duplicate/missing rates drift from historical norms
