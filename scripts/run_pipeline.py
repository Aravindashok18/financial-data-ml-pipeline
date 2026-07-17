"""Cleans the raw dataset and loads it into the database (MySQL in
production, SQLite by default -- see pipeline/config.py:DATABASE_URL)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from pipeline.clean import clean_pipeline
from pipeline.config import CLEAN_DATA_PATH, RAW_DATA_PATH
from pipeline.db import load_to_db


def main() -> None:
    if not RAW_DATA_PATH.exists():
        raise SystemExit(
            f"{RAW_DATA_PATH} not found. Run scripts/generate_data.py first."
        )

    start = time.time()
    raw_df = pd.read_csv(RAW_DATA_PATH)
    cleaned_df, stats = clean_pipeline(raw_df)
    elapsed = time.time() - start

    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(CLEAN_DATA_PATH, index=False)

    rows_loaded = load_to_db(cleaned_df)

    print(f"Rows in:                    {stats['rows_in']:,}")
    print(f"Exact duplicates removed:   {stats['exact_duplicates_removed']:,}")
    print(f"Customer duplicates removed:{stats['customer_duplicates_removed']:,}")
    print(f"Outlier values clipped:     {stats['outliers_clipped']:,}")
    print(f"Missing values imputed:     {stats['missing_values_imputed']}")
    print(f"Rows out:                   {stats['rows_out']:,}")
    print(f"Cleaning took:              {elapsed:.1f}s")
    print(f"Loaded {rows_loaded:,} rows into the database.")
    print(f"Clean CSV written to {CLEAN_DATA_PATH}")


if __name__ == "__main__":
    main()
