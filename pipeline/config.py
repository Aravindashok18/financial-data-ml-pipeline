import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "loan_applications_raw.csv"
CLEAN_DATA_PATH = BASE_DIR / "data" / "clean" / "loan_applications_clean.csv"
MODEL_PATH = BASE_DIR / "models" / "loan_default_model.joblib"
REPORT_PATH = BASE_DIR / "reports" / "findings.md"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"

# SQLAlchemy engine URL. Defaults to a local SQLite file so the pipeline runs
# with zero setup; point this at a real MySQL instance in production, e.g.
# mysql+pymysql://user:password@host:3306/loans
DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{BASE_DIR / 'data' / 'loans.db'}")

TARGET_COLUMN = "defaulted"
RANDOM_SEED = 42
