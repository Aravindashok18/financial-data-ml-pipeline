"""Database load step. Uses SQLAlchemy so the same code targets either
MySQL (production, via DATABASE_URL=mysql+pymysql://...) or a local SQLite
file (default, zero-setup local development and CI)."""
import pandas as pd
from sqlalchemy import create_engine

from pipeline.config import DATABASE_URL


def get_engine():
    return create_engine(DATABASE_URL)


def load_to_db(df: pd.DataFrame, table_name: str = "loan_applications") -> int:
    engine = get_engine()
    df.to_sql(table_name, engine, if_exists="replace", index=False, chunksize=5000)
    return len(df)


def read_from_db(table_name: str = "loan_applications") -> pd.DataFrame:
    engine = get_engine()
    return pd.read_sql_table(table_name, engine)
