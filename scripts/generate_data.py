import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.config import RAW_DATA_PATH
from pipeline.generate_data import generate


def main() -> None:
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Wrote {len(df):,} raw rows to {RAW_DATA_PATH}")


if __name__ == "__main__":
    main()
