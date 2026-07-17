import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from pipeline.config import CLEAN_DATA_PATH
from pipeline.train import train_and_evaluate


def main() -> None:
    if not CLEAN_DATA_PATH.exists():
        raise SystemExit(
            f"{CLEAN_DATA_PATH} not found. Run scripts/run_pipeline.py first."
        )

    df = pd.read_csv(CLEAN_DATA_PATH)
    metrics = train_and_evaluate(df)

    print(
        f"Train rows: {metrics['train_rows']:,}  "
        f"Val rows: {metrics['val_rows']:,}  "
        f"Test rows: {metrics['test_rows']:,}"
    )
    print(f"Default rate: {metrics['default_rate'] * 100:.1f}%")
    print(f"Decision threshold (tuned on val): {metrics['decision_threshold']:.3f}")
    print(f"F1 score:  {metrics['f1_score']:.4f}")
    print(f"ROC AUC:   {metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
