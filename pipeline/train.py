"""Trains and evaluates a loan-default classifier on the cleaned dataset."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pipeline.config import MODEL_PATH, METRICS_PATH, RANDOM_SEED, TARGET_COLUMN

NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "credit_score",
    "employment_length_years",
    "loan_amount",
    "previous_defaults",
    "debt_to_income",
]
CATEGORICAL_FEATURES = ["region", "loan_purpose"]
FLAG_FEATURES = [
    "credit_score_was_missing",
    "employment_length_years_was_missing",
    "annual_income_was_missing",
    "debt_to_income_was_missing",
    "region_was_missing",
    "was_outlier_clipped",
]


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("flags", "passthrough", FLAG_FEATURES),
        ]
    )
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def _best_f1_threshold(y_true, y_proba) -> float:
    """Sweeps the decision threshold and returns the one maximizing F1,
    since the default 0.5 cutoff is a poor fit for an ~9% base rate."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )
    best_idx = np.argmax(f1_scores[:-1])  # last point has no matching threshold
    return float(thresholds[best_idx])


def train_and_evaluate(df: pd.DataFrame) -> dict:
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES + FLAG_FEATURES
    X = df[features]
    y = df[TARGET_COLUMN]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_SEED, stratify=y_temp
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    val_proba = pipeline.predict_proba(X_val)[:, 1]
    threshold = _best_f1_threshold(y_val, val_proba)

    test_proba = pipeline.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= threshold).astype(int)

    metrics = {
        "decision_threshold": round(threshold, 4),
        "f1_score": round(f1_score(y_test, test_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, test_proba), 4),
        "classification_report": classification_report(y_test, test_pred, output_dict=True),
        "train_rows": len(X_train),
        "val_rows": len(X_val),
        "test_rows": len(X_test),
        "default_rate": round(float(y.mean()), 4),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics
