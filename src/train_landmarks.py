"""Train the MediaPipe 468-landmark RandomForest classifier from datan.csv.

Fixes two issues present in the legacy Emotion-Detection-V1 scripts:
1. Applies translation- and scale-invariant per-face landmark normalization so
   the classifier learns facial geometry rather than face position/frame size
   (raw pixel centroids in datan.csv differ strongly across classes).
2. Embeds StandardScaler inside a scikit-learn Pipeline saved with joblib so
   inference never calls fit_transform on a single sample.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Allow running directly as `python src/train_landmarks.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_LABELS,
    LANDMARK_FEATURE_COUNT,
    LANDMARK_MODEL_PATH,
    METRICS_PATH,
    MODELS_DIR,
    normalize_landmarks,
)

DEFAULT_CSV_PATH = (
    r"C:\Users\vijay\Project_25\CV_platform\CV_platform"
    r"\Emotion-Detection-V1\csv_files\datan.csv"
)


def load_and_prepare(csv_path: Path):
    """Load datan.csv, validate schema, drop NaNs, and normalize landmarks."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    total_rows = len(df)

    if "Class" not in df.columns:
        raise ValueError("Expected a 'Class' column in the CSV.")

    feature_cols = [c for c in df.columns if c != "Class"]
    if len(feature_cols) != LANDMARK_FEATURE_COUNT:
        raise ValueError(
            f"Expected {LANDMARK_FEATURE_COUNT} landmark columns, found {len(feature_cols)}."
        )

    df = df.dropna().copy()
    df["Class"] = df["Class"].astype(str).str.strip()
    df = df[df["Class"].isin(CLASS_LABELS)].copy()
    dropped_rows = total_rows - len(df)

    if df.empty:
        raise ValueError(f"No valid rows matching CLASS_LABELS={CLASS_LABELS} found.")

    raw_features = df[feature_cols].to_numpy(dtype=np.float32)
    X = normalize_landmarks(raw_features)
    y = df["Class"].to_numpy()

    class_counts = {label: int((y == label).sum()) for label in CLASS_LABELS}
    return X, y, total_rows, dropped_rows, class_counts


def train(csv_path: Path, output_model: Path, output_metrics: Path) -> dict:
    """Train pipeline, evaluate on stratified hold-out split, and persist artifacts."""
    print(f"Loading dataset from: {csv_path}")
    X, y, total_rows, dropped_rows, class_counts = load_and_prepare(csv_path)
    print(f"Valid rows: {len(y)} (dropped: {dropped_rows}) | Class counts: {class_counts}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=None,
                    random_state=42,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    print("Training Pipeline(StandardScaler -> RandomForestClassifier)...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    report_text = classification_report(y_test, y_pred, labels=CLASS_LABELS, digits=4)
    report_dict = classification_report(
        y_test, y_pred, labels=CLASS_LABELS, output_dict=True
    )
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_LABELS).tolist()

    print("\n=== Hold-Out Test Evaluation (20% Stratified Split) ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")
    print("\nClassification Report:")
    print(report_text)
    print(f"Confusion Matrix (order={CLASS_LABELS}):")
    for row_label, row in zip(CLASS_LABELS, cm):
        print(f"  {row_label:>10s}: {row}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    output_model.parent.mkdir(parents=True, exist_ok=True)
    output_metrics.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, output_model, compress=3)
    model_size_mb = output_model.stat().st_size / (1024 * 1024)
    print(f"\nSaved landmark pipeline to {output_model} ({model_size_mb:.2f} MB)")

    metrics = {
        "model_name": "StandardScaler + RandomForestClassifier (200 trees, balanced)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_csv_name": csv_path.name,
        "dataset_total_rows": total_rows,
        "dataset_valid_rows": int(len(y)),
        "dataset_dropped_rows": int(dropped_rows),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "class_labels": CLASS_LABELS,
        "class_counts": class_counts,
        "feature_count": LANDMARK_FEATURE_COUNT,
        "normalization": "centroid-centered, isotropic RMS-radius normalized per face",
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "classification_report": report_dict,
        "confusion_matrix": cm,
        "model_size_mb": round(model_size_mb, 2),
        "pipeline_classes": [str(c) for c in pipeline.classes_],
        "notes": (
            "Landmarks are normalized per face before StandardScaler to remove "
            "screen-position and scale leakage found in raw datan.csv pixel "
            "coordinates. Because datan.csv contains sequential video frames, "
            "random stratified split accuracy reflects within-dataset "
            "performance and can be optimistic on unseen subjects."
        ),
    }

    with open(output_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved evaluation metrics to {output_metrics}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train MediaPipe landmark RandomForest model.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(DEFAULT_CSV_PATH),
        help="Path to datan.csv containing Class, x1, y1, ..., x468, y468.",
    )
    parser.add_argument(
        "--output-model",
        type=Path,
        default=LANDMARK_MODEL_PATH,
        help="Destination path for joblib-saved pipeline.",
    )
    parser.add_argument(
        "--output-metrics",
        type=Path,
        default=METRICS_PATH,
        help="Destination path for JSON evaluation metrics.",
    )
    args = parser.parse_args()
    train(args.csv, args.output_model, args.output_metrics)


if __name__ == "__main__":
    main()
