"""Model training, evaluation, and synthetic data generation for sign recognition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLS, extract_geometric_features

SIGN_DESCRIPTIONS: Dict[str, str] = {
    "A": "Closed fist, thumb resting beside index",
    "B": "Four fingers extended together, thumb tucked",
    "C": "Curved C-shape hand",
    "D": "Index extended up, others touch thumb",
    "E": "Fingers curled down onto thumb",
    "F": "Index & thumb touch, other three extended",
    "HELLO": "Open palm wave",
    "YES": "Nodding fist",
    "NO": "Index & middle extended with thumb",
    "THANK_YOU": "Flat palm moving forward from chin",
}


@dataclass
class TrainingResult:
    model: Pipeline
    model_name: str
    accuracy: float
    macro_f1: float
    labels: List[str]
    confusion: np.ndarray
    report_df: pd.DataFrame
    feature_importances: np.ndarray | None


def generate_synthetic_dataset(samples_per_class: int = 120, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic 21-landmark hand sign dataset in memory."""
    rng = np.random.default_rng(seed)
    base_x = np.array([
        0.50, 0.43, 0.38, 0.35, 0.34,
        0.45, 0.44, 0.44, 0.44,
        0.50, 0.50, 0.50, 0.50,
        0.55, 0.56, 0.56, 0.56,
        0.60, 0.62, 0.63, 0.64,
    ])
    base_y = np.array([
        0.82, 0.72, 0.63, 0.56, 0.50,
        0.60, 0.47, 0.38, 0.30,
        0.59, 0.45, 0.35, 0.27,
        0.61, 0.48, 0.39, 0.32,
        0.64, 0.54, 0.47, 0.41,
    ])
    offsets = {
        "A": (0.00, 0.16, 0.03),
        "B": (-0.02, -0.04, -0.02),
        "C": (0.04, 0.06, 0.06),
        "D": (0.01, 0.10, 0.02),
        "E": (0.00, 0.20, 0.05),
        "F": (0.02, 0.05, 0.01),
        "HELLO": (0.05, -0.06, -0.03),
        "YES": (-0.01, 0.18, 0.04),
        "NO": (0.02, 0.08, 0.00),
        "THANK_YOU": (0.03, -0.02, 0.05),
    }
    labels = list(SIGN_DESCRIPTIONS.keys())
    rows = []

    for idx, label in enumerate(labels):
        dx, dy, dz = offsets[label]
        for _ in range(samples_per_class):
            scale = rng.uniform(0.85, 1.18)
            shift_x = rng.uniform(-0.08, 0.08)
            shift_y = rng.uniform(-0.08, 0.08)
            noise = rng.normal(0.0, 0.018, size=(21, 3))

            fy = np.zeros(21)
            fy[5:9] = dy * 0.8
            fy[9:13] = dy * 1.0
            fy[13:17] = dy * 0.9
            fy[17:21] = dy * 0.75
            fy[1:5] = dy * 0.4

            fx = np.zeros(21)
            fx[1:5] = -dx
            fx[17:21] = dx

            sig = np.sin(np.arange(21) * 0.5 + idx * 0.9) * 0.035
            x = (base_x - 0.5) * scale + 0.5 + shift_x + fx + sig + noise[:, 0]
            y = (base_y - 0.5) * scale + 0.5 + shift_y + fy + sig * 0.6 + noise[:, 1]
            z = dz + noise[:, 2]

            xr, yr, zr = x - x[0], y - y[0], z - z[0]
            norm_factor = max(float(np.max(np.sqrt(xr**2 + yr**2 + zr**2))), 1e-5)

            row = {}
            for k in range(21):
                row[f"x{k}"] = xr[k] / norm_factor
                row[f"y{k}"] = yr[k] / norm_factor
                row[f"z{k}"] = zr[k] / norm_factor
            row["label"] = label
            row["description"] = SIGN_DESCRIPTIONS[label]
            rows.append(row)

    return pd.DataFrame(rows)


def _build_classifier(model_name: str, random_state: int = 42):
    if model_name == "Random Forest":
        return RandomForestClassifier(n_estimators=250, random_state=random_state, n_jobs=-1)
    if model_name == "Gradient Boosting":
        return GradientBoostingClassifier(random_state=random_state)
    if model_name == "KNN":
        return KNeighborsClassifier(n_neighbors=7, weights="distance")
    raise ValueError(f"Unsupported model: {model_name}")


def train_and_evaluate(
    df: pd.DataFrame,
    model_name: str = "Random Forest",
    test_size: float = 0.2,
    random_state: int = 42,
) -> TrainingResult:
    """Train a classifier on hand landmark features and return metrics."""
    X = extract_geometric_features(df)
    y = df["label"].astype(str).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    clf = _build_classifier(model_name, random_state=random_state)
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    labels = sorted(list(np.unique(y)))
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    report_dict = classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report_dict).T

    importances = None
    inner_clf = pipeline.named_steps["clf"]
    if hasattr(inner_clf, "feature_importances_"):
        importances = inner_clf.feature_importances_

    return TrainingResult(
        model=pipeline,
        model_name=model_name,
        accuracy=acc,
        macro_f1=macro_f1,
        labels=labels,
        confusion=cm,
        report_df=report_df,
        feature_importances=importances,
    )


def predict_sample(pipeline: Pipeline, sample_df: pd.DataFrame) -> Tuple[str, np.ndarray, List[str]]:
    """Predict sign label and class probabilities for one or more landmark rows."""
    X = extract_geometric_features(sample_df)
    preds = pipeline.predict(X)
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        probs = pipeline.predict_proba(X)
        classes = list(clf.classes_)
    else:
        classes = sorted(list(np.unique(preds)))
        probs = np.eye(len(classes))[0:1]
    return str(preds[0]), probs[0], classes
