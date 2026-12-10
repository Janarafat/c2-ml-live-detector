"""
model_training.py
=================
Trains and evaluates the Random Forest C2 classifier.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split


def _new_random_forest(random_state: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=250,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
    )


def _fit_final_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int,
    calibrate: bool,
) -> tuple[RandomForestClassifier | CalibratedClassifierCV, RandomForestClassifier]:
    base_model = _new_random_forest(random_state)

    if calibrate:
        # Reserve 15% of training data for calibration fitting.
        X_tr, X_cal, y_tr, y_cal = train_test_split(
            X_train, y_train, test_size=0.15, random_state=random_state, stratify=y_train
        )
        base_model.fit(X_tr, y_tr)
        model = CalibratedClassifierCV(
            base_model, method="isotonic", cv="prefit")
        model.fit(X_cal, y_cal)
        return model, base_model

    base_model.fit(X_train, y_train)
    return base_model, base_model


def train_random_forest(
    dataset_path:  str | Path,
    features_path: str | Path = "testing/models/c2_features.pkl",
    model_path:    str | Path = "testing/models/c2_model.pkl",
    reports_dir:   str | Path = "ml/reports",
    test_size:     float = 0.2,
    random_state:  int = 42,
    calibrate:     bool = False,
    n_cv_folds:    int = 5,
    prune_zero_importance: bool = True,
) -> dict:
    """
    Train the Random Forest and save model + metrics.

    Returns the metrics dict (also written to reports_dir/metrics.json).
    """
    dataset_path = Path(dataset_path)
    features_path = Path(features_path)
    model_path = Path(model_path)
    reports_dir = Path(reports_dir)

    df = pd.read_csv(dataset_path)
    features = joblib.load(features_path)

    X = df[features]
    y = df["label"].astype(int)

    # ── Stratified train / test split ────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # ── Cross-validation on training fold (variance-aware estimate) ──────────
    print(f"Running {n_cv_folds}-fold stratified cross-validation …")
    cv_estimator = _new_random_forest(random_state)
    cv = StratifiedKFold(n_splits=n_cv_folds, shuffle=True,
                         random_state=random_state)
    cv_f1 = cross_val_score(cv_estimator, X_train, y_train, cv=cv,
                            scoring="f1", n_jobs=-1)
    print(f"  CV F1: {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")

    # ── Final model ───────────────────────────────────────────────────────────
    model, base_model = _fit_final_model(
        X_train, y_train, random_state, calibrate)
    predictions = model.predict(X_test)

    # ── Feature importance & optional pruning ────────────────────────────────
    # For calibrated models, importances live on the underlying estimator.
    raw_rf = base_model
    importances = raw_rf.feature_importances_

    importance_df = (
        pd.DataFrame({"feature": features, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    if prune_zero_importance:
        zero_importance = set(
            importance_df.loc[importance_df["importance"] <= 0, "feature"]
        )
        kept = [feature for feature in features if feature not in zero_importance]
        n_pruned = len(features) - len(kept)
        if n_pruned:
            print(
                f"  Pruned {n_pruned} zero-importance features; "
                f"retraining final model on {len(kept)} features"
            )
            features = kept
            X_train = X_train[features]
            X_test = X_test[features]
            model, base_model = _fit_final_model(
                X_train, y_train, random_state, calibrate
            )
            predictions = model.predict(X_test)
            importance_df = (
                pd.DataFrame({
                    "feature": features,
                    "importance": base_model.feature_importances_,
                })
                .sort_values("importance", ascending=False)
                .reset_index(drop=True)
            )
            joblib.dump(features, features_path)
            features_path.with_suffix(".json").write_text(
                json.dumps(features, indent=2), encoding="utf-8"
            )

    # ── Persist artefacts ────────────────────────────────────────────────────
    model_path.parent.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)

    # Save train / test splits for offline evaluation
    df.loc[X_train.index].to_csv(
        dataset_path.parent / "train.csv", index=False)
    df.loc[X_test.index].to_csv(dataset_path.parent / "test.csv",  index=False)

    importance_df.to_csv(reports_dir / "feature_importance.csv", index=False)

    # ── Metrics ───────────────────────────────────────────────────────────────
    metrics = {
        "rows":                  int(len(df)),
        "train_rows":            int(len(X_train)),
        "test_rows":             int(len(X_test)),
        "label_counts":          {str(k): int(v)
                                  for k, v in y.value_counts().sort_index().items()},
        "cv_f1_mean":            float(round(cv_f1.mean(), 6)),
        "cv_f1_std":             float(round(cv_f1.std(),  6)),
        "calibrated":            calibrate,
        "confusion_matrix":      confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "features":              features,
    }
    (reports_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    # Pretty summary
    print("\n── Holdout test results ────────────────────────────────────────────")
    print(classification_report(y_test, predictions, zero_division=0))

    return metrics


def evaluate_model(
    dataset_path:  str | Path,
    features_path: str | Path = "testing/models/c2_features.pkl",
    model_path:    str | Path = "testing/models/c2_model.pkl",
    output_path:   str | Path = "ml/reports/evaluation.json",
) -> dict:
    """
    Evaluate a trained model on an independent dataset (e.g. test.csv).
    No scaler needed — trees are scale-invariant.
    """
    df = pd.read_csv(dataset_path)
    features = joblib.load(features_path)
    model = joblib.load(model_path)

    X = df[features].replace([np.inf, -np.inf], 0).fillna(0)
    y = df["label"].astype(int)
    predictions = model.predict(X)

    metrics = {
        "rows":                  int(len(df)),
        "confusion_matrix":      confusion_matrix(y, predictions).tolist(),
        "classification_report": classification_report(
            y, predictions, output_dict=True, zero_division=0
        ),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
