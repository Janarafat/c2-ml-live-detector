"""
Loads the trained model artefacts and predicts on Zeek feature frames
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

try:
    from .zeek_live_features import zeek_rows_to_model_features
except ImportError:
    from zeek_live_features import zeek_rows_to_model_features



def first_existing(paths: list[str | Path]) -> Path:
    for p in paths:
        candidate = Path(p)
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "None of the candidate paths exist:\n"
        + "\n".join(f"  {p}" for p in paths)
    )


_MODEL_SEARCH = [
    "testing/models/c2_model.pkl",
    "models/c2_model.pkl",
    Path(__file__).parent.parent / "models" / "c2_model.pkl",
    Path(__file__).parent.parent.parent /
    "testing" / "models" / "c2_model.pkl",
]

_FEATURES_SEARCH = [
    "testing/models/c2_features.pkl",
    "models/c2_features.pkl",
    Path(__file__).parent.parent / "models" / "c2_features.pkl",
    Path(__file__).parent.parent.parent /
    "testing" / "models" / "c2_features.pkl",
]


class C2LivePredictor:
    def __init__(
        self,
        model_path:    str | Path | None = None,
        features_path: str | Path | None = None,
    ) -> None:
        self.model_path = Path(
            model_path) if model_path else first_existing(_MODEL_SEARCH)
        self.features_path = Path(
            features_path) if features_path else first_existing(_FEATURES_SEARCH)

        self.model = joblib.load(self.model_path)
        self.features: list[str] = joblib.load(self.features_path)

    def predict_feature_frame(self, feature_frame: pd.DataFrame) -> pd.DataFrame:
        """
        Run the model on a pre-built feature DataFrame.

        Missing columns are filled with 0.  Inf / NaN values are sanitised.
        Returns a DataFrame with columns: prediction, confidence.
        """
        for feat in self.features:
            if feat not in feature_frame.columns:
                feature_frame[feat] = 0.0

        X = (
            feature_frame[self.features]
            .replace([float("inf"), float("-inf")], 0.0)
            .fillna(0.0)
        )

        predictions = self.model.predict(X)
        result = pd.DataFrame({"prediction": predictions})

        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X)
            classes = list(self.model.classes_)
            if 1 in classes:
                result["confidence"] = proba[:, classes.index(1)]
            else:
                result["confidence"] = proba.max(axis=1)
        else:
            result["confidence"] = predictions.astype(float)

        return result

    def predict_zeek_rows(self, zeek_rows: pd.DataFrame) -> pd.DataFrame:
        """
        Full pipeline: Zeek conn.log rows → feature adapter → prediction.

        Returns the original Zeek rows with prediction and confidence columns
        appended.
        """
        features = zeek_rows_to_model_features(zeek_rows, self.features)
        preds = self.predict_feature_frame(features)
        return pd.concat([zeek_rows.reset_index(drop=True), preds], axis=1)
