"""Prediction helpers for the saved ETA XGBoost model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from config.paths import PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_eta.json"


def load_model(model_path: str | Path = MODEL_PATH) -> XGBRegressor:
    """Load the trained ETA model from disk."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    model = XGBRegressor()
    model.load_model(path)
    return model


def _validate_features(data: pd.DataFrame, model: XGBRegressor) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("preprocessed_data must be a pandas DataFrame")
    if data.empty:
        raise ValueError("preprocessed_data must contain at least one row")

    expected = model.get_booster().feature_names
    if expected is None:
        raise ValueError("The saved model does not contain feature names")

    missing = [column for column in expected if column not in data.columns]
    if missing:
        raise ValueError(f"Missing model features: {', '.join(missing)}")
    return data.loc[:, expected]


def predict_eta(
    preprocessed_data: pd.DataFrame,
    *,
    model: XGBRegressor | None = None,
    model_path: str | Path = MODEL_PATH,
) -> np.ndarray:
    """Return predicted delivery time in minutes for preprocessed rows."""
    loaded_model = model if model is not None else load_model(model_path)
    features = _validate_features(preprocessed_data, loaded_model)
    return np.asarray(loaded_model.predict(features), dtype=float)


def predict_one(
    preprocessed_data: pd.DataFrame,
    *,
    model: XGBRegressor | None = None,
    model_path: str | Path = MODEL_PATH,
) -> float:
    """Return one ETA prediction for a single preprocessed row."""
    predictions = predict_eta(
        preprocessed_data,
        model=model,
        model_path=model_path,
    )
    if len(predictions) != 1:
        raise ValueError("predict_one requires exactly one preprocessed row")
    return float(predictions[0])


predict = predict_eta
