"""Preprocessing shared by the training artifacts and ETA inference.

The notebook stores feature data, but not the fitted scaler or encoder.  This
module reconstructs both from the processed training table so a new order is
transformed with the same feature names, order, and numeric scaling.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config.paths import DATA_DIR

NUMERIC_FEATURES = [
    "is_weekend",
    "customer_age",
    "restaurant_rating",
    "items_count",
    "distance_km",
    "delivery_partner_experience_months",
    "delivery_partner_rating",
    "restaurant_preparation_time_minutes",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "prep_to_distance_ratio",
    "partner_experience_years",
]

OUTLIER_COLUMNS = (
    "distance_km",
    "restaurant_preparation_time_minutes",
)

DROP_COLUMNS = {
    "order_id",
    "customer_id",
    "restaurant_id",
    "driver_id",
    "customer_rating",
    "estimated_delivery_time_minutes",
    "late_delivery",
    "subtotal",
    "tax_amount",
    "service_fee",
    "order_total",
    "discount_percent",
    "tip_amount",
    "payment_method",
    "delivery_area",
    "order_timestamp",
    "order_date",
    "order_status",
    "cancellation_reason",
    "actual_delivery_time_minutes",
}

CATEGORICAL_COLUMNS = [
    "city",
    "customer_type",
    "restaurant_type",
    "restaurant_primary_category",
    "weather",
    "traffic_level",
    "time_of_day_bucket",
]


def time_of_day_bucket(hour: int) -> str:
    """Return the bucket used by the preprocessing notebook."""
    if 6 <= hour < 11:
        return "Breakfast"
    if 11 <= hour < 15:
        return "Lunch_Rush"
    if 15 <= hour < 18:
        return "Afternoon"
    if 18 <= hour < 22:
        return "Dinner_Rush"
    return "Late_Night"


def cap_outliers_iqr(series: pd.Series, k: float = 1.5) -> pd.Series:
    """Cap a numeric series using the IQR rule."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return series.clip(lower=q1 - k * iqr, upper=q3 + k * iqr)


def _add_engineered_features(
    data: pd.DataFrame, outlier_reference: pd.DataFrame | None = None
) -> pd.DataFrame:
    result = data.copy()

    if "order_timestamp" in result:
        timestamp = pd.to_datetime(result["order_timestamp"], errors="coerce")
        if timestamp.isna().any():
            raise ValueError("order_timestamp contains invalid datetime values")
        result["order_hour"] = timestamp.dt.hour
        result["day_of_week"] = timestamp.dt.day_name()
        result["is_weekend"] = timestamp.dt.dayofweek.isin([5, 6]).astype(int)

    required = {
        "order_hour",
        "day_of_week",
        "distance_km",
        "restaurant_preparation_time_minutes",
        "delivery_partner_experience_months",
    }
    missing = sorted(required - set(result.columns))
    if missing:
        raise ValueError(f"Missing required input columns: {', '.join(missing)}")

    result["time_of_day_bucket"] = result["order_hour"].map(time_of_day_bucket)
    day_numbers = result["day_of_week"].map(
        {
            "Monday": 0,
            "Tuesday": 1,
            "Wednesday": 2,
            "Thursday": 3,
            "Friday": 4,
            "Saturday": 5,
            "Sunday": 6,
        }
    )
    if day_numbers.isna().any():
        raise ValueError("day_of_week contains an unknown weekday")

    result["hour_sin"] = np.sin(2 * np.pi * result["order_hour"] / 24)
    result["hour_cos"] = np.cos(2 * np.pi * result["order_hour"] / 24)
    result["day_sin"] = np.sin(2 * np.pi * day_numbers / 7)
    result["day_cos"] = np.cos(2 * np.pi * day_numbers / 7)
    result["prep_to_distance_ratio"] = (
        result["restaurant_preparation_time_minutes"] / result["distance_km"]
    )
    result["partner_experience_years"] = (
        result["delivery_partner_experience_months"] / 12
    )

    for column in OUTLIER_COLUMNS:
        reference = (
            outlier_reference[column]
            if outlier_reference is not None
            else result[column]
        )
        q1 = reference.quantile(0.25)
        q3 = reference.quantile(0.75)
        iqr = q3 - q1
        result[column] = result[column].clip(
            lower=q1 - 1.5 * iqr,
            upper=q3 + 1.5 * iqr,
        )
    return result


def _training_table(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or DATA_DIR / "processed" / "X_train.csv")


def preprocess_new_data(
    data: pd.DataFrame,
    *,
    feature_columns: Iterable[str] | None = None,
    scaler: StandardScaler | None = None,
    scale: bool = True,
) -> pd.DataFrame:
    """Transform raw order data into model-ready features.

    By default the feature schema and scaler are learned from the persisted
    training table.  Set ``scale=False`` for tree models trained on X_train.csv.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.empty:
        raise ValueError("data must contain at least one order")

    training = _training_table()
    columns = list(feature_columns or training.columns)
    result = _add_engineered_features(data, outlier_reference=training)
    result = result.drop(
        columns=[c for c in DROP_COLUMNS if c in result], errors="ignore"
    )
    result = result.drop(columns=["day_of_week", "order_hour"], errors="ignore")
    result = pd.get_dummies(
        result, columns=[c for c in CATEGORICAL_COLUMNS if c in result], drop_first=True
    )
    result = result.reindex(columns=columns, fill_value=0)

    if scale:
        if scaler is None:
            scaler = StandardScaler().fit(training[NUMERIC_FEATURES])
        result[NUMERIC_FEATURES] = scaler.transform(result[NUMERIC_FEATURES])
    return result
