
"""Inference functions for the UCI Real Estate Valuation model."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "uci" / "random_forest_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "uci" / "metrics.json"

FEATURE_COLUMNS = [
    "transaction_date",
    "house_age",
    "distance_to_mrt",
    "convenience_stores",
    "latitude",
    "longitude",
    "transaction_year",
    "transaction_month",
    "house_age_squared",
    "distance_to_mrt_log",
]

# Load the UCI model independently of the original Pune model.
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"UCI model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)


def prepare_uci_features(data) -> pd.DataFrame:
    """Build the same ten features used during model training."""

    transaction_date = float(data.transaction_date)
    house_age = float(data.house_age)
    distance_to_mrt = float(data.distance_to_mrt)
    convenience_stores = int(data.convenience_stores)
    latitude = float(data.latitude)
    longitude = float(data.longitude)

    if not np.isfinite([
        transaction_date,
        house_age,
        distance_to_mrt,
        latitude,
        longitude,
    ]).all():
        raise ValueError("Input values must be finite numbers.")

    if house_age < 0:
        raise ValueError("House age cannot be negative.")

    if distance_to_mrt < 0:
        raise ValueError("Distance to MRT cannot be negative.")

    if convenience_stores < 0:
        raise ValueError("Convenience stores cannot be negative.")

    if not 0 <= latitude <= 90:
        raise ValueError("Latitude must be between 0 and 90.")

    if not 0 <= longitude <= 180:
        raise ValueError("Longitude must be between 0 and 180.")

    transaction_year = int(np.floor(transaction_date))
    fractional_year = transaction_date - transaction_year

    transaction_month = int(
        np.clip(np.floor(fractional_year * 12) + 1, 1, 12)
    )

    features = {
        "transaction_date": transaction_date,
        "house_age": house_age,
        "distance_to_mrt": distance_to_mrt,
        "convenience_stores": convenience_stores,
        "latitude": latitude,
        "longitude": longitude,
        "transaction_year": transaction_year,
        "transaction_month": transaction_month,
        "house_age_squared": house_age ** 2,
        "distance_to_mrt_log": np.log1p(distance_to_mrt),
    }

    return pd.DataFrame([features], columns=FEATURE_COLUMNS)


def predict_uci_price(data) -> dict:
    """Generate a prediction using the UCI Random Forest model."""

    features = prepare_uci_features(data)
    prediction = float(model.predict(features)[0])

    return {
        "predicted_price": round(prediction, 2),
        "unit": "historical price per unit area",
        "features_used": len(FEATURE_COLUMNS),
    }


def get_uci_model_info() -> dict:
    """Return information about the UCI model and its evaluation."""

    import json

    metrics = {}

    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            metrics = json.load(file)

    return {
        "model_type": type(model).__name__,
        "dataset": metrics.get("dataset", "UCI Real Estate Valuation"),
        "features": FEATURE_COLUMNS,
        "training_samples": metrics.get("training_samples"),
        "testing_samples": metrics.get("testing_samples"),
        "mae": metrics.get("mae"),
        "rmse": metrics.get("rmse"),
        "r2": metrics.get("r2"),
    }
