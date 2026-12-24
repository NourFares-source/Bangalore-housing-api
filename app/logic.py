from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.schemas import PropertyInput


@dataclass
class PricePredictor:
    pipeline: Any
    known_locations: set[str]
    known_area_types: set[str]
    numeric_features: list[str]
    categorical_features: list[str]
    model_name: str
    sklearn_version: str | None

    @classmethod
    def from_paths(
        cls,
        model_path: str | Path,
        schema_path: str | Path,
        model_name: str = "bangalore-housing-linear",
    ) -> "PricePredictor":
        model_file = Path(model_path)
        schema_file = Path(schema_path)

        if not model_file.exists():
            raise FileNotFoundError(f"Model artifact not found: {model_file}")
        if not schema_file.exists():
            raise FileNotFoundError(f"Feature schema not found: {schema_file}")

        pipeline = joblib.load(model_file)
        schema = json.loads(schema_file.read_text(encoding="utf-8"))

        known_locations = set(schema.get("known_locations", []))
        known_area_types = set(schema.get("known_area_types", []))
        numeric_features = schema.get(
            "numeric_features", ["total_sqft", "bhk", "bath", "balcony"]
        )
        categorical_features = schema.get(
            "categorical_features", ["area_type", "location"]
        )

        return cls(
            pipeline=pipeline,
            known_locations=known_locations,
            known_area_types=known_area_types,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            model_name=model_name,
            sklearn_version=schema.get("sklearn_version"),
        )

    def predict(self, payload: PropertyInput) -> dict[str, Any]:
        location_was_known = payload.location in self.known_locations
        location_used = payload.location if location_was_known else "other"

        area_type_used = (
            payload.area_type
            if not self.known_area_types or payload.area_type in self.known_area_types
            else payload.area_type
        )

        row = {
            "area_type": area_type_used,
            "location": location_used,
            "total_sqft": float(payload.total_sqft),
            "bhk": int(payload.bhk),
            "bath": float(payload.bath),
            "balcony": float(payload.balcony),
        }

        ordered_cols = list(dict.fromkeys(self.categorical_features + self.numeric_features))
        frame = pd.DataFrame([row])[ordered_cols]

        raw_pred = float(self.pipeline.predict(frame)[0])
        if not math.isfinite(raw_pred):
            raise ValueError("Model returned a non-finite prediction")

        # Linear regression on housing prices can occasionally dip below 0 for extreme inputs
        clamped_price = max(0.0, round(raw_pred, 2))

        return {
            "predicted_price_lakhs": clamped_price,
            "location_used": location_used,
            "location_was_known": location_was_known,
            "model_name": self.model_name,
            "sklearn_version": self.sklearn_version,
        }