from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.logic import PricePredictor
from app.main import app

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_MODEL_PATH = REPO_ROOT / "artifacts" / "model_pipeline.joblib"
REAL_SCHEMA_PATH = REPO_ROOT / "artifacts" / "feature_schema.json"


def _build_synthetic_artifact(tmp_path: Path) -> tuple[Path, Path]:
    """Create a tiny fitted pipeline + schema for deterministic unit/failure tests."""
    cat_cols = ["area_type", "location"]
    num_cols = ["total_sqft", "bhk", "bath", "balcony"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
        ],
        remainder="drop",
    )

    pipeline = Pipeline([
        ("prep", preprocessor),
        ("model", DummyRegressor(strategy="constant", constant=85.5)),
    ])

    train_rows = [
        {"area_type": "Super built-up Area", "location": "Whitefield", "total_sqft": 1200.0, "bhk": 2, "bath": 2.0, "balcony": 1.0},
        {"area_type": "Built-up Area", "location": "Indiranagar", "total_sqft": 1800.0, "bhk": 3, "bath": 3.0, "balcony": 2.0},
    ]
    y_train = np.array([75.0, 140.0])

    import pandas as pd

    pipeline.fit(pd.DataFrame(train_rows), y_train)

    model_path = tmp_path / "model_pipeline.joblib"
    schema_path = tmp_path / "feature_schema.json"

    joblib.dump(pipeline, model_path)
    schema_path.write_text(
        json.dumps({
            "sklearn_version": "1.6.1",
            "joblib_version": "1.6.0",
            "target": "price",
            "numeric_features": num_cols,
            "categorical_features": cat_cols,
            "known_locations": ["Whitefield", "Indiranagar"],
            "known_area_types": ["Super built-up Area", "Built-up Area"],
        }),
        encoding="utf-8",
    )
    return model_path, schema_path


@pytest.mark.skipif(
    not (REAL_MODEL_PATH.exists() and REAL_SCHEMA_PATH.exists()),
    reason="Real Colab artifacts not present in artifacts/",
)
def test_health_and_predict_with_real_artifacts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_PATH", str(REAL_MODEL_PATH))
    monkeypatch.setenv("SCHEMA_PATH", str(REAL_SCHEMA_PATH))
    monkeypatch.setenv("MODEL_NAME", "bangalore-housing-linear")

    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        health_data = health_res.json()
        assert health_data["status"] == "ok"
        assert health_data["model_name"] == "bangalore-housing-linear"

        schema = json.loads(REAL_SCHEMA_PATH.read_text(encoding="utf-8"))
        known_location = (
            schema["known_locations"][0] if schema.get("known_locations") else "Whitefield"
        )
        known_area = (
            schema["known_area_types"][0]
            if schema.get("known_area_types")
            else "Super built-up Area"
        )

        payload = {
            "area_type": known_area,
            "location": known_location,
            "total_sqft": 1250.0,
            "bhk": 2,
            "bath": 2.0,
            "balcony": 1.0,
        }
        pred_res = client.post("/predict", json=payload)
        assert pred_res.status_code == 200
        body = pred_res.json()
        assert math.isfinite(body["predicted_price_lakhs"])
        assert body["predicted_price_lakhs"] >= 0.0
        assert body["location_was_known"] is True


def test_unknown_location_falls_back_to_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path, schema_path = _build_synthetic_artifact(tmp_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("SCHEMA_PATH", str(schema_path))

    with TestClient(app) as client:
        payload = {
            "area_type": "Super built-up Area",
            "location": "Mars Colony",
            "total_sqft": 1300.0,
            "bhk": 3,
            "bath": 2.0,
            "balcony": 1.0,
        }
        res = client.post("/predict", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert data["location_was_known"] is False
        assert data["location_used"] == "other"
        assert data["predicted_price_lakhs"] == 85.5


@pytest.mark.parametrize(
    "bad_payload",
    [
        # Missing required field
        {"area_type": "Super built-up Area", "location": "Whitefield", "total_sqft": 1200, "bhk": 2},
        # Invalid square footage
        {"area_type": "Super built-up Area", "location": "Whitefield", "total_sqft": 0, "bhk": 2, "bath": 2},
        # Blank location
        {"area_type": "Super built-up Area", "location": "   ", "total_sqft": 1200, "bhk": 2, "bath": 2},
        # BHK out of range
        {"area_type": "Super built-up Area", "location": "Whitefield", "total_sqft": 1200, "bhk": 0, "bath": 2},
    ],
)
def test_predict_validation_returns_422(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_payload: dict[str, object]
) -> None:
    model_path, schema_path = _build_synthetic_artifact(tmp_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("SCHEMA_PATH", str(schema_path))

    with TestClient(app) as client:
        res = client.post("/predict", json=bad_payload)
        assert res.status_code == 422


def test_missing_artifact_returns_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    monkeypatch.setenv("SCHEMA_PATH", str(tmp_path / "missing_schema.json"))

    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        res = client.post(
            "/predict",
            json={
                "area_type": "Super built-up Area",
                "location": "Whitefield",
                "total_sqft": 1200.0,
                "bhk": 2,
                "bath": 2.0,
                "balcony": 1.0,
            },
        )
        assert res.status_code == 503


def test_predictor_rejects_non_finite_output(tmp_path: Path) -> None:
    model_path, schema_path = _build_synthetic_artifact(tmp_path)
    predictor = PricePredictor.from_paths(model_path, schema_path)

    class NanPipeline:
        def predict(self, _frame):
            return np.array([float("nan")])

    predictor.pipeline = NanPipeline()

    from app.schemas import PropertyInput

    payload = PropertyInput(
        area_type="Super built-up Area",
        location="Whitefield",
        total_sqft=1200.0,
        bhk=2,
        bath=2.0,
        balcony=1.0,
    )
    with pytest.raises(ValueError, match="non-finite"):
        predictor.predict(payload)