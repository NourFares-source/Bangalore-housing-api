from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware

from app.logic import PricePredictor
from app.schemas import PredictionResponse, PropertyInput

logger = logging.getLogger("bangalore_housing_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _parse_origins(raw: str | None) -> list[str]:
    if not raw:
        return ["http://localhost:3000", "http://127.0.0.1:5500"]
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["*"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.getenv("MODEL_PATH", "artifacts/model_pipeline.joblib")
    schema_path = os.getenv("SCHEMA_PATH", "artifacts/feature_schema.json")
    model_name = os.getenv("MODEL_NAME", "bangalore-housing-linear")

    try:
        app.state.predictor = PricePredictor.from_paths(
            model_path=model_path,
            schema_path=schema_path,
            model_name=model_name,
        )
        app.state.ready = True
        logger.info("Loaded model '%s' from %s", model_name, model_path)
    except Exception as exc:
        app.state.predictor = None
        app.state.ready = False
        logger.exception("Failed to initialize predictor: %s", exc)

    yield

    app.state.predictor = None
    app.state.ready = False


app = FastAPI(
    title="Bangalore Property Price Prediction API",
    version="1.0.0",
    lifespan=lifespan,
)

allow_origins = _parse_origins(os.getenv("ALLOWED_ORIGINS"))
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health", status_code=status.HTTP_200_OK)
def health(request: Request) -> dict[str, object]:
    ready = bool(getattr(request.app.state, "ready", False))
    if not ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifact not loaded",
        )
    predictor: PricePredictor = request.app.state.predictor
    return {
        "status": "ok",
        "model_name": predictor.model_name,
        "sklearn_version": predictor.sklearn_version,
    }


@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
def predict(payload: PropertyInput, request: Request) -> PredictionResponse:
    if not getattr(request.app.state, "ready", False) or request.app.state.predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model predictor is not ready",
        )

    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()

    try:
        result = request.app.state.predictor.predict(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("[%s] Prediction failed: %s", request_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Inference error",
        ) from exc

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    logger.info(
        "[%s] location_known=%s latency_ms=%.2f price_lakhs=%.2f",
        request_id,
        result["location_was_known"],
        elapsed_ms,
        result["predicted_price_lakhs"],
    )

    return PredictionResponse(**result)