"""FastAPI scoring service.

    GET  /health   liveness probe used by the Docker healthcheck
    GET  /model    which model version is currently loaded
    POST /predict  score a batch of transactions
    GET  /docs     Swagger UI

The model is pulled from the MLflow registry once at startup. If
API_SECRET_KEY is set, /predict requires a matching X-API-Key header.
"""

import json
import logging
import os
import secrets
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schemas import ModelInfo, PredictionResult, PredictRequest, PredictResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("MODEL_NAME", "fraud-detector-xgboost")
MODEL_STAGE = os.getenv("MODEL_STAGE", "Production")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
DEFAULT_THRESHOLD = float(os.getenv("PREDICTION_THRESHOLD", "0.5"))
API_SECRET_KEY = os.getenv("API_SECRET_KEY", "")
ALLOWED_ORIGINS = [o for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o]

PRED_LOG_PATH = Path(os.getenv("LOG_DIR", "logs")) / "predictions.jsonl"


@dataclass
class LoadedModel:
    """The model currently being served, if loading succeeded."""

    model: object | None = None
    version: str = "unknown"
    uri: str = ""

    @property
    def is_ready(self) -> bool:
        return self.model is not None


state = LoadedModel()


def _load_model() -> LoadedModel:
    """Fetch the model from MLflow, falling back to the latest version.

    The configured stage is tried first; on a fresh registry nothing has been
    promoted yet, so the newest version is used instead.
    """
    mlflow.set_tracking_uri(MLFLOW_URI)

    for version in (MODEL_STAGE, "latest"):
        uri = f"models:/{MODEL_NAME}/{version}"
        try:
            logger.info("Loading model from %s ...", uri)
            model = mlflow.sklearn.load_model(uri)
            logger.info("Model loaded: %s", uri)
            return LoadedModel(model=model, version=version, uri=uri)
        except Exception as exc:
            logger.warning("Could not load %s: %s", uri, exc)

    logger.error("No model could be loaded — /predict will return 503.")
    return LoadedModel()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global state
    state = _load_model()
    PRED_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not API_SECRET_KEY:
        logger.warning("API_SECRET_KEY is not set — /predict is open to anyone.")
    yield


app = FastAPI(
    title="Fraud Detection API",
    description="Scores credit card transactions with the current champion model.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Reject the request when API_SECRET_KEY is configured and does not match."""
    if not API_SECRET_KEY:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, API_SECRET_KEY):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header.")


@app.get("/health", tags=["ops"])
async def health() -> dict:
    return {
        "status": "ok" if state.is_ready else "degraded",
        "model_loaded": state.is_ready,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/model", response_model=ModelInfo, tags=["ops"])
async def model_info() -> ModelInfo:
    if not state.is_ready:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return ModelInfo(
        name=MODEL_NAME,
        version=state.version,
        uri=state.uri,
        threshold=DEFAULT_THRESHOLD,
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["prediction"],
    dependencies=[Depends(require_api_key)],
)
async def predict(payload: PredictRequest) -> PredictResponse:
    """Return a fraud probability and a decision for every submitted transaction."""
    if not state.is_ready:
        raise HTTPException(status_code=503, detail="Model not loaded, try again later.")

    threshold = payload.threshold if payload.threshold is not None else DEFAULT_THRESHOLD
    features = pd.DataFrame([t.model_dump() for t in payload.transactions])

    try:
        probabilities = state.model.predict_proba(features)[:, 1]
    except Exception as exc:
        logger.exception("Scoring failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    results = [
        PredictionResult(
            transaction_index=i,
            fraud_probability=round(float(p), 6),
            is_fraud=bool(p >= threshold),
            threshold_used=threshold,
        )
        for i, p in enumerate(probabilities)
    ]

    request_id = str(uuid.uuid4())
    n_fraud = sum(r.is_fraud for r in results)
    _log_prediction(request_id, threshold, results)
    logger.info(
        "request_id=%s n=%d flagged=%d max_score=%.4f",
        request_id,
        len(results),
        n_fraud,
        max(r.fraud_probability for r in results),
    )

    return PredictResponse(request_id=request_id, model_version=state.version, results=results)


def _log_prediction(request_id: str, threshold: float, results: list[PredictionResult]) -> None:
    """Append one line per request so scores can be reviewed for drift later.

    Logging must never take the endpoint down, so failures are only warned about.
    """
    entry = {
        "request_id": request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": state.version,
        "model_uri": state.uri,
        "n_transactions": len(results),
        "threshold": threshold,
        "n_fraud_detected": sum(r.is_fraud for r in results),
        "scores": [r.fraud_probability for r in results],
    }
    try:
        PRED_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(PRED_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError as exc:
        logger.warning("Could not write the prediction log: %s", exc)
