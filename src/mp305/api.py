import logging
import os
import time

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("mp305-api")

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")

app = FastAPI(title="MP305 Power Loom Output API", version="1.0.0")


class PredictRequest(BaseModel):
    loom_age_yr: float = Field(..., le=55, description="Loom age in years (must be <= 55)")
    thread_count: float = Field(..., gt=0)
    power_cuts_min: float = Field(..., ge=0)
    weaver_exp_yr: float = Field(..., ge=0)
    humidity_pct: float = Field(..., ge=0, le=100)
    shift_hours: float = Field(..., ge=3, description="Shift duration in hours (must be >= 3)")
    fabric: str = Field(..., min_length=1)
    shed: str = Field(..., min_length=1)


class PredictResponse(BaseModel):
    prediction: float


def _load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


try:
    model = _load_model()
    logger.info("Loaded model from %s", MODEL_PATH)
except Exception as exc:
    logger.warning("Model not loaded at startup (%s): %s", MODEL_PATH, exc)
    model = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    global model
    start = time.perf_counter()
    if model is None:
        try:
            model = _load_model()
        except Exception as exc:
            logger.error("Failed to load model: %s", exc)
            raise HTTPException(status_code=500, detail="Model unavailable")

    row = pd.DataFrame(
        [
            {
                "loom_age_yr": payload.loom_age_yr,
                "thread_count": payload.thread_count,
                "power_cuts_min": payload.power_cuts_min,
                "weaver_exp_yr": payload.weaver_exp_yr,
                "humidity_pct": payload.humidity_pct,
                "shift_hours": payload.shift_hours,
                "fabric": payload.fabric.strip().lower(),
                "shed": payload.shed.strip(),
            }
        ]
    )
    try:
        pred = float(model.predict(row)[0])
    except Exception as exc:
        logger.exception("Prediction error: %s", exc)
        raise HTTPException(status_code=500, detail="Prediction failed")

    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info("Prediction completed in %.2f ms | shed=%s fabric=%s pred=%.4f", elapsed_ms, payload.shed, payload.fabric, pred)
    return PredictResponse(prediction=pred)
