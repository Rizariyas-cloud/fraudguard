"""Phase 5: FastAPI service for batch fraud risk scoring.

    uvicorn src.api.main:app --reload

The model, scaler, threshold and SHAP explainer are loaded once at startup (lifespan handler).
"""

from __future__ import annotations

import io
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile

from src.api.schemas import BatchItem, BatchResponse, Health, ModelInfo, ScoreResponse, Transaction
from src.constants import BUNDLE_PATH, FEATURES, MAX_AMOUNT, MAX_BATCH_ROWS, TARGET
from src.data import transform, validate_schema
from src.explain import make_explainer, positive_shap, top_features


def decide(probability: float, threshold: float) -> str:
    """A probability exactly equal to the threshold is flagged."""
    return "flag_for_review" if probability >= threshold else "clear"


def load_state(app: FastAPI, bundle_path=BUNDLE_PATH) -> None:
    if not bundle_path.exists():
        raise RuntimeError(f"No trained model at {bundle_path}. Run `make train` first.")
    bundle = joblib.load(bundle_path)
    app.state.bundle = bundle
    app.state.explainer = make_explainer(bundle["model"], bundle.get("background"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_state(app)
    yield


app = FastAPI(
    title="FraudGuard 2.0 API",
    description="Batch fraud risk scoring with SHAP explanations. Decisions support analyst review; "
                "they do not block payments automatically.",
    version="2.0.0",
    lifespan=lifespan,
)


def _score(raw: pd.DataFrame):
    bundle = app.state.bundle
    scaled = transform(bundle["scaler"], raw)
    prob = bundle["model"].predict_proba(scaled)[:, 1]
    shap_vals = positive_shap(app.state.explainer, scaled)
    return prob, shap_vals


@app.get("/health", response_model=Health)
def health() -> Health:
    return Health(status="ok", model_loaded=hasattr(app.state, "bundle"))


@app.get("/model/info", response_model=ModelInfo)
def model_info() -> ModelInfo:
    b = app.state.bundle
    return ModelInfo(model_name=b["model_name"], model_version=b["model_version"], trained_at=b["trained_at"],
                     threshold=b["threshold"], uses_smote=b["uses_smote"], metrics=b["metrics"])


@app.post("/score", response_model=ScoreResponse)
def score(tx: Transaction) -> ScoreResponse:
    raw = pd.DataFrame([tx.model_dump()])[FEATURES]
    prob, shap_vals = _score(raw)
    t = app.state.bundle["threshold"]
    return ScoreResponse(probability=float(prob[0]), decision=decide(float(prob[0]), t), threshold=t,
                         top_features=top_features(shap_vals[0], raw.iloc[0]))


@app.post("/score/batch", response_model=BatchResponse)
async def score_batch(file: UploadFile = File(..., description="CSV with Time, V1-V28 and Amount")) -> BatchResponse:
    try:
        raw = pd.read_csv(io.BytesIO(await file.read()))
    except Exception as exc:  # noqa: BLE001 - any parse failure is a client error
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {exc}") from exc
    notes = []
    if TARGET in raw.columns:
        raw = raw.drop(columns=[TARGET])
        notes.append("The Class column was ignored: a scoring system does not know the outcome.")
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="CSV has no rows")
    if len(raw) > MAX_BATCH_ROWS:
        raise HTTPException(status_code=413, detail=f"At most {MAX_BATCH_ROWS} rows per batch")
    try:
        validate_schema(raw, require_target=False)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if (raw["Amount"] > MAX_AMOUNT).any():
        raise HTTPException(status_code=422, detail=f"Amount above {MAX_AMOUNT}")

    raw = raw[FEATURES].astype(float).reset_index(drop=True)
    prob, shap_vals = _score(raw)
    t = app.state.bundle["threshold"]
    order = np.argsort(-prob)
    items = [BatchItem(row_id=int(i), rank=r, amount=float(raw.at[i, "Amount"]), time=float(raw.at[i, "Time"]),
                       probability=float(prob[i]), decision=decide(float(prob[i]), t), threshold=t,
                       top_features=top_features(shap_vals[i], raw.iloc[i]))
             for r, i in enumerate(order, start=1)]
    flagged = prob >= t
    return BatchResponse(n_rows=len(raw), n_flagged=int(flagged.sum()), threshold=t,
                         total_value_flagged=float(raw.loc[flagged, "Amount"].sum()), notes=notes, results=items)
