"""Pydantic request and response models. A scoring request may not contain the Class label."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.constants import MAX_AMOUNT, MAX_TIME, V_FEATURES

_fields = {
    "Time": (float, Field(..., ge=0, le=MAX_TIME,
                          description="Seconds since the first transaction in the dataset (not clock time)")),
    **{v: (float, Field(..., description="Latent PCA component (anonymised)")) for v in V_FEATURES},
    "Amount": (float, Field(..., ge=0, le=MAX_AMOUNT, description="Transaction amount in EUR")),
}

Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
    **_fields,
)


class FeatureContribution(BaseModel):
    feature: str
    label: str
    value: float
    shap: float = Field(description="Signed SHAP value in log-odds; positive raises fraud risk")
    direction: str


class ScoreResponse(BaseModel):
    probability: float
    decision: str = Field(description="'flag_for_review' if probability >= threshold, else 'clear'")
    threshold: float
    top_features: list[FeatureContribution]


class BatchItem(ScoreResponse):
    row_id: int
    rank: int
    amount: float
    time: float


class BatchResponse(BaseModel):
    n_rows: int
    n_flagged: int
    threshold: float
    total_value_flagged: float
    notes: list[str]
    results: list[BatchItem]


class ModelInfo(BaseModel):
    model_name: str
    model_version: str
    trained_at: str
    threshold: float
    uses_smote: bool
    metrics: dict


class Health(BaseModel):
    status: str
    model_loaded: bool
