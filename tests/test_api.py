"""API tests with FastAPI's TestClient (runs the startup lifespan, so the model is really loaded)."""

import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import constants as C
from src.constants import FEATURES


@pytest.fixture(scope="module")
def client(trained):
    from src.api.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def tx(synthetic_df):
    return {k: float(v) for k, v in synthetic_df.iloc[0][FEATURES].items()}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client, trained):
    body = client.get("/model/info").json()
    assert body["threshold"] == pytest.approx(trained["threshold"]["value"])
    assert body["metrics"]["test_pr_auc"] == pytest.approx(trained["test"]["pr_auc"])


def test_score_happy_path(client, tx):
    r = client.post("/score", json=tx)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["decision"] in {"flag_for_review", "clear"}
    assert len(body["top_features"]) == 3
    assert all("latent PCA" in f["label"] for f in body["top_features"] if f["feature"].startswith("V"))


def test_malformed_payload(client):
    r = client.post("/score", content=b"this is not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_missing_field(client, tx):
    bad = {k: v for k, v in tx.items() if k != "V14"}
    assert client.post("/score", json=bad).status_code == 422


@pytest.mark.parametrize("amount", [-1.0, C.MAX_AMOUNT + 1])
def test_out_of_range_amount(client, tx, amount):
    assert client.post("/score", json={**tx, "Amount": amount}).status_code == 422


def test_label_is_rejected_in_single_score(client, tx):
    assert client.post("/score", json={**tx, "Class": 1}).status_code == 422


def test_boundary_probability():
    from src.api.main import decide
    assert decide(0.30, 0.30) == "flag_for_review"
    assert decide(0.2999999, 0.30) == "clear"
    assert decide(1.0, 0.30) == "flag_for_review"
    assert decide(0.0, 0.30) == "clear"


def test_batch_ranks_and_ignores_labels(client, synthetic_df):
    csv = synthetic_df.head(200).to_csv(index=False).encode()     # includes Class on purpose
    r = client.post("/score/batch", files={"file": ("batch.csv", io.BytesIO(csv), "text/csv")})
    assert r.status_code == 200
    body = r.json()
    probs = [item["probability"] for item in body["results"]]
    assert probs == sorted(probs, reverse=True)
    assert body["n_rows"] == 200 and any("Class" in n for n in body["notes"])


def test_batch_missing_column(client, synthetic_df):
    csv = synthetic_df.head(5).drop(columns=["V3"]).to_csv(index=False).encode()
    r = client.post("/score/batch", files={"file": ("b.csv", io.BytesIO(csv), "text/csv")})
    assert r.status_code == 422


def test_batch_empty(client):
    csv = pd.DataFrame(columns=FEATURES).to_csv(index=False).encode()
    r = client.post("/score/batch", files={"file": ("b.csv", io.BytesIO(csv), "text/csv")})
    assert r.status_code == 400
