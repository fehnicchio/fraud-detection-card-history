"""API: contrato de entrada e saída, com um predictor falso (não precisa de checkpoint)."""

import pytest
from fastapi.testclient import TestClient

import app as app_module
from tft_predictor import PredictionInputError, TFTPredictor


class FakePredictor:
    """Usa a validação real do TFTPredictor e devolve um score fixo."""

    channels = ["credit_card", "ecommerce", "pix"]
    min_history, max_history, threshold = 24, 48, 0.5
    config = {"model": "fake", "checkpoint": "fake.ckpt"}

    def __init__(self, service_dir):
        pass

    def predict(self, channel, history, current):
        if channel not in self.channels:
            raise PredictionInputError(f"channel inválido: '{channel}'")
        if len(history) < self.min_history:
            raise PredictionInputError("history curto")
        history = history[-self.max_history:]
        for i, tx in enumerate(history):
            TFTPredictor._check_transaction(tx, f"history[{i}]")
        TFTPredictor._check_transaction(current, "current")
        score = 0.9 if current["amount"] > 1000 else 0.1
        return {"channel": channel, "score": score, "logit": 0.0, "threshold": self.threshold,
                "alert": score >= self.threshold, "history_used": len(history), "model": "fake"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "TFTPredictor", FakePredictor)
    with TestClient(app_module.app) as c:
        yield c


TX = {"amount": 50.0, "hour": 12, "day_of_week": 2}


def body(**kw):
    b = {"channel": "pix", "history": [TX] * 30, "current": {"amount": 3500.0, "hour": 3, "day_of_week": 2}}
    b.update(kw)
    return b


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["min_history"] == 24


def test_predict_ok_e_sem_logit_na_resposta(client):
    r = client.post("/predict", json=body())
    assert r.status_code == 200
    data = r.json()
    assert data["alert"] is True and data["history_used"] == 30
    assert "logit" not in data


def test_historico_maior_usa_os_mais_recentes(client):
    assert client.post("/predict", json=body(history=[TX] * 100)).json()["history_used"] == 48


@pytest.mark.parametrize("bad", [
    {"history": [TX] * 10},                                         # histórico curto
    {"channel": "boleto"},                                          # canal desconhecido
    {"current": {"amount": 10, "hour": 24, "day_of_week": 0}},      # hora fora da faixa
    {"current": {"amount": -1, "hour": 1, "day_of_week": 0}},       # valor negativo
    {"history": [TX] * 501},                                        # corpo grande demais
])
def test_entradas_invalidas_dao_422(client, bad):
    assert client.post("/predict", json=body(**bad)).status_code == 422
