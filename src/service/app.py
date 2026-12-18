"""
app.py — API da v1 (LEGADA): TFT Run 3 com o histórico do CANAL.

Mantida para reproduzir a v1. A API principal do projeto é a v3 (src/v3/app_v3.py), com
histórico por cartão, decisão por custo e motivos. A v1 mostrou que o histórico do canal
funcionava sobretudo como detector de fonte; veja a seção "Evolução" do README.

A partir da RAIZ do projeto:

    pip install fastapi uvicorn
    uvicorn app:app --app-dir src/service --port 8000

Documentação interativa (Swagger): http://localhost:8000/docs

Variável de ambiente opcional:
    TFT_SERVICE_DIR   pasta com os artefatos do serviço (default: results/run3/service)

Contrato (sem estado): quem chama envia o canal, as transações anteriores desse canal (do mais
antigo ao mais recente; mínimo de metade da janela do modelo, 24 com a janela padrão de 48) e a
transação atual. O histórico não precisa de rótulo de fraude. /health mostra min/max_history.
"""

import logging
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

# tft_predictor.py, tft_features.py e tft_losses.py ficam em src/models
_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
if str(_MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(_MODELS_DIR))

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from tft_predictor import PredictionInputError, TFTPredictor

logger = logging.getLogger("tft_service")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

SERVICE_DIR = Path(os.environ.get("TFT_SERVICE_DIR", "results/run3/service"))
MAX_HISTORY_PAYLOAD = 500  # limite de segurança do corpo; o modelo usa só as mais recentes


# ─────────────────────────────────────────────
# Esquemas
# ─────────────────────────────────────────────
class Transaction(BaseModel):
    amount: float = Field(ge=0, description="Valor da transação (mesma moeda/escala do canal)")
    hour: int = Field(ge=0, le=23, description="Hora do dia, 0 a 23")
    day_of_week: int = Field(ge=0, le=6, description="Dia da semana: 0 = segunda ... 6 = domingo")


class PredictRequest(BaseModel):
    channel: str = Field(description="credit_card, ecommerce ou pix")
    history: List[Transaction] = Field(
        max_length=MAX_HISTORY_PAYLOAD,
        description="Transações anteriores do MESMO canal, da mais antiga para a mais recente "
                    "(mínimo e máximo em /health; padrão: 24 e 48)",
    )
    current: Transaction = Field(description="Transação que será pontuada")


class PredictResponse(BaseModel):
    channel: str
    score: float = Field(description="Saída do modelo (sigmoide). Não é probabilidade calibrada.")
    threshold: float = Field(description="Limiar de alerta (max-F1 escolhido no conjunto de validação)")
    alert: bool = Field(description="True quando score >= threshold")
    history_used: int = Field(description="Quantas transações do histórico entraram na janela")
    model: str


def _dump(obj: BaseModel) -> dict:
    return obj.model_dump() if hasattr(obj, "model_dump") else obj.dict()


# ─────────────────────────────────────────────
# Aplicação
# ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Carregando artefatos de {SERVICE_DIR} ...")
    predictor = TFTPredictor(SERVICE_DIR)
    app.state.predictor = predictor
    # Uma única inferência por vez: o modelo é compartilhado entre as requisições.
    app.state.lock = threading.Lock()

    # Aquecimento: a primeira inferência é bem mais lenta que as seguintes.
    try:
        warm = {"amount": 50.0, "hour": 12, "day_of_week": 2}
        predictor.predict(predictor.channels[0], [warm] * predictor.min_history, warm)
        logger.info("Modelo carregado e aquecido.")
    except Exception as exc:  # o aquecimento não deve derrubar o serviço
        logger.warning(f"Aquecimento falhou: {exc}")
    yield


app = FastAPI(
    title="TFT Fraud Service (v1, legada — a API principal é a v3)",
    description="Detecção de fraude com Temporal Fusion Transformer (Run 3).",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(PredictionInputError)
async def input_error_handler(request: Request, exc: PredictionInputError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.get("/health")
def health(request: Request):
    p: TFTPredictor = request.app.state.predictor
    return {
        "status": "ok",
        "model": p.config.get("model", "TFT-v3"),
        "checkpoint": p.config.get("checkpoint"),
        "threshold": p.threshold,
        "channels": p.channels,
        "min_history": p.min_history,
        "max_history": p.max_history,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request):
    p: TFTPredictor = request.app.state.predictor
    with request.app.state.lock:
        return p.predict(
            body.channel,
            [_dump(t) for t in body.history],
            _dump(body.current),
        )
