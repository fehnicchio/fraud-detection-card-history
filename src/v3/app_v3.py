"""
app_v3.py — API de detecção de fraude com histórico por cartão (v3).

Diferente da v1, quem chama envia UMA transação por vez; o serviço guarda o histórico de cada
cartão (SQLite), calcula as features com o mesmo código do treino, devolve a probabilidade
calibrada, a decisão por custo esperado e os motivos.

Subir (a partir da RAIZ, depois do train_v3.py):
    uvicorn app_v3:app --app-dir src/v3 --port 8001

Endpoints:
    GET  /v3/health
    POST /v3/transactions              pontua e grava (use ?dry_run=true para só pontuar)
    POST /v3/transactions/{tx_id}/label   retorno do chargeback: {"is_fraud": true}

Variáveis de ambiente: FRAUD_V3_ARTIFACTS (padrão results/v3/sparkov),
                       FRAUD_V3_DB (padrão results/v3/history.db)
"""

import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import List

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

import common  # noqa: E402
from scorer import Scorer  # noqa: E402
from store import HistoryStore  # noqa: E402

STATE = {}
LOCK = threading.Lock()   # pontuar + gravar é atômico (duas transações do mesmo cartão em paralelo)


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["scorer"] = Scorer(Path(os.environ.get("FRAUD_V3_ARTIFACTS", common.ARTIFACTS)))
    STATE["store"] = HistoryStore(Path(os.environ.get("FRAUD_V3_DB", "results/v3/history.db")))
    yield
    STATE["store"].close()


app = FastAPI(title="Detecção de fraude v3 — histórico por cartão", version="3.0", lifespan=lifespan)


class TransactionIn(BaseModel):
    tx_id: str = Field(min_length=1, max_length=100)
    card_id: str = Field(min_length=1, max_length=100)
    timestamp: datetime = Field(description="horário local da transação")
    amount: float = Field(ge=0)
    merchant: str = Field(min_length=1)
    category: str = Field(min_length=1, description="ex.: grocery_pos, shopping_net, gas_transport")
    merchant_lat: float = Field(ge=-90, le=90)
    merchant_long: float = Field(ge=-180, le=180)
    card_lat: float = Field(ge=-90, le=90, description="localização cadastrada do cliente")
    card_long: float = Field(ge=-180, le=180)
    city_pop: int = Field(ge=0)
    dob: date = Field(description="data de nascimento do cliente")


class Reason(BaseModel):
    motivo: str
    descricao: str
    peso: float


class Decision(BaseModel):
    tx_id: str
    probabilidade_fraude: float
    limiar_para_este_valor: float
    alerta: bool
    perda_esperada_se_aprovar: float
    custo_esperado_se_alertar: float
    motivos: List[Reason]
    transacoes_anteriores: int
    gravada: bool
    modelo: str
    tempo_ms: float


class Label(BaseModel):
    is_fraud: bool


def _as_record(tx: TransactionIn) -> dict:
    rec = tx.model_dump()
    rec["timestamp"] = tx.timestamp.strftime("%Y-%m-%d %H:%M:%S")
    rec["dob"] = tx.dob.isoformat()
    return rec


@app.get("/v3/health")
def health():
    cfg = STATE["scorer"].config
    return {"status": "ok", "modelo": cfg["model"], "versao": cfg["version"],
            "custo_alerta_falso": cfg["fp_cost"], "treinado_ate": cfg["trained_until"],
            "historico": STATE["store"].stats()}


@app.post("/v3/transactions", response_model=Decision)
def score_transaction(tx: TransactionIn, dry_run: bool = Query(False, description="só pontua, não grava")):
    t0 = time.perf_counter()
    rec = _as_record(tx)
    store, scorer = STATE["store"], STATE["scorer"]
    with LOCK:
        if store.exists(rec["tx_id"]):
            raise HTTPException(status_code=409, detail=f"tx_id já processado: {rec['tx_id']}")
        result = scorer.score(rec, store.history(rec["card_id"], rec["timestamp"]))
        if not dry_run:
            store.insert(rec, score=result["probabilidade_fraude"], alert=result["alerta"])
    return Decision(tx_id=rec["tx_id"], gravada=not dry_run,
                    modelo=scorer.config["version"], tempo_ms=round((time.perf_counter() - t0) * 1000, 1),
                    **{k: v for k, v in result.items() if k in Decision.model_fields})


@app.post("/v3/transactions/{tx_id}/label")
def label_transaction(tx_id: str, label: Label):
    """Registra o retorno (chargeback confirmado ou transação contestada e legítima)."""
    if not STATE["store"].set_label(tx_id, label.is_fraud):
        raise HTTPException(status_code=404, detail=f"tx_id não encontrado: {tx_id}")
    return {"tx_id": tx_id, "is_fraud": label.is_fraud}
