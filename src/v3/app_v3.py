"""
app_v3.py — API de detecção de fraude com histórico por cartão (v3).

Diferente da v1, quem chama envia UMA transação por vez; o serviço guarda o histórico de cada
cartão (SQLite), calcula as features, devolve a probabilidade calibrada, a decisão por custo
esperado e os motivos.

Dois caminhos para as features (FRAUD_V3_MODE):
  incremental (padrão)  usa o estado salvo do cartão (incremental.py): não relê o histórico,
                        o tempo não cresce com o número de transações do cartão
  completo              refaz as features sobre o histórico inteiro (o caminho da v3.0)
Uma transação ATRASADA (horário anterior ao da última do cartão) sempre vai pelo caminho
completo, e o estado do cartão é reconstruído em seguida.

Subir (a partir da RAIZ, depois do train_v3.py):
    uvicorn app_v3:app --app-dir src/v3 --port 8001

Endpoints:
    GET  /v3/health
    POST /v3/transactions              pontua e grava (use ?dry_run=true para só pontuar)
    POST /v3/transactions/{tx_id}/label   retorno do chargeback: {"is_fraud": true}
    GET  /v3/monitor?days=7            taxa de alerta, deriva das notas (PSI) e retornos recentes
    POST /v3/admin/reload              recarrega o modelo (depois de um retreino promovido)

Variáveis de ambiente: FRAUD_V3_ARTIFACTS (padrão results/v3/sparkov),
                       FRAUD_V3_DB (padrão results/v3/history.db),
                       FRAUD_V3_MODE (incremental | completo)
"""

import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import List

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

import common  # noqa: E402
import incremental  # noqa: E402
import lifecycle  # noqa: E402
from scorer import Scorer  # noqa: E402
from store import HistoryStore  # noqa: E402

STATE = {}
LOCK = threading.Lock()   # pontuar + gravar é atômico (duas transações do mesmo cartão em paralelo)


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["artifacts"] = Path(os.environ.get("FRAUD_V3_ARTIFACTS", common.ARTIFACTS))
    STATE["scorer"] = Scorer(STATE["artifacts"])
    STATE["store"] = HistoryStore(Path(os.environ.get("FRAUD_V3_DB", "results/v3/history.db")))
    STATE["mode"] = os.environ.get("FRAUD_V3_MODE", "incremental")
    if STATE["mode"] not in ("incremental", "completo"):
        raise ValueError(f"FRAUD_V3_MODE inválido: {STATE['mode']}")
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
    caminho: str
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
            "caminho_das_features": STATE["mode"],
            "historico": STATE["store"].stats()}


@app.post("/v3/transactions", response_model=Decision)
def score_transaction(tx: TransactionIn, dry_run: bool = Query(False, description="só pontua, não grava"),
                      motivos: str = Query("alerta", pattern="^(alerta|sempre)$",
                                           description="alerta: motivos só quando há alerta (mais rápido); "
                                                       "sempre: em toda transação")):
    t0 = time.perf_counter()
    rec = _as_record(tx)
    store, scorer = STATE["store"], STATE["scorer"]
    with LOCK:
        if store.exists(rec["tx_id"]):
            raise HTTPException(status_code=409, detail=f"tx_id já processado: {rec['tx_id']}")
        result, path, new_state = _score(rec, store, scorer, motivos)
        if not dry_run:
            if new_state is not None:
                store.insert_with_state(rec, new_state, score=result["probabilidade_fraude"],
                                        alert=result["alerta"])
            else:   # caminho completo: grava e reconstrói o estado com o histórico em ordem
                store.insert(rec, score=result["probabilidade_fraude"], alert=result["alerta"])
                if STATE["mode"] == "incremental":
                    store.put_state(rec["card_id"],
                                    incremental.state_from_history(store.history(rec["card_id"])))
                else:   # no modo completo o estado não é mantido: invalida para não ficar velho
                    store.delete_state(rec["card_id"])
    return Decision(tx_id=rec["tx_id"], gravada=not dry_run, caminho=path,
                    modelo=scorer.config["version"], tempo_ms=round((time.perf_counter() - t0) * 1000, 1),
                    **{k: v for k, v in result.items() if k in Decision.model_fields})


def _score(rec: dict, store: HistoryStore, scorer: Scorer, motivos: str = "alerta"):
    """(resultado, caminho usado, novo estado do cartão ou None se foi pelo caminho completo)."""
    if STATE["mode"] == "completo":
        return scorer.score(rec, store.history(rec["card_id"], rec["timestamp"]), motivos), "completo", None
    state = store.get_state(rec["card_id"])
    if state is None:
        hist = store.history(rec["card_id"])
        # cartão sem estado: novo (estado vazio) ou com histórico carregado em lote (reconstrói)
        state = incremental.state_from_history(hist) if len(hist) else incremental.empty_state()
    t = incremental._seconds(incremental._parse(rec["timestamp"]))
    if state["t_last"] is not None and t < state["t_last"]:
        result = scorer.score(rec, store.history(rec["card_id"], rec["timestamp"]), motivos)
        return result, "completo (transação atrasada)", None
    feats = incremental.features(state, rec, scorer.maps)
    return scorer.score_values(rec, feats, motivos), "incremental", incremental.update(state, rec, feats)


@app.post("/v3/transactions/{tx_id}/label")
def label_transaction(tx_id: str, label: Label):
    """Registra o retorno (chargeback confirmado ou transação contestada e legítima)."""
    if not STATE["store"].set_label(tx_id, label.is_fraud):
        raise HTTPException(status_code=404, detail=f"tx_id não encontrado: {tx_id}")
    return {"tx_id": tx_id, "is_fraud": label.is_fraud}


@app.post("/v3/admin/reload")
def reload_model():
    """Carrega de novo o modelo de FRAUD_V3_ARTIFACTS (por exemplo, depois do retrain_v3.py)."""
    new = Scorer(STATE["artifacts"])
    with LOCK:
        old = STATE["scorer"].config["version"]
        STATE["scorer"] = new
    return {"versao_anterior": old, "versao_atual": new.config["version"]}


@app.get("/v3/monitor")
def monitor(days: float = Query(7, gt=0, description="janela, em dias, até a transação mais recente")):
    """
    Saúde do modelo nos últimos `days` dias (relógio = transação mais recente do banco):
      - volume, taxa de alerta e probabilidade média;
      - PSI das notas contra a referência do modelo atual (< 0,1 estável; > 0,25 investigar);
      - retornos já recebidos: chargebacks e quantos deles o serviço tinha alertado.
    Os retornos chegam com semanas de atraso, então a janela recente quase sempre tem poucos.
    """
    store, cfg = STATE["store"], STATE["scorer"].config
    last = store.last_timestamp()
    if last is None:
        return {"status": "sem transações"}
    since = (datetime.strptime(last, "%Y-%m-%d %H:%M:%S") - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    tx = store.transactions(since=since)
    scored = tx[tx["score"].notna()]
    prob = scored["score"].to_numpy(dtype=float)
    ref = cfg.get("reference")
    value = lifecycle.psi(ref, prob) if ref and len(prob) else None
    fraud = tx["fraud_confirmed"] == 1
    alerted = tx["alert"] == 1
    status = ("sem referência" if value is None else
              "estável" if value < 0.1 else "mudança moderada" if value < 0.25 else "mudança grande: investigar")
    return {
        "janela": {"de": since, "ate": last, "dias": days},
        "modelo": cfg["version"],
        "transacoes": int(len(tx)),
        "pontuadas": int(len(scored)),
        "taxa_de_alerta": round(float(alerted[tx["score"].notna()].mean()), 5) if len(scored) else None,
        "taxa_de_alerta_referencia": (round(cfg["reference_alert_rate"], 5)
                                      if cfg.get("reference_alert_rate") is not None else None),
        "probabilidade_media": round(float(prob.mean()), 6) if len(prob) else None,
        "psi": None if value is None else round(value, 4),
        "deriva": status,
        "chargebacks_recebidos": int(fraud.sum()),
        "chargebacks_que_foram_alertados": int((fraud & alerted).sum()),
        "alertas": int(alerted.sum()),
    }
