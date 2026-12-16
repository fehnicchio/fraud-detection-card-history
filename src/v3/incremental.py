"""
incremental.py — Features da v2 calculadas a partir de um ESTADO por cartão, sem reler o histórico.

O estado guarda só o necessário para reproduzir as features do lote (data_v2):
  - contagem, soma e soma dos quadrados do valor (log), maior valor já visto;
  - horário, valor e categoria das últimas transações (as 3 anteriores);
  - contagem por categoria e o conjunto de comerciantes já usados;
  - as transações dos últimos 7 dias (horário, valor, madrugada, categoria), para as janelas
    de 1h, 24h e 7 dias.
O tamanho do estado depende do número de categorias, comerciantes e transações recentes do
cartão, não do histórico inteiro. Calcular as features leva microssegundos a poucos milissegundos.

As fórmulas seguem as de data_v2.add_tx_features / add_history_features, inclusive a ordem
das operações de ponto flutuante, para a nota sair igual à do lote (conferido por
tests/test_v3_incremental.py e replay_v3.py).

Premissa: as transações de um cartão chegam em ordem de horário. Uma transação ATRASADA
(horário anterior ao da última processada) não cabe no estado; o serviço a pontua pelo
caminho completo e reconstrói o estado do cartão (ver app_v3.py).
"""

import copy
from datetime import datetime

import numpy as np
import pandas as pd

import common  # noqa: F401  (põe src/v2 no sys.path)
import data_v2

WINDOW_7D = data_v2.SECONDS["7d"]
EPOCH = datetime(1970, 1, 1)


def empty_state() -> dict:
    return {
        "n": 0,                 # transações anteriores
        # somas acumuladas de amount_log e amount_log² com a compensação de Kahan, como o
        # cumsum por grupo do pandas faz no lote (assim o resultado é idêntico, bit a bit)
        "sum_a": 0.0, "comp_a": 0.0,
        "sum_a2": 0.0, "comp_a2": 0.0,
        "max_a": None,          # maior amount_log já visto
        "t_last": None,         # segundos desde 1970 da última transação
        "prev_amt": [],         # amount_log das últimas 3 (mais recente primeiro)
        "prev_hour_sin": 0.0,
        "prev_hour_cos": 0.0,
        "prev_cat": None,
        "cat_counts": {},       # categoria → quantas vezes
        "merchants": [],        # comerciantes já usados (lista ordenada, vira set em memória)
        "recent": [],           # [t, amount, night, cat] dos últimos 7 dias, em ordem
    }


def _seconds(ts: datetime) -> int:
    return int((ts - EPOCH).total_seconds() // 1)


def _parse(ts) -> datetime:
    return ts if isinstance(ts, datetime) else datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")


def tx_features(tx: dict) -> dict:
    """Features da própria transação (as mesmas de add_tx_features + extras do Sparkov)."""
    t = _parse(tx["timestamp"])
    amount = np.array([max(float(tx["amount"]), 0.0)])
    hour = np.array([t.hour + t.minute / 60])
    dow = np.array([t.weekday()])
    dob = datetime.strptime(str(tx["dob"])[:10], "%Y-%m-%d")
    dist = data_v2._haversine_km(np.array([tx["card_lat"]]), np.array([tx["card_long"]]),
                                 np.array([tx["merchant_lat"]]), np.array([tx["merchant_long"]]))
    return {
        "amount_log": float(np.log1p(amount)[0]),
        "hour_sin": float(np.sin(2 * np.pi * hour / 24)[0]),
        "hour_cos": float(np.cos(2 * np.pi * hour / 24)[0]),
        "dow_sin": float(np.sin(2 * np.pi * dow / 7)[0]),
        "dow_cos": float(np.cos(2 * np.pi * dow / 7)[0]),
        "x_dist_km_log": float(np.log1p(dist)[0]),
        "x_age": (t - dob).days / 365.25,
        "x_city_pop_log": float(np.log1p(np.array([float(tx["city_pop"])]))[0]),
    }


def features(state: dict, tx: dict, maps: dict) -> dict:
    """Todas as features da transação `tx`, dado o estado do cartão ANTES dela."""
    f = tx_features(tx)
    t = _seconds(_parse(tx["timestamp"]))
    a = f["amount_log"]
    n = state["n"]
    cat, merchant = str(tx["category"]), str(tx["merchant"])

    f["n_prev"] = n
    f["n_prev_log"] = float(np.log1p(np.array([float(n)]))[0])
    dt = float(data_v2.FIRST_TX_GAP if state["t_last"] is None else t - state["t_last"])
    f["log_dt_prev"] = float(np.log1p(np.array([max(dt, 0.0)]))[0])

    recent = state["recent"]
    for name, w in data_v2.SECONDS.items():
        f[f"cnt_{name}"] = sum(1 for r in recent if r[0] >= t - w)

    # média e desvio do passado: (soma até a atual) − a, como no lote (cumsum − a)
    if n > 0:
        csum = _kahan(state["sum_a"], state["comp_a"], a)[0] - a
        csq = _kahan(state["sum_a2"], state["comp_a2"], a * a)[0] - a * a
        mean = csum / n
        f["amt_vs_past_diff"] = a - mean
        if n > 1:
            var = csq / n - mean * mean
            std = float(np.sqrt(np.clip(np.array([var]), 1e-6, None))[0])
            f["amt_vs_past_z"] = (a - mean) / std
        else:
            f["amt_vs_past_z"] = 0.0
        f["amt_vs_past_max"] = a - state["max_a"]
    else:
        f["amt_vs_past_diff"] = f["amt_vs_past_z"] = f["amt_vs_past_max"] = 0.0

    prev = state["prev_amt"]
    for k in (1, 2, 3):
        f[f"prev_amt_{k}"] = prev[k - 1] if len(prev) >= k else -1.0
    f["prev_hour_sin_1"] = state["prev_hour_sin"] if n else 0.0
    f["prev_hour_cos_1"] = state["prev_hour_cos"] if n else 0.0
    f["same_cat_as_prev"] = 1.0 if state["prev_cat"] == cat else 0.0

    in_1h = [r for r in recent if r[0] >= t - data_v2.SECONDS["1h"]]
    in_24h = [r for r in recent if r[0] >= t - data_v2.SECONDS["24h"]]
    f["amt_sum_1h_log"] = float(np.log1p(np.array([_sum(r[1] for r in in_1h)]))[0])
    f["amt_sum_24h_log"] = float(np.log1p(np.array([_sum(r[1] for r in in_24h)]))[0])
    f["night_cnt_24h"] = float(sum(r[2] for r in in_24h))
    f["same_cat_cnt_24h"] = sum(1 for r in in_24h if r[3] == cat)

    same_cat = state["cat_counts"].get(cat, 0)
    f["cat_new"] = 1.0 if same_cat == 0 else 0.0
    f["cat_freq_past"] = same_cat / n if n > 0 else 0.0
    f["merchant_new"] = 0.0 if merchant in _merchant_set(state) else 1.0
    f["cat_code"] = int(maps["cat"].get(cat, 0))
    return f


def update(state: dict, tx: dict, f: dict, inplace: bool = False) -> dict:
    """Novo estado do cartão depois de `tx` (f = features calculadas para ela)."""
    s = state if inplace else copy.deepcopy(state)
    t_dt = _parse(tx["timestamp"])
    t = _seconds(t_dt)
    a = f["amount_log"]
    cat, merchant = str(tx["category"]), str(tx["merchant"])
    s["n"] += 1
    s["sum_a"], s["comp_a"] = _kahan(s["sum_a"], s["comp_a"], a)
    s["sum_a2"], s["comp_a2"] = _kahan(s["sum_a2"], s["comp_a2"], a * a)
    s["max_a"] = a if s["max_a"] is None else max(s["max_a"], a)
    s["t_last"] = t
    s["prev_amt"] = ([a] + s["prev_amt"])[:3]
    s["prev_hour_sin"], s["prev_hour_cos"] = f["hour_sin"], f["hour_cos"]
    s["prev_cat"] = cat
    s["cat_counts"][cat] = s["cat_counts"].get(cat, 0) + 1
    merchants = _merchant_set(s)
    if merchant not in merchants:
        s["merchants"] = sorted(merchants | {merchant})
        s.pop("_merchant_set", None)
    night = 1.0 if (t_dt.hour >= 22 or t_dt.hour <= 3) else 0.0
    s["recent"] = [r for r in s["recent"] if r[0] >= t - WINDOW_7D] + [[t, float(tx["amount"]), night, cat]]
    return s


def state_from_history(history: pd.DataFrame) -> dict:
    """Estado a partir do histórico completo (carga inicial ou reconstrução)."""
    s = empty_state()
    for tx in history.to_dict("records"):
        update(s, tx, tx_features(tx), inplace=True)
    return s


def _kahan(accum: float, comp: float, value: float):
    """Um passo da soma compensada do pandas (groupby cumsum): devolve (nova soma, compensação)."""
    y = value - comp
    t = accum + y
    return t, (t - accum) - y


def _sum(values) -> float:
    total = 0.0
    for v in values:
        total += v
    return total


def _merchant_set(state: dict) -> set:
    # cache do set em memória (não vai para o JSON)
    if "_merchant_set" not in state:
        state["_merchant_set"] = set(state["merchants"])
    return state["_merchant_set"]


def to_json_state(state: dict) -> dict:
    return {k: v for k, v in state.items() if not k.startswith("_")}
