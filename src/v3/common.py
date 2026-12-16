"""
common.py — Peças da v3 usadas no treino e no serviço (uma implementação só para os dois).

  - calibração isotônica salva como pontos e aplicada com np.interp;
  - regra de decisão por custo esperado;
  - texto dos motivos de cada alerta.
"""

import sys
from pathlib import Path

import numpy as np

V2_DIR = Path(__file__).resolve().parents[1] / "v2"
if str(V2_DIR) not in sys.path:
    sys.path.insert(0, str(V2_DIR))

ARTIFACTS = Path("results/v3/sparkov")
MODEL_FILE = "model.json"
CONFIG_FILE = "service_config.json"


# ─────────────────────────────────────────────
# Calibração e decisão
# ─────────────────────────────────────────────
def calibrate(raw_score, cal_x, cal_y):
    """Score do XGBoost → probabilidade de fraude (curva isotônica ajustada na validação)."""
    return np.interp(raw_score, cal_x, cal_y)


def alert_threshold(amount, fp_cost: float):
    """
    Probabilidade mínima para alertar uma transação de valor `amount`.

    Aprovar uma fraude custa o valor dela; alertar uma transação legítima custa `fp_cost`
    (atrito com o cliente, atendimento, venda perdida). Alertar compensa quando
        p · valor  ≥  (1 − p) · fp_cost   ⇔   p ≥ fp_cost / (valor + fp_cost)
    Transações caras pedem menos certeza para alertar; baratas pedem mais.
    """
    amount = np.maximum(np.asarray(amount, dtype=float), 0.0)
    return fp_cost / (amount + fp_cost)


def decide(prob, amount, fp_cost: float):
    return np.asarray(prob) >= alert_threshold(amount, fp_cost)


def policy_cost(y, alert, amount, fp_cost: float) -> dict:
    """Custo de uma política: fraudes aprovadas (valor) + alertas em transações legítimas."""
    y, alert, amount = (np.asarray(v) for v in (y, alert, amount))
    missed = (y == 1) & ~alert
    caught = (y == 1) & alert
    false_alerts = (y == 0) & alert
    fraud_value = float(amount[y == 1].sum())
    cost = float(amount[missed].sum() + fp_cost * false_alerts.sum())
    return {
        "custo_total": round(cost, 2),
        "fraudes_pegas": int(caught.sum()),
        "fraudes_total": int((y == 1).sum()),
        "valor_fraudado_pego": round(float(amount[caught].sum()), 2),
        "valor_fraudado_total": round(fraud_value, 2),
        "fracao_do_valor_pego": round(float(amount[caught].sum() / fraud_value), 4) if fraud_value else None,
        "alertas": int(alert.sum()),
        "alertas_falsos": int(false_alerts.sum()),
        "taxa_de_alerta_em_legitimas": round(float(false_alerts.sum() / max((y == 0).sum(), 1)), 5),
    }


# ─────────────────────────────────────────────
# Motivos (contribuições do XGBoost agrupadas em temas legíveis)
# ─────────────────────────────────────────────
# feature → tema. Features do mesmo tema somam a contribuição (ex.: seno e cosseno da hora).
THEMES = {
    "amount_log": "valor",
    "hour_sin": "horario", "hour_cos": "horario",
    "dow_sin": "dia_semana", "dow_cos": "dia_semana",
    "cat_code": "categoria", "cat_new": "categoria_nova", "cat_freq_past": "categoria_nova",
    "same_cat_as_prev": "mesma_categoria", "same_cat_cnt_24h": "mesma_categoria",
    "merchant_new": "comerciante_novo",
    "x_dist_km_log": "distancia", "x_age": "idade", "x_city_pop_log": "cidade",
    "n_prev_log": "historico_curto",
    "log_dt_prev": "intervalo", "cnt_1h": "frequencia", "cnt_24h": "frequencia", "cnt_7d": "frequencia",
    "amt_vs_past_z": "valor_vs_padrao", "amt_vs_past_diff": "valor_vs_padrao",
    "amt_vs_past_max": "valor_vs_maximo",
    "prev_amt_1": "anteriores", "prev_amt_2": "anteriores", "prev_amt_3": "anteriores",
    "prev_hour_sin_1": "anteriores", "prev_hour_cos_1": "anteriores",
    "amt_sum_1h_log": "gasto_recente", "amt_sum_24h_log": "gasto_recente",
    "night_cnt_24h": "noite_recente",
}


def theme_message(theme: str, f: dict) -> str:
    """Texto do motivo a partir das features da transação (f: nome → valor)."""
    e = np.expm1
    minutes = int(round(np.degrees(np.arctan2(f.get("hour_sin", 0), f.get("hour_cos", 1))) * 4)) % 1440
    msgs = {
        "valor": lambda: f"valor de {e(f['amount_log']):,.2f}",
        "horario": lambda: f"horário {minutes // 60:02d}h{minutes % 60:02d}",
        "dia_semana": lambda: "dia da semana",
        "categoria": lambda: f"categoria {f.get('_cat', '?')}",
        "categoria_nova": lambda: ("primeira compra do cartão nesta categoria" if f.get("cat_new") == 1
                                   else f"categoria representa {f.get('cat_freq_past', 0):.0%} das compras anteriores"),
        "mesma_categoria": lambda: f"{int(f.get('same_cat_cnt_24h', 0))} compras na mesma categoria nas últimas 24h",
        "comerciante_novo": lambda: ("comerciante nunca usado por este cartão" if f.get("merchant_new") == 1
                                     else "comerciante já usado por este cartão"),
        "distancia": lambda: f"{e(f['x_dist_km_log']):,.0f} km entre o cliente e o comerciante",
        "idade": lambda: f"cliente com {f.get('x_age', 0):.0f} anos",
        "cidade": lambda: f"cidade com {e(f['x_city_pop_log']):,.0f} habitantes",
        "historico_curto": lambda: f"{int(round(e(f['n_prev_log'])))} transações anteriores do cartão",
        "intervalo": lambda: _interval_text(e(f["log_dt_prev"])),
        "frequencia": lambda: (f"{int(f.get('cnt_1h', 0))} transações na última hora, "
                               f"{int(f.get('cnt_24h', 0))} nas últimas 24h"),
        "valor_vs_padrao": lambda: _vs_pattern_text(f),
        "valor_vs_maximo": lambda: (f"{e(f['amount_log']) / max(e(f['amount_log'] - f['amt_vs_past_max']), 0.01):.1f}x "
                                    "o maior valor já gasto pelo cartão" if f.get("amt_vs_past_max", 0) > 0
                                    else "abaixo do maior valor já gasto pelo cartão"),
        "anteriores": lambda: "últimas compras: " + ", ".join(
            f"{e(f[k]):,.2f}" for k in ("prev_amt_1", "prev_amt_2", "prev_amt_3") if f.get(k, -1) >= 0),
        "gasto_recente": lambda: (f"{e(f['amt_sum_1h_log']):,.2f} gastos na última hora, "
                                  f"{e(f['amt_sum_24h_log']):,.2f} nas últimas 24h"),
        "noite_recente": lambda: f"{int(f.get('night_cnt_24h', 0))} compras de madrugada nas últimas 24h",
    }
    try:
        return msgs[theme]()
    except (KeyError, ValueError, OverflowError):
        return theme


def _interval_text(seconds: float) -> str:
    if seconds >= 300 * 86_400:
        return "primeira transação do cartão"
    if seconds < 3600:
        return f"{seconds / 60:.0f} min desde a transação anterior"
    if seconds < 86_400:
        return f"{seconds / 3600:.1f} h desde a transação anterior"
    return f"{seconds / 86_400:.1f} dias desde a transação anterior"


def _vs_pattern_text(f: dict) -> str:
    if f.get("n_prev_log", 0) == 0:
        return "sem histórico para comparar o valor"
    atual = np.expm1(f["amount_log"])
    tipico = np.expm1(f["amount_log"] - f.get("amt_vs_past_diff", 0.0))   # média geométrica aprox.
    return f"valor {atual:,.2f} contra um valor típico de {tipico:,.2f} neste cartão ({atual / max(tipico, 0.01):.1f}x)"


def reasons(contribs: np.ndarray, names: list, values: dict, top: int = 3) -> list:
    """Os `top` temas que mais EMPURRARAM a nota para fraude (contribuição positiva)."""
    by_theme = {}
    for name, c in zip(names, contribs):
        t = THEMES.get(name, name)
        by_theme[t] = by_theme.get(t, 0.0) + float(c)
    ranked = sorted(((t, c) for t, c in by_theme.items() if c > 0), key=lambda tc: -tc[1])[:top]
    return [{"motivo": t, "descricao": theme_message(t, values), "peso": round(c, 3)} for t, c in ranked]
