"""
demo_v3.py — Demonstração do serviço v3 em um minuto.

Um cartão novo faz compras comuns durante alguns dias (mercado, posto, restaurante) e, numa
madrugada, aparece uma rajada de compras online caras em poucos minutos, o padrão típico das
fraudes do Sparkov. Para cada transação, a demo mostra a probabilidade, a decisão por custo e,
quando há alerta, os motivos.

Por padrão roda tudo dentro do processo, com um banco temporário (não precisa subir a API nem
mexer no seu histórico). Com --url, manda as transações para uma API que já está rodando.

Uso (a partir da RAIZ, depois do train_v3.py):
    python src/v3/demo_v3.py
    python src/v3/demo_v3.py --url http://localhost:8001      # API já rodando (uvicorn ...)
"""

import argparse
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
import uuid
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

CARD = {"card_lat": -22.90, "card_long": -47.06, "city_pop": 1_200_000, "dob": "1988-04-12"}

# (horário, valor, categoria, comerciante, distância aproximada do comerciante em graus)
NORMAL = [
    ("2020-12-01 08:10:00", 42.30, "grocery_pos", "fraud_Mercado Bom Preco", 0.02),
    ("2020-12-01 18:45:00", 120.00, "gas_transport", "fraud_Posto Central", 0.03),
    ("2020-12-02 12:30:00", 35.90, "food_dining", "fraud_Restaurante Sabor", 0.02),
    ("2020-12-03 09:05:00", 58.10, "grocery_pos", "fraud_Mercado Bom Preco", 0.02),
    ("2020-12-04 19:20:00", 23.50, "food_dining", "fraud_Lanchonete da Praca", 0.01),
    ("2020-12-05 10:15:00", 210.00, "home", "fraud_Casa e Construcao", 0.05),
    ("2020-12-06 17:40:00", 95.00, "gas_transport", "fraud_Posto Central", 0.03),
]
BURST = [
    ("2020-12-07 23:41:00", 948.20, "shopping_net", "fraud_Loja Virtual X", 0.9),
    ("2020-12-07 23:52:00", 1012.75, "shopping_net", "fraud_Eletronicos Online", 1.1),
    ("2020-12-08 00:06:00", 876.40, "misc_net", "fraud_Gift Cards Brasil", 0.8),
    ("2020-12-08 00:19:00", 1135.00, "shopping_net", "fraud_Loja Virtual X", 0.9),
]


def transactions(card_id: str):
    for i, (ts, amount, cat, merchant, d) in enumerate(NORMAL + BURST):
        yield i >= len(NORMAL), {
            "tx_id": f"{card_id}-{i}", "card_id": card_id, "timestamp": ts.replace(" ", "T"),
            "amount": amount, "category": cat, "merchant": merchant,
            "merchant_lat": CARD["card_lat"] + d, "merchant_long": CARD["card_long"] + d / 2, **CARD,
        }


def show(burst: bool, tx: dict, r: dict, first_burst: bool):
    if first_burst:
        print("\n  --- madrugada: rajada de compras online ---")
    mark = "ALERTA " if r["alerta"] else "aprova "
    print(f"  {tx['timestamp'][5:16].replace('T', ' ')}  {tx['category']:<14}{tx['amount']:>9,.2f}  "
          f"p={r['probabilidade_fraude']:.4f}  limiar={r['limiar_para_este_valor']:.4f}  {mark} "
          f"({r['tempo_ms']:.0f} ms, {r['caminho']})")
    for m in r["motivos"]:
        print(f"           ↳ {m['descricao']}")


def run_in_process(card_id: str):
    from fastapi.testclient import TestClient
    tmp = tempfile.mkdtemp()
    os.environ["FRAUD_V3_DB"] = str(Path(tmp) / "demo.db")
    os.environ.setdefault("FRAUD_V3_MODE", "incremental")
    import app_v3
    with TestClient(app_v3.app) as c:
        print(f"Modelo: {c.get('/v3/health').json()['versao']}  |  banco temporário: {os.environ['FRAUD_V3_DB']}")
        yield lambda tx: c.post("/v3/transactions", json=tx).json()


def run_http(url: str):
    def post(tx):
        req = urllib.request.Request(f"{url}/v3/transactions", data=json.dumps(tx).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    try:
        with urllib.request.urlopen(f"{url}/v3/health", timeout=10) as resp:
            print(f"Modelo: {json.loads(resp.read())['versao']}  |  API: {url}")
    except urllib.error.URLError as e:
        raise SystemExit(f"Não consegui falar com {url}: {e.reason}\n"
                         "Suba a API: uvicorn app_v3:app --app-dir src/v3 --port 8001")
    yield post


def main(argv=None):
    ap = argparse.ArgumentParser(description="Demonstração do serviço v3")
    ap.add_argument("--url", default=None, help="URL de uma API v3 rodando (padrão: roda no processo)")
    a = ap.parse_args(argv)

    card_id = f"demo-{uuid.uuid4().hex[:8]}"       # cartão novo a cada execução
    print(f"\nCartão {card_id}: uma semana de compras comuns e, depois, uma rajada de madrugada.\n")
    session = run_http(a.url) if a.url else run_in_process(card_id)
    post = next(session)
    results, first_burst = [], True
    for burst, tx in transactions(card_id):
        r = post(tx)
        show(burst, tx, r, burst and first_burst)
        first_burst = first_burst and not burst
        results.append((burst, r))
    session.close()

    normal_alerts = sum(r["alerta"] for b, r in results if not b)
    burst_alerts = sum(r["alerta"] for b, r in results if b)
    print(f"\nResumo: {normal_alerts} alerta(s) nas {len(NORMAL)} compras comuns | "
          f"{burst_alerts} alerta(s) nas {len(BURST)} compras da rajada.")
    print("A decisão compara a perda esperada (probabilidade × valor) com o custo de um alerta "
          "falso; por isso compras caras são alertadas com probabilidades menores.")
    return results


if __name__ == "__main__":
    main()
