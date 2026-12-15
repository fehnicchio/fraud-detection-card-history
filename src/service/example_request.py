"""
example_request.py — Chama o serviço com uma janela real do conjunto de teste.

Com o servidor rodando em outro terminal (uvicorn app:app --app-dir src/service --port 8000),
rode a partir da RAIZ do projeto:

    python src/service/example_request.py                       # linha 100 do canal credit_card
    python src/service/example_request.py --channel pix --k 200
    python src/service/example_request.py --channel ecommerce --fraud   # primeira fraude real do canal

"""

import argparse
import csv
import json
import urllib.error
import urllib.request
from pathlib import Path

HISTORY = 48  # padrão; o valor real vem do /health


def load_channel_rows(csv_path: Path, channel: str) -> list:
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["channel"] == channel]
    rows.sort(key=lambda r: float(r["timestamp"]))
    return rows


def to_tx(row: dict) -> dict:
    return {
        "amount": float(row["amount"]),
        "hour": int(float(row["hour"])),
        "day_of_week": int(float(row["day_of_week"])),
    }


def main():
    parser = argparse.ArgumentParser(description="Exemplo de chamada ao /predict")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--csv", default="data/processed/unified/test_unified.csv")
    parser.add_argument("--channel", default="credit_card")
    parser.add_argument("--k", type=int, default=100,
                        help="posição da transação atual dentro do canal (precisa ser >= histórico)")
    parser.add_argument("--fraud", action="store_true",
                        help="usa a primeira fraude real do canal (com histórico completo)")
    args = parser.parse_args()

    global HISTORY
    try:
        with urllib.request.urlopen(f"{args.url}/health", timeout=10) as resp:
            HISTORY = int(json.loads(resp.read()).get("max_history", HISTORY))
    except urllib.error.URLError as e:
        raise SystemExit(f"Não consegui falar com {args.url}: {e.reason}\n"
                         "O servidor está rodando? (uvicorn app:app --app-dir src/service --port 8000)")

    rows = load_channel_rows(Path(args.csv), args.channel)
    if len(rows) <= HISTORY:
        raise SystemExit(f"Canal '{args.channel}' tem só {len(rows)} linhas em {args.csv}.")

    k = args.k
    if args.fraud:
        k = next((i for i in range(HISTORY, len(rows)) if int(float(rows[i]["is_fraud"])) == 1), None)
        if k is None:
            raise SystemExit(f"Nenhuma fraude encontrada a partir da posição {HISTORY} neste canal.")
    if not HISTORY <= k < len(rows):
        raise SystemExit(f"--k deve estar entre {HISTORY} e {len(rows) - 1}.")

    payload = {
        "channel": args.channel,
        "history": [to_tx(r) for r in rows[k - HISTORY:k]],
        "current": to_tx(rows[k]),
    }
    real_label = int(float(rows[k]["is_fraud"]))

    print(f"Canal: {args.channel} | posição {k} | transação atual: {payload['current']}")
    print(f"Rótulo real da transação (só para conferir): {'FRAUDE' if real_label else 'normal'}")

    req = urllib.request.Request(
        f"{args.url}/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            print(f"\nHTTP {resp.status}")
            print(json.dumps(json.loads(resp.read()), indent=2, ensure_ascii=False))
    except urllib.error.HTTPError as e:
        print(f"\nHTTP {e.code}")
        print(e.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise SystemExit(f"Não consegui falar com {args.url}: {e.reason}\n"
                         "O servidor está rodando? (uvicorn app:app --app-dir src/service --port 8000)")


if __name__ == "__main__":
    main()
