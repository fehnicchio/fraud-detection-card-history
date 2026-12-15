"""
demo_scenarios.py — Monta cenários de demonstração com transações REAIS do conjunto de teste.

Com o servidor rodando em outro terminal (uvicorn app:app --app-dir src/service --port 8000),
rode a partir da RAIZ do projeto:

    python src/service/demo_scenarios.py
    python src/service/demo_scenarios.py --per-class 60 --seed 3

O que faz:
  1. Sorteia transações fraudulentas e normais do teste e pede o score de cada uma ao serviço.
  2. Escolhe um exemplo de cada situação:
       - fraude detectada          (verdadeiro positivo)
       - fraude perdida, quase     (falso negativo com score perto do limiar)
       - fraude perdida, clara     (falso negativo com score baixo)
       - normal liberada           (verdadeiro negativo)
       - falso alarme              (falso positivo)
  3. Grava o corpo de cada pedido em demo_payloads/*.json, para colar no Swagger (/docs).
  4. Mostra o que aconteceria com o recall e com os alarmes falsos se o limiar mudasse
     (usa results/run3/test_proba.npy e test_true.npy, se existirem).

Usa a biblioteca padrão; o numpy é opcional (só para a tabela de limiares).
A amostra é balanceada (metade fraude, metade normal) só para a demonstração:
ela NÃO representa a taxa real de fraude.
"""

import argparse
import csv
import json
import random
import statistics
import urllib.error
import urllib.request
from pathlib import Path

HISTORY = 48  # padrão; o valor real vem do /health
DAYS = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]


# ─────────────────────────────────────────────
# Acesso ao serviço
# ─────────────────────────────────────────────
def call(url: str, payload: dict = None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
    except urllib.error.URLError as e:
        raise SystemExit(
            f"Não consegui falar com {url}: {e.reason}\n"
            "O servidor está rodando? (uvicorn app:app --app-dir src/service --port 8000)")


# ─────────────────────────────────────────────
# Dados
# ─────────────────────────────────────────────
def load_rows_by_channel(csv_path: Path) -> dict:
    by_channel = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_channel.setdefault(row["channel"], []).append(row)
    for rows in by_channel.values():
        rows.sort(key=lambda r: float(r["timestamp"]))
    return by_channel


def to_tx(row: dict) -> dict:
    return {
        "amount": float(row["amount"]),
        "hour": int(float(row["hour"])),
        "day_of_week": int(float(row["day_of_week"])),
    }


def build_payload(rows: list, k: int) -> dict:
    return {
        "history": [to_tx(r) for r in rows[k - HISTORY:k]],
        "current": to_tx(rows[k]),
    }


# ─────────────────────────────────────────────
# Seleção dos cenários
# ─────────────────────────────────────────────
def median_item(items: list):
    ordered = sorted(items, key=lambda r: r["score"])
    return ordered[len(ordered) // 2]


def pick_scenarios(results: list) -> list:
    frauds = [r for r in results if r["label"] == 1]
    normals = [r for r in results if r["label"] == 0]
    tp = [r for r in frauds if r["alert"]]
    fn = [r for r in frauds if not r["alert"]]
    tn = [r for r in normals if not r["alert"]]
    fp = [r for r in normals if r["alert"]]

    scenarios = []
    if tp:
        scenarios.append(("1_fraude_detectada", "Fraude detectada (verdadeiro positivo)", median_item(tp)))
    if fn:
        near = max(fn, key=lambda r: r["score"])
        scenarios.append(("2_fraude_perdida_quase", "Fraude perdida, por pouco (falso negativo)", near))
        far = min(fn, key=lambda r: r["score"])
        if far is not near:
            scenarios.append(("3_fraude_perdida_clara", "Fraude perdida, score baixo (falso negativo)", far))
    if tn:
        scenarios.append(("4_normal_liberada", "Transação normal liberada (verdadeiro negativo)", median_item(tn)))
    if fp:
        top = max(fp, key=lambda r: r["score"])
        scenarios.append(("5_falso_alarme", "Falso alarme (falso positivo)", top))
    return scenarios


def describe(item: dict, rows_by_channel: dict) -> str:
    cur = item["payload"]["current"]
    amounts = [t["amount"] for t in item["payload"]["history"]]
    med = statistics.median(amounts)
    ratio = f"{cur['amount'] / med:.1f}x a mediana das {HISTORY} anteriores" if med > 0 else "mediana do histórico é zero"
    return (f"canal {item['channel']} | valor {cur['amount']:.2f} ({ratio}) | "
            f"{cur['hour']}h de {DAYS[cur['day_of_week']]}")


# ─────────────────────────────────────────────
# Tabela de limiares
# ─────────────────────────────────────────────
def load_arrays(proba_path: Path, labels_path: Path):
    try:
        import numpy as np
    except ImportError:
        print("\n(numpy não encontrado: pulei a tabela de limiares)")
        return None
    if not (proba_path.exists() and labels_path.exists()):
        print(f"\n({proba_path} ou {labels_path} não existe: pulei a tabela de limiares)")
        return None
    return np.load(proba_path), np.load(labels_path).astype(int)


def metrics_at(proba, labels, thr: float) -> dict:
    alert = proba >= thr
    tp = int((alert & (labels == 1)).sum())
    fp = int((alert & (labels == 0)).sum())
    total_fraud = int((labels == 1).sum())
    return {
        "tp": tp, "fp": fp, "total_fraud": total_fraud,
        "recall": tp / total_fraud if total_fraud else 0.0,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
    }


def print_threshold_table(proba, labels, service_thr: float):
    thresholds = sorted({0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, round(service_thr, 4)})
    print("\nO que muda se o limiar mudar (conjunto de teste completo)")
    print(f"  {'limiar':>8} | {'fraudes pegas':>22} | {'alarmes falsos':>14} | {'precisão':>8}")
    print("  " + "-" * 64)
    for thr in thresholds:
        m = metrics_at(proba, labels, thr)
        mark = "  <- limiar do serviço" if abs(thr - service_thr) < 1e-9 else ""
        caught = f"{m['tp']:,} de {m['total_fraud']:,} ({m['recall'] * 100:.1f}%)"
        print(f"  {thr:>8.4f} | {caught:>22} | {m['fp']:>14,} | {m['precision'] * 100:>7.1f}%{mark}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Cenários de demonstração do TFT")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--csv", default="data/processed/unified/test_unified.csv")
    parser.add_argument("--proba", default="results/run3/test_proba.npy")
    parser.add_argument("--labels", default="results/run3/test_true.npy")
    parser.add_argument("--per-class", type=int, default=40,
                        help="quantas fraudes e quantas normais sortear (default: 40 de cada)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="demo_payloads")
    args = parser.parse_args()

    status, health = call(f"{args.url}/health")
    if status != 200:
        raise SystemExit(f"/health respondeu {status}: {health}")
    threshold = float(health["threshold"])
    global HISTORY
    HISTORY = int(health.get("max_history", HISTORY))  # janela do checkpoint servido
    print(f"Serviço: {health['model']} | limiar {threshold} | canais {health['channels']} "
          f"| histórico {HISTORY}")

    rows_by_channel = load_rows_by_channel(Path(args.csv))
    candidates = {0: [], 1: []}
    for channel, rows in rows_by_channel.items():
        if channel not in health["channels"]:
            continue
        for k in range(HISTORY, len(rows)):
            candidates[int(float(rows[k]["is_fraud"]))].append((channel, k))

    rng = random.Random(args.seed)
    sample = []
    for label in (1, 0):
        pool = candidates[label]
        sample += [(label, c, k) for c, k in rng.sample(pool, min(args.per_class, len(pool)))]

    print(f"Pedindo o score de {len(sample)} transações reais do teste ao serviço...")
    results = []
    for label, channel, k in sample:
        body = {"channel": channel, **build_payload(rows_by_channel[channel], k)}
        code, resp = call(f"{args.url}/predict", body)
        if code != 200:
            raise SystemExit(f"/predict respondeu {code}: {resp}")
        results.append({
            "label": label, "channel": channel, "k": k, "payload": body,
            "score": resp["score"], "alert": resp["alert"],
        })

    frauds = [r for r in results if r["label"] == 1]
    normals = [r for r in results if r["label"] == 0]
    print(f"Nesta amostra balanceada: {sum(r['alert'] for r in frauds)} de {len(frauds)} fraudes geraram alerta; "
          f"{sum(r['alert'] for r in normals)} de {len(normals)} normais geraram alerta.")
    print("(amostra de demonstração: não representa a taxa real de fraude)")

    scenarios = pick_scenarios(results)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = load_arrays(Path(args.proba), Path(args.labels))

    print("\n" + "=" * 72)
    print("  CENÁRIOS PARA A DEMONSTRAÇÃO")
    print("=" * 72)
    for filename, title, item in scenarios:
        with open(out_dir / f"{filename}.json", "w", encoding="utf-8") as f:
            json.dump(item["payload"], f, indent=2, ensure_ascii=False)

        verdict = "ALERTA" if item["alert"] else "sem alerta"
        truth = "FRAUDE" if item["label"] else "normal"
        print(f"\n{title}")
        print(f"  {describe(item, rows_by_channel)}")
        print(f"  score {item['score']:.4f} (limiar {threshold}) -> {verdict} | realidade: {truth}")
        print(f"  arquivo: {out_dir / (filename + '.json')}")

        if item["label"] == 1 and not item["alert"] and arrays is not None:
            proba, labels = arrays
            base = metrics_at(proba, labels, threshold)
            # o score da API vem arredondado em 6 casas; a folga de 1e-6 garante que esta fraude entre na conta
            alt = metrics_at(proba, labels, item["score"] - 1e-6)
            print(f"  Para pegar esta fraude o limiar teria de cair para {item['score']:.4f}: "
                  f"recall {base['recall'] * 100:.1f}% -> {alt['recall'] * 100:.1f}%, "
                  f"alarmes falsos {base['fp']:,} -> {alt['fp']:,}.")

    if not scenarios:
        print("Nenhum cenário encontrado na amostra. Tente --per-class maior ou outra --seed.")

    if arrays is not None:
        print_threshold_table(arrays[0], arrays[1], threshold)

    print("\nComo usar na demonstração: abra http://localhost:8000/docs, clique em POST /predict > Try it out,")
    print("cole o conteúdo de um JSON da pasta demo_payloads (já vem completo) e clique em Execute.")


if __name__ == "__main__":
    main()
