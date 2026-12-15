"""
Mostra os números novos no formato da seção "Resultados" do README.

Lê:
  results/run3/tft_v3_metrics.json       (tft_model_v3.py --eval-only)
  results/run3/ablation_history.json     (ablation_history.py)
  results/baseline_comparison.json       (baselines.py)

Uso (a partir da RAIZ do projeto):
    python scripts/resultados_readme.py
"""

import json
import sys
from pathlib import Path


def load(path):
    p = Path(path)
    if not p.exists():
        sys.exit(f"Não achei {p}. Rode antes o script que gera esse arquivo.")
    return json.loads(p.read_text(encoding="utf-8"))


def br(x, casas=1):
    """Número no formato brasileiro: 1.916 / 68,5"""
    s = f"{x:,.{casas}f}" if casas else f"{x:,.0f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


tft = load("results/run3/tft_v3_metrics.json")
abl = load("results/run3/ablation_history.json")
base = load("results/baseline_comparison.json")

t = tft["test"]
models = {m["model"]: m for m in base["models"]}
nomes = [
    ("dummy", "Sorteio aleatório (referência mínima)"),
    ("logistic", "Regressão logística (transação + canal)"),
    ("xgb_tx", "XGBoost, só a transação"),
    ("xgb_tx_channel", "XGBoost, transação + canal"),
    ("xgb_tx_channel_window", f"XGBoost, transação + canal + resumo das {base['window']} anteriores do canal"),
]

if base["test_size"] != t["n"]:
    print(f"⚠️  Conjuntos de teste diferentes: baselines={base['test_size']} TFT={t['n']}. "
          "Rode os dois sobre os mesmos CSVs.\n")

shuf_pr = sum(s["pr_auc"] for s in abl["shuffled"]) / len(abl["shuffled"])
shuf_roc = sum(s["roc_auc"] for s in abl["shuffled"]) / len(abl["shuffled"])
fraudes = t["tp"] + t["fn"]
normais = t["tn"] + t["fp"]

print("## Resultados\n")
print(f"Comparação no conjunto de teste temporal ({br(t['n'], 0)} transações, "
      f"{br(base['test_fraud_rate'] * 100)}% de fraude). Todos os modelos treinam só no treino "
      "e escolhem o limiar na validação. As duas métricas abaixo não dependem do limiar.\n")
print("| Modelo | ROC-AUC | PR-AUC |")
print("|---|---|---|")
for key, nome in nomes:
    m = models[key]
    print(f"| {nome} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} |")
print(f"| **TFT** | **{t['roc_auc']:.4f}** | **{t['pr_auc']:.4f}** |\n")

print("Papel do histórico no TFT (mesmo checkpoint, teste):\n")
print("| Histórico | ROC-AUC | PR-AUC |")
print("|---|---|---|")
print(f"| Verdadeiro | {abl['original']['roc_auc']:.4f} | {abl['original']['pr_auc']:.4f} |")
print(f"| Embaralhado (média de {len(abl['shuffled'])}) | {shuf_roc:.4f} | {shuf_pr:.4f} |\n")

print(f"Desempenho do TFT com o limiar {tft['threshold_max_f1_val']} (escolhido na validação), no teste:\n")
print("| | Valor |")
print("|---|---|")
print(f"| Fraudes detectadas | {br(t['tp'], 0)} de {br(fraudes, 0)} (recall de {br(t['recall'] * 100)}%) |")
print(f"| Fraudes perdidas | {br(t['fn'], 0)} |")
print(f"| Alertas que eram fraude (precisão) | {br(t['precision'] * 100)}% |")
print(f"| Alarmes falsos | {br(t['fp'], 0)}, entre {br(normais, 0)} transações normais |")
print(f"| F1 | {t['f1_fraud']:.4f} |\n")

print("PR-AUC do TFT por fonte (teste):\n")
print("| Fonte | Transações | Fraude | PR-AUC |")
print("|---|---|---|---|")
for fonte, m in tft["test_by_source"].items():
    pr = f"{m['pr_auc']:.4f}" if m["pr_auc"] is not None else "—"
    print(f"| {fonte} | {br(m['n'], 0)} | {br(m['fraud_rate'] * 100)}% | {pr} |")

print("\n--- Para escrever a interpretação ---")
xw, xc = models["xgb_tx_channel_window"]["pr_auc"], models["xgb_tx_channel"]["pr_auc"]
print(f"TFT − XGBoost com janela:          {t['pr_auc'] - xw:+.4f} de PR-AUC (quanto vem da arquitetura)")
print(f"XGBoost com janela − sem janela:   {xw - xc:+.4f} (quanto vem do histórico do canal)")
print(f"Histórico verdadeiro − embaralhado: {abl['original']['pr_auc'] - shuf_pr:+.4f} (quanto o TFT depende do histórico)")
