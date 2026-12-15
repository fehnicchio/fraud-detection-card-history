"""
run_v2.py — Treina e compara os modelos da v2 numa fonte, com o mesmo protocolo para todos.

Modelos:
  xgb_tx      XGBoost só com a transação (valor, hora, categoria, extras da fonte), sem histórico
  xgb_hist    XGBoost com a transação + agregados do passado da entidade
              (contagens em 1h/24h/7d, valor vs média e máximo anteriores, categoria/comerciante novos…)
  xgb_recent  xgb_hist + o CONTEÚDO das últimas transações (valores das 3 anteriores, hora da
              anterior, mesma categoria, valor somado e transações noturnas nas últimas 24h…)
  gru         GRU sobre as últimas L transações da entidade (aprende o histórico em vez de agregar)
  ensemble    média do melhor XGBoost (pela validação) e da GRU, em quantis da validação

Protocolo: treino só no treino; early stopping e limiares escolhidos na validação; teste com a
taxa real de fraude (sem subamostragem). Métricas no teste:
  roc_auc, pr_auc (+ intervalo de 95% por bootstrap), recall com FPR de 1% (limiar da validação),
  precisão/recall/F1 no limiar de max-F1 da validação, e fração do VALOR fraudado detectada.
Ablação: a GRU pontua o teste também com o histórico de outra transação (embaralhado).

Uso (a partir da RAIZ do projeto, depois do data_v2.py):
    python src/v2/run_v2.py --source sparkov
    python src/v2/run_v2.py --source ieee --threads 4
    python src/v2/run_v2.py --source sparkov --skip-gru          # só os XGBoost (minutos)

Saída: results/v2/<fonte>/metrics.json e scores.npz
"""

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)

import seq_model

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DATA = Path("data/processed/v2")
RESULTS = Path("results/v2")


# ─────────────────────────────────────────────
# Métricas
# ─────────────────────────────────────────────
def threshold_max_f1(y, p) -> float:
    pr, rc, th = precision_recall_curve(y, p)
    pr, rc = pr[:-1], rc[:-1]
    denom = pr + rc
    f1 = np.divide(2 * pr * rc, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(th[int(np.argmax(f1))])


def threshold_at_fpr(y, p, fpr_target=0.01) -> float:
    fpr, _, th = roc_curve(y, p)
    ok = np.flatnonzero(fpr <= fpr_target)
    return float(th[ok[-1]])


def bootstrap_pr_auc(y, p, n: int, seed: int = 0):
    if n <= 0:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(average_precision_score(y[i], p[i]))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def evaluate(name, val_y, val_p, test_y, test_p, test_amount, n_boot) -> dict:
    thr_f1 = threshold_max_f1(val_y, val_p)
    thr_fpr = threshold_at_fpr(val_y, val_p, 0.01)
    pred = test_p >= thr_f1
    pred_fpr = test_p >= thr_fpr
    neg = test_y == 0
    fraud_amount = test_amount[test_y == 1].sum()
    m = {
        "model": name,
        "roc_auc": round(float(roc_auc_score(test_y, test_p)), 4),
        "pr_auc": round(float(average_precision_score(test_y, test_p)), 4),
        "pr_auc_ci95": bootstrap_pr_auc(test_y, test_p, n_boot),
        "at_fpr_1pct": {
            "threshold": round(thr_fpr, 6),
            "recall": round(float(recall_score(test_y, pred_fpr)), 4),
            "fpr_no_teste": round(float(pred_fpr[neg].mean()), 4),
            "valor_detectado": round(float(test_amount[(test_y == 1) & pred_fpr].sum() / fraud_amount), 4),
        },
        "at_max_f1": {
            "threshold": round(thr_f1, 6),
            "precision": round(float(precision_score(test_y, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(test_y, pred)), 4),
            "f1": round(float(f1_score(test_y, pred)), 4),
            "alertas": int(pred.sum()),
            "valor_detectado": round(float(test_amount[(test_y == 1) & pred].sum() / fraud_amount), 4),
        },
    }
    ci = m["pr_auc_ci95"]
    logger.info(f"  {name:<10} ROC-AUC {m['roc_auc']:.4f} | PR-AUC {m['pr_auc']:.4f}"
                f"{f' [{ci[0]:.3f}, {ci[1]:.3f}]' if ci else ''} | "
                f"recall@FPR1% {m['at_fpr_1pct']['recall']:.3f} | F1 {m['at_max_f1']['f1']:.3f}")
    return m


def to_val_quantile(val_p, p):
    """Posição de cada score na distribuição da VALIDAÇÃO (0–1). Põe os modelos na mesma escala
    sem olhar o teste, e um limiar escolhido na validação continua valendo no teste."""
    ref = np.sort(val_p)
    return np.searchsorted(ref, p, side="right") / len(ref)


# ─────────────────────────────────────────────
# Modelos
# ─────────────────────────────────────────────
def fit_xgb(Xtr, ytr, Xva, yva, seed, threads):
    from xgboost import XGBClassifier
    model = XGBClassifier(
        n_estimators=1000, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, tree_method="hist",
        scale_pos_weight=float((ytr == 0).sum() / max((ytr == 1).sum(), 1)),
        eval_metric="aucpr", early_stopping_rounds=50, random_state=seed,
        n_jobs=threads or -1, verbosity=0,
    )
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return model


def main(argv=None):
    ap = argparse.ArgumentParser(description="Modelos da v2 (histórico por entidade)")
    ap.add_argument("--source", choices=["sparkov", "ieee"], required=True)
    ap.add_argument("--window", type=int, default=16, help="transações por janela da GRU (inclui a atual)")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--neg-frac", type=float, default=0.25,
                    help="fração das transações normais usada por época na GRU (fraudes: todas)")
    ap.add_argument("--bootstrap", type=int, default=100, help="reamostragens do intervalo da PR-AUC")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-gru", action="store_true")
    ap.add_argument("--data-dir", type=Path, default=DATA)
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    a = ap.parse_args(argv)

    if a.threads:
        torch.set_num_threads(a.threads)
    df = pd.read_pickle(a.data_dir / f"{a.source}.pkl")
    meta = json.loads((a.data_dir / f"{a.source}_meta.json").read_text(encoding="utf-8"))
    F = meta["features"]
    y = df["is_fraud"].to_numpy().astype(int)
    amount = df["amount"].to_numpy()
    rows = {s: np.flatnonzero(df["split"].to_numpy() == s) for s in ("train", "val", "test")}
    for s, r in rows.items():
        logger.info(f"  {s:<5} {len(r):>9,} | fraude {y[r].mean()*100:.2f}%")

    out_dir = a.results_dir / a.source
    out_dir.mkdir(parents=True, exist_ok=True)
    results, timings = [], {}
    val_scores, test_scores = {}, {}

    # XGBoost sem e com histórico
    for name, cols in [("xgb_tx", F["tx_num"] + F["tx_codes"]),
                       ("xgb_hist", F["tx_num"] + F["tx_codes"] + F["hist"]),
                       ("xgb_recent", F["tx_num"] + F["tx_codes"] + F["hist"] + F["recent"])]:
        t0 = time.perf_counter()
        X = df[cols].to_numpy(dtype=np.float32)
        m = fit_xgb(X[rows["train"]], y[rows["train"]], X[rows["val"]], y[rows["val"]],
                    a.seed, a.threads)
        val_scores[name] = m.predict_proba(X[rows["val"]])[:, 1]
        test_scores[name] = m.predict_proba(X[rows["test"]])[:, 1]
        timings[name] = round(time.perf_counter() - t0, 1)
        logger.info(f"  {name}: {m.best_iteration + 1} árvores | {timings[name]:.0f}s")
        imp = sorted(zip(cols, m.feature_importances_), key=lambda t: -t[1])[:8]
        logger.info("    mais importantes: " + ", ".join(f"{c} {v:.2f}" for c, v in imp))

    ablation = None
    if not a.skip_gru:
        t0 = time.perf_counter()
        seq_cols = F["seq_num"]
        Xs = df[seq_cols].to_numpy(dtype=np.float32)
        with warnings.catch_warnings():               # colunas 100% ausentes no treino
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nan_to_num(np.nanmean(Xs[rows["train"]], 0))
            sd = np.nan_to_num(np.nanstd(Xs[rows["train"]], 0)) + 1e-6
        Zs = np.nan_to_num((Xs - mu) / sd)            # ausente vira a média do treino
        del Xs
        data = seq_model.SeqData(df["entity"].to_numpy(), Zs,
                                 df[F["seq_cat"]].to_numpy(), a.window)
        n_cat = int(df[F["seq_cat"]].max())
        model = seq_model.train(data, y, rows["train"], rows["val"], hidden=a.hidden,
                                epochs=a.epochs, patience=a.patience, neg_frac=a.neg_frac,
                                seed=a.seed, n_cat=n_cat)
        val_scores["gru"] = seq_model.predict(model, data, rows["val"])
        test_scores["gru"] = seq_model.predict(model, data, rows["test"])
        timings["gru"] = round(time.perf_counter() - t0, 1)

        # Ablação: histórico de outra transação do teste
        shuffled = [average_precision_score(y[rows["test"]], seq_model.predict(
            model, data, rows["test"], shuffle_history=True, seed=s)) for s in range(3)]
        ablation = {"pr_auc_original": round(float(average_precision_score(
                        y[rows["test"]], test_scores["gru"])), 4),
                    "pr_auc_historico_embaralhado": round(float(np.mean(shuffled)), 4)}
        torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd, "cols": seq_cols,
                    "window": a.window, "hidden": a.hidden, "n_cat": n_cat}, out_dir / "gru.pt")

        xgbs = [m for m in val_scores if m.startswith("xgb")]
        best_xgb = max(xgbs, key=lambda m: average_precision_score(y[rows["val"]], val_scores[m]))
        logger.info(f"  ensemble: {best_xgb} + gru (melhor XGBoost na validação)")
        for scores in (val_scores, test_scores):
            scores["ensemble"] = np.mean([to_val_quantile(val_scores[m], scores[m])
                                          for m in (best_xgb, "gru")], axis=0)

    logger.info("\n" + "=" * 96)
    logger.info(f"  {a.source.upper()} — teste: {len(rows['test']):,} transações, "
                f"{y[rows['test']].mean()*100:.2f}% de fraude")
    for name in val_scores:
        results.append(evaluate(name, y[rows["val"]], val_scores[name], y[rows["test"]],
                                test_scores[name], amount[rows["test"]], a.bootstrap))
    if ablation:
        logger.info(f"  Ablação GRU: PR-AUC {ablation['pr_auc_original']} com o histórico verdadeiro | "
                    f"{ablation['pr_auc_historico_embaralhado']} com histórico embaralhado")
    logger.info("=" * 96)

    np.savez_compressed(out_dir / "scores.npz", test_rows=rows["test"], y_test=y[rows["test"]],
                        **{f"test_{k}": v for k, v in test_scores.items()})
    summary = {"source": a.source, "data": meta["splits"], "entities": meta["entities"],
               "clock_is_real": meta["clock_is_real"], "config": vars(a) | {
                   "data_dir": str(a.data_dir), "results_dir": str(a.results_dir)},
               "models": results, "ablation_gru": ablation, "seconds": timings}
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    logger.info(f"✅ {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
