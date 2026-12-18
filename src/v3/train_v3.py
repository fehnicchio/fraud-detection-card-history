"""
train_v3.py — Modelo do serviço v3 (Sparkov): XGBoost com histórico recente + calibração +
decisão por custo.

  1. Treina o xgb_recent da v2 (transação + agregados + conteúdo recente) só no treino,
     com early stopping na validação.
  2. Calibra o score na validação (regressão isotônica), para a nota virar probabilidade.
  3. Decide por custo esperado: alerta se  p · valor ≥ (1 − p) · custo_de_alerta_falso.
  4. Compara no teste três políticas: sem modelo, limiar fixo de max-F1 e decisão por custo.

Uso (a partir da RAIZ, depois de `python src/v2/data_v2.py --source sparkov`):
    python src/v3/train_v3.py
    python src/v3/train_v3.py --fp-cost 25

Saída (results/v3/sparkov/): model.json, service_config.json, policy_report.json
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

import common  # noqa: E402  (também põe src/v2 no sys.path)
import lifecycle  # noqa: E402
import run_v2  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Modelo e política de decisão do serviço v3")
    ap.add_argument("--fp-cost", type=float, default=10.0,
                    help="custo de alertar uma transação legítima, na moeda da base "
                         "(atrito, atendimento, venda perdida). Padrão: 10")
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed/v2"))
    ap.add_argument("--out", type=Path, default=common.ARTIFACTS)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    df = pd.read_pickle(a.data_dir / "sparkov.pkl")
    meta = json.loads((a.data_dir / "sparkov_meta.json").read_text(encoding="utf-8"))
    F = meta["features"]
    cols = F["tx_num"] + F["tx_codes"] + F["hist"] + F["recent"]
    y = df["is_fraud"].to_numpy().astype(int)
    amount = df["amount"].to_numpy()
    rows = {s: np.flatnonzero(df["split"].to_numpy() == s) for s in ("train", "val", "test")}
    X = df[cols].to_numpy(dtype=np.float32)

    t0 = time.perf_counter()
    model = run_v2.fit_xgb(X[rows["train"]], y[rows["train"]], X[rows["val"]], y[rows["val"]],
                           a.seed, a.threads)
    logger.info(f"  XGBoost: {model.best_iteration + 1} árvores | {time.perf_counter() - t0:.0f}s")
    raw = {s: model.predict_proba(X[r])[:, 1] for s, r in rows.items() if s != "train"}

    # Calibração na validação
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(raw["val"], y[rows["val"]])
    cal_x, cal_y = iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()
    prob = {s: common.calibrate(raw[s], cal_x, cal_y) for s in raw}

    yt, amt_t = y[rows["test"]], amount[rows["test"]]
    thr_f1 = run_v2.threshold_max_f1(y[rows["val"]], raw["val"])
    policies = {
        "sem_modelo": common.policy_cost(yt, np.zeros_like(yt, dtype=bool), amt_t, a.fp_cost),
        "limiar_fixo_max_f1": common.policy_cost(yt, raw["test"] >= thr_f1, amt_t, a.fp_cost),
        "decisao_por_custo": common.policy_cost(yt, common.decide(prob["test"], amt_t, a.fp_cost),
                                                amt_t, a.fp_cost),
    }
    # calibração: probabilidade média prevista vs taxa real, por faixa
    bins = np.unique(np.quantile(prob["test"], [0, .9, .99, .999, 1]))
    calib = []
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        last = i == len(bins) - 2
        m = (prob["test"] >= lo) & ((prob["test"] <= hi) if last else (prob["test"] < hi))
        if m.any():
            calib.append({"faixa": f"{lo:.4f}–{hi:.4f}", "n": int(m.sum()),
                          "prob_media": round(float(prob["test"][m].mean()), 4),
                          "fraude_real": round(float(yt[m].mean()), 4)})

    a.out.mkdir(parents=True, exist_ok=True)
    model.save_model(a.out / common.MODEL_FILE)
    config = {
        "model": "xgb_recent (Sparkov)",
        "version": time.strftime("%Y%m%d-%H%M%S"),
        "feature_columns": cols,
        "category_maps": meta["category_maps"],
        "calibration": {"x": cal_x, "y": cal_y},
        "fp_cost": a.fp_cost,
        "threshold_max_f1_raw": thr_f1,
        # o model.json guarda todas as árvores; o serviço usa só até a melhor iteração
        "best_iteration": int(model.best_iteration),
        "trained_until": meta["cut_val"],
        "data_until": meta["cut_test"],      # a validação (early stopping e calibração) vai até aqui
        # referências da validação para os gatilhos de retreino (PSI, taxa de alerta, recall)
        **lifecycle.reference_stats(prob["val"], y[rows["val"]], amount[rows["val"]], a.fp_cost),
    }
    (a.out / common.CONFIG_FILE).write_text(json.dumps(config, indent=2, ensure_ascii=False),
                                            encoding="utf-8")
    report = {
        "fp_cost": a.fp_cost,
        "test": {"n": int(len(yt)), "fraud_rate": round(float(yt.mean()), 5),
                 "roc_auc": round(float(roc_auc_score(yt, raw["test"])), 4),
                 "pr_auc": round(float(average_precision_score(yt, raw["test"])), 4)},
        "policies": policies,
        "calibration_test": calib,
    }
    (a.out / "policy_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                              encoding="utf-8")

    logger.info("\n" + "=" * 92)
    logger.info(f"  Teste: {len(yt):,} transações | ROC-AUC {report['test']['roc_auc']} | "
                f"PR-AUC {report['test']['pr_auc']} | custo de alerta falso = {a.fp_cost}")
    logger.info(f"  {'política':<20}{'custo total':>14}{'valor pego':>12}{'alertas':>10}"
                f"{'falsos':>9}{'fraudes pegas':>16}")
    for name, p in policies.items():
        pego = f"{p['fracao_do_valor_pego']:.1%}" if p["fracao_do_valor_pego"] is not None else "—"
        logger.info(f"  {name:<20}{p['custo_total']:>14,.0f}{pego:>12}{p['alertas']:>10,}"
                    f"{p['alertas_falsos']:>9,}{p['fraudes_pegas']:>9,} de {p['fraudes_total']:,}")
    logger.info("  Calibração no teste (prob. prevista × fraude real):")
    for c in calib:
        logger.info(f"    {c['faixa']:<18} n={c['n']:>7,}  prevista {c['prob_media']:.4f}  real {c['fraude_real']:.4f}")
    logger.info("=" * 92)
    logger.info(f"✅ Artefatos em {a.out}")


if __name__ == "__main__":
    main()
