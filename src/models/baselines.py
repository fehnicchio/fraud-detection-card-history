"""
baselines.py — Modelos de comparação para detecção de fraude.

Todos os modelos seguem o mesmo protocolo do TFT:
  - treinam SÓ no treino (antes: treino + validação);
  - o limiar max-F1 é escolhido na VALIDAÇÃO e aplicado fixo no teste (antes, o limiar do
    XGBoost era escolhido no próprio teste);
  - o canal entra como variável (o TFT o recebe como variável estática).

Modelos:
  dummy                    sorteio estratificado
  logistic                 regressão logística, transação + canal
  xgb_tx                   XGBoost só com a transação, SEM canal (como na versão anterior)
  xgb_tx_channel           XGBoost com transação + canal
  xgb_tx_channel_window    XGBoost com transação + canal + resumo das N transações anteriores
                           do canal (a mesma janela que o TFT vê)

A diferença entre xgb_tx_channel_window e o TFT mostra quanto vem da arquitetura;
a diferença entre xgb_tx_channel e xgb_tx_channel_window mostra quanto vem do histórico.

Uso (a partir da RAIZ do projeto):
    python src/models/baselines.py
    python src/models/baselines.py --window 24
"""

import argparse
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DATA_PATH    = Path("data/processed/unified/")
RESULTS_PATH = Path("results/")

TX_FEATURES = [
    "amount_log", "amount_zscore", "amount_bin",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend",
]
TARGET_COL = "is_fraud"
NIGHT_HOURS = {22, 23, 0, 1, 2, 3}


# ─────────────────────────────────────────────
# Dados e features
# ─────────────────────────────────────────────
def load_splits(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Um DataFrame só, com a coluna `split`, ordenado por canal e tempo (ordenação estável)."""
    parts = []
    for name in ("train", "val", "test"):
        path = Path(data_path) / f"{name}_unified.csv"
        if not path.exists():
            raise SystemExit(f"{path} não encontrado. Rode: python src/data/unified_schema.py")
        d = pd.read_csv(path)
        d["split"] = name
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    order = df["split"].map({"train": 0, "val": 1, "test": 2})
    return (df.assign(_o=order).sort_values(["channel", "_o", "timestamp"], kind="stable")
            .drop(columns="_o").reset_index(drop=True))


def add_window_features(df: pd.DataFrame, window: int) -> tuple:
    """
    Resumo das `window` transações ANTERIORES do mesmo canal (sem a atual e sem rótulos).
    A janela atravessa a fronteira entre splits, como o histórico do TFT na avaliação.
    """
    df = df.copy()
    g = df.groupby("channel", sort=False)
    prev = lambda col: g[col].transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    df["_night"] = df["hour"].isin(NIGHT_HOURS).astype(float)
    df["_high"] = (df["amount_bin"] >= 3).astype(float)
    df["_amount_log_sq"] = df["amount_log"] ** 2

    df["win_amount_log_mean"] = prev("amount_log")
    win_sq = prev("_amount_log_sq")
    df["win_amount_log_std"] = np.sqrt(np.clip(win_sq - df["win_amount_log_mean"] ** 2, 0, None))
    df["win_night_frac"] = prev("_night")
    df["win_high_amount_frac"] = prev("_high")
    df["win_weekend_frac"] = prev("is_weekend")
    df["amount_vs_window"] = df["amount_log"] - df["win_amount_log_mean"]

    cols = ["win_amount_log_mean", "win_amount_log_std", "win_night_frac",
            "win_high_amount_frac", "win_weekend_frac", "amount_vs_window"]
    df[cols] = df[cols].fillna(0.0)
    return df.drop(columns=["_night", "_high", "_amount_log_sq"]), cols


def channel_dummies(df: pd.DataFrame, channels: list) -> tuple:
    cols = [f"ch_{c}" for c in channels]
    for c in channels:
        df[f"ch_{c}"] = (df["channel"] == c).astype(float)
    return df, cols


# ─────────────────────────────────────────────
# Avaliação (mesmo protocolo do TFT)
# ─────────────────────────────────────────────
def best_f1_threshold(y_true, y_proba) -> float:
    p, r, t = precision_recall_curve(y_true, y_proba)
    p, r = p[:-1], r[:-1]
    denom = p + r
    f1 = np.divide(2 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(t[int(np.argmax(f1))])


def evaluate(name, features, val_y, val_p, test_y, test_p, test_df) -> dict:
    thr = best_f1_threshold(val_y, val_p)
    pred = (test_p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(test_y, pred, labels=[0, 1]).ravel()
    by_channel = {}
    for ch, idx in test_df.groupby("channel").indices.items():
        yy, pp = test_y[idx], test_p[idx]
        by_channel[ch] = (round(float(average_precision_score(yy, pp)), 4)
                          if 0 < yy.sum() < len(yy) else None)
    res = {
        "model": name,
        "features": features,
        "threshold_max_f1_val": round(thr, 4),
        "roc_auc": round(float(roc_auc_score(test_y, test_p)), 4),
        "pr_auc": round(float(average_precision_score(test_y, test_p)), 4),
        "f1_fraud": round(float(f1_score(test_y, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(test_y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(test_y, pred, zero_division=0)), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "pr_auc_by_channel": by_channel,
    }
    logger.info(f"  {name:<24} ROC-AUC {res['roc_auc']:.4f} | PR-AUC {res['pr_auc']:.4f} | "
                f"F1 {res['f1_fraud']:.4f} (limiar {thr:.3f}, escolhido na validação)")
    return res


def fit_predict(model, df, features):
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    model.fit(tr[features].to_numpy(), tr[TARGET_COL].to_numpy().astype(int))
    return (model.predict_proba(va[features].to_numpy())[:, 1],
            model.predict_proba(te[features].to_numpy())[:, 1])


def make_xgb(y_train, seed):
    from xgboost import XGBClassifier  # dependência listada no requirements.txt
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    return XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=n_neg / max(n_pos, 1),
        eval_metric="aucpr", random_state=seed, n_jobs=-1, verbosity=0,
    )


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main(argv=None):
    parser = argparse.ArgumentParser(description="Baselines com o mesmo protocolo do TFT")
    parser.add_argument("--window", type=int, default=48,
                        help="quantas transações anteriores do canal resumir (igual à janela do TFT)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=DATA_PATH)
    parser.add_argument("--out", type=Path, default=RESULTS_PATH / "baseline_comparison.json")
    args = parser.parse_args(argv)

    df = load_splits(args.data_dir)
    channels = sorted(df["channel"].unique())
    df, ch_cols = channel_dummies(df, channels)
    df, win_cols = add_window_features(df, args.window)

    y = {s: df.loc[df["split"] == s, TARGET_COL].to_numpy().astype(int) for s in ("train", "val", "test")}
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    for s in ("train", "val", "test"):
        logger.info(f"  {s:<5}: {int((df['split'] == s).sum()):>7,} | fraude {y[s].mean()*100:.2f}%")

    specs = [
        ("dummy", lambda: DummyClassifier(strategy="stratified", random_state=args.seed), TX_FEATURES),
        ("logistic", lambda: make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=args.seed)), TX_FEATURES + ch_cols),
        ("xgb_tx", lambda: make_xgb(y["train"], args.seed), TX_FEATURES),
        ("xgb_tx_channel", lambda: make_xgb(y["train"], args.seed), TX_FEATURES + ch_cols),
        ("xgb_tx_channel_window", lambda: make_xgb(y["train"], args.seed),
         TX_FEATURES + ch_cols + win_cols),
    ]

    logger.info("\n" + "=" * 80)
    results = []
    for name, factory, feats in specs:
        val_p, test_p = fit_predict(factory(), df, feats)
        results.append(evaluate(name, feats, y["val"], val_p, y["test"], test_p, test_df))
    logger.info("=" * 80)

    tft_json = Path("results/run3/tft_v3_metrics.json")
    if tft_json.exists():
        t = json.loads(tft_json.read_text(encoding="utf-8"))["test"]
        logger.info(f"  {'TFT (results/run3)':<24} ROC-AUC {t['roc_auc']} | PR-AUC {t['pr_auc']} "
                    f"| F1 {t['f1_fraud']}")
        logger.info("  Se xgb_tx_channel_window ≈ TFT, o ganho vem do histórico, não da arquitetura.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({
            "protocol": "treino só no train; limiar max-F1 escolhido na validação",
            "window": args.window,
            "test_size": int(len(y["test"])),
            "test_fraud_rate": round(float(y["test"].mean()), 4),
            "models": results,
        }, f, indent=2, ensure_ascii=False)
    logger.info(f"\n✅ Resultados salvos: {args.out}")


if __name__ == "__main__":
    main()
