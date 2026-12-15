"""
threshold_analysis.py — Análise de threshold para o TFT treinado

IMPORTANTE: coloque este arquivo NA MESMA PASTA que tft_model.py
e rode de lá:
    cd <pasta onde está tft_model.py>
    python threshold_analysis.py
    python threshold_analysis.py --target-recall 0.60
    python threshold_analysis.py --ckpt "tft-epoch=07-val_loss=0.0012.ckpt"

Por padrão usa o checkpoint MAIS RECENTE da pasta de checkpoints
(o val_loss no nome do arquivo não é comparável entre rodadas).
Use --ckpt para escolher um arquivo específico.

Carrega o checkpoint, roda predições no val e test,
plota a curva Precision-Recall e compara dois thresholds:
  - max-F1   : melhor equilíbrio precisão/recall
  - recall≥N : maior precisão mantendo recall acima do alvo
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

# ── Adicionar o diretório DESTE script ao path ──────────────────────────────
# Assim funciona independente de onde o script está salvo no projeto
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")   # sem GUI — salva PNG direto
import matplotlib.pyplot as plt

import pandas as pd
import torch
import lightning.pytorch as pl

from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from sklearn.metrics import (
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

# ── importar helpers do tft_model (deve estar na mesma pasta) ───────────────
try:
    from tft_model import (
        WeightedBCELoss,
        prepare_data,
        make_dataset,
        _get_probas,
        DATA_PATH,
        RESULTS_PATH,
        CKPT_PATH,
        BATCH_SIZE,
    )
except ModuleNotFoundError:
    print(
        "\n❌  Não encontrei tft_model.py.\n"
        "   Certifique-se de que threshold_analysis.py está NA MESMA PASTA\n"
        f"   que tft_model.py.\n"
        f"   Pasta atual do script: {_HERE}\n"
    )
    sys.exit(1)

import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Carregar checkpoint
# ─────────────────────────────────────────────────────────────────────────────
def load_best_checkpoint(ckpt_name: Optional[str] = None) -> TemporalFusionTransformer:
    """
    Carrega um checkpoint do TFT.
      - Se ckpt_name for informado, usa esse arquivo (dentro de CKPT_PATH).
      - Caso contrário, usa o checkpoint modificado mais recentemente.
    """
    if ckpt_name:
        best = CKPT_PATH / ckpt_name
        if not best.exists():
            disponiveis = "\n".join(f"     - {p.name}" for p in sorted(CKPT_PATH.glob("*.ckpt")))
            raise FileNotFoundError(
                f"Checkpoint '{ckpt_name}' não encontrado em {CKPT_PATH}.\n"
                f"   Disponíveis:\n{disponiveis}"
            )
    else:
        ckpts = sorted(CKPT_PATH.glob("*.ckpt"))
        if not ckpts:
            raise FileNotFoundError(
                f"Nenhum checkpoint encontrado em {CKPT_PATH}.\n"
                "Rode python tft_model.py primeiro para treinar o modelo."
            )
        best = max(ckpts, key=lambda p: p.stat().st_mtime)

    logger.info(f"  Checkpoint: {best}")

    try:
        model = TemporalFusionTransformer.load_from_checkpoint(str(best))
        if not isinstance(model, pl.LightningModule):
            raise TypeError(f"Tipo inesperado: {type(model)}")
        logger.info("  Modelo carregado com sucesso.")
        return model
    except Exception as e:
        logger.warning(f"  load_from_checkpoint falhou ({e})")
        raise RuntimeError(
            "Não foi possível carregar o checkpoint.\n"
            "Execute tft_model.py para regerar o checkpoint."
        ) from e


def check_compatibility(model: TemporalFusionTransformer, training: TimeSeriesDataSet) -> None:
    """
    Garante que o checkpoint foi treinado com as mesmas variáveis do dataset atual.
    Para com mensagem clara em vez de falhar no meio da predição.
    """
    model_reals = list(model.hparams.get("x_reals", []))
    model_cats = list(model.hparams.get("x_categoricals", []))
    data_reals = list(training.reals)
    data_cats = list(training.categoricals)

    if set(model_reals) != set(data_reals) or set(model_cats) != set(data_cats):
        raise RuntimeError(
            "O checkpoint não é compatível com o dataset atual.\n"
            f"   Só no modelo (reals):  {sorted(set(model_reals) - set(data_reals))}\n"
            f"   Só no dataset (reals): {sorted(set(data_reals) - set(model_reals))}\n"
            f"   Só no modelo (cats):   {sorted(set(model_cats) - set(data_cats))}\n"
            f"   Só no dataset (cats):  {sorted(set(data_cats) - set(model_cats))}\n"
            "   Provavelmente é um checkpoint de outra rodada de treino.\n"
            "   Use --ckpt para escolher o checkpoint da rodada atual."
        )
    logger.info("  Checkpoint compatível com o dataset.")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Preparar dados
# ─────────────────────────────────────────────────────────────────────────────
def load_and_prepare():
    logger.info("[1/3] Carregando dados...")
    train_df = pd.read_csv(DATA_PATH / "train_unified.csv")
    val_df   = pd.read_csv(DATA_PATH / "val_unified.csv")
    test_df  = pd.read_csv(DATA_PATH / "test_unified.csv")

    logger.info("[2/3] Preparando dados...")
    train_df = prepare_data(train_df, "Treino")
    val_df   = prepare_data(val_df,   "Val")
    test_df  = prepare_data(test_df,  "Teste")

    # time_idx global contínuo (mesma lógica do main do tft_model.py)
    train_df["_split"] = "train"
    val_df["_split"]   = "val"
    test_df["_split"]  = "test"

    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    all_df = all_df.sort_values(["channel", "timestamp"]).reset_index(drop=True)
    all_df["time_idx"] = all_df.groupby("channel").cumcount()

    train_df = all_df[all_df["_split"] == "train"].drop(columns=["_split"]).reset_index(drop=True)
    val_df   = all_df[all_df["_split"] == "val"].drop(columns=["_split"]).reset_index(drop=True)
    test_df  = all_df[all_df["_split"] == "test"].drop(columns=["_split"]).reset_index(drop=True)

    logger.info("[3/3] Criando TimeSeriesDataSet...")
    training, _ = make_dataset(train_df, val_df)

    return training, val_df, test_df


# ─────────────────────────────────────────────────────────────────────────────
# 3. Análise de threshold
# ─────────────────────────────────────────────────────────────────────────────
def find_best_threshold(
    y_proba: np.ndarray,
    y_true:  np.ndarray,
    strategy: str = "f1",
    target_recall: float = 0.60,
) -> tuple:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    # precision_recall_curve retorna len(thresholds) = len(precisions) - 1
    precisions = precisions[:-1]
    recalls    = recalls[:-1]

    f1s = np.where(
        (precisions + recalls) > 0,
        2 * precisions * recalls / (precisions + recalls),
        0.0,
    )

    if strategy == "f1":
        best_idx = int(np.argmax(f1s))
    else:
        mask = recalls >= target_recall
        if not mask.any():
            logger.warning(f"  Recall {target_recall} nunca atingido; usando max F1.")
            best_idx = int(np.argmax(f1s))
        else:
            sub_prec = np.where(mask, precisions, -1.0)
            best_idx = int(np.argmax(sub_prec))

    info = {
        "threshold": float(thresholds[best_idx]),
        "precision": float(precisions[best_idx]),
        "recall":    float(recalls[best_idx]),
        "f1":        float(f1s[best_idx]),
    }
    return info["threshold"], info


def evaluate_at_threshold(
    y_proba: np.ndarray,
    y_true:  np.ndarray,
    threshold: float,
    label: str = "Teste",
) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    roc    = roc_auc_score(y_true, y_proba)
    pr     = average_precision_score(y_true, y_proba)
    report = classification_report(
        y_true, y_pred,
        target_names=["Normal", "Fraude"],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    metrics = {
        "set":       label,
        "threshold": round(threshold, 4),
        "roc_auc":   round(float(roc), 4),
        "pr_auc":    round(float(pr),  4),
        "f1_fraud":  round(float(report["Fraude"]["f1-score"]),  4),
        "precision": round(float(report["Fraude"]["precision"]), 4),
        "recall":    round(float(report["Fraude"]["recall"]),    4),
        "accuracy":  round(float(report["accuracy"]),            4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }

    logger.info(f"\n{'─'*50}")
    logger.info(f"  {label} @ threshold={threshold:.4f}")
    logger.info(f"{'─'*50}")
    logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    logger.info(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
    logger.info(f"  F1 Fraude: {metrics['f1_fraud']:.4f}")
    logger.info(f"  Precisão:  {metrics['precision']:.4f}")
    logger.info(f"  Recall:    {metrics['recall']:.4f}")
    logger.info(f"  Matriz:    TP={tp} FP={fp} FN={fn} TN={tn}")

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# 4. Plot
# ─────────────────────────────────────────────────────────────────────────────
def plot_analysis(
    val_proba, val_true,
    test_proba, test_true,
    t_f1, t_recall,
    out_path: Path,
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("#f9f9f7")

    for ax in axes:
        ax.set_facecolor("#fcfcfb")
        for spine in ax.spines.values():
            spine.set_color("#c3c2b7")
            spine.set_linewidth(0.8)
        ax.tick_params(colors="#52514e", labelsize=9)
        ax.grid(axis="y", color="#e1e0d9", linewidth=0.7, linestyle="-")
        ax.set_axisbelow(True)

    BLUE = "#2a78d6"
    ORG  = "#eb6834"
    GRN  = "#1baf7a"
    MUTED = "#898781"

    # ── Curva PR ────────────────────────────────────────────────────────────
    ax = axes[0]
    for proba, true, color, lbl in [
        (val_proba,  val_true,  BLUE, "Validação"),
        (test_proba, test_true, ORG,  "Teste"),
    ]:
        p, r, _ = precision_recall_curve(true, proba)
        auc = average_precision_score(true, proba)
        ax.plot(r, p, color=color, linewidth=2, label=f"{lbl} (PR-AUC={auc:.3f})")

    # Marcar threshold max-F1 no val
    p_arr, r_arr, thr_arr = precision_recall_curve(val_true, val_proba)
    idx_f1 = int(np.argmin(np.abs(thr_arr - t_f1)))
    ax.scatter(r_arr[idx_f1], p_arr[idx_f1],
               color=BLUE, s=80, zorder=5, label=f"Max-F1 ({t_f1:.3f})")

    if t_recall is not None:
        idx_rc = int(np.argmin(np.abs(thr_arr - t_recall)))
        ax.scatter(r_arr[idx_rc], p_arr[idx_rc],
                   color=ORG, s=80, zorder=5, marker="D",
                   label=f"Recall-alvo ({t_recall:.3f})")

    prev = val_true.mean()
    ax.axhline(prev, color=MUTED, linewidth=0.8, linestyle="--",
               label=f"Baseline ({prev:.3f})")

    ax.set_xlabel("Recall", color="#52514e", fontsize=10)
    ax.set_ylabel("Precisão", color="#52514e", fontsize=10)
    ax.set_title("Curva Precision-Recall", fontsize=11, color="#0b0b0b", pad=10)
    ax.legend(fontsize=8, framealpha=0.7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    # ── F1 / Precisão / Recall vs threshold ─────────────────────────────────
    ax = axes[1]
    thresholds = np.arange(0.01, 0.99, 0.01)
    f1s, precs, recs = [], [], []
    for t in thresholds:
        yp = (val_proba >= t).astype(int)
        f1s.append(f1_score(val_true, yp, zero_division=0))
        precs.append(precision_score(val_true, yp, zero_division=0))
        recs.append(recall_score(val_true, yp, zero_division=0))

    ax.plot(thresholds, f1s,   color=GRN,  linewidth=2, label="F1 Fraude")
    ax.plot(thresholds, precs, color=BLUE, linewidth=2, label="Precisão")
    ax.plot(thresholds, recs,  color=ORG,  linewidth=2, label="Recall")

    ax.axvline(t_f1, color=GRN, linewidth=1, linestyle="--",
               label=f"Max-F1 ({t_f1:.3f})")
    if t_recall is not None:
        ax.axvline(t_recall, color=ORG, linewidth=1, linestyle=":",
                   label=f"Recall-alvo ({t_recall:.3f})")

    ax.set_xlabel("Threshold", color="#52514e", fontsize=10)
    ax.set_ylabel("Valor da Métrica", color="#52514e", fontsize=10)
    ax.set_title("Métricas vs Threshold (Validação)", fontsize=11,
                 color="#0b0b0b", pad=10)
    ax.legend(fontsize=8, framealpha=0.7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    plt.suptitle("TFT — Análise de Threshold", fontsize=13,
                 color="#0b0b0b", y=1.01, fontweight="600")
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"\n  Gráfico salvo: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Análise de threshold do TFT")
    parser.add_argument("--target-recall", type=float, default=0.60,
                        help="Recall mínimo alvo (default: 0.60)")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Nome do arquivo .ckpt em CKPT_PATH "
                             "(default: checkpoint mais recente)")
    args = parser.parse_args()

    logger.info("=" * 55)
    logger.info("  TFT — Análise de Threshold")
    logger.info("=" * 55)

    model = load_best_checkpoint(args.ckpt)
    training, val_df, test_df = load_and_prepare()
    check_compatibility(model, training)

    logger.info("\n  Gerando predições no val...")
    val_proba,  val_true  = _get_probas(model, val_df,  training)

    logger.info("\n  Gerando predições no teste...")
    test_proba, test_true = _get_probas(model, test_df, training)

    # Threshold max-F1
    t_f1, info_f1 = find_best_threshold(val_proba, val_true, strategy="f1")
    logger.info(f"\n  ► Threshold max-F1:          {t_f1:.4f}")
    logger.info(f"    Val → P={info_f1['precision']:.3f}  R={info_f1['recall']:.3f}  F1={info_f1['f1']:.3f}")

    # Threshold recall-alvo
    t_rec, info_rec = find_best_threshold(
        val_proba, val_true,
        strategy="recall",
        target_recall=args.target_recall,
    )
    logger.info(f"\n  ► Threshold recall≥{args.target_recall}:  {t_rec:.4f}")
    logger.info(f"    Val → P={info_rec['precision']:.3f}  R={info_rec['recall']:.3f}  F1={info_rec['f1']:.3f}")

    # Avaliar ambos no teste
    logger.info("\n" + "="*55)
    logger.info("  Resultados no TESTE")
    logger.info("="*55)
    m_f1  = evaluate_at_threshold(test_proba, test_true, t_f1,  "Teste (max-F1)")
    m_rec = evaluate_at_threshold(test_proba, test_true, t_rec, f"Teste (recall≥{args.target_recall})")

    # Tabela comparativa
    logger.info(f"\n{'='*65}")
    logger.info("  COMPARAÇÃO DOS THRESHOLDS NO TESTE")
    logger.info(f"{'='*65}")
    logger.info(f"  {'Métrica':<15} {'Max-F1':>12} {'Recall≥' + str(args.target_recall):>18}")
    logger.info(f"  {'Threshold':<15} {t_f1:>12.4f} {t_rec:>18.4f}")
    for k, label in [
        ("roc_auc",   "ROC-AUC"),
        ("pr_auc",    "PR-AUC"),
        ("f1_fraud",  "F1 Fraude"),
        ("precision", "Precisão"),
        ("recall",    "Recall"),
    ]:
        logger.info(f"  {label:<15} {m_f1[k]:>12.4f} {m_rec[k]:>18.4f}")
    tfp_f1  = f"{m_f1['tp']}/{m_f1['fp']}/{m_f1['fn']}"
    tfp_rec = f"{m_rec['tp']}/{m_rec['fp']}/{m_rec['fn']}"
    logger.info(f"  {'TP/FP/FN':<15} {tfp_f1:>12} {tfp_rec:>18}")
    logger.info("="*65)

    # Salvar JSON
    out_json = RESULTS_PATH / "threshold_analysis.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "checkpoint": args.ckpt or "mais recente",
            "threshold_max_f1":     {"threshold": t_f1,  "val": info_f1,  "test": m_f1},
            "threshold_max_recall": {"threshold": t_rec, "val": info_rec, "test": m_rec},
        }, f, indent=2, ensure_ascii=False)
    logger.info(f"\n  Resultados salvos: {out_json}")

    # Gerar plot
    out_png = RESULTS_PATH / "threshold_analysis.png"
    plot_analysis(
        val_proba, val_true,
        test_proba, test_true,
        t_f1, t_rec,
        out_png,
    )

    logger.info("\n✅ Análise concluída!")
    logger.info(f"   Max-F1:         threshold={t_f1:.4f}  →  P={m_f1['precision']:.3f}  R={m_f1['recall']:.3f}  F1={m_f1['f1_fraud']:.3f}")
    logger.info(f"   Recall≥{args.target_recall}:  threshold={t_rec:.4f}  →  P={m_rec['precision']:.3f}  R={m_rec['recall']:.3f}  F1={m_rec['f1_fraud']:.3f}")


if __name__ == "__main__":
    main()