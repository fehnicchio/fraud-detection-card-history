"""
tft_model.py — Temporal Fusion Transformer para detecção de fraude
Usa pytorch-forecasting 1.8.0 + pytorch-lightning 2.6.5

Arquitetura:
  - group_id = channel (credit_card, ecommerce, pix)
  - time_idx = índice temporal por canal
  - target   = is_fraud (binário → tratado como regressão + threshold)
  - static categoricals: channel, source
  - time-varying known:  hour_sin, hour_cos, dow_sin, dow_cos, is_weekend
  - time-varying unknown: amount_log, amount_zscore, amount_bin
"""

import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# ── imports de lightning ────────────────────────────────────────────────────
# Usar APENAS lightning.pytorch para evitar conflito com pytorch_lightning
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from pytorch_forecasting import (
    TemporalFusionTransformer,
    TimeSeriesDataSet,
)
from pytorch_forecasting.metrics import CrossEntropy
from pytorch_forecasting.data.encoders import TorchNormalizer
import torch.nn as nn
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Loss customizada: BCE com peso para classe positiva
# ─────────────────────────────────────────────
class WeightedBCELoss(CrossEntropy):
    """
    CrossEntropy do pytorch-forecasting não aceita `weight` no construtor.
    Esta subclasse sobrescreve o loss_fn para usar BCEWithLogitsLoss com
    pos_weight, penalizando mais os falsos negativos (fraude não detectada).
    pos_weight=5.0 → fraude tem 5x mais peso que transação normal.
    """

    def __init__(self, pos_weight: float = 5.0, **kwargs):
        super().__init__(**kwargs)
        self.pos_weight_val = pos_weight

    def loss(self, y_pred: torch.Tensor, y_actual: torch.Tensor) -> torch.Tensor:
        # y_pred: logits shape (batch, 1) ou (batch,)
        # y_actual: labels 0/1 shape (batch,)
        y_pred   = y_pred.squeeze(-1)
        y_actual = y_actual.float()
        pw = torch.tensor([self.pos_weight_val], device=y_pred.device, dtype=y_pred.dtype)
        return nn.functional.binary_cross_entropy_with_logits(
            y_pred, y_actual, pos_weight=pw
        )

    def to_quantiles(self, y_pred: torch.Tensor, quantiles=None):
        """
        Override necessário para compatibilidade com o pipeline de redução do
        pytorch-forecasting quando output_size=1 (classificação binária).
        Retorna o logit diretamente sem transformação de quantis.
        """
        return y_pred


# ─────────────────────────────────────────────
# Configurações
# ─────────────────────────────────────────────
DATA_PATH    = Path("data/processed/unified/")
RESULTS_PATH = Path("results/")
CKPT_PATH    = Path("results/tft_checkpoints/")
RESULTS_PATH.mkdir(exist_ok=True)
CKPT_PATH.mkdir(exist_ok=True)

# Hiperparâmetros
MAX_ENCODER_LENGTH = 48    # janela maior → TFT captura padrões temporais mais longos
MAX_PRED_LENGTH    = 1     # prever 1 passo à frente
MIN_OBS            = 5     # mínimo de observações por grupo para criar sequência
BATCH_SIZE         = 256
MAX_EPOCHS         = 50
PATIENCE           = 8     # early stopping
HIDDEN_SIZE        = 128   # aumentado: mais capacidade para 3 canais com 160k registros
ATTENTION_HEADS    = 4
DROPOUT            = 0.2
LEARNING_RATE      = 1e-3


# ─────────────────────────────────────────────
# 1. Preparar dados para o TFT
# ─────────────────────────────────────────────
def prepare_data(df: pd.DataFrame, label: str = "") -> pd.DataFrame:
    """
    Prepara DataFrame para o TimeSeriesDataSet:
    - Adiciona time_idx por grupo (channel)
    - Garante tipos corretos
    - Remove grupos com poucas observações
    """
    df = df.copy()

    # Garantir que channel e source sejam strings (categorical)
    df["channel"] = df["channel"].astype(str)
    df["source"]  = df["source"].astype(str)

    # Garantir que features numéricas existam e sejam float
    num_cols = [
        "amount_log", "amount_zscore",
        "hour_sin", "hour_cos",
        "dow_sin", "dow_cos",
        "is_weekend",
    ]
    for col in num_cols:
        if col not in df.columns:
            logger.warning(f"  Coluna ausente: {col} — preenchida com 0")
            df[col] = 0.0
        df[col] = df[col].astype(float).fillna(0.0)

    # channel_encoded e source_encoded (features extras)
    for col in ["channel_encoded", "source_encoded", "amount_bin"]:
        if col in df.columns:
            df[col] = df[col].astype(float).fillna(0.0)
        else:
            df[col] = 0.0

    # target como float (TFT trata como regressão, usamos threshold depois)
    df["is_fraud"] = df["is_fraud"].astype(float)

    # Ordenar por canal + timestamp antes de criar time_idx
    df = df.sort_values(["channel", "timestamp"]).reset_index(drop=True)

    # time_idx: índice inteiro sequencial por grupo
    df["time_idx"] = df.groupby("channel").cumcount()

    # Remover grupos com menos de MIN_OBS + MAX_ENCODER_LENGTH observações
    min_needed = MIN_OBS + MAX_ENCODER_LENGTH + MAX_PRED_LENGTH
    counts = df.groupby("channel")["time_idx"].count()
    valid  = counts[counts >= min_needed].index.tolist()
    removed = [c for c in counts.index if c not in valid]
    if removed:
        logger.warning(f"  Grupos removidos (poucas obs): {removed}")
    df = df[df["channel"].isin(valid)].reset_index(drop=True)

    logger.info(f"  {label}: {len(df):,} registros | "
                f"Grupos: {df['channel'].unique().tolist()} | "
                f"Fraudes: {df['is_fraud'].mean()*100:.2f}%")

    return df


# ─────────────────────────────────────────────
# 2. Criar TimeSeriesDataSet
# ─────────────────────────────────────────────
def make_dataset(
    train_df: pd.DataFrame,
    val_df:   pd.DataFrame,
) -> tuple:
    """
    Cria TimeSeriesDataSet de treino e validação.
    """
    training = TimeSeriesDataSet(
        train_df,
        time_idx            = "time_idx",
        target              = "is_fraud",
        group_ids           = ["channel"],

        # Janelas
        min_encoder_length  = MAX_ENCODER_LENGTH // 2,
        max_encoder_length  = MAX_ENCODER_LENGTH,
        min_prediction_length = MAX_PRED_LENGTH,
        max_prediction_length = MAX_PRED_LENGTH,

        # Features estáticas (não mudam no tempo para o grupo)
        static_categoricals = ["channel"],
        static_reals        = [],

        # Features que variam no tempo e são conhecidas no futuro
        time_varying_known_categoricals  = [],
        time_varying_known_reals         = [
            "time_idx",
            "hour_sin", "hour_cos",
            "dow_sin", "dow_cos",
            "is_weekend",
        ],

        # Features que variam no tempo e são desconhecidas no futuro
        time_varying_unknown_categoricals = [],
        time_varying_unknown_reals        = [
            "amount_log",
            "amount_zscore",
            "amount_bin",
        ],

        # Para target binário (is_fraud ∈ {0,1}), NÃO normalizar o target.
        # GroupNormalizer com softplus distorce os valores e impede classificação.
        # TorchNormalizer(method="identity") passa o valor sem transformação.
        target_normalizer   = TorchNormalizer(method="identity", center=False),

        # Permitir predição para qualquer ponto (não apenas o fim)
        allow_missing_timesteps = True,
        add_relative_time_idx   = True,
        add_target_scales       = False,   # desativar: irrelevante para binário
        add_encoder_length      = True,
    )

    # CORREÇÃO: predict=False gera todas as janelas deslizantes do val_df.
    # predict=True criava apenas 1 sequência por canal (3 total) — insuficiente
    # para o EarlyStopping ter sinal real.
    validation = TimeSeriesDataSet.from_dataset(
        training,
        val_df,
        predict             = False,
        stop_randomization  = True,
        allow_missing_timesteps = True,
    )

    logger.info(f"  Dataset treino:      {len(training):,} sequências")
    logger.info(f"  Dataset validação:   {len(validation):,} sequências")

    return training, validation


# ─────────────────────────────────────────────
# 3. Criar e Treinar o TFT
# ─────────────────────────────────────────────
def train_tft(
    training:   TimeSeriesDataSet,
    validation: TimeSeriesDataSet,
) -> tuple:
    """Constrói, treina e retorna o TFT + trainer."""

    # DataLoaders
    train_loader = training.to_dataloader(
        train       = True,
        batch_size  = BATCH_SIZE,
        num_workers = 0,
    )
    val_loader = validation.to_dataloader(
        train       = False,
        batch_size  = BATCH_SIZE * 2,
        num_workers = 0,
    )

    # Modelo TFT
    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate          = LEARNING_RATE,
        hidden_size            = HIDDEN_SIZE,
        attention_head_size    = ATTENTION_HEADS,
        dropout                = DROPOUT,
        hidden_continuous_size = 32,
        # output_size=1: um único logit por amostra (classificação binária).
        # Sem isso, pytorch-forecasting usa output_size=7 (quantis) por padrão.
        output_size            = 1,
        # WeightedBCELoss: BCE binária com pos_weight=5 para equilibrar fraude (~14%)
        loss                   = WeightedBCELoss(pos_weight=8.0),
        log_interval           = 10,
        reduce_on_plateau_patience = 4,
    )
    logger.info(f"  Parâmetros TFT: {tft.hparams}")
    n_params = sum(p.numel() for p in tft.parameters() if p.requires_grad)
    logger.info(f"  Parâmetros treináveis: {n_params:,}")

    # Callbacks
    early_stop = EarlyStopping(
        monitor  = "val_loss",
        patience = PATIENCE,
        mode     = "min",
        verbose  = True,
    )
    checkpoint = ModelCheckpoint(
        dirpath    = str(CKPT_PATH),
        filename   = "tft-{epoch:02d}-{val_loss:.4f}",
        monitor    = "val_loss",
        mode       = "min",
        save_top_k = 1,
    )

    # Trainer — usa lightning.pytorch (importado como pl acima)
    trainer = pl.Trainer(
        max_epochs          = MAX_EPOCHS,
        accelerator         = "gpu" if torch.cuda.is_available() else "cpu",
        devices             = 1,
        gradient_clip_val   = 0.1,
        callbacks           = [early_stop, checkpoint],
        enable_progress_bar = True,
        logger              = False,
        enable_model_summary = False,
    )

    logger.info(f"\n⏳ Treinando TFT: max {MAX_EPOCHS} épocas "
                f"| patience={PATIENCE} | hidden={HIDDEN_SIZE}")
    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # ── Carregar melhor checkpoint ──────────────────────────────────────────
    # CORREÇÃO: load_from_checkpoint em pytorch-forecasting 1.x + lightning 2.x
    # pode retornar um wrapper que não é LightningModule → fallback via state_dict
    best_path = checkpoint.best_model_path
    logger.info(f"  Melhor checkpoint: {best_path}")

    best_tft = None
    if best_path:
        try:
            candidate = TemporalFusionTransformer.load_from_checkpoint(best_path)
            if isinstance(candidate, pl.LightningModule):
                best_tft = candidate
            else:
                raise TypeError(f"Tipo inesperado: {type(candidate)}")
        except Exception as e:
            logger.warning(f"  load_from_checkpoint falhou ({e}), "
                           f"carregando via state_dict...")
            ckpt = torch.load(best_path, map_location="cpu")
            tft.load_state_dict(ckpt["state_dict"])
            best_tft = tft

    if best_tft is None:
        logger.warning("  Nenhum checkpoint salvo — usando modelo do último epoch.")
        best_tft = tft

    return best_tft, trainer


# ─────────────────────────────────────────────
# 4. Avaliação
# ─────────────────────────────────────────────
def _get_probas(
    model:      TemporalFusionTransformer,
    df:         pd.DataFrame,
    training:   TimeSeriesDataSet,
) -> tuple[np.ndarray, np.ndarray]:
    """Retorna (y_proba, y_true) para um DataFrame alinhado com o training dataset."""
    ds = TimeSeriesDataSet.from_dataset(
        training,
        df,
        predict             = False,
        stop_randomization  = True,
        allow_missing_timesteps = True,
    )
    loader = ds.to_dataloader(train=False, batch_size=BATCH_SIZE * 2, num_workers=0)

    # mode="raw": garante logits sem nenhuma transformação da loss.
    # mode="prediction" pode aplicar to_prediction() da CrossEntropy (sigmoid interno).
    out = model.predict(loader, return_y=True, mode="raw")
    if isinstance(out, (tuple, list)):
        raw_pred   = out[0]
        raw_actual = out[1] if len(out) >= 2 else None
    else:
        raw_pred, raw_actual = out, None

    # Extrair tensor de predições brutas (logits com output_size=1)
    if hasattr(raw_pred, "prediction"):
        pred_tensor = raw_pred.prediction
    elif isinstance(raw_pred, dict):
        pred_tensor = raw_pred.get("prediction", raw_pred)
    else:
        pred_tensor = raw_pred

    logits  = pred_tensor.squeeze(-1).cpu().numpy().flatten()
    logger.info(f"  _get_probas: logits shape={pred_tensor.shape} "
                f"min={logits.min():.3f} max={logits.max():.3f} "
                f"mean={logits.mean():.3f}")
    y_proba = 1.0 / (1.0 + np.exp(-logits))   # sigmoid: logits → probabilidades

    # Extrair labels reais
    if raw_actual is not None:
        act    = raw_actual[0] if isinstance(raw_actual, (tuple, list)) else raw_actual
        y_true = act.cpu().numpy().flatten().astype(int)
    else:
        parts = []
        for _, yb in loader:
            t = yb[0] if isinstance(yb, (tuple, list)) else yb
            parts.append(t.cpu().numpy().flatten())
        y_true = np.concatenate(parts).astype(int)

    # Verificação explícita de alinhamento — truncamento silencioso esconde bugs
    if len(y_proba) != len(y_true):
        raise ValueError(
            f"Desalinhamento entre predições e labels: "
            f"y_proba={len(y_proba)}, y_true={len(y_true)}. "
            f"Verifique se o dataloader está gerando sequências corretamente."
        )

    unique_labels = np.unique(y_true)
    if not set(unique_labels).issubset({0, 1}):
        raise ValueError(f"y_true contém valores inesperados: {unique_labels}")

    logger.info(f"  _get_probas: {len(y_proba):,} amostras | "
                f"Fraudes: {y_true.sum():,} ({y_true.mean()*100:.2f}%) | "
                f"Prob range: [{y_proba.min():.3f}, {y_proba.max():.3f}]")

    return y_proba, y_true


def evaluate_tft(
    model:    TemporalFusionTransformer,
    val_df:   pd.DataFrame,
    test_df:  pd.DataFrame,
    training: TimeSeriesDataSet,
) -> dict:
    """
    Gera predições e calcula métricas.
    Threshold escolhido no val_df; métricas finais no test_df.
    """

    # ── Escolher threshold no conjunto de validação ────────────────────────
    logger.info("  Buscando threshold no conjunto de validação...")
    val_proba, val_true = _get_probas(model, val_df, training)
    logger.info(f"  Val: {len(val_proba):,} amostras | "
                f"Fraudes: {val_true.sum():,} ({val_true.mean()*100:.2f}%)")

    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.05, 0.96, 0.05):
        p  = (val_proba >= t).astype(int)
        f1 = f1_score(val_true, p, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    logger.info(f"  Threshold escolhido no val: {best_t:.2f} (F1-val={best_f1:.4f})")

    # ── Avaliar no conjunto de teste com threshold fixo ───────────────────
    logger.info("  Avaliando no conjunto de teste...")
    y_proba, y_true = _get_probas(model, test_df, training)

    n = len(y_proba)
    logger.info(f"  Teste: {n:,} amostras | "
                f"Fraudes: {y_true.sum():,} ({y_true.mean()*100:.2f}%)")

    # ── Métricas ───────────────────────────────────────────────────────────
    roc_auc = roc_auc_score(y_true, y_proba)
    pr_auc  = average_precision_score(y_true, y_proba)

    y_pred = (y_proba >= best_t).astype(int)
    logger.info(f"  Threshold aplicado: {best_t:.2f}")

    report = classification_report(
        y_true, y_pred,
        target_names=["Normal", "Anomalia"],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    f1_macro  = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_fraud  = report["Anomalia"]["f1-score"]
    precision = report["Anomalia"]["precision"]
    recall    = report["Anomalia"]["recall"]
    accuracy  = report["accuracy"]

    logger.info(f"\n{'='*55}")
    logger.info(f"  TFT — RESULTADOS")
    logger.info(f"{'='*55}")
    logger.info(f"  ROC-AUC:        {roc_auc:.4f}")
    logger.info(f"  PR-AUC:         {pr_auc:.4f}")
    logger.info(f"  F1 Macro:       {f1_macro:.4f}")
    logger.info(f"  F1 Anomalia:    {f1_fraud:.4f}")
    logger.info(f"  Precision Frd:  {precision:.4f}")
    logger.info(f"  Recall Frd:     {recall:.4f}")
    logger.info(f"  Accuracy:       {accuracy:.4f}")
    logger.info(f"  Confusão:       TP={tp} FP={fp} FN={fn} TN={tn}")

    return {
        "model":           "TFT",
        "roc_auc":         round(float(roc_auc), 4),
        "pr_auc":          round(float(pr_auc), 4),
        "f1_macro":        round(float(f1_macro), 4),
        "f1_anomalia":     round(float(f1_fraud), 4),
        "precision_fraud": round(float(precision), 4),
        "recall_fraud":    round(float(recall), 4),
        "accuracy":        round(float(accuracy), 4),
        "threshold":       round(best_t, 2),
        "tp": int(tp), "fp": int(fp),
        "fn": int(fn), "tn": int(tn),
        "config": {
            "max_encoder_length": MAX_ENCODER_LENGTH,
            "hidden_size":        HIDDEN_SIZE,
            "attention_heads":    ATTENTION_HEADS,
            "dropout":            DROPOUT,
            "epochs_trained":     "early_stop",
        },
    }


# ─────────────────────────────────────────────
# 5. Tabela comparativa final
# ─────────────────────────────────────────────
def update_comparison(tft_metrics: dict):
    """Adiciona resultado do TFT ao baseline_comparison.json existente."""
    comp_path = RESULTS_PATH / "baseline_comparison.json"

    if comp_path.exists():
        with open(comp_path, "r", encoding="utf-8") as f:
            comparison = json.load(f)
    else:
        comparison = {"models": []}

    # Remover entrada TFT anterior se existir
    comparison["models"] = [
        m for m in comparison["models"] if m["model"] != "TFT"
    ]
    comparison["models"].append(tft_metrics)

    with open(comp_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)

    logger.info(f"\n✅ Comparação atualizada: {comp_path}")

    # Imprimir tabela final
    logger.info(f"\n{'='*80}")
    logger.info("  TABELA FINAL — TODOS OS MODELOS")
    logger.info(f"{'='*80}")
    header = (f"{'Modelo':<22} {'ROC-AUC':>8} {'PR-AUC':>8} "
              f"{'Precision':>10} {'Recall':>8} {'F1 Fraud':>9}")
    logger.info(header)
    logger.info("-" * 80)
    for r in comparison["models"]:
        roc = f"{r['roc_auc']:.4f}" if r.get("roc_auc") else "  N/A  "
        prc = f"{r['pr_auc']:.4f}"  if r.get("pr_auc")  else "  N/A  "
        logger.info(
            f"{r['model']:<22} {roc:>8} {prc:>8} "
            f"{r['precision_fraud']:>10.4f} "
            f"{r['recall_fraud']:>8.4f} "
            f"{r['f1_anomalia']:>9.4f}"
        )
    logger.info("=" * 80)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("=" * 55)
    logger.info("  TEMPORAL FUSION TRANSFORMER — Detecção de Fraude")
    logger.info("=" * 55)
    logger.info(f"  Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")

    # ── Carregar dados ──────────────────────────────────────
    if not (DATA_PATH / "train_unified.csv").exists():
        logger.error("Dataset não encontrado. Rode: python src/data/unified_schema.py")
        raise SystemExit(1)

    logger.info("\n[1/5] Carregando dados...")
    train_df = pd.read_csv(DATA_PATH / "train_unified.csv")
    val_df   = pd.read_csv(DATA_PATH / "val_unified.csv")
    test_df  = pd.read_csv(DATA_PATH / "test_unified.csv")

    # ── Preparar dados ─────────────────────────────────────
    logger.info("\n[2/5] Preparando dados para o TFT...")
    train_df = prepare_data(train_df, "Treino")
    val_df   = prepare_data(val_df,   "Val")
    test_df  = prepare_data(test_df,  "Teste")

    # ── Construir time_idx global contínuo por canal ───────────────────────
    # train → val → test encadeados; time_idx nunca reinicia dentro do canal.
    # IMPORTANTE: marcar o split ANTES do concat para não perder as fronteiras
    # originais ao ordenar por (channel, timestamp).
    train_df["_split"] = "train"
    val_df["_split"]   = "val"
    test_df["_split"]  = "test"

    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    all_df = all_df.sort_values(["channel", "timestamp"]).reset_index(drop=True)
    all_df["time_idx"] = all_df.groupby("channel").cumcount()

    # Recuperar splits pela coluna _split (não por posição global que mudou)
    train_df = all_df[all_df["_split"] == "train"].drop(columns=["_split"]).reset_index(drop=True)
    val_df   = all_df[all_df["_split"] == "val"].drop(columns=["_split"]).reset_index(drop=True)
    test_df  = all_df[all_df["_split"] == "test"].drop(columns=["_split"]).reset_index(drop=True)

    logger.info(f"  time_idx contínuo: treino 0–{train_df['time_idx'].max():,} | "
                f"val {val_df['time_idx'].min():,}–{val_df['time_idx'].max():,} | "
                f"teste {test_df['time_idx'].min():,}–{test_df['time_idx'].max():,}")

    # ── Criar TimeSeriesDataSet ────────────────────────────────────────────
    # training dataset = train_df; val dataset = val_df (separação limpa)
    logger.info("\n[3/5] Criando TimeSeriesDataSet...")
    training, validation = make_dataset(train_df, val_df)

    # ── Treinar ────────────────────────────────────────────
    logger.info("\n[4/5] Treinando TFT...")
    best_tft, trainer = train_tft(training, validation)

    # ── Avaliar ────────────────────────────────────────────
    # Threshold escolhido no val_df, métricas calculadas no test_df
    logger.info("\n[5/5] Avaliando no conjunto de teste...")
    metrics = evaluate_tft(best_tft, val_df, test_df, training)

    # ── Salvar e comparar ──────────────────────────────────
    metrics_path = RESULTS_PATH / "tft_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logger.info(f"\n✅ Métricas TFT salvas: {metrics_path}")

    update_comparison(metrics)

    logger.info("\n✅ TFT concluído!")
    logger.info("   Próximo: python src/dashboard/app.py")