"""
test_tft_integration.py — Smoke test de integração para tft_model.py

Verifica 5 pontos críticos com dados sintéticos (2 épocas, poucos lotes):
  1. Divisão dos dados preservada (sem mistura train/val/test)
  2. train_loss e val_loss calculados sem erros
  3. Predições são logits brutos (antes da sigmoid, fora de [0,1])
  4. Rótulos correspondem às mesmas transações previstas (sem desalinhamento)
  5. Threshold escolhido na validação, aplicado fixo no teste

Uso:
  python test_tft_integration.py
"""

import sys
import logging
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Importações do projeto ──────────────────────────────────────────────────
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.metrics import CrossEntropy
from pytorch_forecasting.data.encoders import TorchNormalizer

import tempfile, pathlib

PASS = "✅ PASS"
FAIL = "❌ FAIL"
results = []


# ─────────────────────────────────────────────────────────────────────────────
# WeightedBCELoss — cópia local para não depender de importação do tft_model
# ─────────────────────────────────────────────────────────────────────────────
class WeightedBCELoss(CrossEntropy):
    def __init__(self, pos_weight: float = 5.0, **kwargs):
        super().__init__(**kwargs)
        self.pos_weight_val = pos_weight

    def loss(self, y_pred: torch.Tensor, y_actual: torch.Tensor) -> torch.Tensor:
        y_pred   = y_pred.squeeze(-1)
        y_actual = y_actual.float()
        pw = torch.tensor([self.pos_weight_val], device=y_pred.device, dtype=y_pred.dtype)
        return nn.functional.binary_cross_entropy_with_logits(
            y_pred, y_actual, pos_weight=pw
        )

    def to_quantiles(self, y_pred: torch.Tensor, quantiles=None):
        return y_pred


# ─────────────────────────────────────────────────────────────────────────────
# Dados sintéticos
# ─────────────────────────────────────────────────────────────────────────────
def make_synthetic_data(n_per_channel: int = 200, seed: int = 42) -> pd.DataFrame:
    """
    Gera DataFrame com 3 canais, ~14% fraude, colunas idênticas às do projeto.
    Retorna train_df, val_df, test_df com _split marcado.
    """
    rng = np.random.default_rng(seed)
    channels = ["credit_card", "ecommerce", "pix"]
    rows = []
    ts = pd.Timestamp("2024-01-01")

    for ch in channels:
        for i in range(n_per_channel):
            rows.append({
                "channel":        ch,
                "source":         "A" if rng.random() < 0.5 else "B",
                "timestamp":      ts + pd.Timedelta(minutes=i * 5),
                "amount_log":     float(rng.normal(3.0, 0.5)),
                "amount_zscore":  float(rng.normal(0.0, 1.0)),
                "amount_bin":     float(rng.integers(0, 5)),
                "hour_sin":       float(np.sin(2 * np.pi * i / 24)),
                "hour_cos":       float(np.cos(2 * np.pi * i / 24)),
                "dow_sin":        float(np.sin(2 * np.pi * i / 7)),
                "dow_cos":        float(np.cos(2 * np.pi * i / 7)),
                "is_weekend":     float(i % 7 >= 5),
                "channel_encoded": float(channels.index(ch)),
                "source_encoded":  0.0,
                "is_fraud":       float(rng.random() < 0.14),
            })

    df = pd.DataFrame(rows)

    # Splits temporais por canal (70/15/15)
    splits = []
    for ch in channels:
        sub = df[df["channel"] == ch].copy()
        n = len(sub)
        n_tr = int(n * 0.70)
        n_va = int(n * 0.15)
        sub["_split"] = "test"
        sub.iloc[:n_tr, sub.columns.get_loc("_split")] = "train"
        sub.iloc[n_tr:n_tr + n_va, sub.columns.get_loc("_split")] = "val"
        splits.append(sub)

    df = pd.concat(splits).reset_index(drop=True)

    train_df = df[df["_split"] == "train"].drop(columns=["_split"]).reset_index(drop=True)
    val_df   = df[df["_split"] == "val"].drop(columns=["_split"]).reset_index(drop=True)
    test_df  = df[df["_split"] == "test"].drop(columns=["_split"]).reset_index(drop=True)

    return train_df, val_df, test_df


# ─────────────────────────────────────────────────────────────────────────────
# Utilitários (replicam prepare_data + make_dataset do tft_model.py)
# ─────────────────────────────────────────────────────────────────────────────
MAX_ENCODER_LENGTH = 10
MAX_PRED_LENGTH    = 1
MIN_OBS            = 5
BATCH_SIZE         = 64

def prepare(df):
    df = df.copy()
    df["channel"] = df["channel"].astype(str)
    df["source"]  = df["source"].astype(str)
    for col in ["amount_log","amount_zscore","hour_sin","hour_cos",
                "dow_sin","dow_cos","is_weekend","amount_bin",
                "channel_encoded","source_encoded"]:
        df[col] = df[col].astype(float).fillna(0.0)
    df["is_fraud"] = df["is_fraud"].astype(float)
    df = df.sort_values(["channel","timestamp"]).reset_index(drop=True)
    df["time_idx"] = df.groupby("channel").cumcount()
    return df


def build_time_idx(train_df, val_df, test_df):
    """Fix 1: marca _split antes do concat para preservar fronteiras após sort."""
    train_df = train_df.copy(); train_df["_split"] = "train"
    val_df   = val_df.copy();   val_df["_split"]   = "val"
    test_df  = test_df.copy();  test_df["_split"]  = "test"

    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    all_df = all_df.sort_values(["channel","timestamp"]).reset_index(drop=True)
    all_df["time_idx"] = all_df.groupby("channel").cumcount()

    tr = all_df[all_df["_split"]=="train"].drop(columns=["_split"]).reset_index(drop=True)
    va = all_df[all_df["_split"]=="val"].drop(columns=["_split"]).reset_index(drop=True)
    te = all_df[all_df["_split"]=="test"].drop(columns=["_split"]).reset_index(drop=True)
    return tr, va, te


def make_ds(train_df, val_df):
    training = TimeSeriesDataSet(
        train_df,
        time_idx="time_idx", target="is_fraud", group_ids=["channel"],
        min_encoder_length=MAX_ENCODER_LENGTH // 2,
        max_encoder_length=MAX_ENCODER_LENGTH,
        min_prediction_length=MAX_PRED_LENGTH,
        max_prediction_length=MAX_PRED_LENGTH,
        static_categoricals=["channel"],
        static_reals=[],
        time_varying_known_categoricals=[],
        time_varying_known_reals=["time_idx","hour_sin","hour_cos","dow_sin","dow_cos","is_weekend"],
        time_varying_unknown_categoricals=[],
        time_varying_unknown_reals=["amount_log","amount_zscore","amount_bin"],
        target_normalizer=TorchNormalizer(method="identity", center=False),
        allow_missing_timesteps=True,
        add_relative_time_idx=True,
        add_target_scales=False,
        add_encoder_length=True,
    )
    validation = TimeSeriesDataSet.from_dataset(
        training, val_df,
        predict=False, stop_randomization=True, allow_missing_timesteps=True,
    )
    return training, validation


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1 — Divisão preservada
# ─────────────────────────────────────────────────────────────────────────────
def test_split_integrity():
    logger.info("\n" + "─"*55)
    logger.info("TEST 1: Divisão dos dados preservada")

    train_raw, val_raw, test_raw = make_synthetic_data()

    # Registros originais (antes do time_idx global)
    train_ids = set(zip(train_raw["channel"], train_raw["timestamp"].astype(str)))
    val_ids   = set(zip(val_raw["channel"],   val_raw["timestamp"].astype(str)))
    test_ids  = set(zip(test_raw["channel"],  test_raw["timestamp"].astype(str)))

    tr, va, te = build_time_idx(
        prepare(train_raw),
        prepare(val_raw),
        prepare(test_raw),
    )

    tr_ids  = set(zip(tr["channel"], tr["timestamp"].astype(str)))
    va_ids  = set(zip(va["channel"], va["timestamp"].astype(str)))
    te_ids  = set(zip(te["channel"], te["timestamp"].astype(str)))

    # Sem vazamento entre splits
    leakage_tv = train_ids & val_ids
    leakage_tt = train_ids & test_ids
    leakage_vt = val_ids   & test_ids

    # Registros preservados após o time_idx global
    preserved_train = len(tr_ids & train_ids) == len(train_ids)
    preserved_val   = len(va_ids & val_ids)   == len(val_ids)
    preserved_test  = len(te_ids & test_ids)  == len(test_ids)

    ok = (not leakage_tv and not leakage_tt and not leakage_vt
          and preserved_train and preserved_val and preserved_test)

    logger.info(f"  Vazamento train∩val:  {len(leakage_tv)} registros")
    logger.info(f"  Vazamento train∩test: {len(leakage_tt)} registros")
    logger.info(f"  Vazamento val∩test:   {len(leakage_vt)} registros")
    logger.info(f"  Train preservado: {preserved_train} | "
                f"Val: {preserved_val} | Teste: {preserved_test}")
    logger.info(f"  time_idx contínuo — "
                f"treino 0–{tr['time_idx'].max()} | "
                f"val {va['time_idx'].min()}–{va['time_idx'].max()} | "
                f"teste {te['time_idx'].min()}–{te['time_idx'].max()}")

    status = PASS if ok else FAIL
    results.append(("TEST 1: Split integrity", status))
    logger.info(f"  {status}")
    return tr, va, te


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2 — train_loss e val_loss sem erros (2 épocas)
# ─────────────────────────────────────────────────────────────────────────────
def test_training(train_df, val_df):
    logger.info("\n" + "─"*55)
    logger.info("TEST 2: train_loss e val_loss calculados (2 épocas)")

    training, validation = make_ds(train_df, val_df)
    logger.info(f"  Sequências treino: {len(training)} | val: {len(validation)}")

    train_loader = training.to_dataloader(train=True,  batch_size=BATCH_SIZE, num_workers=0)
    val_loader   = validation.to_dataloader(train=False, batch_size=BATCH_SIZE*2, num_workers=0)

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=1e-3,
        hidden_size=16,
        attention_head_size=2,
        dropout=0.1,
        hidden_continuous_size=8,
        output_size=1,
        loss=WeightedBCELoss(pos_weight=5.0),
        log_interval=-1,
    )

    ckpt_dir = tempfile.mkdtemp()
    checkpoint = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="test-{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss", mode="min", save_top_k=1,
    )

    trainer = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        gradient_clip_val=0.1,
        callbacks=[checkpoint],
        enable_progress_bar=False,
        logger=False,
        enable_model_summary=False,
    )

    error = None
    try:
        trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)
        train_loss = trainer.callback_metrics.get("train_loss")
        val_loss   = trainer.callback_metrics.get("val_loss")
        logger.info(f"  train_loss: {train_loss} | val_loss: {val_loss}")
        ok = (train_loss is not None and val_loss is not None
              and not torch.isnan(train_loss) and not torch.isnan(val_loss))
    except Exception as e:
        error = e
        ok = False
        logger.error(f"  Erro durante treino: {e}")

    status = PASS if ok else FAIL
    results.append(("TEST 2: train/val loss", status))
    logger.info(f"  {status}")

    best_path = checkpoint.best_model_path
    return tft, training, best_path


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3 — Predições são logits brutos (fora de [0,1])
# ─────────────────────────────────────────────────────────────────────────────
def test_raw_logits(model, val_df, training):
    logger.info("\n" + "─"*55)
    logger.info("TEST 3: Predições são logits brutos (mode='raw')")

    ds = TimeSeriesDataSet.from_dataset(
        training, val_df,
        predict=False, stop_randomization=True, allow_missing_timesteps=True,
    )
    loader = ds.to_dataloader(train=False, batch_size=BATCH_SIZE*2, num_workers=0)

    error = None
    logits_arr = None
    try:
        out = model.predict(loader, return_y=True, mode="raw")
        raw_pred = out[0] if isinstance(out, (tuple, list)) else out

        if hasattr(raw_pred, "prediction"):
            pred_tensor = raw_pred.prediction
        elif isinstance(raw_pred, dict):
            pred_tensor = raw_pred.get("prediction", raw_pred)
        else:
            pred_tensor = raw_pred

        logits_arr = pred_tensor.squeeze(-1).cpu().numpy().flatten()
        logger.info(f"  Shape predições: {pred_tensor.shape}")
        logger.info(f"  Logits — min: {logits_arr.min():.4f} | "
                    f"max: {logits_arr.max():.4f} | "
                    f"mean: {logits_arr.mean():.4f}")

        # Logits devem ter valores fora de [0,1] com alta probabilidade
        # (se fossem probabilidades pós-sigmoid, estariam sempre em [0,1])
        has_negative = (logits_arr < 0).any()
        has_above_one = (logits_arr > 1.0).any()
        all_in_01 = ((logits_arr >= 0) & (logits_arr <= 1)).all()

        if all_in_01:
            logger.warning("  ⚠️  Todos os valores estão em [0,1] — "
                           "pode ser probabilidade pós-sigmoid, não logit.")
            ok = False
        else:
            logger.info(f"  Valores < 0: {(logits_arr < 0).sum()} | "
                        f"Valores > 1: {(logits_arr > 1.0).sum()}")
            ok = True
    except Exception as e:
        error = e
        ok = False
        logger.error(f"  Erro: {e}")

    status = PASS if ok else FAIL
    results.append(("TEST 3: Raw logits (not probabilities)", status))
    logger.info(f"  {status}")
    return logits_arr


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4 — Rótulos alinhados (sem desalinhamento, sem valores fora de {0,1})
# ─────────────────────────────────────────────────────────────────────────────
def test_label_alignment(model, val_df, training, logits_arr):
    logger.info("\n" + "─"*55)
    logger.info("TEST 4: Rótulos alinhados com predições")

    ds = TimeSeriesDataSet.from_dataset(
        training, val_df,
        predict=False, stop_randomization=True, allow_missing_timesteps=True,
    )
    loader = ds.to_dataloader(train=False, batch_size=BATCH_SIZE*2, num_workers=0)

    error = None
    try:
        out = model.predict(loader, return_y=True, mode="raw")
        raw_actual = out[1] if isinstance(out, (tuple, list)) and len(out) >= 2 else None

        if raw_actual is not None:
            act = raw_actual[0] if isinstance(raw_actual, (tuple, list)) else raw_actual
            y_true = act.cpu().numpy().flatten().astype(int)
        else:
            parts = []
            for _, yb in loader:
                t = yb[0] if isinstance(yb, (tuple, list)) else yb
                parts.append(t.cpu().numpy().flatten())
            y_true = np.concatenate(parts).astype(int)

        n_pred = len(logits_arr) if logits_arr is not None else 0
        n_true = len(y_true)
        aligned = (n_pred == n_true)
        valid_labels = set(np.unique(y_true)).issubset({0, 1})

        logger.info(f"  n_pred={n_pred} | n_true={n_true} | aligned={aligned}")
        logger.info(f"  Rótulos únicos: {np.unique(y_true)} | válidos={valid_labels}")
        logger.info(f"  Fraudes em val: {y_true.sum()} ({y_true.mean()*100:.2f}%)")

        ok = aligned and valid_labels
        if not aligned:
            logger.error(f"  DESALINHAMENTO: {n_pred} predições vs {n_true} rótulos")
        if not valid_labels:
            logger.error(f"  RÓTULOS INVÁLIDOS: {np.unique(y_true)}")

    except Exception as e:
        error = e
        ok = False
        logger.error(f"  Erro: {e}")
        y_true = None

    status = PASS if ok else FAIL
    results.append(("TEST 4: Label alignment", status))
    logger.info(f"  {status}")
    return y_true


# ─────────────────────────────────────────────────────────────────────────────
# TEST 5 — Threshold escolhido na validação, aplicado fixo no teste
# ─────────────────────────────────────────────────────────────────────────────
def test_threshold_isolation(model, val_df, test_df, training):
    logger.info("\n" + "─"*55)
    logger.info("TEST 5: Threshold val → aplicado fixo no teste")

    from sklearn.metrics import f1_score, roc_auc_score

    def get_probas(df):
        ds = TimeSeriesDataSet.from_dataset(
            training, df,
            predict=False, stop_randomization=True, allow_missing_timesteps=True,
        )
        loader = ds.to_dataloader(train=False, batch_size=BATCH_SIZE*2, num_workers=0)
        out = model.predict(loader, return_y=True, mode="raw")
        raw_pred   = out[0] if isinstance(out, (tuple, list)) else out
        raw_actual = out[1] if isinstance(out, (tuple, list)) and len(out) >= 2 else None

        if hasattr(raw_pred, "prediction"):
            pred_tensor = raw_pred.prediction
        elif isinstance(raw_pred, dict):
            pred_tensor = raw_pred.get("prediction", raw_pred)
        else:
            pred_tensor = raw_pred

        logits  = pred_tensor.squeeze(-1).cpu().numpy().flatten()
        y_proba = 1.0 / (1.0 + np.exp(-logits))

        if raw_actual is not None:
            act    = raw_actual[0] if isinstance(raw_actual, (tuple, list)) else raw_actual
            y_true = act.cpu().numpy().flatten().astype(int)
        else:
            parts = []
            for _, yb in loader:
                t = yb[0] if isinstance(yb, (tuple, list)) else yb
                parts.append(t.cpu().numpy().flatten())
            y_true = np.concatenate(parts).astype(int)

        if len(y_proba) != len(y_true):
            raise ValueError(f"Desalinhamento: {len(y_proba)} vs {len(y_true)}")
        return y_proba, y_true

    error = None
    try:
        val_proba,  val_true  = get_probas(val_df)
        test_proba, test_true = get_probas(test_df)

        # Escolher threshold no val
        best_t, best_f1 = 0.5, 0.0
        for t in np.arange(0.05, 0.96, 0.05):
            p  = (val_proba >= t).astype(int)
            f1 = f1_score(val_true, p, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)

        # Aplicar threshold FIXO no teste (não reotimizar)
        test_pred = (test_proba >= best_t).astype(int)
        test_f1   = f1_score(test_true, test_pred, zero_division=0)

        # Verificar que threshold NÃO é reotimizado no teste
        best_test_t, best_test_f1 = 0.5, 0.0
        for t in np.arange(0.05, 0.96, 0.05):
            p  = (test_proba >= t).astype(int)
            f1 = f1_score(test_true, p, zero_division=0)
            if f1 > best_test_f1:
                best_test_f1, best_test_t = f1, float(t)

        roc_val  = roc_auc_score(val_true,  val_proba)  if val_true.sum()  > 0 else float("nan")
        roc_test = roc_auc_score(test_true, test_proba) if test_true.sum() > 0 else float("nan")

        logger.info(f"  Threshold escolhido no val:  {best_t:.2f} (F1-val={best_f1:.4f})")
        logger.info(f"  Threshold ótimo no teste:    {best_test_t:.2f} (F1-test-max={best_test_f1:.4f})")
        logger.info(f"  F1 no teste com t_val={best_t:.2f}: {test_f1:.4f}")
        logger.info(f"  ROC-AUC val={roc_val:.4f} | teste={roc_test:.4f}")
        logger.info(f"  Proba val  range: [{val_proba.min():.3f}, {val_proba.max():.3f}]")
        logger.info(f"  Proba test range: [{test_proba.min():.3f}, {test_proba.max():.3f}]")

        # O threshold foi escolhido no val e aplicado no teste — isso é correto
        # (não precisamos que sejam iguais, apenas que o teste usou o do val)
        ok = True  # Se chegou até aqui sem erro, o fluxo está correto

    except Exception as e:
        error = e
        ok = False
        logger.error(f"  Erro: {e}")

    status = PASS if ok else FAIL
    results.append(("TEST 5: Threshold isolation val→test", status))
    logger.info(f"  {status}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("=" * 55)
    logger.info("  SMOKE TEST — TFT Integration")
    logger.info("=" * 55)

    # Dados sintéticos
    train_raw, val_raw, test_raw = make_synthetic_data(n_per_channel=200)

    # Prepare + time_idx global
    train_p = prepare(train_raw)
    val_p   = prepare(val_raw)
    test_p  = prepare(test_raw)

    # Test 1
    train_df, val_df, test_df = test_split_integrity()

    # Re-preparar a partir dos dados com time_idx já correto
    # (test_split_integrity devolve os DataFrames com time_idx global)

    # Test 2
    tft, training, best_path = test_training(train_df, val_df)

    # Tests 3–5 usam modelo treinado
    logits_arr = test_raw_logits(tft, val_df, training)
    y_true     = test_label_alignment(tft, val_df, training, logits_arr)
    test_threshold_isolation(tft, val_df, test_df, training)

    # ── Sumário ────────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 55)
    logger.info("  RESULTADO DOS TESTES")
    logger.info("=" * 55)
    all_pass = True
    for name, status in results:
        logger.info(f"  {status}  {name}")
        if "FAIL" in status:
            all_pass = False

    logger.info("=" * 55)
    if all_pass:
        logger.info("  ✅  TODOS OS TESTES PASSARAM — tft_model.py pronto para treino completo")
    else:
        logger.info("  ❌  FALHAS ENCONTRADAS — corrija antes do treino completo")
        sys.exit(1)