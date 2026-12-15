"""
tft_model_v3.py — TFT Run 3 para detecção de fraude

Mudanças em relação ao Run 2 (legacy/models/tft_model.py):
  1. amount_log, amount_zscore, amount_bin -> time_varying_KNOWN_reals
     (assim o decoder enxerga o valor da própria transação pontuada)
  2. time_idx removido das features (continua só como índice do dataset)
  3. WeightedBCELoss movida para tft_losses.py

Mudanças desta revisão:
  - Hiperparâmetros por linha de comando. O padrão agora é um modelo menor (hidden 64,
    2 cabeças, hidden_continuous 16), ~4x menos parâmetros e ~2x mais rápido em CPU.
    Para reproduzir o Run 3 publicado: --hidden-size 128 --attention-heads 4 --hidden-continuous-size 32
  - Early stopping e checkpoint pela PR-AUC da validação (antes: val_loss ponderada).
  - --limit-train-batches para encurtar a época (as janelas se sobrepõem: cada transação
    aparece em até 49 janelas por época).
  - --seeds para várias execuções; o relatório traz média e desvio no teste.
  - Avaliação corrigida: cada transação de val/teste é pontuada UMA vez, com histórico
    completo (as últimas transações do split anterior entram como contexto). Antes, as
    primeiras 24 transações de cada canal ficavam de fora e a última era contada 25 vezes.
  - Métricas por canal e por fonte.

Uso (a partir da RAIZ do projeto):
    python src/models/tft_model_v3.py
    python src/models/tft_model_v3.py --max-epochs 1 --limit-train-batches 0.1      # teste rápido
    python src/models/tft_model_v3.py --seeds 42 43 44 --limit-train-batches 0.3
    python src/models/tft_model_v3.py --eval-only "<nome do .ckpt em results/tft_checkpoints_v3>"

Saídas (em --results-dir, padrão results/run3/):
    tft_v3_metrics.json                    métricas + threshold + config
    {val,test}_{proba,true}.npy            scores e rótulos, na ordem de {val,test}_index.csv
    {val,test}_index.csv                   canal, time_idx e fonte de cada score
    feature_stats.json                     estatísticas do z-score usadas neste treino
"""

import argparse
import json
import logging
import shutil
import sys
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
import pandas as pd
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, Subset

from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data.encoders import TorchNormalizer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Importar a classe registra `tft_losses.WeightedBCELoss`, necessária
# para salvar e carregar o checkpoint.
from tft_losses import WeightedBCELoss

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Configurações (padrões; quase todas têm opção na linha de comando)
# ─────────────────────────────────────────────
DATA_PATH    = Path("data/processed/unified/")
RESULTS_PATH = Path("results/run3/")
CKPT_PATH    = Path("results/tft_checkpoints_v3/")

MAX_ENCODER_LENGTH = 48
MAX_PRED_LENGTH    = 1
MIN_OBS            = 5
BATCH_SIZE         = 256
MAX_EPOCHS         = 50
PATIENCE           = 5
HIDDEN_SIZE        = 64
ATTENTION_HEADS    = 2
HIDDEN_CONTINUOUS  = 16
DROPOUT            = 0.2
LEARNING_RATE      = 1e-3
POS_WEIGHT         = 8.0
SEED               = 42

# Features conhecidas no passo de predição (decoder) — inclui o valor da transação
KNOWN_REALS = [
    "hour_sin", "hour_cos",
    "dow_sin", "dow_cos",
    "is_weekend",
    "amount_log", "amount_zscore", "amount_bin",
]


# ─────────────────────────────────────────────
# 1. Dados
# ─────────────────────────────────────────────
def prepare_data(df: pd.DataFrame, label: str = "",
                 encoder_length: int = MAX_ENCODER_LENGTH) -> pd.DataFrame:
    """Tipos, ordenação estável e remoção de grupos curtos."""
    df = df.copy()

    df["channel"] = df["channel"].astype(str)
    df["source"]  = df["source"].astype(str)

    num_cols = [
        "amount_log", "amount_zscore",
        "hour_sin", "hour_cos",
        "dow_sin", "dow_cos",
        "is_weekend",
    ]
    for col in num_cols:
        if col not in df.columns:
            raise SystemExit(f"Coluna ausente no CSV: {col}. Gere os dados de novo "
                             "com python src/data/unified_schema.py")
        df[col] = df[col].astype(float).fillna(0.0)

    for col in ["channel_encoded", "source_encoded", "amount_bin"]:
        if col in df.columns:
            df[col] = df[col].astype(float).fillna(0.0)
        else:
            df[col] = 0.0

    df["is_fraud"] = df["is_fraud"].astype(float)

    df = df.sort_values(["channel", "timestamp"], kind="stable").reset_index(drop=True)
    df["time_idx"] = df.groupby("channel").cumcount()

    min_needed = MIN_OBS + encoder_length + MAX_PRED_LENGTH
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


def load_splits(data_path: Path = DATA_PATH,
                encoder_length: int = MAX_ENCODER_LENGTH) -> tuple:
    """Carrega train/val/test e monta o time_idx global contínuo por canal."""
    data_path = Path(data_path)
    if not (data_path / "train_unified.csv").exists():
        raise SystemExit("Dataset não encontrado. Rode a partir da RAIZ do projeto "
                         "(onde existe a pasta data/).")

    parts = []
    for name in ("train", "val", "test"):
        d = prepare_data(pd.read_csv(data_path / f"{name}_unified.csv"), name, encoder_length)
        d["_split"] = name
        parts.append(d)

    all_df = pd.concat(parts, ignore_index=True)
    # split antes do timestamp: dentro do canal, treino < val < teste mesmo com empates
    order = all_df["_split"].map({"train": 0, "val": 1, "test": 2})
    all_df = (all_df.assign(_order=order)
              .sort_values(["channel", "_order", "timestamp"], kind="stable")
              .drop(columns="_order").reset_index(drop=True))
    all_df["time_idx"] = all_df.groupby("channel").cumcount()

    out = []
    for name in ("train", "val", "test"):
        out.append(all_df[all_df["_split"] == name].drop(columns=["_split"]).reset_index(drop=True))
    return tuple(out)


def make_dataset(train_df: pd.DataFrame, val_df: pd.DataFrame = None,
                 encoder_length: int = MAX_ENCODER_LENGTH) -> tuple:
    """TimeSeriesDataSet do Run 3: valores da transação como 'known', sem time_idx.
    Devolve (training, None); a validação usa build_eval_dataset (pontuação única por linha)."""
    training = TimeSeriesDataSet(
        train_df,
        time_idx            = "time_idx",       # só índice; NÃO é feature
        target              = "is_fraud",
        group_ids           = ["channel"],

        min_encoder_length    = encoder_length // 2,
        max_encoder_length    = encoder_length,
        min_prediction_length = MAX_PRED_LENGTH,
        max_prediction_length = MAX_PRED_LENGTH,

        static_categoricals = ["channel"],
        static_reals        = [],

        time_varying_known_categoricals   = [],
        time_varying_known_reals          = KNOWN_REALS,
        time_varying_unknown_categoricals = [],
        time_varying_unknown_reals        = [],

        target_normalizer   = TorchNormalizer(method="identity", center=False),

        allow_missing_timesteps = True,
        add_relative_time_idx   = True,
        add_target_scales       = False,
        add_encoder_length      = True,
    )
    logger.info(f"  Dataset treino: {len(training):,} sequências")
    return training, None


def build_eval_dataset(training: TimeSeriesDataSet, df: pd.DataFrame,
                       context_df: pd.DataFrame = None) -> tuple:
    """
    Janelas de avaliação com UMA janela por transação de `df`, sempre a mais longa possível.

    As últimas `max_encoder_length` transações de `context_df` (o split anterior) entram só
    como histórico, para a primeira transação de `df` também ter janela completa.

    Devolve (dataset, posições das janelas escolhidas, chaves channel/time_idx na mesma ordem).
    """
    L = training.max_encoder_length
    df = df.reset_index(drop=True)
    if context_df is not None and len(context_df):
        ctx = (context_df.sort_values(["channel", "time_idx"], kind="stable")
               .groupby("channel", sort=False).tail(L))
        ctx = ctx[ctx["channel"].isin(df["channel"].unique())]
        full = pd.concat([ctx, df], ignore_index=True)
    else:
        full = df

    ds = TimeSeriesDataSet.from_dataset(
        training, full,
        predict                 = False,
        stop_randomization      = True,
        allow_missing_timesteps = True,
    )
    idx = ds.decoded_index.reset_index(drop=True)
    wanted = pd.MultiIndex.from_arrays([df["channel"].astype(str), df["time_idx"].astype(int)])
    got = pd.MultiIndex.from_arrays([idx["channel"].astype(str),
                                     idx["time_idx_first_prediction"].astype(int)])
    cand = idx[got.isin(wanted)]
    keep = (cand.sort_values("time_idx_first", kind="stable")
            .groupby(["channel", "time_idx_first_prediction"], sort=False).head(1)
            .sort_values(["channel", "time_idx_first_prediction"], kind="stable"))

    keys = (keep[["channel", "time_idx_first_prediction"]]
            .rename(columns={"time_idx_first_prediction": "time_idx"})
            .reset_index(drop=True))
    missing = len(df) - len(keys)
    if missing:
        logger.info(f"  {missing:,} transações sem histórico mínimo ficaram de fora")
    return ds, keep.index.to_numpy(), keys


def eval_loader(ds, positions, batch_size: int, shuffle: bool = False, seed: int = 0):
    gen = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(Subset(ds, positions), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=ds._collate_fn, num_workers=0, generator=gen)


def predict_logits(model, loader) -> tuple:
    """(logits, y_true) na ordem do loader."""
    model.eval()
    preds, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x)["prediction"].reshape(-1).float().cpu())
            ys.append(y[0].reshape(-1).cpu())
    return torch.cat(preds).numpy(), torch.cat(ys).numpy().astype(int)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ─────────────────────────────────────────────
# 2. Treino
# ─────────────────────────────────────────────
class ValPRAUC(pl.Callback):
    """Calcula a PR-AUC da validação a cada época e registra como `val_pr_auc`."""

    def on_validation_epoch_start(self, trainer, pl_module):
        self._p, self._y = [], []

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx,
                                dataloader_idx=0):
        x, y = batch
        with torch.no_grad():
            self._p.append(pl_module(x)["prediction"].reshape(-1).float().cpu())
        self._y.append(y[0].reshape(-1).cpu())

    def on_validation_epoch_end(self, trainer, pl_module):
        if not self._p:
            return
        p = torch.cat(self._p).numpy()
        y = torch.cat(self._y).numpy().astype(int)
        ap = average_precision_score(y, p) if 0 < y.sum() < len(y) else 0.0
        pl_module.log("val_pr_auc", float(ap), prog_bar=True)


def train_tft(training, val_loader, cfg, seed: int) -> str:
    """Treina o TFT e retorna o caminho do melhor checkpoint."""
    train_loader = training.to_dataloader(train=True, batch_size=cfg.batch_size, num_workers=0)

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate              = cfg.learning_rate,
        hidden_size                = cfg.hidden_size,
        attention_head_size        = cfg.attention_heads,
        dropout                    = cfg.dropout,
        hidden_continuous_size     = cfg.hidden_continuous_size,
        output_size                = 1,
        loss                       = WeightedBCELoss(pos_weight=cfg.pos_weight),
        log_interval               = 10,
        reduce_on_plateau_patience = max(2, cfg.patience // 2),
    )
    n_params = sum(p.numel() for p in tft.parameters() if p.requires_grad)
    logger.info(f"  Parâmetros treináveis: {n_params:,}")

    mode = "max" if cfg.monitor == "val_pr_auc" else "min"
    early_stop = EarlyStopping(monitor=cfg.monitor, patience=cfg.patience, mode=mode, verbose=True)
    checkpoint = ModelCheckpoint(
        dirpath    = str(cfg.ckpt_dir),
        filename   = f"tft-v3-s{seed}-{{epoch:02d}}-{{{cfg.monitor}:.4f}}",
        monitor    = cfg.monitor,
        mode       = mode,
        save_top_k = 1,
    )

    trainer = pl.Trainer(
        max_epochs           = cfg.max_epochs,
        accelerator          = "gpu" if torch.cuda.is_available() else "cpu",
        devices              = 1,
        gradient_clip_val    = 0.1,
        limit_train_batches  = cfg.limit_train_batches,
        callbacks            = [ValPRAUC(), early_stop, checkpoint],
        enable_progress_bar  = True,
        logger               = False,
        enable_model_summary = False,
    )

    logger.info(f"\n⏳ Treinando TFT (seed {seed}): max {cfg.max_epochs} épocas | "
                f"patience={cfg.patience} ({cfg.monitor}) | hidden={cfg.hidden_size} | "
                f"janela={training.max_encoder_length} | "
                f"limit_train_batches={cfg.limit_train_batches}")
    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)

    best_path = checkpoint.best_model_path
    if not best_path:
        raise RuntimeError("Nenhum checkpoint foi salvo durante o treino.")
    logger.info(f"  Melhor checkpoint: {best_path}")
    return best_path


# ─────────────────────────────────────────────
# 3. Avaliação
# ─────────────────────────────────────────────
def best_f1_threshold(y_proba: np.ndarray, y_true: np.ndarray) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    precisions, recalls = precisions[:-1], recalls[:-1]
    denom = precisions + recalls
    f1s = np.divide(2 * precisions * recalls, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(thresholds[int(np.argmax(f1s))])


def _auc_pair(y, p) -> dict:
    if len(y) == 0 or y.min() == y.max():
        return {"roc_auc": None, "pr_auc": None}
    return {"roc_auc": round(float(roc_auc_score(y, p)), 4),
            "pr_auc": round(float(average_precision_score(y, p)), 4)}


def breakdown(keys: pd.DataFrame, y: np.ndarray, p: np.ndarray, thr: float, by: str) -> dict:
    """Métricas por canal ou por fonte."""
    out = {}
    for name, idx in keys.groupby(by).indices.items():
        yy, pp = y[idx], p[idx]
        pred = (pp >= thr).astype(int)
        out[str(name)] = {
            "n": int(len(yy)), "fraud_rate": round(float(yy.mean()), 4),
            **_auc_pair(yy, pp),
            "recall": round(float(recall_score(yy, pred, zero_division=0)), 4),
            "precision": round(float(precision_score(yy, pred, zero_division=0)), 4),
        }
    return out


def score_split(model, training, df, context_df, batch_size) -> tuple:
    ds, pos, keys = build_eval_dataset(training, df, context_df)
    logits, y = predict_logits(model, eval_loader(ds, pos, batch_size * 2))
    keys = keys.merge(df[["channel", "time_idx", "source", "is_fraud"]], on=["channel", "time_idx"],
                      how="left", validate="one_to_one")
    if not np.array_equal(keys["is_fraud"].to_numpy().astype(int), y):
        raise ValueError("Rótulos do loader não batem com os do DataFrame (desalinhamento).")
    p = sigmoid(logits)
    logger.info(f"  {len(p):,} amostras | fraudes {y.mean()*100:.2f}% | "
                f"score [{p.min():.3f}, {p.max():.3f}]")
    return p, y, keys.drop(columns="is_fraud")


def evaluate(model, train_df, val_df, test_df, training, ckpt_name, batch_size) -> dict:
    logger.info("\n  Predições no val...")
    val_p, val_y, val_keys = score_split(model, training, val_df, train_df, batch_size)
    logger.info("  Predições no teste...")
    test_p, test_y, test_keys = score_split(model, training, test_df,
                                            pd.concat([train_df, val_df]), batch_size)

    # Threshold max-F1 escolhido no val, aplicado no teste
    thr = best_f1_threshold(val_p, val_y)
    y_pred = (test_p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(test_y, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "model": "TFT-v3",
        "checkpoint": ckpt_name,
        "threshold_max_f1_val": round(thr, 4),
        "test": {
            **_auc_pair(test_y, test_p),
            "f1_fraud":  round(float(f1_score(test_y, y_pred, zero_division=0)), 4),
            "precision": round(float(precision_score(test_y, y_pred, zero_division=0)), 4),
            "recall":    round(float(recall_score(test_y, y_pred, zero_division=0)), 4),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "n": int(len(test_y)),
        },
        "val": {**_auc_pair(val_y, val_p), "n": int(len(val_y))},
        "test_by_channel": breakdown(test_keys, test_y, test_p, thr, "channel"),
        "test_by_source": breakdown(test_keys, test_y, test_p, thr, "source"),
    }
    arrays = {"val": (val_p, val_y, val_keys), "test": (test_p, test_y, test_keys)}

    t = metrics["test"]
    logger.info(f"\n{'='*62}")
    logger.info(f"  TFT (TESTE) — {ckpt_name}")
    logger.info(f"{'='*62}")
    logger.info(f"  Threshold (max-F1 no val): {thr:.4f}")
    for k in ("roc_auc", "pr_auc", "f1_fraud", "precision", "recall"):
        logger.info(f"  {k:<12} {t[k]}")
    logger.info(f"  Matriz: TP={tp} FP={fp} FN={fn} TN={tn}")
    logger.info("  Por fonte:")
    for src, m in metrics["test_by_source"].items():
        logger.info(f"    {src:<28} n={m['n']:>6,} fraude={m['fraud_rate']*100:5.2f}% "
                    f"PR-AUC={m['pr_auc']} recall={m['recall']}")
    logger.info(f"{'='*62}")
    return metrics, arrays


def save_arrays(results_dir: Path, arrays: dict) -> None:
    for split, (p, y, keys) in arrays.items():
        np.save(results_dir / f"{split}_proba.npy", p)
        np.save(results_dir / f"{split}_true.npy", y)
        keys.to_csv(results_dir / f"{split}_index.csv", index=False)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="TFT Run 3 — detecção de fraude")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS,
                        help="Máximo de épocas (use 1 para um teste rápido)")
    parser.add_argument("--eval-only", type=str, default=None,
                        help="Nome de um .ckpt em --ckpt-dir para só avaliar, sem treinar")
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--attention-heads", type=int, default=ATTENTION_HEADS)
    parser.add_argument("--hidden-continuous-size", type=int, default=HIDDEN_CONTINUOUS)
    parser.add_argument("--encoder-length", type=int, default=MAX_ENCODER_LENGTH,
                        help="tamanho do histórico (a API exige ao menos metade disso)")
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--pos-weight", type=float, default=POS_WEIGHT)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--monitor", choices=["val_pr_auc", "val_loss"], default="val_pr_auc")
    parser.add_argument("--limit-train-batches", type=float, default=1.0,
                        help="fração dos lotes de treino por época (ex.: 0.3)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[SEED])
    parser.add_argument("--threads", type=int, default=None,
                        help="torch.set_num_threads (teste 2 e 4 num CPU de 2 núcleos/4 threads)")
    parser.add_argument("--data-dir", type=Path, default=DATA_PATH)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_PATH)
    parser.add_argument("--ckpt-dir", type=Path, default=CKPT_PATH)
    return parser.parse_args(argv)


def main(argv=None):
    cfg = parse_args(argv)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 55)
    logger.info("  TFT Run 3 — Detecção de Fraude")
    logger.info("=" * 55)
    logger.info(f"  Device: {'GPU' if torch.cuda.is_available() else 'CPU'} | "
                f"threads={torch.get_num_threads()}")

    encoder_length = cfg.encoder_length
    eval_model = None
    if cfg.eval_only:
        ckpt_path = cfg.ckpt_dir / cfg.eval_only
        if not ckpt_path.exists():
            disponiveis = "\n".join(f"   - {p.name}" for p in sorted(cfg.ckpt_dir.glob("*.ckpt")))
            raise SystemExit(f"Checkpoint não encontrado: {ckpt_path}\nDisponíveis:\n{disponiveis}")
        eval_model = TemporalFusionTransformer.load_from_checkpoint(str(ckpt_path), map_location="cpu")
        encoder_length = int(eval_model.hparams["dataset_parameters"]["max_encoder_length"])

    logger.info("\n[1/4] Carregando e preparando dados...")
    train_df, val_df, test_df = load_splits(cfg.data_dir, encoder_length)

    logger.info("\n[2/4] Criando TimeSeriesDataSet...")
    training, _ = make_dataset(train_df, encoder_length=encoder_length)
    val_ds, val_pos, _ = build_eval_dataset(training, val_df, train_df)
    val_loader = eval_loader(val_ds, val_pos, cfg.batch_size * 2)

    runs = []
    if eval_model is not None:
        logger.info("\n[3/4] Treino pulado (--eval-only).")
        logger.info("\n[4/4] Avaliando...")
        metrics, arrays = evaluate(eval_model, train_df, val_df, test_df, training,
                                   ckpt_path.name, cfg.batch_size)
        runs.append({"seed": None, "metrics": metrics, "arrays": arrays})
    else:
        for seed in cfg.seeds:
            pl.seed_everything(seed, workers=True)
            logger.info(f"\n[3/4] Treinando (seed {seed})...")
            best_path = train_tft(training, val_loader, cfg, seed)
            logger.info(f"\n[4/4] Avaliando (seed {seed})...")
            model = TemporalFusionTransformer.load_from_checkpoint(best_path, map_location="cpu")
            metrics, arrays = evaluate(model, train_df, val_df, test_df, training,
                                       Path(best_path).name, cfg.batch_size)
            metrics["seed"] = seed
            runs.append({"seed": seed, "metrics": metrics, "arrays": arrays})

    # O serviço usa a execução com a melhor PR-AUC na VALIDAÇÃO (nunca escolher pelo teste)
    best = max(runs, key=lambda r: r["metrics"]["val"]["pr_auc"] or 0.0)
    metrics = dict(best["metrics"])
    metrics["config"] = {
        "max_encoder_length": encoder_length,
        "hidden_size":        cfg.hidden_size if eval_model is None else eval_model.hparams["hidden_size"],
        "attention_heads":    cfg.attention_heads if eval_model is None
                              else eval_model.hparams["attention_head_size"],
        "dropout":            cfg.dropout,
        "pos_weight":         cfg.pos_weight,
        "monitor":            cfg.monitor,
        "limit_train_batches": cfg.limit_train_batches,
        "known_reals":        KNOWN_REALS,
        "static_categoricals": ["channel"],
    }
    if len(runs) > 1:
        def stat(key):
            vals = np.array([r["metrics"]["test"][key] for r in runs], dtype=float)
            return {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=1)), 4)}
        metrics["seeds_summary"] = {
            "seeds": [r["seed"] for r in runs],
            "selected_seed": best["seed"],
            "test_roc_auc": stat("roc_auc"),
            "test_pr_auc": stat("pr_auc"),
            "test_f1_fraud": stat("f1_fraud"),
            "per_seed": [{"seed": r["seed"], "checkpoint": r["metrics"]["checkpoint"],
                          "val_pr_auc": r["metrics"]["val"]["pr_auc"],
                          "test_pr_auc": r["metrics"]["test"]["pr_auc"]} for r in runs],
        }
        s = metrics["seeds_summary"]
        logger.info(f"\n  {len(runs)} seeds — teste PR-AUC {s['test_pr_auc']['mean']} "
                    f"± {s['test_pr_auc']['std']} | ROC-AUC {s['test_roc_auc']['mean']} "
                    f"± {s['test_roc_auc']['std']} | selecionada pela validação: seed {best['seed']}")

    save_arrays(cfg.results_dir, best["arrays"])

    # Guarda as estatísticas do z-score que ESTE treino usou; o export as reaproveita.
    stats_src = Path(cfg.data_dir) / "feature_stats.json"
    if stats_src.exists() and eval_model is None:
        shutil.copy2(stats_src, cfg.results_dir / "feature_stats.json")
        metrics["feature_stats"] = "feature_stats.json"

    out_json = cfg.results_dir / "tft_v3_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logger.info(f"\n✅ Métricas salvas: {out_json}")


if __name__ == "__main__":
    main()
