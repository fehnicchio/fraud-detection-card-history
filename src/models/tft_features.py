"""
tft_features.py — Engenharia de features do TFT, reproduzida a partir de dados brutos.

Reproduz EXATAMENTE as contas do src/data/unified_schema.py para uma transação
nova, partindo só de: channel, amount, hour (0-23) e day_of_week (0=segunda ... 6=domingo).

Usado em dois lugares:
  - export_service_artifacts.py: valida que a reprodução bate com as colunas dos CSVs
  - microsserviço FastAPI: calcula as features de transações recebidas no /predict

Só depende de numpy e pandas (não importa torch nem pytorch-forecasting).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# Mesmos cortes do unified_schema.py (_add_encoded_columns); intervalos fechados à direita
AMOUNT_BIN_EDGES = [0, 50, 200, 1_000, 5_000, np.inf]
AMOUNT_BIN_LABELS = [0, 1, 2, 3, 4]

# Colunas que esta função gera (as mesmas que o TFT usa como known_reals)
FEATURE_COLUMNS = [
    "amount_log", "amount_zscore", "amount_bin",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend",
]

RAW_COLUMNS = ["channel", "amount", "hour", "day_of_week"]


def fit_amount_stats(df: pd.DataFrame) -> dict:
    """
    Média e desvio-padrão do valor por canal.
    Usa desvio POPULACIONAL (ddof=0), igual ao StandardScaler do sklearn.
    Deve receber SÓ o treino: o unified_schema.py ajusta estas estatísticas no treino e as
    grava em data/processed/unified/feature_stats.json. (Checkpoints antigos, treinados
    antes dessa mudança, usavam treino+val+teste: veja --legacy-stats no export.)
    """
    stats = {}
    for channel, grp in df.groupby("channel"):
        amount = grp["amount"].astype(float)
        stats[str(channel)] = {
            "mean": float(amount.mean()),
            "std": float(amount.std(ddof=0)),
            "n": int(len(amount)),
        }
    return stats


def compute_features(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """
    Recebe um DataFrame com channel, amount, hour, day_of_week e devolve
    um DataFrame (mesmo índice) com FEATURE_COLUMNS.
    """
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas ausentes: {missing}")

    unknown = sorted(set(df["channel"].astype(str)) - set(stats))
    if unknown:
        raise ValueError(f"Canal(is) sem estatísticas: {unknown}. Conhecidos: {sorted(stats)}")

    amount = df["amount"].astype(float)
    channel = df["channel"].astype(str)
    hour = df["hour"].astype(float)
    dow = df["day_of_week"].astype(float)

    mean = channel.map(lambda c: stats[c]["mean"]).astype(float)
    std = channel.map(lambda c: stats[c]["std"]).astype(float)
    std = std.where(std > 0, 1.0)  # StandardScaler usa escala 1 quando a variância é 0

    out = pd.DataFrame(index=df.index)
    out["amount_log"] = np.log1p(amount.abs())
    out["amount_zscore"] = (amount - mean) / std
    out["amount_bin"] = (
        pd.cut(amount.clip(lower=0), bins=AMOUNT_BIN_EDGES, labels=AMOUNT_BIN_LABELS, right=True)
        .astype(float)
        .fillna(0.0)  # valor 0 cai fora de (0, 50] e vira NaN → bin 0, como no original
    )
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    out["is_weekend"] = (dow >= 5).astype(float)
    return out[FEATURE_COLUMNS]


def save_stats(stats: dict, path: Path,
               note: str = "mean/std populacional (ddof=0) por canal, ajustados só no treino") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "amount_stats": stats,
                "amount_bin_edges": [0, 50, 200, 1000, 5000, "inf"],
                "note": note,
            },
            f, indent=2, ensure_ascii=False,
        )


def load_stats(path: Path) -> dict:
    with open(Path(path), "r", encoding="utf-8") as f:
        return json.load(f)["amount_stats"]
