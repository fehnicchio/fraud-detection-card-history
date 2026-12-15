"""Dados brutos sintéticos no formato das quatro fontes, para testar o pipeline sem os CSVs reais."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def write_raw_sources(root: Path, n: int = 700, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    raw = root / "data" / "raw"

    def amounts(fraud):
        return np.round(np.where(fraud == 1, rng.lognormal(5.5, 1.0, len(fraud)),
                                 rng.lognormal(3.5, 1.0, len(fraud))), 2)

    # Kaggle Credit Card: segundos desde a primeira transação (2 dias)
    fraud = (rng.random(n) < 0.15).astype(int)
    (raw).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Time": np.sort(rng.uniform(0, 172_800, n)).round(),
                  "V1": rng.normal(size=n), "Amount": amounts(fraud), "Class": fraud}
                 ).to_csv(raw / "creditcard.csv", index=False)

    # IEEE-CIS: segundos desde a referência
    fraud = (rng.random(n) < 0.15).astype(int)
    (raw / "ieee-cis").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"TransactionID": np.arange(n), "isFraud": fraud,
                  "TransactionDT": np.sort(rng.integers(86_400, 86_400 * 60, n)),
                  "TransactionAmt": amounts(fraud), "ProductCD": "W"}
                 ).to_csv(raw / "ieee-cis" / "train_transaction.csv", index=False)

    # Sparkov (fraudTrain/fraudTest): unix_time e data/hora em texto
    (raw / "fraud-train-test").mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(["fraudTrain.csv", "fraudTest.csv"]):
        fraud = (rng.random(n // 2) < 0.15).astype(int)
        ts = np.sort(rng.integers(1_577_836_800 + i * 10_000_000,
                                  1_577_836_800 + (i + 1) * 10_000_000, n // 2))
        pd.DataFrame({"trans_date_trans_time": pd.to_datetime(ts, unit="s").strftime("%Y-%m-%d %H:%M:%S"),
                      "amt": amounts(fraud), "category": "misc", "unix_time": ts, "is_fraud": fraud}
                     ).to_csv(raw / "fraud-train-test" / name, index=False)

    # PIX: separador ';', decimal com vírgula e milhar com ponto
    (raw / "pix-fraud").mkdir(parents=True, exist_ok=True)
    fraud = (rng.random(n) < 0.15).astype(int)
    ts = pd.to_datetime(np.sort(rng.integers(1_750_000_000, 1_755_000_000, n)), unit="s")
    valor = [f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".") for v in amounts(fraud)]
    pd.DataFrame({"DataHora": ts.strftime("%Y-%m-%d %H:%M:%S"), "Valor": valor,
                  "Anomalia": fraud}).to_csv(raw / "pix-fraud" / "comprovantes_pix_10000_anomalias.csv",
                                             sep=";", index=False)


@pytest.fixture
def raw_project(tmp_path, monkeypatch):
    """Pasta de projeto temporária com data/raw sintético; o cwd vira essa pasta."""
    write_raw_sources(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path
