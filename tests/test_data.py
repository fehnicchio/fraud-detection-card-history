"""Dados: split temporal, z-score só no treino, reprodução das features e loader do PIX."""

import json

import numpy as np
import pandas as pd
import pytest

from tft_features import FEATURE_COLUMNS, compute_features, load_stats
from unified_schema import DatasetLoader, UnifiedDatasetBuilder, UNIFIED_COLUMNS


def build_and_split(**kw):
    b = UnifiedDatasetBuilder()
    unified = b.build(max_per_source=kw.pop("max_per_source", 500), **kw)
    return b, unified, b.split_temporal(unified)


def test_split_sem_sobreposicao_e_colunas(raw_project):
    _, unified, (train, val, test) = build_and_split()
    assert len(train) + len(val) + len(test) == len(unified)
    for d in (train, val, test):
        assert list(d.columns) == UNIFIED_COLUMNS
    for ch in unified["channel"].unique():
        tr, va, te = (d.loc[d["channel"] == ch, "timestamp"] for d in (train, val, test))
        assert tr.max() <= va.min() and va.max() <= te.min()


def test_zscore_usa_so_o_treino(raw_project):
    b, _, (train, val, test) = build_and_split()
    stats = load_stats("data/processed/unified/feature_stats.json")
    assert stats == json.loads(json.dumps(b.amount_stats))
    for ch, s in stats.items():
        amt = train.loc[train["channel"] == ch, "amount"]
        assert s["mean"] == pytest.approx(amt.mean())
        assert s["std"] == pytest.approx(amt.std(ddof=0))
        z = train.loc[train["channel"] == ch, "amount_zscore"]
        assert z.mean() == pytest.approx(0, abs=1e-9)   # só no treino a média é zero


def test_features_do_servico_reproduzem_os_csvs(raw_project):
    _, _, splits = build_and_split()
    stats = load_stats("data/processed/unified/feature_stats.json")
    for d in splits:
        rec = compute_features(d, stats)
        for col in FEATURE_COLUMNS:
            np.testing.assert_allclose(rec[col].to_numpy(), d[col].astype(float).to_numpy(), atol=1e-9)


def test_build_deterministico(raw_project):
    a = build_and_split()[1]
    b = build_and_split()[1]
    pd.testing.assert_frame_equal(a, b)


def test_amostragem_em_bloco_e_continua(raw_project):
    df = DatasetLoader.load_ieee_cis()
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    sample = UnifiedDatasetBuilder._sample_source(df, 200, "block", seed=1)
    assert len(sample) == 200
    # bloco contínuo: as linhas são vizinhas na fonte ordenada
    start = df.index[df["timestamp"] == sample["timestamp"].iloc[0]][0]
    pd.testing.assert_frame_equal(sample, df.iloc[start:start + 200].reset_index(drop=True))


def test_pix_decimal_brasileiro(raw_project):
    pix = DatasetLoader.load_pix_fraud()
    raw = pd.read_csv("data/raw/pix-fraud/comprovantes_pix_10000_anomalias.csv", sep=";", dtype=str)
    esperado = raw["Valor"].str.replace(".", "", regex=False).str.replace(",", ".", regex=False).astype(float)
    np.testing.assert_allclose(np.sort(pix["amount"].to_numpy()), np.sort(esperado.to_numpy()))
    assert pix["amount"].max() > 1000      # "1.234,56" não pode virar 1.234


def test_pix_rotulo_desconhecido_para_o_build(raw_project):
    path = "data/raw/pix-fraud/comprovantes_pix_10000_anomalias.csv"
    df = pd.read_csv(path, sep=";", dtype=str)
    df.loc[0, "Anomalia"] = "talvez"
    df.to_csv(path, sep=";", index=False)
    with pytest.raises(ValueError, match="rótulos não reconhecidos"):
        DatasetLoader.load_pix_fraud()


def test_pix_coluna_ambigua_pede_mapeamento(raw_project):
    path = "data/raw/pix-fraud/comprovantes_pix_10000_anomalias.csv"
    df = pd.read_csv(path, sep=";", dtype=str).rename(columns={"Valor": "valor_bruto"})
    df["valor_liquido"] = df["valor_bruto"]
    df.to_csv(path, sep=";", index=False)
    with pytest.raises(ValueError, match="mais de uma coluna"):
        DatasetLoader.load_pix_fraud()
    ok = DatasetLoader.load_pix_fraud(columns={"amount": "valor_bruto"})
    assert len(ok) > 0
