"""
Ponta a ponta com dados sintéticos e um TFT minúsculo:
dados → treino (2 seeds) → export → serviço reproduz a avaliação → ablação → baselines.
"""

import json
import sys

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.slow

WINDOW = 16


@pytest.fixture
def trained_project(raw_project, monkeypatch):
    from unified_schema import UnifiedDatasetBuilder
    import tft_model_v3

    b = UnifiedDatasetBuilder()
    b.split_temporal(b.build(max_per_source=500))
    tft_model_v3.main([
        "--max-epochs", "1", "--limit-train-batches", "0.2", "--batch-size", "64",
        "--hidden-size", "8", "--attention-heads", "1", "--hidden-continuous-size", "4",
        "--encoder-length", str(WINDOW), "--seeds", "1", "2", "--threads", "1",
    ])
    return raw_project


def test_treino_avalia_cada_transacao_uma_vez(trained_project):
    m = json.loads((trained_project / "results/run3/tft_v3_metrics.json").read_text(encoding="utf-8"))
    test = pd.read_csv(trained_project / "data/processed/unified/test_unified.csv")
    idx = pd.read_csv(trained_project / "results/run3/test_index.csv")
    proba = np.load(trained_project / "results/run3/test_proba.npy")

    # todo o teste é pontuado, sem repetição (antes: faltavam as primeiras e a última repetia)
    assert len(idx) == len(test) == len(proba) == m["test"]["n"]
    assert not idx.duplicated(["channel", "time_idx"]).any()
    assert set(m["test_by_source"]) == set(test["source"])
    assert m["seeds_summary"]["seeds"] == [1, 2]
    assert m["config"]["max_encoder_length"] == WINDOW
    assert (trained_project / "results/run3/feature_stats.json").exists()


def test_export_e_servico_reproduzem_a_avaliacao(trained_project, monkeypatch, capsys):
    import export_service_artifacts
    import verify_predictor

    monkeypatch.setattr(sys, "argv", ["export"])
    export_service_artifacts.main()
    cfg = json.loads((trained_project / "results/run3/service/service_config.json").read_text(encoding="utf-8"))
    assert cfg["max_encoder_length"] == WINDOW and cfg["min_encoder_length"] == WINDOW // 2

    monkeypatch.setattr(sys, "argv", ["verify", "--n", "8"])
    verify_predictor.main()
    assert "O serviço reproduz a avaliação" in capsys.readouterr().out


def test_ablacao_do_historico(trained_project, capsys):
    import ablation_history

    ablation_history.main(["--repeats", "2", "--batch-size", "64"])
    out = json.loads((trained_project / "results/run3/ablation_history.json").read_text(encoding="utf-8"))
    assert len(out["shuffled"]) == 2 and 0 <= out["original"]["pr_auc"] <= 1


def test_baselines_mesmo_protocolo(trained_project):
    import baselines

    baselines.main(["--window", str(WINDOW)])
    res = json.loads((trained_project / "results/baseline_comparison.json").read_text(encoding="utf-8"))
    names = [m["model"] for m in res["models"]]
    assert names == ["dummy", "logistic", "xgb_tx", "xgb_tx_channel", "xgb_tx_channel_window"]
    test = pd.read_csv(trained_project / "data/processed/unified/test_unified.csv")
    assert res["test_size"] == len(test)   # mesmo conjunto de teste do TFT
