"""v3: política por custo, motivos, paridade serviço × lote e contrato da API."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "v3"))
import common  # noqa: E402

from test_v2 import write_v2_raw  # noqa: E402


def test_limiar_cai_com_o_valor():
    thr = common.alert_threshold([1, 10, 100, 1000], fp_cost=10)
    assert np.all(np.diff(thr) < 0)                       # transação cara: menos certeza basta
    assert common.alert_threshold(10, 10) == pytest.approx(0.5)
    # p·valor ≥ (1−p)·custo  ⇔  p ≥ custo/(valor+custo)
    assert common.decide(0.5, 10, 10) and not common.decide(0.49, 10, 10)


def test_custo_da_politica():
    y = np.array([1, 1, 0, 0])
    amount = np.array([100.0, 50.0, 20.0, 30.0])
    r = common.policy_cost(y, np.array([True, False, True, False]), amount, fp_cost=5)
    assert r["custo_total"] == 50 + 5                     # fraude de 50 aprovada + 1 alerta falso
    assert r["fracao_do_valor_pego"] == pytest.approx(100 / 150, abs=1e-4)


def test_motivos_agrupam_e_so_positivos():
    names = ["hour_sin", "hour_cos", "amount_log", "cnt_1h"]
    vals = {"hour_sin": np.sin(2 * np.pi * 23 / 24), "hour_cos": np.cos(2 * np.pi * 23 / 24),
            "amount_log": np.log1p(950.0), "cnt_1h": 3, "cnt_24h": 5}
    r = common.reasons(np.array([0.4, 0.3, 1.0, -2.0]), names, vals)
    assert [m["motivo"] for m in r] == ["valor", "horario"]   # frequência teve peso negativo
    assert r[1]["peso"] == pytest.approx(0.7)
    assert "950.00" in r[0]["descricao"] and "23h" in r[1]["descricao"]


@pytest.fixture
def v3_project(tmp_path, monkeypatch):
    import data_v2
    import train_v3

    write_v2_raw(tmp_path, n_cards=80)
    monkeypatch.chdir(tmp_path)
    data_v2.build("sparkov")
    train_v3.main(["--threads", "1"])
    return tmp_path


@pytest.mark.slow
def test_replay_reproduz_o_lote(v3_project, capsys):
    import replay_v3

    assert replay_v3.main(["--cards", "15"])
    out = capsys.readouterr().out
    assert "Decisões diferentes:                      0" in out
    report = json.loads((v3_project / "results/v3/sparkov/policy_report.json").read_text(encoding="utf-8"))
    assert set(report["policies"]) == {"sem_modelo", "limiar_fixo_max_f1", "decisao_por_custo"}


@pytest.mark.slow
def test_api_v3(v3_project, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("FRAUD_V3_DB", str(v3_project / "api.db"))
    import app_v3

    tx = {"tx_id": "t1", "card_id": "123", "timestamp": "2021-01-02T23:10:00", "amount": 950.0,
          "merchant": "fraud_m1", "category": "shopping_net", "merchant_lat": 40.1,
          "merchant_long": -74.0, "card_lat": 40.0, "card_long": -74.2, "city_pop": 1000,
          "dob": "1985-03-01"}
    with TestClient(app_v3.app) as c:
        assert c.get("/v3/health").json()["status"] == "ok"
        r = c.post("/v3/transactions", json=tx, params={"motivos": "sempre"})
        assert r.status_code == 200, r.text
        assert r.json()["motivos"]                                             # motivos pedidos
        assert c.post("/v3/transactions", json={**tx, "tx_id": "x0"},
                      params={"motivos": "talvez", "dry_run": True}).status_code == 422
        d = r.json()
        assert d["gravada"] and d["transacoes_anteriores"] == 0
        assert 0 <= d["probabilidade_fraude"] <= 1
        assert d["alerta"] == (d["probabilidade_fraude"] >= d["limiar_para_este_valor"])
        assert c.post("/v3/transactions", json=tx).status_code == 409          # idempotência

        # segunda compra do mesmo cartão 10 min depois: enxerga a primeira no histórico
        tx2 = {**tx, "tx_id": "t2", "timestamp": "2021-01-02T23:20:00", "amount": 20.0,
               "category": "categoria_nunca_vista"}
        d2 = c.post("/v3/transactions", json=tx2, params={"dry_run": True}).json()
        assert d2["transacoes_anteriores"] == 1 and not d2["gravada"]
        assert d2["alerta"] or d2["motivos"] == []                             # sem alerta, sem motivos
        assert c.get("/v3/health").json()["historico"]["transacoes"] == 1      # dry_run não gravou

        assert c.post("/v3/transactions/t1/label", json={"is_fraud": True}).status_code == 200
        assert c.post("/v3/transactions/nao-existe/label", json={"is_fraud": True}).status_code == 404
        assert c.post("/v3/transactions", json={**tx, "tx_id": "t3", "amount": -1}).status_code == 422


@pytest.mark.slow
def test_demo_v3(v3_project, monkeypatch):
    import demo_v3

    monkeypatch.delenv("FRAUD_V3_DB", raising=False)
    results = demo_v3.main([])
    assert len(results) == len(demo_v3.NORMAL) + len(demo_v3.BURST)
    for _, r in results:
        assert r["caminho"] == "incremental"
        assert r["alerta"] == (r["probabilidade_fraude"] >= r["limiar_para_este_valor"])
        assert bool(r["motivos"]) == r["alerta"]                  # motivos só nos alertas
    assert [r["transacoes_anteriores"] for _, r in results] == list(range(len(results)))
