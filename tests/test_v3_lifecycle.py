"""Ciclo de retreino: PSI, rótulos com atraso, portão campeão × desafiante, simulação e
retreino a partir do banco do serviço (com recarga e monitoramento na API)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "v3"))
import common  # noqa: E402,F401
import lifecycle  # noqa: E402

from test_v2 import write_v2_raw  # noqa: E402

WINDOWS = ["--delay-days", "30", "--es-days", "60", "--hold-days", "60"]


def test_psi_estavel_e_mudanca():
    rng = np.random.default_rng(0)
    base = np.r_[np.zeros(9000), rng.uniform(0.001, 0.05, 900), rng.uniform(0.1, 0.9, 100)]
    ref = lifecycle.reference_bins(base)
    assert lifecycle.psi(ref, base) == pytest.approx(0, abs=1e-9)
    same = np.r_[np.zeros(9000), rng.uniform(0.001, 0.05, 900), rng.uniform(0.1, 0.9, 100)]
    assert lifecycle.psi(ref, same) < 0.1
    shifted = np.r_[np.zeros(7000), rng.uniform(0.001, 0.05, 2500), rng.uniform(0.1, 0.9, 500)]
    assert lifecycle.psi(ref, shifted) > 0.25


def test_rotulo_so_depois_do_atraso():
    t = pd.Series(pd.to_datetime(["2020-01-01", "2020-01-20", "2020-02-05"]))
    assert lifecycle.matured(t, pd.Timestamp("2020-02-10"), 30).tolist() == [True, False, False]


@pytest.fixture
def project(tmp_path, monkeypatch):
    import data_v2
    import train_v3

    write_v2_raw(tmp_path, n_cards=80)
    monkeypatch.chdir(tmp_path)
    data_v2.build("sparkov")
    train_v3.main(["--threads", "1"])
    return tmp_path


@pytest.mark.slow
def test_simulacao(project):
    import simulate_v3

    simulate_v3.main(["--fast", "--threads", "1", "--period-days", "60"] + WINDOWS)
    out = json.loads((project / "results/v3/sparkov/simulation.json").read_text(encoding="utf-8"))
    assert out["periodos"] and set(out["total"]) == {"fixo", "retreino"}
    first = out["periodos"][0]
    assert first["fixo"] == first["retreino"]                     # mesmo modelo no 1º período
    assert sum(p["n"] for p in out["periodos"]) > 0
    for r in out["retreinos"]:
        assert "motivo" in r or r["decisao"] in ("promovido", "mantém o campeão")


@pytest.mark.slow
def test_retreino_pelo_banco_e_api(project, monkeypatch):
    from fastapi.testclient import TestClient
    import retrain_v3
    import seed_store_v3

    db = project / "results/v3/history.db"
    seed_store_v3.main(["--db", str(db), "--until", "2030-01-01"])
    v_before = json.loads((project / "results/v3/sparkov/service_config.json").read_text(encoding="utf-8"))["version"]
    retrain_v3.main(["--db", str(db), "--fast", "--threads", "1"] + WINDOWS)

    log = json.loads((project / "results/v3/sparkov/versions.json").read_text(encoding="utf-8"))
    assert len(log) == 1 and log[0]["decisao"] in ("promovido", "mantém o campeão")
    version_dir = project / "results/v3/sparkov/versions" / log[0]["versao"]
    assert (version_dir / "model.json").exists()
    v_after = json.loads((project / "results/v3/sparkov/service_config.json").read_text(encoding="utf-8"))["version"]
    assert (v_after == log[0]["versao"]) == log[0]["promovida"]
    assert (v_after == v_before) == (not log[0]["promovida"])

    monkeypatch.setenv("FRAUD_V3_DB", str(db))
    import app_v3
    with TestClient(app_v3.app) as c:
        m = c.get("/v3/monitor", params={"days": 3000}).json()
        assert m["transacoes"] > 0 and m["chargebacks_recebidos"] > 0
        assert m["pontuadas"] == 0 and m["psi"] is None          # carga em lote: sem notas
        tx = {"tx_id": "novo", "card_id": "40000000000", "timestamp": "2031-01-01T12:00:00",
              "amount": 30.0, "merchant": "fraud_m1", "category": "grocery_pos", "merchant_lat": 40.1,
              "merchant_long": -74.0, "card_lat": 40.0, "card_long": -74.2, "city_pop": 1000,
              "dob": "1985-03-01"}
        assert c.post("/v3/transactions", json=tx).status_code == 200
        m = c.get("/v3/monitor", params={"days": 1}).json()
        assert m["pontuadas"] == 1 and m["psi"] is not None
        r = c.post("/v3/admin/reload").json()
        assert r["versao_atual"] == v_after
