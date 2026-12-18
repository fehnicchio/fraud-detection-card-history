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


def test_portao_bootstrap():
    rng = np.random.default_rng(1)
    n = 5000
    y = (rng.random(n) < 0.02).astype(int)
    amount = rng.uniform(5, 500, n)
    base = np.where(y == 1, rng.uniform(0.2, 0.9, n), rng.uniform(0, 0.02, n))
    same = lifecycle.bootstrap_gate(y, base, base, amount, fp_cost=10, n_boot=300)
    assert same["diferenca_custo"] == 0 and same["prob_desafiante_melhor"] == 0   # empate não promove
    worse = np.where(y == 1, base * 0.05, base)                                    # perde quase todas
    assert lifecycle.bootstrap_gate(y, worse, base, amount, 10, 300)["prob_desafiante_melhor"] > 0.99
    assert lifecycle.bootstrap_gate(y, base, worse, amount, 10, 300)["prob_desafiante_melhor"] < 0.01


class _Fixed:
    """Modelo de mentira: a probabilidade é a primeira coluna de X."""
    def __init__(self, info):
        self.info = info

    def prob(self, X):
        return X[:, 0]


def test_if_needed_sem_gatilho_nao_treina(project, monkeypatch, caplog):
    import retrain_v3
    import seed_store_v3

    db = project / "results/v3/history.db"
    seed_store_v3.main(["--db", str(db), "--until", "2030-01-01"])
    calm = {"retreinar": False, "motivos": []}
    monkeypatch.setattr(lifecycle, "check_triggers", lambda *a, **k: calm)
    retrain_v3.main(["--db", str(db), "--fast", "--threads", "1", "--if-needed"] + WINDOWS)
    assert not (project / "results/v3/sparkov/versions.json").exists()


def test_gatilhos():
    rng = np.random.default_rng(2)
    n = 4000
    t = pd.Series(pd.Timestamp("2020-01-01") + pd.to_timedelta(np.sort(rng.uniform(0, 120, n)), unit="D"))
    y = (rng.random(n) < 0.03).astype(int)
    amount = np.full(n, 100.0)
    p = np.where(y == 1, 0.8, 0.001)
    ref = lifecycle.reference_stats(p, y, amount, fp_cost=10)
    now = pd.Timestamp("2020-05-01")
    model = _Fixed({**ref, "data_until": "2020-04-01"})
    calm = lifecycle.check_triggers(model, p[:, None], t, amount, y, now, fp_cost=10)
    assert not calm["retreinar"], calm["motivos"]
    # fraudes recentes ficam invisíveis: recall nos chargebacks maduros despenca
    p2 = np.where((y == 1) & (t > pd.Timestamp("2020-02-15")).to_numpy(), 0.001, p)
    hit = lifecycle.check_triggers(model, p2[:, None], t, amount, y, now, fp_cost=10)
    assert any("recall" in r for r in hit["motivos"])
    old = _Fixed({**ref, "data_until": "2019-12-01"})
    assert any("dias" in r for r in lifecycle.check_triggers(old, p[:, None], t, amount, y, now,
                                                           fp_cost=10)["motivos"])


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
@pytest.mark.parametrize("drift", [None, "2020-03-01"])
def test_simulacao(project, drift):
    import simulate_v3

    args = ["--fast", "--threads", "1", "--period-days", "60", "--max-age-days", "60"] + WINDOWS
    simulate_v3.main(args + (["--drift-at", drift] if drift else []))
    name = "simulation_drift.json" if drift else "simulation.json"
    out = json.loads((project / "results/v3/sparkov" / name).read_text(encoding="utf-8"))
    assert set(out["total"]) == {"fixo", "mensal", "gatilho"}
    first = out["periodos"][0]
    assert first["fixo"] == first["mensal"] == first["gatilho"]      # mesmo modelo no 1º período
    for e in out["eventos"]:
        if "retreino" in e and "motivo" not in e["retreino"]:
            assert e["retreino"]["decisao"] in ("promovido", "mantém o campeão")
        if e["estrategia"] == "gatilho" and "retreino" in e:
            assert e["gatilhos"]["motivos"]                           # só treina se disparou


@pytest.mark.slow
def test_retreino_pelo_banco_e_api(project, monkeypatch):
    from fastapi.testclient import TestClient
    import retrain_v3
    import seed_store_v3

    db = project / "results/v3/history.db"
    seed_store_v3.main(["--db", str(db), "--until", "2030-01-01"])
    v_before = json.loads((project / "results/v3/sparkov/service_config.json").read_text(encoding="utf-8"))["version"]
    retrain_v3.main(["--db", str(db), "--fast", "--threads", "1", "--dry-run"] + WINDOWS)
    log = json.loads((project / "results/v3/sparkov/versions.json").read_text(encoding="utf-8"))
    assert len(log) == 1 and not log[0]["promovida"]                   # --dry-run nunca promove
    assert json.loads((project / "results/v3/sparkov/service_config.json").read_text(
        encoding="utf-8"))["version"] == v_before
    retrain_v3.main(["--db", str(db), "--fast", "--threads", "1"] + WINDOWS)

    log = json.loads((project / "results/v3/sparkov/versions.json").read_text(encoding="utf-8"))[1:]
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
