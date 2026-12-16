"""v3.1: o estado incremental por cartão reproduz as features do lote, e a API usa os dois caminhos."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "v3"))
import common  # noqa: E402,F401  (põe src/v2 no sys.path)
import data_v2  # noqa: E402
import incremental  # noqa: E402
from scorer import TO_SPARKOV  # noqa: E402

from test_v2 import write_v2_raw  # noqa: E402

FROM_SPARKOV = {v: k for k, v in TO_SPARKOV.items()}
# somas em janela: o lote usa somas acumuladas globais, com arredondamento um pouco diferente
LOOSE = {"amt_sum_1h_log", "amt_sum_24h_log"}


def _service_rows(raw: pd.DataFrame) -> pd.DataFrame:
    svc = raw.rename(columns=FROM_SPARKOV)
    svc["card_id"] = svc["card_id"].astype(str)
    return svc


def _compare(raw: pd.DataFrame):
    """Features do lote × incrementais, transação a transação, na ordem do lote."""
    maps = {"cat": {c: i + 1 for i, c in enumerate(sorted(raw["category"].unique()))}}
    batch = data_v2.features_for_entity(data_v2.sparkov_frame(raw), maps)
    meta_cols = data_v2.feature_lists("sparkov", batch.columns)
    cols = meta_cols["tx_num"] + meta_cols["tx_codes"] + meta_cols["hist"] + meta_cols["recent"]

    svc = _service_rows(raw.assign(_t=pd.to_datetime(raw["trans_date_trans_time"]))
                        .sort_values(["cc_num", "_t"], kind="stable"))
    states, inc = {}, []
    for tx in svc.to_dict("records"):
        st = states.get(tx["card_id"]) or incremental.empty_state()
        st = json.loads(json.dumps(incremental.to_json_state(st)))   # ida e volta pelo JSON
        f = incremental.features(st, tx, maps)
        states[tx["card_id"]] = incremental.update(st, tx, f)
        inc.append(f)
    inc = pd.DataFrame(inc)
    assert len(inc) == len(batch)
    for c in cols + ["n_prev"]:
        tol = 1e-8 if c in LOOSE else 1e-12
        np.testing.assert_allclose(inc[c].to_numpy(dtype=float), batch[c].to_numpy(dtype=float),
                                   atol=tol, rtol=0, err_msg=c)


def test_incremental_igual_ao_lote(tmp_path, monkeypatch):
    write_v2_raw(tmp_path, n_cards=40)
    monkeypatch.chdir(tmp_path)
    raw = pd.concat([pd.read_csv(f"data/raw/fraud-train-test/{f}", usecols=data_v2.SPARKOV_RAW_COLS)
                     for f in ("fraudTrain.csv", "fraudTest.csv")], ignore_index=True)
    _compare(raw)


def test_empates_e_primeira_transacao():
    """Mesmo horário no mesmo cartão, janelas exatamente no limite e cartão com uma transação."""
    base = {"merchant": "m1", "category": "food", "lat": 40.0, "long": -74.0, "city_pop": 5000,
            "dob": "1990-01-01", "merch_lat": 40.2, "merch_long": -74.1, "is_fraud": 0}
    times = ["2020-01-01 10:00:00", "2020-01-01 10:00:00", "2020-01-01 11:00:00",
             "2020-01-02 10:00:00", "2020-01-02 10:00:00", "2020-01-08 11:00:00", "2020-01-08 23:30:00"]
    rows = [{**base, "trans_date_trans_time": t, "cc_num": 1, "amt": 10.0 * (i + 1),
             "category": ["food", "food", "travel", "food", "travel", "food", "travel"][i],
             "merchant": f"m{i % 3}"} for i, t in enumerate(times)]
    rows.append({**base, "trans_date_trans_time": "2020-01-05 03:00:00", "cc_num": 2, "amt": 99.0})
    _compare(pd.DataFrame(rows))


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    import train_v3
    from fastapi.testclient import TestClient

    write_v2_raw(tmp_path, n_cards=80)
    monkeypatch.chdir(tmp_path)
    data_v2.build("sparkov")
    train_v3.main(["--threads", "1"])

    def make(mode):
        monkeypatch.setenv("FRAUD_V3_DB", str(tmp_path / f"{mode}.db"))
        monkeypatch.setenv("FRAUD_V3_MODE", mode)
        import app_v3
        return TestClient(app_v3.app)
    return make


TX = {"card_id": "777", "amount": 50.0, "merchant": "fraud_m1", "category": "shopping_net",
      "merchant_lat": 40.1, "merchant_long": -74.0, "card_lat": 40.0, "card_long": -74.2,
      "city_pop": 1000, "dob": "1985-03-01"}
SEQ = [("a", "2021-01-02T10:00:00", 20.0), ("b", "2021-01-02T10:30:00", 400.0),
       ("c", "2021-01-02T09:00:00", 35.0),          # atrasada: horário antes da última
       ("d", "2021-01-02T11:00:00", 900.0)]


@pytest.mark.slow
def test_api_incremental_igual_ao_completo(api_client):
    results = {}
    for mode in ("incremental", "completo"):
        with api_client(mode) as c:
            out = [c.post("/v3/transactions", json={**TX, "tx_id": i, "timestamp": ts, "amount": amt}).json()
                   for i, ts, amt in SEQ]
            assert c.get("/v3/health").json()["caminho_das_features"] == mode
        results[mode] = out
    inc, full = results["incremental"], results["completo"]
    assert [r["caminho"] for r in inc] == ["incremental", "incremental",
                                           "completo (transação atrasada)", "incremental"]
    assert all(r["caminho"] == "completo" for r in full)
    for a, b in zip(inc, full):
        assert a["probabilidade_fraude"] == pytest.approx(b["probabilidade_fraude"], abs=1e-9)
        assert a["transacoes_anteriores"] == b["transacoes_anteriores"]
    # a última vê as três anteriores, inclusive a atrasada (o estado foi reconstruído)
    assert inc[-1]["transacoes_anteriores"] == 3
