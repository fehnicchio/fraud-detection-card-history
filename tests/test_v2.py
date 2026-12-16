"""v2: features sem vazamento, split por data, uid do IEEE e execução de ponta a ponta."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "v2"))
import data_v2  # noqa: E402
import seq_model  # noqa: E402


def write_v2_raw(root: Path, n_cards: int = 60, seed: int = 0) -> None:
    """Sparkov e IEEE-CIS sintéticos, com rajadas de fraude por cartão (o histórico importa)."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2019-01-01")
    cats = ["grocery_pos", "gas_transport", "shopping_net", "misc_net"]
    rows = []
    for c in range(n_cards):
        n = int(rng.integers(40, 120))
        t = start + pd.to_timedelta(np.sort(rng.uniform(0, 700, n)), unit="D")
        fraud = np.zeros(n, int)
        if rng.random() < 0.6:                      # rajada: várias fraudes seguidas
            k = int(rng.integers(5, n - 5))
            fraud[k:k + 4] = 1
            t = t.to_numpy().copy()
            t[k:k + 4] = t[k] + np.arange(4) * np.timedelta64(20, "m")
            t = pd.DatetimeIndex(np.sort(t))
        amt = np.where(fraud == 1, rng.lognormal(6, .5, n), rng.lognormal(3.5, .8, n)).round(2)
        lat, lon = rng.uniform(30, 45), rng.uniform(-110, -80)
        for i in range(n):
            rows.append({"trans_date_trans_time": t[i].strftime("%Y-%m-%d %H:%M:%S"),
                         "cc_num": 4000_0000_0000 + c, "merchant": f"fraud_m{rng.integers(0, 30)}",
                         "category": cats[rng.integers(0, 4)], "amt": amt[i], "lat": lat, "long": lon,
                         "city_pop": int(rng.integers(500, 500_000)), "dob": "1980-05-01",
                         "merch_lat": lat + rng.normal(0, .5), "merch_long": lon + rng.normal(0, .5),
                         "unix_time": 0, "is_fraud": fraud[i]})
    sp = pd.DataFrame(rows)
    (root / "data/raw/fraud-train-test").mkdir(parents=True, exist_ok=True)
    half = len(sp) // 2
    sp.iloc[:half].to_csv(root / "data/raw/fraud-train-test/fraudTrain.csv", index=False)
    sp.iloc[half:].to_csv(root / "data/raw/fraud-train-test/fraudTest.csv", index=False)

    # IEEE: o mesmo cliente tem card1/addr1 fixos e D1 = dias desde o início do cartão
    rows = []
    for c in range(n_cards):
        card_start = int(rng.integers(0, 30))
        n = int(rng.integers(1, 60))
        days = np.sort(rng.uniform(card_start, 180, n))
        fraud = (rng.random(n) < 0.08).astype(int)
        for i in range(n):
            dt = int(days[i] * 86_400)
            rows.append({"TransactionID": len(rows), "isFraud": fraud[i], "TransactionDT": dt,
                         "TransactionAmt": float(rng.lognormal(6 if fraud[i] else 4, .7)),
                         "ProductCD": "WCHR"[c % 4], "card1": 1000 + c // 2, "card4": "visa",
                         "card6": "debit", "addr1": 100 + c, "dist1": np.nan if c % 3 else 5.0,
                         "P_emaildomain": "gmail.com", "C1": 1, "C2": 1, "C13": i, "C14": 1,
                         "D1": int(days[i]) - card_start, "D4": np.nan, "M4": ["M0", "M2", None][c % 3]})
    (root / "data/raw/ieee-cis").mkdir(parents=True, exist_ok=True)
    tx = pd.DataFrame(rows)
    tx.to_csv(root / "data/raw/ieee-cis/train_transaction.csv", index=False)
    ident = tx[["TransactionID"]].iloc[::2].assign(
        DeviceType=lambda d: np.where(d.TransactionID % 4 == 0, "mobile", "desktop"),
        id_01=-5.0, id_12="Found")
    ident.to_csv(root / "data/raw/ieee-cis/train_identity.csv", index=False)


@pytest.fixture
def v2_project(tmp_path, monkeypatch):
    write_v2_raw(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_features_nao_olham_o_futuro(v2_project):
    """Cortar o futuro não pode mudar nenhuma feature das transações que sobraram."""
    raw = data_v2.load_sparkov()
    full = data_v2.add_history_features(data_v2.add_tx_features(data_v2.sort_for_history(raw)))
    cut = raw["time"].quantile(0.6)
    past = data_v2.add_history_features(data_v2.add_tx_features(
        data_v2.sort_for_history(raw[raw["time"] < cut])))
    cols = data_v2.HIST_FEATURES + data_v2.RECENT_FEATURES + ["merchant_new"]
    merged = past.merge(full, on=["entity", "time", "amount"], suffixes=("_p", "_f"))
    assert len(merged) == len(past)
    for c in cols:
        np.testing.assert_allclose(merged[f"{c}_p"], merged[f"{c}_f"], atol=1e-9, err_msg=c)


def test_contagens_de_janela(v2_project):
    df = pd.DataFrame({"entity": ["a"] * 4 + ["b"] * 2, "amount": [10, 20, 30, 40, 5, 5], "cat": "x",
                       "time": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:30", "2020-01-01 02:00",
                                               "2020-01-09 00:00", "2020-01-01 00:10", "2020-01-01 00:20"])})
    f = data_v2.add_history_features(data_v2.add_tx_features(data_v2.sort_for_history(df)))
    assert f["cnt_1h"].tolist() == [0, 1, 0, 0, 0, 1]
    assert f["cnt_24h"].tolist() == [0, 1, 2, 0, 0, 1]
    assert f["n_prev"].tolist() == [0, 1, 2, 3, 0, 1]
    assert f["amt_vs_past_max"].iloc[1] > 0 and f["cat_new"].tolist() == [1, 0, 0, 0, 1, 0]
    assert f["prev_amt_1"].tolist()[:2] == [-1.0, pytest.approx(np.log1p(10))]
    assert f["prev_amt_1"].iloc[4] == -1.0                          # b não herda nada de a
    assert f["amt_sum_1h_log"].iloc[1] == pytest.approx(np.log1p(10))
    assert f["same_cat_cnt_24h"].tolist() == [0, 1, 2, 0, 0, 1]
    assert f["night_cnt_24h"].tolist() == [0, 1, 2, 0, 0, 1]       # 00:00–00:30 contam como noite


def test_split_por_data_e_uid_do_ieee(v2_project):
    for source in ("sparkov", "ieee"):
        df = data_v2.build(source)
        tr, va, te = (df[df["split"] == s]["time"] for s in ("train", "val", "test"))
        assert tr.max() < va.min() and va.max() < te.min()
    ieee = pd.read_pickle("data/processed/v2/ieee.pkl")
    # dois clientes por card1 (addr1 diferente) → uid separa os dois
    assert ieee["entity"].nunique() > ieee["entity"].str.split("_").str[0].nunique()
    meta = json.loads(Path("data/processed/v2/ieee_meta.json").read_text(encoding="utf-8"))
    assert meta["clock_is_real"] is False
    f = meta["features"]
    # colunas ampliadas e identidade entram pelos prefixos x_ (numérica) e k_ (categórica)
    assert {"x_C1_log", "x_D1_norm", "x_id_01", "x_card2"} - set(f["tx_num"]) == {"x_card2"}  # card2 não existe no CSV
    assert {"k_DeviceType_code", "k_M4_code", "k_id_12_code", "k_card6_code"} <= set(f["tx_codes"])
    assert ieee["x_id_01"].isna().mean() == pytest.approx(0.5, abs=0.01)  # metade sem identidade


def test_janela_da_gru_respeita_a_entidade():
    ent = np.array(["a", "a", "a", "b", "b"])
    x = np.arange(5, dtype=np.float32)[:, None] + 1
    d = seq_model.SeqData(ent, x, np.ones(5, int), window=3)
    xn, _ = d.batch(np.array([2, 4]))
    assert xn[0, :, 0].tolist() == [1, 2, 3]          # a: três passos
    assert xn[1, :, 0].tolist() == [0, 4, 5]          # b: um passo de padding, nada de "a"
    assert xn[1, :, 1].tolist() == [0, 1, 1]          # flag de passo válido
    xs, _ = d.batch(np.array([4]), donors=np.array([2]))
    assert xs[0, :, 0].tolist() == [1, 2, 5]          # histórico do doador + transação atual


@pytest.mark.slow
def test_v2_ponta_a_ponta(v2_project):
    import run_v2

    for source in ("sparkov", "ieee"):
        data_v2.build(source)
        run_v2.main(["--source", source, "--epochs", "2", "--bootstrap", "5", "--threads", "1"])
        m = json.loads(Path(f"results/v2/{source}/metrics.json").read_text(encoding="utf-8"))
        assert [r["model"] for r in m["models"]] == ["xgb_tx", "xgb_hist", "xgb_recent", "gru", "ensemble"]
        assert m["ablation_gru"] is not None
        assert Path(f"results/v2/{source}/gru.pt").exists()
