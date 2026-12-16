"""
replay_v3.py — O serviço v3 reproduz a avaliação? E quanto tempo leva por transação?

Para N cartões sorteados:
  1. carrega no SQLite o histórico deles ANTES do período de teste (treino + validação);
  2. reenvia as transações do período de teste, uma a uma e em ordem de tempo, pelo mesmo
     caminho do serviço, gravando cada uma depois de pontuar;
  3. compara a nota de cada transação com a nota em lote (features do data_v2, mesmo modelo).

Caminhos (--mode):
  incremental  estado por cartão (incremental.py); a carga inicial monta o estado de cada cartão
  completo     refaz as features sobre o histórico inteiro a cada transação (v3.0)
  ambos        roda os dois e compara também as features de um com as do outro

Uso (a partir da RAIZ, depois do train_v3.py):
    python src/v3/replay_v3.py
    python src/v3/replay_v3.py --mode incremental --cards 50 --max-tx 5000
    python src/v3/replay_v3.py --mode incremental --motivos sempre     # custo dos motivos
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
import pandas as pd

import common  # noqa: E402
import data_v2  # noqa: E402
import incremental  # noqa: E402
from scorer import TO_SPARKOV, Scorer  # noqa: E402
from store import HistoryStore  # noqa: E402

FROM_SPARKOV = {v: k for k, v in TO_SPARKOV.items()}


def run_full(scorer, past, test, tmp, reasons):
    store = HistoryStore(Path(tmp) / "completo.db")
    store.insert_many(past)
    raw, times, feats = [], [], []
    for tx in test.to_dict("records"):
        t0 = time.perf_counter()
        row = scorer.features(tx, store.history(tx["card_id"], tx["timestamp"]))
        values = {c: float(row[c]) for c in scorer.columns + ["n_prev"]}
        res = scorer.score_values(tx, values, reasons)
        store.insert(tx, score=res["probabilidade_fraude"], alert=res["alerta"])
        times.append(time.perf_counter() - t0)
        raw.append(res["score_bruto"])
        feats.append(values)
    store.close()
    return np.array(raw), np.array(times), feats, 0.0


def run_incremental(scorer, past, test, tmp, reasons):
    store = HistoryStore(Path(tmp) / "incremental.db")
    store.insert_many(past)
    t0 = time.perf_counter()
    for card, hist in past.groupby("card_id", sort=False):
        store.put_state(card, incremental.state_from_history(hist))
    load_s = time.perf_counter() - t0
    raw, times, feats = [], [], []
    for tx in test.to_dict("records"):
        t0 = time.perf_counter()
        state = store.get_state(tx["card_id"]) or incremental.empty_state()
        values = incremental.features(state, tx, scorer.maps)
        res = scorer.score_values(tx, values, reasons)
        store.insert_with_state(tx, incremental.update(state, tx, values),
                                score=res["probabilidade_fraude"], alert=res["alerta"])
        times.append(time.perf_counter() - t0)
        raw.append(res["score_bruto"])
        feats.append(values)
    store.close()
    return np.array(raw), np.array(times), feats, load_s


def main(argv=None):
    ap = argparse.ArgumentParser(description="Confere o serviço v3 contra a avaliação em lote")
    ap.add_argument("--mode", choices=["incremental", "completo", "ambos"], default="ambos")
    ap.add_argument("--cards", type=int, default=20)
    ap.add_argument("--max-tx", type=int, default=2000, help="limite de transações reenviadas")
    ap.add_argument("--motivos", choices=["alerta", "sempre"], default="alerta",
                    help="calcular os motivos só nos alertas (padrão do serviço) ou em todas")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw", type=Path, default=data_v2.RAW)
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed/v2"))
    ap.add_argument("--artifacts", type=Path, default=common.ARTIFACTS)
    a = ap.parse_args(argv)

    scorer = Scorer(a.artifacts)
    meta = json.loads((a.data_dir / "sparkov_meta.json").read_text(encoding="utf-8"))
    cut_test = pd.Timestamp(meta["cut_test"])

    # transações brutas, na ordem do arquivo (a mesma do treino)
    raw = pd.concat([pd.read_csv(a.raw / "fraud-train-test" / f, usecols=data_v2.SPARKOV_RAW_COLS)
                     for f in ("fraudTrain.csv", "fraudTest.csv")], ignore_index=True)
    cards = pd.Series(raw["cc_num"].unique()).sample(n=min(a.cards, raw["cc_num"].nunique()),
                                                     random_state=a.seed)
    raw = raw[raw["cc_num"].isin(set(cards))].copy()
    raw["_t"] = pd.to_datetime(raw["trans_date_trans_time"], format="%Y-%m-%d %H:%M:%S")
    raw = raw.sort_values(["cc_num", "_t"], kind="stable")
    svc = raw.rename(columns=FROM_SPARKOV)
    svc["card_id"] = svc["card_id"].astype(str)
    svc["tx_id"] = [f"r{i}" for i in range(len(svc))]

    past = svc[svc["_t"] < cut_test]
    test = svc[svc["_t"] >= cut_test].sort_values("_t", kind="stable").head(a.max_tx)

    # nota em lote: features do data_v2 (as mesmas do treino) para as linhas do teste
    batch = pd.read_pickle(a.data_dir / "sparkov.pkl")
    batch = batch[batch["entity"].isin(set(svc["card_id"])) & (batch["split"] == "test")]
    batch_key = pd.DataFrame({"card_id": batch["entity"].to_numpy(), "_t": batch["time"].to_numpy(),
                              "amount": batch["amount"].to_numpy(),
                              "batch_raw": scorer.raw_scores(batch[scorer.columns].to_numpy(dtype=np.float32))})
    test = test.merge(batch_key, on=["card_id", "_t", "amount"], how="left", validate="one_to_one")
    if test["batch_raw"].isna().any():
        raise SystemExit(f"{int(test['batch_raw'].isna().sum())} transações sem par no lote.")
    batch_prob = common.calibrate(test["batch_raw"].to_numpy(), scorer.cal_x, scorer.cal_y)
    batch_dec = common.decide(batch_prob, test["amount"].to_numpy(), scorer.fp_cost)

    print(f"\nReplay: {len(cards)} cartões | histórico carregado: {len(past):,} | "
          f"reenviadas: {len(test):,} ({int(test['is_fraud'].sum())} fraudes)")
    modes = ["incremental", "completo"] if a.mode == "ambos" else [a.mode]
    runners = {"incremental": run_incremental, "completo": run_full}
    ok, feats_by_mode = True, {}
    with tempfile.TemporaryDirectory() as tmp:
        for mode in modes:
            online, times, feats, load_s = runners[mode](scorer, past, test, tmp, a.motivos)
            feats_by_mode[mode] = feats
            diff = np.abs(online - test["batch_raw"].to_numpy())
            prob = common.calibrate(online, scorer.cal_x, scorer.cal_y)
            flips = int((common.decide(prob, test["amount"].to_numpy(), scorer.fp_cost) != batch_dec).sum())
            ms = times * 1000
            print(f"\n  [{mode}]")
            if mode == "incremental":
                print(f"    Carga inicial do estado: {load_s:.1f} s para {len(cards)} cartões")
            print(f"    Maior diferença de nota (serviço × lote): {diff.max():.2e}")
            print(f"    Decisões diferentes:                      {flips}")
            print(f"    Tempo por transação: {ms.mean():.1f} ms (média) | "
                  f"{np.percentile(ms, 95):.1f} ms (p95) | {ms.max():.1f} ms (máx)")
            alerted = common.decide(prob, test["amount"].to_numpy(), scorer.fp_cost)
            if a.motivos == "alerta" and alerted.any():
                print(f"      sem alerta: {ms[~alerted].mean():.1f} ms | com alerta (calcula motivos): "
                      f"{ms[alerted].mean():.1f} ms ({int(alerted.sum())} transações)")
            ok &= bool(diff.max() < 1e-5 and flips == 0)

    if len(feats_by_mode) == 2:
        inc = pd.DataFrame(feats_by_mode["incremental"])[scorer.columns]
        full = pd.DataFrame(feats_by_mode["completo"])[scorer.columns]
        worst = (inc - full).abs().max().sort_values(ascending=False)
        print(f"\n  Maior diferença de feature (incremental × completo): {worst.iloc[0]:.2e} "
              f"({worst.index[0]})")

    print("\n✅ O serviço reproduz a avaliação." if ok else "\n❌ O serviço NÃO reproduz a avaliação.")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
