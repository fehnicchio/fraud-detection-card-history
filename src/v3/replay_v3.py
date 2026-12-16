"""
replay_v3.py — O serviço v3 reproduz a avaliação?

Para N cartões sorteados:
  1. carrega no SQLite o histórico deles ANTES do período de teste (treino + validação);
  2. reenvia as transações do período de teste, uma a uma e em ordem de tempo, pelo mesmo
     caminho do serviço (histórico do SQLite + Scorer), gravando cada uma depois de pontuar;
  3. compara a nota de cada transação com a nota em lote (features do data_v2, mesmo modelo).

Também mede o tempo por transação. Uso (a partir da RAIZ, depois do train_v3.py):
    python src/v3/replay_v3.py
    python src/v3/replay_v3.py --cards 50 --max-tx 3000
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
from scorer import TO_SPARKOV, Scorer  # noqa: E402
from store import HistoryStore  # noqa: E402

FROM_SPARKOV = {v: k for k, v in TO_SPARKOV.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Confere o serviço v3 contra a avaliação em lote")
    ap.add_argument("--cards", type=int, default=20)
    ap.add_argument("--max-tx", type=int, default=2000, help="limite de transações reenviadas")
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
    cards = pd.Series(raw["cc_num"].unique()).sample(n=a.cards, random_state=a.seed)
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
    batch_raw = scorer.raw_scores(batch[scorer.columns].to_numpy(dtype=np.float32))
    batch_key = pd.DataFrame({"card_id": batch["entity"].to_numpy(), "_t": batch["time"].to_numpy(),
                              "amount": batch["amount"].to_numpy(), "batch_raw": batch_raw})

    with tempfile.TemporaryDirectory() as tmp:
        store = HistoryStore(Path(tmp) / "replay.db")
        store.insert_many(past)
        online, times = [], []
        for tx in test.to_dict("records"):
            t0 = time.perf_counter()
            res = scorer.score(tx, store.history(tx["card_id"], tx["timestamp"]))
            store.insert(tx, score=res["probabilidade_fraude"], alert=res["alerta"])
            times.append(time.perf_counter() - t0)
            online.append(res["score_bruto"])
        store.close()

    test = test.assign(online_raw=online)
    cmp = test.merge(batch_key, on=["card_id", "_t", "amount"], how="left", validate="one_to_one")
    if cmp["batch_raw"].isna().any():
        raise SystemExit(f"{int(cmp['batch_raw'].isna().sum())} transações sem par no lote.")
    diff = (cmp["online_raw"] - cmp["batch_raw"]).abs()
    prob_on = common.calibrate(cmp["online_raw"], scorer.cal_x, scorer.cal_y)
    prob_b = common.calibrate(cmp["batch_raw"], scorer.cal_x, scorer.cal_y)
    flips = int((common.decide(prob_on, cmp["amount"], scorer.fp_cost)
                 != common.decide(prob_b, cmp["amount"], scorer.fp_cost)).sum())
    ms = np.array(times) * 1000

    print(f"\nReplay: {a.cards} cartões | histórico carregado: {len(past):,} | "
          f"reenviadas: {len(test):,} ({int(cmp['is_fraud'].sum())} fraudes)")
    print(f"  Maior diferença de nota (serviço × lote): {diff.max():.2e}")
    print(f"  Decisões diferentes:                      {flips}")
    print(f"  Tempo por transação: {ms.mean():.1f} ms (média) | {np.percentile(ms, 95):.1f} ms (p95) "
          f"| {ms.max():.1f} ms (máx)")
    ok = diff.max() < 1e-5 and flips == 0
    print("\n✅ O serviço reproduz a avaliação." if ok else "\n❌ O serviço NÃO reproduz a avaliação.")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
