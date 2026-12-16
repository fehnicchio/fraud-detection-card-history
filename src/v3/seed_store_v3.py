"""
seed_store_v3.py — Carrega no banco do serviço o histórico do Sparkov até uma data, com os
retornos de fraude (chargebacks) já conhecidos. Serve para o serviço começar com histórico
e para demonstrar o retreino a partir do banco (retrain_v3.py).

As fraudes entram com fraud_confirmed = 1. As transações legítimas ficam sem retorno (NULL),
como na vida real: ninguém confirma que uma compra era legítima; ela passa a contar como
legítima quando fica mais velha que o atraso do chargeback sem ter sido contestada.

Uso (a partir da RAIZ):
    python src/v3/seed_store_v3.py                          # até o início do teste da v2
    python src/v3/seed_store_v3.py --until 2020-08-01 --cards 200 --replace
"""

import argparse
import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import pandas as pd

import common  # noqa: E402,F401
import data_v2  # noqa: E402
from scorer import TO_SPARKOV  # noqa: E402
from store import HistoryStore  # noqa: E402

FROM_SPARKOV = {v: k for k, v in TO_SPARKOV.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Carrega histórico do Sparkov no banco do serviço")
    ap.add_argument("--db", type=Path, default=Path("results/v3/history.db"))
    ap.add_argument("--until", default=None, help="carrega transações antes desta data (padrão: início do teste)")
    ap.add_argument("--cards", type=int, default=None, help="só N cartões sorteados (padrão: todos)")
    ap.add_argument("--replace", action="store_true", help="apaga o banco existente antes")
    ap.add_argument("--raw", type=Path, default=data_v2.RAW)
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed/v2"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    if a.db.exists():
        if not a.replace:
            raise SystemExit(f"{a.db} já existe. Use --replace para recriar.")
        for suffix in ("", "-wal", "-shm"):
            Path(str(a.db) + suffix).unlink(missing_ok=True)
    until = pd.Timestamp(a.until or json.loads(
        (a.data_dir / "sparkov_meta.json").read_text(encoding="utf-8"))["cut_test"])

    raw = pd.concat([pd.read_csv(a.raw / "fraud-train-test" / f, usecols=data_v2.SPARKOV_RAW_COLS)
                     for f in ("fraudTrain.csv", "fraudTest.csv")], ignore_index=True)
    if a.cards:
        cards = pd.Series(raw["cc_num"].unique()).sample(n=a.cards, random_state=a.seed)
        raw = raw[raw["cc_num"].isin(set(cards))]
    raw = raw[pd.to_datetime(raw["trans_date_trans_time"]) < until]
    svc = raw.rename(columns=FROM_SPARKOV)
    svc["card_id"] = svc["card_id"].astype(str)
    svc["tx_id"] = [f"seed{i}" for i in range(len(svc))]
    svc["fraud_confirmed"] = svc["is_fraud"].where(svc["is_fraud"] == 1)   # só chargebacks

    t0 = time.perf_counter()
    store = HistoryStore(a.db)
    store.insert_many(svc)
    stats = store.stats()
    store.close()
    print(f"✅ {a.db}: {stats['transacoes']:,} transações de {stats['cartoes']:,} cartões até "
          f"{until:%Y-%m-%d} ({stats['com_retorno']:,} chargebacks) em {time.perf_counter() - t0:.0f}s")
    print("   O estado incremental de cada cartão é montado na primeira transação dele na API.")


if __name__ == "__main__":
    main()
