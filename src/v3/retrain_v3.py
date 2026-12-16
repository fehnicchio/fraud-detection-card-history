"""
retrain_v3.py — Retreino a partir do banco do serviço, com portão campeão × desafiante.

  1. lê todas as transações do SQLite do serviço e calcula as features com o pipeline do treino;
  2. rótulo: fraude se houve chargeback (POST /v3/transactions/{tx_id}/label); legítima se a
     transação tem mais de --delay-days e não foi contestada; mais nova que isso não entra;
  3. treina o desafiante e compara com o modelo atual (campeão) numa janela recente que nenhum
     dos dois viu, pelo custo (lifecycle.py);
  4. grava a versão em results/v3/sparkov/versions/<versão>/ e, se o desafiante ganhou,
     promove: copia para results/v3/sparkov/. A API passa a usá-lo depois de
     POST /v3/admin/reload (ou de reiniciar).

"Agora" é a transação mais recente do banco (os dados do Sparkov são de 2019–2020); use
--now para fixar outra data.

Uso (a partir da RAIZ):
    python src/v3/retrain_v3.py
    python src/v3/retrain_v3.py --dry-run          # treina e compara, sem promover
"""

import argparse
import json
import logging
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
import pandas as pd

import common  # noqa: E402
import data_v2  # noqa: E402
import lifecycle  # noqa: E402
from scorer import TO_SPARKOV  # noqa: E402
from store import HistoryStore  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def store_features(store: HistoryStore, maps: dict) -> pd.DataFrame:
    """Features de todas as transações do banco, com o pipeline do treino (data_v2)."""
    tx = store.transactions()
    raw = tx[list(TO_SPARKOV)].rename(columns=TO_SPARKOV)
    raw["trans_date_trans_time"] = pd.to_datetime(raw["trans_date_trans_time"], format="%Y-%m-%d %H:%M:%S")
    raw["is_fraud"] = (tx["fraud_confirmed"] == 1).astype(int)          # chargeback recebido
    return data_v2.features_for_entity(data_v2.sparkov_frame(raw), maps)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Retreino a partir do banco do serviço")
    ap.add_argument("--db", type=Path, default=Path("results/v3/history.db"))
    ap.add_argument("--artifacts", type=Path, default=common.ARTIFACTS)
    ap.add_argument("--now", default=None)
    ap.add_argument("--delay-days", type=float, default=30)
    ap.add_argument("--es-days", type=float, default=15)
    ap.add_argument("--hold-days", type=float, default=15)
    ap.add_argument("--fp-cost", type=float, default=None, help="padrão: o do modelo atual")
    ap.add_argument("--fast", action="store_true", help="learning rate 0.1 e no máx. 400 árvores")
    ap.add_argument("--dry-run", action="store_true", help="não promove, só compara")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    cfg = json.loads((a.artifacts / common.CONFIG_FILE).read_text(encoding="utf-8"))
    champion = lifecycle.Model.load(a.artifacts)
    fp_cost = a.fp_cost if a.fp_cost is not None else float(cfg["fp_cost"])
    cols, maps = cfg["feature_columns"], cfg["category_maps"]

    store = HistoryStore(a.db)
    now = pd.Timestamp(a.now or store.last_timestamp())
    logger.info(f"Lendo {a.db} e calculando features...")
    feats = store_features(store, maps)
    store.close()
    y = np.where(lifecycle.matured(feats["time"], now, a.delay_days), feats["is_fraud"].to_numpy(), 0)
    logger.info(f"  {len(feats):,} transações | agora = {now:%Y-%m-%d %H:%M} | "
                f"{int(lifecycle.matured(feats['time'], now, a.delay_days).sum()):,} já rotuladas")

    res = lifecycle.retrain(feats, cols, y, now, champion=champion, fp_cost=fp_cost,
                            delay_days=a.delay_days, es_days=a.es_days, hold_days=a.hold_days,
                            seed=a.seed, threads=a.threads,
                            **({"learning_rate": 0.1, "max_trees": 400} if a.fast else {}))
    rep = res["report"]
    if res["challenger"] is None:
        raise SystemExit(f"Retreino não feito: {rep['motivo']}")
    ch, ca = rep["desafiante_hold"], rep["campeao_hold"]
    logger.info(f"  Janela de comparação (hold): {rep['janelas']['hold'][0][:10]} → "
                f"{rep['janelas']['hold'][1][:10]} | {rep['n']['hold']:,} transações, "
                f"{rep['fraudes']['hold']} fraudes")
    logger.info(f"  {'':<14}{'custo':>10}{'PR-AUC':>9}{'alertas':>9}{'fraudes pegas':>15}")
    for name, m in (("campeão", ca), ("desafiante", ch)):
        logger.info(f"  {name:<14}{m['custo_total']:>10,.0f}{m['pr_auc'] or 0:>9.4f}{m['alertas']:>9,}"
                    f"{m['fraudes_pegas']:>8} de {m['fraudes_total']}")
    if rep.get("aviso"):
        logger.warning(f"  Atenção: {rep['aviso']}. Para uma comparação justa, rode o retreino com "
                       f"o banco avançado pelo menos --delay-days + --hold-days além desse ponto.")
    promote = res["promote"] and not a.dry_run
    out = lifecycle.publish(res["challenger"], a.artifacts, cols, maps, fp_cost, rep, promote)
    if promote:
        logger.info(f"✅ Versão {out['version']} promovida. Recarregue a API: POST /v3/admin/reload")
    else:
        why = "--dry-run" if a.dry_run else "o campeão teve custo menor ou igual"
        logger.info(f"Versão {out['version']} gravada em versions/, sem promover ({why}).")


if __name__ == "__main__":
    main()
