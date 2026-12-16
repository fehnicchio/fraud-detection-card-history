"""
simulate_v3.py — Vale a pena retreinar? Simulação do modelo em produção, período a período.

O modelo entra "no ar" em --start (padrão: início da validação da v2, 21/06/2020) e o tempo
avança em períodos de --period-days (padrão 30). Em cada período:
  - as transações do período são pontuadas e decididas por custo;
  - os rótulos chegam com --delay-days de atraso (chargebacks): só transações mais antigas
    que isso entram em qualquer treino;
  - no fim do período, um desafiante é treinado com tudo o que já está rotulado e substitui o
    campeão só se tiver custo menor numa janela recente que nenhum dos dois viu (lifecycle.py).

Duas estratégias, com o mesmo primeiro modelo:
  fixo        nunca retreina
  retreino    retreina todo período, com o portão campeão × desafiante

Também mostra, por período, a taxa de alerta e o PSI das notas contra a referência do modelo
em uso (deriva). As features vêm do data_v2 (as mesmas do serviço, conferido no replay_v3.py).

Uso (a partir da RAIZ, depois de `python src/v2/data_v2.py --source sparkov`):
    python src/v3/simulate_v3.py
    python src/v3/simulate_v3.py --fast                    # árvores mais rápidas (lr 0.1)
    python src/v3/simulate_v3.py --delay-days 45 --period-days 15

Saída: results/v3/sparkov/simulation.json
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
import pandas as pd

import common  # noqa: E402
import lifecycle  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Simulação do ciclo de retreino")
    ap.add_argument("--start", default=None, help="data em que o modelo entra no ar (padrão: início da validação)")
    ap.add_argument("--period-days", type=float, default=30)
    ap.add_argument("--delay-days", type=float, default=30, help="atraso até o rótulo (chargeback)")
    ap.add_argument("--es-days", type=float, default=15)
    ap.add_argument("--hold-days", type=float, default=15)
    ap.add_argument("--fp-cost", type=float, default=10.0)
    ap.add_argument("--fast", action="store_true", help="learning rate 0.1 e no máx. 400 árvores")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed/v2"))
    ap.add_argument("--out", type=Path, default=common.ARTIFACTS / "simulation.json")
    a = ap.parse_args(argv)

    df = pd.read_pickle(a.data_dir / "sparkov.pkl")
    meta = json.loads((a.data_dir / "sparkov_meta.json").read_text(encoding="utf-8"))
    F = meta["features"]
    cols = F["tx_num"] + F["tx_codes"] + F["hist"] + F["recent"]
    df = df.sort_values("time", kind="stable").reset_index(drop=True)
    y_true = df["is_fraud"].to_numpy().astype(int)
    X = df[cols].to_numpy(dtype=np.float32)
    amount = df["amount"].to_numpy()
    t = df["time"]
    start = pd.Timestamp(a.start or meta["cut_val"])
    end = t.max()
    fit_kw = dict(fp_cost=a.fp_cost, delay_days=a.delay_days, es_days=a.es_days,
                  hold_days=a.hold_days, seed=a.seed, threads=a.threads,
                  **({"learning_rate": 0.1, "max_trees": 400} if a.fast else {}))

    def labels_at(now):
        # na simulação, o rótulo verdadeiro fica disponível depois do atraso
        return np.where(lifecycle.matured(t, now, a.delay_days), y_true, 0)

    logger.info(f"Modelo no ar em {start:%Y-%m-%d} | períodos de {a.period_days:g} dias | "
                f"rótulos com {a.delay_days:g} dias de atraso | custo de alerta falso {a.fp_cost:g}")
    first = lifecycle.retrain(df, cols, labels_at(start), start, champion=None, **fit_kw)
    if first["challenger"] is None:
        raise SystemExit(f"Não deu para treinar o primeiro modelo: {first['report'].get('motivo')}")
    static = current = first["challenger"]
    static.info["version"] = current.info["version"] = "inicial"
    logger.info(f"  modelo inicial: {first['report']['arvores']} árvores, treinado até "
                f"{first['report']['janelas']['treino_ate'][:10]} ({first['report']['segundos_treino']:.0f}s)")

    periods, retrains, version_n = [], [], 0
    p_start = start
    while p_start < end:
        p_end = min(p_start + a.period_days * lifecycle.DAY, end + lifecycle.DAY)
        m = ((t >= p_start) & (t < p_end)).to_numpy()
        row = {"inicio": f"{p_start:%Y-%m-%d}", "fim": f"{p_end:%Y-%m-%d}", "n": int(m.sum()),
               "fraudes": int(y_true[m].sum()), "modelo_retreino": current.info["version"]}
        for name, model in (("fixo", static), ("retreino", current)):
            prob = model.prob(X[m])
            ev = lifecycle.evaluate(y_true[m], prob, amount[m], a.fp_cost)
            ev["psi"] = round(lifecycle.psi(model.info["reference"], prob), 4)
            row[name] = ev
        periods.append(row)
        logger.info(f"  {row['inicio']} → {row['fim']}: custo fixo {row['fixo']['custo_total']:>9,.0f} | "
                    f"retreino {row['retreino']['custo_total']:>9,.0f} ({row['modelo_retreino']}) | "
                    f"PSI {row['retreino']['psi']:.3f} | alerta {row['retreino']['taxa_de_alerta']:.4f}")

        p_start = p_end
        if p_start >= end:
            break
        res = lifecycle.retrain(df, cols, labels_at(p_start), p_start, champion=current, **fit_kw)
        rep = res["report"]
        if res["challenger"] is not None and res["promote"]:
            version_n += 1
            res["challenger"].info["version"] = f"v{version_n}"
            current = res["challenger"]
        retrains.append(rep)
        if res["challenger"] is None:
            logger.info(f"  retreino em {p_start:%Y-%m-%d}: {rep['motivo']}")
        else:
            logger.info(f"  retreino em {p_start:%Y-%m-%d}: hold custo campeão "
                        f"{rep['campeao_hold']['custo_total']:,.0f} × desafiante "
                        f"{rep['desafiante_hold']['custo_total']:,.0f} → {rep['decisao']} "
                        f"({rep['segundos_treino']:.0f}s)")

    total = {k: round(sum(p[k]["custo_total"] for p in periods), 2) for k in ("fixo", "retreino")}
    caught = {k: sum(p[k]["fraudes_pegas"] for p in periods) for k in ("fixo", "retreino")}
    n_fraud = sum(p["fraudes"] for p in periods)
    logger.info("\n" + "=" * 80)
    logger.info(f"  {'estratégia':<12}{'custo total':>14}{'fraudes pegas':>18}")
    for k in ("fixo", "retreino"):
        logger.info(f"  {k:<12}{total[k]:>14,.0f}{caught[k]:>11,} de {n_fraud:,}")
    diff = (total["fixo"] - total["retreino"]) / total["fixo"] if total["fixo"] else 0
    logger.info(f"  Retreinar {'reduziu' if diff > 0 else 'aumentou'} o custo em {abs(diff):.1%}. "
                f"Promoções: {version_n} de {len(retrains)} retreinos.")
    logger.info("=" * 80)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
                                 "inicio": str(start), "periodos": periods, "retreinos": retrains,
                                 "total": total, "fraudes_pegas": caught, "fraudes": n_fraud},
                                indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"✅ {a.out}")


if __name__ == "__main__":
    main()
