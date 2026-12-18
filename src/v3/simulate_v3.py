"""
simulate_v3.py — Quando vale a pena retreinar? Simulação do modelo em produção, período a período.

O modelo entra "no ar" em --start (padrão: início da validação da v2, 21/06/2020) e o tempo
avança em períodos de --period-days (padrão 30). Os rótulos chegam com --delay-days de atraso
(chargebacks): só transações mais antigas que isso entram em treino ou na medida de recall.

Três estratégias, a partir do mesmo modelo inicial:
  fixo      nunca retreina
  mensal    retreina no fim de todo período e passa pelo portão campeão × desafiante
  gatilho   no fim de cada período, verifica os gatilhos (PSI, taxa de alerta, recall nos
            chargebacks maduros, idade do modelo) e só retreina se algum disparar; o desafiante
            passa pelo mesmo portão
Portão (--gate): "bootstrap" (padrão; promove com ≥ --confidence de chance de custo menor no hold)
ou "simples" (v3.3: qualquer custo menor no hold).

Deriva artificial (--drift-at DATA): experimento CONTROLADO para ver o retreino agindo. A partir
da data, as fraudes passam a imitar compras comuns: valor entre 5% e 20% do original, horário
comercial (10h–17h) e categorias das mais usadas por clientes legítimos. As features são
recalculadas a partir do CSV bruto, com o mesmo pipeline do treino. Não é um resultado sobre o
Sparkov: serve para mostrar se o ciclo reage quando o padrão muda.

Uso (a partir da RAIZ, depois de `python src/v2/data_v2.py --source sparkov`):
    python src/v3/simulate_v3.py --fast
    python src/v3/simulate_v3.py --fast --drift-at 2020-09-01
    python src/v3/simulate_v3.py --fast --gate simples            # portão da v3.3, para comparar

Saída: results/v3/sparkov/simulation.json (ou simulation_drift.json com --drift-at)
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

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)
STRATEGIES = ("fixo", "mensal", "gatilho")


def apply_drift(raw: pd.DataFrame, at: pd.Timestamp, seed: int = 0) -> pd.DataFrame:
    """Fraudes a partir de `at` passam a imitar compras comuns (valor baixo, horário comercial)."""
    raw = raw.copy()
    rng = np.random.default_rng(seed)
    t = pd.to_datetime(raw["trans_date_trans_time"], format="%Y-%m-%d %H:%M:%S")
    m = ((raw["is_fraud"] == 1) & (t >= at)).to_numpy()
    n = int(m.sum())
    common_cats = (raw.loc[raw["is_fraud"] == 0, "category"].value_counts().index[:4].tolist())
    raw.loc[m, "amt"] = np.round(np.clip(raw.loc[m, "amt"].to_numpy() * rng.uniform(0.05, 0.2, n), 1, None), 2)
    new_t = t[m].dt.normalize() + pd.to_timedelta(rng.uniform(10, 17, n), unit="h")
    raw.loc[m, "trans_date_trans_time"] = new_t.dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy()
    raw.loc[m, "category"] = rng.choice(common_cats, n)
    logger.info(f"  deriva artificial: {n:,} fraudes a partir de {at:%Y-%m-%d} viraram compras "
                f"comuns (categorias {', '.join(common_cats)})")
    return raw


def load(a, meta) -> pd.DataFrame:
    if not a.drift_at:
        return pd.read_pickle(a.data_dir / "sparkov.pkl")
    raw = pd.concat([pd.read_csv(a.raw / "fraud-train-test" / f, usecols=data_v2.SPARKOV_RAW_COLS)
                     for f in ("fraudTrain.csv", "fraudTest.csv")], ignore_index=True)
    raw = apply_drift(raw, pd.Timestamp(a.drift_at), a.seed)
    logger.info("  recalculando as features com a deriva...")
    return data_v2.features_for_entity(data_v2.sparkov_frame(raw), meta["category_maps"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Simulação do ciclo de retreino")
    ap.add_argument("--start", default=None, help="data em que o modelo entra no ar (padrão: início da validação)")
    ap.add_argument("--period-days", type=float, default=30)
    ap.add_argument("--delay-days", type=float, default=30, help="atraso até o rótulo (chargeback)")
    ap.add_argument("--es-days", type=float, default=15)
    ap.add_argument("--hold-days", type=float, default=15)
    ap.add_argument("--fp-cost", type=float, default=10.0)
    ap.add_argument("--gate", choices=["bootstrap", "simples"], default="bootstrap")
    ap.add_argument("--confidence", type=float, default=0.9)
    ap.add_argument("--max-age-days", type=float, default=90, help="gatilho por idade do modelo")
    ap.add_argument("--drift-at", default=None, help="data da deriva artificial (experimento controlado)")
    ap.add_argument("--fast", action="store_true", help="learning rate 0.1 e no máx. 400 árvores")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--raw", type=Path, default=data_v2.RAW)
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed/v2"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    out = a.out or common.ARTIFACTS / ("simulation_drift.json" if a.drift_at else "simulation.json")

    meta = json.loads((a.data_dir / "sparkov_meta.json").read_text(encoding="utf-8"))
    F = meta["features"]
    cols = F["tx_num"] + F["tx_codes"] + F["hist"] + F["recent"]
    df = load(a, meta).sort_values("time", kind="stable").reset_index(drop=True)
    y_true = df["is_fraud"].to_numpy().astype(int)
    X = df[cols].to_numpy(dtype=np.float32)
    amount = df["amount"].to_numpy()
    t = df["time"]
    start = pd.Timestamp(a.start or meta["cut_val"])
    end = t.max()
    fit_kw = dict(fp_cost=a.fp_cost, delay_days=a.delay_days, es_days=a.es_days,
                  hold_days=a.hold_days, seed=a.seed, threads=a.threads, gate=a.gate,
                  confidence=a.confidence,
                  **({"learning_rate": 0.1, "max_trees": 400} if a.fast else {}))

    def labels_at(now):
        # na simulação, o rótulo verdadeiro fica disponível depois do atraso
        return np.where(lifecycle.matured(t, now, a.delay_days), y_true, 0)

    logger.info(f"Modelo no ar em {start:%Y-%m-%d} | períodos de {a.period_days:g} dias | "
                f"rótulos com {a.delay_days:g} dias de atraso | custo de alerta falso {a.fp_cost:g} | "
                f"portão {a.gate}")
    first = lifecycle.retrain(df, cols, labels_at(start), start, champion=None, **fit_kw)
    if first["challenger"] is None:
        raise SystemExit(f"Não deu para treinar o primeiro modelo: {first['report'].get('motivo')}")
    first["challenger"].info["version"] = "inicial"
    models = {s: first["challenger"] for s in STRATEGIES}
    n_versions = {s: 0 for s in STRATEGIES}
    logger.info(f"  modelo inicial: {first['report']['arvores']} árvores, treinado até "
                f"{first['report']['janelas']['treino_ate'][:10]} ({first['report']['segundos_treino']:.0f}s)")

    periods, events = [], []
    p_start = start
    while p_start < end:
        p_end = min(p_start + a.period_days * lifecycle.DAY, end + lifecycle.DAY)
        m = ((t >= p_start) & (t < p_end)).to_numpy()
        row = {"inicio": f"{p_start:%Y-%m-%d}", "fim": f"{p_end:%Y-%m-%d}", "n": int(m.sum()),
               "fraudes": int(y_true[m].sum())}
        for s in STRATEGIES:
            ev = lifecycle.evaluate(y_true[m], models[s].prob(X[m]), amount[m], a.fp_cost)
            ev["versao"] = models[s].info["version"]
            row[s] = ev
        periods.append(row)
        logger.info(f"  {row['inicio']} → {row['fim']} ({row['fraudes']} fraudes): " + " | ".join(
            f"{s} {row[s]['custo_total']:>8,.0f} ({row[s]['versao']})" for s in STRATEGIES))

        p_start = p_end
        if p_start >= end:
            break
        y_now = labels_at(p_start)
        for s in ("mensal", "gatilho"):
            ev = {"estrategia": s, "em": f"{p_start:%Y-%m-%d}"}
            if s == "gatilho":
                trig = lifecycle.check_triggers(models[s], X, t, amount, y_now, p_start,
                                                fp_cost=a.fp_cost, delay_days=a.delay_days,
                                                window_days=a.period_days, max_age_days=a.max_age_days)
                ev["gatilhos"] = trig
                if not trig["retreinar"]:
                    logger.info(f"    gatilho em {ev['em']}: nenhum disparou "
                                f"(PSI {trig.get('psi', float('nan')):.3f}, alerta "
                                f"{trig.get('taxa_de_alerta_vs_referencia', float('nan')):.2f}×, "
                                f"recall maduro {trig.get('recall_maduro', float('nan')):.2f})")
                    events.append(ev)
                    continue
                logger.info(f"    gatilho em {ev['em']}: {'; '.join(trig['motivos'])}")
            res = lifecycle.retrain(df, cols, y_now, p_start, champion=models[s], **fit_kw)
            ev["retreino"] = res["report"]
            if res["challenger"] is not None and res["promote"]:
                n_versions[s] += 1
                res["challenger"].info["version"] = f"{s[0]}{n_versions[s]}"
                models[s] = res["challenger"]
            rep = res["report"]
            if res["challenger"] is None:
                logger.info(f"    {s}: retreino pulado ({rep['motivo']})")
            else:
                b = rep.get("bootstrap")
                extra = (f" | chance de ser melhor {b['prob_desafiante_melhor']:.0%}" if b else "")
                logger.info(f"    {s}: hold campeão {rep['campeao_hold']['custo_total']:,.0f} × "
                            f"desafiante {rep['desafiante_hold']['custo_total']:,.0f}{extra} → {rep['decisao']}")
            events.append(ev)

    total = {s: round(sum(p[s]["custo_total"] for p in periods), 2) for s in STRATEGIES}
    caught = {s: sum(p[s]["fraudes_pegas"] for p in periods) for s in STRATEGIES}
    trained = {s: sum(1 for e in events if e["estrategia"] == s and "retreino" in e) for s in STRATEGIES}
    n_fraud = sum(p["fraudes"] for p in periods)
    logger.info("\n" + "=" * 84)
    if a.drift_at:
        logger.info(f"  EXPERIMENTO CONTROLADO: deriva artificial a partir de {a.drift_at}")
    logger.info(f"  {'estratégia':<10}{'custo total':>14}{'fraudes pegas':>18}{'treinos':>10}{'promoções':>11}")
    for s in STRATEGIES:
        logger.info(f"  {s:<10}{total[s]:>14,.0f}{caught[s]:>11,} de {n_fraud:,}{trained[s]:>10}{n_versions[s]:>11}")
    logger.info("=" * 84)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
                               "inicio": str(start), "periodos": periods, "eventos": events,
                               "total": total, "fraudes_pegas": caught, "treinos": trained,
                               "promocoes": n_versions, "fraudes": n_fraud},
                              indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    logger.info(f"✅ {out}")


if __name__ == "__main__":
    main()
