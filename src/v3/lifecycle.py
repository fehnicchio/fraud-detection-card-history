"""
lifecycle.py — Ciclo de vida do modelo: rótulos com atraso, retreino, campeão × desafiante,
monitoramento de deriva e versões. Usado pela simulação (simulate_v3.py) e pelo retreino a
partir do banco do serviço (retrain_v3.py), para os dois seguirem exatamente as mesmas regras.

Rótulos com atraso
    A fraude só é confirmada semanas depois (chargeback). Uma transação conta como rotulada
    quando tem mais de `delay_days`: fraude se houve chargeback, legítima se não houve.
    Transações mais novas que isso não entram no treino.

Janelas de um retreino feito no instante `now` (todas só com transações já rotuladas):
    treino        … até  now − atraso − hold − es
    es            os `es_days` seguintes: early stopping do XGBoost e calibração isotônica
    hold          os `hold_days` mais recentes já rotulados: comparação campeão × desafiante.
                  Nenhum dos dois modelos usou essa janela, então a comparação é justa.
    O desafiante substitui o campeão só se tiver custo MENOR no hold (custo = valor das
    fraudes aprovadas + custo de alerta falso × alertas falsos, como no train_v3.py).
"""

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

import common

DAY = pd.Timedelta(days=1)


# ─────────────────────────────────────────────
# Modelo (booster + calibração), no formato que o Scorer lê
# ─────────────────────────────────────────────
class Model:
    def __init__(self, booster: xgb.Booster, best_iteration: int, cal_x, cal_y, info: dict = None):
        self.booster = booster
        self.best_iteration = int(best_iteration)
        self.cal_x = np.asarray(cal_x, dtype=float)
        self.cal_y = np.asarray(cal_y, dtype=float)
        self.info = info or {}

    def raw(self, X) -> np.ndarray:
        return self.booster.predict(xgb.DMatrix(np.asarray(X, dtype=np.float32)),
                                    iteration_range=(0, self.best_iteration + 1))

    def prob(self, X) -> np.ndarray:
        return common.calibrate(self.raw(X), self.cal_x, self.cal_y)

    @classmethod
    def load(cls, folder: Path) -> "Model":
        folder = Path(folder)
        cfg = json.loads((folder / common.CONFIG_FILE).read_text(encoding="utf-8"))
        booster = xgb.Booster()
        booster.load_model(str(folder / common.MODEL_FILE))
        return cls(booster, cfg["best_iteration"], cfg["calibration"]["x"], cfg["calibration"]["y"],
                   info={"version": cfg.get("version"), "data_until": cfg.get("data_until")})

    def save(self, folder: Path, columns: list, maps: dict, fp_cost: float, extra: dict = None) -> dict:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(folder / common.MODEL_FILE))
        cfg = {
            "model": "xgb_recent (Sparkov)",
            "version": self.info.get("version") or time.strftime("%Y%m%d-%H%M%S"),
            "feature_columns": columns,
            "category_maps": maps,
            "calibration": {"x": self.cal_x.tolist(), "y": self.cal_y.tolist()},
            "fp_cost": fp_cost,
            "best_iteration": self.best_iteration,
            **(extra or {}),
        }
        (folder / common.CONFIG_FILE).write_text(json.dumps(cfg, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
        return cfg


def fit(X_tr, y_tr, X_es, y_es, seed=42, threads=None, learning_rate=0.05, max_trees=1000) -> Model:
    """XGBoost (mesmos parâmetros da v2) com early stopping e calibração isotônica em `es`."""
    from xgboost import XGBClassifier
    clf = XGBClassifier(
        n_estimators=max_trees, max_depth=6, learning_rate=learning_rate, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, tree_method="hist",
        scale_pos_weight=float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1)),
        eval_metric="aucpr", early_stopping_rounds=50, random_state=seed,
        n_jobs=threads or -1, verbosity=0,
    )
    clf.fit(X_tr, y_tr, eval_set=[(X_es, y_es)], verbose=False)
    model = Model(clf.get_booster(), clf.best_iteration, [0.0, 1.0], [0.0, 1.0])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(model.raw(X_es), y_es)
    model.cal_x, model.cal_y = iso.X_thresholds_, iso.y_thresholds_
    return model


# ─────────────────────────────────────────────
# Rótulos, deriva e avaliação
# ─────────────────────────────────────────────
def matured(times: pd.Series, now: pd.Timestamp, delay_days: float) -> np.ndarray:
    """Transações com rótulo já conhecido no instante `now`."""
    return (pd.to_datetime(times) < now - delay_days * DAY).to_numpy()


# Faixas fixas de probabilidade, em escala log: a maioria das notas de fraude fica perto de
# zero, e faixas por quantil colapsariam todas num bin só (o PSI deixaria de ver mudanças).
PSI_EDGES = [1e-5, 1e-4, 1e-3, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75]


def reference_bins(prob: np.ndarray, edges=PSI_EDGES) -> dict:
    """Distribuição de referência das notas (para o PSI): faixas fixas e a fração em cada uma."""
    edges = np.asarray(edges, dtype=float)
    counts = np.bincount(np.searchsorted(edges, prob, side="right"), minlength=len(edges) + 1)
    return {"edges": edges.tolist(), "fractions": (counts / max(len(prob), 1)).tolist()}


def psi(reference: dict, prob: np.ndarray, eps: float = 1e-4) -> float:
    """
    Population Stability Index das notas atuais contra a referência.
    Leitura usual: < 0,1 estável; 0,1–0,25 mudança moderada; > 0,25 mudança grande.
    """
    if len(prob) == 0:
        return float("nan")
    edges = np.asarray(reference["edges"])
    expected = np.asarray(reference["fractions"]) + eps
    counts = np.bincount(np.searchsorted(edges, prob, side="right"), minlength=len(edges) + 1)
    actual = counts / len(prob) + eps
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def evaluate(y, prob, amount, fp_cost) -> dict:
    alert = common.decide(prob, amount, fp_cost)
    out = common.policy_cost(y, alert, amount, fp_cost)
    out["pr_auc"] = (round(float(average_precision_score(y, prob)), 4)
                     if 0 < np.sum(y) < len(y) else None)
    out["taxa_de_alerta"] = round(float(alert.mean()), 5) if len(alert) else None
    return out


# ─────────────────────────────────────────────
# Retreino com portão campeão × desafiante
# ─────────────────────────────────────────────
def retrain(feats: pd.DataFrame, columns: list, y: np.ndarray, now: pd.Timestamp, *,
            champion: Model = None, fp_cost: float, delay_days: float = 30, es_days: float = 15,
            hold_days: float = 15, seed: int = 42, threads=None, learning_rate: float = 0.05,
            max_trees: int = 1000) -> dict:
    """
    feats: features de todas as transações (colunas `columns`, `time`, `amount`)
    y:     rótulo conhecido em `now` (só é lido onde a transação já amadureceu)
    Devolve {"challenger", "promote", "report"}; challenger é None se não deu para treinar.
    """
    t = pd.to_datetime(feats["time"])
    cut_hold_end = now - delay_days * DAY
    cut_hold = cut_hold_end - hold_days * DAY
    cut_es = cut_hold - es_days * DAY
    win = {"treino": (t < cut_es).to_numpy(),
           "es": ((t >= cut_es) & (t < cut_hold)).to_numpy(),
           "hold": ((t >= cut_hold) & (t < cut_hold_end)).to_numpy()}
    report = {"now": str(now), "janelas": {"treino_ate": str(cut_es), "es": [str(cut_es), str(cut_hold)],
                                            "hold": [str(cut_hold), str(cut_hold_end)]},
              "n": {k: int(m.sum()) for k, m in win.items()},
              "fraudes": {k: int(y[m].sum()) for k, m in win.items()}}
    if min(report["fraudes"].values()) == 0:
        report["motivo"] = "alguma janela sem fraude rotulada; retreino pulado"
        return {"challenger": None, "promote": False, "report": report}

    X = feats[columns].to_numpy(dtype=np.float32)
    amount = feats["amount"].to_numpy()
    t0 = time.perf_counter()
    challenger = fit(X[win["treino"]], y[win["treino"]], X[win["es"]], y[win["es"]],
                     seed=seed, threads=threads, learning_rate=learning_rate, max_trees=max_trees)
    report["segundos_treino"] = round(time.perf_counter() - t0, 1)
    report["arvores"] = challenger.best_iteration + 1

    h = win["hold"]
    p_ch = challenger.prob(X[h])
    report["desafiante_hold"] = evaluate(y[h], p_ch, amount[h], fp_cost)
    challenger.info["reference"] = reference_bins(challenger.prob(X[win["es"]]))
    challenger.info["data_until"] = str(cut_hold)          # último dado que o desafiante viu
    seen = (champion.info.get("data_until") if champion is not None else None)
    if seen and pd.Timestamp(seen) > cut_hold:
        report["aviso"] = (f"o campeão usou dados até {str(seen)[:10]}, depois do início do hold "
                           f"({str(cut_hold)[:10]}): a comparação favorece o campeão")
    if champion is None:
        report["campeao_hold"] = None
        promote = True
        report["decisao"] = "primeiro modelo"
    else:
        report["campeao_hold"] = evaluate(y[h], champion.prob(X[h]), amount[h], fp_cost)
        promote = report["desafiante_hold"]["custo_total"] < report["campeao_hold"]["custo_total"]
        report["decisao"] = "promovido" if promote else "mantém o campeão"
    return {"challenger": challenger, "promote": promote, "report": report}


# ─────────────────────────────────────────────
# Versões no disco
# ─────────────────────────────────────────────
def publish(model: Model, artifacts: Path, columns: list, maps: dict, fp_cost: float,
            report: dict, promote: bool) -> dict:
    """
    Grava a versão em artifacts/versions/<versão>/ e, se promovida, copia para artifacts/
    (que é de onde o serviço carrega). Registra tudo em artifacts/versions.json.
    """
    artifacts = Path(artifacts)
    version = model.info.get("version") or time.strftime("%Y%m%d-%H%M%S")
    current_cfg = artifacts / common.CONFIG_FILE
    current = (json.loads(current_cfg.read_text(encoding="utf-8")).get("version")
               if current_cfg.exists() else None)
    folder, k = artifacts / "versions" / version, 1
    while folder.exists() or folder.name == current:   # mesmo segundo de outra versão
        k += 1
        folder = artifacts / "versions" / f"{version}-{k}"
    version = folder.name
    model.info["version"] = version
    cfg = model.save(folder, columns, maps, fp_cost, extra={
        "reference": model.info.get("reference"),
        "trained_until": report["janelas"]["treino_ate"],
        "data_until": model.info.get("data_until"),
        "retrain_report": report,
    })
    if promote:
        for name in (common.MODEL_FILE, common.CONFIG_FILE):
            shutil.copy2(folder / name, artifacts / name)
    log_path = artifacts / "versions.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    log.append({"versao": version, "promovida": bool(promote), "decisao": report.get("decisao"),
                "custo_desafiante_hold": report["desafiante_hold"]["custo_total"],
                "custo_campeao_hold": (report["campeao_hold"] or {}).get("custo_total"),
                "now": report["now"]})
    log_path.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    return cfg
