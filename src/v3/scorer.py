"""
scorer.py — Nota de uma transação a partir do histórico do cartão.

As features são calculadas com o MESMO pipeline do treino (data_v2.sparkov_frame +
features_for_entity) sobre o histórico do cartão + a transação atual, e a transação atual
é a última linha. replay_v3.py confere que o resultado bate com a avaliação em lote.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

import common  # põe src/v2 no sys.path
import data_v2

# nomes do serviço → colunas brutas do Sparkov (as que o treino leu do CSV)
TO_SPARKOV = {"timestamp": "trans_date_trans_time", "card_id": "cc_num", "merchant": "merchant",
              "category": "category", "amount": "amt", "card_lat": "lat", "card_long": "long",
              "city_pop": "city_pop", "dob": "dob", "merchant_lat": "merch_lat",
              "merchant_long": "merch_long"}


class Scorer:
    def __init__(self, artifacts: Path = common.ARTIFACTS):
        artifacts = Path(artifacts)
        cfg_path = artifacts / common.CONFIG_FILE
        if not cfg_path.exists():
            raise FileNotFoundError(f"{cfg_path} não existe. Rode antes: python src/v3/train_v3.py")
        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.columns = self.config["feature_columns"]
        self.maps = self.config["category_maps"]
        self.cal_x = np.array(self.config["calibration"]["x"])
        self.cal_y = np.array(self.config["calibration"]["y"])
        self.fp_cost = float(self.config["fp_cost"])
        self.iteration_range = (0, int(self.config["best_iteration"]) + 1)
        self.booster = xgb.Booster()
        self.booster.load_model(str(artifacts / common.MODEL_FILE))

    def features(self, tx: dict, history: pd.DataFrame) -> pd.Series:
        """Linha de features da transação `tx` (a última) dado o histórico do cartão."""
        current = pd.DataFrame([{k: tx[k] for k in TO_SPARKOV}])
        parts = [history[list(TO_SPARKOV)], current] if len(history) else [current]
        raw = pd.concat(parts, ignore_index=True).rename(columns=TO_SPARKOV)
        raw["trans_date_trans_time"] = pd.to_datetime(raw["trans_date_trans_time"],
                                                      format="%Y-%m-%d %H:%M:%S")
        feats = data_v2.features_for_entity(data_v2.sparkov_frame(raw), self.maps)
        return feats.iloc[-1]

    def raw_scores(self, X: np.ndarray, contribs: bool = False):
        dm = xgb.DMatrix(np.asarray(X, dtype=np.float32), feature_names=None)
        out = self.booster.predict(dm, iteration_range=self.iteration_range)
        if not contribs:
            return out
        return out, self.booster.predict(dm, pred_contribs=True, iteration_range=self.iteration_range)

    def score(self, tx: dict, history: pd.DataFrame) -> dict:
        row = self.features(tx, history)
        X = row[self.columns].to_numpy(dtype=np.float32)[None, :]
        raw, contribs = self.raw_scores(X, contribs=True)
        prob = float(common.calibrate(raw[0], self.cal_x, self.cal_y))
        thr = float(common.alert_threshold(tx["amount"], self.fp_cost))
        values = {c: float(row[c]) for c in self.columns}
        values["_cat"] = tx["category"]
        return {
            "score_bruto": float(raw[0]),
            "probabilidade_fraude": round(prob, 6),
            "limiar_para_este_valor": round(thr, 6),
            "alerta": prob >= thr,
            "perda_esperada_se_aprovar": round(prob * float(tx["amount"]), 2),
            "custo_esperado_se_alertar": round((1 - prob) * self.fp_cost, 2),
            "motivos": common.reasons(contribs[0, :-1], self.columns, values),
            "transacoes_anteriores": int(row["n_prev"]),
        }
