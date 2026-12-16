"""
data_v2.py — Dados da v2: histórico por CARTÃO/CLIENTE, não por canal.

Cada fonte é um experimento separado (não há mais mistura de fontes num mesmo canal):
  sparkov  fraudTrain.csv + fraudTest.csv  | entidade = cc_num
  ieee     train_transaction.csv (+ identity) | entidade = uid montado com card1 + addr1 + dia de
                                            início do cartão (TransactionDT/86400 − D1), técnica
                                            conhecida da competição do IEEE-CIS

Regras que valem para todas as features:
  - só usam transações ANTERIORES da mesma entidade (nunca a própria nem as futuras);
  - não usam rótulos de fraude do passado;
  - são calculadas na linha do tempo inteira, então o teste enxerga o histórico do cartão
    que aconteceu no período de treino, como num sistema real.

Split por DATA (não por posição): treino até o quantil 70% do tempo, validação até 85%,
teste depois. O build para com erro se algum split ficar sem fraude.

Uso (a partir da RAIZ do projeto):
    python src/v2/data_v2.py --source sparkov
    python src/v2/data_v2.py --source ieee
    python src/v2/data_v2.py --source sparkov --max-entities 300     # amostra rápida

Saída: data/processed/v2/<fonte>.pkl  e  data/processed/v2/<fonte>_meta.json
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RAW = Path("data/raw")
OUT = Path("data/processed/v2")

SECONDS = {"1h": 3600, "24h": 86_400, "7d": 7 * 86_400}
FIRST_TX_GAP = 365 * 86_400          # "tempo desde a anterior" para a primeira transação
IEEE_REF = pd.Timestamp("2017-12-01")  # referência usual do TransactionDT (relógio relativo)


# ─────────────────────────────────────────────
# Leitura das fontes
# ─────────────────────────────────────────────
SPARKOV_RAW_COLS = ["trans_date_trans_time", "cc_num", "merchant", "category", "amt",
                    "lat", "long", "city_pop", "dob", "merch_lat", "merch_long", "is_fraud"]


def load_sparkov(raw: Path = RAW) -> pd.DataFrame:
    parts = [pd.read_csv(raw / "fraud-train-test" / f, usecols=SPARKOV_RAW_COLS)
             for f in ("fraudTrain.csv", "fraudTest.csv")]
    return sparkov_frame(pd.concat(parts, ignore_index=True))


def sparkov_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Colunas brutas do Sparkov → formato da v2. Usada no treino e no serviço (v3)."""
    # Relógio: usa a data escrita. A coluna unix_time do Sparkov está deslocada ~7 anos.
    raw_t = df["trans_date_trans_time"]
    t = (raw_t if pd.api.types.is_datetime64_any_dtype(raw_t)
         else pd.to_datetime(raw_t, format="%Y-%m-%d %H:%M:%S"))
    out = pd.DataFrame({
        "entity": df["cc_num"].astype(str),
        "time": t,
        "amount": df["amt"].astype(float),
        "is_fraud": (df["is_fraud"] if "is_fraud" in df else pd.Series(0, index=df.index)).astype(int),
        "cat": df["category"].astype(str),
        "merchant": df["merchant"].astype(str),
        # extras do Sparkov (prefixo x_: numérica da transação; k_: categórica)
        "x_dist_km_log": np.log1p(_haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])),
        "x_age": (t - pd.to_datetime(df["dob"])).dt.days / 365.25,
        "x_city_pop_log": np.log1p(df["city_pop"].astype(float)),
    })
    return out


IEEE_D_NORMALIZE = ["D1", "D2", "D3", "D4", "D10", "D11", "D15"]


def load_ieee(raw: Path = RAW, with_v: bool = False) -> pd.DataFrame:
    """
    train_transaction.csv (+ train_identity.csv, se existir na mesma pasta).
    Colunas usadas: card1–6, addr1–2, dist1–2, e-mails, C1–C14, D1–D15 (e versões
    normalizadas pelo dia), M1–M9, DeviceType/DeviceInfo e id_01–id_38. V1–V339 só com with_v.
    Colunas ausentes no arquivo são ignoradas. Ausentes por linha ficam NaN (o XGBoost lida).
    """
    folder = raw / "ieee-cis"
    header = pd.read_csv(folder / "train_transaction.csv", nrows=0).columns
    wanted = (["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "isFraud"]
              + [f"card{i}" for i in range(1, 7)] + ["addr1", "addr2", "dist1", "dist2",
              "P_emaildomain", "R_emaildomain"]
              + [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 16)]
              + [f"M{i}" for i in range(1, 10)]
              + ([f"V{i}" for i in range(1, 340)] if with_v else []))
    df = pd.read_csv(folder / "train_transaction.csv", usecols=[c for c in wanted if c in header])
    # float32 economiza memória; tempo, valor e IDs ficam em precisão cheia
    keep = {"TransactionID", "TransactionDT", "TransactionAmt", "isFraud", "card1", "addr1"}
    num_cols = [c for c in df.select_dtypes("number").columns if c not in keep]
    df[num_cols] = df[num_cols].astype(np.float32)

    ident_path = folder / "train_identity.csv"
    if ident_path.exists():
        ident = pd.read_csv(ident_path)
        df = df.merge(ident, on="TransactionID", how="left")
        logger.info(f"  train_identity.csv: {ident.shape[1] - 1} colunas, "
                    f"{df['DeviceType'].notna().mean()*100:.0f}% das transações com identidade")

    day = (df["TransactionDT"] // 86_400).astype(int)
    start_day = (day - df["D1"].fillna(-1)).astype(int)
    uid = (df["card1"].astype("Int64").astype(str) + "_"
           + df["addr1"].fillna(-1).astype(int).astype(str) + "_" + start_day.astype(str))

    out = pd.DataFrame({
        "entity": uid,
        "time": IEEE_REF + pd.to_timedelta(df["TransactionDT"], unit="s"),
        "amount": df["TransactionAmt"].astype(float),
        "is_fraud": df["isFraud"].astype(int),
        "cat": df["ProductCD"].astype(str),
    })
    extras = {}
    for c in df.columns:
        if c in ("TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "isFraud", "card1"):
            continue
        col = df[c]
        if pd.api.types.is_numeric_dtype(col):
            if c.startswith("C") or c in ("dist1", "dist2"):
                extras[f"x_{c}_log"] = np.log1p(col.clip(lower=0))
            else:
                extras[f"x_{c}"] = col
        else:
            extras[f"k_{c}"] = col.fillna("na").astype(str)
    # Dx normalizado: "dia de referência" da conta (constante por cliente, varia entre clientes)
    for c in IEEE_D_NORMALIZE:
        if c in df:
            extras[f"x_{c}_norm"] = day - df[c]
    return pd.concat([out, pd.DataFrame(extras, index=df.index)], axis=1)


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


LOADERS = {"sparkov": load_sparkov, "ieee": load_ieee}


# ─────────────────────────────────────────────
# Features
# ─────────────────────────────────────────────
def add_tx_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features da própria transação (não dependem de outras linhas)."""
    df = df.copy()
    df["amount_log"] = np.log1p(df["amount"].clip(lower=0))
    hour = df["time"].dt.hour + df["time"].dt.minute / 60
    dow = df["time"].dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    return df


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Features do histórico da entidade, só com transações anteriores.
    Espera df ordenado por (entity, time) com índice 0..n-1 (ver sort_for_history).
    """
    df = df.copy()
    ent = df["entity"].to_numpy()
    # segundos desde 1970, independente da resolução interna do pandas (ns no 2.x, us no 3.x)
    t = ((df["time"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).to_numpy().astype(np.int64)
    first = np.r_[True, ent[1:] != ent[:-1]]
    group_start = np.maximum.accumulate(np.where(first, np.arange(len(df)), 0))
    n_prev = np.arange(len(df)) - group_start
    df["n_prev"] = n_prev
    df["n_prev_log"] = np.log1p(n_prev)

    # tempo desde a transação anterior da entidade
    dt = np.r_[0, np.diff(t)].astype(float)
    dt[first] = FIRST_TX_GAP
    df["log_dt_prev"] = np.log1p(np.clip(dt, 0, None))

    # contagem de transações anteriores em janelas de tempo (busca binária numa chave
    # entidade+tempo; vetorizado, funciona com centenas de milhares de entidades)
    codes = pd.factorize(ent)[0].astype(np.int64)
    span = int(t.max() - t.min()) + 10 * 86_400
    key = codes * span + (t - t.min())
    pos = np.arange(len(df))
    for name, w in SECONDS.items():
        df[f"cnt_{name}"] = pos - np.searchsorted(key, key - w, side="left")

    # valor comparado ao passado da entidade (média e desvio só das anteriores)
    a = df["amount_log"].to_numpy()
    g = df.groupby("entity", sort=False)["amount_log"]
    csum = g.cumsum().to_numpy() - a
    csq = (df["amount_log"] ** 2).groupby(df["entity"], sort=False).cumsum().to_numpy() - a ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n_prev > 0, csum / np.maximum(n_prev, 1), np.nan)
        var = np.where(n_prev > 1, csq / np.maximum(n_prev, 1) - mean ** 2, np.nan)
        std = np.sqrt(np.clip(var, 1e-6, None))
        df["amt_vs_past_z"] = np.nan_to_num((a - mean) / std, nan=0.0)
    df["amt_vs_past_diff"] = np.nan_to_num(a - mean, nan=0.0)
    cummax = g.cummax().to_numpy()
    prev_max = np.r_[np.nan, cummax[:-1]]
    prev_max[first] = np.nan
    df["amt_vs_past_max"] = np.nan_to_num(a - prev_max, nan=0.0)   # >0: maior valor já visto

    # ── conteúdo recente: o que foram as últimas transações (não só quantas) ──
    def lag(values, k, fill):
        idx = np.arange(len(df)) - k
        ok = idx >= group_start
        return np.where(ok, values[np.clip(idx, 0, None)], fill)

    for k in (1, 2, 3):
        df[f"prev_amt_{k}"] = lag(a, k, -1.0)
    df["prev_hour_sin_1"] = lag(df["hour_sin"].to_numpy(), 1, 0.0)
    df["prev_hour_cos_1"] = lag(df["hour_cos"].to_numpy(), 1, 0.0)
    cat_codes = pd.factorize(df["cat"])[0]
    df["same_cat_as_prev"] = (lag(cat_codes, 1, -1) == cat_codes).astype(float)

    # somas em janelas de tempo com somas acumuladas (a janela nunca sai da entidade)
    hour = df["time"].dt.hour.to_numpy()
    night = ((hour >= 22) | (hour <= 3)).astype(float)
    amount = df["amount"].to_numpy(dtype=float)
    cs_amt, cs_night = np.r_[0, np.cumsum(amount)], np.r_[0, np.cumsum(night)]
    for name in ("1h", "24h"):
        left = np.searchsorted(key, key - SECONDS[name], side="left")
        df[f"amt_sum_{name}_log"] = np.log1p(cs_amt[pos] - cs_amt[left])
    left24 = np.searchsorted(key, key - SECONDS["24h"], side="left")
    df["night_cnt_24h"] = cs_night[pos] - cs_night[left24]

    # mesma categoria nas últimas 24h (chave entidade+categoria+tempo)
    ec = pd.factorize(pd.Series(codes).astype(str) + "|" + df["cat"].astype(str).to_numpy())[0]
    key_c = ec.astype(np.int64) * span + (t - t.min())
    order = np.argsort(key_c, kind="stable")
    ks = key_c[order]
    cnt = np.arange(len(ks)) - np.searchsorted(ks, ks - SECONDS["24h"], side="left")
    same = np.empty(len(df), dtype=np.int64)
    same[order] = cnt
    df["same_cat_cnt_24h"] = same

    # categoria: fração das anteriores na mesma categoria; categoria nova para a entidade
    same_cat = df.groupby(["entity", "cat"], sort=False).cumcount().to_numpy()
    df["cat_new"] = (same_cat == 0).astype(float)
    df["cat_freq_past"] = np.where(n_prev > 0, same_cat / np.maximum(n_prev, 1), 0.0)
    if "merchant" in df:
        df["merchant_new"] = (df.groupby(["entity", "merchant"], sort=False)
                              .cumcount().to_numpy() == 0).astype(float)
    return df


def encode_codes(df: pd.DataFrame, maps: dict) -> pd.DataFrame:
    """Categorias → inteiros com os mapas do treino; valor nunca visto vira 0."""
    df = df.copy()
    for c, m in maps.items():
        df[f"{c}_code"] = df[c].map(m).fillna(0).astype(int)
    return df


def features_for_entity(frame: pd.DataFrame, maps: dict) -> pd.DataFrame:
    """Pipeline completo de features para um conjunto de transações (ex.: o histórico de um
    cartão + a transação atual). É o mesmo caminho do build, sem split nem arquivos."""
    df = sort_for_history(frame)
    return encode_codes(add_history_features(add_tx_features(df)), maps)


def sort_for_history(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["entity", "time"], kind="stable").reset_index(drop=True)


def split_by_time(df: pd.DataFrame, train_q: float = 0.70, val_q: float = 0.85) -> tuple:
    """Cortes por data (quantis do tempo); devolve a coluna split e as datas de corte."""
    t1, t2 = df["time"].quantile([train_q, val_q])
    split = np.where(df["time"] < t1, "train", np.where(df["time"] < t2, "val", "test"))
    return pd.Series(split, index=df.index), (t1, t2)


HIST_FEATURES = ["n_prev_log", "log_dt_prev", "cnt_1h", "cnt_24h", "cnt_7d",
                 "amt_vs_past_z", "amt_vs_past_diff", "amt_vs_past_max",
                 "cat_new", "cat_freq_past"]
# o que foram as últimas transações (valor, hora, categoria, volume recente)
RECENT_FEATURES = ["prev_amt_1", "prev_amt_2", "prev_amt_3", "prev_hour_sin_1", "prev_hour_cos_1",
                   "same_cat_as_prev", "amt_sum_1h_log", "amt_sum_24h_log", "night_cnt_24h",
                   "same_cat_cnt_24h"]
BASE_TX_NUM = ["amount_log", "hour_sin", "hour_cos", "dow_sin", "dow_cos"]


def feature_lists(source: str, columns) -> dict:
    """Quais colunas cada modelo usa (extras da fonte pelos prefixos x_ e k_)."""
    x_cols = sorted(c for c in columns if c.startswith("x_"))
    k_cols = sorted(c for c in columns if c.startswith("k_") and not c.endswith("_code"))
    tx_num = BASE_TX_NUM + x_cols
    hist = HIST_FEATURES + (["merchant_new"] if "merchant" in columns else [])
    return {
        "tx_num": tx_num,                                     # por transação, numéricas
        "tx_codes": ["cat_code"] + [f"{c}_code" for c in k_cols],
        "hist": hist,                                         # agregados do passado da entidade
        "recent": RECENT_FEATURES,                            # conteúdo das últimas transações
        # passo da sequência para a GRU: a transação + o intervalo até a anterior
        "seq_num": tx_num + ["log_dt_prev"],
        "seq_cat": "cat_code",
    }


def build(source: str, raw: Path = RAW, out: Path = OUT, max_entities: int = None,
          seed: int = 42, ieee_v: bool = False) -> pd.DataFrame:
    logger.info(f"Lendo {source}...")
    df = load_ieee(Path(raw), with_v=ieee_v) if source == "ieee" else LOADERS[source](Path(raw))
    if max_entities:
        ents = df["entity"].drop_duplicates().sample(
            n=min(max_entities, df["entity"].nunique()), random_state=seed)
        df = df[df["entity"].isin(set(ents))]
        logger.info(f"  amostra de {len(ents):,} entidades")

    df = sort_for_history(df)
    df = add_tx_features(df)
    df = add_history_features(df)

    # códigos de categoria (o mapa é guardado para o serviço usar depois)
    maps = {c: {v: i + 1 for i, v in enumerate(sorted(df[c].unique()))}   # 0 = desconhecido
            for c in ["cat"] + [c for c in df.columns if c.startswith("k_")]}
    df = encode_codes(df, maps)

    df["split"], (t1, t2) = split_by_time(df)
    report = {}
    for s in ("train", "val", "test"):
        part = df[df["split"] == s]
        if part["is_fraud"].sum() == 0:
            raise SystemExit(f"O split {s} ficou sem fraude; reveja os cortes de data.")
        report[s] = {"n": int(len(part)), "fraud_rate": round(float(part["is_fraud"].mean()), 5),
                     "start": str(part["time"].min()), "end": str(part["time"].max())}
        logger.info(f"  {s:<5} {len(part):>9,} | fraude {part['is_fraud'].mean()*100:5.2f}% | "
                    f"{part['time'].min():%Y-%m-%d} → {part['time'].max():%Y-%m-%d}")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out / f"{source}.pkl")
    meta = {"source": source, "entities": int(df["entity"].nunique()),
            "cut_val": str(t1), "cut_test": str(t2), "splits": report,
            "features": feature_lists(source, df.columns), "category_maps": maps,
            "clock_is_real": source == "sparkov"}
    (out / f"{source}_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    logger.info(f"  {df['entity'].nunique():,} entidades | salvo em {out / (source + '.pkl')}")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    p = argparse.ArgumentParser(description="Dados da v2 (histórico por entidade)")
    p.add_argument("--source", choices=sorted(LOADERS), required=True)
    p.add_argument("--max-entities", type=int, default=None,
                   help="usa só N cartões/clientes sorteados (teste rápido)")
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--ieee-v", action="store_true",
                   help="IEEE: inclui também V1–V339 (mais memória e árvores mais lentas)")
    a = p.parse_args()
    build(a.source, a.raw, a.out, a.max_entities, ieee_v=a.ieee_v)
