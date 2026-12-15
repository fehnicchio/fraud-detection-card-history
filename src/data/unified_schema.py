# src/data/unified_schema.py
"""
Schema temporal unificado para múltiplos datasets de fraude.

Cada dataset tem estrutura diferente. Este módulo:
1. Carrega cada dataset
2. Normaliza para o schema unificado
3. Combina em um único DataFrame temporal
4. Salva o dataset unificado

Schema Unificado:
┌─────────────────────────────────────────────────────┐
│ Campo          │ Tipo    │ Descrição                │
├────────────────┼─────────┼──────────────────────────┤
│ timestamp      │ float   │ Unix timestamp           │
│ amount         │ float   │ Valor da transação       │
│ amount_log     │ float   │ log1p(amount)            │
│ hour           │ int     │ Hora do dia (0-23)       │
│ day_of_week    │ int     │ Dia da semana (0-6)      │
│ is_weekend     │ int     │ 1 se fim de semana       │
│ channel        │ str     │ credit_card/pix/ecommerce│
│ source         │ str     │ Nome do dataset origem   │
│ is_fraud       │ int     │ 0=normal, 1=fraude       │
│ amount_zscore  │ float   │ Z-score do valor         │
│ hour_sin       │ float   │ Encoding cíclico hora    │
│ hour_cos       │ float   │ Encoding cíclico hora    │
│ dow_sin        │ float   │ Encoding cíclico dia     │
│ dow_cos        │ float   │ Encoding cíclico dia     │
│ channel_encoded│ int     │ Encoding numérico canal  │
│ source_encoded │ int     │ Encoding numérico fonte  │
│ amount_bin     │ float   │ Bin do valor (0-4)       │
└─────────────────────────────────────────────────────┘
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Uma única implementação do z-score para dados, treino e serviço (src/models/tft_features.py)
_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
if str(_MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(_MODELS_DIR))
from tft_features import compute_features, fit_amount_stats, save_stats  # noqa: E402

logger = logging.getLogger(__name__)

# Fontes cujo relógio NÃO é a hora real: o tempo é contado a partir de uma referência
# desconhecida, então hour/day_of_week são deslocados (no Kaggle, day_of_week só vale 0 ou 1).
SOURCES_WITHOUT_REAL_CLOCK = ["creditcard_kaggle", "ieee_cis"]

UNIFIED_COLUMNS = [
    'timestamp', 'amount', 'amount_log',
    'hour', 'day_of_week', 'is_weekend',
    'channel', 'source', 'is_fraud',
    'amount_zscore', 'hour_sin', 'hour_cos',
    'dow_sin', 'dow_cos', 'channel_encoded',
    'source_encoded', 'amount_bin',
]

# O z-score só existe depois do split: média e desvio vêm apenas do treino.
BASE_COLUMNS = [c for c in UNIFIED_COLUMNS if c != 'amount_zscore']


# ─── Loaders por dataset ──────────────────────────────────────────────────────

class DatasetLoader:
    """Carrega e normaliza cada dataset para o schema unificado."""

    @staticmethod
    def load_credit_card(path: str = "data/raw/creditcard.csv") -> pd.DataFrame:
        """Credit Card Kaggle — base do dataset."""
        if not Path(path).exists():
            logger.warning(f"Credit Card não encontrado: {path}")
            return pd.DataFrame()

        df = pd.read_csv(path)
        logger.info(f"Credit Card: {len(df):,} transações")

        # Time está em segundos desde a primeira transação
        # Vamos usar um timestamp base (2013-09-01 00:00:00 UTC)
        BASE_TS = 1378000000

        result = pd.DataFrame({
            'timestamp':   BASE_TS + df['Time'],
            'amount':      df['Amount'],
            'amount_log':  np.log1p(df['Amount']),
            'hour':        ((df['Time'] / 3600) % 24).astype(int),
            'day_of_week': ((df['Time'] / 86400) % 7).astype(int),
            'channel':     'credit_card',
            'source':      'creditcard_kaggle',
            'is_fraud':    df['Class'].astype(int),
        })

        logger.info(f"  Fraudes: {result['is_fraud'].sum():,} ({result['is_fraud'].mean()*100:.3f}%)")
        return result

    @staticmethod
    def load_ieee_cis(
        tx_path:  str = "data/raw/ieee-cis/train_transaction.csv",
        id_path:  str = "data/raw/ieee-cis/train_identity.csv",
    ) -> pd.DataFrame:
        """IEEE-CIS Fraud Detection."""
        if not Path(tx_path).exists():
            logger.warning(f"IEEE-CIS não encontrado: {tx_path}")
            return pd.DataFrame()

        logger.info("Carregando IEEE-CIS...")
        df = pd.read_csv(tx_path, usecols=[
            'TransactionID', 'isFraud', 'TransactionDT',
            'TransactionAmt', 'ProductCD',
        ])

        # TransactionDT está em segundos desde 2017-12-01
        BASE_TS = 1512086400

        result = pd.DataFrame({
            'timestamp':   BASE_TS + df['TransactionDT'],
            'amount':      df['TransactionAmt'],
            'amount_log':  np.log1p(df['TransactionAmt']),
            'hour':        ((df['TransactionDT'] / 3600) % 24).astype(int),
            'day_of_week': ((df['TransactionDT'] / 86400) % 7).astype(int),
            'channel':     'ecommerce',
            'source':      'ieee_cis',
            'is_fraud':    df['isFraud'].astype(int),
        })

        logger.info(f"  IEEE-CIS: {len(result):,} transações | "
                    f"Fraudes: {result['is_fraud'].sum():,} ({result['is_fraud'].mean()*100:.2f}%)")
        return result

    @staticmethod
    def load_fraud_train_test(
        train_path: str = "data/raw/fraud-train-test/fraudTrain.csv",
        test_path:  str = "data/raw/fraud-train-test/fraudTest.csv",
    ) -> pd.DataFrame:
        """FraudTrain/FraudTest dataset."""
        dfs = []

        for path, label in [(train_path, 'train'), (test_path, 'test')]:
            if not Path(path).exists():
                logger.warning(f"FraudTrain/Test não encontrado: {path}")
                continue

            logger.info(f"Carregando FraudTrain/Test ({label})...")
            df = pd.read_csv(path, usecols=[
                'trans_date_trans_time', 'amt',
                'category', 'unix_time', 'is_fraud',
            ])

            result = pd.DataFrame({
                'timestamp':   df['unix_time'],
                'amount':      df['amt'],
                'amount_log':  np.log1p(df['amt']),
                'hour':        pd.to_datetime(df['trans_date_trans_time']).dt.hour,
                'day_of_week': pd.to_datetime(df['trans_date_trans_time']).dt.dayofweek,
                'channel':     'credit_card',
                'source':      f'fraud_train_test_{label}',
                'is_fraud':    df['is_fraud'].astype(int),
            })

            dfs.append(result)
            logger.info(f"  {label}: {len(result):,} transações | "
                        f"Fraudes: {result['is_fraud'].sum():,}")

        return pd.concat(dfs).reset_index(drop=True) if dfs else pd.DataFrame()

    @staticmethod
    def load_pix_fraud(
        path: str = "data/raw/pix-fraud/comprovantes_pix_10000_anomalias.csv",
        columns: dict = None,
    ) -> pd.DataFrame:
        """PIX Fraud BR dataset — com detecção automática de separador."""
        if not Path(path).exists():
            logger.warning(f"PIX Fraud não encontrado: {path}")
            return pd.DataFrame()

        logger.info("Carregando PIX Fraud BR...")

        # Detectar separador automaticamente
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            first_line = f.readline()

        sep = ';' if first_line.count(';') > first_line.count(',') else ','
        logger.info(f"  Separador detectado: '{sep}'")

        df = pd.read_csv(path, sep=sep, encoding='utf-8', encoding_errors='replace')
        logger.info(f"  Colunas: {list(df.columns)}")
        logger.info(f"  Shape: {df.shape}")

        # Mapeamento de colunas: primeiro nome exato (sem diferenciar maiúsculas), depois
        # trecho do nome. Se o trecho bater em mais de uma coluna, para com erro em vez de
        # escolher uma ao acaso. Para fixar a escolha, passe `columns={"amount": ..., ...}`.
        columns = dict(columns or {})

        def find_col(role, exact, partial):
            if role in columns:
                if columns[role] not in df.columns:
                    raise ValueError(f"PIX: coluna '{columns[role]}' ({role}) não existe. "
                                     f"Disponíveis: {list(df.columns)}")
                return columns[role]
            lower = {c.lower().strip(): c for c in df.columns}
            for name in exact:
                if name in lower:
                    return lower[name]
            hits = [c for c in df.columns if any(kw in c.lower() for kw in partial)]
            if len(hits) > 1:
                raise ValueError(f"PIX: mais de uma coluna candidata para {role}: {hits}. "
                                 f"Informe qual usar em columns={{'{role}': ...}}")
            return hits[0] if hits else None

        amount_col    = find_col('amount',    ['valor', 'amount', 'amt', 'value'], ['valor', 'amount'])
        timestamp_col = find_col('timestamp', ['datahora', 'data_hora', 'timestamp', 'datetime'],
                                 ['datahora', 'data_hora', 'timestamp'])
        fraud_col     = find_col('fraud',     ['anomalia', 'is_fraud', 'fraude', 'fraud', 'label'],
                                 ['anomalia', 'fraud'])

        logger.info(f"  Mapeamento: amount={amount_col} | "
                    f"timestamp={timestamp_col} | fraud={fraud_col}")

        if not all([amount_col, timestamp_col, fraud_col]):
            raise ValueError(f"PIX: não consegui mapear as colunas. Disponíveis: {list(df.columns)}")

        # Valores: aceita "1234.56", "1234,56" e "1.234,56". Valor ilegível descarta a linha
        # (antes virava 0, o que criava transações falsas de valor zero).
        raw_amount = df[amount_col].astype(str).str.strip()
        br_format = raw_amount.str.contains(',', regex=False)
        raw_amount = raw_amount.where(
            ~br_format,
            raw_amount.str.replace('.', '', regex=False).str.replace(',', '.', regex=False),
        )
        amount_vals = pd.to_numeric(raw_amount, errors='coerce')
        n_bad_amount = int(amount_vals.isna().sum())
        if n_bad_amount:
            logger.warning(f"  PIX: {n_bad_amount} valores ilegíveis descartados")

        # Timestamp — formatos brasileiros e ISO
        ts_raw = df[timestamp_col]

        # Formatos candidatos (ordem: mais específico → mais genérico)
        FORMATS_TO_TRY = [
            "%d/%m/%Y %H:%M:%S",   # 15/11/2023 14:30:00  (BR padrão)
            "%d/%m/%Y %H:%M",      # 15/11/2023 14:30
            "%Y-%m-%d %H:%M:%S",   # 2023-11-15 14:30:00  (ISO)
            "%Y-%m-%dT%H:%M:%S",   # 2023-11-15T14:30:00  (ISO 8601)
            "%d-%m-%Y %H:%M:%S",   # 15-11-2023 14:30:00
        ]

        sample_vals = ts_raw.dropna().head(3).tolist()
        logger.info(f"  PIX DataHora amostra: {sample_vals}")

        ts = None
        for fmt in FORMATS_TO_TRY:
            parsed = pd.to_datetime(ts_raw, format=fmt, errors='coerce')
            n_ok = parsed.notna().sum()
            if n_ok > len(ts_raw) * 0.5:   # aceita se parsear > 50%
                ts = parsed
                logger.info(f"  PIX timestamp formato detectado: '{fmt}' ({n_ok}/{len(ts_raw)} ok)")
                break

        if ts is None:
            ts = pd.to_datetime(ts_raw, format='mixed', dayfirst=True, errors='coerce')
            logger.info(f"  PIX timestamp formato='mixed' dayfirst=True "
                        f"({ts.notna().sum()}/{len(ts_raw)} ok)")

        # Timestamp inválido descarta a linha (antes virava uma data fixa, e as linhas
        # empatadas ficavam em ordem arbitrária dentro do canal).
        ts_unix = (ts - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
        valid_ts = ts.notna() & ts_unix.between(1e9, 2e10)
        n_bad_ts = int((~valid_ts).sum())
        if n_bad_ts:
            logger.warning(f"  PIX: {n_bad_ts} timestamps inválidos descartados")

        # Rótulo: valor desconhecido é erro, não "normal"
        fraud_raw = df[fraud_col].astype(str).str.lower().str.strip()
        fraud_vals = fraud_raw.map({
            '1': 1, 'true': 1, 'sim': 1, 'yes': 1, 'fraud': 1,
            'fraude': 1, 'anomalia': 1, '1.0': 1,
            '0': 0, 'false': 0, 'nao': 0, 'não': 0, 'no': 0,
            'normal': 0, '0.0': 0,
        })
        unknown = sorted(fraud_raw[fraud_vals.isna()].unique().tolist())
        if unknown:
            raise ValueError(f"PIX: rótulos não reconhecidos em '{fraud_col}': {unknown[:10]}")

        result = pd.DataFrame({
            'timestamp':   ts_unix.astype(float),
            'amount':      amount_vals,
            'amount_log':  np.log1p(amount_vals.abs()),
            'hour':        ts.dt.hour,
            'day_of_week': ts.dt.dayofweek,
            'channel':     'pix',
            'source':      'pix_fraud_br',
            'is_fraud':    fraud_vals.astype(int),
        })

        # Remover linhas inválidas
        result = result[valid_ts & amount_vals.notna()].copy()
        result['hour'] = result['hour'].astype(int)
        result['day_of_week'] = result['day_of_week'].astype(int)
        result = result[result['amount'] >= 0]

        logger.info(f"  PIX: {len(result):,} transações | "
                    f"Fraudes: {result['is_fraud'].sum():,} "
                    f"({result['is_fraud'].mean()*100:.2f}%)")

        return result


# ─── Builder do Schema Unificado ─────────────────────────────────────────────

class UnifiedDatasetBuilder:
    """Constrói o dataset unificado a partir de múltiplas fontes."""

    def __init__(self):
        self.loader       = DatasetLoader()
        self.channel_map  = {}   # encoding persistente
        self.source_map   = {}   # encoding persistente
        self.amount_stats = {}   # média/desvio do valor por canal, ajustados SÓ no treino

    def _add_cyclic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adiciona features cíclicas para hora e dia da semana."""
        df = df.copy()
        df['hour_sin']   = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos']   = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin']    = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos']    = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        return df

    def _add_amount_zscore(self, df: pd.DataFrame) -> pd.DataFrame:
        """Z-score do valor por canal com as estatísticas de self.amount_stats (fit no treino).
        Usa a mesma função do serviço (tft_features.compute_features)."""
        df = df.copy()
        df['amount_zscore'] = compute_features(df, self.amount_stats)['amount_zscore']
        return df

    @staticmethod
    def _sample_source(df: pd.DataFrame, max_n: int, sampling: str, seed: int) -> pd.DataFrame:
        """
        Limita uma fonte a max_n linhas.

        rows  (comportamento original): todas as fraudes até max_n/5 + normais sorteadas.
              Infla a taxa de fraude, mas quebra a densidade temporal: as fraudes ficam
              vizinhas na sequência do canal e o histórico passa a "ver" rajadas de fraude.
        block: um bloco CONTÍNUO de max_n transações (início sorteado). Mantém a taxa e a
              densidade reais da fonte, o que deixa o histórico do canal honesto.
        """
        if not max_n or len(df) <= max_n:
            return df
        if sampling == "block":
            df = df.sort_values('timestamp', kind='stable').reset_index(drop=True)
            start = int(np.random.default_rng(seed).integers(0, len(df) - max_n + 1))
            return df.iloc[start:start + max_n].reset_index(drop=True)
        if sampling != "rows":
            raise ValueError(f"sampling inválido: {sampling!r} (use 'rows' ou 'block')")
        fraud    = df[df['is_fraud'] == 1]
        normal   = df[df['is_fraud'] == 0]
        n_fraud  = min(len(fraud),  max_n // 5)
        n_normal = min(len(normal), max_n - n_fraud)
        return pd.concat([
            fraud.sample(n=n_fraud,   random_state=seed),
            normal.sample(n=n_normal, random_state=seed),
        ]).sort_values('timestamp', kind='stable').reset_index(drop=True)

    def _add_encoded_columns(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        FIX (novo): Cria channel_encoded, source_encoded e amount_bin.
        Estas colunas estavam em UNIFIED_COLUMNS mas nunca eram geradas.
        """
        df = df.copy()

        # channel_encoded
        if fit:
            channels = sorted(df['channel'].unique())
            self.channel_map = {ch: i for i, ch in enumerate(channels)}
        df['channel_encoded'] = df['channel'].map(self.channel_map).fillna(-1).astype(int)

        # source_encoded
        if fit:
            sources = sorted(df['source'].unique())
            self.source_map = {s: i for i, s in enumerate(sources)}
        df['source_encoded'] = df['source'].map(self.source_map).fillna(-1).astype(int)

        # amount_bin: 5 faixas de valor
        bins   = [0, 50, 200, 1_000, 5_000, np.inf]
        labels = [0, 1, 2, 3, 4]
        df['amount_bin'] = pd.cut(
            df['amount'].clip(lower=0),
            bins=bins,
            labels=labels,
            right=True,
        ).astype(float).fillna(0)

        logger.info(f"  channel_map: {self.channel_map}")
        logger.info(f"  source_map:  {self.source_map}")
        logger.info(f"  amount_bin distribuição:\n{df['amount_bin'].value_counts().sort_index()}")

        return df

    def build(
        self,
        max_per_source: int = None,
        save_path:      str = "data/processed/unified/",
        sampling:       str = "rows",
        seed:           int = 42,
    ) -> pd.DataFrame:
        """
        Carrega, unifica e salva o dataset (sem amount_zscore: ele é criado no split,
        com estatísticas só do treino).

        Args:
            max_per_source: Limite de registros por fonte (None = todos)
            save_path:      Onde salvar
            sampling:       'rows' (original) ou 'block' (bloco contínuo de tempo)
            seed:           Semente da amostragem

        Returns:
            DataFrame unificado
        """
        logger.info("=" * 55)
        logger.info(f"  Construindo Dataset Unificado (amostragem: {sampling})")
        logger.info("=" * 55)

        dfs = []

        # 1. Carregar cada fonte
        loaders = [
            ("Credit Card",     self.loader.load_credit_card),
            ("IEEE-CIS",        self.loader.load_ieee_cis),
            ("FraudTrain/Test", self.loader.load_fraud_train_test),
            ("PIX Fraud BR",    self.loader.load_pix_fraud),
        ]

        for name, load_fn in loaders:
            df = load_fn()   # erro de leitura/mapeamento agora interrompe o build
            if df.empty:
                logger.warning(f"  ⚠️  {name}: sem dados")
                continue
            df = self._sample_source(df, max_per_source, sampling, seed)
            dfs.append(df)
            logger.info(f"  ✅ {name}: {len(df):,} registros | "
                        f"fraude {df['is_fraud'].mean()*100:.2f}%")

        if not dfs:
            logger.error("Nenhum dataset carregado!")
            return pd.DataFrame()

        # 2. Combinar
        logger.info("\nCombinando datasets...")
        unified = pd.concat(dfs, ignore_index=True)

        # 3. Ordenar por timestamp (ordenação ESTÁVEL: empates mantêm a ordem do arquivo
        #    e o time_idx sai igual em toda execução)
        unified = unified.sort_values('timestamp', kind='stable').reset_index(drop=True)

        # 4. Features cíclicas
        unified = self._add_cyclic_features(unified)

        # 5. Encoded columns + amount_bin
        unified = self._add_encoded_columns(unified, fit=True)

        # 6. Limpar NaN
        unified = unified.dropna(subset=['timestamp', 'amount', 'is_fraud'])
        unified['hour']        = unified['hour'].fillna(0).astype(int)
        unified['day_of_week'] = unified['day_of_week'].fillna(0).astype(int)

        # 7. Garantir tipos corretos
        unified['is_fraud']  = unified['is_fraud'].astype(int)
        unified['timestamp'] = unified['timestamp'].astype(float)

        # 8. Filtrar e ordenar pelas colunas do schema (falha ruidosa se faltar alguma)
        unified = unified[BASE_COLUMNS]

        # 9. Salvar
        Path(save_path).mkdir(parents=True, exist_ok=True)
        unified.to_csv(f"{save_path}/unified_fraud.csv", index=False)

        # 10. Relatório
        self._print_report(unified)

        return unified

    def _print_report(self, df: pd.DataFrame):
        print("\n" + "="*55)
        print("  DATASET UNIFICADO — RELATÓRIO")
        print("="*55)
        print(f"  Total de transações : {len(df):>12,}")
        print(f"  Total de fraudes    : {df['is_fraud'].sum():>12,}")
        print(f"  Taxa de fraude      : {df['is_fraud'].mean()*100:>11.3f}%")
        print(f"  Período             : {df['timestamp'].min():.0f} → {df['timestamp'].max():.0f} seg")

        print(f"\n  Por canal:")
        for channel, grp in df.groupby('channel'):
            print(f"    {channel:<15}: {len(grp):>8,} tx | "
                  f"{grp['is_fraud'].sum():>6,} fraudes ({grp['is_fraud'].mean()*100:.2f}%)")

        print(f"\n  Por fonte:")
        for source, grp in df.groupby('source'):
            print(f"    {source:<30}: {len(grp):>8,} tx | "
                  f"{grp['is_fraud'].sum():>6,} fraudes")

        print(f"\n  Colunas: {list(df.columns)}")
        print("="*55)

    def split_temporal(
        self,
        df:          pd.DataFrame,
        train_ratio: float = 0.70,
        val_ratio:   float = 0.15,
        save_path:   str   = "data/processed/unified/",
    ) -> tuple:
        """
        Split temporal por canal sem sobreposição de períodos.

        Estratégia correta:
        - Splita o canal inteiro por timestamp (sem separar fraudes/normais)
        - Isso garante que train < val < test em tempo, sem leakage
        - A taxa de fraude é preservada naturalmente se o dataset estiver
          bem distribuído; caso contrário, aceita pequenas variações.

        FIX: a versão anterior separava fraudes e normais independentemente,
        causando sobreposição temporal entre splits (leakage).
        """
        splits = {'train': [], 'val': [], 'test': []}

        for channel, grp in df.groupby('channel'):
            grp = grp.sort_values('timestamp', kind='stable').reset_index(drop=True)
            n     = len(grp)
            n_tr  = int(n * train_ratio)
            n_val = int(n * val_ratio)

            train_grp = grp.iloc[:n_tr]
            val_grp   = grp.iloc[n_tr : n_tr + n_val]
            test_grp  = grp.iloc[n_tr + n_val:]

            splits['train'].append(train_grp)
            splits['val'].append(val_grp)
            splits['test'].append(test_grp)

            # Log de verificação por canal
            for name, split in [('train', train_grp), ('val', val_grp), ('test', test_grp)]:
                rate = split['is_fraud'].mean() * 100 if len(split) > 0 else 0
                logger.info(
                    f"  {channel:<12} {name:<6}: {len(split):>7,} | "
                    f"fraudes {rate:.2f}% | "
                    f"ts [{split['timestamp'].min():.3e} → {split['timestamp'].max():.3e}]"
                )

        # Concatenar e ordenar por timestamp (estável)
        train = pd.concat(splits['train']).sort_values('timestamp', kind='stable').reset_index(drop=True)
        val   = pd.concat(splits['val']).sort_values('timestamp', kind='stable').reset_index(drop=True)
        test  = pd.concat(splits['test']).sort_values('timestamp', kind='stable').reset_index(drop=True)

        # Z-score do valor: média/desvio SÓ do treino, aplicados nos três splits.
        # As estatísticas são gravadas para o treino do TFT e para o serviço usarem as mesmas.
        self.amount_stats = fit_amount_stats(train)
        train, val, test = (self._add_amount_zscore(d)[UNIFIED_COLUMNS] for d in (train, val, test))
        Path(save_path).mkdir(parents=True, exist_ok=True)
        save_stats(self.amount_stats, Path(save_path) / "feature_stats.json",
                   note="mean/std populacional (ddof=0) por canal, ajustados só no treino")

        # Verificação de sobreposição temporal POR CANAL (correto para multi-época)
        logger.info(f"\n  Verificação de sobreposição temporal por canal:")
        all_ok = True
        for channel in df['channel'].unique():
            tr = train[train['channel'] == channel]['timestamp']
            vl = val[val['channel'] == channel]['timestamp']
            te = test[test['channel'] == channel]['timestamp']

            if len(tr) == 0 or len(vl) == 0 or len(te) == 0:
                continue

            ok1 = vl.min() >= tr.max()
            ok2 = te.min() >= vl.max()
            status = "✅" if (ok1 and ok2) else "⚠️ OVERLAP"
            if not (ok1 and ok2):
                all_ok = False
            logger.info(
                f"  {channel:<12}: train [{tr.min():.3e}→{tr.max():.3e}] "
                f"val [{vl.min():.3e}→{vl.max():.3e}] "
                f"test [{te.min():.3e}→{te.max():.3e}]  {status}"
            )

        if all_ok:
            logger.info("  ✅ Sem leakage temporal em nenhum canal.")
        else:
            logger.warning("  ⚠️  Leakage detectado — verifique os canais marcados acima.")

        train.to_csv(f"{save_path}/train_unified.csv", index=False)
        val.to_csv(f"{save_path}/val_unified.csv",     index=False)
        test.to_csv(f"{save_path}/test_unified.csv",   index=False)

        logger.info(f"\n✅ Split temporal por canal (sem leakage):")
        for name, split in [('Treino', train), ('Val', val), ('Teste', test)]:
            rate = split['is_fraud'].mean() * 100
            logger.info(f"   {name:<7}: {len(split):>8,} | "
                        f"Fraudes: {split['is_fraud'].sum():>6,} ({rate:.2f}%)")

        # Aviso sobre desbalanceamento de fraudes entre splits
        rates = [
            train['is_fraud'].mean(),
            val['is_fraud'].mean(),
            test['is_fraud'].mean(),
        ]
        if max(rates) / (min(rates) + 1e-9) > 2.0:
            logger.warning(
                f"  ⚠️  Taxa de fraude varia muito entre splits "
                f"(treino={rates[0]*100:.1f}% / val={rates[1]*100:.1f}% / teste={rates[2]*100:.1f}%). "
                f"Isso é esperado num split puramente temporal — "
                f"modelos devem usar class_weight ou pos_weight para compensar."
            )

        return train, val, test


# ─── Standalone ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Une as fontes e faz o split temporal")
    parser.add_argument("--max-per-source", type=int, default=50000,
                        help="limite de linhas por fonte (0 = sem limite)")
    parser.add_argument("--sampling", choices=["rows", "block"], default="rows",
                        help="rows: original (fraudes + normais sorteadas, taxa inflada); "
                             "block: bloco contínuo de tempo, taxa e densidade reais")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/processed/unified/")
    args = parser.parse_args()

    builder = UnifiedDatasetBuilder()
    unified = builder.build(max_per_source=args.max_per_source or None, save_path=args.out,
                            sampling=args.sampling, seed=args.seed)

    if not unified.empty:
        train, val, test = builder.split_temporal(unified, save_path=args.out)

        print(f"\n✅ Dataset unificado pronto!")
        print(f"   Salvo em: {args.out}")
        print(f"   Arquivos: unified_fraud.csv, train_unified.csv, val_unified.csv, "
              f"test_unified.csv, feature_stats.json")
