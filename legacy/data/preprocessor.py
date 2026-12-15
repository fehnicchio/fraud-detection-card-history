# src/data/preprocessor.py
"""
Pré-processamento do dataset Credit Card Fraud.

Pipeline:
1. Carregar dados brutos
2. Criar features temporais (janelas de tempo)
3. Normalizar Amount e Time
4. Criar séries temporais agregadas por janela
5. Separar treino/validação/teste
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger(__name__)


class CreditCardPreprocessor:
    """Pré-processador do dataset de cartão de crédito."""

    def __init__(
        self,
        window_size: int = 3600,   # janela de 1 hora em segundos
        step_size:   int = 1800,   # passo de 30 minutos
    ):
        self.window_size  = window_size
        self.step_size    = step_size
        self.scaler_amount = StandardScaler()
        self.scaler_time   = StandardScaler()

    def load(self, path: str = "data/raw/creditcard.csv") -> pd.DataFrame:
        """Carrega o dataset bruto."""
        logger.info(f"Carregando dataset de {path}...")
        df = pd.read_csv(path)
        logger.info(f"✅ {len(df):,} transações carregadas")
        logger.info(f"   Fraudes: {df['Class'].sum():,} ({df['Class'].mean()*100:.3f}%)")
        return df

    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cria features temporais a partir do campo Time."""
        df = df.copy()

        # Converter segundos para horas e minutos
        df['hour']    = (df['Time'] // 3600).astype(int)
        df['minute']  = ((df['Time'] % 3600) // 60).astype(int)
        df['day']     = (df['Time'] // 86400).astype(int)  # dia 0 ou 1

        # Features cíclicas (seno/cosseno para capturar periodicidade)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

        logger.info("✅ Features temporais criadas")
        return df

    def normalize(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Normaliza Amount e Time."""
        df = df.copy()

        if fit:
            df['Amount_scaled'] = self.scaler_amount.fit_transform(df[['Amount']])
            df['Time_scaled']   = self.scaler_time.fit_transform(df[['Time']])
        else:
            df['Amount_scaled'] = self.scaler_amount.transform(df[['Amount']])
            df['Time_scaled']   = self.scaler_time.transform(df[['Time']])

        logger.info("✅ Normalização aplicada")
        return df

    def aggregate_time_windows(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Agrega transações em janelas de tempo.

        Cada linha do resultado representa uma janela temporal com:
        - volume total de transações
        - valor médio e total
        - número de fraudes
        - taxa de fraude
        - features estatísticas dos Vs
        """
        logger.info(f"Agregando em janelas de {self.window_size//60}min "
                    f"(passo {self.step_size//60}min)...")

        windows = []
        max_time = int(df['Time'].max())

        # Calcular threshold dinâmico ANTES do loop
        # (precisa de uma passagem prévia para calcular)
        fraud_rates = []
        for s in range(0, max_time - self.window_size + 1, self.step_size):
            mask = (df['Time'] >= s) & (df['Time'] < s + self.window_size)
            w = df[mask]
            if len(w) > 0:
                fraud_rates.append(float(w['Class'].mean()))

        # Threshold = percentil 75 (top 25% das janelas mais suspeitas)
        anomaly_threshold = float(np.percentile(fraud_rates, 75)) if fraud_rates else 0.001
        logger.info(f"  Threshold dinâmico: {anomaly_threshold:.6f}")

        for start in range(0, max_time - self.window_size + 1, self.step_size):
            end  = start + self.window_size
            mask = (df['Time'] >= start) & (df['Time'] < end)
            window_df = df[mask]

            if len(window_df) == 0:
                continue

            # Features da janela
            row = {
                'window_start':    start,
                'window_end':      end,
                'hour':            int(start // 3600),
                'day':             int(start // 86400),

                # Volume
                'tx_count':        len(window_df),
                'fraud_count':     int(window_df['Class'].sum()),
                'fraud_rate':      float(window_df['Class'].mean()),

                # Valor
                'amount_sum':      float(window_df['Amount'].sum()),
                'amount_mean':     float(window_df['Amount'].mean()),
                'amount_std':      float(window_df['Amount'].std() or 0),
                'amount_max':      float(window_df['Amount'].max()),

                # Features PCA (médias)
                **{f'V{i}_mean': float(window_df[f'V{i}'].mean())
                for i in range(1, 15)},  # V1-V14 (mais importantes)

                # Calcular threshold dinâmico baseado no percentil 75 da fraud_rate
                # Isso garante sempre ~25% de anomalias independente do window_size
                'is_anomaly': int(window_df['Class'].mean() > anomaly_threshold),
            }
            windows.append(row)

        result = pd.DataFrame(windows)
        logger.info(f"✅ {len(result)} janelas criadas")
        logger.info(f"   Janelas com fraude: {result['is_anomaly'].sum()} "
                    f"({result['is_anomaly'].mean()*100:.1f}%)")
        return result

    def split(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.7,
        val_ratio:   float = 0.15,
    ) -> tuple:
        """
        Split estratificado que preserva a proporção de anomalias
        em cada conjunto, mantendo ordem temporal dentro de cada bloco.

        Estratégia: divide o dataset em blocos e distribui os blocos
        entre treino/val/teste de forma estratificada.
        """
        n_blocks = 10  # divide em 10 blocos temporais

        block_size = len(df) // n_blocks
        blocks = []

        for i in range(n_blocks):
            start = i * block_size
            end   = start + block_size if i < n_blocks - 1 else len(df)
            blocks.append(df.iloc[start:end])

        # Separar blocos com e sem anomalias
        blocks_with_anomaly    = [b for b in blocks if b['is_anomaly'].sum() > 0]
        blocks_without_anomaly = [b for b in blocks if b['is_anomaly'].sum() == 0]

        def allocate(block_list, train_r, val_r):
            n     = len(block_list)
            n_tr  = max(1, int(n * train_r))
            n_val = max(1, int(n * val_r))
            return (
                block_list[:n_tr],
                block_list[n_tr:n_tr + n_val],
                block_list[n_tr + n_val:],
            )

        # Distribuir blocos com anomalia
        tr_a, val_a, te_a = allocate(blocks_with_anomaly,    train_ratio, val_ratio)
        # Distribuir blocos sem anomalia
        tr_n, val_n, te_n = allocate(blocks_without_anomaly, train_ratio, val_ratio)

        # Combinar e ordenar temporalmente
        train = pd.concat(tr_a  + tr_n ).sort_values('window_start').reset_index(drop=True)
        val   = pd.concat(val_a + val_n).sort_values('window_start').reset_index(drop=True)
        test  = pd.concat(te_a  + te_n ).sort_values('window_start').reset_index(drop=True)

        logger.info(f"✅ Split estratificado:")
        logger.info(f"   Treino : {len(train):4d} janelas | {train['is_anomaly'].sum():3d} anomalias ({train['is_anomaly'].mean()*100:.1f}%)")
        logger.info(f"   Val    : {len(val):4d} janelas | {val['is_anomaly'].sum():3d} anomalias ({val['is_anomaly'].mean()*100:.1f}%)")
        logger.info(f"   Teste  : {len(test):4d} janelas | {test['is_anomaly'].sum():3d} anomalias ({test['is_anomaly'].mean()*100:.1f}%)")

        return train, val, test

    def run_pipeline(
        self,
        raw_path:  str = "data/raw/creditcard.csv",
        save_path: str = "data/processed/",
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Executa o pipeline completo.

        Returns:
            df_raw, df_windows, (train, val, test)
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)

        # 1. Carregar
        df = self.load(raw_path)

        # 2. Features temporais
        df = self.create_time_features(df)

        # 3. Normalizar
        df = self.normalize(df, fit=True)

        # 4. Agregar em janelas
        df_windows = self.aggregate_time_windows(df)

        # 5. Normalizar features das janelas
        feature_cols = ['tx_count', 'amount_sum', 'amount_mean', 'amount_std'] + \
                       [f'V{i}_mean' for i in range(1, 15)]

        scaler_windows = StandardScaler()
        df_windows[feature_cols] = scaler_windows.fit_transform(
            df_windows[feature_cols]
        )

        # 6. Split temporal
        train, val, test = self.split(df_windows)

        # 7. Salvar
        df.to_csv(f"{save_path}/transactions_processed.csv", index=False)
        df_windows.to_csv(f"{save_path}/windows.csv",        index=False)
        train.to_csv(f"{save_path}/train.csv",               index=False)
        val.to_csv(f"{save_path}/val.csv",                   index=False)
        test.to_csv(f"{save_path}/test.csv",                 index=False)

        logger.info(f"✅ Dados salvos em {save_path}")

        return df, df_windows, train, val, test


# ── Teste standalone ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    preprocessor = CreditCardPreprocessor(
        window_size=1800,  # 30 minutos
        step_size=600,    # 10 minutos
    )

    df_raw, df_windows, train, val, test = preprocessor.run_pipeline()

    print("\n📊 Resumo do pré-processamento:")
    print(f"  Transações brutas:  {len(df_raw):,}")
    print(f"  Janelas criadas:    {len(df_windows):,}")
    print(f"  Treino:             {len(train):,} janelas")
    print(f"  Validação:          {len(val):,}  janelas")
    print(f"  Teste:              {len(test):,}  janelas")
    print(f"\n  Colunas das janelas: {list(df_windows.columns)}")
    print(f"\n  Primeiras janelas:")
    print(df_windows[['window_start', 'tx_count', 'fraud_count',
                       'fraud_rate', 'amount_mean']].head(10))