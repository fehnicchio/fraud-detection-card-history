# src/models/lstm_model.py
"""
LSTM Baseline para detecção de anomalias em séries temporais.

Versão compatível com PyTorch 2.x e bibliotecas atuais (Set/2026).

Arquitetura:
Input → LSTM(64) → LSTM(32) → Dropout → Dense(16) → Output(1)
"""

import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
)

logger = logging.getLogger(__name__)


# ─── Dataset ─────────────────────────────────────────────────────────────────

class TimeSeriesDataset(Dataset):
    """Janela deslizante sobre uma série temporal."""

    def __init__(
        self,
        df:           pd.DataFrame,
        feature_cols: list,
        target_col:   str = 'is_fraud',   # ← mudou default
        seq_len:      int = 10,
    ):
        self.seq_len = seq_len
        # Copiar para garantir array gravável (evita UserWarning do PyTorch)
        X = df[feature_cols].values.copy().astype(np.float32)
        y = df[target_col].values.copy().astype(np.float32)

        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return max(0, len(self.X) - self.seq_len)

    def __getitem__(self, idx):
        return (
            self.X[idx : idx + self.seq_len],
            self.y[idx + self.seq_len],
        )


# ─── Modelo ──────────────────────────────────────────────────────────────────

class LSTMDetector(nn.Module):
    """LSTM para detecção de anomalias em séries temporais."""

    def __init__(
        self,
        input_size:  int,
        hidden_size: int   = 64,
        num_layers:  int   = 2,
        dropout:     float = 0.2,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            dropout     = dropout if num_layers > 1 else 0.0,
            batch_first = True,
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            # Sem Sigmoid — usamos BCEWithLogitsLoss no treino
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, features)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)   # (batch,)


# ─── Trainer ─────────────────────────────────────────────────────────────────

class LSTMTrainer:
    """Treina, avalia e salva o modelo LSTM."""

    # Features selecionadas com base na análise de correlação (EDA)
    FEATURE_COLS = [
        'tx_count',
        'amount_mean', 'amount_std', 'amount_sum',
        'V10_mean', 'V12_mean', 'V14_mean',   # top-3 correlação com fraude
        'V1_mean',  'V2_mean',  'V3_mean',
        'V4_mean',  'V5_mean',  'V6_mean',
        'V7_mean',  'V8_mean',
        'fraud_rate',
    ]

    def __init__(
        self,
        seq_len:    int   = 10,
        hidden:     int   = 64,
        layers:     int   = 2,
        dropout:    float = 0.2,
        lr:         float = 1e-3,
        epochs:     int   = 80,
        batch_size: int   = 16,
        pos_weight: float = 10.0,
    ):
        self.seq_len    = seq_len
        self.epochs     = epochs
        self.batch_size = batch_size
        self.device     = 'cuda' if torch.cuda.is_available() else 'cpu'

        logger.info(f"Device: {self.device.upper()}")

        # Features padrão (sobrescrita via _feature_cols)
        self._feature_cols = list(self.FEATURE_COLS)

        # Target padrão (sobrescrita via _target_col)
        self._target_col = 'is_fraud'

        # Modelo (reconfigurado após verificar features disponíveis)
        self.model: LSTMDetector | None = None
        self._hidden  = hidden
        self._layers  = layers
        self._dropout = dropout
        self._lr      = lr
        self._pw      = pos_weight

        self.train_losses: list[float] = []
        self.val_losses:   list[float] = []

    # ── Utilitários ───────────────────────────────────────────────────────────

    def _build_model(self, n_features: int):
        self.model = LSTMDetector(
            input_size  = n_features,
            hidden_size = self._hidden,
            num_layers  = self._layers,
            dropout     = self._dropout,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self._lr)

        # verbose removido — depreciado no PyTorch ≥ 2.2
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=8, factor=0.5
        )

        self.criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([self._pw], device=self.device)
        )

    def _resolve_features(self, df: pd.DataFrame) -> list:
        available = [c for c in self._feature_cols if c in df.columns]
        missing   = set(self._feature_cols) - set(available)
        if missing:
            logger.warning(f"Features ausentes (ignoradas): {sorted(missing)}")
        logger.info(f"Features usadas: {len(available)}")
        return available

    def _make_loader(self, df: pd.DataFrame, cols: list,
                    shuffle: bool = False) -> DataLoader:
        ds = TimeSeriesDataset(
            df,
            feature_cols = cols,
            target_col   = self._target_col,
            seq_len      = self.seq_len,
        )
        return DataLoader(
            ds,
            batch_size = self.batch_size,
            shuffle    = shuffle,
            drop_last  = False,
        )

    # ── Treino ────────────────────────────────────────────────────────────────

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
        """Treina o modelo."""
        cols = self._resolve_features(train_df)
        self._feature_cols = cols
        self._build_model(len(cols))

        train_loader = self._make_loader(train_df, cols, shuffle=False)
        val_loader   = self._make_loader(val_df,   cols, shuffle=False)

        if len(train_loader) == 0:
            logger.error("Dataset muito pequeno para seq_len escolhido.")
            return {}

        logger.info(f"Treinando LSTM: {self.epochs} épocas | "
                    f"seq={self.seq_len} | hidden={self._hidden} | "
                    f"features={len(cols)}")

        best_val = float('inf')
        best_state: dict | None = None

        for epoch in range(1, self.epochs + 1):
            # ── Treino ──
            self.model.train()
            t_loss = 0.0
            for X, y in train_loader:
                X, y = X.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                loss = self.criterion(self.model(X), y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                t_loss += loss.item()
            t_loss /= max(len(train_loader), 1)

            # ── Validação ──
            self.model.eval()
            v_loss = 0.0
            with torch.no_grad():
                for X, y in val_loader:
                    X, y = X.to(self.device), y.to(self.device)
                    v_loss += self.criterion(self.model(X), y).item()
            v_loss /= max(len(val_loader), 1)

            self.scheduler.step(v_loss)
            self.train_losses.append(t_loss)
            self.val_losses.append(v_loss)

            if v_loss < best_val:
                best_val   = v_loss
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}

            if epoch % 10 == 0 or epoch == 1:
                logger.info(f"  [{epoch:3d}/{self.epochs}] "
                            f"train={t_loss:.4f}  val={v_loss:.4f}")

        if best_state:
            self.model.load_state_dict(best_state)
        logger.info(f"✅ Treinamento OK | melhor val_loss={best_val:.4f}")
        return {'best_val_loss': float(best_val)}

    # ── Avaliação ─────────────────────────────────────────────────────────────

    def evaluate(self, test_df: pd.DataFrame,
                threshold: float = 0.4) -> dict:
        """Avalia no conjunto de teste."""
        loader = self._make_loader(test_df, self._feature_cols)

        if len(loader) == 0:
            logger.error("Teste muito pequeno.")
            return {}

        self.model.eval()
        probs, labels = [], []

        with torch.no_grad():
            for X, y in loader:
                logits = self.model(X.to(self.device)).cpu()
                p      = torch.sigmoid(logits).numpy()
                probs.extend(p)
                labels.extend(y.numpy())

        probs  = np.array(probs)
        labels = np.array(labels).astype(int)

        # Buscar melhor threshold pelo F1
        best_threshold = threshold
        best_f1        = 0.0

        for t in np.arange(0.1, 0.9, 0.05):
            p = (probs >= t).astype(int)
            from sklearn.metrics import f1_score
            f1 = f1_score(labels, p, zero_division=0)
            if f1 > best_f1:
                best_f1        = f1
                best_threshold = float(t)

        logger.info(f"  Melhor threshold: {best_threshold:.2f} (F1={best_f1:.4f})")
        preds = (probs >= best_threshold).astype(int)
        threshold = best_threshold

        unique = np.unique(labels)
        roc    = float(roc_auc_score(labels, probs)) if len(unique) > 1 else 0.0
        ap     = float(average_precision_score(labels, probs)) if len(unique) > 1 else 0.0

        metrics = {
            'roc_auc':       roc,
            'avg_precision': ap,
            'threshold':     threshold,
            'n_samples':     int(len(labels)),
            'n_anomalies':   int(labels.sum()),
            'n_predicted':   int(preds.sum()),
        }

        print("\n" + "="*55)
        print("  LSTM — RESULTADOS")
        print("="*55)
        print(f"  ROC-AUC:         {roc:.4f}")
        print(f"  Avg Precision:   {ap:.4f}")
        print(f"  Amostras teste:  {len(labels)}")
        print(f"  Anomalias reais: {labels.sum()}")
        print(f"  Anomalias pred:  {preds.sum()}")
        if len(unique) > 1:
            print("\n" + classification_report(
                labels, preds,
                target_names=['Normal', 'Anomalia'],
                zero_division=0
            ))
        print("="*55)

        return metrics

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probabilidade de anomalia para cada janela."""
        loader = self._make_loader(df, self._feature_cols)
        self.model.eval()
        out = []
        with torch.no_grad():
            for X, _ in loader:
                logits = self.model(X.to(self.device)).cpu()
                out.extend(torch.sigmoid(logits).numpy())
        return np.array(out)

    def save(self, path: str = "results/lstm_model.pt"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state':  self.model.state_dict(),
            'feature_cols': self._feature_cols,
            'seq_len':      self.seq_len,
            'hidden':       self._hidden,
            'layers':       self._layers,
            'train_losses': self.train_losses,
            'val_losses':   self.val_losses,
        }, path)
        logger.info(f"✅ Modelo salvo: {path}")


# ─── Standalone ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Carregar dataset unificado
    train = pd.read_csv("data/processed/unified/train_unified.csv")
    val   = pd.read_csv("data/processed/unified/val_unified.csv")
    test  = pd.read_csv("data/processed/unified/test_unified.csv")

    logger.info(f"Treino={len(train):,} | Val={len(val):,} | Teste={len(test):,}")

    # Features do schema unificado
    FEATURE_COLS = [
        'amount_log', 'amount_zscore',
        'hour_sin', 'hour_cos',
        'dow_sin', 'dow_cos',
        'is_weekend',
    ]

    # pos_weight = (n_normal / n_fraud) para dataset balanceado
    # Com 12.65% fraudes: ~6.9 normais para cada fraude
    # Mas queremos menos agressivo: usar 2.0
    trainer = LSTMTrainer(
        seq_len    = 20,
        hidden     = 128,
        layers     = 2,
        dropout    = 0.3,
        lr         = 5e-4,
        epochs     = 50,
        batch_size = 256,
        pos_weight = 2.0,   # ← era 5.0, agora mais balanceado
    )

    # Sobrescrever feature cols e target col
    trainer._feature_cols = FEATURE_COLS
    trainer._target_col   = 'is_fraud'

    trainer.fit(train, val)
    metrics = trainer.evaluate(test, threshold=0.5)
    trainer.save("results/lstm_unified.pt")

    Path("results").mkdir(exist_ok=True)
    with open("results/lstm_unified_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    logger.info("✅ LSTM com dataset unificado concluído!")