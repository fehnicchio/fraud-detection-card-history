"""
seq_model.py — Modelo de sequência leve para CPU: GRU sobre as últimas L transações da entidade.

Por que não o TFT do pytorch-forecasting na v2:
  - ele só pontua transações com histórico mínimo (min_encoder_length); no IEEE-CIS muitos
    clientes têm 1 a 3 transações, e essas ficariam de fora da avaliação;
  - com centenas de milhares de entidades, montar o TimeSeriesDataSet domina o tempo em CPU.
Aqui as janelas são montadas por índice direto nos arrays (sem cópia), o histórico pode ter
de 0 a L−1 transações, e toda transação recebe nota.

Entrada de cada passo: features da transação + intervalo até a anterior + categoria
(embedding) + flag de passo válido. A transação atual é o último passo.
"""

import logging
import time

import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score

logger = logging.getLogger(__name__)


class SeqData:
    """Arrays ordenados por (entidade, tempo) e a montagem das janelas."""

    def __init__(self, entity: np.ndarray, x_num: np.ndarray, x_cat: np.ndarray, window: int):
        first = np.r_[True, entity[1:] != entity[:-1]]
        self.start = np.maximum.accumulate(np.where(first, np.arange(len(entity)), 0))
        self.x_num = np.ascontiguousarray(x_num, dtype=np.float32)
        self.x_cat = np.ascontiguousarray(x_cat, dtype=np.int64)
        self.L = window
        self._offsets = np.arange(window - 1, -1, -1)

    def batch(self, rows: np.ndarray, donors: np.ndarray = None):
        """
        Janela de `rows`. Com `donors`, o histórico (passos anteriores) vem da janela do doador
        e só o último passo é a transação de `rows` (ablação do histórico).
        """
        steps = rows[:, None] - self._offsets[None, :]
        starts = self.start[rows][:, None]
        if donors is not None:
            hist = donors[:, None] - self._offsets[None, :-1]          # as L−1 anteriores ao doador
            steps = np.concatenate([hist, rows[:, None]], axis=1)
            starts = np.concatenate([np.repeat(self.start[donors][:, None], self.L - 1, 1),
                                     self.start[rows][:, None]], axis=1)
        valid = steps >= starts
        steps = np.where(valid, steps, 0)
        xn = self.x_num[steps] * valid[..., None]
        xc = self.x_cat[steps] * valid
        xn = np.concatenate([xn, valid[..., None].astype(np.float32)], axis=-1)
        return torch.from_numpy(xn), torch.from_numpy(xc)


class SeqModel(nn.Module):
    def __init__(self, n_num: int, n_cat: int, hidden: int = 32, emb: int = 8, dropout: float = 0.1):
        super().__init__()
        self.emb = nn.Embedding(n_cat + 1, emb)
        self.inp = nn.Linear(n_num + 1 + emb, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, xn, xc):
        z = torch.relu(self.inp(torch.cat([xn, self.emb(xc)], dim=-1)))
        out, _ = self.gru(z)
        return self.head(torch.cat([out[:, -1], z[:, -1]], dim=-1)).squeeze(-1)


def predict(model, data: SeqData, rows: np.ndarray, batch: int = 4096,
            shuffle_history: bool = False, seed: int = 0) -> np.ndarray:
    """Logits para `rows`. shuffle_history=True troca o histórico pelo de outra linha de `rows`."""
    model.eval()
    rng = np.random.default_rng(seed)
    donors_all = rng.permutation(rows) if shuffle_history else None
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            r = rows[i:i + batch]
            d = donors_all[i:i + batch] if shuffle_history else None
            out.append(model(*data.batch(r, d)).numpy())
    return np.concatenate(out) if out else np.empty(0)


def train(data: SeqData, y: np.ndarray, train_rows: np.ndarray, val_rows: np.ndarray,
          hidden: int = 32, epochs: int = 8, patience: int = 2, neg_frac: float = 0.1,
          batch: int = 512, lr: float = 2e-3, seed: int = 42, n_cat: int = None) -> SeqModel:
    """
    Treino com subamostragem de normais por época (todas as fraudes + neg_frac das normais,
    sorteadas de novo a cada época). Validação SEM subamostragem. Early stopping por PR-AUC.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_cat = n_cat if n_cat is not None else int(data.x_cat.max())
    model = SeqModel(data.x_num.shape[1], n_cat, hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    pos = train_rows[y[train_rows] == 1]
    neg = train_rows[y[train_rows] == 0]
    n_neg = max(1, int(len(neg) * neg_frac))
    pos_weight = torch.tensor(min(10.0, np.sqrt(n_neg / max(len(pos), 1))))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    logger.info(f"  GRU: {sum(p.numel() for p in model.parameters()):,} parâmetros | "
                f"por época {len(pos):,} fraudes + {n_neg:,} normais | pos_weight {pos_weight:.2f}")

    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        t0 = time.perf_counter()
        model.train()
        rows = np.concatenate([pos, rng.choice(neg, n_neg, replace=False)])
        rng.shuffle(rows)
        yt = torch.from_numpy(y.astype(np.float32))
        total = 0.0
        for i in range(0, len(rows), batch):
            r = rows[i:i + batch]
            loss = loss_fn(model(*data.batch(r)), yt[r])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(r)
        ap = average_precision_score(y[val_rows], predict(model, data, val_rows))
        logger.info(f"  época {ep + 1}/{epochs} | loss {total / len(rows):.4f} | "
                    f"val PR-AUC {ap:.4f} | {time.perf_counter() - t0:.0f}s")
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                logger.info("  parada antecipada")
                break
    model.load_state_dict(best_state)
    return model
