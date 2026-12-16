"""
store.py — Histórico de transações por cartão em SQLite (vem com o Python, sem dependência).

Guarda o histórico inteiro de cada cartão, porque parte das features usa todo o passado
(média e máximo anteriores, categoria e comerciante novos). Em produção, o caminho natural é
manter agregados incrementais por cartão e só as últimas transações; aqui o histórico completo
garante que o serviço calcula exatamente as mesmas features do treino.
"""

import sqlite3
import threading
from pathlib import Path

import pandas as pd

COLUMNS = ["tx_id", "card_id", "timestamp", "amount", "merchant", "category",
           "merchant_lat", "merchant_long", "card_lat", "card_long", "city_pop", "dob"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    seq            INTEGER PRIMARY KEY AUTOINCREMENT,   -- ordem de chegada (desempate)
    tx_id          TEXT UNIQUE NOT NULL,
    card_id        TEXT NOT NULL,
    timestamp      TEXT NOT NULL,                        -- 'YYYY-MM-DD HH:MM:SS'
    amount         REAL NOT NULL,
    merchant       TEXT NOT NULL,
    category       TEXT NOT NULL,
    merchant_lat   REAL NOT NULL,
    merchant_long  REAL NOT NULL,
    card_lat       REAL NOT NULL,
    card_long      REAL NOT NULL,
    city_pop       INTEGER NOT NULL,
    dob            TEXT NOT NULL,
    score          REAL,
    alert          INTEGER,
    fraud_confirmed INTEGER,                             -- NULL = sem retorno; 1 = fraude; 0 = legítima
    created_at     TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_card_time ON transactions (card_id, timestamp, seq);
"""


class HistoryStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.executescript(SCHEMA)
        self._conn.execute("PRAGMA journal_mode=WAL")

    def close(self):
        self._conn.close()

    def history(self, card_id: str, until: str) -> pd.DataFrame:
        """Transações do cartão com timestamp <= `until`, da mais antiga para a mais recente."""
        with self._lock:
            return pd.read_sql_query(
                f"SELECT {', '.join(COLUMNS)} FROM transactions "
                "WHERE card_id = ? AND timestamp <= ? ORDER BY timestamp, seq",
                self._conn, params=(card_id, until))

    def exists(self, tx_id: str) -> bool:
        with self._lock:
            return self._conn.execute("SELECT 1 FROM transactions WHERE tx_id = ?",
                                      (tx_id,)).fetchone() is not None

    def insert(self, tx: dict, score: float = None, alert: bool = None) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                f"INSERT INTO transactions ({', '.join(COLUMNS)}, score, alert) "
                f"VALUES ({', '.join('?' * (len(COLUMNS) + 2))})",
                [tx[c] for c in COLUMNS] + [score, None if alert is None else int(alert)])

    def insert_many(self, df: pd.DataFrame) -> None:
        """Carga inicial de histórico (sem nota)."""
        with self._lock, self._conn:
            self._conn.executemany(
                f"INSERT INTO transactions ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
                df[COLUMNS].itertuples(index=False, name=None))

    def set_label(self, tx_id: str, is_fraud: bool) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("UPDATE transactions SET fraud_confirmed = ? WHERE tx_id = ?",
                                     (int(is_fraud), tx_id))
            return cur.rowcount > 0

    def stats(self) -> dict:
        with self._lock:
            n, cards, labeled = self._conn.execute(
                "SELECT COUNT(*), COUNT(DISTINCT card_id), COUNT(fraud_confirmed) FROM transactions").fetchone()
        return {"transacoes": n, "cartoes": cards, "com_retorno": labeled}
