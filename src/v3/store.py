"""
store.py — Histórico de transações por cartão em SQLite (vem com o Python, sem dependência).

Duas tabelas:
  transactions  todas as transações (auditoria, retorno de chargeback, retreino e reconstrução)
  card_state    o estado incremental de cada cartão (incremental.py), usado para pontuar sem
                reler o histórico; gravado na mesma transação do banco que a transação nova.
"""

import json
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
CREATE TABLE IF NOT EXISTS card_state (
    card_id    TEXT PRIMARY KEY,
    state      TEXT NOT NULL,                            -- JSON (ver incremental.py)
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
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

    def history(self, card_id: str, until: str = "9999-12-31 23:59:59") -> pd.DataFrame:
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

    def get_state(self, card_id: str):
        """Estado incremental do cartão (dict) ou None se o cartão não tem estado salvo."""
        with self._lock:
            row = self._conn.execute("SELECT state FROM card_state WHERE card_id = ?",
                                     (card_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def insert_with_state(self, tx: dict, state: dict, score: float = None, alert: bool = None) -> None:
        """Grava a transação e o novo estado do cartão na MESMA transação do banco."""
        with self._lock, self._conn:
            self._conn.execute(
                f"INSERT INTO transactions ({', '.join(COLUMNS)}, score, alert) "
                f"VALUES ({', '.join('?' * (len(COLUMNS) + 2))})",
                [tx[c] for c in COLUMNS] + [score, None if alert is None else int(alert)])
            self._put_state(tx["card_id"], state)

    def put_state(self, card_id: str, state: dict) -> None:
        with self._lock, self._conn:
            self._put_state(card_id, state)

    def _put_state(self, card_id: str, state: dict) -> None:
        self._conn.execute(
            "INSERT INTO card_state (card_id, state, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP) "
            "ON CONFLICT(card_id) DO UPDATE SET state = excluded.state, updated_at = CURRENT_TIMESTAMP",
            (card_id, json.dumps({k: v for k, v in state.items() if not k.startswith("_")})))

    def delete_state(self, card_id: str) -> None:
        """Invalida o estado (ex.: transação gravada pelo caminho completo); será reconstruído."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM card_state WHERE card_id = ?", (card_id,))

    def cards(self) -> list:
        with self._lock:
            return [r[0] for r in self._conn.execute("SELECT DISTINCT card_id FROM transactions")]

    def insert_many(self, df: pd.DataFrame) -> None:
        """Carga em lote (histórico inicial). Usa score/alert/fraud_confirmed se vierem no df."""
        extra = [c for c in ("score", "alert", "fraud_confirmed") if c in df.columns]
        cols = COLUMNS + extra
        data = df[cols].astype(object).where(df[cols].notna(), None)
        with self._lock, self._conn:
            self._conn.executemany(
                f"INSERT INTO transactions ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                data.itertuples(index=False, name=None))

    def transactions(self, since: str = None) -> pd.DataFrame:
        """Transações (com nota, alerta e retorno), por cartão e em ordem de horário."""
        where, params = ("WHERE timestamp >= ?", (since,)) if since else ("", ())
        with self._lock:
            return pd.read_sql_query(
                f"SELECT {', '.join(COLUMNS)}, score, alert, fraud_confirmed FROM transactions "
                f"{where} ORDER BY card_id, timestamp, seq", self._conn, params=params)

    def last_timestamp(self):
        with self._lock:
            return self._conn.execute("SELECT MAX(timestamp) FROM transactions").fetchone()[0]

    def set_label(self, tx_id: str, is_fraud: bool) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("UPDATE transactions SET fraud_confirmed = ? WHERE tx_id = ?",
                                     (int(is_fraud), tx_id))
            return cur.rowcount > 0

    def stats(self) -> dict:
        with self._lock:
            n, cards, labeled = self._conn.execute(
                "SELECT COUNT(*), COUNT(DISTINCT card_id), COUNT(fraud_confirmed) FROM transactions").fetchone()
            states = self._conn.execute("SELECT COUNT(*) FROM card_state").fetchone()[0]
        return {"transacoes": n, "cartoes": cards, "cartoes_com_estado": states, "com_retorno": labeled}
