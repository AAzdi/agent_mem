from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime

from mem_agent.config import Settings, DEFAULT_SETTINGS
from memory.schemas import WorkingMemory


def _now_iso() -> str:
    return datetime.utcnow().isoformat()


class SQLiteWorkingStore:
    """SQLite store for *working memory only*.

    Long-term memory is handled by Mem0.
    """

    def __init__(self, settings: Settings = DEFAULT_SETTINGS):
        self.settings = settings
        os.makedirs(os.path.dirname(settings.sqlite_path), exist_ok=True)
        self._conn = sqlite3.connect(settings.sqlite_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS working_memory (
                    user_id TEXT PRIMARY KEY,
                    json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def get_working(self, user_id: str) -> WorkingMemory:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT json FROM working_memory WHERE user_id=?", (user_id,))
            row = cur.fetchone()
        if row is None:
            return WorkingMemory(user_id=user_id)
        data = json.loads(row["json"])
        return WorkingMemory.model_validate(data)

    def upsert_working(self, wm: WorkingMemory) -> None:
        wm.updated_at = datetime.utcnow()
        payload = wm.model_dump(mode="json")
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO working_memory(user_id, json, updated_at)
                VALUES(?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    json=excluded.json,
                    updated_at=excluded.updated_at
                """,
                (wm.user_id, json.dumps(payload, ensure_ascii=False), _now_iso()),
            )
            self._conn.commit()

    def reset_user(self, user_id: str) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM working_memory WHERE user_id=?", (user_id,))
            self._conn.commit()
