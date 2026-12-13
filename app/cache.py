import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class ContentCache:
    """Small SQLite TTL cache for normalized provider results."""

    def __init__(self, database_path: Path, ttl_seconds: int):
        self.database_path = database_path
        self.ttl_seconds = ttl_seconds
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS content_cache (
                    cache_key TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    expires_at REAL NOT NULL
                )"""
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_content_cache_expiry ON content_cache(expires_at)")

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def make_key(source: str, query: dict[str, Any]) -> str:
        canonical = json.dumps(query, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(f"{source}:{canonical}".encode("utf-8")).hexdigest()

    def get(self, key: str) -> Any | None:
        now = time.time()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT payload, expires_at FROM content_cache WHERE cache_key = ?", (key,)
            ).fetchone()
            if row is None:
                return None
            if row["expires_at"] <= now:
                connection.execute("DELETE FROM content_cache WHERE cache_key = ?", (key,))
                return None
            return json.loads(row["payload"])

    def set(self, key: str, payload: Any) -> None:
        if self.ttl_seconds <= 0:
            return
        now = time.time()
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO content_cache(cache_key, payload, expires_at)
                   VALUES (?, ?, ?)
                   ON CONFLICT(cache_key) DO UPDATE SET
                     payload = excluded.payload, expires_at = excluded.expires_at""",
                (key, serialized, now + self.ttl_seconds),
            )

