"""SQLite-persisted TTL Semantic Query Cache for LightRAG-Enterprise."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np


class SemanticQueryCache:
    """Persisted semantic cache supporting both exact and vector-similarity query hits."""

    def __init__(
        self,
        db_path: Path,
        ttl_seconds: int = 3600,
        similarity_threshold: float = 0.94,
    ) -> None:
        self._db_path = db_path
        self._ttl = ttl_seconds
        self._threshold = similarity_threshold
        self._lock = threading.RLock()
        self._hits = 0
        self._semantic_hits = 0
        self._misses = 0
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mode TEXT NOT NULL,
                    query TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    hit_count INTEGER DEFAULT 0
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_mode_exp ON semantic_cache(mode, expires_at)"
            )

    def lookup(
        self, query: str, mode: str, query_embedding: np.ndarray
    ) -> tuple[dict[str, Any] | None, str, float]:
        """Search cache for exact match or cosine similarity >= threshold within TTL."""
        now = time.time()
        q_norm = np.linalg.norm(query_embedding)
        q_vec = (query_embedding / q_norm) if q_norm > 0 else query_embedding

        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM semantic_cache WHERE expires_at < ?", (now,))
            rows = conn.execute(
                "SELECT id, query, embedding_json, response_json FROM semantic_cache WHERE mode = ? AND expires_at >= ?",
                (mode, now),
            ).fetchall()

            best_row: tuple[int, str, str] | None = None
            best_sim = -1.0

            for row_id, cached_q, emb_json, resp_json in rows:
                if cached_q.strip() == query.strip():
                    conn.execute(
                        "UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE id = ?",
                        (row_id,),
                    )
                    self._hits += 1
                    return json.loads(resp_json), "exact", 1.0

                vec = np.asarray(json.loads(emb_json), dtype=np.float32)
                v_norm = np.linalg.norm(vec)
                if v_norm > 0:
                    vec = vec / v_norm
                if vec.shape == q_vec.shape:
                    sim = float(np.dot(q_vec, vec))
                    if sim > best_sim:
                        best_sim = sim
                        best_row = (row_id, cached_q, resp_json)

            if best_row is not None and best_sim >= self._threshold:
                conn.execute(
                    "UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE id = ?",
                    (best_row[0],),
                )
                self._hits += 1
                self._semantic_hits += 1
                return json.loads(best_row[2]), "semantic", round(best_sim, 4)

            self._misses += 1
            return None, "miss", round(max(0.0, best_sim), 4)

    def store(
        self, query: str, mode: str, query_embedding: np.ndarray, response: dict[str, Any]
    ) -> None:
        now = time.time()
        expires = now + self._ttl
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO semantic_cache (mode, query, embedding_json, response_json, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    mode,
                    query.strip(),
                    json.dumps(query_embedding.astype(np.float32).tolist()),
                    json.dumps(response, ensure_ascii=False),
                    now,
                    expires,
                ),
            )

    def clear(self) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM semantic_cache")
            return cur.rowcount

    def stats(self) -> dict[str, Any]:
        now = time.time()
        with self._lock, self._connect() as conn:
            active = conn.execute(
                "SELECT COUNT(*) FROM semantic_cache WHERE expires_at >= ?", (now,)
            ).fetchone()[0]
            total = self._hits + self._misses
            return {
                "active_entries": int(active),
                "ttl_seconds": self._ttl,
                "similarity_threshold": self._threshold,
                "hits": self._hits,
                "semantic_hits": self._semantic_hits,
                "misses": self._misses,
                "hit_rate": round((self._hits / total) if total > 0 else 0.0, 4),
            }
