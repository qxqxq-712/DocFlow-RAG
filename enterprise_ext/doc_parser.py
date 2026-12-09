"""Multi-format enterprise document parser (PDF, DOCX, Markdown, TXT) & SQLite metadata store."""

from __future__ import annotations

import io
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    """Parse PDF, DOCX, Markdown, or plain text uploads into clean UTF-8 text."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip())
    if ext == ".docx":
        import docx

        doc = docx.Document(io.BytesIO(data))
        paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paras)
    return data.decode("utf-8", errors="ignore").strip()


class DocumentMetadataStore:
    """SQLite metadata registry for ingested enterprise documents."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    department TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    source_type TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def upsert(
        self,
        doc_id: str,
        title: str,
        department: str,
        char_count: int,
        chunk_count: int,
        source_type: str = "text",
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (doc_id, title, department, char_count, chunk_count, source_type, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    title=excluded.title,
                    department=excluded.department,
                    char_count=excluded.char_count,
                    chunk_count=excluded.chunk_count,
                    source_type=excluded.source_type,
                    created_at=excluded.created_at
                """,
                (doc_id, title, department, char_count, chunk_count, source_type, time.time()),
            )

    def list_all(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]
