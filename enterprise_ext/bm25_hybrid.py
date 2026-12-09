"""Chinese BM25 Sparse Retrieval + Reciprocal Rank Fusion (RRF) companion index for LightRAG."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jieba
from rank_bm25 import BM25Plus

_TOKEN_CLEAN = re.compile(r"[^\w\u4e00-\u9fff\-\.]+")


def tokenize_zh_en(text: str) -> list[str]:
    """Tokenize mixed Chinese/English technical & policy text preserving policy IDs like HR-2026-01."""
    cleaned = _TOKEN_CLEAN.sub(" ", text.lower())
    tokens: list[str] = []
    for part in cleaned.split():
        if re.fullmatch(r"[a-z0-9\-\.]+", part):
            tokens.append(part)
            # Also index hyphen subparts so 'hr-2026-01' matches '2026' or 'hr'
            if "-" in part:
                tokens.extend(p for p in part.split("-") if p)
        else:
            tokens.extend(t.strip() for t in jieba.cut_for_search(part) if t.strip())
    return tokens


@dataclass
class IndexedChunk:
    chunk_id: str
    doc_id: str
    title: str
    department: str
    content: str


class BM25HybridIndex:
    """Persisted Chinese BM25 index that complements LightRAG graph+vector retrieval."""

    def __init__(self, index_path: Path) -> None:
        self._path = index_path
        self._chunks: list[IndexedChunk] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Plus | None = None
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            self._chunks = [IndexedChunk(**item) for item in raw]
            self._rebuild()
        except Exception:
            self._chunks = []

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps([asdict(c) for c in self._chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _rebuild(self) -> None:
        if not self._chunks:
            self._tokenized_corpus = []
            self._bm25 = None
            return
        self._tokenized_corpus = [
            tokenize_zh_en(f"{c.doc_id} {c.title} {c.department} {c.content}")
            for c in self._chunks
        ]
        self._bm25 = BM25Plus(self._tokenized_corpus)

    @staticmethod
    def split_text(text: str, chunk_size: int = 320, overlap: int = 60) -> list[str]:
        """Recursive paragraph/sentence chunker preserving semantic clauses."""
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        chunks: list[str] = []
        buf = ""
        for para in paragraphs:
            if len(buf) + len(para) + 1 <= chunk_size:
                buf = f"{buf}\n{para}".strip()
            else:
                if buf:
                    chunks.append(buf)
                if len(para) <= chunk_size:
                    buf = para
                else:
                    start = 0
                    while start < len(para):
                        end = min(len(para), start + chunk_size)
                        chunks.append(para[start:end].strip())
                        if end >= len(para):
                            break
                        start = max(0, end - overlap)
                    buf = ""
        if buf:
            chunks.append(buf)
        return chunks or [text.strip()]

    def add_document(
        self, doc_id: str, title: str, content: str, department: str = "通用"
    ) -> list[IndexedChunk]:
        # Replace existing chunks for same doc_id (idempotent upsert)
        self._chunks = [c for c in self._chunks if c.doc_id != doc_id]
        pieces = self.split_text(content)
        added: list[IndexedChunk] = []
        for idx, piece in enumerate(pieces):
            chunk = IndexedChunk(
                chunk_id=f"{doc_id}#c{idx}",
                doc_id=doc_id,
                title=title,
                department=department,
                content=piece,
            )
            self._chunks.append(chunk)
            added.append(chunk)
        self._rebuild()
        self._save()
        return added

    def search(self, query: str, top_k: int = 8) -> list[dict[str, Any]]:
        if not self._bm25 or not self._chunks:
            return []
        q_tokens = tokenize_zh_en(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked = sorted(
            enumerate(scores), key=lambda pair: float(pair[1]), reverse=True
        )[:top_k]
        results: list[dict[str, Any]] = []
        for idx, sc in ranked:
            if sc <= 0:
                continue
            chunk = self._chunks[idx]
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "department": chunk.department,
                    "content": chunk.content,
                    "bm25_score": round(float(sc), 4),
                    "source": "bm25_sparse",
                }
            )
        return results

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)

    def all_chunks(self) -> list[IndexedChunk]:
        return list(self._chunks)


def rrf_fuse(
    ranked_lists: list[list[dict[str, Any]]],
    key_fn=lambda item: item["content"][:120],
    k: int = 60,
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Reciprocal Rank Fusion (RRF) combining BM25 sparse + LightRAG Graph/Vector lists."""
    fused_scores: dict[str, float] = {}
    best_items: dict[str, dict[str, Any]] = {}
    channels: dict[str, set[str]] = {}

    for rlist in ranked_lists:
        for rank, item in enumerate(rlist, start=1):
            key = key_fn(item)
            fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (k + rank)
            channels.setdefault(key, set()).add(item.get("source", "unknown"))
            if key not in best_items or len(item.get("content", "")) > len(
                best_items[key].get("content", "")
            ):
                best_items[key] = dict(item)

    ordered = sorted(fused_scores.items(), key=lambda pair: pair[1], reverse=True)[:top_n]
    out: list[dict[str, Any]] = []
    for key, score in ordered:
        entry = best_items[key]
        entry["rrf_score"] = round(score, 6)
        entry["channels"] = sorted(channels[key])
        out.append(entry)
    return out
