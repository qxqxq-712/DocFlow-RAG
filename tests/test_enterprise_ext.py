"""Tests for LightRAG-Enterprise secondary development modules (BM25+RRF, Semantic Cache, Parser)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from enterprise_ext.bm25_hybrid import BM25HybridIndex, rrf_fuse, tokenize_zh_en
from enterprise_ext.doc_parser import DocumentMetadataStore, extract_text_from_bytes
from enterprise_ext.semantic_cache import SemanticQueryCache

pytestmark = pytest.mark.offline


def test_zh_en_tokenizer_preserves_policy_codes() -> None:
    tokens = tokenize_zh_en("HR-2026-01 规定一线城市住宿上限500元")
    assert "hr-2026-01" in tokens
    assert "500" in tokens


def test_bm25_and_rrf_fusion(tmp_path: Path) -> None:
    idx = BM25HybridIndex(tmp_path / "bm25.json")
    idx.add_document("HR-2026-01", "差旅制度", "一线城市出差住宿报销上限500元/晚，需增值税电子普通发票。", "财务部")
    idx.add_document("ENG-2026-08", "微服务规范", "所有微服务必须暴露 /health 探针与 Prometheus /metrics 指标。", "架构部")

    hits = idx.search("HR-2026-01 一线城市住宿报销", top_k=2)
    assert len(hits) >= 1
    assert hits[0]["doc_id"] == "HR-2026-01"

    fused = rrf_fuse([hits, hits], key_fn=lambda x: x["chunk_id"], top_n=2)
    assert fused[0]["doc_id"] == "HR-2026-01"
    assert fused[0]["rrf_score"] > 0


def test_semantic_query_cache_exact_and_semantic_hit(tmp_path: Path) -> None:
    cache = SemanticQueryCache(tmp_path / "cache.db", ttl_seconds=600, similarity_threshold=0.95)
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v_near = np.array([0.99, 0.1, 0.0], dtype=np.float32)
    v_far = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    resp = {"answer": "500元/晚"}
    cache.store("一线城市住宿上限多少？", "enterprise_hybrid", v1, resp)

    hit_exact, kind, sim = cache.lookup("一线城市住宿上限多少？", "enterprise_hybrid", v1)
    assert hit_exact == resp and kind == "exact" and sim == 1.0

    hit_sem, kind2, sim2 = cache.lookup("北京出差住酒店最多报多少？", "enterprise_hybrid", v_near)
    assert hit_sem == resp and kind2 == "semantic" and sim2 >= 0.95

    miss, kind3, _ = cache.lookup("微服务监控规范是什么？", "enterprise_hybrid", v_far)
    assert miss is None and kind3 == "miss"


def test_doc_parser_and_metadata_store(tmp_path: Path) -> None:
    text = extract_text_from_bytes("policy.md", "测试制度内容".encode("utf-8"))
    assert text == "测试制度内容"
    store = DocumentMetadataStore(tmp_path / "docs.db")
    store.upsert("DOC-1", "测试文档", "技术部", 100, 2)
    rows = store.list_all()
    assert len(rows) == 1 and rows[0]["doc_id"] == "DOC-1"
