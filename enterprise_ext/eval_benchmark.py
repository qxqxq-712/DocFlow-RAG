"""Real retrieval benchmark comparing Dense-Only vs Hybrid (BM25 + Dense + RRF + ONNX Rerank)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from enterprise_ext.bm25_hybrid import rrf_fuse

EVAL_CASES: list[dict[str, str]] = [
    {"query": "HR-2026-01 规定一线城市出差住宿报销上限是多少元？", "expected_doc_id": "HR-2026-01"},
    {"query": "出差返岗后需要在几个工作日内提交财务报销审批？需要什么发票？", "expected_doc_id": "HR-2026-01"},
    {"query": "济南和青岛属于什么城市标准，住宿费每天上限多少？", "expected_doc_id": "HR-2026-01"},
    {"query": "连续坐高铁超过6小时可以申请什么席位？", "expected_doc_id": "HR-2026-01"},
    {"query": "ENG-2026-08 要求 Embedding 推理服务 P95 延迟告警阈值是多少毫秒？", "expected_doc_id": "ENG-2026-08"},
    {"query": "Text-to-SQL Agent 执行层必须部署什么安全机制来拦截 DROP DELETE？", "expected_doc_id": "ENG-2026-08"},
    {"query": "高频知识库问答语义缓存推荐的相似度阈值和 TTL 是多少？", "expected_doc_id": "ENG-2026-08"},
    {"query": "所有 AI 微服务必须暴露哪两个可观测性探针端点？", "expected_doc_id": "ENG-2026-08"},
    {"query": "SEC-2026-03 规定哪些客户字段属于 L4 级核心机密严禁明文外发？", "expected_doc_id": "SEC-2026-03"},
    {"query": "内部财务报表向量化和精排优先调用什么私有化推理服务？", "expected_doc_id": "SEC-2026-03"},
]


async def run_retrieval_evaluation(engine: Any) -> dict[str, Any]:
    """Evaluate Dense-Only vs Hybrid (BM25 + Dense + RRF + ONNX Rerank) on real indexed chunks."""
    if engine.bm25.total_chunks == 0:
        await engine.seed_demo_documents(build_graph=False)

    dense_top1 = 0
    dense_mrr = 0.0
    hybrid_top1 = 0
    hybrid_mrr = 0.0
    details: list[dict[str, Any]] = []

    for case in EVAL_CASES:
        q = case["query"]
        expected = case["expected_doc_id"]
        q_vec = (await engine.providers.embed([q]))[0]

        dense_hits = await engine._dense_chunk_search(q_vec, top_k=5)
        bm25_hits = engine.bm25.search(q, top_k=5)
        fused = rrf_fuse([bm25_hits, dense_hits], key_fn=lambda x: x["chunk_id"], top_n=5)
        rr_order = await engine.providers.rerank(q, [c["content"] for c in fused], top_n=5)
        hybrid_hits = [fused[r["index"]] for r in rr_order]

        d_ids = [h["doc_id"] for h in dense_hits]
        h_ids = [h["doc_id"] for h in hybrid_hits]

        d_rank = (d_ids.index(expected) + 1) if expected in d_ids else 0
        h_rank = (h_ids.index(expected) + 1) if expected in h_ids else 0

        if d_rank == 1:
            dense_top1 += 1
        if d_rank > 0:
            dense_mrr += 1.0 / d_rank
        if h_rank == 1:
            hybrid_top1 += 1
        if h_rank > 0:
            hybrid_mrr += 1.0 / h_rank

        details.append(
            {
                "query": q,
                "expected": expected,
                "dense_rank": d_rank,
                "hybrid_rank": h_rank,
            }
        )

    n = len(EVAL_CASES)
    return {
        "total_queries": n,
        "dense_only": {
            "hit_at_1": round(dense_top1 / n, 4),
            "mrr": round(dense_mrr / n, 4),
        },
        "hybrid_bm25_rrf_rerank": {
            "hit_at_1": round(hybrid_top1 / n, 4),
            "mrr": round(hybrid_mrr / n, 4),
        },
        "details": details,
    }


async def _cli() -> None:
    from enterprise_ext.config import get_config
    from enterprise_ext.engine import LightRAGEnterpriseEngine

    engine = LightRAGEnterpriseEngine(get_config())
    await engine.startup()
    try:
        res = await run_retrieval_evaluation(engine)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        await engine.shutdown()


if __name__ == "__main__":
    asyncio.run(_cli())
