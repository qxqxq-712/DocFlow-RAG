"""Enterprise GraphRAG Engine wrapping upstream HKUDS/LightRAG with Hybrid BM25+RRF+Rerank & Semantic Cache."""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc

from enterprise_ext.bm25_hybrid import BM25HybridIndex, rrf_fuse
from enterprise_ext.config import EnterpriseConfig
from enterprise_ext.doc_parser import DocumentMetadataStore
from enterprise_ext.providers import EnterpriseModelProviders
from enterprise_ext.semantic_cache import SemanticQueryCache

# Enterprise sample knowledge corpus seeded on demand
SEED_ENTERPRISE_DOCS: list[dict[str, str]] = [
    {
        "doc_id": "HR-2026-01",
        "title": "员工差旅报销管理办法（2026修订版）",
        "department": "人力资源与财务部",
        "content": (
            "制度编号：HR-2026-01。适用范围：全体正式员工及实习生因公出差。\n\n"
            "第一条 住宿标准：员工出差住宿报销上限为一线城市（北京、上海、广州、深圳）500元/晚，"
            "新一线及二线城市（如济南、青岛、杭州、南京）380元/晚，其他城市280元/晚。"
            "超标部分由员工个人承担，特殊旺季需经部门总监提前在OA审批。\n\n"
            "第二条 交通与补贴：高铁默认报销二等座，连续乘车超过6小时可申请一等座；"
            "市内交通及餐饮补贴按一线城市150元/天、其他城市100元/天包干发放。\n\n"
            "第三条 发票与时限：所有报销必须附增值税电子普通发票（抬头为公司全称及纳税人识别号），"
            "并在返岗后7个工作日内提交财务系统审批，逾期超过30天原则上不予报销。"
        ),
    },
    {
        "doc_id": "ENG-2026-08",
        "title": "AI 微服务上线与生产运维规范",
        "department": "基础架构与AI平台部",
        "content": (
            "制度编号：ENG-2026-08。适用范围：所有基于 FastAPI / ONNX / LLM 的在线推理微服务。\n\n"
            "第一条 可观测性：所有AI微服务必须暴露 /health 健康检查探针与 /metrics Prometheus 指标端点，"
            "核心推理接口 P95 延迟告警阈值：Embedding/分类服务为 50ms，RAG 问答首字延迟（TTFT）为 2500ms。\n\n"
            "第二条 安全与限流：对外 API 网关必须开启 Bearer Token 鉴权、滑动窗口限流及输入长度校验；"
            "涉及数据库查询的 Text-to-SQL Agent 必须在执行层部署 AST 只读安全沙箱，100% 拦截 DROP/DELETE/UPDATE。\n\n"
            "第三条 缓存与降级：高频知识库问答必须启用语义缓存（推荐相似度阈值 >= 0.94，TTL 3600秒），"
            "外部大模型超时超过 30 秒时应自动降级并记录完整 Trace 审计日志。"
        ),
    },
    {
        "doc_id": "SEC-2026-03",
        "title": "研发数据安全与大模型合规使用指南",
        "department": "信息安全部",
        "content": (
            "制度编号：SEC-2026-03。适用范围：研发、算法及数据分析团队。\n\n"
            "第一条 数据分级：客户手机号、身份证号、银行卡号及生产库密码属于L4级核心机密，"
            "严禁直接明文发送至公网大模型接口，必须先经过脱敏网关替换占位符。\n\n"
            "第二条 私有化部署：涉及内部财务报表与源码检索的向量化（Embedding）和精排（Rerank）任务，"
            "优先调用内网部署的 FastEmbed-Serving ONNX 推理服务，禁止将原始内部知识库全量上传第三方云向量库。"
        ),
    },
]


class LightRAGEnterpriseEngine:
    """Orchestrates upstream HKUDS/LightRAG alongside enterprise BM25+RRF+Rerank & Semantic Cache."""

    def __init__(self, config: EnterpriseConfig) -> None:
        self.config = config
        self.work_dir = Path(config.working_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.providers = EnterpriseModelProviders(config)
        self.bm25 = BM25HybridIndex(self.work_dir / "bm25_chunks.json")
        self.cache = SemanticQueryCache(
            db_path=self.work_dir / "semantic_cache.db",
            ttl_seconds=config.cache_ttl_seconds,
            similarity_threshold=config.cache_similarity_threshold,
        )
        self.doc_store = DocumentMetadataStore(self.work_dir / "documents_meta.db")
        self.rag: LightRAG | None = None
        self._ingest_lock = asyncio.Lock()
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    async def startup(self) -> None:
        """Initialize upstream HKUDS/LightRAG with DeepSeek LLM & FastEmbed ONNX embeddings."""
        providers = self.providers

        # Plain async functions (not bound methods) so LightRAG's dataclasses.asdict()
        # does not try to deepcopy httpx.AsyncClient / _thread.RLock inside `self.providers`.
        async def _embed_fn(texts: list[str]) -> np.ndarray:
            return await providers.embed(texts)

        async def _llm_fn(
            prompt: str,
            system_prompt: str | None = None,
            history_messages: list[dict[str, Any]] | None = None,
            keyword_extraction: bool = False,
            **kwargs: Any,
        ) -> str:
            return await providers.llm_complete(
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                keyword_extraction=keyword_extraction,
                **kwargs,
            )

        async def _rerank_fn(
            query: str, documents: list[str], top_n: int | None = None, **_: Any
        ) -> list[dict[str, Any]]:
            return await providers.rerank(query, documents, top_n=top_n)

        embedding_func = EmbeddingFunc(
            embedding_dim=self.config.embedding_dim,
            max_token_size=512,
            func=_embed_fn,
        )
        self.rag = LightRAG(
            working_dir=str(self.work_dir / "lightrag_storage"),
            llm_model_func=_llm_fn,
            embedding_func=embedding_func,
            rerank_model_func=_rerank_fn,
            chunk_token_size=400,
            chunk_overlap_token_size=60,
            entity_extract_max_gleaning=0,
        )
        await self.rag.initialize_storages()
        self._ready = True

    async def shutdown(self) -> None:
        if self.rag is not None:
            try:
                await self.rag.finalize_storages()
            except Exception:
                pass
        await self.providers.close()
        self._ready = False

    async def ingest_document(
        self,
        title: str,
        content: str,
        doc_id: str | None = None,
        department: str = "通用",
        source_type: str = "text",
        build_graph: bool = True,
    ) -> dict[str, Any]:
        """Ingest a document into both upstream LightRAG (KG + Vector) and BM25 sparse index."""
        t0 = time.perf_counter()
        resolved_id = (doc_id or f"DOC-{uuid.uuid4().hex[:8].upper()}").strip()
        enriched_text = f"【文档编号：{resolved_id}】【标题：{title}】【部门：{department}】\n{content.strip()}"

        async with self._ingest_lock:
            chunks = self.bm25.add_document(
                doc_id=resolved_id, title=title, content=content.strip(), department=department
            )
            graph_indexed = False
            if build_graph and self.rag is not None:
                await self.rag.ainsert(
                    enriched_text,
                    ids=resolved_id,
                    file_paths=f"{department}/{resolved_id}_{title}",
                )
                graph_indexed = True

            self.doc_store.upsert(
                doc_id=resolved_id,
                title=title,
                department=department,
                char_count=len(content),
                chunk_count=len(chunks),
                source_type=source_type,
            )
            # Invalidate stale cache on knowledge update
            self.cache.clear()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "doc_id": resolved_id,
            "title": title,
            "department": department,
            "chunk_count": len(chunks),
            "graph_indexed": graph_indexed,
            "elapsed_ms": elapsed_ms,
        }

    async def seed_demo_documents(self, build_graph: bool = True) -> list[dict[str, Any]]:
        results = []
        for doc in SEED_ENTERPRISE_DOCS:
            res = await self.ingest_document(
                doc_id=doc["doc_id"],
                title=doc["title"],
                department=doc["department"],
                content=doc["content"],
                source_type="seed",
                build_graph=build_graph,
            )
            results.append(res)
        return results

    async def _dense_chunk_search(self, query_vec: np.ndarray, top_k: int = 8) -> list[dict[str, Any]]:
        chunks = self.bm25.all_chunks()
        if not chunks:
            return []
        texts = [f"{c.doc_id} {c.title}: {c.content}" for c in chunks]
        mat = await self.providers.embed(texts)
        sims = (mat @ query_vec).tolist()
        ranked = sorted(enumerate(sims), key=lambda x: float(x[1]), reverse=True)[:top_k]
        return [
            {
                "chunk_id": chunks[idx].chunk_id,
                "doc_id": chunks[idx].doc_id,
                "title": chunks[idx].title,
                "department": chunks[idx].department,
                "content": chunks[idx].content,
                "dense_score": round(float(sc), 4),
                "source": "dense_onnx",
            }
            for idx, sc in ranked
        ]

    async def query(
        self,
        question: str,
        mode: str = "enterprise_hybrid",
        top_k: int = 5,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Execute enterprise GraphRAG + BM25 RRF + ONNX Rerank + Semantic Cache query."""
        t0 = time.perf_counter()
        q_vecs = await self.providers.embed([question])
        q_vec = q_vecs[0]

        if use_cache:
            cached, hit_type, sim_score = self.cache.lookup(question, mode, q_vec)
            if cached is not None:
                cached_copy = dict(cached)
                cached_copy["cache_hit"] = True
                cached_copy["cache_hit_type"] = hit_type
                cached_copy["cache_similarity"] = sim_score
                cached_copy["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
                return cached_copy

        t_ret0 = time.perf_counter()
        graph_entities: list[dict[str, Any]] = []
        graph_relations: list[dict[str, Any]] = []
        lightrag_chunks: list[dict[str, Any]] = []

        # 1. Upstream LightRAG dual-level Graph + Vector retrieval
        if self.rag is not None:
            lr_mode = "mix" if mode == "enterprise_hybrid" else mode
            if lr_mode not in {"local", "global", "hybrid", "naive", "mix"}:
                lr_mode = "mix"
            try:
                raw_data = await self.rag.aquery_data(
                    question,
                    param=QueryParam(mode=lr_mode, top_k=max(top_k * 2, 8), chunk_top_k=max(top_k, 6)),
                )
                data_block = raw_data.get("data", raw_data) if isinstance(raw_data, dict) else {}
                for ent in (data_block.get("entities") or [])[:8]:
                    graph_entities.append(
                        {
                            "name": ent.get("entity_name") or ent.get("name", ""),
                            "type": ent.get("entity_type") or ent.get("type", ""),
                            "description": (ent.get("description") or "")[:140],
                        }
                    )
                for rel in (data_block.get("relationships") or [])[:6]:
                    graph_relations.append(
                        {
                            "src": rel.get("src_id", ""),
                            "tgt": rel.get("tgt_id", ""),
                            "description": (rel.get("description") or "")[:140],
                        }
                    )
                for idx, ch in enumerate((data_block.get("chunks") or [])[:8]):
                    text_c = ch.get("content", "").strip()
                    if text_c:
                        lightrag_chunks.append(
                            {
                                "chunk_id": ch.get("chunk_id") or f"lr#{idx}",
                                "doc_id": ch.get("file_path") or "LightRAG-KG",
                                "title": ch.get("file_path") or "知识图谱召回片段",
                                "department": "LightRAG",
                                "content": text_c,
                                "source": "lightrag_graph",
                            }
                        )
            except Exception:
                pass

        # 2. Companion BM25 Sparse + ONNX Dense Retrieval + RRF Fusion
        bm25_hits = self.bm25.search(question, top_k=max(top_k * 2, 8))
        dense_hits = await self._dense_chunk_search(q_vec, top_k=max(top_k * 2, 8))
        fused = rrf_fuse(
            [bm25_hits, dense_hits, lightrag_chunks],
            key_fn=lambda x: x["content"][:80].strip(),
            top_n=max(top_k * 2, 8),
        )

        # 3. ONNX Rerank via FastEmbed-Serving
        reranked_citations: list[dict[str, Any]] = []
        if fused:
            rr_results = await self.providers.rerank(
                question, [c["content"] for c in fused], top_n=top_k
            )
            for rr in rr_results:
                base = dict(fused[rr["index"]])
                base["rerank_score"] = round(float(rr["relevance_score"]), 4)
                reranked_citations.append(base)

        retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

        # 4. Citation-constrained LLM Generation (DeepSeek)
        t_gen0 = time.perf_counter()
        if not reranked_citations and not graph_entities:
            answer = "知识库中暂未检索到与该问题直接相关的文档，请先上传或导入企业制度文档后再提问。"
        else:
            ctx_lines: list[str] = []
            for i, cite in enumerate(reranked_citations, start=1):
                ctx_lines.append(
                    f"[来源{i} | 编号:{cite.get('doc_id')} | 标题:{cite.get('title')} | 相关度:{cite.get('rerank_score')}]\n"
                    f"{cite['content']}"
                )
            if graph_entities:
                ent_text = "\n".join(
                    f"- {e['name']} ({e['type']}): {e['description']}" for e in graph_entities[:5]
                )
                ctx_lines.append(f"[知识图谱关键实体]\n{ent_text}")

            system_prompt = (
                "你是企业级 GraphRAG 知识库智能助手。请严格依据提供的【参考来源】和【知识图谱关键实体】用简洁专业的中文作答：\n"
                "1. 必须在关键结论后用 `[制度编号]`（如 `[HR-2026-01]`）标明引用出处；\n"
                "2. 严禁编造参考来源中不存在的数字、金额或制度条款；\n"
                "3. 若参考资料不足以回答，请明确说明缺失的信息。"
            )
            user_prompt = (
                f"用户问题：{question}\n\n"
                f"以下是经过 LightRAG 图谱检索 + BM25 稀疏召回 + ONNX 语义重排后的参考上下文：\n\n"
                + "\n\n".join(ctx_lines)
                + "\n\n请给出结构清晰、附带引用编号的准确回答："
            )
            answer = await self.providers.llm_complete(user_prompt, system_prompt=system_prompt)
        generation_ms = round((time.perf_counter() - t_gen0) * 1000.0, 2)

        result = {
            "question": question,
            "mode": mode,
            "answer": answer,
            "citations": reranked_citations,
            "graph_entities": graph_entities,
            "graph_relations": graph_relations,
            "cache_hit": False,
            "cache_hit_type": "miss",
            "cache_similarity": 0.0,
            "timing_ms": {
                "retrieval_and_rerank": retrieval_ms,
                "llm_generation": generation_ms,
                "total": round((time.perf_counter() - t0) * 1000.0, 2),
            },
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "embedding_backend": self.providers.embedding_backend,
            "llm_model": self.config.llm_model,
        }

        if use_cache and reranked_citations:
            self.cache.store(question, mode, q_vec, result)

        return result

    async def get_graph_summary(self, limit: int = 40) -> dict[str, Any]:
        """Inspect real NetworkX knowledge graph built by upstream LightRAG."""
        if self.rag is None:
            return {"nodes": [], "edges": [], "node_count": 0, "edge_count": 0}
        try:
            g = self.rag.chunk_entity_relation_graph._graph  # type: ignore[attr-defined]
            if g is None:
                return {"nodes": [], "edges": [], "node_count": 0, "edge_count": 0}
            nodes = []
            for n, attrs in list(g.nodes(data=True))[:limit]:
                nodes.append(
                    {
                        "id": str(n),
                        "type": str(attrs.get("entity_type", "ENTITY")),
                        "description": str(attrs.get("description", ""))[:120],
                    }
                )
            edges = []
            for u, v, attrs in list(g.edges(data=True))[:limit]:
                edges.append(
                    {
                        "source": str(u),
                        "target": str(v),
                        "weight": float(attrs.get("weight", 1.0)),
                        "description": str(attrs.get("description", ""))[:120],
                    }
                )
            return {
                "node_count": g.number_of_nodes(),
                "edge_count": g.number_of_edges(),
                "nodes": nodes,
                "edges": edges,
            }
        except Exception as exc:
            return {"nodes": [], "edges": [], "node_count": 0, "edge_count": 0, "detail": str(exc)}
