"""FastAPI Server for LightRAG-Enterprise secondary development."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
import json
import time
from collections import defaultdict, deque

from enterprise_ext import __version__
from enterprise_ext.config import EnterpriseConfig, get_config
from enterprise_ext.doc_parser import extract_text_from_bytes
from enterprise_ext.engine import LightRAGEnterpriseEngine
from enterprise_ext.eval_benchmark import run_retrieval_evaluation

STATIC_DIR = Path(__file__).resolve().parent / "static"


class IngestRequest(BaseModel):
    doc_id: str | None = Field(default=None, description="Optional document ID e.g. HR-2026-01")
    title: str = Field(..., min_length=1)
    department: str = Field(default="通用")
    content: str = Field(..., min_length=5)
    build_graph: bool = Field(default=True, description="Extract KG entities/relations via LightRAG")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    mode: str = Field(
        default="enterprise_hybrid",
        description="enterprise_hybrid | mix | hybrid | local | global | naive",
    )
    top_k: int = Field(default=4, ge=1, le=12)
    use_cache: bool = Field(default=True)


def create_app(config: EnterpriseConfig | None = None) -> FastAPI:
    cfg = config or get_config()
    engine = LightRAGEnterpriseEngine(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await engine.startup()
        try:
            yield
        finally:
            await engine.shutdown()

    app = FastAPI(
        title="LightRAG-Enterprise | 企业级 GraphRAG 混合知识库系统",
        description=(
            "基于 GitHub 开源项目 HKUDS/LightRAG (MIT) 深度二次开发："
            "融合 LightRAG 知识图谱双层检索 + Jieba BM25 稀疏召回 + RRF 融合 + "
            "FastEmbed-Serving ONNX 重排 + SQLite 语义缓存 + DeepSeek 溯源生成。"
        ),
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> HTMLResponse:
        html_file = STATIC_DIR / "index.html"
        if html_file.exists():
            return HTMLResponse(html_file.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>LightRAG-Enterprise</h1><a href='/docs'>Swagger Docs</a>")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        graph = await engine.get_graph_summary(limit=5)
        return {
            "status": "ok" if engine.is_ready else "starting",
            "upstream": "HKUDS/LightRAG (MIT)",
            "llm_model": cfg.llm_model,
            "embedding_backend": engine.providers.embedding_backend,
            "documents_count": len(engine.doc_store.list_all()),
            "bm25_chunks": engine.bm25.total_chunks,
            "graph_nodes": graph["node_count"],
            "graph_edges": graph["edge_count"],
        }

    @app.get("/api/v1/documents")
    async def list_documents() -> dict[str, Any]:
        docs = engine.doc_store.list_all()
        return {"total": len(docs), "bm25_chunks": engine.bm25.total_chunks, "documents": docs}

    @app.post("/api/v1/documents")
    async def ingest_document(req: IngestRequest) -> dict[str, Any]:
        return await engine.ingest_document(
            doc_id=req.doc_id,
            title=req.title,
            department=req.department,
            content=req.content,
            build_graph=req.build_graph,
        )

    @app.post("/api/v1/documents/upload")
    async def upload_document(
        file: UploadFile = File(...),
        department: str = Form(default="企业文档"),
        doc_id: str | None = Form(default=None),
        build_graph: bool = Form(default=True),
    ) -> dict[str, Any]:
        raw = await file.read()
        text = extract_text_from_bytes(file.filename or "upload.txt", raw)
        if not text:
            raise HTTPException(status_code=400, detail="未能从上传文件中提取到有效文本内容")
        return await engine.ingest_document(
            doc_id=doc_id,
            title=file.filename or "未命名文档",
            department=department,
            content=text,
            source_type=Path(file.filename or "txt").suffix.lstrip(".") or "file",
            build_graph=build_graph,
        )

    @app.post("/api/v1/documents/seed")
    async def seed_documents(build_graph: bool = True) -> dict[str, Any]:
        ingested = await engine.seed_demo_documents(build_graph=build_graph)
        return {"seeded": len(ingested), "items": ingested}

    @app.post("/api/v1/chat")
    async def chat(req: ChatRequest) -> dict[str, Any]:
        return await engine.query(
            question=req.question,
            mode=req.mode,
            top_k=req.top_k,
            use_cache=req.use_cache,
        )

    @app.post("/api/v1/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        """SSE streaming endpoint emitting retrieval metadata followed by answer chunks."""

        async def _event_gen():
            res = await engine.query(
                question=req.question,
                mode=req.mode,
                top_k=req.top_k,
                use_cache=req.use_cache,
            )
            meta = {
                "type": "metadata",
                "cache_hit": res["cache_hit"],
                "cache_hit_type": res["cache_hit_type"],
                "citations": res.get("citations", []),
                "graph_entities": res.get("graph_entities", []),
                "latency_ms": res["latency_ms"],
            }
            yield f"data: {json.dumps(meta, ensure_ascii=False)}\n\n"
            answer = res.get("answer", "")
            step = 24
            for i in range(0, len(answer), step):
                chunk = {"type": "delta", "content": answer[i : i + step]}
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done'}, ensure_ascii=False)}\n\n"

        return StreamingResponse(_event_gen(), media_type="text/event-stream")

    @app.get("/api/v1/graph/stats")
    async def graph_stats(limit: int = 30) -> dict[str, Any]:
        return await engine.get_graph_summary(limit=limit)

    @app.get("/api/v1/cache/stats")
    async def cache_stats() -> dict[str, Any]:
        return engine.cache.stats()

    @app.delete("/api/v1/cache")
    async def clear_cache() -> dict[str, Any]:
        removed = engine.cache.clear()
        return {"cleared": removed}

    @app.post("/api/v1/eval/run")
    async def run_eval() -> dict[str, Any]:
        return await run_retrieval_evaluation(engine)

    app.state.engine = engine
    return app


app = create_app()


def main() -> None:
    cfg = get_config()
    uvicorn.run("enterprise_ext.server:app", host=cfg.host, port=cfg.port, reload=False)


if __name__ == "__main__":
    main()
