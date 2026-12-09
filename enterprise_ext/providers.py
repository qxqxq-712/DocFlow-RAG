"""LLM (DeepSeek/OpenAI) & ONNX Embedding/Rerank provider adapters for LightRAG-Enterprise."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from openai import AsyncOpenAI

from enterprise_ext.config import EnterpriseConfig

# Allow in-process fallback to our sibling FastEmbed-Serving repo if HTTP gateway is offline
_SIBLING_FASTEMBED = Path(__file__).resolve().parent.parent.parent / "FastEmbed-Serving"
if _SIBLING_FASTEMBED.exists() and str(_SIBLING_FASTEMBED) not in sys.path:
    sys.path.insert(0, str(_SIBLING_FASTEMBED))


class EnterpriseModelProviders:
    """Connects LightRAG to DeepSeek LLM and FastEmbed-Serving ONNX gateway (with local fallback)."""

    def __init__(self, config: EnterpriseConfig) -> None:
        self.config = config
        self._openai_client = AsyncOpenAI(
            api_key=config.llm_api_key or "missing-key",
            base_url=config.llm_base_url,
            timeout=60.0,
        )
        self._http = httpx.AsyncClient(timeout=30.0)
        self._local_embedder: Any = None
        self._embedding_backend = "fastembed-http"

    @property
    def embedding_backend(self) -> str:
        return self._embedding_backend

    async def close(self) -> None:
        await self._http.aclose()
        await self._openai_client.close()

    def _ensure_local_embedder(self) -> Any:
        if self._local_embedder is None:
            from fastembed import TextEmbedding

            cache_dir = _SIBLING_FASTEMBED / ".model_cache"
            self._local_embedder = TextEmbedding(
                model_name=self.config.embedding_model,
                cache_dir=str(cache_dir) if cache_dir.exists() else None,
            )
        return self._local_embedder

    async def embed(self, texts: list[str]) -> np.ndarray:
        """Compute L2-normalized 512-dim ONNX embeddings via FastEmbed-Serving or local fallback."""
        if not texts:
            return np.zeros((0, self.config.embedding_dim), dtype=np.float32)

        try:
            resp = await self._http.post(
                f"{self.config.fastembed_url.rstrip('/')}/v1/embeddings",
                json={"input": texts, "model": self.config.embedding_model, "use_cache": True},
            )
            if resp.status_code == 200:
                payload = resp.json()
                vecs = [item["embedding"] for item in payload["data"]]
                self._embedding_backend = f"fastembed-serving ({self.config.fastembed_url})"
                return np.asarray(vecs, dtype=np.float32)
        except Exception:
            pass

        # Fallback: direct local ONNX inference via qdrant/fastembed
        self._embedding_backend = "fastembed-local-onnx"
        loop = asyncio.get_running_loop()

        def _run_local() -> np.ndarray:
            emb = self._ensure_local_embedder()
            return np.vstack(list(emb.embed(texts))).astype(np.float32)

        return await loop.run_in_executor(None, _run_local)

    async def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[dict[str, Any]]:
        """Rerank candidate passages via FastEmbed-Serving /v1/rerank or local cosine fallback."""
        if not documents:
            return []
        try:
            resp = await self._http.post(
                f"{self.config.fastembed_url.rstrip('/')}/v1/rerank",
                json={
                    "query": query,
                    "documents": documents,
                    "top_n": top_n or len(documents),
                    "strategy": "hybrid",
                },
            )
            if resp.status_code == 200:
                data = resp.json()
                return [
                    {"index": r["index"], "relevance_score": float(r["relevance_score"])}
                    for r in data["results"]
                ]
        except Exception:
            pass

        # Local ONNX bi-encoder fallback
        vecs = await self.embed([query, *documents])
        q_vec = vecs[0]
        d_mat = vecs[1:]
        scores = ((d_mat @ q_vec) + 1.0) / 2.0
        ranked = sorted(
            [{"index": i, "relevance_score": float(scores[i])} for i in range(len(documents))],
            key=lambda x: x["relevance_score"],
            reverse=True,
        )
        return ranked[:top_n] if top_n else ranked

    async def llm_complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, Any]] | None = None,
        keyword_extraction: bool = False,
        **kwargs: Any,
    ) -> str:
        """LightRAG-compatible async LLM completion backed by DeepSeek/OpenAI."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history_messages:
            for msg in history_messages:
                if "role" in msg and "content" in msg:
                    messages.append({"role": str(msg["role"]), "content": str(msg["content"])})
        messages.append({"role": "user", "content": prompt})

        temperature = float(kwargs.get("temperature", 0.1 if keyword_extraction else 0.2))
        max_tokens = int(kwargs.get("max_tokens", 1200))

        completion = await self._openai_client.chat.completions.create(
            model=self.config.llm_model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (completion.choices[0].message.content or "").strip()
