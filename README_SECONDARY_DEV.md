# LightRAG-Enterprise（基于 `HKUDS/LightRAG` 二次开发）

> **开源底座说明**：本项目基于香港大学数据智能实验室（HKUDS）高星开源项目 [`HKUDS/LightRAG`](https://github.com/HKUDS/LightRAG)（MIT License）进行深度企业级二次开发。完整保留上游知识图谱检索核心库、WebUI 与原始 `LICENSE`，新增 `enterprise_ext/` 企业级扩展层解决中文精确制度编号检索、语义缓存降本提速、私有化 ONNX 向量/重排联动与强制引用溯源问题。

## 核心二次开发亮点（相比上游原版 LightRAG）

1. **三路混合检索 + RRF 融合 + ONNX 精排（`enterprise_ext/bm25_hybrid.py` & `engine.py`）**
   - 保留上游 `LightRAG` 的 NetworkX 知识图谱实体/关系双层检索（`aquery_data`）。
   - 针对中文制度编号（如 `HR-2026-01`、`ENG-2026-08`）与专有名词，二开集成 **Jieba 搜索引擎分词 + BM25Okapi 稀疏召回 + RRF 倒数排名融合**，并联动项目三 `FastEmbed-Serving` 执行真实 ONNX 重排。
2. **SQLite WAL 持久化语义缓存层（`enterprise_ext/semantic_cache.py`）**
   - 在检索生成前置入向量余弦相似度语义缓存（支持 TTL 自动过期，默认阈值 `0.94`），不仅支持精确问题缓存命中，还能对**同义改写提问**直接语义命中，将延迟从秒级 LLM 生成降至毫秒级并节省 API Token 消耗。
3. **DeepSeek + 私有化 ONNX 推理网关无缝适配（`enterprise_ext/providers.py`）**
   - 支持直接调用真实 `DeepSeek`（或任意 OpenAI 兼容模型）进行知识图谱实体抽取与引用溯源生成；向量化与精排默认直连本地 `FastEmbed-Serving` ONNX 微服务，断开时自动平滑回退本地进程内 ONNX 推理。
4. **企业级多格式上传控制台与自动化评测基准（`server.py` / `eval_benchmark.py`）**
   - 支持 PDF / DOCX / Markdown / TXT 上传与 SQLite 元数据管理，提供实时图谱实体浏览、引用高亮与一键运行 `Dense-Only` vs `Hybrid+Rerank` 对比评测。

## 快速启动

```bash
# 确保环境变量配置了 DEEPSEEK_API_KEY（或 LLM_API_KEY）
# 在项目根目录运行（默认监听 http://127.0.0.1:8010）
python -m enterprise_ext.server

# 运行二开模块单元测试
pytest tests/test_enterprise_ext.py -v

# 运行真实检索对比评测
python -m enterprise_ext.eval_benchmark
```
