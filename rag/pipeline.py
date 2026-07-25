import asyncio

import jieba

from storage import VecStore
from storage.bm25_store import BM25Store
from chunking import chunk_text
from embedding import rerank
from config import RRF_VEC_WEIGHT, RRF_BM25_WEIGHT

_RECALL_K = 10
_FINAL_K = 3
_MIN_RRF_SCORE = 0.003  # Drop candidates only appearing at very bottom of a single list
_META_BONUS = 0.15  # Max bonus added when query shares words with source_query


def _query_match_bonus(query: str, source_query: str) -> float:
    """Jieba word overlap between query and source question, normalized to [0, 1]."""
    if not query or not source_query:
        return 0.0
    q_words = set(jieba.lcut(query))
    s_words = set(jieba.lcut(source_query))
    if not q_words or not s_words:
        return 0.0
    return len(q_words & s_words) / len(q_words)


def _rrf_fusion(results_a: list[tuple[str, float, dict]],
                results_b: list[tuple[str, float, dict]],
                query: str = "",
                k: int = 60, pool_size: int = _RECALL_K) -> list[tuple[str, dict]]:
    """Merge two ranked lists into a deduplicated candidate pool with configurable weights."""
    scores: dict[str, float] = {}
    metas: dict[str, dict] = {}
    for rank, (doc, _, meta) in enumerate(results_a):
        scores[doc] = scores.get(doc, 0) + RRF_VEC_WEIGHT / (k + rank + 1)
        metas[doc] = meta
    for rank, (doc, _, meta) in enumerate(results_b):
        scores[doc] = scores.get(doc, 0) + RRF_BM25_WEIGHT / (k + rank + 1)
        if doc not in metas:
            metas[doc] = meta
    if query:
        for doc in scores:
            src = metas.get(doc, {}).get("source_query", "")
            scores[doc] += _query_match_bonus(query, src) * _META_BONUS
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(doc, metas[doc]) for doc, s in ranked[:pool_size] if s >= _MIN_RRF_SCORE]


class RAG:
    def __init__(self):
        self.store = VecStore()
        self.bm25 = BM25Store()

    def ingest(self, text: str, source_id: int = 0, source_query: str = ""):
        # Split Q&A pair: chunk only the answer, store question as metadata
        body = text
        if text.startswith("问题："):
            parts = text.split("\n回答：", 1)
            if len(parts) == 2:
                if not source_query:
                    source_query = parts[0][3:].strip()
                body = parts[1].strip()
        chunks = chunk_text(body)
        meta = {"source_id": source_id, "source_query": source_query}
        chunked = [(c, meta) for c in chunks]
        self.store.add(chunked)
        self.bm25.add(chunked)

    async def ask(self, query: str) -> tuple[list[tuple[str, float, dict]], float]:
        vec_results, bm25_results = await asyncio.gather(
            asyncio.to_thread(self.store.search, query, top_k=_RECALL_K),
            asyncio.to_thread(self.bm25.search, query, top_k=_RECALL_K),
        )
        best_vec_score = max((s for _, s, _ in vec_results), default=0)

        pool = _rrf_fusion(vec_results, bm25_results, query=query)
        if not pool:
            return [], best_vec_score

        texts = [doc for doc, _ in pool]
        ranked = await asyncio.to_thread(rerank, query, texts)

        meta_map = {doc: meta for doc, meta in pool}
        if ranked:
            final = [(text, score, meta_map.get(text, {})) for text, score in ranked[:_FINAL_K]]
        else:
            # 无 reranker 时直接使用 RRF 融合结果
            final = [(doc, 0.0, meta_map.get(doc, {})) for doc, _ in pool[:_FINAL_K]]
        return final, best_vec_score
