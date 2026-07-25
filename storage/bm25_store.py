import re
import jieba
from rank_bm25 import BM25Okapi

_STRUCT_PATTERN = re.compile(r"(问题|回答)：\s*")


def _tokenize(text: str) -> list[str]:
    clean = _STRUCT_PATTERN.sub("", text)
    return [w for w in jieba.cut(clean) if w.strip()]


class BM25Store:
    def __init__(self):
        self._docs: list[str] = []
        self._metas: list[dict] = []
        self._tokens: list[list[str]] = []
        self._index: BM25Okapi | None = None
        self._dirty = False

    def add(self, chunks: list[tuple[str, dict]]):
        docs = [c[0] for c in chunks]
        metas = [c[1] for c in chunks]
        self._docs.extend(docs)
        self._metas.extend(metas)
        self._tokens.extend([_tokenize(d) for d in docs])
        self._dirty = True

    def _ensure_index(self):
        if self._dirty and self._tokens:
            self._index = BM25Okapi(self._tokens)
            self._dirty = False

    def rebuild(self, documents: list[tuple[str, dict]]):
        self._docs = [d[0] for d in documents]
        self._metas = [d[1] for d in documents]
        self._tokens = [_tokenize(d) for d in self._docs]
        self._index = BM25Okapi(self._tokens) if self._tokens else None
        self._dirty = False

    def remove_by_source_id(self, source_id: int):
        keep_docs, keep_metas, keep_tokens = [], [], []
        for i, meta in enumerate(self._metas):
            if meta.get("source_id") != source_id:
                keep_docs.append(self._docs[i])
                keep_metas.append(self._metas[i])
                keep_tokens.append(self._tokens[i])
        self._docs = keep_docs
        self._metas = keep_metas
        self._tokens = keep_tokens
        self._dirty = True

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float, dict]]:
        self._ensure_index()
        if not self._index:
            return []
        tokens = _tokenize(query)
        scores = self._index.get_scores(tokens)
        indexed = list(enumerate(scores))
        indexed.sort(key=lambda x: x[1], reverse=True)
        top = indexed[:top_k]
        max_score = top[0][1] if top else 1.0
        return [(self._docs[i], s / max_score, self._metas[i]) for i, s in top if s > 0]
