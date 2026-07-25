import uuid
import chromadb
from chromadb.api.types import EmbeddingFunction
from embedding import embed


class _CustomEmbedding(EmbeddingFunction):
    def __call__(self, texts: list[str]) -> list[list[float]]:
        return embed(texts).tolist()


class VecStore:
    def __init__(self, db_dir: str = "./vec_db"):
        self._client = chromadb.PersistentClient(path=db_dir)
        self._collection = self._client.get_or_create_collection(
            name="rag_docs",
            embedding_function=_CustomEmbedding(),
            metadata={"embedding_model": "BAAI/bge-base-zh-v1.5"},
        )
        self._dir = db_dir

    def add(self, chunks: list[tuple[str, dict]]):
        """Add chunks with metadata. Each chunk is (text, meta_dict)."""
        if not chunks:
            return
        ids = [uuid.uuid4().hex for _ in chunks]
        documents = [c[0] for c in chunks]
        metadatas = [c[1] for c in chunks]
        self._collection.add(documents=documents, metadatas=metadatas, ids=ids)

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float, dict]]:
        """Return (text, similarity, metadata). Uses cosine distance internally,
        converts to similarity = max(0, 1 - distance)."""
        results = self._collection.query(query_texts=[query], n_results=top_k)
        docs = results["documents"][0]
        distances = results["distances"][0]
        metas = results["metadatas"][0] if results["metadatas"] else [{}] * len(docs)
        return [(doc, max(0.0, 1.0 - dist), meta) for doc, dist, meta in zip(docs, distances, metas)]

    @property
    def documents(self) -> list[tuple[str, dict]]:
        """All documents with their metadata."""
        data = self._collection.get()
        docs = data["documents"] or []
        metas = data["metadatas"] or [{}] * len(docs)
        return list(zip(docs, metas))

    @property
    def chunks(self) -> list[str]:
        """Backward-compat: document texts only."""
        return self._collection.get()["documents"] or []

    def find_ids_by_source(self, source_id: int) -> list[str]:
        """Find all chunk IDs for a given source_id, for incremental delete."""
        result = self._collection.get(where={"source_id": source_id})
        return result["ids"] if result["ids"] else []

    def delete_by_ids(self, ids: list[str]):
        if ids:
            self._collection.delete(ids=ids)

    def clear(self):
        ids = self._collection.get()["ids"]
        if ids:
            self._collection.delete(ids=ids)

    def save(self, dir_path: str):
        self._dir = dir_path

    @classmethod
    def from_local(cls, dir_path: str) -> "VecStore":
        return cls(db_dir=dir_path)
