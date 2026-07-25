from sentence_transformers import CrossEncoder
from config import RERANK_MODEL_NAME, RERANK_BATCH_SIZE

_model = CrossEncoder(RERANK_MODEL_NAME, local_files_only=True)


def rerank(query: str, documents: list[str]) -> list[tuple[str, float]]:
    """Cross-Encoder re-ranking: re-score documents against query, return sorted by score descending."""
    if not documents:
        return []
    pairs = [(query, doc) for doc in documents]
    scores = _model.predict(pairs, batch_size=RERANK_BATCH_SIZE, show_progress_bar=False).tolist()
    if not isinstance(scores, list):
        scores = [scores]
    ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
    return ranked
