import numpy as np
from sentence_transformers import SentenceTransformer
from config import EMBED_MODEL_NAME

_model = SentenceTransformer(EMBED_MODEL_NAME, local_files_only=True)

def embed(texts: list[str]) -> np.ndarray:
    return _model.encode(texts)
