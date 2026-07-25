FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 预下载模型（利用 Docker 缓存层）
COPY config.py .
RUN python -c "from sentence_transformers import SentenceTransformer; \
    from config import EMBED_MODEL_NAME, RERANK_MODEL_NAME; \
    SentenceTransformer(EMBED_MODEL_NAME); \
    SentenceTransformer(RERANK_MODEL_NAME)"

COPY . .

RUN chmod +x /app/entrypoint.sh

VOLUME ["/app/vec_db", "/app/model_cache"]

EXPOSE 8000

ENTRYPOINT ["/app/entrypoint.sh"]
