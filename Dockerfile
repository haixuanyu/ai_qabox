FROM python:3.11-slim

WORKDIR /app

RUN sed -i 's|deb.debian.org|mirrors.ustc.edu.cn|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# PyPI 镜像源（清华）
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

# 预下载模型（HuggingFace 镜像 — 仅 embedding，rerank 已禁用）
ENV HF_ENDPOINT=https://hf-mirror.com
COPY config.py .
RUN python -c "from sentence_transformers import SentenceTransformer; \
    from config import EMBED_MODEL_NAME; \
    SentenceTransformer(EMBED_MODEL_NAME)"

COPY . .

RUN chmod +x /app/entrypoint.sh

VOLUME ["/app/vec_db", "/app/model_cache"]

EXPOSE 8000

ENTRYPOINT ["/app/entrypoint.sh"]
