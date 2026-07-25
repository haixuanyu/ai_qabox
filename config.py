import os
from pathlib import Path

# Load .env file manually (avoid extra dependency)
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for _line in _env_path.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            _k, _v = _k.strip(), _v.strip()
            if _k not in os.environ:
                os.environ[_k] = _v

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

EMBED_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
RERANK_MODEL_NAME = ""  # 低内存模式：留空则跳过 rerank
RERANK_BATCH_SIZE = 16

# RRF fusion weights: vector semantic vs BM25 keyword
RRF_VEC_WEIGHT = 0.7
RRF_BM25_WEIGHT = 0.3

_raw_admin_key = os.getenv("ADMIN_KEY", "")
if not _raw_admin_key:
    import secrets
    _raw_admin_key = secrets.token_urlsafe(32)
    print("WARNING: ADMIN_KEY not set — generated random key for this session.")
    print(f"  Generated ADMIN_KEY: {_raw_admin_key}")
ADMIN_KEY = _raw_admin_key
DATABASE_URL = "sqlite+aiosqlite:///./qa.db"
