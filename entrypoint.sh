#!/bin/bash
set -e

echo "=== QA App Entrypoint ==="

# Auto-init vector store if empty
if [ ! -d /app/vec_db ] || [ -z "$(ls -A /app/vec_db 2>/dev/null)" ]; then
    echo "[init] Vector store empty, running seed_data.py..."
    python /app/seed_data.py
    echo "[init] Seed data loaded."
else
    echo "[init] Vector store already populated ($(ls -A /app/vec_db | wc -l) files)."
fi

echo "[start] Launching uvicorn..."
exec uvicorn app:app --host 0.0.0.0 --port 8000
