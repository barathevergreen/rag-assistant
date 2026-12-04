#!/bin/sh
set -eu

export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"
export HF_HOME="${HF_HOME:-/app/vectorstore/hf_cache}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-/app/vectorstore/ollama_models}"

mkdir -p "$OLLAMA_MODELS" /app/vectorstore/chroma_db

ollama serve >/tmp/ollama.log 2>&1 &

until curl --fail --silent http://127.0.0.1:11434/api/tags >/dev/null; do
    sleep 1
done


if ! python -c 'import chromadb; c=chromadb.PersistentClient(path="./vectorstore/chroma_db"); x=c.get_collection("public_health_assignment_bge_small"); assert x.count() > 0' >/dev/null 2>&1; then
    export OCR_CACHE_DIR=/app/vectorstore/ocr_cache
    python -m src.ingestion.pdf_indexer --dpi "${OCR_DPI:-200}"
fi

exec chainlit run src/app.py --host 0.0.0.0 --port "${PORT:-8000}" --headless