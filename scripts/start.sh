#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
export GUARDCHAT_RUN="${1:-full-42}"
if [ ! -f frontend/dist/index.html ]; then
  (cd frontend && npm ci --no-audit --no-fund && npm run build)
fi
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-access-log
