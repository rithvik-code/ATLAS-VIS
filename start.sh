#!/usr/bin/env bash
# ATLAS launcher for macOS / Linux / Git Bash.
set -euo pipefail
cd "$(dirname "$0")"

PORT="${1:-8000}"

if ! command -v python >/dev/null 2>&1; then
  echo "python not found on PATH" >&2
  exit 1
fi

if [ ! -f "frontend/dist/index.html" ]; then
  echo "warning: frontend/dist not found; serving the API only." >&2
  echo "         build it with: cd frontend && bun install && bun run build" >&2
fi

echo "ATLAS starting on http://127.0.0.1:${PORT}"
exec python backend/run.py --port "${PORT}"
