#!/usr/bin/env bash
set -euo pipefail

REPO="${1:-/content/Hunyuan3D-2GP}"
MODE="${2:-full}"
PROFILE="${3:-3}"
PORT="${4:-8080}"

cd "$REPO"
ARGS=(--host 127.0.0.1 --port "$PORT" --profile "$PROFILE" --low-vram-mode)

case "$MODE" in
  full)
    ARGS+=(--h2)
    ;;
  mini)
    ARGS+=(--mini)
    ;;
  shape)
    ARGS+=(--h2 --disable_tex)
    ;;
  *)
    echo "mode must be full, mini, or shape" >&2
    exit 2
    ;;
esac

exec python gradio_app.py "${ARGS[@]}"
