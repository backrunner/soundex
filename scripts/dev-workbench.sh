#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SERVER_BIND="${SOUNDEX_SERVER_BIND:-127.0.0.1:4780}"
export SOUNDEX_SERVER_BIND="$SERVER_BIND"
export SOUNDEX_API_ORIGIN="http://${SERVER_BIND}"

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  if [[ -n "${SERVER_PID:-}" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  if [[ -n "${WEB_PID:-}" ]] && kill -0 "$WEB_PID" 2>/dev/null; then
    kill "$WEB_PID" 2>/dev/null || true
    wait "$WEB_PID" 2>/dev/null || true
  fi
  exit "$status"
}

trap cleanup EXIT INT TERM

echo "Starting soundex-server on http://${SERVER_BIND}..."
cargo run --release -p soundex-server -- --bind "$SERVER_BIND" --repo-root "$ROOT_DIR" &
SERVER_PID=$!

for _ in $(seq 1 60); do
  if curl -fsS "http://${SERVER_BIND}/api/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "soundex-server exited unexpectedly." >&2
    exit 1
  fi
  sleep 0.5
done

echo "Starting SoundEx workbench & svedocs site on http://127.0.0.1:5173..."
pnpm --dir web dev -- --host 127.0.0.1 --port 5173 &
WEB_PID=$!

wait "$WEB_PID"
