#!/data/data/com.termux/files/usr/bin/bash
#
# start.sh - launch a tuned llama.cpp server for the edge fork on Termux.
# Installed as `llama-start` by install.sh. Safe for a fresh Termux instance:
# sets PATH/TMPDIR, grabs a wake-lock, and runs the server detached so an SSH
# disconnect does not kill it.
#
# Usage:
#   llama-start [model-key] [options]
#     model-key        bonsai-27b-ptq1 | qwen3.5-9b-q4_0 | qwen3.5-4b-q4_0 | gemma-270m-q8_0
#                      (default: qwen3.5-4b-q4_0)
#     --ctx N          context size      (default: per-model, see --list)
#     --threads N      decode threads    (default: per-model tuned)
#     --batch-threads N  prompt threads  (default: per-model tuned)
#     --port N         port              (default: 8080)
#     --host ADDR      bind address      (default: 127.0.0.1)
#     --kv TYPE        KV cache type     (default: q8_0; needs fa on)
#     --daemon         run detached (nohup) and return
#     --foreground     run in foreground (default if not --daemon)
#     --stop           stop a running server on --port
#     --status         health check
#     --list           show the model catalog + tuned defaults
#
set -euo pipefail

PREFIX="${PREFIX:-/data/data/com.termux/files/usr}"
HOME="${HOME:-/data/data/com.termux/files/home}"
export PATH="$PREFIX/bin:$PATH"
export TMPDIR="$HOME/tmp"; mkdir -p "$TMPDIR"

# install.sh writes these; fall back to defaults for a manual checkout.
[ -f "$HOME/.llama-edge.env" ] && . "$HOME/.llama-edge.env"
DIR="${LLAMA_EDGE_DIR:-$HOME/llama.cpp-legacy-gpu}"
MODELS_DIR="${LLAMA_EDGE_MODELS:-$HOME/models}"
BIN="$DIR/build/bin/llama-server"

# key|file|threads|batch-threads|max-ctx
CATALOG="bonsai-27b-ptq1|Ternary-Bonsai-2.5-27B-PTQ1_0.gguf|6|8|65536
qwen3.5-9b-q4_0|Qwen3.5-9B-Q4_0.gguf|4|6|65536
qwen3.5-4b-q4_0|Qwen3.5-4B-Q4_0.gguf|4|6|65536
gemma-270m-q8_0|gemma-3-270m-it-Q8_0.gguf|2|6|32768"

MODEL="qwen3.5-4b-q4_0"
CTX=""; THREADS=""; BTHREADS=""; PORT=8080; HOST="127.0.0.1"; KV="q8_0"
DAEMON=0; ACTION="start"

log() { printf '\033[1;36m[llama-start]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --ctx) CTX="$2"; shift 2;;
    --threads) THREADS="$2"; shift 2;;
    --batch-threads) BTHREADS="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --host) HOST="$2"; shift 2;;
    --kv) KV="$2"; shift 2;;
    --daemon) DAEMON=1; shift;;
    --foreground) DAEMON=0; shift;;
    --stop) ACTION="stop"; shift;;
    --status) ACTION="status"; shift;;
    --list) ACTION="list"; shift;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    -*) die "unknown option: $1";;
    *) MODEL="$1"; shift;;
  esac
done

health() { curl -s --max-time 4 "http://127.0.0.1:$PORT/health" 2>/dev/null || true; }

if [ "$ACTION" = "list" ]; then
  printf '%-20s %-38s %4s %4s %8s\n' KEY FILE t tb max-ctx
  while IFS='|' read -r k f t tb c; do printf '%-20s %-38s %4s %4s %8s\n' "$k" "$f" "$t" "$tb" "$c"; done <<< "$CATALOG"
  exit 0
fi

if [ "$ACTION" = "stop" ]; then
  pkill -f "llama-server.*--port $PORT" 2>/dev/null && log "stopped server on :$PORT" || log "no server on :$PORT"
  exit 0
fi

if [ "$ACTION" = "status" ]; then
  h="$(health)"; [ -n "$h" ] && log "health: $h" || die "no healthy server on :$PORT"
  exit 0
fi

# --- resolve model + tuned defaults -----------------------------------------
LINE="$(printf '%s\n' "$CATALOG" | grep "^$MODEL|" || true)"
[ -n "$LINE" ] || die "unknown model: $MODEL (see --list)"
IFS='|' read -r _ FILE DEF_T DEF_TB DEF_CTX <<< "$LINE"
MODEL_PATH="$MODELS_DIR/$FILE"
[ -s "$MODEL_PATH" ] || die "model not found: $MODEL_PATH (run install.sh --models $MODEL)"
THREADS="${THREADS:-$DEF_T}"; BTHREADS="${BTHREADS:-$DEF_TB}"; CTX="${CTX:-$DEF_CTX}"
[ -x "$BIN" ] || die "llama-server not built: $BIN (run install.sh)"

# Keep the device awake so Android does not kill the server / SSH.
termux-wake-lock 2>/dev/null || true

# Stop a previous server on this port to avoid bind conflicts.
pkill -f "llama-server.*--port $PORT" 2>/dev/null || true
sleep 1

ARGS=(-m "$MODEL_PATH" -c "$CTX" -t "$THREADS" -tb "$BTHREADS"
      -b 2048 -ub 512 -fa on --cache-type-k "$KV" --cache-type-v "$KV"
      --host "$HOST" --port "$PORT" -np 1)

LOG="$HOME/llama-server-$PORT.log"
log "model=$MODEL threads=$THREADS batch=$BTHREADS ctx=$CTX kv=$KV port=$PORT"
log "log: $LOG"

if [ "$DAEMON" -eq 1 ]; then
  nohup "$BIN" "${ARGS[@]}" > "$LOG" 2>&1 &
  log "server pid $! (detached)"
  # wait until the model is loaded and health reports ok (503 while loading)
  ok=0
  for i in $(seq 1 90); do
    case "$(health)" in *'"status":"ok"'*) ok=1; break;; esac
    sleep 2
  done
  if [ "$ok" -eq 1 ]; then
    log "health: ok"
  else
    die "server did not become healthy; log tail: $(tail -3 "$LOG" 2>/dev/null)"
  fi
  log "API: http://$HOST:$PORT/v1   (opencode2 provider baseURL: http://127.0.0.1:$PORT/v1)"
else
  exec "$BIN" "${ARGS[@]}"
fi