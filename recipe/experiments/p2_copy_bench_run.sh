#!/bin/bash
# p2_copy_bench_run.sh — P2.2b UVA copy-method microbenchmark launcher (DSV4.1 TP2 P2 workstream).
#
# Wraps the parent-approved docker run for recipe/experiments/p2_copy_bench.py so the benchmark
# goes through a script, not a hand-copied command (P3). No DeepGEMM JIT is imported, so the
# R-116 bare-container JIT fault is not triggered. RUN WITH LIVE SERVES STOPPED (campaign §4/§5).
#
# Usage:
#   bash recipe/experiments/p2_copy_bench_run.sh --gpu 0
#     -> /var/tmp/p2-copybench/copybench-gpu0.json + .log
#
# Env overrides: OUT_DIR (default /var/tmp/p2-copybench), IMAGE (default vllm/vllm-openai:nightly).
set -u
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GPU=""; EXTRA_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU="${2:-}"; shift 2 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done
[ -n "$GPU" ] || { echo "usage: $0 --gpu <0|1> [-- extra args]"; exit 1; }

IMAGE="${IMAGE:-vllm/vllm-openai:nightly}"
SCRIPT="${SCRIPT:-$REPO_DIR/recipe/experiments/p2_copy_bench.py}"
OUT_DIR="${OUT_DIR:-/var/tmp/p2-copybench}"
LOG="$OUT_DIR/copybench-gpu${GPU}.log"
JSON="$OUT_DIR/copybench-gpu${GPU}.json"

log(){ echo "[p2-copybench] $*"; }

[ -f "$SCRIPT" ] || { echo "ERROR: script missing: $SCRIPT"; exit 1; }
[ -d "$OUT_DIR" ] || { mkdir -p "$OUT_DIR" && chmod 777 "$OUT_DIR" || exit 1; }

# Guard: refuse to run next to a live serve (GPUs must be idle).
held="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ' | sort -rn | head -1)"
if [ "${held:-0}" -gt 1000 ]; then
  log "ERROR: a GPU still holds ${held} MiB — stop the serve and verify release first"
  exit 1
fi

log "GPU $GPU -> $JSON (log: $LOG, image: $IMAGE)"
docker run --rm --gpus all --ipc host --network none --security-opt seccomp=unconfined \
  -v "$REPO_DIR/recipe/experiments:/work:ro" -v "$OUT_DIR:/out" \
  --entrypoint python3 "$IMAGE" \
  /work/p2_copy_bench.py --gpu "$GPU" --out "/out/copybench-gpu${GPU}.json" "$@" \
  2>&1 | tee "$LOG"
rc="${PIPESTATUS[0]}"
log "exit=$rc"
exit "$rc"
