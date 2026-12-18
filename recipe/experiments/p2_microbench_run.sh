#!/bin/bash
# p2_microbench_run.sh — P2.1 transfer-path microbenchmark launcher (DSV4.1 TP2 P2 workstream).
#
# Wraps the parent-approved docker run for recipe/experiments/p2_microbench.py so the benchmark
# goes through a script, not a hand-copied command (P3). Runs on ONE GPU at a time; the live
# :8094 serve must be stopped and the GPUs verified idle before calling this (campaign §4/§5
# safety protocol). No model weights are touched; no network; no daemon state left behind (--rm).
#
# Usage:
#   bash recipe/experiments/p2_microbench_run.sh --gpu 0        # -> /var/tmp/p2-microbench/gpu0.json + gpu0.log
#   bash recipe/experiments/p2_microbench_run.sh --gpu 1
#
# Env overrides: OUT_DIR (default /var/tmp/p2-microbench), IMAGE (default vllm/vllm-openai:nightly),
# SCRIPT (default <repo>/recipe/experiments/p2_microbench.py).
set -u
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GPU=""; EXTRA_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU="${2:-}"; shift 2 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done
[ -n "$GPU" ] || { echo "usage: $0 --gpu <0|1> [-- <extra p2_microbench.py args>]"; exit 1; }

IMAGE="${IMAGE:-vllm/vllm-openai:nightly}"
SCRIPT="${SCRIPT:-$REPO_DIR/recipe/experiments/p2_microbench.py}"
OUT_DIR="${OUT_DIR:-/var/tmp/p2-microbench}"
LOG="$OUT_DIR/gpu${GPU}.log"
JSON="$OUT_DIR/gpu${GPU}.json"

log(){ echo "[p2-microbench] $*"; }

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
  /work/p2_microbench.py --gpu "$GPU" --out "/out/gpu${GPU}.json" "$@" \
  2>&1 | tee "$LOG"
rc="${PIPESTATUS[0]}"
log "exit=$rc"
exit "$rc"
