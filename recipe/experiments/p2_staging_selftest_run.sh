#!/bin/bash
# p2_staging_selftest_run.sh — P2.2 selftest launcher (DSV4.1 TP2 P2 workstream).
#
# Wraps the parent-approved docker run for recipe/experiments/p2_staging_selftest.py so the
# synthetic DeepGEMM UVA-vs-staging test goes through a script, not a hand-copied command (P3).
# Runs on ONE GPU at a time; live serves must be stopped and GPUs verified idle first
# (campaign §4/§5 safety protocol). No model weights touched; no network; --rm leaves nothing.
#
# Usage:
#   bash recipe/experiments/p2_staging_selftest_run.sh --gpu 0 [--mode expandable|canonical|bare]
#     -> /var/tmp/p2-staging/selftest-gpu<GPU>[-<mode>].json + .log
#
# Modes (R-116 follow-up, 2026-12-18):
#   expandable (default) — bare probe container + the serve container's allocator env:
#       -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
#   canonical            — full canonical serve container shape: --init, --shm-size 16g,
#       --cap-add SYS_PTRACE, seccomp/apparmor unconfined, --ipc=host, expandable_segments,
#       VLLM_WORKER_MULTIPROC_METHOD=spawn, NCCL_P2P_DISABLE=0, warm JIT cache mount.
#   bare                 — the original R-116 probe shape (control).
#
# Env overrides: OUT_DIR (default /var/tmp/p2-staging), IMAGE (default vllm/vllm-openai:nightly).
# JIT cache: warm canonical mount /buffer/vllm-cache/deepseek-v41-flash -> /root/.cache/vllm.
set -u
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GPU=""; EXTRA_ARGS=(); MODE="${MODE:-expandable}"
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU="${2:-}"; shift 2 ;;
    --mode) MODE="${2:-expandable}"; shift 2 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done
[ -n "$GPU" ] || { echo "usage: $0 --gpu <0|1> [--mode expandable|canonical|bare] [-- extra args]"; exit 1; }

IMAGE="${IMAGE:-vllm/vllm-openai:nightly}"
SCRIPT="${SCRIPT:-$REPO_DIR/recipe/experiments/p2_staging_selftest.py}"
OUT_DIR="${OUT_DIR:-/var/tmp/p2-staging}"
LOG="$OUT_DIR/selftest-gpu${GPU}${MODE:+-$MODE}.log"
JSON="$OUT_DIR/selftest-gpu${GPU}${MODE:+-$MODE}.json"
CACHE_DIR="${VLLM_CACHE_HOST:-/buffer/vllm-cache/deepseek-v41-flash}"

log(){ echo "[p2-selftest] $*"; }

[ -f "$SCRIPT" ] || { echo "ERROR: script missing: $SCRIPT"; exit 1; }
[ -d "$OUT_DIR" ] || { mkdir -p "$OUT_DIR" && chmod 777 "$OUT_DIR" || exit 1; }

# Guard: refuse to run next to a live serve (GPUs must be idle).
held="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ' | sort -rn | head -1)"
if [ "${held:-0}" -gt 1000 ]; then
  log "ERROR: a GPU still holds ${held} MiB — stop the serve and verify release first"
  exit 1
fi

BASE_MOUNTS=(-v "$REPO_DIR/recipe/experiments:/work:ro" -v "$OUT_DIR:/out" -v "$CACHE_DIR:/root/.cache/vllm" -e "TORCHINDUCTOR_CACHE_DIR=/root/.cache/vllm/torchinductor")
case "$MODE" in
  expandable)
    log "GPU $GPU mode=expandable -> $JSON (log: $LOG, image: $IMAGE)"
    docker run --rm --gpus all --ipc host --network none --security-opt seccomp=unconfined \
      -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" \
      "${BASE_MOUNTS[@]}" \
      --entrypoint python3 "$IMAGE" \
      /work/p2_staging_selftest.py --gpu "$GPU" --out "/out/selftest-gpu${GPU}-${MODE}.json" "$@" \
      2>&1 | tee "$LOG" ;;
  canonical)
    log "GPU $GPU mode=canonical (serve-container shape) -> $JSON (log: $LOG, image: $IMAGE)"
    docker run --rm --init --gpus all --shm-size 16g --ipc=host \
      --cap-add SYS_PTRACE --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
      -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" \
      -e "VLLM_WORKER_MULTIPROC_METHOD=spawn" \
      -e "NCCL_P2P_DISABLE=0" \
      "${BASE_MOUNTS[@]}" \
      --entrypoint python3 "$IMAGE" \
      /work/p2_staging_selftest.py --gpu "$GPU" --out "/out/selftest-gpu${GPU}-${MODE}.json" "$@" \
      2>&1 | tee "$LOG" ;;
  bare)
    log "GPU $GPU mode=bare (R-116 control) -> $JSON (log: $LOG, image: $IMAGE)"
    docker run --rm --gpus all --ipc host --network none --security-opt seccomp=unconfined \
      "${BASE_MOUNTS[@]}" \
      --entrypoint python3 "$IMAGE" \
      /work/p2_staging_selftest.py --gpu "$GPU" --out "/out/selftest-gpu${GPU}-${MODE}.json" "$@" \
      2>&1 | tee "$LOG" ;;
  *) echo "ERROR: unknown mode $MODE"; exit 1 ;;
esac
rc="${PIPESTATUS[0]}"
log "exit=$rc"
exit "$rc"
