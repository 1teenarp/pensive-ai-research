#!/bin/bash
# p2_staging_probe_run.sh — P2 probe launcher (same container shape as the approved selftest
# wrapper; P3 wrapper). Usage: p2_staging_probe_run.sh --gpu 0
#
# 2026-12-18: CANONICAL=1 switches to the canonical serve container's exact flag set
# (--init, --cap-add SYS_PTRACE, apparmor=unconfined, shm-size 16g, ipc=host) to test whether
# the JIT module-load failure (CUDA_ERROR_LAUNCH_FAILED 719 at cuKernelGetFunction) is
# container-environment-dependent.
set -u
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GPU=""; EXTRA_ARGS=(); CANONICAL=0
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU="${2:-}"; shift 2 ;;
    --canonical) CANONICAL=1; shift ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done
[ -n "$GPU" ] || { echo "usage: $0 --gpu <0|1> [--canonical] [extra args]"; exit 1; }

IMAGE="${IMAGE:-vllm/vllm-openai:nightly}"
OUT_DIR="${OUT_DIR:-/var/tmp/p2-staging}"
SCRIPT="${SCRIPT:-$REPO_DIR/recipe/experiments/p2_staging_probe.py}"
PROBE_TAG="${PROBE_TAG:-probe}"
LOG="$OUT_DIR/${PROBE_TAG}-gpu${GPU}$([ "$CANONICAL" = 1 ] && echo -canonical).log"

log(){ echo "[p2-probe] $*"; }
[ -d "$OUT_DIR" ] || { mkdir -p "$OUT_DIR" && chmod 777 "$OUT_DIR" || exit 1; }

held="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ' | sort -rn | head -1)"
if [ "${held:-0}" -gt 1000 ]; then
  log "ERROR: a GPU still holds ${held} MiB — stop the serve and verify release first"
  exit 1
fi

CACHE_DIR="${VLLM_CACHE_HOST:-/buffer/vllm-cache/deepseek-v41-flash}"
NUMABIND="${NUMABIND:-}"
EXTRA_ENV="${EXTRA_ENV:-}"   # e.g. EXTRA_ENV='-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True'
if [ "$CANONICAL" = 1 ]; then
  log "GPU $GPU CANONICAL container flags (log: $LOG, image: $IMAGE)"
  docker run --rm --init --gpus all --shm-size 16g --ipc=host \
    --cap-add SYS_PTRACE --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    $EXTRA_ENV \
    -v "$REPO_DIR/recipe/experiments:/work:ro" -v "$OUT_DIR:/out" \
    -v "$CACHE_DIR:/root/.cache/vllm" \
    -e "TORCHINDUCTOR_CACHE_DIR=/root/.cache/vllm/torchinductor" \
    --entrypoint bash "$IMAGE" \
    -c "${NUMABIND:+numactl $NUMABIND }python3 \"/work/$(basename "$SCRIPT")\" --gpu \"$GPU\" $*" \
    2>&1 | tee "$LOG"
else
  log "GPU $GPU (log: $LOG, image: $IMAGE)"
  docker run --rm --gpus all --ipc host --network none --security-opt seccomp=unconfined \
    $EXTRA_ENV \
    -v "$REPO_DIR/recipe/experiments:/work:ro" -v "$OUT_DIR:/out" \
    -v "$CACHE_DIR:/root/.cache/vllm" \
    -e "TORCHINDUCTOR_CACHE_DIR=/root/.cache/vllm/torchinductor" \
    --entrypoint bash "$IMAGE" \
    -c "${NUMABIND:+numactl $NUMABIND }python3 \"/work/$(basename "$SCRIPT")\" --gpu \"$GPU\" $*" \
    2>&1 | tee "$LOG"
fi
rc="${PIPESTATUS[0]}"
log "exit=$rc"
exit "$rc"
