#!/bin/bash
# p2_copy_tune_bench_run.sh — P2.4 copy-engine / Triton microbenchmark launcher.
# No DeepGEMM import -> safe in bare containers (no R-116 JIT fault). Stop live serves first.
# Usage: bash recipe/experiments/p2_copy_tune_bench_run.sh --gpu 0 [-- --only fused,base]
#   -> /var/tmp/p2-copy-tune/copytune-gpu0.json + .log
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
SCRIPT="${SCRIPT:-$REPO_DIR/recipe/experiments/p2_copy_tune_bench.py}"
OUT_DIR="${OUT_DIR:-/var/tmp/p2-copy-tune}"
LOG="$OUT_DIR/copytune-gpu${GPU}.log"
JSON="$OUT_DIR/copytune-gpu${GPU}.json"
log(){ echo "[p2-copytune] $*"; }
[ -f "$SCRIPT" ] || { echo "ERROR: script missing: $SCRIPT"; exit 1; }
[ -d "$OUT_DIR" ] || { mkdir -p "$OUT_DIR" && chmod 777 "$OUT_DIR" || exit 1; }
held="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ' | sort -rn | head -1)"
if [ "${held:-0}" -gt 1000 ]; then
  log "ERROR: a GPU still holds ${held} MiB — stop the serve and verify release first"
  exit 1
fi
log "GPU $GPU -> $JSON (log: $LOG, image: $IMAGE)"
docker run --rm --gpus all --ipc host --network none --security-opt seccomp=unconfined \
  -v "$REPO_DIR/recipe/experiments:/work:ro" -v "$OUT_DIR:/out" \
  --entrypoint python3 "$IMAGE" \
  /work/p2_copy_tune_bench.py --gpu "$GPU" --out "/out/copytune-gpu${GPU}.json" "${EXTRA_ARGS[@]}" \
  2>&1 | tee "$LOG"
rc="${PIPESTATUS[0]}"
log "exit=$rc"
exit "$rc"
