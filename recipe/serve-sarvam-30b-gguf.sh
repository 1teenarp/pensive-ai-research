#!/bin/bash
# serve-sarvam-30b-gguf.sh — staged launcher for sarvamai/sarvam-30b-gguf (Q4_K_M) on llama.cpp.
#
# Sarvam-30B: MoE, 30B total / 2.4B active. llama.cpp arch `bailingmoe2` — supported by
# ghcr.io/ggml-org/llama.cpp:server-cuda (verified via `fit-params` + live serve, 2026-12-04).
# Q4_K_M, 6 shards, 19.6 GB on disk -> fits a single 72 GB card with the full native 131,072
# context (KV ~19 KB/token f16 -> ~2.4 GB at 128k). No TP, no NCCL, no offload: single-GPU
# llama.cpp, so the vLLM launcher's NUMA/NCCL/dummy stages do not apply — the ladder here is
# `--check` (CPU-only fit-params = Stage 0/0.5) -> `--serve` (Stage 2). Stage 3 levers are
# env vars: PARALLEL (slots), CACHE_TYPE (KV quant), THREADS.
#
# Proven (2026-12-04, R-059): GPU1 TP1, -c 131072, eager — measured below (see recipe).
#
# GPU 1 was freed for this by stopping `inkling-llamacpp` (the ccore Inkling-2-Mini fine-tune).
# Restore it with (full config in evidence/2026-12-04-inkling-llamacpp-inspect.json):
#   docker run -d --name inkling-llamacpp --restart unless-stopped --gpus '"device=1"' \
#     -p 8001:8080 \
#     -v /trunk/ai/huggingface/models/ccore/Inkling-2-Mini-3D-Coder:/models:ro \
#     --entrypoint /app/llama-server ghcr.io/ggml-org/llama.cpp:server-cuda \
#     -m /models/gguf/Inkling-2-Mini-3D-Coder-Q8_0.gguf -ngl 99 -c 1048576 -np 1 --jinja \
#     -n 524288 --host 0.0.0.0 --port 8080 --alias ccore/Inkling-2-Mini-3D-Coder --metrics \
#     --mmproj /models/mmproj-Inkling-2-Mini-BF16.gguf
#
# Stages: --check (CPU-only) -> --serve (real load). See recipe/SARVAM-30B-RECIPE.md
set -u
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Stage 5 — publish this recipe into its model dir (run.sh + pensive.metadata) for the
# e2e serving workflow. Idempotent; facts live in recipe/push-to-pensive.sh.
if [ "${1:-}" = "--push" ]; then exec bash "$REPO_DIR/recipe/push-to-pensive.sh" --from-launcher "${BASH_SOURCE[0]}"; fi

MODEL_DIR="${MODEL_DIR:-/trunk/ai/huggingface/models/sarvamai/sarvam-30b-gguf/Q4_K_M}"
MODEL_FILE="sarvam-30b-Q4_K_M.gguf-00001-of-00006.gguf"      # first shard; llama.cpp pulls the rest
N_SHARDS=6
IMAGE="${IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda}"
NAME="${NAME:-sarvam-30b-serve}"
PORT="${PORT:-8097}"
GPU_ID="${GPU_ID:-1}"                 # GPU0 is held by inkling-vllm as of 2026-12-04
ALIAS="${ALIAS:-sarvamai/sarvam-30b}"
MAX_CTX="${MAX_CTX:-131072}"          # native context; KV f16 ~2.4 GB, free on a 72 GB card
PARALLEL="${PARALLEL:-1}"             # slots; KV is split across slots (total = MAX_CTX)
THREADS="${THREADS:-8}"
CACHE_TYPE="${CACHE_TYPE:-f16}"       # KV cache dtype: f16 | q8_0 | q4_0
FLASH_ATTN="${FLASH_ATTN:-auto}"      # auto lets the build decide; "on" forces
JINJA="${JINJA:-1}"
METRICS="${METRICS:-1}"
SERVE_LOG="${SERVE_LOG:-/var/tmp/serve-sarvam-30b.log}"
GPU_FREE_MIB_MAX="${GPU_FREE_MIB_MAX:-2000}"   # refuse if target GPU already holds > this

log(){ echo "[sarvam-30b] $*"; }
die(){ log "ERROR: $*"; exit 1; }

check_image(){
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE missing — docker pull $IMAGE"
  log "image OK: $IMAGE"
}

check_model_present(){
  local n=0 total=0 f
  for f in "$MODEL_DIR"/sarvam-30b-Q4_K_M.gguf-*.gguf; do
    [ -f "$f" ] || continue
    n=$((n+1)); total=$((total+$(stat -c%s "$f")))
  done
  [ "$n" -eq "$N_SHARDS" ] || die "expected $N_SHARDS shards in $MODEL_DIR, found $n (download incomplete; re-run the download command)"
  log "model OK: $n/$N_SHARDS shards, $((total/1024/1024/1024)) GiB total"
}

# Stage 0 — CPU-only: proves the arch is registered in this build and computes the fit.
# No GPU, no driver needed. Equivalent of vLLM's --check for a runtime with no --dummy.
check_arch(){
  docker run --rm -v "$MODEL_DIR:/models:ro" --entrypoint /app/llama "$IMAGE" \
    fit-params -m "/models/$MODEL_FILE" -c "${MAX_CTX}" -t "${THREADS}" >/dev/null 2>&1 \
    || die "fit-params failed — arch not loadable by this image?"
  log "arch OK: bailingmoe2 loads via fit-params (CPU-only check)"
}

require_gpu_free(){
  local used
  used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g="$GPU_ID" '$1==g{print $2}')
  [ -n "$used" ] || die "GPU $GPU_ID not visible to nvidia-smi"
  [ "$used" -le "$GPU_FREE_MIB_MAX" ] || die "GPU $GPU_ID already holds ${used} MiB — stop that serve first (docker ps; nvidia-smi). Refusing to start (exclusivity gate)."
  log "GPU $GPU_ID free (${used} MiB used)"
}

require_no_container(){
  docker inspect "$NAME" >/dev/null 2>&1 && die "container $NAME exists — $0 --stop first"
  log "no existing $NAME container"
}

launch(){
  log "launch: GPU $GPU_ID, ctx=$MAX_CTX, np=$PARALLEL, cache=$CACHE_TYPE, fa=$FLASH_ATTN"
  # No egress needed (local weights, local image) — bridge network is fine despite the
  # host's broken docker-bridge DNS (SYSTEM-SPEC 2026-10-12).
  docker run -d --name "$NAME" \
    --restart no \
    --gpus "\"device=${GPU_ID}\"" \
    -p "${PORT}:8080" \
    -v "${MODEL_DIR}:/models:ro" \
    --entrypoint /app/llama-server \
    "$IMAGE" \
    -m "/models/${MODEL_FILE}" \
    -ngl 99 \
    -c "${MAX_CTX}" \
    -np "${PARALLEL}" \
    -t "${THREADS}" \
    --cache-type-k "${CACHE_TYPE}" --cache-type-v "${CACHE_TYPE}" \
    --flash-attn "${FLASH_ATTN}" \
    --jinja \
    --host 0.0.0.0 --port 8080 \
    --alias "${ALIAS}" \
    --metrics \
    >"$SERVE_LOG" 2>&1 || die "docker run failed — see $SERVE_LOG (note: that file holds only the container ID on success; real output is 'docker logs -f $NAME')"
  log "container $NAME started on port $PORT — real output: docker logs -f $NAME"
  log "next: $0 --wait ; then record the attempt: bash recipe/run-log.sh --container $NAME --stage serve"
}

wait_serve(){
  local waited=0
  log "waiting for port $PORT (bind) / container death / timeout..."
  until curl -sf -o /dev/null "localhost:${PORT}/health" 2>/dev/null \
     || [ "$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null)" != "running" ]; do
    sleep 5; waited=$((waited+5))
    [ $((waited % 60)) -eq 0 ] && log "still waiting (${waited}s) — $(docker logs "$NAME" 2>&1 | tail -1 | cut -c1-120)"
  done
  local st
  st=$(docker inspect -f 'status={{.State.Status}} exit={{.State.ExitCode}}' "$NAME" 2>/dev/null)
  if curl -sf -o /dev/null "localhost:${PORT}/health"; then
    log "UP: $st (waited ${waited}s)"
  else
    log "DIED: $st — failure signature:"
    docker logs --tail 30 "$NAME" 2>&1 | tail -30
    log "record it: bash recipe/run-log.sh --container $NAME --stage serve"
    exit 1
  fi
}

logs(){ docker logs -f "$NAME"; }

status(){
  echo "container: $(docker inspect -f '{{.State.Status}} exit={{.State.ExitCode}}' "$NAME" 2>/dev/null || echo "not found")"
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
  if curl -sf -o /dev/null "localhost:${PORT}/health"; then echo "http: UP on $PORT"; else echo "http: down on $PORT"; fi
  echo "--- last 5 log lines ---"
  docker logs --tail 5 "$NAME" 2>&1 || true
}

case "${1:---help}" in
  --check)  check_image; check_model_present; check_arch ;;
  --serve)  check_image; check_model_present; check_arch; require_gpu_free; require_no_container; launch ;;
  --wait)   wait_serve ;;
  --logs)   logs ;;
  --status) status ;;
  --stop)   docker rm -f "$NAME" >/dev/null 2>&1 && log "stopped ($NAME removed)" || log "$NAME not running"
            log "record the attempt: bash recipe/run-log.sh --container $NAME --stage serve" ;;
  *) cat <<EOF
usage: $0 --check | --serve | --wait | --logs | --status | --stop
env: IMAGE NAME PORT GPU_ID ALIAS MAX_CTX PARALLEL THREADS CACHE_TYPE FLASH_ATTN JINJA METRICS
     GPU_ID=1 (GPU0 is held by inkling-vllm as of 2026-12-04; restore cmd in the script header)
see recipe/SARVAM-30B-RECIPE.md for the staged plan and measured numbers
EOF
  ;;
esac
