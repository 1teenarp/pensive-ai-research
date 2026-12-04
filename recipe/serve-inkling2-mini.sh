#!/bin/bash
# serve-inkling2-mini.sh — staged launcher for thinkingmachines/Inkling-2-Mini (NVFP4, vLLM).
#
# Inkling-2-Mini: 24-layer "loop" MoE (128 experts / 8 per tok, core layers 6-18 run 3 passes),
# GQA 24q/8kv x 128 dim, hybrid attention (20 sliding-window-1024 layers + 4 full), 23-layer ViT
# (VLM-capable), 3-layer MTP draft served as DSpark (7 speculative tokens, probabilistic draft),
# NVFP4 vendor quant (modelopt), native context 1,048,576. ~19.5 GB single shard.
#
# Proven: user-launched manual serve 2026-12-02→04 on GPU0 :8000 (4 h+ stable) with THIS launcher's
# defaults except max-model-len 120000 and port. Engine measured (vLLM v0.34.1rc1.dev353+g94e09ea83):
# weights+non-torch 23.02 GiB, peak activation 4.13 GiB, CUDA graphs 1.19 GiB (FULL_AND_PIECEWISE,
# capture ≤512), KV cache 43.98 GiB. Load: weights 3.1 s, engine ready ~6-7 min (FlashInfer autotune
# + breakable-CUDA-graph capture dominate).
#
# MAX CONTEXT CEILING — found by bracketing probes (R-066..R-069, 2026-12-04). "Available KV" is NOT
# constant: warmup + activation profiling scale with max-model-len (43.5 GiB avail @ 1M probe vs
# 33.78 GiB @ 768k probe), so each failed startup's "estimated maximum model length" is
# probe-dependent — 1M-probe said 783,040 (optimistic), 768k-probe said 499,200 (pessimistic).
# Started-and-verified data points: 208k → KV 312,662 tok (1.50×), 400k → 462,466 tok (1.16×),
# **512k → KV 519,396 tok (1.01×) = THE CEILING, launcher default**. Failed: 640k (38.62 GiB KV
# needed > 34.22 avail, engine est 512,000 — the low-side estimate was the accurate one), 768k
# (43.01 > 33.78), 1M (52.64 > 43.53; native context unreachable on one 72 GB card).
# At 512k there is NO concurrency headroom (1.01×) — lower MAX_MODEL_LEN for parallel requests.
#
# Image: `pensive/inkling2-mini:v0.34.1rc1.dev353-g94e09ea83` is a retag of the exact nightly build
# that was proven (image id 3f80650e4049...) — pins it against a future `docker pull` of the
# floating `:nightly` tag (a runtime fact without a pinned build is a trap; see KNOWLEDGE §2).
# Fallback: IMAGE_FALLBACK (stock tag) — arch `Inkling2LoopForConditionalGeneration` and the
# `inkling2` quant / `inkling` tokenizer mode are auto-selected by the engine, no flags needed.
#
# Replaces the manual `inkling-vllm` container (stopped 2026-12-04, port 8000 → this recipe uses
# 8098). Old config was identical except MAX_MODEL_LEN=120000 PORT=8000 — restore with:
#   PORT=8000 MAX_MODEL_LEN=120000 bash recipe/serve-inkling2-mini.sh --serve
# Full inspect: evidence/2026-12-04-inkling-vllm-inspect.json
#
# Single GPU (TP1, no collectives) → light-load recipe: no NUMA/NCCL guards, no dummy-capture
# arming; exclusivity + image/model/arch checks are the gates. Stages: --check (CPU-only) ->
# --dummy -> --serve. See recipe/INKLING2-MINI-RECIPE.md
set -u
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Stage 5 — publish this recipe into its model dir (run.sh + pensive.metadata) for the
# e2e serving workflow. Idempotent; facts live in recipe/push-to-pensive.sh.
if [ "${1:-}" = "--push" ]; then exec bash "$REPO_DIR/recipe/push-to-pensive.sh" --from-launcher "${BASH_SOURCE[0]}"; fi

MODEL="${MODEL:-/trunk/ai/huggingface/models/thinkingmachines/Inkling-2-Mini}"
IMAGE="${IMAGE:-pensive/inkling2-mini:v0.34.1rc1.dev353-g94e09ea83}"
IMAGE_FALLBACK="${IMAGE_FALLBACK:-vllm/vllm-openai:nightly}"
NAME="${NAME:-inkling2-mini-serve}"
PORT="${PORT:-8098}"
GPU_ID="${GPU_ID:-0}"
SERVED_MODEL="${SERVED_MODEL:-thinkingmachines/Inkling-2-Mini}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-512000}"    # measured ceiling on one 72 GB card (R-070): KV pool
                                            # 519,396 tok = 1.01x concurrency; 640k+ fails to start
MAX_NUM_SEQS="${MAX_NUM_SEQS:-0}"           # 0 = engine default (don't pass the flag)
GPU_MEM_UTIL="${GPU_MEM_UTIL:-1.0}"         # dedicated card; matches the proven manual instance
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
SPEC_CONFIG="${SPEC_CONFIG:-{\"method\":\"dspark\",\"num_speculative_tokens\":7,\"draft_sample_method\":\"probabilistic\"}}"
LOAD_FORMAT="${LOAD_FORMAT:-auto}"          # dummy for --dummy
SERVE_LOG="${SERVE_LOG:-/var/tmp/serve-inkling2-mini.log}"
GPU_FREE_MIB_MAX="${GPU_FREE_MIB_MAX:-2000}"

log(){ echo "[inkling2-mini] $*"; }
die(){ log "ERROR: $*"; exit 1; }

check_image(){
  if docker image inspect "$IMAGE" >/dev/null 2>&1; then log "image OK: $IMAGE"; return; fi
  if docker image inspect "$IMAGE_FALLBACK" >/dev/null 2>&1; then
    log "WARN: pinned image $IMAGE missing — falling back to $IMAGE_FALLBACK (unpinned; retag it)"
    IMAGE="$IMAGE_FALLBACK"; return
  fi
  die "neither $IMAGE nor $IMAGE_FALLBACK present — docker pull $IMAGE_FALLBACK"
}

check_model_present(){
  local f
  for f in model-00001-of-00001.safetensors model.safetensors.index.json mtp.safetensors \
           config.json hf_quant_config.json tokenizer.json; do
    [ -f "$MODEL/$f" ] || die "missing $MODEL/$f (incomplete download?)"
  done
  log "model OK: $MODEL"
}

# Stage 0 — CPU-only: image present + arch registered + inkling2 quant loader importable.
check_runtime(){
  docker run --rm --entrypoint python3 "$IMAGE" -c "
from vllm.model_executor.models.registry import ModelRegistry
try: archs = ModelRegistry.get_supported_archs()
except AttributeError: archs = ModelRegistry.get_architectures()
assert 'Inkling2LoopForConditionalGeneration' in archs, 'arch not registered: ' + str(sorted(a for a in archs if 'Inkling' in a))
from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS
assert 'inkling2' in QUANTIZATION_METHODS, 'inkling2 quant method missing'
print('stage 0: Inkling2LoopForConditionalGeneration + inkling2 quant OK')
" || die "stage-0 assertions failed inside $IMAGE"
  log "arch OK (CPU-only check)"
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
  local args=( --served-model-name "$SERVED_MODEL" --tensor-parallel-size 1
               --max-model-len "$MAX_MODEL_LEN" --reasoning-parser inkling
               --enable-auto-tool-choice --tool-call-parser inkling
               --speculative-config "$SPEC_CONFIG"
               --gpu-memory-utilization "$GPU_MEM_UTIL" )
  [ "$ENFORCE_EAGER" = 1 ] && args+=( --enforce-eager )
  [ "$MAX_NUM_SEQS" != 0 ] && args+=( --max-num-seqs "$MAX_NUM_SEQS" )
  log "launch: GPU $GPU_ID, ctx=$MAX_MODEL_LEN, util=$GPU_MEM_UTIL, spec=dspark-7, port=$PORT"
  docker run -d --name "$NAME" \
    --restart no \
    --gpus "\"device=${GPU_ID}\"" \
    --ipc=host --shm-size 64g --security-opt label=disable \
    -p "${PORT}:8000" \
    -v "${MODEL}:/models/model:ro" \
    -e HF_HUB_OFFLINE=1 \
    --entrypoint vllm \
    "$IMAGE" serve /models/model "${args[@]}" \
    >"$SERVE_LOG" 2>&1 || die "docker run failed — see $SERVE_LOG (holds only the container ID on success; real output: docker logs -f $NAME)"
  log "container $NAME started on port $PORT — real output: docker logs -f $NAME"
  log "next: $0 --wait ; then record: bash recipe/run-log.sh --container $NAME --stage serve"
}

wait_serve(){
  local waited=0
  log "waiting for port $PORT (bind) / container death / timeout..."
  until curl -sf -o /dev/null "localhost:${PORT}/health" 2>/dev/null \
     || [ "$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null)" != "running" ]; do
    sleep 10; waited=$((waited+10))
    [ $((waited % 120)) -eq 0 ] && log "still waiting (${waited}s) — $(docker logs "$NAME" 2>&1 | tail -1 | cut -c1-120)"
  done
  local st; st=$(docker inspect -f 'status={{.State.Status}} exit={{.State.ExitCode}}' "$NAME" 2>/dev/null)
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
  --check)  check_image; check_model_present; check_runtime ;;
  --dummy)  check_image; check_model_present; require_gpu_free; require_no_container; LOAD_FORMAT=dummy launch ;;
  --serve)  check_image; check_model_present; require_gpu_free; require_no_container; launch ;;
  --wait)   wait_serve ;;
  --logs)   logs ;;
  --status) status ;;
  --stop)   docker rm -f "$NAME" >/dev/null 2>&1 && log "stopped ($NAME removed)" || log "$NAME not running"
            log "record the attempt: bash recipe/run-log.sh --container $NAME --stage serve" ;;
  *) cat <<EOF
usage: $0 --check | --dummy | --serve | --wait | --logs | --status | --stop | --push
env: IMAGE IMAGE_FALLBACK NAME PORT GPU_ID SERVED_MODEL MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEM_UTIL
     ENFORCE_EAGER SPEC_CONFIG LOAD_FORMAT SERVE_LOG
     GPU_ID=0 (single GPU, TP1); MAX_MODEL_LEN=208000 (measured KV ceiling: 208,965 tok)
see recipe/INKLING2-MINI-RECIPE.md for the staged plan and measured numbers
EOF
  ;;
esac
