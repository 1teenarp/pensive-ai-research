#!/bin/bash
# serve-qwen4-35b-a3b-fp8.sh — staged launcher for Qwen/Qwen4-35B-A3B-FP8 (52 GB on disk;
# 35B params / 3B active + 20B N-gram table offloaded to host RAM + 2B MTP; native 1M ctx).
# Arch: Qwen4MoeForConditionalGeneration (qwen4_moe_text, 40 layers: 10x (3x Gated DeltaNet +
# Sparse Attention), 256 experts / 8+1 per token, head_dim 256 / kv 2, indexer MQA 4Q1K,
# layer_types linear→full 3:1, n-gram embeddings at layer 2, MTP 1 layer).
# Official recipe (recipes.vllm.ai/Qwen/Qwen4-35B-A3B, 2026-12-04): single_node_tp TP1, FP8
# variant (GPU-resident weights 39.7 GB + host-offloaded N-gram table 20.5 GB), the dedicated
# vllm/vllm-openai:qwen4 image, blackwell extra args (nvfp4 kv cache + indexer fp8).
#
# Stages: --check (CPU-only) -> --dummy (no real weights) -> --serve (real load) -> Stage 3 tuning.
# Proven 2026-12-04/05 (R-071..R-075): Stage 0–3b + 5. Defaults: 1,048,576 ctx, graphs ON, MTP 2 tok, autotune on,
# nvfp4 KV (QAT trained) + indexer fp8, qwen4 tool/reasoning parsers, no text-only mode.
# DEPRECATED bug-fix note: num_speculative_tokens=3 (recipe default) measured WORSE than 2 — keep 2.
# Usage:
#   bash serve-qwen4-35b-a3b-fp8.sh --check | --dummy | --serve | --wait | --stop | --status | --push
# Env overrides: IMAGE MODEL NAME PORT GPU_INDEX TP MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEM_UTIL
#   ENFORCE_EAGER KV_CACHE_DTYPE INDEXER_KV_DTYPE TEXT_ONLY SPEC_CONFIG DISABLE_FLASHINFER_AUTOTUNE
#   SERVE_LOG BIND_HOST API_KEY TOOL_PARSER REASONING_PARSER
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ "${1:-}" = "--push" ]; then exec bash "$REPO_DIR/recipe/push-to-pensive.sh" --from-launcher "${BASH_SOURCE[0]}"; fi

MODEL="${MODEL:-/trunk/ai/huggingface/models/Qwen/Qwen4-35B-A3B-FP8}"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen4}"
NAME="${NAME:-qwen4-fp8-serve}"
PORT="${PORT:-8099}"
SERVED_MODEL="${SERVED_MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
GPU_INDEX="${GPU_INDEX:-1}"                          # GPU 0 is held by a non-pensive container; use free GPU
SERVED_MODEL_FULL="Qwen/Qwen4-35B-A3B-FP8"
TP="${TP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"           # full 1M native context (verified 2026-12-05, R-075: 1,035,023-tok prompt served)
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"                 # graphs ON (Stage 3, R-073: ~10 tok/s -> ~157 tok/s)
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-nvfp4}"           # blackwell recipe default (QAT trained); set "auto" to disable
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-fp8}"         # blackwell recipe default
TEXT_ONLY="${TEXT_ONLY:-0}"                          # 1 = --language-model-only (skip vision encoder)
SPEC_CONFIG="${SPEC_CONFIG:-{\"method\":\"mtp\",\"num_speculative_tokens\":2,\"index_share_for_mtp_iteration\":true}}"  # MTP default 2 tok (measured better than recipe default 3, R-073)
SERVE_LOG="${SERVE_LOG:-/var/tmp/serve-qwen4-fp8.log}"
LOAD_FORMAT="${LOAD_FORMAT:-auto}"                   # use "dummy" for --dummy
DISABLE_FLASHINFER_AUTOTUNE="${DISABLE_FLASHINFER_AUTOTUNE:-0}"  # 1 = --disable-flashinfer-autotune (fast startup, slower prefill); 0 = best prefill speed
BIND_HOST="${BIND_HOST:-}"
API_KEY="${API_KEY:-}"
TOOL_PARSER="${TOOL_PARSER:-qwen4}"                # official recipe: tool/reasoning parser qwen4; set "" to disable
REASONING_PARSER="${REASONING_PARSER:-qwen4}"      # reasoning parser; set "" to disable

log(){ echo "[qwen4-fp8] $*"; }
die(){ log "ERROR: $*"; exit 1; }

require_gpus_free(){
  # GPU0 is held by non-pensive containers; check the target GPU index specifically.
  local other; other="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | awk -F, -v i="$GPU_INDEX" '$1==i {print $2}')"
  local free; free=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader | awk -F, -v i="$GPU_INDEX" '$1==i {print $2}')
  [ -n "$free" ] || die "GPU $GPU_INDEX not found on this host"
  local used_gb=$(python3 -c "print(int('$other'.replace(' MiB',''))//1024)" 2>/dev/null || echo 0)
  if [ "$used_gb" -gt 1000 ]; then
    die "GPU $GPU_INDEX shows ~${used_gb} GiB used — refusing to start. Stop the other container first."
  fi
  log "GPU $GPU_INDEX free (${free} MiB free)"
}

check_image(){
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE missing — pull: docker pull $IMAGE"
}

check_runtime(){
  log "stage 0: arch + runtime check (image: $IMAGE)"
  docker run --rm --entrypoint python3 "$IMAGE" -c "
import vllm
from vllm.model_executor.models.registry import ModelRegistry
archs = ModelRegistry.get_supported_archs()
assert 'Qwen4MoeForConditionalGeneration' in archs, 'Qwen4MoeForConditionalGeneration NOT registered'
print('vllm', vllm.__version__, '| qwen4 arch REGISTERED')
" || die "stage 0 failed — arch not registered (needs newer vLLM than this image)"
}

check_model_present(){
  [ -d "$MODEL" ] || die "model dir missing: $MODEL"
  local shards
  shards=$(ls "$MODEL"/model-*.safetensors 2>/dev/null | wc -l)
  [ "$shards" -gt 0 ] || die "no safetensors shards in $MODEL"
  local need
  need=$(python3 -c "
import json
idx = json.load(open('$MODEL/model.safetensors.index.json'))
print(len(set(idx['weight_map'].values())))")
  [ "$shards" = "$need" ] || die "shard count mismatch: disk has $shards, index declares $need — download may be incomplete"
  log "model present: $shards/$need shards, $(du -sh "$MODEL" | cut -f1)"
}

launch(){
  local mode="$1"
  local -a eager_args=() cache_args=() text_args=() spec_args=() key_args=() tool_args=() autotune_args=()
  [ "$DISABLE_FLASHINFER_AUTOTUNE" = "1" ] && autotune_args=(--disable-flashinfer-autotune)

  [ -n "$TOOL_PARSER" ] && tool_args+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")
  [ -n "$REASONING_PARSER" ] && tool_args+=(--reasoning-parser "$REASONING_PARSER")
  [ "$ENFORCE_EAGER" = "1" ] && eager_args=(--enforce-eager)
  [ "$KV_CACHE_DTYPE" != "auto" ] && cache_args+=(--kv-cache-dtype "$KV_CACHE_DTYPE")
  [ "$INDEXER_KV_DTYPE" != "auto" ] && cache_args+=(--attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE")
  [ "$TEXT_ONLY" = "1" ] && text_args=(--language-model-only)
  [ -n "$SPEC_CONFIG" ] && spec_args=(--speculative-config "$SPEC_CONFIG")
  [ "$mode" = "dummy" ] && cache_args+=(--load-format dummy)
  [ -n "$API_KEY" ] && key_args=(--api-key "$API_KEY")

  log "launching qwen4-fp8 (GPU $GPU_INDEX, $mode): TP=$TP len=$MAX_MODEL_LEN seqs=$MAX_NUM_SEQS util=$GPU_MEM_UTIL eager=$ENFORCE_EAGER kv=$KV_CACHE_DTYPE/$INDEXER_KV_DTYPE autotune=$DISABLE_FLASHINFER_AUTOTUNE tool=$TOOL_PARSER"
  docker rm -f "$NAME" >/dev/null 2>&1
  docker run -d --name "$NAME" --gpus "device=$GPU_INDEX" --shm-size 32g --ipc=host \
    -v "$MODEL":/model:ro \
    -p "${BIND_HOST:+$BIND_HOST:}${PORT}:8000" \
    --cap-add SYS_PTRACE --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    "$IMAGE" /model \
      --tensor-parallel-size "$TP" \
      --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
      --gpu-memory-utilization "$GPU_MEM_UTIL" \
      --served-model-name "$SERVED_MODEL" \
      --trust-remote-code --enable-prefix-caching "${autotune_args[@]}" \
      "${eager_args[@]}" "${cache_args[@]}" "${text_args[@]}" "${spec_args[@]}" "${key_args[@]}" "${tool_args[@]}" >/dev/null
  log "container $NAME launched (serves on localhost:$PORT, inside: :8000)"
  log "real output is in: docker logs -f $NAME  — not $SERVE_LOG"
}

status(){
  docker ps -a --filter name="$NAME" --format 'status={{.Status}}' || true
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/  /'
  curl -sf -o /dev/null "localhost:$PORT/v1/models" && echo "HTTP 200 on :$PORT" || echo "HTTP not ready on :$PORT"
}

case "${1:---help}" in
  --check) check_image; check_runtime; check_model_present ;;
  --dummy) check_image; check_runtime; check_model_present; require_gpus_free; launch dummy ;;
  --serve) check_image; check_runtime; check_model_present; require_gpus_free; launch real ;;
  --stop) docker rm -f "$NAME" >/dev/null 2>&1 && log "stopped" || log "not running" ;;
  --status) status ;;
  --wait)
    log "polling for :$PORT (up to 90 min) — kill the container to abort"
    end=$(( $(date +%s) + 5400 ))
    while [ "$(date +%s)" -lt "$end" ]; do
      curl -sf -o /dev/null "localhost:$PORT/v1/models" && { log "server UP on :$PORT"; exit 0; }
      st=$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null)
      [ -z "$st" ] && { log "container $NAME not found"; exit 1; }
      [ "$st" != "running" ] && { log "container $st — check: docker logs $NAME && bash recipe/run-log.sh --container $NAME --stage serve"; exit 1; }
      sleep 20
    done
    log "timed out waiting for :$PORT"; exit 1 ;;
  *) cat <<USAGE
usage: $0 --check | --dummy | --serve | --wait | --status | --stop | --push
env: IMAGE MODEL NAME PORT GPU_INDEX TP MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEM_UTIL
     ENFORCE_EAGER KV_CACHE_DTYPE INDEXER_KV_DTYPE TEXT_ONLY SPEC_CONFIG SERVE_LOG
     BIND_HOST API_KEY LOAD_FORMAT TOOL_PARSER REASONING_PARSER DISABLE_FLASHINFER_AUTOTUNE
USAGE
;;
esac
