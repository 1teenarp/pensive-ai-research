#!/bin/bash
# serve-bge-m3.sh — staged launcher for BAAI/bge-m3 (embedding model, vLLM pooling serve).
#
# bge-m3: XLMRobertaModel (encoder-only), 24 layers × 1024 hidden, 16 heads, 568M params,
# CLS pooling + L2-normalized dense embedding, native context 8192 (max_position_embeddings 8194).
# Multi-function model on HF (dense + sparse + ColBERT multi-vector) — vLLM serves DENSE ONLY;
# `colbert_linear.pt` / `sparse_linear.pt` are ignored by the engine.
#
# Fit math: 2.27 GB fp32 on disk -> ~1.14 GB bf16 resident + activations; trivial on one 72 GB card.
# KV note: encoder-only pooling model — the engine's KV-pool sizing behaves differently from chat
# models (observed at first run; see BGE-M3-RECIPE.md). Serves via /v1/embeddings (+ /v1/rerank is
# NOT available — bge-m3 is not a reranker; that's bge-reranker-v2-m3, a different checkpoint).
#
# Proven 2026-12-06 (R-076): vllm/vllm-openai:latest (v0.33.0), GPU0, bf16, convert=embed, compile
# on. Load 1.73 s / 1.06 GiB resident; UP in ~65-75 s. Correctness: /v1/embeddings matches the HF
# transformers fp32 reference at cos=0.9999 (5 texts incl. cross-lingual); L2-norm exactly 1.0.
# Measured (warmup discarded): single short text 8.9 ms; batch-32 698 emb/s; batch-256 1284 emb/s;
# ~67k words/s long-text prefill. Compile beat eager on every shape (single -45%, b32 +37%).
# No KV pool is allocated (encoder-only pooling) — max_num_seqs/config has no KV constraint here.
# Dead ends: (none yet)
#
# Replaces `inkling2-mini-serve` on GPU0 (:8098) per user request 2026-12-06 — RESTORE inkling with:
#   bash recipe/serve-inkling2-mini.sh --serve        # defaults: GPU0, :8098, 512k ctx
# Port 8100: the 809x block is fully assigned (8090-8099); 8095 belongs to deepseek-v41-flash-nvfp4.
#
# Single GPU (TP1, no collectives) -> light-load recipe: no NUMA/NCCL guards, no capture arming;
# exclusivity + image/model/arch checks are the gates. Weights load in seconds (no heavy-load burst
# risk). Stages: --check (CPU-only) -> --dummy -> --serve. See recipe/BGE-M3-RECIPE.md
set -u
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Stage 5 — publish this recipe into its model dir (run.sh + pensive.metadata) for the
# e2e serving workflow. Idempotent; facts live in recipe/push-to-pensive.sh.
if [ "${1:-}" = "--push" ]; then exec bash "$REPO_DIR/recipe/push-to-pensive.sh" --from-launcher "${BASH_SOURCE[0]}"; fi

MODEL="${MODEL:-/trunk/ai/huggingface/models/BAAI/bge-m3}"
IMAGE="${IMAGE:-vllm/vllm-openai:latest}"
IMAGE_FALLBACK="${IMAGE_FALLBACK:-vllm/vllm-openai:nightly}"
NAME="${NAME:-bge-m3-serve}"
PORT="${PORT:-8100}"
GPU_ID="${GPU_ID:-0}"
SERVED_MODEL="${SERVED_MODEL:-BAAI/bge-m3}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"      # native (sentence_bert_config.json max_seq_length)
MAX_NUM_SEQS="${MAX_NUM_SEQS:-0}"           # 0 = engine default (don't pass the flag)
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
DTYPE="${DTYPE:-bfloat16}"                  # vendor ships fp32; bf16 = Blackwell-native, halves size
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"         # measured 2026-12-06: compile beats eager on every shape
                                            # (single 16.2->8.9 ms; b32 508->698 emb/s; b256 1168->1284 emb/s)
CONVERT="${CONVERT:-embed}"                 # vLLM 0.33: --task was removed; --convert is the pooling
                                            # switch (auto|none|embed|classify)
LOAD_FORMAT="${LOAD_FORMAT:-auto}"          # dummy for --dummy
SERVE_LOG="${SERVE_LOG:-/var/tmp/serve-bge-m3.log}"
GPU_FREE_MIB_MAX="${GPU_FREE_MIB_MAX:-2000}"

log(){ echo "[bge-m3] $*"; }
die(){ log "ERROR: $*"; exit 1; }

check_image(){
  if docker image inspect "$IMAGE" >/dev/null 2>&1; then log "image OK: $IMAGE"; return; fi
  if docker image inspect "$IMAGE_FALLBACK" >/dev/null 2>&1; then
    log "WARN: image $IMAGE missing — falling back to $IMAGE_FALLBACK (unpinned; retag it)"
    IMAGE="$IMAGE_FALLBACK"; return
  fi
  die "neither $IMAGE nor $IMAGE_FALLBACK present — docker pull $IMAGE"
}

check_model_present(){
  local f
  for f in config.json pytorch_model.bin tokenizer.json tokenizer_config.json \
           sentencepiece.bpe.model sentence_bert_config.json; do
    [ -f "$MODEL/$f" ] || die "missing $MODEL/$f (incomplete download?)"
  done
  log "model OK: $MODEL"
}

# Stage 0 — CPU-only: image present + XLM-R pooling arch registered + pooling switch supported.
check_runtime(){
  docker run --rm --entrypoint python3 "$IMAGE" -c "
from vllm.model_executor.models.registry import ModelRegistry
import vllm, dataclasses
from vllm.engine.arg_utils import EngineArgs
try: archs = ModelRegistry.get_supported_archs()
except AttributeError: archs = ModelRegistry.get_architectures()
assert 'XLMRobertaModel' in archs, 'arch not registered: ' + str(sorted(a for a in archs if 'Roberta' in a or 'XLM' in a))
pooling = 'unknown'
try:
    pooling = 'pooling' if ModelRegistry.is_pooling_model('XLMRobertaModel') else 'NOT pooling'
except TypeError:
    pooling = 'pooling(classifier-style check skipped: new registry API takes model_config)'
except AttributeError:
    pooling = 'pooling(check unavailable: old registry)'
fields = {f.name for f in dataclasses.fields(EngineArgs)}
if 'convert' in fields:
    switch = 'pooling switch: --convert (vLLM ' + vllm.__version__ + ' — --task removed)'
elif 'task' in fields:
    switch = 'pooling switch: --task (vLLM ' + vllm.__version__ + ')'
else:
    raise AssertionError('no pooling switch in EngineArgs: no task/convert field')
print(f'stage 0: XLMRobertaModel OK ({pooling}); {switch}')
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
  local args=( --served-model-name "$SERVED_MODEL" --convert "$CONVERT"
               --tensor-parallel-size 1
               --max-model-len "$MAX_MODEL_LEN" --dtype "$DTYPE"
               --gpu-memory-utilization "$GPU_MEM_UTIL" )
  [ "$ENFORCE_EAGER" = 1 ] && args+=( --enforce-eager )
  [ "$MAX_NUM_SEQS" != 0 ] && args+=( --max-num-seqs "$MAX_NUM_SEQS" )
  log "launch: GPU $GPU_ID, convert=$CONVERT, ctx=$MAX_MODEL_LEN, dtype=$DTYPE, util=$GPU_MEM_UTIL, port=$PORT"
  docker run -d --name "$NAME" \
    --restart no \
    --gpus "\"device=${GPU_ID}\"" \
    --ipc=host --shm-size 8g --security-opt label=disable \
    -p "${PORT}:8000" \
    -v "${MODEL}:/models/model:ro" \
    -e HF_HUB_OFFLINE=1 \
    --entrypoint vllm \
    "$IMAGE" serve /models/model "${args[@]}" \
    >"$SERVE_LOG" 2>&1 || die "docker run failed — see $SERVE_LOG (holds only the container ID on success; real output: docker logs -f $NAME)"
  log "container $NAME started on port $PORT — real output: docker logs -f $NAME"
  log "next: $0 --wait ; then verify: $0 --verify ; then record: bash recipe/run-log.sh --container $NAME --stage serve"
}

wait_serve(){
  local waited=0
  log "waiting for port $PORT (bind) / container death / timeout..."
  until curl -sf -o /dev/null "localhost:${PORT}/health" 2>/dev/null \
     || [ "$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null)" != "running" ]; do
    sleep 5; waited=$((waited+5))
    [ $((waited % 60)) -eq 0 ] && log "still waiting (${waited}s) — $(docker logs "$NAME" 2>&1 | tail -1 | cut -c1-120)"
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

# Verify the EFFECT, not the invocation (P4): embeddings must be normalized, and semantically
# similar texts must land close together while an unrelated text stays far away.
verify(){
  local py
  py=$(cat <<'PYEOF'
import json, math, sys, urllib.request
def embed(texts):
    req = urllib.request.Request("http://localhost:%PORT%/v1/embeddings",
        data=json.dumps({"input": texts, "model": "%SERVED%"}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    return [e["embedding"] for e in d["data"]]
def cos(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a)); nb = math.sqrt(sum(x*x for x in b))
    return dot/(na*nb)
texts = [
    "The quick brown fox jumps over the lazy dog.",
    "A fast brown fox leaped above a sleepy dog.",
    "Quarterly revenue grew by 12 percent year over year.",
]
vecs = embed(texts)
n = math.sqrt(sum(x*x for x in vecs[0]))
print(f"dim={len(vecs[0])} L2norm={n:.4f}")
print(f"cos(similar pair)     = {cos(vecs[0], vecs[1]):.4f}   (expect > 0.8)")
print(f"cos(unrelated pair)   = {cos(vecs[0], vecs[2]):.4f}   (expect < 0.6)")
ok = n > 0.98 and cos(vecs[0], vecs[1]) > 0.8 and cos(vecs[0], vecs[2]) < 0.6
print("VERIFY: " + ("OK" if ok else "FAILED"))
sys.exit(0 if ok else 1)
PYEOF
)
  py="${py//%PORT%/$PORT}"; py="${py//%SERVED%/$SERVED_MODEL}"
  docker run --rm --network host --entrypoint python3 "$IMAGE" -c "$py" \
    || die "embedding verification FAILED — see thresholds in comments above"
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
  --verify) verify ;;
  --logs)   logs ;;
  --status) status ;;
  --stop)   docker rm -f "$NAME" >/dev/null 2>&1 && log "stopped ($NAME removed)" || log "$NAME not running"
            log "record the attempt: bash recipe/run-log.sh --container $NAME --stage serve" ;;
  *) cat <<EOF
usage: $0 --check | --dummy | --serve | --wait | --verify | --logs | --status | --stop | --push
env: IMAGE IMAGE_FALLBACK NAME PORT GPU_ID SERVED_MODEL MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEM_UTIL
     DTYPE ENFORCE_EAGER CONVERT LOAD_FORMAT SERVE_LOG
     GPU_ID=0 (single GPU, TP1); CONVERT=embed (pooling serve, /v1/embeddings; dense vectors only)
see recipe/BGE-M3-RECIPE.md for the staged plan and measured numbers
EOF
  ;;
esac
