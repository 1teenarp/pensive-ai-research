#!/bin/bash
# serve-qwen-image-21.sh — staged launcher for Qwen/Qwen-Image-2.1 (vLLM-Omni diffusion serve).
#
# Qwen-Image-2.1: Qwen's T2I + image-edit DiT pipeline (QwenImage21Pipeline, diffusers layout):
#   - transformer  QwenImage21Transformer2DModel — 32L, 32 heads x 128 (hidden 4096), mlp_ratio 3,
#     context_in_dim 4096, in_channels 64, patch_size 1, causal_condition; 14.23 GB bf16 (~7.1B)
#   - text_encoder Qwen3VLForConditionalGeneration (qwen3_vl, 36L, hidden 4096, vocab 151936) —
#     17.54 GB bf16 (~8.8B), bundled in-repo under text_encoder/
#   - vae          AutoencoderKLQwenImage21 — 1.35 GB
#   - processor    Qwen3VLProcessor · scheduler FlowMatchEulerDiscreteScheduler (dynamic shifting)
#   Total ~30.8 GiB bf16 -> FITS WHOLE ON ONE 72 GB CARD. No offload, no DLO. API:
#   POST /v1/images/generations (JSON, size WIDTHxHEIGHT, response_format b64_json); the omni
#   registry also wires an image-to-image prompt builder for this pipeline (edits path, untested).
#
# Why vLLM-Omni + full residency on this box (R-080, 2026-12-08):
#   - Weights 33.3 GiB resident measured (nvidia-smi) next to bge-m3 (1.9 GiB) on GPU0 -> fine.
#   - UP in 105 s (weights 30.2 GiB / 66.6 s, engine init 87.3 s); 50-step 1024x1024 render at
#     ~2.66-2.70 it/s -> ~19.8-20.0 s wall per image (2 requests, seed 7, deterministic).
#   - Co-located with bge-m3-serve ON PURPOSE: GPU_ID=0, port 8102 (bge-m3 :8100; 8101 freed by
#     the MiniMax take-down). Exclusivity gate is a HEADROOM gate (GPU_FREE_MIB_MIN), not empty-GPU.
#   - Verified path: vllm/vllm-omni:minimax-h3-image (vLLM 0.33.0) — its vllm_omni registers
#     QwenImage21Pipeline in diffusion/registry.py + model_extras/registry.py. Official image, P12-clean.
#
# ⚠ THE IMAGE-TAG TRAP (verified 2026-12-08, R-080): the local tag `vllm/vllm-omni:qwen-image21`
#   is vLLM **0.29.0** and carries ONLY Qwen-Image **1.0** support (vllm_omni/diffusion/models/
#   qwen_image/) — zero QwenImage21 references anywhere. The model-capable image is the one tagged
#   `:minimax-h3-image`. NEVER pick an omni image by tag name; --check asserts the pipeline class
#   in the diffusion registry, which fails loudly on the 0.29 image.
#
# Dead ends ruled out here:
#   - vllm/vllm-omni:qwen-image21 (vLLM 0.29.0): no QwenImage21Pipeline in vllm or vllm_omni. Dead.
#
# Stages: --check (CPU-only) -> --serve (real load; no dummy path exists for omni diffusion) ->
#         --wait -> --verify. Record every attempt: bash recipe/run-log.sh --container qwen-image-21-serve --stage serve
set -u
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Stage 5 — publish this recipe into its model dir (run.sh + pensive.metadata) for the
# e2e serving workflow. Idempotent; facts live in recipe/push-to-pensive.sh.
if [ "${1:-}" = "--push" ]; then exec bash "$REPO_DIR/recipe/push-to-pensive.sh" --from-launcher "${BASH_SOURCE[0]}"; fi

MODEL="${MODEL:-/trunk/ai/huggingface/models/Qwen/Qwen-Image-2.1}"
IMAGE="${IMAGE:-vllm/vllm-omni:minimax-h3-image}"   # NOT :qwen-image21 — see header trap note
NAME="${NAME:-qwen-image-21-serve}"
PORT="${PORT:-8102}"                      # 8099 qwen4-fp8, 8100 bge-m3, 8101 freed (minimax stopped)
GPU_ID="${GPU_ID:-0}"                     # co-located with bge-m3-serve (user directive 2026-12-08 pattern)
SERVED_MODEL="${SERVED_MODEL:-qwen-image-21}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
SERVE_LOG="${SERVE_LOG:-/var/tmp/serve-qwen-image-21.log}"
GPU_FREE_MIB_MIN="${GPU_FREE_MIB_MIN:-42000}"   # 33.3 GiB resident measured + margin; bge-m3 keeps its 1.9 GiB
HOST_RAM_AVAIL_GIB_MIN="${HOST_RAM_AVAIL_GIB_MIN:-64}" # ~31 GiB weights staged through RAM; 64 is generous
WAIT_TIMEOUT="${WAIT_TIMEOUT:-1800}"
GEN_VERIFY_IMAGE="${GEN_VERIFY_IMAGE:-1}" # 1 = --verify also renders one 1024x1024 smoke image
                                          # (differs from the h3 sibling, where a render takes minutes;
                                          #  here it is ~20 s and is the only true end-to-end proof)

log(){ echo "[qwen-image-21] $*"; }
die(){ log "ERROR: $*"; exit 1; }

check_image(){
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE missing — docker pull $IMAGE"
  log "image OK: $IMAGE"
}

# Stage 0 — CPU-only assertions inside the image: vllm >= 0.33 AND QwenImage21Pipeline registered
# in the vllm_omni diffusion registry. The registry grep is the assertion that catches the
# misleading :qwen-image21 tag (0.29.0, Qwen-Image 1.0 only). No GPU, no driver needed.
check_runtime(){
  docker run --rm --entrypoint bash "$IMAGE" -c '
    set -e
    python3 - <<PY
import vllm
v = tuple(int(x) for x in vllm.__version__.split(".")[:2])
assert v >= (0, 33), f"vllm {vllm.__version__} too old — need >= 0.33.0 for QwenImage21Pipeline"
print("vllm", vllm.__version__, "OK (>= 0.33)")
PY
    command -v vllm >/dev/null || { echo "FATAL: vllm CLI not on PATH"; exit 1; }
    d=$(python3 -c "import vllm_omni, os; print(os.path.dirname(vllm_omni.__file__))" 2>/dev/null || echo /opt/vllm-omni/vllm_omni)
    [ -d "$d" ] || { echo "FATAL: vllm_omni package not found"; exit 1; }
    grep -q "QwenImage21Pipeline" "$d/diffusion/registry.py" \
      || { echo "FATAL: QwenImage21Pipeline NOT in $d/diffusion/registry.py — this image cannot serve Qwen-Image-2.1 (the :qwen-image21 tag is vLLM 0.29.0, Qwen-Image 1.0 only)"; exit 1; }
    echo "QwenImage21Pipeline registered in $d/diffusion/registry.py — OK"
    ls "$d/diffusion/models/qwen_image_21/" >/dev/null 2>&1 \
      && echo "qwen_image_21 module present — OK" \
      || { echo "FATAL: vllm_omni/diffusion/models/qwen_image_21/ missing"; exit 1; }
  ' || die "stage-0 assertions failed inside $IMAGE"
  log "runtime OK (CPU-only check)"
}

# Stage 0.5 — model presence: shard COUNTS + the VAE byte size (B1 convention: counts and
# sizes, never "the download exited 0").
check_model_present(){
  local n_te n_tr f
  for f in model_index.json \
           transformer/config.json transformer/diffusion_pytorch_model.safetensors.index.json \
           text_encoder/config.json text_encoder/model.safetensors.index.json \
           vae/config.json vae/diffusion_pytorch_model.safetensors \
           scheduler/scheduler_config.json processor/preprocessor_config.json; do
    [ -f "$MODEL/$f" ] || die "missing $MODEL/$f (incomplete download? re-run recipe/hf_bulk_download_v3.py Qwen/Qwen-Image-2.1)"
  done
  grep -q "QwenImage21Pipeline" "$MODEL/model_index.json" || die "model_index.json is not a QwenImage21Pipeline — wrong model dir?"
  n_tr=$(find "$MODEL/transformer" -name 'diffusion_pytorch_model-*.safetensors' | wc -l)
  n_te=$(find "$MODEL/text_encoder" -name 'model-*.safetensors' | wc -l)
  [ "$n_tr" -eq 2 ] || die "transformer shards: want 2, got $n_tr"
  [ "$n_te" -eq 4 ] || die "text_encoder shards: want 4, got $n_te"
  local vsz; vsz=$(stat -c %s "$MODEL/vae/diffusion_pytorch_model.safetensors")
  [ "$vsz" -eq 1350989512 ] || die "vae safetensors size $vsz != 1350989512 (truncated?)"
  log "model OK: $MODEL (2 DiT shards, 4 TE shards, VAE exact-size, processor + scheduler present)"
}

require_gpu_headroom(){
  local used free
  read -r used free < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g="$GPU_ID" '$1==g{print $2, 73415-$2}')
  [ -n "${used:-}" ] || die "GPU $GPU_ID not visible to nvidia-smi"
  [ "$free" -ge "$GPU_FREE_MIB_MIN" ] || die "GPU $GPU_ID has only ${free} MiB free — full-residency profile needs >= ${GPU_FREE_MIB_MIN} MiB. Stop something, or co-locate elsewhere (GPU_ID=...)."
  log "GPU $GPU_ID headroom OK (${used} MiB used incl. co-located serves, ${free} MiB free, need >= ${GPU_FREE_MIB_MIN})"
}

require_host_ram(){
  local avail_gib
  avail_gib=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1024 / 1024 ))
  [ "$avail_gib" -ge "$HOST_RAM_AVAIL_GIB_MIN" ] || die "only ${avail_gib} GiB host RAM available — need >= ${HOST_RAM_AVAIL_GIB_MIN} GiB (free -h; numactl -H)"
  log "host RAM OK (${avail_gib} GiB available)"
}

require_no_container(){
  docker inspect "$NAME" >/dev/null 2>&1 && die "container $NAME exists — $0 --stop first"
  log "no existing $NAME container"
}

launch(){
  log "launch: GPU $GPU_ID, port $PORT, full residency (no offload), served-model=$SERVED_MODEL"
  # shellcheck disable=SC2086
  docker run -d --name "$NAME" \
    --restart no \
    --gpus "\"device=${GPU_ID}\"" \
    --ipc=host --shm-size 8g --security-opt label=disable \
    -p "${PORT}:8000" \
    -v "${MODEL}:/models/model:ro" \
    -e HF_HUB_OFFLINE=1 \
    --entrypoint vllm \
    "$IMAGE" serve /models/model \
      --omni \
      --num-gpus 1 --usp 1 --text-encoder-tp-size 1 --tensor-parallel-size 1 \
      --served-model-name "$SERVED_MODEL" \
      --host 0.0.0.0 --port 8000 \
      $EXTRA_ARGS \
    >"$SERVE_LOG" 2>&1 || die "docker run failed — see $SERVE_LOG (holds only the container ID on success; real output: docker logs -f $NAME)"
  log "container $NAME started on port $PORT — real output: docker logs -f $NAME"
  log "cold start streams ~31 GB (ZFS) into VRAM: measured UP in ~105 s. next: $0 --wait"
  log "record the attempt: bash recipe/run-log.sh --container $NAME --stage serve"
}

wait_serve(){
  local waited=0
  log "waiting for port $PORT (bind) / container death / timeout(${WAIT_TIMEOUT}s)..."
  until curl -sf -o /dev/null "localhost:${PORT}/health" 2>/dev/null \
     || [ "$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null)" != "running" ]; do
    sleep 10; waited=$((waited+10))
    [ $((waited % 60)) -eq 0 ] && log "still waiting (${waited}s) — $(docker logs "$NAME" 2>&1 | tail -1 | cut -c1-140)"
    [ "$waited" -ge "$WAIT_TIMEOUT" ] && { log "TIMEOUT after ${waited}s"; docker logs --tail 30 "$NAME" 2>&1; exit 1; }
  done
  local st; st=$(docker inspect -f 'status={{.State.Status}} exit={{.State.ExitCode}}' "$NAME" 2>/dev/null)
  if curl -sf -o /dev/null "localhost:${PORT}/health"; then
    log "UP: $st (waited ${waited}s)"
    log "record it: bash recipe/run-log.sh --container $NAME --stage serve"
  else
    log "DIED: $st — failure signature:"
    docker logs --tail 40 "$NAME" 2>&1 | tail -40
    log "record it: bash recipe/run-log.sh --container $NAME --stage serve"
    exit 1
  fi
}

# Verify the EFFECT (P4): the model must be listed, and by default one real 1024x1024 render
# must come back as a valid PNG (GEN_VERIFY_IMAGE=0 to skip).
verify(){
  local models; models=$(curl -sf "localhost:${PORT}/v1/models" || true)
  echo "$models" | grep -q "$SERVED_MODEL" \
    && log "model listed: $SERVED_MODEL" \
    || die "/v1/models does not list $SERVED_MODEL: $models"
  if [ "$GEN_VERIFY_IMAGE" = 1 ]; then
    log "rendering smoke image 1024x1024 (~20 s at measured 2.7 it/s x 50 steps)..."
    curl -sf --max-time 900 "localhost:${PORT}/v1/images/generations" \
      -H 'Content-Type: application/json' \
      -d "{\"model\": \"$SERVED_MODEL\", \"prompt\": \"a red apple on a wooden table, studio light\", \"n\": 1, \"size\": \"1024x1024\", \"response_format\": \"b64_json\", \"seed\": 7}" \
      -o /var/tmp/qwen-image21-verify-response.json || die "generation request failed"
    python3 - <<'PY' || die "smoke image FAILED verification"
import base64, json
d = json.load(open("/var/tmp/qwen-image21-verify-response.json"))
b64 = d["data"][0]["b64_json"]
raw = base64.b64decode(b64)
open("/var/tmp/qwen-image-21-verify.png", "wb").write(raw)
assert raw[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
assert len(raw) > 10_000, f"PNG too small: {len(raw)} bytes"
print(f"VERIFY: OK — /var/tmp/qwen-image-21-verify.png ({len(raw)} bytes)")
PY
  else
    log "--verify passed (metadata only). For a render smoke test: GEN_VERIFY_IMAGE=1 $0 --verify"
  fi
}

logs(){ docker logs -f "$NAME"; }

status(){
  echo "container: $(docker inspect -f '{{.State.Status}} exit={{.State.ExitCode}}' "$NAME" 2>/dev/null || echo "not found")"
  echo "--- GPU procs (co-located expect bge-m3 EngineCore + ours on GPU $GPU_ID) ---"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader 2>/dev/null
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
  if curl -sf -o /dev/null "localhost:${PORT}/health"; then echo "qwen-image-21 http: UP on $PORT"; else echo "qwen-image-21 http: down on $PORT"; fi
  if curl -sf -o /dev/null "localhost:8100/health"; then echo "bge-m3     http: UP on 8100 (co-located serve unaffected)"; else echo "bge-m3     http: DOWN on 8100 — investigate!"; fi
  echo "--- last 5 log lines ---"
  docker logs --tail 5 "$NAME" 2>&1 || true
}

case "${1:---help}" in
  --check)  check_image; check_runtime; check_model_present ;;
  --serve)  check_image; check_runtime; check_model_present; require_gpu_headroom; require_host_ram; require_no_container; launch ;;
  --wait)   wait_serve ;;
  --verify) verify ;;
  --logs)   logs ;;
  --status) status ;;
  --stop)   docker rm -f "$NAME" >/dev/null 2>&1 && log "stopped ($NAME removed)" || log "$NAME not running"
            log "record the attempt: bash recipe/run-log.sh --container $NAME --stage serve" ;;
  *) cat <<EOF
usage: $0 --check | --serve | --wait | --verify | --logs | --status | --stop | --push
env: IMAGE NAME PORT GPU_ID SERVED_MODEL EXTRA_ARGS GPU_FREE_MIB_MIN
     HOST_RAM_AVAIL_GIB_MIN WAIT_TIMEOUT GEN_VERIFY_IMAGE SERVE_LOG
     GPU_ID=0 — co-located with bge-m3-serve (:8100) by design; port 8102.
     IMAGE must register QwenImage21Pipeline (:minimax-h3-image does; :qwen-image21 does NOT).
no --dummy: vLLM-Omni diffusion has no dummy-weight path; --check is the cheap gate.
see recipe/QWEN-IMAGE-21-RECIPE.md for the staged plan and request examples
EOF
  ;;
esac
