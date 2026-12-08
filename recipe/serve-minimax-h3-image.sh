#!/bin/bash
# serve-minimax-h3-image.sh — staged launcher for MiniMaxAI/MiniMax-H3-Image (vLLM-Omni diffusion serve).
#
# MiniMax-H3-Image: MiniMax's open-weight T2I + image-edit DiT (33.1B dense single-stream, bf16 66.3 GB),
# Qwen3-VL-32B text encoder (bf16 ~66 GB, bundled in-repo under text_encoder/), FP32 image VAE (2.34 GB),
# fused per-step PDD heads (12 MB). Distilled to 6 steps, no CFG. API: POST /v1/images/generations
# (JSON, size WIDTHxHEIGHT, response_format b64_json) and /v1/images/edits (multipart).
#
# Why vLLM-Omni + DLO on this box:
#   - Full bf16 residency (DiT+TE) needs ~135 GiB — impossible on one 72 GB card.
#   - The recipe's single-GPU layerwise-offload profile (DLO) peaks at 14.7 GiB VRAM (H200-measured)
#     and keeps ~124 GiB of weights in PINNED HOST RAM, streaming per layer over PCIe.
#     Host has 864 GiB available -> fine. GPU0 has ~71 GB free next to bge-m3 (1.9 GiB) -> fine.
#   - Co-located with bge-m3-serve ON PURPOSE (user request 2026-12-08): GPU_ID=0, port 8101 (bge-m3 :8100).
#     Exclusivity gate is therefore a HEADROOM gate (GPU_FREE_MIB_MIN), not a "GPU must be empty" gate.
#   - Verified path: vllm-project/vllm-omni recipe recipes/MiniMaxAI/MiniMax-H3-Image + the community
#     single-RTX-4090 DLO report (recipes/.../MiniMax-H3-Image-4090.md), image vllm/vllm-omni:minimax-h3-image.
#
# Known startup trap (4090 report): older omni builds raise
#   ValueError: model_index.json loads text_encoder from 'MiniMaxAI/MiniMax-H3', but ... also has text_encoder/
# Fix (if hit): back up model_index.json, remove the THIRD text_encoder array entry (the one with
# pretrained_model_name_or_path/subfolder/variant/revision), keep the first two, validate with
# python3 -m json.tool. Current upstream prefers the bundled text_encoder/ automatically.
# --check prints the text_encoder entries so you know BEFORE launching whether the trap applies.
#
# Dead ends ruled out here:
#   - local vllm/vllm-omni:qwen-image21 image: vLLM 0.29.0 — too old (needs >= 0.33.0 + omni H3 support).
#   - unsloth GGUF path (stable-diffusion.cpp): valid alternative, needs VAE + Qwen3-VL TE GGUF downloads
#     and an sd.cpp build with CUDA >= 12.8 (host nvcc is 12.4 — cannot target sm_120). Not taken.
#
# P12 note: official vllm/vllm-omni image + vendor bf16 weights — compliant. (The GGUF the user first
# asked about is a third-party quant; vLLM-Omni cannot load GGUF at all.)
#
# Stages: --check (CPU-only) -> --serve (real load; no dummy path exists for omni diffusion) -> --wait
#         -> --verify. Record every attempt: bash recipe/run-log.sh --container minimax-h3-image-serve --stage serve
set -u
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Stage 5 — publish this recipe into its model dir (run.sh + pensive.metadata) for the
# e2e serving workflow. Idempotent; facts live in recipe/push-to-pensive.sh.
if [ "${1:-}" = "--push" ]; then exec bash "$REPO_DIR/recipe/push-to-pensive.sh" --from-launcher "${BASH_SOURCE[0]}"; fi

MODEL="${MODEL:-/trunk/ai/huggingface/models/MiniMaxAI/MiniMax-H3-Image}"
IMAGE="${IMAGE:-vllm/vllm-omni:minimax-h3-image}"
NAME="${NAME:-minimax-h3-image-serve}"
PORT="${PORT:-8101}"                      # 8099 qwen4-fp8, 8100 bge-m3
GPU_ID="${GPU_ID:-0}"                     # co-located with bge-m3-serve (user directive 2026-12-08)
SERVED_MODEL="${SERVED_MODEL:-h3-image}"
DLO_MODE="${DLO_MODE:-layer}"             # diffusion layerwise offload
DLO_COMPONENTS="${DLO_COMPONENTS:-dit,text_encoder}"   # both components offloaded = 14.7 GiB peak profile
EXTRA_ARGS="${EXTRA_ARGS:-}"
SERVE_LOG="${SERVE_LOG:-/var/tmp/serve-minimax-h3-image.log}"
GPU_FREE_MIB_MIN="${GPU_FREE_MIB_MIN:-20000}"   # DLO peak ~15 GiB + margin; bge-m3 keeps its 1.9 GiB
HOST_RAM_AVAIL_GIB_MIN="${HOST_RAM_AVAIL_GIB_MIN:-160}" # ~124 GiB pinned weights + overhead
WAIT_TIMEOUT="${WAIT_TIMEOUT:-3600}"
GEN_VERIFY_IMAGE="${GEN_VERIFY_IMAGE:-0}" # 1 = --verify also renders one 1024x1024 smoke image

log(){ echo "[h3-image] $*"; }
die(){ log "ERROR: $*"; exit 1; }

check_image(){
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE missing — docker pull $IMAGE"
  log "image OK: $IMAGE"
}

# Stage 0 — CPU-only assertions inside the image: vllm >= 0.33, vllm_omni present with MiniMax-H3
# model code, vllm CLI on PATH. No GPU, no driver needed.
check_runtime(){
  docker run --rm --entrypoint bash "$IMAGE" -c '
    set -e
    python3 - <<PY
import vllm
v = tuple(int(x) for x in vllm.__version__.split(".")[:2])
assert v >= (0, 33), f"vllm {vllm.__version__} too old — need >= 0.33.0 for MiniMax-H3-Image"
print("vllm", vllm.__version__, "OK (>= 0.33)")
PY
    command -v vllm >/dev/null || { echo "FATAL: vllm CLI not on PATH"; exit 1; }
    d=$(python3 -c "import vllm_omni, os; print(os.path.dirname(vllm_omni.__file__))" 2>/dev/null || echo /opt/vllm-omni/vllm_omni)
    [ -d "$d" ] || { echo "FATAL: vllm_omni package not found"; exit 1; }
    hits=$(grep -rli "minimax" "$d" 2>/dev/null | head -5)
    [ -n "$hits" ] || { echo "FATAL: no minimax support found under $d"; exit 1; }
    echo "vllm_omni at $d; minimax files:"; echo "$hits"
  ' || die "stage-0 assertions failed inside $IMAGE"
  log "runtime OK (CPU-only check)"
}

# Stage 0.5 — model presence: shard COUNTS + the VAE/heads byte sizes (B1 convention: counts and
# sizes, never "the download exited 0").
check_model_present(){
  local n_te n_tr f
  for f in model_index.json pdd_config.json pdd_fused_heads.safetensors \
           transformer/config.json transformer/model.safetensors.index.json \
           text_encoder/config.json text_encoder/model.safetensors.index.json \
           vae/config.json vae/diffusion_pytorch_model.safetensors; do
    [ -f "$MODEL/$f" ] || die "missing $MODEL/$f (incomplete download? re-run /tmp/opencode/dl_h3image.py)"
  done
  n_tr=$(find "$MODEL/transformer" -name 'model-*.safetensors' | wc -l)
  n_te=$(find "$MODEL/text_encoder" -name 'model-*.safetensors' | wc -l)
  [ "$n_tr" -eq 12 ] || die "transformer shards: want 12, got $n_tr"
  [ "$n_te" -eq 14 ] || die "text_encoder shards: want 14, got $n_te"
  local vsz; vsz=$(stat -c %s "$MODEL/vae/diffusion_pytorch_model.safetensors")
  [ "$vsz" -eq 2336964672 ] || die "vae safetensors size $vsz != 2336964672 (truncated?)"
  local psz; psz=$(stat -c %s "$MODEL/pdd_fused_heads.safetensors")
  [ "$psz" -eq 12388808 ] || die "pdd_fused_heads size $psz != 12388808 (truncated?)"
  log "model OK: $MODEL (12 DiT shards, 14 TE shards, VAE + heads exact-size)"
}

# Tell the operator whether the known model_index.json TE-conflict trap applies to THIS download.
check_model_index_te(){
  python3 - <<PY
import json
mi = json.load(open("$MODEL/model_index.json"))
te = mi.get("text_encoder")
print("model_index.json text_encoder entries:", json.dumps(te)[:400])
if isinstance(te, list) and any(isinstance(e, dict) and e.get("pretrained_model_name_or_path") for e in te):
    print("NOTE: a remote text_encoder source is present alongside local text_encoder/ —")
    print("      if the server dies with ValueError ... loads text_encoder from 'MiniMaxAI/MiniMax-H3' ...")
    print("      apply the 4090-recipe workaround: remove that third entry (backup first).")
PY
}

require_gpu_headroom(){
  local used free
  read -r used free < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g="$GPU_ID" '$1==g{print $2, 73415-$2}')
  [ -n "${used:-}" ] || die "GPU $GPU_ID not visible to nvidia-smi"
  [ "$free" -ge "$GPU_FREE_MIB_MIN" ] || die "GPU $GPU_ID has only ${free} MiB free — DLO profile needs >= ${GPU_FREE_MIB_MIN} MiB. Stop something, or co-locate elsewhere (GPU_ID=...)."
  log "GPU $GPU_ID headroom OK (${used} MiB used incl. co-located serves, ${free} MiB free, need >= ${GPU_FREE_MIB_MIN})"
}

require_host_ram(){
  local avail_gib
  avail_gib=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1024 / 1024 ))
  [ "$avail_gib" -ge "$HOST_RAM_AVAIL_GIB_MIN" ] || die "only ${avail_gib} GiB host RAM available — DLO pins ~124 GiB of weights; need >= ${HOST_RAM_AVAIL_GIB_MIN} GiB (free -h; numactl -H)"
  log "host RAM OK (${avail_gib} GiB available, DLO pins ~124 GiB)"
}

require_no_container(){
  docker inspect "$NAME" >/dev/null 2>&1 && die "container $NAME exists — $0 --stop first"
  log "no existing $NAME container"
}

launch(){
  local dlo_json="{\"mode\":\"$DLO_MODE\",\"components\":[\"${DLO_COMPONENTS//,/\",\"}\"]}"
  log "launch: GPU $GPU_ID, port $PORT, DLO=$dlo_json, served-model=$SERVED_MODEL"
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
      --diffusion-offload-config "$dlo_json" \
      --served-model-name "$SERVED_MODEL" \
      --host 0.0.0.0 --port 8000 \
      $EXTRA_ARGS \
    >"$SERVE_LOG" 2>&1 || die "docker run failed — see $SERVE_LOG (holds only the container ID on success; real output: docker logs -f $NAME)"
  log "container $NAME started on port $PORT — real output: docker logs -f $NAME"
  log "cold start streams ~135 GB (ZFS) into ~124 GiB pinned RAM: expect many minutes. next: $0 --wait"
  log "record the attempt: bash recipe/run-log.sh --container $NAME --stage serve"
}

wait_serve(){
  local waited=0
  log "waiting for port $PORT (bind) / container death / timeout(${WAIT_TIMEOUT}s)..."
  until curl -sf -o /dev/null "localhost:${PORT}/health" 2>/dev/null \
     || [ "$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null)" != "running" ]; do
    sleep 10; waited=$((waited+10))
    [ $((waited % 120)) -eq 0 ] && log "still waiting (${waited}s) — $(docker logs "$NAME" 2>&1 | tail -1 | cut -c1-140)"
    [ "$waited" -ge "$WAIT_TIMEOUT" ] && { log "TIMEOUT after ${waited}s"; docker logs --tail 30 "$NAME" 2>&1; exit 1; }
  done
  local st; st=$(docker inspect -f 'status={{.State.Status}} exit={{.State.ExitCode}}' "$NAME" 2>/dev/null)
  if curl -sf -o /dev/null "localhost:${PORT}/health"; then
    log "UP: $st (waited ${waited}s)"
    log "record it: bash recipe/run-log.sh --container $NAME --stage serve"
  else
    log "DIED: $st — failure signature:"
    docker logs --tail 40 "$NAME" 2>&1 | tail -40
    log "if the signature is the model_index.json text_encoder conflict, see this file's header for the documented fix."
    log "record it: bash recipe/run-log.sh --container $NAME --stage serve"
    exit 1
  fi
}

# Verify the EFFECT (P4): the model must be listed, and with GEN_VERIFY_IMAGE=1 one real
# 1024x1024 render must come back as a valid PNG.
verify(){
  local models; models=$(curl -sf "localhost:${PORT}/v1/models" || true)
  echo "$models" | grep -q "$SERVED_MODEL" \
    && log "model listed: $SERVED_MODEL" \
    || die "/v1/models does not list $SERVED_MODEL: $models"
  if [ "$GEN_VERIFY_IMAGE" = 1 ]; then
    log "rendering smoke image 1024x1024 (one request, may take minutes on DLO)..."
    curl -sf --max-time 1800 "localhost:${PORT}/v1/images/generations" \
      -H 'Content-Type: application/json' \
      -d "{\"model\": \"$SERVED_MODEL\", \"prompt\": \"a red apple on a wooden table, studio light\", \"n\": 1, \"size\": \"1024x1024\", \"response_format\": \"b64_json\", \"seed\": 7}" \
      -o /var/tmp/h3-verify-response.json || die "generation request failed"
    python3 - <<'PY' || die "smoke image FAILED verification"
import base64, json, sys
d = json.load(open("/var/tmp/h3-verify-response.json"))
b64 = d["data"][0]["b64_json"]
raw = base64.b64decode(b64)
open("/var/tmp/minimax-h3-verify.png", "wb").write(raw)
assert raw[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
assert len(raw) > 10_000, f"PNG too small: {len(raw)} bytes"
print(f"VERIFY: OK — /var/tmp/minimax-h3-verify.png ({len(raw)} bytes)")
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
  if curl -sf -o /dev/null "localhost:${PORT}/health"; then echo "h3-image http: UP on $PORT"; else echo "h3-image http: down on $PORT"; fi
  if curl -sf -o /dev/null "localhost:8100/health"; then echo "bge-m3  http: UP on 8100 (co-located serve unaffected)"; else echo "bge-m3  http: DOWN on 8100 — investigate!"; fi
  echo "--- last 5 log lines ---"
  docker logs --tail 5 "$NAME" 2>&1 || true
}

case "${1:---help}" in
  --check)  check_image; check_runtime; check_model_present; check_model_index_te ;;
  --serve)  check_image; check_runtime; check_model_present; require_gpu_headroom; require_host_ram; require_no_container; launch ;;
  --wait)   wait_serve ;;
  --verify) verify ;;
  --logs)   logs ;;
  --status) status ;;
  --stop)   docker rm -f "$NAME" >/dev/null 2>&1 && log "stopped ($NAME removed)" || log "$NAME not running"
            log "record the attempt: bash recipe/run-log.sh --container $NAME --stage serve" ;;
  *) cat <<EOF
usage: $0 --check | --serve | --wait | --verify | --logs | --status | --stop | --push
env: IMAGE NAME PORT GPU_ID SERVED_MODEL DLO_MODE DLO_COMPONENTS EXTRA_ARGS
     GPU_FREE_MIB_MIN HOST_RAM_AVAIL_GIB_MIN WAIT_TIMEOUT GEN_VERIFY_IMAGE SERVE_LOG
     GPU_ID=0 — co-located with bge-m3-serve (:8100) ON PURPOSE; port 8101.
no --dummy: vLLM-Omni diffusion has no dummy-weight path; --check is the cheap gate.
see recipe/MINIMAX-H3-IMAGE-RECIPE.md for the staged plan and request examples
EOF
  ;;
esac