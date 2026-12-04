#!/bin/bash
# serve-deepseek-v41-flash.sh
# Launcher for deepseek-ai/DeepSeek-V4.1-Flash (510 GB on disk: FP8 dense + FP4-expert hybrid,
# 763B params = 552B backbone + 196B Engram lookup tables, MIT).
# See recipe/DEEPSEEK-V41-FLASH-RECIPE.md for the staged plan and fit math.
#
# Stages: --check (CPU-only, no GPU) -> --dummy (no real weights) -> --serve (real 510 GB load).
#
# Runtime: OFFICIAL vllm/vllm-openai:v0.31.0-cu129 (pulled 2026-10-12). P7-verified: the registry
# contains DeepseekV41ForCausalLM AND DSparkV41DraftModel; spec method for this model is
# "dspark" (NOT "mtp" — vLLM explicitly rejects mtp for deepseek_v41: the draft stages ship in
# the target checkpoint under mtp.*). num_speculative_tokens defaults to n_predict=3 when unset.
# The old patched image (vllm/vllm-openai:qwen38-flash-next-patched, 0.1.dev20073) has NO
# DeepSeek support at all — do not point IMAGE= at it.
#
# 2026-10-13 (R-043): the STOCK v0.31.0-cu129 image crashes every serve launch on a
# multimodal model — `import torchcodec` raises OSError (the bundled wheel is a cu13 build;
# it needs versioned libcudart.so.13 / libnvrtc.so.13 symbols that a cu12.9 image cannot
# provide; a cu12->cu13 symlink fails on the versioned symbols — tested). vLLM's guards
# catch only (ImportError, RuntimeError), so the OSError leaks through the
# vllm.multimodal import chain. Default IMAGE is now vllm/vllm-openai:v0.31.0-cu129-tcfix
# = stock + 3-line guard patch (torchcodec degrades: audio->soundfile/pyav, video loses
# the torchcodec decoder; IMAGE decoding is PIL and unaffected). Rebuild:
#   bash recipe/build-v41flash-image.sh
# Alternative (untested here): vllm/vllm-openai:cu134-nightly (official cu13.4, 2026-10-12)
# — the cu13 torchcodec should match a cu13 runtime; use if audio/video input matters.
#
# VRAM math (recipe §2): 510 GB weights vs ~128 GB usable (2x72 @ util 0.92) -> ~382 GB offload
# -> ~200 GB/worker at TP2 (auto-resolved below). Host RAM 751 GiB live (898 nameplate) — fits
# with headroom. MoE H2D stream ~124 MB/token aggregate (7 active experts x FP4) -> NOT the
# bottleneck at ~10 GB/s H2D. Expect comm-bound decode ~20-45 tok/s [inferred] — MEASURE.
#
# KNOWN BOX QUIRKS baked in (P3 — never hand-copy a launch command):
#   NCCL_P2P_DISABLE=1             no NVLink; P2P writes silently discarded on this board
#                                  (R-038 integrity gate, 2026-10-06) — correctness guard,
#                                  never lift to "test throughput".
#   --disable-custom-all-reduce    CUSTOM all-reduce CUDA error on sm_120 (PYNCCL fallback).
#   NCCL_CUMEM_HOST_ENABLE=auto    memory-less-NUMA-node guard, probed every launch (P1/P3).
#   --max-parallel-loading-workers 1 + spawn: burst reduction on a load-fragile box.
#   --network note: this serve container needs NO outbound net (weights are local), so the
#     broken bridge DNS (2026-10-12: Docker's built-in DNS -> 8.8.8.8, blocked on this tailnet)
#     does not affect it. Only egress-needing containers (downloader) need --network host.
#
# Usage:
#   bash serve-deepseek-v41-flash.sh --check      # stage 0: CPU-only runtime assertions
#   bash serve-deepseek-v41-flash.sh --dummy      # stage 1: --load-format dummy (GPU window)
#   bash serve-deepseek-v41-flash.sh --serve      # stage 2: real load (GPU window, ~30-60 min)
#   bash serve-deepseek-v41-flash.sh --wait       # poll until :$PORT binds or container dies
#   bash serve-deepseek-v41-flash.sh --logs       # docker logs -f (the real runtime output)
#   bash serve-deepseek-v41-flash.sh --status     # never mutates
#   bash serve-deepseek-v41-flash.sh --stop       # idempotent
#   (start/restart aliases: --start, --restart — same as --serve/--dummy path)
# Env overrides:
#   MODEL  /trunk/ai/huggingface/models/deepseek-ai/DeepSeek-V4.1-Flash
#   IMAGE  vllm/vllm-openai:v0.31.0-cu129
#   NAME   deepseek-v41-flash-serve    PORT 8094
#   TP=2 PP=1                          (TP*PP must be 2)
#   CPU_OFFLOAD_GB=                    empty = auto-resolve by TP (TP2 -> 200, TP1 -> 440),
#                                      per-worker --cpu-offload-gb
#   MAX_MODEL_LEN=65536                raise after reading the Stage-2 "GPU KV cache size" line
#                                      (890 B/tok FP4 per card vs ~80 KB/tok bf16 fallback changes
#                                      what fits — read the log, don't assume)
#   MAX_NUM_SEQS=1  GPU_MEM_UTIL=0.92  ENFORCE_EAGER=1 (stage-2 conservative; 0 = stage-3 lever 1)
#   SPEC_METHOD=""                     set "dspark" for the built-in speculative decoder
#                                      (stage-3 lever 2; "mtp" is REJECTED for this model)
#   SPEC_TOKENS=3                      dspark n_predict=3; must divide/be consistent with it
#   LOAD_FORMAT=auto                   "dummy" for stage 1 (also forced by --dummy)
#   GPU_POWER_CAP=250                  nvidia-smi -pl (needs root; warn-only readback, P4)
#   NCCL_CUMEM_HOST_ENABLE=auto|0|1
#   BIND_HOST="" / API_KEY=""          same conventions as the Qwen launchers
#   WAIT_TIMEOUT=3600                  --wait deadline (s); 510 GB cold load can exceed 30 min
#
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Stage 5 — publish this recipe into its model dir (run.sh + pensive.metadata) for the
# e2e serving workflow. Idempotent; facts live in recipe/push-to-pensive.sh.
if [ "${1:-}" = "--push" ]; then exec bash "$REPO_DIR/recipe/push-to-pensive.sh" --from-launcher "${BASH_SOURCE[0]}"; fi

MODEL="${MODEL:-/trunk/ai/huggingface/models/deepseek-ai/DeepSeek-V4.1-Flash}"
IMAGE="${IMAGE:-vllm/vllm-openai:v0.31.0-cu129-tcfix}"
NAME="${NAME:-deepseek-v41-flash-serve}"
PORT="${PORT:-8094}"
SERVED_MODEL="${SERVED_MODEL:-deepseek-ai/DeepSeek-V4.1-Flash}"
GPU_POWER_CAP="${GPU_POWER_CAP:-250}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
ENFORCE_EAGER="${ENFORCE_EAGER:-1}"
CPU_OFFLOAD_GB="${CPU_OFFLOAD_GB:-}"
KV_OFFLOADING_SIZE="${KV_OFFLOADING_SIZE:-0}"
KV_OFFLOADING_BACKEND="${KV_OFFLOADING_BACKEND:-native}"
LOAD_FORMAT="${LOAD_FORMAT:-auto}"
NCCL_CUMEM_HOST_ENABLE="${NCCL_CUMEM_HOST_ENABLE:-auto}"
TP="${TP:-2}"
PP="${PP:-1}"
SPEC_METHOD="${SPEC_METHOD:-}"
SPEC_TOKENS="${SPEC_TOKENS:-3}"
SERVE_LOG="${SERVE_LOG:-/var/tmp/serve-deepseek-v41-flash.log}"
BIND_HOST="${BIND_HOST:-}"
API_KEY="${API_KEY:-}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-3600}"
# Other launchers that can hold the GPUs (exclusivity gate).
PEERS="deepseek-v41-flash-nvfp4-serve qwen38-flash-serve qwen38-fp8-serve qwen38-fp8-seqs2-serve glm53-flash-serve glm53-flash-kt-serve"

log(){ echo "[v41flash] $*"; }
die(){ log "ERROR: $*"; exit 1; }

check_image(){
  if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    return 0
  fi
  case "$IMAGE" in
    *-tcfix)
      die "local build $IMAGE missing — build it first: bash recipe/build-v41flash-image.sh
(or override IMAGE=vllm/vllm-openai:v0.31.0-cu129, which crashes on the multimodal import — see header R-043 note)"
      ;;
  esac
  log "image $IMAGE missing — pulling official image (P12: official image, no local build needed)"
  docker pull "$IMAGE" || die "pull failed for $IMAGE"
}

check_runtime(){
  # Stage 0: CPU-only, no GPU, no weights needed. Runs INSIDE the image so it validates the exact
  # runtime we will serve with. Safe while other serves run (no --gpus).
  log "stage 0: runtime assertions in $IMAGE (CPU-only, no GPU)"
  local mount=()
  [ -d "$MODEL" ] && mount+=(-v "$MODEL":/model:ro)
  MODEL="/model" docker run --rm --entrypoint python3 "${mount[@]}" "$IMAGE" -c '
import os, vllm
print("vllm version:", getattr(vllm, "__version__", "?"))
ok = True
# NOTE: direct `from vllm.model_executor.models import DeepseekV41ForCausalLM` does NOT work in
# v0.31.0 — the model classes are lazily registered, not exported from the package __init__.
# The correct gate is the registry lookup (P7: falsify the arch-support assumption cheaply).
from vllm.model_executor.models import registry
archs = set(registry.ModelRegistry.get_supported_archs())
if "DeepseekV41ForCausalLM" in archs:
    print("ARCH_OK: DeepseekV41ForCausalLM registered")
else:
    ok = False; print("ARCH_FAIL: DeepseekV41ForCausalLM not in registry (image too old for deepseek_v41?)")
if "DSparkV41DraftModel" in archs:
    print("DSPARK_OK: DSparkV41DraftModel registered (spec method \"dspark\")")
else:
    print("DSPARK_NOTE: DSparkV41DraftModel not registered (spec decode unavailable; base model may still serve)")
path = os.environ.get("MODEL", "/model")
idx = os.path.join(path, "model.safetensors.index.json")
if os.path.exists(os.path.join(path, "config.json")) and os.path.exists(idx):
    from vllm.config import ModelConfig
    try:
        mc = ModelConfig(model=path, trust_remote_code=False)
        # v0.31.0: ModelConfig exposes .architecture (str) / .architectures (list), not .model_arch
        arch = getattr(mc, "architecture", None) or (mc.architectures[0] if getattr(mc, "architectures", None) else "?")
        print("MODELCONFIG_OK | arch:", arch, "| quant:", mc.quantization, "| dtype:", mc.dtype)
    except Exception as e:
        ok = False; print("MODELCONFIG_FAIL:", type(e).__name__, str(e)[:400])
elif os.path.exists(os.path.join(path, "config.json")):
    print("NOTE: config.json present but weight index missing — full config validation waits for the download")
    # P-C / R-043: this model is multimodal, so the serve path imports the multimodal media
    # modules. On the stock v0.31.0-cu129 image that import raises OSError (torchcodec cu13
    # mismatch); the tcfix image degrades it to None. Assert it here so --check catches it.
    import vllm.multimodal.media.audio  # noqa: F401
    print("MULTIMODAL_IMPORT_OK (torchcodec guard works on this image)")
else:
    print("NOTE: no config.json at", path, "(weights incomplete?)")
import sys; sys.exit(0 if ok else 1)
' 2>&1 | grep -avE '^WARNING|^.*Warning'
  [ "${PIPESTATUS[0]}" = "0" ] && log "stage 0: PASS" || die "stage 0 FAILED (see output above)"
}

check_model_present(){
  # $1 = config (dummy stage) | all (real load)
  [ -d "$MODEL" ] || die "model dir missing: $MODEL (download in progress? check /var/tmp/hf-v41flash-retry.log)"
  [ -f "$MODEL/config.json" ] || die "config.json missing in $MODEL"
  if [ "$1" = "all" ]; then
    local n expect
    [ -f "$MODEL/model.safetensors.index.json" ] || die "model.safetensors.index.json missing — download incomplete"
    expect=$(python3 -c "import json;print(len(set(json.load(open('$MODEL/model.safetensors.index.json'))['weight_map'].values())))" 2>/dev/null || echo 0)
    n=$(find "$MODEL" -maxdepth 1 -name '*.safetensors' | wc -l)
    if [ "$expect" -gt 0 ] && [ "$n" -ne "$expect" ]; then
      die "shard count mismatch: $n on disk, index expects $expect. Resume with:
  docker run --rm --network host -v /trunk/ai:/trunk/ai -v $REPO_DIR:/repo:ro \
    -e HF_TOKEN_FILE=/trunk/ai/scripts/HF_TOKEN --entrypoint python3 $IMAGE \
    /repo/recipe/hf_bulk_download_v3.py deepseek-ai/DeepSeek-V4.1-Flash"
    fi
    log "model present: $n shards in $MODEL"
  else
    log "config.json present (dummy stage)"
  fi
}

require_gpus_free(){
  for other in $PEERS; do
    if docker ps --filter name="$other" --format '{{.Names}}' | grep -q "$other"; then
      die "$other is running (owns VRAM). Stop it first (user call — it may have active clients)."
    fi
  done
}

resolve_offload_gb(){
  if [ -n "$CPU_OFFLOAD_GB" ]; then
    log "CPU_OFFLOAD_GB explicitly set to $CPU_OFFLOAD_GB (per worker)"
    return 0
  fi
  case "$TP" in
    1) CPU_OFFLOAD_GB=440 ;;
    2) CPU_OFFLOAD_GB=200 ;;
    *) die "auto CPU_OFFLOAD_GB undefined for TP=$TP — set CPU_OFFLOAD_GB explicitly (per worker)" ;;
  esac
  log "auto-resolved CPU_OFFLOAD_GB=$CPU_OFFLOAD_GB per worker (TP=$TP, ~$(( CPU_OFFLOAD_GB * TP )) GB host total)"
}

arm_capture(){
  if [ "${1:-}" = "--no-capture" ]; then log "skipping capture"; return 0; fi
  local cap="powertrip-capture"
  if docker ps --filter name="$cap" --format '{{.Names}}' | grep -q "$cap"; then
    log "capture already running ($cap)"
  else
    log "starting capture ($cap)"
    bash "$REPO_DIR/run-powertrip-capture.sh" start || log "warn: capture start failed (continuing)"
  fi
}

arm_edac_watch(){
  if [ "${1:-}" = "--no-edac" ]; then log "skipping EDAC CE watch"; return 0; fi
  if pgrep -f "edac-ce-watch.sh" >/dev/null 2>&1; then
    log "EDAC CE watch already running"
  else
    log "arming EDAC CE watch"
    nohup bash "$REPO_DIR/recipe/edac-ce-watch.sh" >/var/tmp/edac-ce-watch.out 2>&1 &
  fi
}

apply_power_cap(){
  log "setting GPU power cap to ${GPU_POWER_CAP} W (nvidia-smi -pl)"
  nvidia-smi --query-gpu=index --format=csv,noheader,nounits | while read -r i; do
    nvidia-smi -pl "$GPU_POWER_CAP" -i "$i" >/dev/null 2>&1 || log "warn: cap command failed on gpu $i (needs root — apply manually if you want the margin)"
  done
  while IFS=, read -r i limit; do
    i="$(echo "$i" | tr -d ' ')"; limit="$(echo "$limit" | tr -d ' ')"
    limit_int="${limit%%.*}"
    if [ -n "$limit_int" ] && [ "$limit_int" -gt "$GPU_POWER_CAP" ] 2>/dev/null; then
      log "*** WARNING: gpu $i power limit is ${limit} W, NOT the requested ${GPU_POWER_CAP} W cap — cap did not apply ***"
    fi
  done < <(nvidia-smi --query-gpu=index,power.limit --format=csv,noheader,nounits)
}

check_capture_alive(){
  local capdir="/buffer/powertrip"
  local latest; latest="$(ls -t "$capdir"/klog-*.log 2>/dev/null | head -1)"
  if [ -z "$latest" ]; then
    log "WARNING: no klog-*.log found under $capdir — capture may not be writing"
    return 0
  fi
  local age; age=$(( $(date +%s) - $(stat -c %Y "$latest" 2>/dev/null || echo 0) ))
  if [ "$age" -gt 60 ]; then
    log "WARNING: $latest last wrote ${age}s ago — capture may have gone quiet"
  else
    log "capture alive: $latest updated ${age}s ago"
  fi
}

check_numa_topology(){
  # Same guard as the Qwen/GLM launchers: a GPU whose local NUMA node has 0 MB memory segfaults
  # NCCL's cuMemHostEnable probe unless forced off. Probed fresh every launch (P1/P3) — the board
  # changed 2026-10-06 and NUMA layout has shifted before; never hardcode.
  log "NUMA topology check (GPU-local node memory):"
  local empty_gpu_node=0
  local busid sysbus node mem_kb mem_mb
  while IFS=, read -r busid; do
    busid="$(echo "$busid" | tr -d ' \r')"
    [ -z "$busid" ] && continue
    sysbus="$(echo "${busid/#0000/}" | tr 'A-Z' 'a-z')"
    node="$(cat "/sys/bus/pci/devices/${sysbus}/numa_node" 2>/dev/null)"
    if [ -z "$node" ] || [ "$node" -lt 0 ] 2>/dev/null; then
      log "  gpu $busid: no NUMA affinity reported (numa_node=$node)"
      continue
    fi
    mem_kb="$(awk '/MemTotal/{print $4}' "/sys/devices/system/node/node${node}/meminfo" 2>/dev/null)"
    mem_kb="${mem_kb:-0}"
    mem_mb=$(( mem_kb / 1024 ))
    log "  gpu $busid -> numa node $node (${mem_mb} MB local memory)"
    if [ "$mem_mb" -eq 0 ]; then
      log "  WARNING: gpu $busid's local NUMA node $node is memory-less (0 MB)"
      empty_gpu_node=1
    fi
  done < <(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader)

  case "$NCCL_CUMEM_HOST_ENABLE" in
    auto)
      if [ "$empty_gpu_node" = "1" ]; then
        RESOLVED_CUMEM_HOST_ENABLE=0
        log "-> memory-less GPU-local NUMA node detected; forcing NCCL_CUMEM_HOST_ENABLE=0"
      else
        RESOLVED_CUMEM_HOST_ENABLE=""
        log "-> all GPU-local NUMA nodes have memory; leaving NCCL_CUMEM_HOST_ENABLE at its default"
      fi
      ;;
    *)
      RESOLVED_CUMEM_HOST_ENABLE="$NCCL_CUMEM_HOST_ENABLE"
      log "-> NCCL_CUMEM_HOST_ENABLE explicitly overridden to $RESOLVED_CUMEM_HOST_ENABLE"
      ;;
  esac
}

drop_caches(){
  log "dropping page caches (reduce load-time RAM peak); needs root"
  sync && (echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || log "warn: drop_caches needs root (continuing)")
}

start_serve(){
  local extra=()
  [ "$ENFORCE_EAGER" = "1" ] && extra+=(--enforce-eager)
  [ "$LOAD_FORMAT" != "auto" ] && extra+=(--load-format "$LOAD_FORMAT")
  local offload_args=()
  if [ "${CPU_OFFLOAD_GB:-0}" != "0" ]; then
    offload_args+=(--cpu-offload-gb "$CPU_OFFLOAD_GB")
  fi
  if [ "${KV_OFFLOADING_SIZE:-0}" != "0" ]; then
    offload_args+=(--kv-offloading-size "$KV_OFFLOADING_SIZE" --kv-offloading-backend "$KV_OFFLOADING_BACKEND")
  fi
  local cumem_env=()
  if [ -n "${RESOLVED_CUMEM_HOST_ENABLE:-}" ]; then
    cumem_env+=(-e "NCCL_CUMEM_HOST_ENABLE=${RESOLVED_CUMEM_HOST_ENABLE}")
  fi
  local alloc_conf_env=()
  if [ "${KV_OFFLOADING_SIZE:-0}" = "0" ]; then
    alloc_conf_env+=(-e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
  else
    log "KV offload enabled: omitting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (incompatible with OffloadingConnector)"
  fi
  local spec_args=()
  if [ -n "$SPEC_METHOD" ]; then
    spec_args+=(--speculative-config "{\"method\":\"${SPEC_METHOD}\",\"num_speculative_tokens\":${SPEC_TOKENS}}")
  fi
  local api_args=()
  [ -n "$API_KEY" ] && api_args+=(--api-key "$API_KEY")
  local publish="$PORT:8000"
  [ -n "$BIND_HOST" ] && publish="$BIND_HOST:$PORT:8000"
  docker rm -f "$NAME" >/dev/null 2>&1
  log "launching $NAME (model=$MODEL, served=$SERVED_MODEL, TP=$TP PP=$PP, ctx=$MAX_MODEL_LEN, seqs=$MAX_NUM_SEQS, eager=$ENFORCE_EAGER, load_format=$LOAD_FORMAT, cpu_offload=${CPU_OFFLOAD_GB}GB/wkr, kv_offload=${KV_OFFLOADING_SIZE}GiB/${KV_OFFLOADING_BACKEND}, spec=${SPEC_METHOD:-none}/${SPEC_TOKENS}, NCCL_CUMEM_HOST_ENABLE=${RESOLVED_CUMEM_HOST_ENABLE:-<default>}, publish=${BIND_HOST:-<all-ifaces>}:${PORT}, auth=$([ -n "$API_KEY" ] && echo on || echo off))"
  nohup docker run -d --name "$NAME" \
    --gpus all --shm-size 16g --ipc=host \
    --cap-add SYS_PTRACE --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    -v "$MODEL":/model:ro -p "$publish" \
    -e NCCL_P2P_DISABLE=1 \
    -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
    "${alloc_conf_env[@]}" \
    "${cumem_env[@]}" \
    "$IMAGE" \
    /model --tensor-parallel-size "$TP" --pipeline-parallel-size "$PP" \
    --served-model-name "$SERVED_MODEL" \
    --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" --disable-custom-all-reduce \
    --max-parallel-loading-workers 1 \
    --host 0.0.0.0 \
    "${api_args[@]}" \
    "${offload_args[@]}" "${spec_args[@]}" "${extra[@]}" \
    > "$SERVE_LOG" 2>&1 &
  log "serve launching; log=$SERVE_LOG (docker run -d returns fast; real output: docker logs -f $NAME)"
}

wait_ready(){
  log "waiting up to ${WAIT_TIMEOUT}s for $NAME on :$PORT ..."
  local deadline=$(( $(date +%s) + WAIT_TIMEOUT ))
  while :; do
    if curl -sf -o /dev/null "http://localhost:$PORT/v1/models"; then
      log "READY: $NAME answering on :$PORT"
      return 0
    fi
    local state; state="$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null)"
    if [ "$state" != "running" ] && [ -n "$state" ]; then
      log "FATAL: container $NAME is $state (exit $(docker inspect -f '{{.State.ExitCode}}' "$NAME" 2>/dev/null)); tail of logs:"
      docker logs --tail 40 "$NAME" 2>&1
      log "record this attempt: bash recipe/run-log.sh --container $NAME --stage serve --note '...'"
      return 1
    fi
    [ "$(date +%s)" -ge "$deadline" ] && { log "TIMEOUT after ${WAIT_TIMEOUT}s (510 GB load is long — re-run --wait, the container keeps loading)"; return 1; }
    sleep 15
  done
}

status(){
  docker ps -a --filter name="$NAME" --format 'serve: {{.Names}} {{.Status}}'
  docker ps -a --filter name=powertrip-capture --format 'capture: {{.Names}} {{.Status}}'
  nvidia-smi --query-gpu=index,memory.used,power.draw --format=csv,noheader | sed 's/^/  gpu /'
  curl -s -o /dev/null -w '  http :'$PORT' -> %{http_code}\n' "http://localhost:$PORT/v1/models" --max-time 5 || true
}

ACTION="${1:---help}"
SKIP_CAP=""
SKIP_EDAC=""
for a in "$@"; do
  case "$a" in
    --no-capture) SKIP_CAP="--no-capture" ;;
    --no-edac)    SKIP_EDAC="--no-edac" ;;
  esac
done

case "$ACTION" in
  --check)
    check_image
    check_runtime
    check_model_present config
    ;;
  --dummy)
    check_image; check_model_present config; require_gpus_free
    LOAD_FORMAT="dummy"
    arm_capture "$SKIP_CAP"; arm_edac_watch "$SKIP_EDAC"
    apply_power_cap; check_capture_alive; check_numa_topology
    resolve_offload_gb
    docker rm -f "$NAME" >/dev/null 2>&1
    start_serve
    log "stage 1 (dummy) launched — watch: docker logs -f $NAME (backend-select line, KV cache size, graph capture)"
    ;;
  --serve)
    check_image; check_model_present all; require_gpus_free
    arm_capture "$SKIP_CAP"; arm_edac_watch "$SKIP_EDAC"
    apply_power_cap; check_capture_alive; check_numa_topology
    resolve_offload_gb
    drop_caches
    docker rm -f "$NAME" >/dev/null 2>&1
    start_serve
    ;;
  --start|--restart)
    [ "$LOAD_FORMAT" = "auto" ] && LOAD_FORMAT="auto"
    check_image; check_model_present all; require_gpus_free
    arm_capture "$SKIP_CAP"; arm_edac_watch "$SKIP_EDAC"
    apply_power_cap; check_capture_alive; check_numa_topology
    drop_caches
    docker rm -f "$NAME" >/dev/null 2>&1
    start_serve
    ;;
  --wait)  wait_ready ;;
  --logs)  exec docker logs -f "$NAME" ;;
  --stop)  docker rm -f "$NAME" >/dev/null 2>&1 && log "stopped $NAME" || log "no $NAME running" ;;
  --status) status ;;
  *)
    cat <<EOF
usage: $0 [--check|--dummy|--serve|--start|--restart|--wait|--logs|--stop|--status] [--no-capture] [--no-edac]
env: MODEL IMAGE NAME PORT SERVED_MODEL TP PP CPU_OFFLOAD_GB MAX_MODEL_LEN MAX_NUM_SEQS
     GPU_MEM_UTIL ENFORCE_EAGER SPEC_METHOD SPEC_TOKENS CPU_OFFLOAD... (see header)
see recipe/DEEPSEEK-V41-FLASH-RECIPE.md for the staged plan and fit math
EOF
    ;;
esac
