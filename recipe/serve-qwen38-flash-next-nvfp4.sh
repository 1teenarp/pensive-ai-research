#!/bin/bash
# serve-qwen38-flash-next-nvfp4.sh
# One-shot launcher for the Qwen3.8-Flash-Next-NVFP4 server on this build.
# Brings up (or restarts) everything with the CURRENT (proven, fast) settings:
#   - crash-capture telemetry (powertrip-capture) auto-armed
#   - GPU power cap (default 250 W)
#   - native 262k context, CUDA graphs ON (~4x faster decode)
#   - all data-fabric burst-reduction flags + PLE CPU offload
#
# Usage:
#   bash serve-qwen38-flash-next-nvfp4.sh              # stop any existing, then start
#   bash serve-qwen38-flash-next-nvfp4.sh --restart    # same as above (stop+start)
#   bash serve-qwen38-flash-next-nvfp4.sh --start      # start (also replaces an existing same-name instance)
#   bash serve-qwen38-flash-next-nvfp4.sh --stop       # stop the serve container
#   bash serve-qwen38-flash-next-nvfp4.sh --status     # status of serve + capture
#   bash serve-qwen38-flash-next-nvfp4.sh --no-capture # skip arming the capture logger
# Env overrides:
#   GPU_POWER_CAP=250   nvidia-smi -pl cap to apply to both GPUs
#   MAX_MODEL_LEN=262144  MAX_NUM_SEQS=2   context/concurrency (native context needs low concurrency)
#   ENFORCE_EAGER=1     fall back to --enforce-eager (slower ~1/4 decode) if CUDA-graph warmup trips
#   NCCL_CUMEM_HOST_ENABLE=auto|0|1   auto (default) probes NUMA topology and forces 0 if any GPU's
#     local NUMA node is memory-less (segfaults in ncclCuMemHostEnable/cuMemCreate otherwise — seen
#     after removing the faulty-DIMM socket half, which left GPU0's local node (3) with 0 MB). Set to
#     1 to force NCCL's default (host cuMem registration on) once all NUMA nodes have memory again.
#   LOAD_FORMAT=auto    set to "dummy" for a fast, low-risk Stage-1 smoke test (no 124 GB ZFS read,
#     no real weight I/O) before committing to a real load — mirrors the FP8 launcher's knob.
#   NCCL_P2P_DISABLE=0|1   0 = ALLOW NCCL P2P (default since 2026-11-14 — the R-000c guard retired
#     through this launcher's own ladder, per the 2026-10-23 banner: `iommu=pt` fixed peer DMA,
#     R-049/R-050 integrity gate PASSED, NCCL selects P2P/CUMEM, 19.7-19.8 GB/s busbw@256M =
#     3.7-3.8x the SHM host-bounce path; small-message latency flat ~48us @8K, so decode benefit
#     is unproven until this launcher's own serve A/B). Was hardcoded 1 since R-000c as a
#     CORRECTNESS guard: without iommu=pt the driver reports P2P OK while peer writes silently
#     land as zeros. The launcher refuses NCCL_P2P_DISABLE=0 without iommu=pt in /proc/cmdline
#     (KNOWLEDGE §1 hard requirement — a kernel/GRUB change can silently drop the flag).
#   BIND_HOST=""    where to PUBLISH the port on the host: "" = all interfaces (legacy default);
#     100.70.5.43 = tailscale0 only; 127.0.0.1 = localhost only. The engine still binds 0.0.0.0
#     INSIDE the container (docker-proxy NAT requires it) — never move --host; restrict at the -p.
#   API_KEY=""      "" = unauthenticated (legacy). If set, passed to vLLM as --api-key; clients need
#     "Authorization: Bearer $API_KEY". 2026-09-16: clients are remote on the tailnet — set it.
#
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Stage 5 — publish this recipe into its model dir (run.sh + pensive.metadata) for the
# e2e serving workflow. Idempotent; facts live in recipe/push-to-pensive.sh.
if [ "${1:-}" = "--push" ]; then exec bash "$REPO_DIR/recipe/push-to-pensive.sh" --from-launcher "${BASH_SOURCE[0]}"; fi

MODEL="${MODEL:-/trunk/ai/huggingface/models/nvidia/Qwen3.8-Flash-Next-NVFP4}"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen38-flash-next-patched}"
BASE_IMAGE="${BASE_IMAGE:-vllm/vllm-openai:qwen38-flash-next}"
NAME="${NAME:-qwen38-flash-serve}"
PORT="${PORT:-8090}"
SERVED_MODEL="${SERVED_MODEL:-nvidia/Qwen3.8-Flash-Next-NVFP4}"
GPU_POWER_CAP="${GPU_POWER_CAP:-250}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
NCCL_CUMEM_HOST_ENABLE="${NCCL_CUMEM_HOST_ENABLE:-auto}"
LOAD_FORMAT="${LOAD_FORMAT:-auto}"
NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"       # 0 = P2P allowed (guard retired 2026-11-14; needs iommu=pt, checked below)
SERVE_LOG="${SERVE_LOG:-/var/tmp/serve.log}"   # persistent, not /tmp
BIND_HOST="${BIND_HOST:-}"                     # "" = publish on all interfaces; IP = tailscale0/LAN bind only
API_KEY="${API_KEY:-}"                         # "" = no auth; else vLLM --api-key (Bearer token)

# Pull-in the patched ple_layer.py from the patched-build dir if the image is missing.
PATCHED_PL="${PATCHED_PL:-/tmp/patched-build/ple_layer.py}"

log(){ echo "[serve] $*"; }
die(){ log "ERROR: $*"; exit 1; }

# ---------- helpers ----------
ensure_image(){
  if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    log "image $IMAGE present"
    return 0
  fi
  log "image $IMAGE missing; building from $BASE_IMAGE ..."
  if [ ! -f "$PATCHED_PL" ]; then
    log "extracting pristine ple_layer.py from $BASE_IMAGE"
    mkdir -p /tmp/patched-build
    docker run --rm --entrypoint bash "$BASE_IMAGE" \
      -c 'cat /usr/local/lib/python3.12/dist-packages/vllm/models/qwen3_8_flash_next/nvidia/ple_layer.py' \
      > "$PATCHED_PL" || die "could not extract ple_layer.py"
  fi
  # Apply the FP8-PLE selector patch (vLLM issue #54765) if not present.
  if ! grep -q "VLLM_QWEN38_PLE_FP8_SCALE" "$PATCHED_PL"; then
    log "patching _get_ple_embedding_quant_method for FP8 PLE selection"
    python3 - "$PATCHED_PL" <<'PY'
import sys,sysconfig,re,os
p=sys.argv[1]
s=open(p).read()
if "import os" not in s.split("\n")[:8] and "import os" not in s:
    s=s.replace("import math","import math\nimport os",1)
needle='''def _get_ple_embedding_quant_method(
    quant_config: QuantizationConfig | None,
    prefix: str,
) -> QuantizeMethodBase | None:
    """Select global-scale FP8 only for quantized PLE checkpoint shards."""

    if not isinstance(quant_config, Fp8Config):
        return None
'''
if needle in s:
    s=s.replace(needle, needle + '''
    # ModelOpt NVFP4 (MIXED_PRECISION) checkpoints can carry an FP8 PLE table
    # with one global ngram_embedding.weight_scale; opt in via env.
    if os.getenv("VLLM_QWEN38_PLE_FP8_SCALE","").lower() in ("1","true"):
        ignored = getattr(quant_config, "ignored_layers", None) or []
        sp = f"{prefix}.shard_"
        if not any(prefix.startswith(n.rstrip("*")) for n in ignored) and \\
           not any(n.startswith(sp) for n in ignored):
            return Qwen3_8FlashNextPLEFp8EmbeddingMethod()
    ''', 1)
open(p,"w").write(s)
print("patched")
PY
  fi
  cd /tmp/patched-build
  printf 'FROM %s\nCOPY ple_layer.py /usr/local/lib/python3.12/dist-packages/vllm/models/qwen3_8_flash_next/nvidia/ple_layer.py\nRUN python3 -c "import ast;ast.parse(open(\x27/usr/local/lib/python3.12/dist-packages/vllm/models/qwen3_8_flash_next/nvidia/ple_layer.py\x27).read());print(\x27ok\x27)"\n' "$BASE_IMAGE" > Dockerfile
  docker build -t "$IMAGE" . || die "image build failed"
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

apply_power_cap(){
  log "setting GPU power cap to ${GPU_POWER_CAP} W (nvidia-smi -pl)"
  local mismatch=0
  nvidia-smi --query-gpu=index --format=csv,noheader,nounits | while read -r i; do
    nvidia-smi -pl "$GPU_POWER_CAP" -i "$i" >/dev/null 2>&1 || log "warn: cap command failed on gpu $i"
  done
  # Verify — the cap command can fail silently (e.g. insufficient privileges) without a non-zero exit
  # in some driver/container combos, so check the resulting live limit rather than trusting the exit code.
  while IFS=, read -r i limit; do
    i="$(echo "$i" | tr -d ' ')"; limit="$(echo "$limit" | tr -d ' ')"
    limit_int="${limit%%.*}"
    if [ -n "$limit_int" ] && [ "$limit_int" -gt "$GPU_POWER_CAP" ] 2>/dev/null; then
      log "*** WARNING: gpu $i power limit is ${limit} W, NOT the requested ${GPU_POWER_CAP} W cap — cap did not apply ***"
      mismatch=1
    fi
  done < <(nvidia-smi --query-gpu=index,power.limit --format=csv,noheader,nounits)
  [ "$mismatch" = "1" ] && log "*** power cap mismatch above is NOT fatal but this run has less fabric-load margin than the recipe assumes ***"
}

check_numa_topology(){
  # NCCL's ncclCuMemHostEnable() probes cuMemCreate on each GPU's *local* NUMA node during
  # ncclCommInitRank. If that node is memory-less (e.g. its DIMMs were pulled) the probe segfaults
  # instead of failing gracefully. Detect that here and force NCCL_CUMEM_HOST_ENABLE=0 to skip the
  # probe. Resolves RESOLVED_CUMEM_HOST_ENABLE ("" = don't pass the flag, i.e. NCCL default).
  log "NUMA topology check (GPU-local node memory):"
  local empty_gpu_node=0
  local busid sysbus node mem_kb mem_mb
  while IFS=, read -r busid; do
    busid="$(echo "$busid" | tr -d ' \r')"
    [ -z "$busid" ] && continue
    sysbus="$(echo "${busid/#0000/}" | tr 'A-Z' 'a-z')"
    node="$(cat "/sys/bus/pci/devices/${sysbus}/numa_node" 2>/dev/null)"
    if [ -z "$node" ] || [ "$node" -lt 0 ] 2>/dev/null; then
      log "  gpu $busid: no NUMA affinity reported"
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

arm_edac_watch(){
  if [ "${1:-}" = "--no-edac" ]; then log "skipping EDAC CE watch"; return 0; fi
  # Only match a running *loop* process (args = the script with no sub-args), not the current
  # launcher's own command line or a one-shot --status/--once invocation.
  if pgrep -f ".../edac-ce-watch.sh" >/dev/null 2>&1 || pgrep -x edac-ce-watch.sh >/dev/null 2>&1; then
    log "EDAC CE watch already running"
  else
    log "arming EDAC CE watch (pre-trip corrected-ECC monitor)"
    nohup bash "$REPO_DIR/recipe/edac-ce-watch.sh" >/var/tmp/edac-ce-watch.out 2>&1 &
  fi
}

require_gpus_free(){
  # Exclusivity (launcher contract #4): memory-based, so it also catches serve containers
  # with unexpected names. docker rm -f on the owner is the fix named in the message.
  local used
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END{print s+0}')"
  [ "$used" -le 2000 ] || die "GPUs already hold ${used} MiB — another serve owns VRAM. Check 'docker ps' and stop it first (its own launcher's --stop)."
}

check_model_present(){
  [ -f "$MODEL/config.json" ] || die "no config.json under $MODEL — check the MODEL path"
  if [ "$LOAD_FORMAT" != "auto" ]; then
    log "load-format=$LOAD_FORMAT: config-only presence check (dummy stage)"
    return 0
  fi
  local idx="$MODEL/model.safetensors.index.json"
  if [ -f "$idx" ]; then
    local want have
    want="$(python3 -c "import json;print(len(set(json.load(open('$idx'))['weight_map'].values())))")" \
      || die "could not parse $idx"
    have="$(ls "$MODEL"/*.safetensors 2>/dev/null | wc -l)"
    [ "$want" = "$have" ] || die "shard count mismatch: index wants $want shards, disk has $have"
    log "model present: $have/$want shards on disk"
  else
    log "no model.safetensors.index.json under $MODEL — skipping shard-count check"
  fi
}

check_p2p_prereq(){
  # KNOWLEDGE §1 (2026-10-23, R-049/R-050): NCCL P2P works ONLY with iommu=pt on the kernel cmdline.
  # Without it the driver reports P2P OK while every peer write silently lands as zeros — and a new
  # kernel install or update-grub can remove the flag without any warning. Fail loudly here instead
  # of serving silently-corrupted collectives.
  [ "$NCCL_P2P_DISABLE" = "0" ] || { log "NCCL_P2P_DISABLE=1 — old correctness guard active (P2P off)"; return 0; }
  if ! grep -q 'iommu=pt' /proc/cmdline; then
    die "NCCL_P2P_DISABLE=0 but 'iommu=pt' is missing from /proc/cmdline — peer writes will silently corrupt (KNOWLEDGE §1, R-049/R-050). Add iommu=pt to GRUB and reboot, or run with NCCL_P2P_DISABLE=1."
  fi
  log "iommu=pt present in /proc/cmdline — P2P allowed (NCCL_P2P_DISABLE=0)"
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

drop_caches(){
  log "dropping page caches (reduce load-time RAM peak); needs root"
  sync && (echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || log "warn: drop_caches needs root (continuing)")
}

start_serve(){
  local extra=()
  [ "$ENFORCE_EAGER" = "1" ] && extra+=(--enforce-eager)
  [ "$LOAD_FORMAT" != "auto" ] && extra+=(--load-format "$LOAD_FORMAT")
  local api_args=()
  [ -n "$API_KEY" ] && api_args+=(--api-key "$API_KEY")
  local publish="$PORT:8000"
  [ -n "$BIND_HOST" ] && publish="$BIND_HOST:$PORT:8000"
  local cumem_env=()
  if [ -n "${RESOLVED_CUMEM_HOST_ENABLE:-}" ]; then
    cumem_env+=(-e "NCCL_CUMEM_HOST_ENABLE=${RESOLVED_CUMEM_HOST_ENABLE}")
  fi
  docker rm -f "$NAME" >/dev/null 2>&1
  log "launching $NAME (model=$MODEL, served=$SERVED_MODEL, ctx=$MAX_MODEL_LEN, seqs=$MAX_NUM_SEQS, eager=$ENFORCE_EAGER, NCCL_CUMEM_HOST_ENABLE=${RESOLVED_CUMEM_HOST_ENABLE:-<default>}, publish=${BIND_HOST:-<all-ifaces>}:${PORT}, auth=$([ -n "$API_KEY" ] && echo on || echo off))"
  nohup docker run -d --name "$NAME" \
    --gpus all --shm-size 16g --ipc=host \
    --cap-add SYS_PTRACE --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    -v "$MODEL":/model:ro -p "$publish" \
    -e NCCL_P2P_DISABLE="$NCCL_P2P_DISABLE" -e VLLM_PLE_CPU_OFFLOAD=1 -e VLLM_QWEN38_PLE_FP8_SCALE=1 \
    -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "${cumem_env[@]}" \
    "$IMAGE" \
    /model --tensor-parallel-size 2 --quantization modelopt \
    --served-model-name "$SERVED_MODEL" \
    --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
    --gpu-memory-utilization 0.90 --disable-custom-all-reduce \
    --max-parallel-loading-workers 1 \
    --host 0.0.0.0 \
    "${api_args[@]}" \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 --trust-remote-code "${extra[@]}" \
    > "$SERVE_LOG" 2>&1 &
  log "serve launching; log=$SERVE_LOG  (takes ~10-15 min to load; watch with: tail -f $SERVE_LOG)"
}

status(){
  docker ps -a --filter name="$NAME" --format 'serve: {{.Names}} {{.Status}}'
  docker ps -a --filter name=powertrip-capture --format 'capture: {{.Names}} {{.Status}}'
}

# ---------- main ----------
ACTION="${1:---restart}"
SKIP_CAP=""
SKIP_EDAC=""
# Scan ALL args (not just $1) so `--start --no-capture` works as documented.
# 2026-10-05 fix: the old case only matched $1, so a modifier after the action
# (e.g. `--start --no-capture`) was silently ignored and capture got armed.
for a in "$@"; do
  case "$a" in
    --no-capture) SKIP_CAP="--no-capture" ;;
    --no-edac)    SKIP_EDAC="--no-edac" ;;
  esac
done

case "$ACTION" in
  --start|--restart)
    # Replace our own previous instance BEFORE the exclusivity gate — its VRAM would
    # otherwise trip require_gpus_free. Other serves' containers still fail the gate.
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    ensure_image; require_gpus_free; check_p2p_prereq
    arm_capture "$SKIP_CAP"; arm_edac_watch "$SKIP_EDAC"
    apply_power_cap; check_capture_alive; check_numa_topology; check_model_present
    [ "$LOAD_FORMAT" = "auto" ] && drop_caches
    start_serve ;;
  --stop)
    docker rm -f "$NAME" >/dev/null 2>&1 && log "stopped $NAME" || log "no $NAME running" ;;
  --status)
    status ;;
  *)
    die "usage: $0 [--start|--restart|--stop|--status] [--no-capture] [--no-edac]" ;;
esac
