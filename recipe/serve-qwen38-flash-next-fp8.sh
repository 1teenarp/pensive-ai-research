#!/bin/bash
# serve-qwen38-flash-next-fp8.sh
# Launcher for Qwen/Qwen3.8-Flash-Next-FP8 (173 GB on disk) — the FP8-quantized sibling of the
# already-proven nvidia/Qwen3.8-Flash-Next-NVFP4 (recipe/serve-qwen38-flash-next-nvfp4.sh, "Recipe A").
# SAME architecture (Qwen4ExpForConditionalGeneration, 48 layers, 512 experts/10-per-tok, native
# 262144 ctx, 51B-param n-gram/PLE table) — just fp8 (1 byte/param routed-expert weights) instead of
# NVFP4 (0.5 byte/param). Confirmed 2026-09-09 via config.json/index.json inspection: this checkpoint's
# PLE table has the identical "single global ngram_embedding.weight_scale + per-shard .weight" layout
# the qwen38-flash-next-patched image's FP8-PLE-selector patch (VLLM_QWEN38_PLE_FP8_SCALE=1) targets —
# so this reuses that same patched image and flag, no new patch needed.
#
# VRAM math (see recipe/MODEL-CATALOG.md / SYSTEM-SPEC.md for the box's ~135 GB usable budget):
#   173 GB on disk - ~52 GB PLE table (offloaded to host RAM, same as NVFP4) ~= ~121 GB GPU-resident
#   weight, vs NVFP4's ~124-57=~67 GB. That's ~60.5 GB/GPU of weight alone (TP2), leaving only
#   ~11-12 GB/GPU for KV+activations+CUDA context — MUCH tighter than the NVFP4 recipe's headroom.
#   Full 262144 context needs a small model-weight offload to free real headroom for KV (see
#   CPU_OFFLOAD_GB default below) — validated 2026-09-09.
#
# CONFIRMED WORKING CONFIG (2026-09-09, real weights, this script's defaults): TP2, CUDA graphs ON,
# --cpu-offload-gb 8/worker, MTP speculative decoding (4 tokens), full 262144 ctx, seqs=1.
# Steady-state throughput ~20-24 tok/s (measured via vLLM's own /metrics — inter_token_latency and
# spec_decode_num_accepted/drafts counters, cross-checked against wall-clock; the *first* couple of
# requests after a fresh restart are much slower — one-time lazy-compilation warmup on the spec-decode
# path, not representative of steady state, don't judge throughput from request #1). That's ~2.5-3x
# over the original --enforce-eager, no-spec-decode baseline (~8 tok/s). Breakdown of what was tried:
#   - CUDA graphs alone (no spec): ~11.5 tok/s — a real but modest win (NVFP4's sibling recipe saw a
#     ~4x win from graphs alone; this being far smaller is itself evidence the bottleneck here is the
#     cross-GPU TP all-reduce over this box's no-NVLink/no-P2P interconnect, not kernel-launch overhead).
#   - Pipeline parallelism (TP=1 PP=2): DEAD END. vLLM raises `VLLM_PLE_CPU_OFFLOAD does not support
#     the requested configuration. Unsupported settings: PP=2` — PLE offload (mandatory here) has an
#     explicit guard against PP. Not fixable without patching vLLM; not attempted further.
#   - MTP speculative decoding (SPEC_METHOD=mtp): real win despite the comm-bound TP setup — the draft
#     path saw ~65-70% average per-token acceptance in testing, avg ~3.6-3.9 output tokens/round.
#     num_speculative_tokens=5 CRASHES: `QSA ring capacity 12 must divide the attention block size
#     1616` — the attention block size is computed dynamically (tied to mamba/attention page-size
#     alignment), so which spec_tokens values satisfy the divisibility isn't a simple formula; 4 is
#     the confirmed-working ceiling found by testing, don't assume 5+ works without retesting.
#
# WHY it's "only" ~10-24 tok/s — full bottleneck forensics (2026-09-09) in recipe/MODEL-CATALOG.md
# "Recipe C → Generation-speed bottleneck investigation": GPUs idle-spinning at ~100 W/99 %-util on
# ~104 blocking TP2 all-reduces per MTP round over the host-bounce cross-NUMA path (primary), plus the
# intrinsically slow FP8 batch-1 MoE kernel path (secondary). Top levers: torch-profiler split,
# iommu=pt → re-enable PCIe P2P, restore node-3 DIMMs, or concurrency at shorter ctx.
#
# Usage:
#   bash serve-qwen38-flash-next-fp8.sh              # stop any existing, then start
#   bash serve-qwen38-flash-next-fp8.sh --restart    # same as above (stop+start)
#   bash serve-qwen38-flash-next-fp8.sh --start      # start (leaves existing running)
#   bash serve-qwen38-flash-next-fp8.sh --stop       # stop the serve container
#   bash serve-qwen38-flash-next-fp8.sh --status     # status of serve + capture
#   bash serve-qwen38-flash-next-fp8.sh --no-capture # skip arming the capture logger
# Env overrides:
#   GPU_POWER_CAP=250   nvidia-smi -pl cap (needs root; this session found it fails under sudo -n —
#     verify manually with `nvidia-smi -pl 250` before a real run if you want the defensive margin)
#   MAX_MODEL_LEN=32768  MAX_NUM_SEQS=1     conservative starting point; raise once VRAM fit is proven
#   ENFORCE_EAGER=1     default ON here (unlike the NVFP4 recipe) — tighter VRAM margin means the
#     CUDA-graph warmup burst is riskier untested; flip to 0 once a stable eager run confirms headroom
#   CPU_OFFLOAD_GB=0    escape valve if weights don't fit even at low context — shaves GPU-resident
#     weight onto host RAM (same offload path GLM uses), 0 = disabled (rely on VRAM only)
#   LOAD_FORMAT=auto    set to "dummy" for a fast, low-risk smoke test (no 173 GB ZFS read, no real
#     weight I/O) before committing to a real load — mirrors recipe/serve-glm-53-flash.sh's --dummy
#   NCCL_CUMEM_HOST_ENABLE=auto|0|1   same memory-less-NUMA-node guard as the NVFP4/GLM recipes
#   NCCL_P2P_DISABLE=0|1   0 = ALLOW NCCL P2P (default since 2026-10-23, R-050: `iommu=pt` fixed
#     peer DMA — integrity gate PASSED, NCCL selects P2P/CUMEM, 19.7-19.8 GB/s busbw@256M = 3.7-3.8x
#     the SHM host-bounce path; small-message latency flat ~48us @8K). Was hardcoded 1 since R-000c
#     as a CORRECTNESS guard: without iommu=pt the driver reports P2P OK while peer writes silently
#     land as zeros. The launcher refuses NCCL_P2P_DISABLE=0 without iommu=pt in /proc/cmdline
#     (KNOWLEDGE §1 hard requirement — a kernel/GRUB change can silently remove the flag).
#   CUSTOM_ALL_REDUCE=0|1  0 = keep --disable-custom-all-reduce (default; "CUSTOM all-reduce CUDA
#     error on sm_120" predates the iommu=pt fix and may have been the same peer-DMA fault —
#     testable again as its own increment). 1 = allow vLLM custom all-reduce (low-latency small-msg
#     TP2 AR — the decode lever NCCL P2P did NOT move).
#   TP=2 PP=1   tensor- vs pipeline-parallel split across the 2 GPUs (TP*PP must be 2). No NVLink/P2P
#     on this box (P2P available since 2026-10-23, R-050) — TP needs an all-reduce at ~2 sync points per layer
#     (~96 round-trips/token over the slow socket fallback); PP needs only 1-2 handoffs/token. Set
#     TP=1 PP=2 to try pipeline parallelism instead. Confirmed 2026-09-09: the nvidia/model.py backend
#     properly declares SupportsPP and threads get_pp_group() through the forward pass — not a stub.
#   SPEC_METHOD=   (empty=disabled) set to "qwen3_8_flash_next_mtp" to enable this model's native MTP
#     speculative decoding (confirmed present: vllm/v1/spec_decode/qwen3_8_flash_next.py, built on the
#     standard EagleProposer; draft model config has mtp_num_hidden_layers=1)
#   SPEC_TOKENS=2   --speculative-config num_speculative_tokens, only used when SPEC_METHOD is set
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

# 2026-10-05 (post-reinstall): /buffer no longer exists; the 173 GB FP8
# checkpoint lives at /trunk/ai/huggingface/models/Qwen/Qwen3.8-Flash-Next-FP8
# (verified 2026-10-04: 131/131 shards, 173 GB). Override with MODEL= if moved.
MODEL="${MODEL:-/trunk/ai/huggingface/models/Qwen/Qwen3.8-Flash-Next-FP8}"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen38-flash-next-patched}"
NAME="${NAME:-qwen38-flash-fp8-serve}"
PORT="${PORT:-8092}"
SERVED_MODEL="${SERVED_MODEL:-Qwen/Qwen3.8-Flash-Next-FP8}"
GPU_POWER_CAP="${GPU_POWER_CAP:-250}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"             # CUDA graphs ON by default — validated 2026-09-09
CPU_OFFLOAD_GB="${CPU_OFFLOAD_GB:-8}"          # model WEIGHT offload (OffloadConfig, --cpu-offload-gb); 8GB/worker needed to fit full 262144 ctx KV
KV_OFFLOADING_SIZE="${KV_OFFLOADING_SIZE:-0}"  # KV CACHE offload to host RAM (CacheConfig, --kv-offloading-size), GiB, 0=disabled
KV_OFFLOADING_BACKEND="${KV_OFFLOADING_BACKEND:-native}"
LOAD_FORMAT="${LOAD_FORMAT:-auto}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.95}"
NCCL_CUMEM_HOST_ENABLE="${NCCL_CUMEM_HOST_ENABLE:-auto}"
NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"       # 0 = P2P allowed (valid 2026-10-23, R-050; needs iommu=pt, checked below); 1 = old correctness guard
CUSTOM_ALL_REDUCE="${CUSTOM_ALL_REDUCE:-0}"     # 0 = keep --disable-custom-all-reduce (default); 1 = allow vLLM custom AR (retest post-iommu=pt)
TP="${TP:-2}"
PP="${PP:-1}"                                   # PP>1 is a dead end here — see header note (PLE offload guard)
SPEC_METHOD="${SPEC_METHOD:-mtp}"               # confirmed working; set empty to disable
SPEC_TOKENS="${SPEC_TOKENS:-4}"                 # confirmed ceiling; 5 crashes (QSA ring-capacity divisibility)
SERVE_LOG="${SERVE_LOG:-/var/tmp/serve-qwen38-fp8.log}"
BIND_HOST="${BIND_HOST:-}"                      # "" = publish on all interfaces; IP = tailscale0/LAN bind only
API_KEY="${API_KEY:-}"                          # "" = no auth; else vLLM --api-key (Bearer token)
QWEN_NVFP4_NAME="qwen38-flash-serve"
GLM_NAME="glm53-flash-serve"

log(){ echo "[qwen-fp8] $*"; }
die(){ log "ERROR: $*"; exit 1; }

check_image(){
  if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    return 0
  fi
  # The -patched image is a LOCAL build (base is the public
  # vllm/vllm-openai:qwen38-flash-next + the FP8-PLE selector patch from
  # vLLM #54765) — it is NOT pullable. Build it explicitly:
  log "image $IMAGE missing — building via recipe/build-qwen38-image.sh"
  bash "$REPO_DIR/recipe/build-qwen38-image.sh" --vllm \
    || die "patched-image build failed; see recipe/build-qwen38-image.sh"
}

require_gpus_free(){
  for other in "$QWEN_NVFP4_NAME" "$GLM_NAME"; do
    if docker ps --filter name="$other" --format '{{.Names}}' | grep -q "$other"; then
      die "$other is running (owns VRAM). Stop it first."
    fi
  done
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
  if pgrep -f ".../edac-ce-watch.sh" >/dev/null 2>&1 || pgrep -x edac-ce-watch.sh >/dev/null 2>&1; then
    log "EDAC CE watch already running"
  else
    log "arming EDAC CE watch"
    nohup bash "$REPO_DIR/recipe/edac-ce-watch.sh" >/var/tmp/edac-ce-watch.out 2>&1 &
  fi
}

apply_power_cap(){
  log "setting GPU power cap to ${GPU_POWER_CAP} W (nvidia-smi -pl)"
  nvidia-smi --query-gpu=index --format=csv,noheader,nounits | while read -r i; do
    nvidia-smi -pl "$GPU_POWER_CAP" -i "$i" >/dev/null 2>&1 || log "warn: cap command failed on gpu $i (needs root — this session found it requires interactive sudo; apply manually if you want the margin)"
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

check_numa_topology(){
  # Same guard as serve-qwen38-flash-next-nvfp4.sh / serve-glm-53-flash.sh: GPU0's local NUMA node
  # is currently memory-less (DIMM isolation testing) which segfaults NCCL's cuMemHostEnable probe
  # unless forced off.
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
  # vLLM's KV-offloading connector (--kv-offloading-size) is incompatible with
  # PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (the CUDA VMM allocator can remap KV cache
  # virtual addresses, invalidating pinned/registered KV memory) unless the cumem allocator is
  # separately enabled — vLLM raises a pydantic ValidationError at startup otherwise. Simplest fix:
  # don't set expandable_segments when KV offload is in use.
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
  # Custom all-reduce: disabled by default (sm_120 CUDA-error history). With iommu=pt (R-050) the
  # underlying peer-DMA fault is gone, so CUSTOM_ALL_REDUCE=1 drops the flag and lets vLLM's
  # gpu_p2p_access_check (a real transfer) decide.
  local car_args=()
  [ "$CUSTOM_ALL_REDUCE" = "1" ] || car_args+=(--disable-custom-all-reduce)
  local api_args=()
  [ -n "$API_KEY" ] && api_args+=(--api-key "$API_KEY")
  local publish="$PORT:8000"
  [ -n "$BIND_HOST" ] && publish="$BIND_HOST:$PORT:8000"
  docker rm -f "$NAME" >/dev/null 2>&1
  log "launching $NAME (model=$MODEL, served=$SERVED_MODEL, TP=$TP PP=$PP, ctx=$MAX_MODEL_LEN, seqs=$MAX_NUM_SEQS, eager=$ENFORCE_EAGER, load_format=$LOAD_FORMAT, cpu_offload=${CPU_OFFLOAD_GB}GB, kv_offload=${KV_OFFLOADING_SIZE}GiB/${KV_OFFLOADING_BACKEND}, spec=${SPEC_METHOD:-none}/${SPEC_TOKENS}, NCCL_CUMEM_HOST_ENABLE=${RESOLVED_CUMEM_HOST_ENABLE:-<default>}, publish=${BIND_HOST:-<all-ifaces>}:${PORT}, auth=$([ -n "$API_KEY" ] && echo on || echo off))"
  nohup docker run -d --name "$NAME" \
    --gpus all --shm-size 16g --ipc=host \
    --cap-add SYS_PTRACE --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    -v "$MODEL":/model:ro -p "$publish" \
    -e NCCL_P2P_DISABLE="$NCCL_P2P_DISABLE" -e VLLM_PLE_CPU_OFFLOAD=1 -e VLLM_QWEN38_PLE_FP8_SCALE=1 \
    -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
    "${alloc_conf_env[@]}" \
    "${cumem_env[@]}" \
    "$IMAGE" \
    /model --tensor-parallel-size "$TP" --pipeline-parallel-size "$PP" \
    --served-model-name "$SERVED_MODEL" \
    --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" "${car_args[@]}" \
    --max-parallel-loading-workers 1 \
    --host 0.0.0.0 \
    "${api_args[@]}" \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 --trust-remote-code \
    "${offload_args[@]}" "${spec_args[@]}" "${extra[@]}" \
    > "$SERVE_LOG" 2>&1 &
  log "serve launching; log=$SERVE_LOG (docker run -d returns fast; watch actual vLLM output with: docker logs -f $NAME)"
}

status(){
  docker ps -a --filter name="$NAME" --format 'serve: {{.Names}} {{.Status}}'
  docker ps -a --filter name=powertrip-capture --format 'capture: {{.Names}} {{.Status}}'
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/  gpu /'
}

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
    check_image; require_gpus_free; check_p2p_prereq
    arm_capture "$SKIP_CAP"; arm_edac_watch "$SKIP_EDAC"
    apply_power_cap; check_capture_alive; check_numa_topology
    [ "$LOAD_FORMAT" = "auto" ] && drop_caches
    docker rm -f "$NAME" >/dev/null 2>&1
    start_serve
    ;;
  --stop)
    docker rm -f "$NAME" >/dev/null 2>&1 && log "stopped $NAME" || log "no $NAME running" ;;
  --status)
    status ;;
  *)
    die "usage: $0 [--start|--restart|--stop|--status] [--no-capture] [--no-edac]" ;;
esac
