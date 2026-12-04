#!/bin/bash
# serve-qwen38-27b-fp8.sh — staged launcher for Qwen/Qwen3.8-27B-FP8 on this box (2×72 GB, TP1).
# 27B DENSE hybrid-attention model (`Qwen3_5ForConditionalGeneration`): 64 layers, 48 linear-attention
# + 16 full-attention (interval 4), GQA 4 KV heads × head_dim 256, native 262,144 ctx, vision tower
# + in-checkpoint MTP draft head (`mtp.safetensors`). Block-scaled FP8 e4m3 (128×128), 29 GiB on disk,
# 68 safetensors shards (66 layers + mtp + outside), lm_head/embeddings/visual unquantized.
#
# Why TP1: 29 GiB weights fit one 72 GB card with ~36 GiB spare — no TP collectives at all, so the
# cross-NUMA comm floor that shaped Recipes A–C does not apply here. KV is cheap (hybrid: only 16
# full-attn layers keep real KV ≈ 64 KiB/token bf16) — do NOT size it with the dense KV formula
# (KNOWLEDGE §3 family rule).
#
# Vendor recipe (recipes.vllm.ai/Qwen/Qwen3.8-27B, fetched 2026-11-15): image `vllm/vllm-openai:qwen38`,
# requires vLLM >= 0.17 + transformers >= 5.8 (Qwen3-VL processor). Their sm_120 section verifies the
# block-scaled FP8 checkpoint "loads unaided" on Blackwell — vLLM auto-disables DeepGemm for
# model_type=qwen3_5_text and falls back to CUTLASS, so NO --quantization flag is passed (passing one
# is how you break it; cf. their Ascend section). Vendor FP8 flags carried over: --reasoning-parser
# qwen3 --tool-call-parser qwen3_coder --mm-encoder-tp-mode data. Their 5090 numbers (TP2, 262k ctx):
# FP8 = 377k KV tokens, MTP acceptance 0.771; "fp8 KV is a choice here, not a requirement".
#
# NOT verified on THIS box yet (this launcher is the ladder that verifies it): Stage 0 passed
# 2026-11-15 (arch + Qwen3_5MTP registered, transformers 5.15.0 in-image). Everything below Stage 0
# is a first run — measure, don't trust this header (P10).
#
# 2026-11-15 user-directed config: DEFAULTS went straight to native 262,144 ctx + MTP (3 draft
# tokens, vendor's NVIDIA-verified value; house history elsewhere: 5 crashed, 4 was that family's
# ceiling — walk DOWN on divisibility/ring-capacity errors). First serve runs ENFORCE_EAGER=1;
# CUDA graphs are the next lever, one variable at a time (P2). KV stays bf16 (auto) — 262k full-attn
# KV ≈ 16 GiB, fits beside 29 GiB weights; fp8 KV is the fallback lever if KV init squeezes.
#
# Usage:
#   bash serve-qwen38-27b-fp8.sh --check    # CPU-only: image/arch/quant-loader + model dir (no GPU)
#   bash serve-qwen38-27b-fp8.sh --dummy    # dummy-weight TP1 smoke (no real weights, no fabric burst)
#   bash serve-qwen38-27b-fp8.sh --serve    # real load: TP1, 29 GiB, ctx 65536, seqs 1, eager
#   bash serve-qwen38-27b-fp8.sh --wait     # poll until bound / dead / WAIT_TIMEOUT (never mutates)
#   bash serve-qwen38-27b-fp8.sh --logs     # follow the real output (docker logs -f)
#   bash serve-qwen38-27b-fp8.sh --stop     # remove the container (idempotent)
#   bash serve-qwen38-27b-fp8.sh --status   # container + GPU + RAM + HTTP + log tail (never mutates)
# Env overrides:
#   MODEL=/trunk/ai/huggingface/models/Qwen/Qwen3.8-27B-FP8   IMAGE=vllm/vllm-openai:qwen38
#   NAME=qwen38-27b-fp8-serve   PORT=8096   SERVED_MODEL=Qwen/Qwen3.8-27B-FP8
#   TP=1   CPU_OFFLOAD_GB=0 (fits VRAM; raise only if you also blow up ctx far past 262k)
#   MAX_MODEL_LEN=262144 (native; user-directed default 2026-11-15)
#   MAX_NUM_SEQS=1   GPU_MEM_UTIL=0.90   ENFORCE_EAGER=1 (graphs = next lever on a new arch)
#   KV_CACHE_DTYPE=auto (P-A: a KV dtype selects a kernel; bf16 fits at 262k — fp8 KV is the
#                         fallback lever if KV init squeezes)
#   SPEC_CONFIG='{"method":"mtp","num_speculative_tokens":3}' (default; vendor-verified on NVIDIA.
#                         Set SPEC_CONFIG="" to disable MTP. House history elsewhere: 5 crashed,
#                         4 was that family's ceiling — walk DOWN on divisibility errors.)
#   GPU_POWER_CAP=250 (defensive margin, NOT the stabiliser; read back, warn on mismatch)
#   NCCL_CUMEM_HOST_ENABLE=auto|0|1 (memory-less GPU-local NUMA node => force 0, probed per launch)
#   NCCL_P2P_DISABLE=0 (R-051/052: iommu=pt fixed the peer path; TP1 makes it near-moot anyway)
#   CUSTOM_ALL_REDUCE=0 (keep --disable-custom-all-reduce, house standard; moot at TP1)
#   RUST_FRONTEND=1 (vendor sets VLLM_USE_RUST_FRONTEND=1)
#   ENGINE_READY_TIMEOUT_S=3600   SERVE_LOG=/var/tmp/serve-qwen38-27b-fp8.log
#   BIND_HOST="" (publish all interfaces; 100.70.5.43 = tailscale0; 127.0.0.1 = localhost only)
#   API_KEY=""    ("" = unauthenticated; else vLLM --api-key, clients send Bearer)
# Hard gates: refuses while another serve holds VRAM · arms powertrip-capture + edac-ce-watch,
#   power cap verified by read-back · serialized load (--max-parallel-loading-workers 1, spawn) ·
#   NUMA/NCCL memory-less-node guard · caches dropped before a real load · restart: no (P8).
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Stage 5 — publish this recipe into its model dir (run.sh + pensive.metadata) for the
# e2e serving workflow. Idempotent; facts live in recipe/push-to-pensive.sh.
if [ "${1:-}" = "--push" ]; then exec bash "$REPO_DIR/recipe/push-to-pensive.sh" --from-launcher "${BASH_SOURCE[0]}"; fi

MODEL="${MODEL:-/trunk/ai/huggingface/models/Qwen/Qwen3.8-27B-FP8}"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen38}"     # fallback if it fails: vllm/vllm-openai:v0.31.0-cu129-tcfix (arch verified 2026-11-15)
NAME="${NAME:-qwen38-27b-fp8-serve}"
PORT="${PORT:-8096}"
SERVED_MODEL="${SERVED_MODEL:-Qwen/Qwen3.8-27B-FP8}"
TP="${TP:-1}"
CPU_OFFLOAD_GB="${CPU_OFFLOAD_GB:-0}"          # 29 GiB weights vs ~65 GiB usable — offload is not needed
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"       # native (stage-2 default per user direction 2026-11-15)
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"       # auto = bf16 KV here; fp8 = fallback lever (P-A)
ENFORCE_EAGER="${ENFORCE_EAGER:-1}"            # graphs = next lever on an arch this box has never run
SPEC_CONFIG="${SPEC_CONFIG:-{\"method\":\"mtp\",\"num_speculative_tokens\":3}}"  # vendor-verified value for this model on NVIDIA
GPU_POWER_CAP="${GPU_POWER_CAP:-250}"
ENGINE_READY_TIMEOUT_S="${ENGINE_READY_TIMEOUT_S:-3600}"
NCCL_CUMEM_HOST_ENABLE="${NCCL_CUMEM_HOST_ENABLE:-auto}"
NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"      # R-051/052 proved P2P path post-iommu=pt
CUSTOM_ALL_REDUCE="${CUSTOM_ALL_REDUCE:-0}"
RUST_FRONTEND="${RUST_FRONTEND:-1}"
SERVE_LOG="${SERVE_LOG:-/var/tmp/serve-qwen38-27b-fp8.log}"
BIND_HOST="${BIND_HOST:-}"
API_KEY="${API_KEY:-}"
OTHER_SERVES="qwen38-flash-serve qwen38-flash-fp8-serve qwen38-fp8-serve qwen38-fp8-seqs2-serve glm53-flash-serve glm53-nvfp4-serve glm53-flash-kt-serve deepseek-v41-flash-serve deepseek-v41-flash-nvfp4-serve"
EXPECTED_SHARDS=68    # 66 layers-*.safetensors + mtp.safetensors + outside.safetensors (verified on disk 2026-11-15)

log(){ echo "[qwen38-27b] $*"; }
die(){ log "ERROR: $*"; exit 1; }

probe_url(){
  local ip host="localhost"
  ip="$(docker inspect "$NAME" --format '{{range $p, $conf := .NetworkSettings.Ports}}{{if $conf}}{{(index $conf 0).HostIP}}{{end}}{{end}}' 2>/dev/null | head -1)"
  if [ -n "$ip" ] && [ "$ip" != "0.0.0.0" ] && [ "$ip" != "::" ]; then host="$ip"; fi
  echo "http://${host}:${PORT}/v1/models"
}
probe_key(){
  if [ -n "$API_KEY" ]; then echo "$API_KEY"; return; fi
  docker inspect "$NAME" --format '{{join .Args " "}}' 2>/dev/null \
    | awk '{for(i=1;i<NF;i++) if($i=="--api-key"){print $(i+1); exit}}'
}
http_probe(){
  local url key; url="$(probe_url)"; key="$(probe_key)"
  if [ -n "$key" ]; then curl -sf -o /dev/null -H "Authorization: Bearer $key" "$url" 2>/dev/null
  else curl -sf -o /dev/null "$url" 2>/dev/null; fi
}

check_image(){
  docker image inspect "$IMAGE" >/dev/null 2>&1 \
    || die "image $IMAGE missing: docker pull $IMAGE"
}

check_runtime(){   # stage 0: CPU-only assertions inside the image (no GPU, no driver)
  check_image
  log "checking arch + quant loader + transformers inside $IMAGE (CPU-only)"
  docker run --rm --entrypoint python3 "$IMAGE" -u -c "
import vllm, transformers, importlib.metadata as md
from vllm import ModelRegistry
archs = ModelRegistry.get_supported_archs()
for need in ('Qwen3_5ForConditionalGeneration', 'Qwen3_5MTP'):
    assert need in archs, f'{need} not registered; vllm={vllm.__version__}'
tv = tuple(int(x) for x in transformers.__version__.split('.')[:2])
assert tv >= (5, 8), f'transformers {transformers.__version__} < 5.8 (Qwen3-VL processor requirement)'
try:
    from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS
    names = set(QUANTIZATION_METHODS) if hasattr(QUANTIZATION_METHODS,'keys') else set(map(str,QUANTIZATION_METHODS))
    assert 'fp8' in names, 'fp8 quant method not registered'
    print('fp8 (block-scaled) loader: present')
except Exception as e:
    print(f'WARN: could not verify fp8 loader: {e}')
try: fi = md.version('flashinfer-python')
except Exception: fi = 'absent'
print(f'OK: vllm={vllm.__version__} transformers={transformers.__version__} flashinfer={fi}')
print('OK: Qwen3_5 arch family registered (dense + MTP)')
" || die "runtime check FAILED: wrong/old image — try IMAGE=vllm/vllm-openai:v0.31.0-cu129-tcfix"
}

check_model_present(){   # $1 = required: "config" | "all"
  [ -d "$MODEL" ] || die "model dir missing: $MODEL (download first)"
  [ -f "$MODEL/config.json" ] || die "config.json missing in $MODEL (incomplete download?)"
  if [ "$1" = "all" ]; then
    [ -f "$MODEL/model.safetensors.index.json" ] || die "model.safetensors.index.json missing (incomplete download?)"
    local n idx_files
    n="$(ls "$MODEL"/*.safetensors 2>/dev/null | wc -l)"
    idx_files="$(python3 -c "import json,sys;print(len(set(json.load(open(sys.argv[1]))['weight_map'].values())))" "$MODEL/model.safetensors.index.json" 2>/dev/null || echo '?')"
    [ "$n" -lt "$EXPECTED_SHARDS" ] && log "WARNING: only $n/$EXPECTED_SHARDS shards on disk (index references $idx_files)"
    for f in mtp.safetensors outside.safetensors; do
      [ -f "$MODEL/$f" ] || die "$f missing (MTP head / visual+embeddings shard) — incomplete download"
    done
    log "model present: $n shards on disk (index: $idx_files files), mtp + outside present"
  else
    log "model config present: $MODEL"
  fi
}

require_gpus_free(){
  local s
  for s in $OTHER_SERVES; do
    if docker ps --filter name="$s" --format '{{.Names}}' | grep -q "$s"; then
      die "$s is running (holds VRAM). Stop it first: docker rm -f $s"
    fi
  done
  local used
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  for u in $used; do
    [ "$u" -gt 2000 ] && die "a GPU still holds ${u} MiB and no known serve container owns it — check nvidia-smi --query-compute-apps before launching"
  done
}

resolve_offload_gb(){
  log "CPU_OFFLOAD_GB=${CPU_OFFLOAD_GB} (TP=$TP; 29 GiB weights fit a 72 GB card — offload not needed)"
}

check_numa_topology(){
  # ncclCuMemHostEnable probes cuMemCreate on each GPU's local NUMA node at comm init; a
  # memory-less node (pulled DIMMs) segfaults instead of failing gracefully. See SYSTEM-SPEC.md §2.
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

check_capture_alive(){
  # Instances 3/6/7/8 pattern: capture container "up" but klog not growing. Verify mtime, not liveness.
  local capdir="/buffer/powertrip"
  local latest; latest="$(ls -t "$capdir"/klog-*.log 2>/dev/null | head -1)"
  if [ -z "$latest" ]; then
    log "WARNING: no klog-*.log under $capdir — capture may not be writing"
    return 0
  fi
  local age; age=$(( $(date +%s) - $(stat -c %Y "$latest" 2>/dev/null || echo 0) ))
  if [ "$age" -gt 60 ]; then
    log "WARNING: $latest last wrote ${age}s ago — capture may have gone quiet. Consider: bash run-powertrip-capture.sh restart"
  else
    log "capture alive: $latest updated ${age}s ago"
  fi
}

arm_safety(){
  local cap="powertrip-capture"
  if docker ps --filter name="$cap" --format '{{.Names}}' | grep -q "$cap"; then
    log "capture already running"
  else
    bash "$REPO_DIR/run-powertrip-capture.sh" start || log "warn: capture start failed (continuing)"
  fi
  if pgrep -f "edac-ce-watch.sh" >/dev/null 2>&1; then
    log "EDAC CE watch already running"
  else
    nohup bash "$REPO_DIR/recipe/edac-ce-watch.sh" >/var/tmp/edac-ce-watch.out 2>&1 &
    log "armed EDAC CE watch"
  fi
  log "setting GPU power cap to ${GPU_POWER_CAP} W (nvidia-smi -pl; needs root — a silent no-op here is expected in agent sessions, P11)"
  nvidia-smi -pl "$GPU_POWER_CAP" >/dev/null 2>&1 || log "warn: could not issue power cap (needs root)"
  local mismatch=0
  while IFS=, read -r i limit; do
    i="$(echo "$i" | tr -d ' ')"; limit="$(echo "$limit" | tr -d ' ')"
    local limit_int="${limit%%.*}"
    if [ -n "$limit_int" ] && [ "$limit_int" -gt "$GPU_POWER_CAP" ] 2>/dev/null; then
      log "*** WARNING: gpu $i power limit is ${limit} W, NOT ${GPU_POWER_CAP} W — cap did not apply ***"
      mismatch=1
    fi
  done < <(nvidia-smi --query-gpu=index,power.limit --format=csv,noheader,nounits)
  [ "$mismatch" = "1" ] && log "*** power cap mismatch above is NOT fatal but this run has less fabric-load margin than the recipe assumes ***"
  log "CE baseline (channel G / MM4 suspect; LIFETIME totals, not per-run — see power-trip-instances.md 'Corrected findings'):"
  ras-mc-ctl --summary 2>/dev/null | grep -E "channel#6" | sed 's/^/[qwen38-27b]   /' || true
  check_capture_alive
}

drop_caches(){
  log "dropping page caches (reduce load-time RAM peak); needs root"
  sync && (echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || log "warn: drop_caches needs root (continuing)")
}

launch(){   # $1 = "dummy" | "real"
  local mode="$1" extra=()
  [ "$mode" = "dummy" ] && extra+=(--load-format dummy)
  [ "$ENFORCE_EAGER" = "1" ] && extra+=(--enforce-eager)
  [ -n "$SPEC_CONFIG" ] && extra+=(--speculative-config "$SPEC_CONFIG")
  local api_args=()
  [ -n "$API_KEY" ] && api_args+=(--api-key "$API_KEY")
  local publish="$PORT:8000"
  [ -n "$BIND_HOST" ] && publish="$BIND_HOST:$PORT:8000"
  local cumem_env=()
  if [ -n "${RESOLVED_CUMEM_HOST_ENABLE:-}" ]; then
    cumem_env+=(-e "NCCL_CUMEM_HOST_ENABLE=${RESOLVED_CUMEM_HOST_ENABLE}")
  fi
  local ar_args=(--disable-custom-all-reduce)   # house standard; moot at TP1 but harmless
  if [ "$CUSTOM_ALL_REDUCE" = "1" ]; then
    ar_args=()
    log "NOTE: CUSTOM_ALL_REDUCE=1 -> vLLM custom all-reduce enabled (house standard is 0; moot at TP1)"
  fi
  docker rm -f "$NAME" >/dev/null 2>&1
  log "launching $NAME mode=$mode IMAGE=$IMAGE TP=$TP offload=${CPU_OFFLOAD_GB}GB ctx=$MAX_MODEL_LEN seqs=$MAX_NUM_SEQS mem_util=$GPU_MEM_UTIL kv=$KV_CACHE_DTYPE eager=$ENFORCE_EAGER mtp=$([ -n "$SPEC_CONFIG" ] && echo on || echo off) NCCL_P2P_DISABLE=$NCCL_P2P_DISABLE NCCL_CUMEM_HOST_ENABLE=${RESOLVED_CUMEM_HOST_ENABLE:-<default>} publish=${BIND_HOST:-<all-ifaces>}:${PORT} auth=$([ -n "$API_KEY" ] && echo on || echo off)"
  # setsid: detach from the caller's process group — a foreground wrapper exiting must not kill
  # the run mid-creation (2026-11-15: container left in Created state when the invoking command
  # returned before docker finished creating it).
  setsid nohup docker run -d --name "$NAME" \
    --gpus all --shm-size 16g --ipc=host \
    --cap-add SYS_PTRACE --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    -v "$MODEL":/model:ro -p "$publish" \
    -e "NCCL_P2P_DISABLE=$NCCL_P2P_DISABLE" \
    -e "VLLM_USE_RUST_FRONTEND=$RUST_FRONTEND" \
    -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
    -e VLLM_ENGINE_READY_TIMEOUT_S="$ENGINE_READY_TIMEOUT_S" \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "${cumem_env[@]}" \
    "$IMAGE" \
    /model --tensor-parallel-size "$TP" \
    --served-model-name "$SERVED_MODEL" \
    --cpu-offload-gb "$CPU_OFFLOAD_GB" \
    --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" --kv-cache-dtype "$KV_CACHE_DTYPE" \
    "${ar_args[@]}" --max-parallel-loading-workers 1 \
    --host 0.0.0.0 \
    "${api_args[@]}" \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --mm-encoder-tp-mode data \
    "${extra[@]}" \
    > "$SERVE_LOG" 2>&1 &
  # confirm the container reached at least Created before returning — `docker run -d` is async
  local i=0 st=""
  while [ "$i" -lt 30 ]; do
    st="$(docker inspect "$NAME" --format '{{.State.Status}}' 2>/dev/null)" && [ -n "$st" ] && break
    sleep 1; i=$((i+1))
  done
  if [ -z "$st" ]; then
    log "ERROR: container never appeared after 30s — docker run failed; $SERVE_LOG holds the error"
    cat "$SERVE_LOG" 2>/dev/null | sed 's/^/[qwen38-27b]   /'
    return 1
  fi
  log "container created (state=$st)"
  # NOTE: `docker run -d` returns immediately and prints only the container ID, so $SERVE_LOG holds
  # a 64-char hash and nothing else. The actual vLLM output lives in `docker logs`. Do not tail
  # $SERVE_LOG for progress (cost a session ~4 min of blind sleeps, RUN-LOG R-014).
  log "launched (real load from ZFS: 29 GiB — minutes, not tens of minutes)"
  log "  progress:  docker logs -f $NAME"
  log "  wait:      bash $0 --wait"
  log "  launch err: $SERVE_LOG (container id only if the run started)"
}

wait_ready(){   # poll until the server binds, the container dies, or we time out
  local timeout="${WAIT_TIMEOUT:-3600}" t0 elapsed st created_grace=90
  t0=$(date +%s)
  log "waiting for $NAME (timeout ${timeout}s); ^C is safe, it does not stop the container"
  while :; do
    elapsed=$(( $(date +%s) - t0 ))
    st="$(docker inspect "$NAME" --format '{{.State.Status}}' 2>/dev/null)"
    if [ -z "$st" ]; then
      # grace: `docker run -d` takes seconds to CREATE the container; don't declare it gone
      # before that window closes (cost a real launch 2026-11-15 — first poll raced creation).
      if [ "$elapsed" -lt "$created_grace" ]; then sleep 5; continue; fi
      log "container $NAME is gone"; return 1; fi
    if [ "$st" != "running" ]; then
      log "FAILED after ${elapsed}s — container $st (exit $(docker inspect "$NAME" --format '{{.State.ExitCode}}' 2>/dev/null))"
      docker logs "$NAME" 2>&1 | grep -aE "RuntimeError|ValueError|AssertionError|CUDA error|No valid|not supported|Traceback" \
        | grep -avE "otel.py|please check the stack trace" | tail -3 | sed 's/^/[qwen38-27b]   /'
      log "next: snapshot it before cleanup -> bash $REPO_DIR/recipe/run-log.sh --container $NAME --stage <stage>"
      return 1
    fi
    if http_probe; then
      log "READY after ${elapsed}s — $(probe_url)"; return 0
    fi
    if [ "$elapsed" -ge "$timeout" ]; then log "timed out after ${elapsed}s (still running; keep watching docker logs -f $NAME)"; return 2; fi
    sleep 15
  done
}

status(){
  docker ps -a --filter name="$NAME" --format 'serve: {{.Names}} {{.Status}}'
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/  gpu /'
  free -g | awk 'NR==2{print "  ram used/avail GB: "$3"/"$7}'
  http_probe \
    && echo "  http: READY on :$PORT" || echo "  http: not serving on :$PORT"
  echo "  --- docker logs (last 8) ---"
  docker logs "$NAME" 2>&1 | tail -8 | sed 's/^/  /'
}

case "${1:---help}" in
  --check)  check_runtime; check_model_present config ;;
  --dummy)  check_image; check_model_present config; require_gpus_free; resolve_offload_gb; arm_safety; check_numa_topology; launch dummy ;;
  --serve)  check_image; check_model_present all; require_gpus_free; resolve_offload_gb; arm_safety; check_numa_topology; drop_caches; launch real ;;
  --wait)   wait_ready ;;
  --logs)   docker logs -f "$NAME" ;;
  --stop)   docker rm -f "$NAME" >/dev/null 2>&1 && log "stopped $NAME" || log "no $NAME running" ;;
  --status) status ;;
  *) cat <<EOF
usage: $0 --check | --dummy | --serve | --wait | --logs | --stop | --status
  --wait    poll until the server binds :$PORT, the container dies, or WAIT_TIMEOUT (default 3600s)
  --logs    follow the real vLLM output (SERVE_LOG holds only the container id)
env: MODEL IMAGE NAME PORT TP CPU_OFFLOAD_GB MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEM_UTIL
       KV_CACHE_DTYPE ENFORCE_EAGER SPEC_CONFIG GPU_POWER_CAP ENGINE_READY_TIMEOUT_S
       NCCL_CUMEM_HOST_ENABLE NCCL_P2P_DISABLE CUSTOM_ALL_REDUCE RUST_FRONTEND
       SERVE_LOG WAIT_TIMEOUT BIND_HOST API_KEY
see recipe/MODEL-CATALOG.md "Recipe B" and the header of this file for the staged plan and gates
EOF
  ;;
esac
