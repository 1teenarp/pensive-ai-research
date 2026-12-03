#!/bin/bash
# nccl-comm-bench.sh — 2-GPU NCCL all-reduce bandwidth bench, P2P off vs on.
#
# WHY: every TP2 recipe on this box runs NCCL_P2P_DISABLE=1 because the OLD board put the GPUs
# on different NUMA nodes/root complexes and P2P/CUMEM channels never completed all_reduce
# (R-000c). The NEW board (2026-10-06) reports both GPUs on one NUMA node, topo distance NODE,
# and `nvidia-smi topo -p2p r|w|wr` = OK. If NCCL P2P now WORKS and is FASTER, that retires the
# ~20-25 ms/token TP2 comm floor (MODEL-CATALOG bottleneck investigation) and unblocks
# vLLM custom all-reduce — the largest remaining decode lever for GLM-5.3-Flash-NVFP4 (2.4-2.5
# tok/s comm-bound, R-020) and Qwen3.8-FP8 (20.6 tok/s, R-036).
#
# This is the CHEAPEST stage that falsifies the hypothesis (P7): seconds of modest GPU load
# (<=256 MB buffers, no model weights), versus a 25-min dummy load to find out.
#
# REQUIRES THE GPUs TO BE FREE — stop any serve first (`docker ps`). Do NOT run while a model
# holds VRAM: the bench allocations can OOM it.
#
# usage:  bash recipe/nccl-comm-bench.sh [off|on|both]     # default both
# env:    IMAGE (default the local qwen38 patched vLLM image — any torch>=2 NCCL image works)
#         MAX_MB (default 256), SIZES (default "1 8 64 256" MB)
#
# Reads back what NCCL actually chose (`NCCL_DEBUG=INFO`, the "via P2P/direct pointer|SHM"
# channel lines) — liveness != working (P4): we want the transport, not just a number.
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen38-flash-next-patched}"
SIZES="${SIZES:-1 8 64 256}"
MODE="${1:-both}"
OUT_DIR="${OUT_DIR:-/var/tmp/nccl-bench}"
mkdir -p "$OUT_DIR"

log(){ echo "[nccl-bench] $*"; }
die(){ log "ERROR: $*"; exit 1; }

command -v docker >/dev/null || die "docker not found"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE missing; point IMAGE at any torch+NCCL image"

# Refuse to run while a serve holds VRAM (exclusivity, launcher-contract #4).
BUSY="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000 {n++} END{print n+0}')"
[ "$BUSY" = "0" ] || die "a GPU reports >2 GB in use — a serve is running. Stop it first (docker ps); this bench must not steal VRAM from a live server."

PY='
import os, time, torch, torch.distributed as dist
rank = int(os.environ["RANK"]); sizes = [int(x) for x in os.environ["BENCH_SIZES"].split()]
dist.init_process_group("nccl"); torch.cuda.set_device(rank)
W = dist.get_world_size()
def bench(nbytes):
    n = nbytes // 4
    # Use int64 for exact arithmetic (float32 loses int precision above 2^24), cast to float32 for NCCL
    base = (torch.arange(n, dtype=torch.int64) % 977).float()  # exact
    x = base.to("cuda") + (rank + 1)
    # rank r holds (arange%977) + (r+1); NCCL all_reduce sums -> 2*(arange%977) + 3
    ref = (2 * (torch.arange(n, dtype=torch.int64) % 977).float() + 3)[:65536]
    for _ in range(3): dist.all_reduce(x)           # warmup (P6: discard); in-place, values compound
    torch.cuda.synchronize(); t0 = time.perf_counter(); iters = 10
    for _ in range(iters): dist.all_reduce(x)
    torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / iters
    algbw = nbytes / dt / 1e9; busbw = algbw * 2 * (W - 1) / W
    # all_reduce is IN-PLACE, so check correctness on a fresh tensor after the timed loop
    xc = base.to("cuda") + (rank + 1)
    dist.all_reduce(xc); torch.cuda.synchronize()
    ok = int((xc[:65536].cpu() == ref).all())
    return dt * 1e6, algbw, busbw, ok
if rank != 0:
    import builtins; builtins.print = lambda *a, **k: None
for mb in sizes:
    us, alg, bus, ok = bench(mb * 1024 * 1024)
    status = "CORRECT" if ok else "CORRUPT"
    print(f"size={mb:>4} MB  t={us:>9.1f} us  algbw={alg:>6.2f} GB/s  busbw={bus:>6.2f} GB/s  result={status}", flush=True)
dist.destroy_process_group()
'
SCRIPT="$OUT_DIR/bench.py"
printf '%s\n' "$PY" > "$SCRIPT"

# --- Stage A: raw peer-data integrity gate (KNOWLEDGE §1 / evidence/p2p-probe-2026-09-24).
# On the OLD board `topo -p2p` said OK while every peer write landed as zeros. Driver-level OK
# is necessary, NOT sufficient (P4). Abort the P2P-on case on CORRUPT.
integrity_gate(){
  log "peer-data integrity gate (verify.py, the 2026-09-24 acceptance test)..."
  local out; out="$(docker run --rm --gpus all -v "$REPO_ROOT/evidence/p2p-probe-2026-09-24/scripts":/probe:ro \
    --entrypoint python3 "$IMAGE" /probe/verify.py 2>&1)"; echo "$out"
  if echo "$out" | grep -q CORRUPT || ! echo "$out" | grep -q 'mismatches 0/'; then
    log "GATE FAILED: peer writes still silently corrupt on the new board — do NOT run the p2p-on"
    log "case or lift NCCL_P2P_DISABLE anywhere. Record this and stop."
    return 1
  fi
  log "GATE PASSED: peer data is correct both directions — p2p-on case allowed."
  return 0
}

run_case(){   # $1 = p2p 0|1
  local p2p="$1" tag logf infof rc
  [ "$p2p" = "1" ] && tag="p2p-off" || tag="p2p-on"
  logf="$OUT_DIR/$tag.tsv"; infof="$OUT_DIR/$tag.nccl-info.txt"
  log "=== case $tag (NCCL_P2P_DISABLE=$p2p) ==="
  docker run --rm --gpus all --ipc=host --shm-size 8g \
    -v "$OUT_DIR":/nccl-bench \
    -e NCCL_P2P_DISABLE="$p2p" -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,GRAPH \
    -e BENCH_SIZES="$SIZES" \
    --entrypoint python3 "$IMAGE" \
    -m torch.distributed.run --nproc-per-node 2 --master-port 29511 /nccl-bench/bench.py \
    >"$logf" 2>"$infof"
  rc=$?
  cat "$logf"
  [ "$rc" = 0 ] || { log "case $tag FAILED (rc=$rc) — full NCCL log: $infof"; tail -25 "$infof"; return "$rc"; }
  # Read back the transport NCCL actually selected (P4).
  log "transport evidence ($tag):"
  grep -aoE 'Channel [0-9]+ : [0-9]+/0 -> [0-9]+/1 via [A-Za-z/ ]+' "$infof" | sort -u | head -6 \
    || grep -aiE 'via P2P|via SHM|via NET|P2P is disabled|using P2P' "$infof" | sort -u | head -8 \
    || log "  (no channel-transport lines matched — inspect $infof manually)"
}

case "$MODE" in
  off)  run_case 1 ;;
  on)   integrity_gate && run_case 0 ;;
  both) run_case 1 && { integrity_gate && run_case 0; } && log "compare busbw + transport lines above. P2P 'on' only counts if the integrity gate PASSED, NCCL SELECTED P2P/direct AND it is faster. Baseline reference: host-RAM-bounce TP2 gave the ~20-25 ms/token comm floor (catalog bottleneck study)." ;;
  *)    die "usage: $0 [off|on|both]" ;;
esac
