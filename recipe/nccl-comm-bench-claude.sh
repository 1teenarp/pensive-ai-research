#!/usr/bin/env bash
# nccl-comm-bench.sh — 2-GPU NCCL all-reduce bench: P2P off vs on, small-message LATENCY and bandwidth.
#
# WHY: every TP2 recipe on this box runs NCCL_P2P_DISABLE=1 because the OLD board put the GPUs
# on different NUMA nodes/root complexes and P2P/CUMEM channels never completed all_reduce
# (R-000c). The NEW board (2026-10-06) reports both GPUs on one NUMA node, topo distance NODE,
# and `nvidia-smi topo -p2p r|w` = OK. If NCCL P2P now WORKS and is FASTER, that retires the
# ~20-25 ms/token TP2 comm floor (MODEL-CATALOG bottleneck investigation) and unblocks
# vLLM custom all-reduce — the largest remaining decode lever for GLM-5.3-Flash-NVFP4 (2.4-2.5
# tok/s comm-bound, R-020) and Qwen3.8-FP8 (20.6 tok/s, R-036).
#
# Cheapest stage that falsifies the hypothesis (P7): seconds of GPU load, no model weights.
#
# WHAT IT MEASURES
#   Decode-time TP all-reduces are SMALL (hidden x batch x 2 B ~ KBs), so they are latency-bound.
#   Big-buffer busbw alone cannot tell you whether the per-token comm floor moves, so every case
#   reports per-call latency at small sizes AND busbw at large sizes.
#
# CASES (each in its own container, each with a hang timeout — the old board HUNG, not errored)
#   off     NCCL_P2P_DISABLE=1                          baseline: SHM / host-RAM bounce (today's recipes)
#   on      P2P allowed, NCCL default path cutoff       what you get by just deleting NCCL_P2P_DISABLE.
#                                                       NCCL may still pick SHM here: nvidia-smi "NODE"
#                                                       is NCCL path "PHB", beyond its default cutoff on
#                                                       some CPUs.
#   sys     P2P allowed + NCCL_P2P_LEVEL=SYS            forces P2P at any intra-node distance
#   legacy  sys + NCCL_CUMEM_ENABLE=0                   legacy cudaIpc instead of cuMem — isolates the
#                                                       CUMEM-channel failure mode seen on the old board
#
# A P2P case only counts if: integrity gate PASSED, run completed (no hang), results CORRECT on
# both ranks over the WHOLE buffer, NCCL actually SELECTED P2P (read back from its log, P4), and it
# is FASTER than `off` (small-message latency is the decode-relevant number).
#
# REQUIRES THE GPUs TO BE FREE — stop any serve first (`docker ps`).
#
# usage:  bash recipe/nccl-comm-bench.sh [all|off|on|sys|legacy ...]     # default: all
# env:    IMAGE          torch+NCCL image (default: local qwen38 patched vLLM image)
#         GPUS           GPU indices to use (default 0,1)
#         SIZES          message sizes, K/M/G suffixes (default "8K 64K 512K 4M 32M 256M")
#         DTYPE          bf16|fp16|fp32 (default bf16, matches the models)
#         TRIALS         timed trials per size, median reported (default 5)
#         MAX_ITERS      cap on all-reduces per trial (default 1000; small sizes use the cap)
#         CASE_TIMEOUT   seconds before a case is declared HUNG and killed (default 180)
#         ARS_PER_TOKEN  all-reduces per decoded token (~2 x layers); if set, prints a
#                        per-token comm estimate at DECODE_SIZE (eager lower bound, not graphs)
#         DECODE_SIZE    message size for that estimate (default: smallest of SIZES)
#         MIN_GAIN       speedup ratio that counts as "faster" (default 1.05)
#         OUT_DIR        evidence root (default /var/tmp/nccl-bench); each run gets a timestamped dir
#         PROBE_DIR      dir holding verify.py (default evidence/p2p-probe-2026-09-24/scripts)
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen38-flash-next-patched}"
GPUS="${GPUS:-0,1}"
SIZES="${SIZES:-8K 64K 512K 4M 32M 256M}"
DTYPE="${DTYPE:-bf16}"
TRIALS="${TRIALS:-5}"
MAX_ITERS="${MAX_ITERS:-1000}"
CASE_TIMEOUT="${CASE_TIMEOUT:-180}"
ARS_PER_TOKEN="${ARS_PER_TOKEN:-0}"
MIN_GAIN="${MIN_GAIN:-1.05}"
PROBE_DIR="${PROBE_DIR:-$REPO_ROOT/evidence/p2p-probe-2026-09-24/scripts}"
OUT_DIR="${OUT_DIR:-/var/tmp/nccl-bench}/$(date +%Y%m%d-%H%M%S)"
RUN_ID="nccl-bench-$$"

log(){ echo "[nccl-bench] $*"; }
die(){ log "ERROR: $*"; exit 1; }
usage(){ sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//'; }

# ---------------------------------------------------------------- args
CASES=()
[ $# -eq 0 ] && set -- all
for a in "$@"; do
  case "$a" in
    all|both)          CASES+=(off on sys legacy) ;;
    off|on|sys|legacy) CASES+=("$a") ;;
    -h|--help)         usage; exit 0 ;;
    *)                 die "unknown case '$a' (use: all|off|on|sys|legacy)" ;;
  esac
done

case "$DTYPE" in bf16|fp16|fp32) ;; *) die "DTYPE must be bf16|fp16|fp32" ;; esac

to_bytes(){
  local s="$1" n="${1%[KkMmGg]}"
  case "$s" in
    *[Kk]) echo $((n * 1024)) ;;
    *[Mm]) echo $((n * 1024 * 1024)) ;;
    *[Gg]) echo $((n * 1024 * 1024 * 1024)) ;;
    *)     echo "$n" ;;
  esac
}
SIZES_BYTES=""
for s in $SIZES; do
  [[ "${s%[KkMmGg]}" =~ ^[0-9]+$ ]] || die "bad size '$s' in SIZES"
  SIZES_BYTES+="$(to_bytes "$s") "
done
SMALL="$(printf '%s\n' $SIZES_BYTES | sort -n | head -1)"
BIG="$(printf '%s\n' $SIZES_BYTES | sort -n | tail -1)"
if [ -n "${DECODE_SIZE:-}" ]; then
  [[ "${DECODE_SIZE%[KkMmGg]}" =~ ^[0-9]+$ ]] || die "bad DECODE_SIZE '$DECODE_SIZE'"
  DECODE_B="$(to_bytes "$DECODE_SIZE")"
  printf '%s\n' $SIZES_BYTES | grep -qx "$DECODE_B" || die "DECODE_SIZE must be one of SIZES"
else
  DECODE_B="$SMALL"
fi

# ---------------------------------------------------------------- preflight
command -v docker >/dev/null     || die "docker not found"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE missing; point IMAGE at any torch+NCCL image"

NGPU="$(nvidia-smi -i "$GPUS" --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)"
[ "$NGPU" = "2" ] || die "GPUS=$GPUS resolves to $NGPU GPU(s); need exactly 2"

# Refuse to run while a serve holds VRAM (exclusivity, launcher-contract #4).
BUSY="$(nvidia-smi -i "$GPUS" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000 {n++} END{print n+0}')"
[ "$BUSY" = "0" ] || die "a GPU reports >2 GB in use — a serve is running. Stop it first (docker ps); this bench must not steal VRAM from a live server."

mkdir -p "$OUT_DIR" || die "cannot create $OUT_DIR"

cleanup(){
  local ids; ids="$(docker ps -aq --filter "name=$RUN_ID" 2>/dev/null)"
  [ -n "$ids" ] && docker rm -f $ids >/dev/null 2>&1
  return 0
}
trap cleanup EXIT INT TERM

# Evidence: what the box looked like when this ran.
{
  echo "date:   $(date -Is)"
  echo "image:  $IMAGE  $(docker image inspect -f '{{.Id}}' "$IMAGE")"
  echo "gpus:   $GPUS   sizes: $SIZES   dtype: $DTYPE   trials: $TRIALS   max_iters: $MAX_ITERS"
  echo "cases:  ${CASES[*]}"
  echo; nvidia-smi -i "$GPUS" --query-gpu=index,name,pci.bus_id,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv
  echo; nvidia-smi topo -m
  echo; echo "topo -p2p r:"; nvidia-smi topo -p2p r
  echo; echo "topo -p2p w:"; nvidia-smi topo -p2p w
} >"$OUT_DIR/system.txt" 2>&1

# ---------------------------------------------------------------- bench program
cat >"$OUT_DIR/bench.py" <<'PY'
import os, datetime, statistics
import torch, torch.distributed as dist

local = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)                      # before init, so NCCL binds the right device
dev = torch.device("cuda", local)
tmo = datetime.timedelta(seconds=120)
try:
    dist.init_process_group("nccl", device_id=dev, timeout=tmo)
except TypeError:                                 # torch < 2.3 has no device_id
    dist.init_process_group("nccl", timeout=tmo)
rank, W = dist.get_rank(), dist.get_world_size()
assert W == 2, f"expected 2 ranks, got {W}"

DTN = os.environ.get("BENCH_DTYPE", "bf16")
DT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[DTN]
ESZ = torch.empty((), dtype=DT).element_size()
# Pattern modulus keeps every value and every 2-rank sum exactly representable
# (bf16 represents integers exactly up to 256; max sum here is 2*63+3 = 129).
MOD = 977 if DT == torch.float32 else 64
SIZES = [int(s) for s in os.environ["BENCH_SIZES_BYTES"].split()]
TRIALS = int(os.environ.get("BENCH_TRIALS", "5"))
MAX_ITERS = int(os.environ.get("BENCH_MAX_ITERS", "1000"))

def say(msg):
    if rank == 0:
        print(msg, flush=True)

def agree(v, op):
    """Combine a scalar across ranks so rank 0 reports for BOTH."""
    t = torch.tensor([float(v)], device=dev, dtype=torch.float64)
    dist.all_reduce(t, op=op)
    return t.item()

def correct(n):
    """Whole-buffer check, both ranks. NCCL splits buffers across channels, so a prefix check can miss corruption."""
    base = (torch.arange(n, device=dev, dtype=torch.int32) % MOD).to(DT)
    x = base + (rank + 1)              # rank0: base+1, rank1: base+2  ->  sum = 2*base + 3
    dist.all_reduce(x)
    torch.cuda.synchronize()
    ok = bool(torch.equal(x, 2 * base + 3))
    del base, x
    return int(agree(ok, dist.ReduceOp.MIN))

def latency_us(n, iters):
    # Values don't affect NCCL speed; zeros can't overflow across thousands of in-place sums.
    x = torch.zeros(n, device=dev, dtype=DT)
    for _ in range(min(50, iters)):    # warmup (P6: discard) — also builds the communicator/channels
        dist.all_reduce(x)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    trials = []
    for _ in range(TRIALS):
        agree(0, dist.ReduceOp.SUM)    # line both ranks up before each timed trial
        s.record()
        for _ in range(iters):
            dist.all_reduce(x)
        e.record(); e.synchronize()
        trials.append(s.elapsed_time(e) * 1e3 / iters)
    del x
    lat = agree(statistics.median(trials), dist.ReduceOp.MAX)   # the slower rank is the real cost
    spread = agree(max(trials) / min(trials), dist.ReduceOp.MAX)
    return lat, spread

v = torch.cuda.nccl.version()
v = ".".join(map(str, v)) if isinstance(v, tuple) else str(v)
say(f"META torch={torch.__version__} nccl={v} dtype={DTN} gpu={torch.cuda.get_device_name(dev).replace(' ', '_')}")
for nbytes in SIZES:
    n = max(1, nbytes // ESZ); nb = n * ESZ
    ok_pre = correct(n)
    iters = max(20, min(MAX_ITERS, int(4e9 // nb)))
    lat, spread = latency_us(n, iters)
    ok_post = correct(n)
    alg = nb / (lat * 1e-6) / 1e9
    bus = alg * 2 * (W - 1) / W
    say(f"RESULT bytes={nb} lat_us={lat:.2f} algbw={alg:.3f} busbw={bus:.3f} spread={spread:.2f} iters={iters} correct={ok_pre & ok_post}")
say("DONE")
dist.destroy_process_group()
PY

# ---------------------------------------------------------------- helpers
crun(){   # $1 container name, $2 stdout file, $3 stderr file, rest = docker run args
  local name="$1" out="$2" err="$3" rc; shift 3
  timeout "$CASE_TIMEOUT" docker run --rm --name "$name" "$@" >"$out" 2>"$err"
  rc=$?
  [ "$rc" -eq 124 ] && docker rm -f "$name" >/dev/null 2>&1
  return "$rc"
}

case_env(){
  case "$1" in
    off)    echo "NCCL_P2P_DISABLE=1" ;;
    on)     echo "NCCL_P2P_DISABLE=0" ;;
    sys)    echo "NCCL_P2P_DISABLE=0 NCCL_P2P_LEVEL=SYS" ;;
    legacy) echo "NCCL_P2P_DISABLE=0 NCCL_P2P_LEVEL=SYS NCCL_CUMEM_ENABLE=0" ;;
  esac
}

field(){  # $1 results file, $2 bytes, $3 key  -> value
  awk -v b="$2" -v k="$3" '$1=="RESULT"{
      delete f; for (i = 2; i <= NF; i++) { split($i, kv, "="); f[kv[1]] = kv[2] }
      if (f["bytes"] == b) { print f[k]; exit } }' "$1" 2>/dev/null
}

transport_of(){  # -> P2P | SHM | P2P+SHM | NET | NONE   (what NCCL actually selected, P4)
  local tx
  tx="$(cat "$OUT_DIR/$1".nccl.*.log 2>/dev/null | grep -aoE 'via (P2P|SHM|NET)' | awk '{print $2}' | sort -u | paste -sd+ -)"
  echo "${tx:-NONE}"
}

# ---------------------------------------------------------------- stage A: integrity gate
# KNOWLEDGE §1 / evidence/p2p-probe-2026-09-24: on the OLD board `topo -p2p` said OK while every
# peer write landed as zeros. Driver-level OK is necessary, NOT sufficient (P4).
integrity_gate(){
  local f="$OUT_DIR/integrity-gate.txt" rc
  if [ ! -f "$PROBE_DIR/verify.py" ]; then
    log "GATE FAILED: $PROBE_DIR/verify.py not found — cannot prove peer-data integrity, refusing P2P cases."
    return 1
  fi
  log "peer-data integrity gate (verify.py, the 2026-09-24 acceptance test)..."
  crun "$RUN_ID-gate" "$f" "$f.stderr" --gpus all -e CUDA_VISIBLE_DEVICES="$GPUS" \
    -v "$PROBE_DIR":/probe:ro --entrypoint python3 "$IMAGE" /probe/verify.py
  rc=$?
  cat "$f.stderr" >>"$f"; rm -f "$f.stderr"
  sed 's/^/  | /' "$f"
  if [ "$rc" -eq 124 ]; then log "GATE FAILED: verify.py HUNG (>${CASE_TIMEOUT}s)"; return 1; fi
  if [ "$rc" -ne 0 ];   then log "GATE FAILED: verify.py exited rc=$rc"; return 1; fi
  if grep -q CORRUPT "$f" || grep -qE 'mismatches [1-9][0-9]*/' "$f" || ! grep -q 'mismatches 0/' "$f"; then
    log "GATE FAILED: peer writes are not verifiably correct in both directions — do NOT lift"
    log "NCCL_P2P_DISABLE anywhere. Record this and stop."
    return 1
  fi
  log "GATE PASSED: peer data is correct in both directions — P2P cases allowed."
  return 0
}

# ---------------------------------------------------------------- stage B: cases
declare -A STATUS=() TX=() OK=() LAT=() DLAT=() BW=()

run_case(){
  local c="$1" res="$OUT_DIR/$1.results.txt" err="$OUT_DIR/$1.stderr.txt" rc kv
  local -a envargs=()
  for kv in $(case_env "$c"); do envargs+=(-e "$kv"); done
  log "=== case $c   ($(case_env "$c")) ==="
  crun "$RUN_ID-$c" "$res" "$err" \
    --gpus all --ipc=host -e CUDA_VISIBLE_DEVICES="$GPUS" \
    -v "$OUT_DIR":/nccl-bench \
    "${envargs[@]}" \
    -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,GRAPH,ENV,P2P,SHM \
    -e NCCL_DEBUG_FILE="/nccl-bench/$c.nccl.%h.%p.log" \
    -e BENCH_SIZES_BYTES="$SIZES_BYTES" -e BENCH_DTYPE="$DTYPE" \
    -e BENCH_TRIALS="$TRIALS" -e BENCH_MAX_ITERS="$MAX_ITERS" \
    --entrypoint python3 "$IMAGE" \
    -m torch.distributed.run --standalone --nproc-per-node 2 /nccl-bench/bench.py
  rc=$?

  if   [ "$rc" -eq 124 ];                 then STATUS[$c]="HUNG"
  elif [ "$rc" -ne 0 ];                   then STATUS[$c]="FAIL(rc=$rc)"
  elif ! grep -q '^DONE' "$res";          then STATUS[$c]="INCOMPLETE"
  else                                         STATUS[$c]="ok"
  fi

  TX[$c]="$(transport_of "$c")"
  OK[$c]="$(awk '$1=="RESULT"{n++; if ($NF != "correct=1") bad++} END{print (n > 0 && bad == 0) ? 1 : 0}' "$res" 2>/dev/null)"
  LAT[$c]="$(field "$res" "$SMALL" lat_us)"
  DLAT[$c]="$(field "$res" "$DECODE_B" lat_us)"
  BW[$c]="$(field "$res" "$BIG" busbw)"

  grep '^META' "$res" | sed 's/^META /  /'
  awk 'function hb(b) { return b >= 1048576 ? b/1048576 "M" : (b >= 1024 ? b/1024 "K" : b "B") }
       $1=="RESULT"{ delete f; for (i = 2; i <= NF; i++) { split($i, kv, "="); f[kv[1]] = kv[2] }
         printf "  %6s  lat %9.1f us   busbw %7.2f GB/s   spread %.2fx   %s\n",
                hb(f["bytes"]), f["lat_us"], f["busbw"], f["spread"], (f["correct"] == 1 ? "CORRECT" : "CORRUPT") }' "$res"
  log "  status=${STATUS[$c]}  transport=${TX[$c]}"
  cat "$OUT_DIR/$c".nccl.*.log 2>/dev/null | grep -aoE 'via [A-Za-z0-9/]+' | sort | uniq -c | sed 's/^/    /'
  if [ "${STATUS[$c]}" != ok ]; then
    log "  last lines of stderr ($err):"; tail -15 "$err" | sed 's/^/    | /'
  fi
}

verdict(){
  local c="$1"
  case "${STATUS[$c]:-}" in
    ok) ;;
    "") echo "not run"; return ;;
    *)  echo "${STATUS[$c]} — see $OUT_DIR/$c.*"; return ;;
  esac
  [ "${OK[$c]}" = 1 ] || { echo "CORRUPT — wrong all-reduce results; never lift NCCL_P2P_DISABLE"; return; }
  [ "$c" = off ]      && { echo "baseline"; return; }
  [ "${TX[$c]}" = P2P ] || { echo "NOT P2P — NCCL selected ${TX[$c]}; says nothing about P2P speed"; return; }
  [ "${STATUS[off]:-}" = ok ] && [ "${OK[off]:-0}" = 1 ] || { echo "P2P selected + correct; no valid 'off' baseline to compare"; return; }
  awk -v ol="${LAT[off]}" -v cl="${LAT[$c]}" -v ob="${BW[off]}" -v cb="${BW[$c]}" -v g="$MIN_GAIN" 'BEGIN{
      rl = ol / cl; rb = cb / ob
      if      (rl >= g && rb >= g) v = "WIN"
      else if (rl >= g)            v = "WIN (latency only — what decode needs)"
      else if (rb >= g)            v = "bandwidth only — small-message latency NOT better (decode unlikely to improve)"
      else                         v = "P2P works but is NOT faster"
      printf "%s   [small-msg latency %.2fx, big-msg busbw %.2fx vs off]", v, rl, rb }'
}

# ---------------------------------------------------------------- run
log "evidence dir: $OUT_DIR"
GATE="n/a"
for c in "${CASES[@]}"; do [ "$c" = off ] && { run_case off; break; }; done
for c in "${CASES[@]}"; do
  [ "$c" = off ] && continue
  if [ "$GATE" = "n/a" ]; then
    if integrity_gate; then GATE=passed; else GATE=failed; fi
  fi
  if [ "$GATE" = passed ]; then run_case "$c"; else STATUS[$c]="SKIPPED(gate failed)"; fi
done

# ---------------------------------------------------------------- summary
hsize(){ awk -v b="$1" 'BEGIN{ print (b >= 1048576 ? b/1048576 "M" : (b >= 1024 ? b/1024 "K" : b "B")) }'; }
echo
log "================ SUMMARY  (dtype=$DTYPE, gate=$GATE) ================"
printf '  %-7s %-22s %-9s %-8s %14s %16s' case status transport correct "lat@$(hsize "$SMALL") us" "busbw@$(hsize "$BIG") GB/s"
[ "$ARS_PER_TOKEN" -gt 0 ] 2>/dev/null && printf ' %16s' "comm ms/token"
echo
ANY_WIN=0; ANY_CORRUPT=0
for c in off on sys legacy; do
  [ -n "${STATUS[$c]:-}" ] || continue
  printf '  %-7s %-22s %-9s %-8s %14s %16s' "$c" "${STATUS[$c]}" "${TX[$c]:--}" \
    "$([ "${OK[$c]:-}" = 1 ] && echo yes || { [ "${STATUS[$c]}" = ok ] && echo NO || echo -; })" \
    "${LAT[$c]:--}" "${BW[$c]:--}"
  if [ "$ARS_PER_TOKEN" -gt 0 ] 2>/dev/null; then
    if [ -n "${DLAT[$c]:-}" ]; then printf ' %16s' "$(awk -v l="${DLAT[$c]}" -v n="$ARS_PER_TOKEN" 'BEGIN{printf "%.2f", l * n / 1000}')"
    else printf ' %16s' -; fi
  fi
  echo
done
echo
for c in off on sys legacy; do
  [ -n "${STATUS[$c]:-}" ] || continue
  v="$(verdict "$c")"
  printf '  %-7s %s\n' "$c" "$v"
  case "$v" in WIN*) ANY_WIN=1 ;; CORRUPT*) ANY_CORRUPT=1 ;; esac
  [ "${STATUS[$c]}" = ok ] && [ "${OK[$c]:-}" != 1 ] && ANY_CORRUPT=1
done
echo
[ "$ARS_PER_TOKEN" -gt 0 ] 2>/dev/null && \
  log "comm ms/token = latency@$(hsize "$DECODE_B") x $ARS_PER_TOKEN all-reduces (eager lower bound; reference: ~20-25 ms/token TP2 floor)."
if [ "$ANY_WIN" = 1 ]; then
  log "NEXT: carry the winning case's env (above) into ONE TP2 recipe and re-measure tok/s end-to-end."
  log "      vLLM custom all-reduce runs its own P2P check and caches the result"
  log "      (gpu_p2p_access_cache_for_*.json under the vLLM cache dir) — delete any copy from the old"
  log "      board, then confirm in the serve log that custom all-reduce is actually enabled."
fi
log "evidence: $OUT_DIR  (system.txt, integrity-gate.txt, <case>.results.txt, <case>.nccl.*.log)"
[ "$ANY_CORRUPT" = 1 ] && exit 3
exit 0
