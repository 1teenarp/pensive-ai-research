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
# 2026-12-14 (REOPEN): deepseek-ai/DeepSeek-V4.1-Flash-1214 verified the same weights as the R-044
# build — 48/48 shard sizes identical, config.json identical, index total_size identical (475.2 GiB).
# This is a reopen of the FP8 path, not a new model. R-044 closed it on the 751 GiB machine
# (structural ~667 GiB + construction-time pinning ramp OOM'd the host). Reopen conditions met:
# RAM now 1003 GiB (+ ~479 GiB reclaimable ZFS ARC on top), iommu=pt P2P live (R-049/R-050),
# driver 595.112.07 matched, ECC clean (0 CE this boot), clean poweroff 12-12 (not a trip).
# Stage 0 re-passed 2026-12-14 on BOTH v0.31.0-cu129-tcfix AND vllm/vllm-openai:nightly
# (0.34.1rc1.dev353). NO --dummy runs for this model, ever (R-045/R-046: the dummy tool itself
# materializes every layer and OOMs the host; all structural gates were already proven in A2–A7).
# A host-RAM sampler (5 s MemAvailable+Shmem) is armed on --serve to capture the ramp curve — the
# exact datum R-047/R-048 had to improvise.
#
# 2026-12-14/15 OUTCOME (R-085→R-086): attempt #1 on tcfix PROVED the reopen (ramp plateaued at
# 786 GiB Shmem, weights loaded 54 min, P2P/CUMEM confirmed) but DIED at profile_run: DeepGEMM's
# sm_120f JIT kernels hard-`#error` "require CUDA 13.0 or newer" — the whole cu129 image family is
# structurally dead for this model on sm_120. Attempt #2 on `nightly` (nvcc 13.2), ONE variable
# changed: **STAGE 2 PASSED** — bound :8094 in 66 min (weights 2596 s), steady 3.4 tok/s decode
# (ITL 298 ms, eager c=1 — conservative floor by design), TTFT 2.66 s, KV arena 7.4M tokens
# (112.9× @ 65k), Shmem plateau 786 GiB stable, 0 CE. IMAGE default is now nightly. Stage 3
# levers (graphs → DSpark → ctx/offload) per recipe §4.
#
# 2026-12-15 OPTIMIZATION SESSION (R-089…R-096) — defaults below are the verified end-state:
# graphs perf-neutral (decode is stall-bound: 100% util @ ~91 W; 295 vs 298 ms); seqs=8 → 2.3×
# aggregate; dspark REJECTED (0.51× — 1.13 s rounds at 31% acceptance vs 298 ms steps); arena
# 57→12 GiB frees VRAM (placement-neutral by itself); **the offload cap is the real lever** —
# below the offloader's natural ~138.74 GiB/worker it forces GPU residency at ~2 ms ITL per GiB
# moved: 200→120→100 = 1.37× (298→217 ms, 3.4→4.62 tok/s single-stream). FINAL verified:
# 4.60 tok/s single, 10.6 tok/s 8-way aggregate. NVMe dev-copy (MODEL= override) cuts loads
# 66→~20 min; canonical MODEL default stays on /trunk.
#
# 2026-12-16 RESIDENCY LADDER CONTINUED (R-097/R-098): arena 12→6 GiB (777k tok = 11.86× — still
# covers 8×65k worst case) bought two more cap steps: 95 → 209 ms/4.79 tok/s, 90 → **196 ms /
# 5.09 tok/s single-stream (1.52× vs the 298 ms baseline) and 11.6 tok/s 8-way aggregate**.
# Marginal rate held ~2.3 ms/GiB at the edge; margin settled at ~9.8 GiB/card — the documented
# floor. Defaults promoted to cap 90 + 6 GiB arena. WATCH RULE: overnight VRAM creep was
# +2.1 GiB/18h at cap-100 — if margin <5 GiB or loads misbehave, back off to 92/95.
#
# 2026-12-17 CONTEXT LADDER (R-104/R-105): MAX_MODEL_LEN 65536 → 262144 → 524288, both PROVEN
# with zero measured decode cost. Prefill ~1.15 ms/tok LINEAR to ≥438K depth (512K prompt ≈
# 10 min TTFT); deep-context ITL = short-context ITL (103.7–104.6 ms from 44 tok to 438K);
# needle retrieval perfect at 30 %+85 % depth of 438K; 2×218K concurrent admitted wait=0.
# The KV readback is ctx-DEPENDENT (sparse-KV arch: bounded HiSparseHot region + SWA replay
# on layers 21–39; only 4 indexer layers linear in L) — the promoted 4 GiB arena reads back
# 1,630,343 tok = 3.11× @ 512K (6 GiB for reference: 777k @ 65k / 1.87M @ 256k / 2.45M @ 512k):
# RE-READ "Maximum concurrency" after every ctx change. `--init` added to docker run (R-029
# zombie hygiene; the R-104 --stop hit a ~2-min unreaped-pid window). Preempt counter increments
# 1/request on this arch (hisparse spill path) — NOT KV-pressure preemption.
#
# 2026-12-18 P2 EXPERT-STAGING PATCH (PROMOTED, R-122/R-124): the decode step was 91 % a serial
# 27-layer UVA-offloaded MoE chain (R-113: 27 × 3.49 ms = 94.18 ms). The promoted overlay
# recipe/experiments/deep_gemm_moe_p2.py bind-mounts over vLLM's deep_gemm_moe.py and, for decode
# batches rows<=12 on UVA-offloaded layers, (1) de-duplicates routed expert ids on GPU with a
# Triton kernel (first-appearance unique ids + local remap; graph-safe, no host sync),
# (2) copies ONLY the unique active experts' w1/w1s/w2/w2s from UVA host memory into a 0.63 GiB
# GPU staging buffer via a vectorized int64 Triton copy kernel (preserving the TMA-aligned scale
# strides; 25.6 GB/s vs 14 GB/s byte/strided index_select), and (3) runs the SAME DeepGEMM
# kernels on the local slot ids. Prefill (>12 rows) and GPU-resident layers bypass it entirely.
# MEASURED (R-122, c=1/c=12, 512K/seqs12/cap90/experts/6GiB/graphs, dev-copy, loopback fork):
#   c=1  12.19 tok/s / ITL 77.7 ms  vs 9.25 / 103.8  = +31.8 % single-stream
#   c=12 24.38 tok/s / ITL 481.7 ms vs 17.23 / 688.3 = +41.5 % aggregate (U≈48 unique union)
# Accuracy: token_ids bit-identical + chosen-token logprobs max abs diff 0.0 on deterministic
# prompts across three implementations (R-118/R-120/R-122). VRAM cost 0.63 GiB/GPU. Rollback:
# P2_EXPERT_STAGING=0 restores baseline UVA path with no mount/env. Env knobs: P2_DEDUP=1,
# P2_MAX_ROWS=12, P2_MAX_SLOTS=72, P2_COPY_MODE=flat_i64, P2_COPY_BLOCK=4096,
# P2_PATCH_FILE=<path>.
#
# 2026-12-20 P2.8/P1 BOUNDARY-CAP + ARENA SQUEEZE (PROMOTED, R-131…R-134; R-136 relaunch):
# the UVA offloader checks the budget BEFORE each whole parameter and never splits one, so a
# fractional --cpu-offload-gb lands on an exact whole-layer boundary (first prefix-sum >= cap).
# Per-rank host MoE layer = w1 2.109375 + w1s 0.1318359375 + w2 1.0546875 + w2s 0.06591796875
# = 3.36181640625 GiB; baseline cap-90 readback 90.703125 = 26 full layers 0–25 + layer26
# w1+w1s+w2 (its w2s already resident). PROMOTED: arena 6→4 GiB (1,630,343 tok = 3.11× @512K,
# neutral) + cap 90→87.374 → offload 87.4072265625 = 26 full layers (0–25), layer26 fully
# resident: loading 50.56→53.86 GiB, margin 12.21 (arena4/cap90)→8.51 pre-deep → 6.04 post-deep
# (deep workspace is a fixed ~2.5 GiB/card). Measured c=1 12.21→12.58 tok/s (ITL 77.5→75.5 ms,
# +3.0 %), c=12 24.70→24.95 mean (+3.0 % vs same-session a; 23.54→24.95 vs R-124 single-pass);
# accuracy smoke + 306,875-tok needles exact, 0 preemptions. NOT PROMOTED: arena 3 + cap
# 84.012 (two resident layers 0–24 offloaded) gives c=1 13.00 tok/s / ITL 72.9 ms (+3.5 % more,
# +6.6 % vs R-124) and c=12 25.20, but launch margin 6.28 → post-deep 4.00 GiB < 5 GiB watch
# rule (R-134 gate FAIL). Watch VRAM creep at the new 8.51/6.04 margin — back off to cap 90 +
# arena 4 (margin 12.2) if margin <5 GiB or loads misbehave.
#
# 2026-12-20 P2.7 DYNAMIC LFU EXPERT CACHE (PROMOTED, R-137/R-138): the promoted P2 step was
# 84.8 % the UVA unique-expert copy (R-125). Overlay recipe/experiments/deep_gemm_moe_p27.py
# adds a per-host-layer persistent GPU LFU cache (P2_CACHE_SLOTS=4 → 4 experts × 35.9 MiB ×
# 26 host layers = 0.91 GiB/rank); cache hits gather their weights from HBM into the shared
# staging buffer instead of re-reading UVA, graph-safe Triton plan/copy kernels with no host
# sync. Funded by the proven-neutral arena 4→3 GiB (R-133; KV 2.33× @ 512K): launch margin
# 8.98 GiB → post-deep 6.14 GiB (≥5 watch). MEASURED (R-137, 2-pass warmup-discarded bench):
# c=1 14.76 tok/s / ITL 63.7 ms (12.58→+17.3 %), c=12 26.81 tok/s mean (24.95→+7.5 %), accuracy
# broad 6/6 exact + 256-token deterministic token_ids/logprobs 0.0 + deep 306,875-tok needles.
# Rollback: P2_CACHE_SLOTS=0 + KV_CACHE_MEMORY_BYTES=4294967296 + P2_PATCH_FILE=…p2.py
# (or P2_EXPERT_STAGING=0 for pre-P2). K=8 would need ~1.8 GiB more (post-deep ~5.2, too thin).
#
# 2026-12-21 P2.7b FUNDED CACHE GEOMETRY (PROMOTED, R-142/R-143; validation R-145): the fresh
# P2.7 step profile (R-140/R-141) showed p2_stage_copy still 47.28 ms = 79.3 % of the 59.59 ms
# c=1 step (84.2 % at c=12) with copy+compute overlap collapsed to ~0.0 % (non-copy work is
# dependency-locked between per-layer copy chains; P2.6 overlap structurally ≤~2 %/P3+P4 ≤2.5 %)
# and K=4 hit rate only ~20–25 % of unique-expert bytes. Funding rung: cap 87.374→**90.735**
# offloads layer26 too (27 full host layers 0–26 = 90.769 GiB/wkr; loading 53.86→50.50 GiB;
# frees 3.3618 GiB/rank; costs −2.7 % c=1 / −3.1 % c=12 — measured control R-142). On top, ONE
# variable: **P2_CACHE_SLOTS=4→16** (27 host layers × 16 × 8.96 MiB = 3.78 GiB/rank vs 0.91 GiB;
# net margin +0.49 GiB vs old canonical). MEASURED (R-143, 2-pass warmup-discarded bench, same
# 512K/seqs12/arena3/experts/graphs config): c=1 **18.61 tok/s / ITL 49.45 ms** (+25.0 % vs
# R-139 14.89/63.0; +29.5 % vs R-142 control 14.37/65.4), c=12 **31.79 tok/s / ITL 368.7 ms**
# (+18.5 % vs 26.82/438.9; +22.4 % vs control 25.97/452.0), readbacks exact (offload 90.77,
# loading 50.50 GiB, KV 1,222,746 = 2.33× @512K, 27 cache-state lines/rank K=16 143.4 MiB/layer
# = 54 total), margin **9.40 GiB launch → 7.00 GiB post-deep** (≥5 watch PASS), accuracy
# broad 6/6 exact + long gate 256/256 token_ids / logprob 0.0 vs valid R-137-era reference
# chain (R-144 confirmatory; the pre-window 09:29 baseline was a busy-server outlier),
# deep 306,875-tok needles verbatim / 0 preemptions. Rollback to P2.7 K=4 canonical:
# P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374; to P2.8b: P2_CACHE_SLOTS=0 CPU_OFFLOAD_GB=87.374
# KV_CACHE_MEMORY_BYTES=4294967296 P2_PATCH_FILE=…p2.py. K=32 would need another funding layer
# (+3.73 GiB/rank, ~−3 % more drag) — not attempted/unfunded.
#
# VRAM math (recipe §2): 510 GB weights vs ~128 GB usable (2x72 @ util 0.92) -> ~382 GB offload
# -> ~200 GB/worker at TP2 (auto-resolved below; floor ~179/wkr per R-044). Host RAM was 751 GiB
# when R-044 closed this path; 1003 GiB live since the 2026-12-03 RMA — see reopen note above.
# MoE H2D stream ~124 MB/token aggregate (7 active experts x FP4) -> NOT the bottleneck at
# ~10 GB/s H2D. Expect comm-bound decode ~20-45 tok/s [inferred, pre-P2P-fix] — MEASURE.
#
# KNOWN BOX QUIRKS baked in (P3 — never hand-copy a launch command):
#   NCCL_P2P_DISABLE=0 (default)   knob since the 2026-12-14 reopen. Was hardcoded 1 (R-038: P2P
#                                  writes silently discarded — a property of the PRE-iommu=pt
#                                  board). R-049/R-050 fixed peer DMA via iommu=pt (NCCL selects
#                                  P2P/CUMEM, 19.7-19.8 GB/s busbw@256M = 3.7x the host-bounce
#                                  path). check_p2p_prereq() REFUSES P2P=0 unless iommu=pt is on
#                                  the kernel cmdline — same gate as serve-qwen38-flash-next-fp8.sh.
#                                  Set NCCL_P2P_DISABLE=1 to restore the old guard.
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
#   MODEL  /trunk/ai/huggingface/models/deepseek-ai/DeepSeek-V4.1-Flash-1214
#   IMAGE  vllm/vllm-openai:nightly   (0.34.1rc1.dev353, nvcc 13.2 — CUDA≥13 REQUIRED, see below)
#   NAME   deepseek-v41-flash-serve    PORT 8094
#   TP=2 PP=1                          (TP*PP must be 2)
#   CPU_OFFLOAD_GB=                    empty = auto-resolve by TP (TP2 -> 90.735, TP1 -> 440 untested),
#                                      per-worker --cpu-offload-gb (float accepted). THE decode lever:
#                                      the offloader's natural size is ~138.74 GiB/worker — caps ≥
#                                      that are inert; below it caps force GPU residency. It commits
#                                      whole params in declaration order (checks before each param),
#                                      so fractional windows land exact layers: **90.735 → 27 full
#                                      layers (0–26) offloaded = 90.769 GiB (promoted P2.7b R-143,
#                                      frees layer26's 3.3618 GiB/rank to fund the K=16 cache)**;
#                                      87.374 → 26 full layers (0–25) / layer26 resident (R-132,
#                                      ~+3.0 % single/layer); 84.012 → 25 layers (R-134, post-deep
#                                      margin 4.00 < 5, rejected). Ladder 200→90 = 1.52× (R-094…R-098);
#                                      cap 90→87.374 = +3.0 % (R-132); cap 87.374→90.735 = −2.7 %.
#   CPU_OFFLOAD_PARAMS=experts         PROMOTED 2026-12-16 (R-101): space-separated name segments
#                                      -> --cpu-offload-params. The empty default fills the cap
#                                      budget in declaration order — early layers' HOT dense weights
#                                      go host-resident and re-stream per token (vLLM #54593; fix
#                                      #54610 closed unmerged 2026-10-20). "experts" matches routed
#                                      experts only (ffn.experts.*), NOT ffn.shared_experts.* — all
#                                      dense/attention stays GPU-resident. Measured @ cap-90:
#                                      196.7 -> 103.7 ms ITL (1.90x single-stream), 11.92 -> 15.30
#                                      tok/s 8-way aggregate, margin improved. UVA-backend only
#                                      (the prefetch offloader has its own --offload-params).
#   MAX_MODEL_LEN=524288               default promoted 2026-12-17 (R-104/R-105): 65K/256K/512K all
#                                      PROVEN, zero measured decode cost. The KV arena readback is
#                                      ctx-DEPENDENT (sparse-KV) — re-read "Maximum concurrency"
#                                      after every change; 1M untested.
#                                      (890 B/tok FP4 per card vs ~80 KB/tok bf16 fallback changes
#                                      what fits — read the log, don't assume)
#   MAX_NUM_SEQS=12 GPU_MEM_UTIL=0.92  ENFORCE_EAGER=0  (R-102 verified config: seqs 8→12 =
#                                      +12.6% aggregate (17.23 vs 15.30 tok/s), single-stream
#                                      unchanged; graphs perf-neutral here (R-089) — set
#                                      ENFORCE_EAGER=1 for faster launches if preferred)
#   KV_CACHE_MEMORY_BYTES=3221225472   3 GiB explicit KV arena (promoted P2.7 R-137): 1,222,746 tok
#                                      = 2.33× @ 512K (≥2× gate); neutral decode (R-133) and funds
#                                      the LFU cache margin (P2.7b K=16 cache = 3.78 GiB/rank, funded
#                                      by the cap 90.735 layer26 offload; 4 GiB = 3.11× pre-P2.7).
#                                      0 = vLLM default (57 GiB arena).
#   SPEC_METHOD=""                     set "dspark" for the built-in speculative decoder
#                                      (stage-3 lever 2; "mtp" is REJECTED for this model)
#   SPEC_TOKENS=3                      dspark n_predict=3; must divide/be consistent with it
#   TOOL_CALL_PARSER=deepseek_v41      --enable-auto-tool-choice --tool-call-parser (R-087:
#                                      OpenWebUI tool_choice="auto" needs it; "" = disable)
#   REASONING_PARSER=deepseek_v41      --reasoning-parser (splits thinking preamble into
#                                      reasoning_content; "" = disable)
#   LOAD_FORMAT=auto                   "dummy" for stage 1 (also forced by --dummy)
#   GPU_POWER_CAP=250                  nvidia-smi -pl (needs root; warn-only readback, P4)
#   NCCL_CUMEM_HOST_ENABLE=auto|0|1
#   NCCL_P2P_DISABLE=0             0 = allow P2P (requires iommu=pt — preflight refuses otherwise,
#                                  KNOWLEDGE §1 / R-049/R-050); 1 = old R-038 correctness guard
#   NCCL_DEBUG=""                  set INFO for the first P2P serve to read back NCCL channel
#                                  selection from docker logs (P4: verify the effect)
#   MEMSAMPLE_LOG=/var/tmp/v41fp8-memsample.log
#                                  host-RAM sampler output (5 s MemAvailable+Shmem; --serve only)
#   VLLM_CACHE_HOST=/buffer/vllm-cache/deepseek-v41-flash
#                                  persistent JIT/compile cache mount (-> /root/.cache/vllm +
#                                  TORCHINDUCTOR_CACHE_DIR). Restart-time only; clear on image change.
#   BIND_HOST="" / API_KEY=""          same conventions as the Qwen launchers
#   WAIT_TIMEOUT=3600                  --wait deadline (s); 510 GB cold load can exceed 30 min
#
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Stage 5 — publish this recipe into its model dir (run.sh + pensive.metadata) for the
# e2e serving workflow. Idempotent; facts live in recipe/push-to-pensive.sh.
if [ "${1:-}" = "--push" ]; then exec bash "$REPO_DIR/recipe/push-to-pensive.sh" --from-launcher "${BASH_SOURCE[0]}"; fi

MODEL="${MODEL:-/trunk/ai/huggingface/models/deepseek-ai/DeepSeek-V4.1-Flash-1214}"
IMAGE="${IMAGE:-vllm/vllm-openai:nightly}"
NAME="${NAME:-deepseek-v41-flash-serve}"
PORT="${PORT:-8094}"
SERVED_MODEL="${SERVED_MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
GPU_POWER_CAP="${GPU_POWER_CAP:-250}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"   # R-104/R-105 (2026-12-17): 65K->256K->512K ladder PROVEN, zero measured decode cost; prefill ~1.15 ms/tok LINEAR (512K prompt ~10 min TTFT); deep-ctx ITL = short-ctx ITL. NOTE: the KV arena readback is ctx-dependent (sparse-KV: bounded hot region + SWA replay; 6 GiB reads back 777k@65k / 1.87M@256k / 2.45M@512k tokens) — re-read "Maximum concurrency" after EVERY ctx change.
MAX_NUM_SEQS="${MAX_NUM_SEQS:-12}"       # R-102: 8→12 = +12.6% aggregate, single-stream unchanged, ITL(12) within 1.3% of union-law fit. Arena 3 GiB (P2.7 promotion, R-137) = 1,222,746 tok = 2.33× @ 512K (R-133); beyond full-ctx capacity KV-based admission waits gracefully. Decode graphs capture to 8 requests; batches 9-12 run graphless — R-089 showed graphs are neutral on this stall-bound model. R-090's seqs=8 predates the placement fix.
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"      # 0 = CUDA graphs ON — the verified config (R-096). Graphs are perf-neutral here (R-089: decode is stall-bound), so set 1 for faster launches if preferred.
CPU_OFFLOAD_GB="${CPU_OFFLOAD_GB:-}"
# PROMOTED 2026-12-16 (R-101): experts-only offload selection. The default (empty) fills the cap
# budget in declaration order — which puts the EARLY layers' dense/attention weights host-resident
# and re-streams them every token (vLLM #54593; fix #54610 closed unmerged). "experts" segment-
# matches routed experts only (not shared_experts): all dense stays GPU-resident.
# Measured @ cap-90: ITL 196.7 -> 103.7 ms single-stream (1.90x), aggregate 11.92 -> 15.30 @ c=8;
# GPU slice 51.34 -> 50.56 GiB/rank, margin IMPROVED (~10.9 GiB/card). Set "" to restore the
# R-098-era declaration-order placement.
CPU_OFFLOAD_PARAMS="${CPU_OFFLOAD_PARAMS:-experts}"   # space-separated segments -> --cpu-offload-params (see header)
KV_OFFLOADING_SIZE="${KV_OFFLOADING_SIZE:-0}"
KV_OFFLOADING_BACKEND="${KV_OFFLOADING_BACKEND:-native}"
# Explicit KV-arena size (bytes) instead of "give the rest of VRAM to KV" (nightly has the flag:
# arg_utils --kv-cache-memory-bytes). Attempt-#4 lever for the R-089 stall diagnosis: the 57.4 GiB
# arena crowds VRAM that host-streamed weights need. 0 = vLLM default sizing. Whether freed VRAM
# actually returns to weight residency is the experiment — read back "GPU KV cache size" +
# "Model loading took X GiB" (P4) at launch.
KV_CACHE_MEMORY_BYTES="${KV_CACHE_MEMORY_BYTES:-3221225472}"   # 3 GiB (promoted 2026-12-20 R-137/P2.7): 1,222,746 tok = 2.33× @ 512K; neutral decode (R-133) and funds the 0.91 GiB LFU cache margin. 4 GiB = 3.11× (pre-P2.7). 0 = vLLM default (57 GiB arena).
LOAD_FORMAT="${LOAD_FORMAT:-auto}"
NCCL_CUMEM_HOST_ENABLE="${NCCL_CUMEM_HOST_ENABLE:-auto}"
NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
NCCL_DEBUG="${NCCL_DEBUG:-}"
MEMSAMPLE_LOG="${MEMSAMPLE_LOG:-/var/tmp/v41fp8-memsample.log}"
TP="${TP:-2}"
PP="${PP:-1}"
SPEC_METHOD="${SPEC_METHOD:-}"
SPEC_TOKENS="${SPEC_TOKENS:-3}"
# Tool-call + reasoning parsers (nightly registry names — vllm/tool_parsers/__init__.py and
# vllm/reasoning/__init__.py both key "deepseek_v41"). Added 2026-12-15 (R-087): OpenWebUI's
# tool_choice="auto" needs --enable-auto-tool-choice + --tool-call-parser; the reasoning parser
# splits the model's thinking preamble into reasoning_content instead of leaking it into content.
# Set either to "" to disable that half.
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-deepseek_v41}"
REASONING_PARSER="${REASONING_PARSER:-deepseek_v41}"
SERVE_LOG="${SERVE_LOG:-/var/tmp/serve-deepseek-v41-flash.log}"
BIND_HOST="${BIND_HOST:-}"
API_KEY="${API_KEY:-}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-3600}"
# P2 expert-staging patch (promoted 2026-12-18, R-122/R-124). P2_EXPERT_STAGING=0 disables the
# bind-mount + env entirely (baseline UVA in-kernel path) for rollback/A-B.
P2_EXPERT_STAGING="${P2_EXPERT_STAGING:-1}"
P2_DEDUP="${P2_DEDUP:-1}"
P2_MAX_ROWS="${P2_MAX_ROWS:-12}"
P2_MAX_SLOTS="${P2_MAX_SLOTS:-72}"
P2_COPY_MODE="${P2_COPY_MODE:-flat_i64}"
P2_COPY_BLOCK="${P2_COPY_BLOCK:-4096}"
P2_CACHE_SLOTS="${P2_CACHE_SLOTS:-16}"  # P2.7b promoted 2026-12-21 (R-143): per-host-layer LFU cache K=16 = 27×16×8.96 MiB = 3.78 GiB/rank (was K=4 0.91 GiB, R-137); funded by cap 90.735 (27 host layers); 0 disables cache (pre-P2.7 path)
P2_PATCH_FILE="${P2_PATCH_FILE:-$REPO_DIR/recipe/experiments/deep_gemm_moe_p27.py}"
P2_PATCH_URL="${P2_PATCH_URL:-}"  # optional fallback if P2_PATCH_FILE is absent (pushed run.sh pins raw GitHub URL at commit)
# Other launchers that can hold the GPUs (exclusivity gate). Updated 2026-12-14 with the
# image/embedding serves that landed since October (all Exited at time of writing — verified).
PEERS="deepseek-v41-flash-nvfp4-serve qwen38-flash-serve qwen38-fp8-serve qwen38-fp8-seqs2-serve glm53-flash-serve glm53-flash-kt-serve bge-m3-serve qwen-image-21-serve minimax-h3-image-serve qwen4-fp8-serve inkling-vllm inkling-llamacpp"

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

ensure_p2_patch(){
  # P2 overlay path precondition. The pushed run.sh on pensive bundles a local copy
  # (model_dir/.pensive-patches/deep_gemm_moe_p2.py) and pins P2_PATCH_URL to the
  # source commit for provenance; if the local copy is missing, fetch the pinned URL.
  [ "$P2_EXPERT_STAGING" = "1" ] || return 0
  if [ ! -f "$P2_PATCH_FILE" ] && [ -n "${P2_PATCH_URL:-}" ]; then
    command -v curl >/dev/null 2>&1 || die "P2 patch missing ($P2_PATCH_FILE) and curl unavailable to fetch $P2_PATCH_URL"
    log "P2 patch missing locally — fetching pinned overlay $P2_PATCH_URL -> $P2_PATCH_FILE"
    mkdir -p "$(dirname "$P2_PATCH_FILE")" || die "cannot create P2 patch dir: $(dirname "$P2_PATCH_FILE")"
    curl -fsSL "$P2_PATCH_URL" -o "$P2_PATCH_FILE.tmp.$$" || die "P2 patch fetch failed: $P2_PATCH_URL"
    mv -f "$P2_PATCH_FILE.tmp.$$" "$P2_PATCH_FILE" || die "cannot install fetched P2 patch: $P2_PATCH_FILE"
  fi
  [ -f "$P2_PATCH_FILE" ] || die "P2 patch file missing: $P2_PATCH_FILE (set P2_EXPERT_STAGING=0 for baseline, or set P2_PATCH_FILE/P2_PATCH_URL)"
}

check_p2_patch(){
  if [ "$P2_EXPERT_STAGING" != "1" ]; then
    log "stage 0: P2 expert staging disabled (P2_EXPERT_STAGING=$P2_EXPERT_STAGING)"
    return 0
  fi
  ensure_p2_patch
  case "$P2_CACHE_SLOTS" in 0|1|2|4|8|16|32) ;; *) die "P2_CACHE_SLOTS must be 0 or a power of two (1/2/4/8/16/32), got $P2_CACHE_SLOTS" ;; esac
  python3 -m py_compile "$P2_PATCH_FILE" || die "P2 patch failed py_compile: $P2_PATCH_FILE"
  log "stage 0: P2 patch present + py_compile OK ($P2_PATCH_FILE)"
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
    1) CPU_OFFLOAD_GB=440 ;;      # TP1 UNTESTED for this model — values assume the TP2 natural offload (~138.74 GiB/worker)
    2) CPU_OFFLOAD_GB=90.735 ;;   # PROMOTED 2026-12-21 (P2.7b R-142/R-143): boundary-aware funding cap — offloader commits
                                  # whole params (check before each param) so 90.735 lands 27 full layers (0–26) =
                                  # 90.76904296875 GiB, removing layer26 (3.3618 GiB/rank) from VRAM to fund the K=16 cache
                                  # (3.78 GiB/rank). Costs −2.7 % single vs the old cap 87.374, but net of the K=16 cache the
                                  # config is +25.0 % c=1 / +18.5 % c=12 vs R-139 and margin IMPROVES: 9.40 launch / 7.00 post-deep
                                  # (>=5 watch). Rollback to P2.7 K=4: P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374.
    *) die "auto CPU_OFFLOAD_GB undefined for TP=$TP — set CPU_OFFLOAD_GB explicitly (per worker)" ;;
  esac
  local host_total
  host_total="$(awk -v g="$CPU_OFFLOAD_GB" -v t="$TP" 'BEGIN{printf "%.3f", g*t}')"
  log "auto-resolved CPU_OFFLOAD_GB=$CPU_OFFLOAD_GB per worker (TP=$TP, ~${host_total} GB host total)"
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

check_p2p_prereq(){
  # Copied from serve-qwen38-flash-next-fp8.sh (R-049/R-050 pattern). NCCL P2P works ONLY with
  # iommu=pt on the kernel cmdline. Without it the driver reports P2P OK while every peer write
  # silently lands as zeros — and a kernel/GRUB change can remove the flag without warning.
  # Fail loudly here instead of serving silently-corrupted collectives.
  [ "$NCCL_P2P_DISABLE" = "0" ] || { log "NCCL_P2P_DISABLE=1 — old R-038 correctness guard active (P2P off)"; return 0; }
  if ! grep -q 'iommu=pt' /proc/cmdline; then
    die "NCCL_P2P_DISABLE=0 but 'iommu=pt' is missing from /proc/cmdline — peer writes will silently corrupt (KNOWLEDGE §1, R-049/R-050). Add iommu=pt to GRUB and reboot, or run with NCCL_P2P_DISABLE=1."
  fi
  log "iommu=pt present in /proc/cmdline — P2P allowed (NCCL_P2P_DISABLE=0)"
}

arm_memsample(){
  # Host-RAM curve during load — the exact datum R-047/R-048 needed and had no built-in for.
  # 5 s MemAvailable + Shmem samples; tolerates a 30 s startup grace (container may not exist
  # yet), then stops on its own once $NAME is observed dead/gone.
  local out="$MEMSAMPLE_LOG"
  MEMSAMPLE_OUT="$out" MEMSAMPLE_NAME="$NAME" nohup bash -c '
    alive=0; grace=6
    while :; do
      st="$(docker inspect -f "{{.State.Status}}" "$MEMSAMPLE_NAME" 2>/dev/null || echo gone)"
      if [ "$st" = "running" ] || [ "$st" = "created" ]; then
        alive=1
      elif [ "$alive" = "0" ] && [ "$grace" -gt 0 ]; then
        grace=$((grace-1))
      else
        echo "$(date -Is) container=$MEMSAMPLE_NAME status=$st — sampler stopping" >> "$MEMSAMPLE_OUT"
        break
      fi
      ma="$(grep -E "^MemAvailable:" /proc/meminfo | tr -s " " | cut -d" " -f2)"
      sh="$(grep -E "^Shmem:" /proc/meminfo | tr -s " " | cut -d" " -f2)"
      echo "$(date -Is) status=$st MemAvailable=$(( ${ma:-0} / 1048576 ))GiB Shmem=$(( ${sh:-0} / 1048576 ))GiB" >> "$MEMSAMPLE_OUT"
      sleep 5
    done
  ' >/dev/null 2>&1 &
  log "memory sampler armed -> $out (5 s interval; stops when $NAME is not running)"
}

start_serve(){
  local extra=()
  [ "$ENFORCE_EAGER" = "1" ] && extra+=(--enforce-eager)
  [ "$LOAD_FORMAT" != "auto" ] && extra+=(--load-format "$LOAD_FORMAT")
  local offload_args=()
  if [ "${CPU_OFFLOAD_GB:-0}" != "0" ]; then
    offload_args+=(--cpu-offload-gb "$CPU_OFFLOAD_GB")
  fi
  if [ -n "${CPU_OFFLOAD_PARAMS:-}" ]; then
    # intentional word splitting: space-separated name segments
    # shellcheck disable=SC2086
    offload_args+=(--cpu-offload-params ${CPU_OFFLOAD_PARAMS})
    log "CPU_OFFLOAD_PARAMS='${CPU_OFFLOAD_PARAMS}' — segment-matched offload selection (unmatched params stay GPU-resident)"
  fi
  if [ "${KV_CACHE_MEMORY_BYTES:-0}" != "0" ]; then
    offload_args+=(--kv-cache-memory-bytes "$KV_CACHE_MEMORY_BYTES")
    log "explicit KV arena: --kv-cache-memory-bytes $KV_CACHE_MEMORY_BYTES (~$(( KV_CACHE_MEMORY_BYTES / 1073741824 )) GiB)"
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
  local parser_args=()
  [ -n "$TOOL_CALL_PARSER" ] && parser_args+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_CALL_PARSER")
  [ -n "$REASONING_PARSER" ] && parser_args+=(--reasoning-parser "$REASONING_PARSER")
  local nccl_env=(-e "NCCL_P2P_DISABLE=$NCCL_P2P_DISABLE")
  [ -n "$NCCL_DEBUG" ] && nccl_env+=(-e "NCCL_DEBUG=$NCCL_DEBUG")
  # Persistent JIT/compile cache (R-088 infra): containers are ephemeral, so DeepGEMM/TileLang/
  # inductor caches rebuild on every restart. Host dir is created by docker (as root) if absent.
  # CLEAR IT WHEN THE IMAGE CHANGES — stale inductor/deep_gemm entries across vLLM versions are
  # a classic mystery-failure source. No steady-state perf effect; restart-time only.
  local cache_dir="${VLLM_CACHE_HOST:-/buffer/vllm-cache/deepseek-v41-flash}"
  mkdir -p "$cache_dir" 2>/dev/null || log "note: $cache_dir not creatable as $(id -un) — docker will create it as root"
  local cache_env=(-v "$cache_dir:/root/.cache/vllm" -e "TORCHINDUCTOR_CACHE_DIR=/root/.cache/vllm/torchinductor")
  local patch_mount=() p2_env=()
  if [ "$P2_EXPERT_STAGING" = "1" ]; then
    ensure_p2_patch
    patch_mount=(-v "$P2_PATCH_FILE:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:ro")
    p2_env=(-e "VLLM_P2_EXPERT_STAGING=$P2_EXPERT_STAGING" -e "VLLM_P2_DEDUP=$P2_DEDUP" -e "VLLM_P2_MAX_ROWS=$P2_MAX_ROWS" -e "VLLM_P2_MAX_SLOTS=$P2_MAX_SLOTS" -e "VLLM_P2_COPY_MODE=$P2_COPY_MODE" -e "VLLM_P2_COPY_BLOCK=$P2_COPY_BLOCK" -e "VLLM_P2_CACHE_SLOTS=$P2_CACHE_SLOTS")
    log "P2 expert staging ENABLED (patch=$P2_PATCH_FILE dedup=$P2_DEDUP rows<=$P2_MAX_ROWS slots<=$P2_MAX_SLOTS copy=$P2_COPY_MODE block=$P2_COPY_BLOCK cache_slots=$P2_CACHE_SLOTS)"
  else
    log "P2 expert staging DISABLED — baseline UVA in-kernel path"
  fi
  local api_args=()
  [ -n "$API_KEY" ] && api_args+=(--api-key "$API_KEY")
  local publish="$PORT:8000"
  [ -n "$BIND_HOST" ] && publish="$BIND_HOST:$PORT:8000"
  # VERIFY the old container is actually gone before running (R-088 incident 2026-12-15: the
  # silent `docker rm -f` failed, `docker run` hit a name-conflict that landed only in
  # $SERVE_LOG, and the OLD container kept serving the old config — --wait would have reported
  # READY against it, a false positive. Now: removal is checked, failures die loudly.)
  if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    log "removing existing container $NAME ..."
    if ! docker rm -f "$NAME"; then
      # R-088b: `docker rm -f` has errored on the RUNNING v41 container twice (786 GiB pinned
      # teardown; 2026-12-15 02:58 + 03:41). The CLI error is IMMEDIATE but the SIGKILL lands
      # 20-25 MINUTES later (process stuck in D-state unpinning). Fallback: explicit kill,
      # wait up to 25 min for exit, then remove the exited container (fast, proven).
      log "rm -f failed — falling back to kill + wait-for-exit (up to 25 min) + rm"
      docker kill "$NAME" 2>/dev/null || true
      local i st
      for i in $(seq 1 300); do
        st="$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null || echo gone)"
        { [ "$st" = "exited" ] || [ "$st" = "gone" ]; } && break
        sleep 5
      done
      log "container status after wait: ${st:-unknown} (${i} polls)"
      docker rm "$NAME" >/dev/null 2>&1 || true
    fi
    if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
      die "cannot remove container $NAME after kill+wait — resolve manually (docker events; journalctl -k; docker rm -f $NAME), then re-run"
    fi
  fi
  log "launching $NAME (model=$MODEL, served=$SERVED_MODEL, TP=$TP PP=$PP, ctx=$MAX_MODEL_LEN, seqs=$MAX_NUM_SEQS, eager=$ENFORCE_EAGER, load_format=$LOAD_FORMAT, cpu_offload=${CPU_OFFLOAD_GB}GB/wkr, offload_params=${CPU_OFFLOAD_PARAMS:-<all>}, kv_offload=${KV_OFFLOADING_SIZE}GiB/${KV_OFFLOADING_BACKEND}, spec=${SPEC_METHOD:-none}/${SPEC_TOKENS}, tool_parser=${TOOL_CALL_PARSER:-none}, reasoning_parser=${REASONING_PARSER:-none}, NCCL_CUMEM_HOST_ENABLE=${RESOLVED_CUMEM_HOST_ENABLE:-<default>}, publish=${BIND_HOST:-<all-ifaces>}:${PORT}, auth=$([ -n "$API_KEY" ] && echo on || echo off), p2_staging=$P2_EXPERT_STAGING)"
  nohup docker run -d --init --name "$NAME" \
    --gpus all --shm-size 16g --ipc=host \
    --cap-add SYS_PTRACE --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    -v "$MODEL":/model:ro -p "$publish" \
    "${cache_env[@]}" \
    "${patch_mount[@]}" \
    "${p2_env[@]}" \
    "${nccl_env[@]}" \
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
    "${offload_args[@]}" "${spec_args[@]}" "${parser_args[@]}" "${extra[@]}" \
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
  curl -s -o /dev/null -w '  http :'"$PORT"' -> %{http_code}\n' "http://localhost:$PORT/v1/models" --max-time 5 || true
  if [ -f "$MEMSAMPLE_LOG" ]; then
    echo "  memsample ($MEMSAMPLE_LOG) last 3:"
    tail -3 "$MEMSAMPLE_LOG" | sed 's/^/    /'
  fi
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
    check_p2_patch
    check_runtime
    check_model_present config
    ;;
  --dummy)
    check_image; check_model_present config; require_gpus_free
    check_p2p_prereq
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
    check_p2p_prereq
    arm_capture "$SKIP_CAP"; arm_edac_watch "$SKIP_EDAC"
    apply_power_cap; check_capture_alive; check_numa_topology
    resolve_offload_gb
    drop_caches
    docker rm -f "$NAME" >/dev/null 2>&1
    start_serve
    arm_memsample
    ;;
  --start|--restart)
    [ "$LOAD_FORMAT" = "auto" ] && LOAD_FORMAT="auto"
    check_image; check_model_present all; require_gpus_free
    check_p2p_prereq
    arm_capture "$SKIP_CAP"; arm_edac_watch "$SKIP_EDAC"
    apply_power_cap; check_capture_alive; check_numa_topology
    resolve_offload_gb
    drop_caches
    docker rm -f "$NAME" >/dev/null 2>&1
    start_serve
    arm_memsample
    ;;
  --wait)  wait_ready ;;
  --logs)  exec docker logs -f "$NAME" ;;
  --stop)  docker rm -f "$NAME" >/dev/null 2>&1 && log "stopped $NAME" || log "no $NAME running" ;;
  --status) status ;;
  *)
    cat <<EOF
usage: $0 [--check|--dummy|--serve|--start|--restart|--wait|--logs|--stop|--status] [--no-capture] [--no-edac]
env: MODEL IMAGE NAME PORT SERVED_MODEL TP PP CPU_OFFLOAD_GB CPU_OFFLOAD_PARAMS MAX_MODEL_LEN MAX_NUM_SEQS
     GPU_MEM_UTIL ENFORCE_EAGER SPEC_METHOD SPEC_TOKENS NCCL_P2P_DISABLE NCCL_DEBUG
     P2_EXPERT_STAGING P2_DEDUP P2_MAX_ROWS P2_MAX_SLOTS P2_COPY_MODE P2_COPY_BLOCK P2_CACHE_SLOTS P2_PATCH_FILE P2_PATCH_URL (see header)
     NOTE: --dummy is FORBIDDEN for this model (R-045/R-046: the dummy loader OOMs the host).
see recipe/DEEPSEEK-V41-FLASH-RECIPE.md for the staged plan and fit math
EOF
    ;;
esac
