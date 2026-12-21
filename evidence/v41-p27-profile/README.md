# evidence/v41-p27-profile — R-140: fresh torch-profile of the PROMOTED P2.7 decode step

Date: 2026-12-21, window 07:48→08:19 local. Author: `dsv41-throughput-tester` subagent
(parent-assigned; R-125/R-126 precedent). RUN-LOG: **R-140** (profile window) + **R-141**
(canonical restore).

## Why

The P2.7 dynamic LFU expert cache was promoted on 2026-12-20 (R-137/R-138, validation R-139)
from the R-125 (P2.5) profile, which was taken on the PRE-P2.7 promoted P2 config. The parent
ordered a fresh step profile of the promoted P2.7 config to re-rank the remaining ladder
(**P2.6 overlap vs P3/P4**) before spending another load window. Instrumentation-only: no
serving variable changed.

## Window / method

- Loopback fork (parent-authored, unmodified): `recipe/serve-deepseek-v41-flash-p27prof.sh`
  `--serve` + `--wait` — NAME `deepseek-v41-flash-p27prof-serve`, PORT **8198** bound
  127.0.0.1, MODEL = NVMe dev-copy (`/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214`,
  48/48 shards verified), `/profiles` → host `/var/tmp/p27-profile`, `--profiler-config`
  torch CPU+CUDA (`with_stack=false`). Serving config byte-identical to canonical R-139
  (cap 87.374, arena 3 GiB, ctx 524288, seqs 12, graphs, parsers, p27 overlay + K=4 LFU).
- Canonical `deepseek-v41-flash-serve` (:8094) drained (one in-flight local probe finished at
  07:51:34), snapshotted, and stopped (R-088b: exit 137 @ ~100 s; GPUs 2 MiB + Shmem freed)
  before the fork launch; fork verified GPUs 2 MiB precondition held.
- Captures (warmups discarded per P6): `recipe/experiments/p2_profile_capture.py` (c=1,
  prefix `p2-c1`) then `p2_profile_capture_c12.py` (c=12, prefix `p2-c12`) — 6 profiled
  iterations each, `/start_profile` delay=1 after 5 steady chunks (c=1) / after all 12
  streams reach 5 chunks (c=12), `/stop_profile` after the stream(s) end. Profile-only: no
  bench, no deep probe.
- Analysis (host): `recipe/experiments/p27_analyze_trace.py --exclude 1` (first profiled
  iteration = CUPTI-start artifact), both ranks pooled → `p27-c1-analysis.json` /
  `p27-c12-analysis.json`.

## Launch readbacks (fork) — all EXACT vs R-137/R-139

offload **87.41**/wkr both ranks · loading **53.86 GiB** (384.1/528.1 s per rank) · KV
**1,222,746 tok = 2.33×** @ 512K · staging **0.630 GiB** flat_i64 (strides
w1s(92160,1,2304) / w2s(46080,1,5120)) · prewarm `cache_slots=4` · **exactly 26 per-rank
`allocated P2.7 cache state … K=4 … 35.9 MiB/layer` lines (52 total, layers 1→26 monotonic)**
· graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6** · numactl canonical
(engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--preferred=3` / `--preferred=2`)
· margin **8.98 GiB/card at launch** (64,228 MiB) · caps **250 W** · Shmem 595 GiB /
MemAvail ~342 GiB · EDAC mc0 CE=1/UE=0 (0 new) · 0 new Xids · klog fresh · smoke
`17*23 → '391'` finish=stop · access log 28 lines all 172.17.0.1 · 2 load-time
`expandable_segments` OOM-retry warnings (same class/count as R-132/136/137/139).

## Headline numbers

- **Capture ITL median 62.0 ms** (57-gap client median incl. 3 profiler-boundary stalls of
  235/226/1169 ms; unprofiled warmup cadence 59.6–59.8 ms) = the promoted-P2.7 band
  reproduced (R-137 bench 63.3–64.1 / R-139 63.0 — the small delta is prompt-set dependence:
  temp-0 counting prompts vs the bench's temp-1 thinking essays), **NOT the pre-P2.7 75.5 ms**.
- **c=1 steady step** (5 steps × 2 ranks): wall **59.589 ms**, busy 99.4 %, kernel sum
  61.566 ms, kernel overlap 1.040×. **p2_stage_copy 47.279 ms = 79.3 % of wall** (sd 4.02);
  copy SOLO 78.8 %; **copy+compute overlap 0.28 % ≈ ZERO**.
- **c=12 steady step** (6 steps × 2 ranks, homogeneous 12×24-tok prompts, small routing
  union): wall **142.035 ms** [120.1–175.0], busy 99.3 %, overlap 1.015×. **p2_stage_copy
  119.583 ms = 84.2 %** (sd 19.2); copy SOLO 83.8 %; **copy+compute overlap 0.0 % in every
  step**. vs R-125's same-workload trace: copy −16 %, wall −13.7 % (the LFU cache effect).

## Component tables (mean ms/step, both ranks pooled; % of wall)

### c=1 (59.589 ms wall)

| Component | mean ms | % | n/step |
|---|---:|---:|---:|
| **p2_stage_copy** (`_p2_stage_copy_cache_kernel`) | **47.279** (sd 4.02) | **79.3** | 104 (26 layers × 4 tensors) |
| fi_gemm (flashinfer mxfp8) | 4.286 | 7.2 | 210 |
| other_elems_index (topk/indexer/quant/rope/ep-scatter…) | 3.112 | 5.2 | 808 |
| moe_gemm (deep_gemm fp8_fp4: host-local + 13 resident layers) | 3.008 | 5.0 | 88 |
| nccl all-reduce / all-gather | 1.071 (sd 0.41) / 0.028 | 1.8 | 81 / 4 |
| mHC (tilelang) | 0.829 | 1.4 | 160 |
| sparse_mla | 0.619 | 1.0 | 80 |
| gather_embed_logits | 0.370 | 0.6 | 130 |
| **p2_cache_plan** | 0.309 | 0.5 | 26 |
| **p2_cache_insert** | 0.305 | 0.5 | 104 |
| **p2_dedup** | 0.252 | 0.4 | 26 |
| uncat | 0.097 | 0.2 | 81 |

Cache machinery (plan+insert+dedup) = **0.866 ms = 1.5 % of wall** — the P2.7 overlay's own
kernels are nearly free. Top raw kernels (mean ms/step): `_p2_stage_copy_cache_kernel` 47.279,
flashinfer Mxfp8 GEMM 4.286, gemvx 1.307, `ncclDevKernel_AllReduce_bf16_RING` 1.071,
deep_gemm fp8_fp4 (2304×5120 / 5120×1152 shapes) 0.992/0.783/0.762/0.447, sparse_mla decode
0.515, mHC 0.457–0.360, `_p2_cache_plan_kernel` 0.309, `_p2_cache_insert_kernel` 0.305,
`_p2_dedup_kernel` 0.252.

### c=12 (142.035 ms wall)

| Component | mean ms | % | n/step |
|---|---:|---:|---:|
| **p2_stage_copy** | **119.583** (sd 19.2) | **84.2** | 104 |
| moe_gemm | 7.989 | 5.6 | 88 |
| other_elems_index | 5.246 | 3.7 | 856 |
| fi_gemm | 3.870 | 2.7 | 210 |
| nccl all-reduce / all-gather | 2.717 (sd 1.19) / 0.099 | 1.9 | 81 / 4 |
| mHC | 1.259 | 0.9 | 160 |
| sparse_mla | 0.809 | 0.6 | 80 |
| gather_embed_logits | 0.445 | 0.3 | 130 |
| **plan 0.459 / insert 0.317 / dedup 0.263** | 1.039 | 0.7 | 26 / 104 / 26 |
| uncat | 0.128 | 0.1 | 90 |

## Interpretation (the parent's re-rank inputs)

1. **Critical path unchanged in kind**: a strictly serial per-layer chain
   `cache_plan → stage_copy (misses UVA→staging + hits cache→staging) → cache_insert → MoE
   GEMM → next layer's dense/attention`, ×26 host layers; GPU busy 99.2–99.3 %.
2. **The K=4 LFU cache works**: like-for-like vs R-125 traces, c=1 copy 65.749 → 47.279 ms
   (**−28.1 %**), c=12 copy 142.532 → 119.583 ms (**−16.1 %**). Implied hit rate only
   **~20–25 % of unique-expert bytes** [inferred from kernel-time arithmetic — the overlay
   logs no serving-time hit/miss counters]: at c=1 ≈ 4.4–5.2 of 6 experts/layer still stream
   from UVA every step, while K=4 of U=6 could cover ~67 %; R-127's step-to-step routing
   instability (Jaccard 0.404) plausibly caps the realized hit rate. A P2.7b follow-up
   (insertion policy / K geometry) is unexplored.
3. **NEW: copy+compute overlap collapsed to 0.0 %** (R-125 measured 16.5 % c=1 / 5.1 % c=12
   on the same harness; neither overlay creates streams). **P2.6 (parked) is the only rung
   with measured headroom left**: perfect overlap of all non-copy compute (14.3 ms c=1 /
   23.6 ms c=12 kernel time) behind the copy chain = +26 % c=1 / +19 % c=12 ceiling;
   dependency-constrained realistic target **+10–15 % single / ~+8–12 % aggregate**. The
   0.0 %-overlap datum is the concrete mechanism question P2.6 was parked on ("only if a
   concrete overlap mechanism emerges") — why did the P2.7 path serialize what P2 overlapped?
4. **P3/P4 confirmed negligible at P2.7**: P3 (Engram/logits gathers) = 0.40–0.54 ms/step
   (0.4–0.7 %); P4 (sparse_mla + mHC) = 1.45–2.07 ms/step (1.5–2.4 %). fi_gemm (dense mxfp8)
   4.286/3.870 ms = 7.2 %/2.7 % — visible but modest. Collectives (nccl AR 1.07/2.72 ms,
   1.8–1.9 %) are NOT a lever (R-113 conclusion reconfirmed). Full-residency endgame floor
   (copy eliminated, margin-blocked today): ~14–15 ms ≈ 67–70 tok/s single-stream.

## Anomalies

- `ERROR: External init callback must run in same thread as registerClient` printed at each
  profiler_start — CUPTI/kineto init noise inside the torch-profiler path; traces were
  produced for both ranks on both captures. Benign for instrumentation; noted for future
  profile windows.
- Three profiler-boundary stalls in the c=1 client gaps (235/226/1169 ms) — CUPTI buffer
  init/flush at start; interior steady gaps 52–70 ms; handled by the analyzer's exclude-1 +
  interior-median treatment (R-125 precedent).
- c=12 `nccl_allreduce` sd 1.19 ms — the standing sync-wait variance (R-125: sd 1.67).
- No serving-time cache hit/miss counters in the P2.7 overlay — hit rates are inferred from
  kernel-time arithmetic only.

## Files

- `p2-c1_dp0_pp0_tp0_dcp0_ep0_rank0.*.pt.trace.json.gz` / `…rank1…` — c=1 torch traces (both ranks)
- `p2-c12_dp0_pp0_tp0_dcp0_ep0_rank0.*.pt.trace.json.gz` / `…rank1…` — c=12 torch traces (both ranks)
- `p2-c1_…async_llm….pt.trace.json.gz` / `p2-c12_…async_llm….pt.trace.json.gz` — frontend traces (tiny)
- `*.profiler_out.txt` — per-rank profiler console output (6 files)
- `capture-summary.json` / `capture-summary-c12.json` — capture harness summaries (warmups, profile start/stop, windowed /metrics deltas)
- `p27-c1-analysis.json` / `p27-c12-analysis.json` — analyzer output (per-step rows, pooled means, counts, top raw kernels)
- `r140-fork-docker.log` — full fork docker logs (launch readbacks, profiler start/stop USDT lines, access log)
- `r140-fork-inspect.json` — docker inspect (mounts incl. `/profiles`, env, args, restart policy)
- `r140-fork-memsample.log` — 5 s host-RAM sampler (load ramp + steady plateau)
- `r140-fork-snapshot.md` — `run-log.sh` machine-readable snapshot (host state, exit code, capture liveness)

## Restore

Canonical relaunched UNCHANGED from the NVMe dev-copy at 08:20:17 (R-141): `/v1/models`
`max_model_len: 524288`, smokes `17×23 → '391'` + `get_weather({"location":"San Francisco"})`
tool_calls exact, all P2.7 readbacks exact vs R-139 (offload 87.41, loading 53.86 GiB, KV
1,222,746 = 2.33×, 52 cache-state lines, graphs 7/5/6), margin 8.98 GiB, 0 new CE/Xid,
access log local-only, **serving :8094**.
