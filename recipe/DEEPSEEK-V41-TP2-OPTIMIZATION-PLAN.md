# DeepSeek-V4.1-Flash TP2 optimization plan — next ladders on the 2-card box

Date: 2026-12-21 (updated after P2.7b)
Status: **P0 COMPLETE (R-111/R-113) → P2 COMPLETE + PROMOTED 2026-12-18 (R-122/R-124) → P2.5 PROFILE COMPLETE (R-125/R-126) → P2.3 ROUTING PROBE COMPLETE 2026-12-19 (R-127/R-128) → P2.4 COPY-ENGINE/TRITON SCREEN COMPLETE 2026-12-19 (R-129/R-130) = clean NEGATIVE/NULL (25.4–25.6 GB/s = 91 % of bulk; promoted `flat_i64` already optimal) → P2.8/P1 BOUNDARY CAP + ARENA SQUEEZE COMPLETE 2026-12-20 (R-131…R-134; R-136 relaunch) = P2.8b PROMOTED: arena 4 GiB + fractional cap 87.374 lands the whole-layer boundary EXACTLY (offload 87.41 = 26 full layers 0–25, layer26 resident; loading 53.86 GiB), c=1 12.21→12.58 tok/s (ITL 77.5→75.5 ms, +3.0 %), c=12 24.70→24.95 mean, margin 8.51 GiB pre-deep / 6.04 post-deep (gates PASS); P2.8d arena 3 + cap 84.012 (two resident layers, c=1 13.00/72.9 ms +6.6 %) GATE FAILED on margin → NOT promoted → P2.7 DYNAMIC LFU EXPERT CACHE COMPLETE + PROMOTED 2026-12-20 (R-137/R-138; validation R-139): K=4 cache (0.91 GiB/rank) + arena 3 GiB → c=1 14.76 tok/s / 63.7 ms (+17.3 %), c=12 26.81 (+7.5 %), margin 8.98/6.14 → P2.7 fresh profile COMPLETE 2026-12-21 (R-140/R-141): K=4 step copy 47.28 ms = 79.3 % c=1 wall / 119.58 = 84.2 % c=12, copy+compute overlap 0.3 %/0.0 % (dependency-serialized), implied hit ~20–25 % → P2.7b FUNDED CACHE GEOMETRY COMPLETE + PROMOTED 2026-12-21 (R-142/R-143; R-144 confirmatory; validation R-145): funding cap 90.735 (27 host layers, −2.7 % control) + K=16 cache (3.78 GiB/rank) → c=1 18.61 tok/s / 49.45 ms (+25.0 % vs R-139), c=12 31.79 / 368.7 ms (+18.5 %), margin 9.40/7.00 GiB, accuracy bit-exact.** P2.5/P2.3 inputs stand: step scales with routing union U; copy bytes = U × 8.96 MiB × host layers; K=4 hit ~22.8 % c1 / ~13.9 % c12-short, K=16 captures most of the working set. **Remaining ladder: P2.6 overlap dependency-bound (≤~2–3 % realistic: only FC1/act behind w2 copy); P3/P4 ≤2.5 % combined; K=32 needs another funding layer (+3.73 GiB/rank, ~−3 % drag) — next candidate if pursued.** Mainline stays on proven TP2
`recipe/serve-deepseek-v41-flash.sh` (port `:8094`): `TP2`, `MAX_MODEL_LEN=524288`,
`CPU_OFFLOAD_GB=90.735` (auto TP2 boundary cap; 27 full host layers 0–26 = 90.769 GiB/wkr) +
`CPU_OFFLOAD_PARAMS=experts`, `KV_CACHE_MEMORY_BYTES=3221225472` (3 GiB), `MAX_NUM_SEQS=12`,
graphs/parsers + **P2/P2.7b overlay (`P2_EXPERT_STAGING=1`, `P2_CACHE_SLOTS=16`, R-122/R-124 +
R-137/R-143)**; measured **18.61 tok/s single (ITL 49.45 ms), 31.79 tok/s aggregate @ c=12
(ITL 368.7 ms), prefill ~1.15 ms/tok linear to 438K+** (pre-P2 baseline: 9.25 / 17.23; P2.7 K=4
canonical R-139: 14.89 / 26.82; rollback to P2.7 K=4: `P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374`;
to P2.8b: `P2_CACHE_SLOTS=0` + 4 GiB arena + p2 overlay; or `P2_EXPERT_STAGING=0`).

Source of the ladders below: the lower-level source audit done while designing padded TP3 for
3 cards. The TP3 plan/iterator/orchestration live on branch `dsv41-padded-tp3` (not main):
`git show origin/dsv41-padded-tp3:recipe/DEEPSEEK-V41-PADDED-TP3-PLAN.md`. The TP3 geometry
itself does **not** carry over to TP2 (see §1), but the audit exposed where TP2 spends its
non-expert time/memory and where the real streaming headroom is.

---

## 1. What the TP3 lower-level audit tells us about TP2

### 1.1 TP2 has no padding waste — do not chase padding on 2 cards

Every dimension that TP3 had to pad is already exact at TP2:

| Component | TP2 split | Status |
|---|---:|---|
| attention heads / groups | 64/2=32 heads; 8/2=4 groups; 8 heads/group | exact |
| `wq_b` output | 32768/2=16384 = 32×512 | exact |
| `wo_a`/`wo_b` groups | 8/2=4 groups each; 8192/2=4096 | exact |
| routed/shared experts | intermediate 2304/2=1152 = 36×32 (also 9×128) | exact |
| Engram table | 24 hash cols/2=12 | exact |
| Engram `wkv` | 25600/2=12800 | exact |
| vocab / `lm_head` | 129280/2=64640 | exact |
| KV cache | MLA latent replicated (not sharded); per-GPU arena 6 GiB | no padding |

The TP3 padding patches therefore buy **nothing** on TP2 by themselves. The transferable asset
is the map of replicated work, collectives, weight/offloader layout, and the SM120 kernel gaps.

### 1.2 Modules that are replicated (not TP-sharded) on TP2

Source inspection in `vllm/vllm-openai:nightly` (container paths under
`/usr/local/lib/python3.14/dist-packages/vllm/`):

- `models/deepseek_v41/attention.py`:
  - `fused_wqa_wkv = MergedColumnParallelLinear(..., disable_tp=True)` — `wq_a`+`wkv` replicated.
  - `DeepseekV4Indexer`: `wq_b`, `weights_proj`, `wk` are `ReplicatedLinear`; comment: "no tensor
    parallel, just replicated". Indexer `k_cache` and top-k work replicated on each rank.
  - `DeepseekV4GroupedWoA` + `models/deepseek_v4/nvidia/ops/o_proj.py`: on SM120 `_can_fuse_wo_a`
    requires device family 100 (SM100/SM103), so SM120 runs the split
    `fused_inv_rope_fp8_quant`/`deep_gemm_fp8_o_proj` + `wo_b` path.
- `models/deepseek_v41/compressor.py`: `fused_wkv_wgate = DeepseekV4CompressorKVScoreLinear(...,
  disable_tp=True)` — compressor replicated; compressed/indexer caches per-rank replicated.
- `models/deepseek_v41/common/engram.py`:
  - hash tables are TP-sharded by hash columns (24 cols → 12/rank);
  - `ParallelEngramEmbedding.forward` does `tensor_model_parallel_all_gather(out, dim=1)` for
    each Engram layer (layers 1 and 14);
  - `Engram.wkv = ColumnParallelLinear(6144, 25600, gather_output=True)` shards output columns
    and does another TP all-gather per Engram layer;
  - `Engram._create_wkv` is `ColumnParallelLinear`; `EngramBatch.create` returns `None` when
    `table.tp_size > 1`, so the batched DP staging path is not used in TP2;
  - SM120 also does **not** use the SM80/SM90 side-by-side Lamport all-gather
    (`models/deepseek_v41/nvidia/specialized_decode/ampere/columns.py:supports_column_gathers`
    requires device capability 80/90 and custom all-reduce `ca_comm.fully_connected`), so
    Engram hash rows, Engram `wkv`, and `lm_head` logits fall back to the standard TP group
    all-gather on SM120.
- `models/deepseek_v41/nvidia/model.py`:
  - `self.use_sequence_parallel` is false for plain TP2 (`_use_sequence_parallel` requires EP);
  - `fuse_mhc_all_reduce` is false on SM120 (`supports_mhc_all_reduce` is SM90 TP8 / SM100 TP4
    and NVLink-multicast gated; `supports_ampere_all_reduce` is SM80);
  - `VocabParallelEmbedding` / `ParallelLMHead` are split across TP; sampling gathers logits
    every decode step (on SM120 through the normal TP all-gather path, not `columns.py`).

### 1.3 The real TP2 bottleneck accounting (from R-089/R-101/R-103/R-108/R-109)

- Decode is **host-weight-stall-bound**: GPUs at 100% util at ~91–110 W; deep-context ITL =
  short-context ITL (103.8 ms).
- Model host stream ~**13.7–14.5 GiB/s** effective vs **27.5 GB/s** bulk pinned H2D (Gen4 x16):
  **~53% of bulk → ~2× headroom** if the stream path can be packed/prefetched/scheduled better.
- Current offload placement: `--cpu-offload-params experts`; per-rank expert pool ~**138.74 GiB**;
  cap-90 offloads **90.7 GiB/rank**, leaves ~48 GiB experts + dense (~50.56 GiB loading total)
  on GPU; KV arena 6 GiB; pre-deep margin ~10.9 GiB/card, post-deep ~8.2–8.4 GiB.
- E2a: arena 6→4 GiB was **throughput-neutral**, readback 3.11× @ 512K, **+2.1 GiB/card** margin.
- E2b: cap 90→88 on top of arena 4 moved only **1.19 GiB/rank** actual residency (offload
  90.7→89.52; loading 50.56→51.75 GiB) because the offloader allocates whole tensors — **+1.0%
  single (9.34 tok/s, 102.9 ms), +1.1% aggregate (17.42)**; matches ~1.1 ms/GiB exchange rate.
- Host shmem ~608 GiB includes ~221–240+ GiB driver-held pinned-allocator **ghost pages** (values
  reported range across R-103/R-106 docs; cgroup `memory.numa_stat` is the ledger); E1 proved
  those pages **ignore worker process mempolicy**, so worker `numactl --preferred-many` is retired.
- E2c (cap→84) and E5 (seqs→16) were not run; prior estimate: cap→84 ~+5% at margin ~5.9 GiB
  (below the 5 GiB watch rule if deep-ctx allocates its one-time +2.7 GiB workspace).

---

## 2. Prioritized TP2 ladder (use this order next session)

| Pri | Ladder | Cost/risk | Hypothesis / expected | First gate |
|---|---|---|---|---|
| **P0 ✅** | **Profile one TP2 decode round — DONE 2026-12-18 (R-111/R-113; §2.0)** | done | Split 103.3 ms: **host-MoE chain 94.18 ms (27 layers × 3.49 ms) = 91 % of critical path**; dense GEMMs 40.73 ms overlapped; collectives/attention negligible | delivered: R-113 breakdown + `evidence/v41-p0-profile/` |
| **P2.8/P1 ✅ PROMOTED (b)** | **Offload tensor-boundary cap + KV arena squeeze** | done (R-131…R-134; R-136) | **P2.8b PROMOTED:** arena 4 GiB + cap **87.374** lands 26 full layers offloaded / layer26 resident exactly (offload 87.41, loading 53.86 GiB); c=1 12.58 tok/s/75.5 ms (+3.0 %), c=12 24.95 mean, margin 8.51 pre / 6.04 post-deep. **d (84.012, two layers)** +6.6 % single (13.00/72.9 ms) but post-deep 4.00 GiB < 5 watch → **rejected** | **MET for b — canonical default; superseded margin by P2.7** |
| **P2.7b ✅ PROMOTED** | **Funded cache geometry: cap 90.735 (27 host layers) + K=16 LFU cache (3.78 GiB/rank)** | done (R-142/R-143; R-144; validation R-145; §2.1) | funding control −2.7 % single / −3.1 % agg; K=16 **c=1 18.61 tok/s / 49.45 ms (+25.0 % vs R-139; +29.5 % vs control), c=12 31.79 / 368.7 ms (+18.5 %; +22.4 % vs control), margin 9.40 launch / 7.00 post-deep, accuracy bit-exact (valid ref chain), deep needles** | **MET — canonical default; K=32 next rung needs another funding layer** |
| **P2.7 ✅ PROMOTED** | **Per-host-layer persistent GPU LFU expert cache (K=4) + arena 3 GiB** | done (R-137/R-138; R-139 validation; R-140/R-141 profile; §2.1) | **c=1 14.76 tok/s / 63.7 ms (+17.3 %); c=12 26.81 (+7.5 %); margin 8.98/6.14 GiB; KV 2.33× @512K**; fresh profile: copy 79.3 % c=1 / 84.2 % c=12, overlap 0.3 %/0 % — superseded by P2.7b but retained as rollback | **MET — historical; K=4 hit ~20–25 % → motivated P2.7b** |
| **P2 ✅ PROMOTED** | **Host→GPU expert stream: unique-expert dedup + vectorized UVA→GPU staging (overlay)** | done (R-114…R-124; §2.1) | **c=1 9.25→12.20 tok/s (+31.9 %); c=12 17.23→23.54 tok/s (+36.6 %); accuracy 6/6 exact; margin 10.20 GiB launch / 9.19 GiB post-sweep** | **MET — promoted to canonical launcher defaults, canonical :8094 serving P2 (R-124)** |
| **P2.4 ✅ NEGATIVE** | **Copy-engine / Triton micro-optimization** | done (R-129/R-130; §2.1) | Every variant 25.4–25.6 GB/s = 91 % bulk ceiling; block/warps/cache/eviction/grid ±0.1 %, fused/persistent ≤−0.29 %; promoted kernel already optimal | **CLOSED — no fork; UVA read path is the wall** |
| **P3 ❌ NEGLIGIBLE (re-ranked)** | **Engram/logits collectives + replicated work** | low-medium | Fresh R-140 profile: gather_embed_logits 0.370 ms + NCCL all-gather 0.028 ms c=1 = **0.7 % wall** (0.4 % c=12); not a lever | **parked — only if a future profile shows >5 %** |
| **P4 ❌ NEGLIGIBLE (re-ranked)** | **Attention/kernel leftovers** | medium-high | Fresh R-140 profile: sparse MLA 0.619 + mHC 0.829 ms c=1 = **2.4 % wall** (1.5 % c=12); dense fi_gemm 4.29 ms = 7.2 % but hidden/structural | **parked — <5 % potential** |

### 2.0 P0 result — where one TP2 decode round actually spends 103.3 ms (2026-12-18, R-111/R-113)

**Method:** torch-profiler capture on the canonical config (loopback fork, dev-copy, profiler-start
step discarded). Steady average = 5 steps × 2 ranks; full artifacts in `evidence/v41-p0-profile/`
(parser `recipe/experiments/p0_analyze_trace.py`; launcher fork `recipe/serve-deepseek-v41-flash-p0.sh`).

| Component (kernel self-time) | mean ms/step | notes |
|---|---:|---|
| **Routed-expert MoE — host-offloaded layers** | **94.18** | **27 layers** (0–26) × 3.49 ms; serial (union = sum); span **99.50 ms = 96.3 % of wall**; in-kernel UVA wait (explicit H2D ≈ 0) |
| **Routed-expert MoE — GPU-resident layers** | **1.11** | **13 layers** (27–39) × 0.085 ms = **41× faster** than a host layer; resident tail **3.56 ms** |
| flashinfer MXFP8 dense/attention/indexer/Engram/lm_head GEMMs | 40.73 | 210 calls/step; **39 % of wall active**, mostly overlapped behind host MoE (34.4 % of wall fi+host_moe) |
| other elementwise/topk/norm/quant/indexer/compressor/sampling | 4.68 | 808 calls/step |
| mHC TileLang / sparse-MLA attention | 0.78 / 0.61 | negligible at c=1 |
| NCCL all-reduce / all-gather | **0.95 / 0.026** | 81 / 4 calls per step — **not a bottleneck** (corrects R-111's 24.2 ms; see R-111 correction note) |
| embed/gather/logits kernels | 0.39 | |

- Step wall **103.33 ms**, GPU busy **102.97 ms** (99.5 %), kernel-sum **143.53 ms** → **1.39× overlap**
  (avg 1.37 streams active, max 2). Host MoE active 91.1 % of wall: 55.0 % solo, 34.4 % with fi_gemm.
- `nvidia-smi`: 100 % util @ 90–106 W, SM 2550–2610 MHz, mem 13,365 MHz → stall-bound confirmed.
- **Decision:** **P2 gets the main budget** — the host MoE chain is ~91 % of the critical path; a
  successful stream-path fix has the only credible ≥10 % single-stream ceiling (dense ~41 ms becomes
  the next floor; resident tail shows all-resident 13 layers take 3.56 ms). **P1 is cheap support:**
  one full host layer moved to VRAM saves ~3.4 ms (~3.3 % single) at ~3.36 GiB/rank; arena 6→4 GiB
  + boundary-aware cap can likely fund one such layer within the ≥5 GiB post-deep watch rule.
  **P3/P4 deferred:** Engram/logits gather ≤0.4 ms and sparse MLA/mHC <1.5 ms at c=1; revisit only
  after P2 shifts the floor to dense compute.

### P0 — FIRST: instrument one TP2 decode round (no flag change) — ✅ DONE (R-111/R-113)

Goal: replace guesses with a component table. Use the canonical proven config on a dev-copy
window (`MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214`), one short fixed prompt,
warmup requests discarded (P6), then capture a steady-state trace with `VLLM_TORCH_PROFILER_DIR`
or nsys (containers carry `SYS_PTRACE`; use a distinct test name/port/log if launching a
fork, or activate profiling through the launcher env if supported). Record:

- total decode step and ITL;
- time waiting on UVA expert weight loads / H2D copies (per layer or total);
- TP all-reduce wait (attention `wo_b`, MoE/shared/down, mHC boundaries);
- Engram hash-head all-gather, `wkv` all-gather, and logits all-gather times;
- attention/MLA sparse kernels + indexer/compressor kernels;
- MoE kernel + mHC/RMSNorm/activation compute;
- GPU power/util/clocks (confirm stall-bound vs compute-bound).

Add a `RUN-LOG` entry with the breakdown and the decision (which of P1–P4 gets budget).
Do not change the canonical defaults for the profile. If profiling requires stopping the
serving container, do it through the launcher and restore canonical afterward (the
`dsv41-throughput-tester` subagent path is available).

### P1 — Offload tensor-boundary cap + KV arena squeeze (cheap ladder)

Two related levers, but still **one variable per attempt** (P2):

1. **Arena:** E2a already proved arena 6→4 GiB is throughput-neutral with 3.11× readback and
   +2.1 GiB/card margin. Next test arena **4→3 GiB** (expected ~2.33× @ 512K by linear readback)
   and only if 3 passes consider 2 GiB (~1.55× — fits one 512K request, but concurrent sessions
   self-throttle; keep only if target workload tolerates it). Read back
   `GPU KV cache size` / `Maximum concurrency` every launch; never carry the 6 GiB figure.
2. **Boundary-aware cap:** inspect vLLM's UVA offloader (source in image:
   `model_executor/model_loader/utils.py`, UVA offload code; search `cpu_offload_gb`,
   `--cpu-offload-params`, `_vllm_is_uva_offloaded`) to compute the cumulative sizes of the
   offloadable routed-expert tensors per rank. Cap is committed in whole tensors, so E2b's 2 GiB
   nominal cut moved only 1.19 GiB. Pick cap values that land immediately below a tensor boundary
   to maximize actual **Model loading GiB** per GiB of margin lost. (Cap may accept fractional
   GiB — verify CLI type; if integer only, tabulate integer breakpoints; do not hand-edit
   canonical launcher.)
3. Run cap steps one at a time (e.g. 88 → next useful boundary → ...), stop if pre-deep margin
   <~6 GiB or post-deep margin <5 GiB watch rule; measure c=1 and c=12 windows, windowed ITL,
   deep probe if practical, CE/telemetry, access-log audit around probe windows.
   *P0 input (R-113):* each full host-offloaded MoE layer is ~3.36 GiB/rank and ~3.49 ms (saving
   ~3.3 % single-stream if it becomes GPU-resident — 13 resident layers run at 0.085 ms/layer, 41×
   faster). E2b's cap-88 moved 1.19 GiB (partial layer, +1 %), so the useful target is a cap that
   crosses the next whole-layer boundary, not another arbitrary 2 GiB step.

Expected: P1 alone likely a few percent; it is a cheap way to fund/validate P2 experiments and
find whether boundary-aware cap choice beats E2b's +1%. Do not push cap blindly to 84 without
the arena margin math.

### P2 — Attack the UVA expert stream gap (highest potential payoff)

**P0 confirms this is the main lever (R-113):** 27 host-offloaded MoE layers cost **94.18 ms**
serial (91 % of wall), 13 resident layers cost 1.11 ms, and dense GEMMs (40.73 ms) already overlap
behind the stream — so the stream path is ~96 % of the step span. Effective UVA decode stream
~13.7–14.5 GiB/s vs 27.5 GB/s bulk pinned H2D; per-rank active expert bytes ~1.45 GB/token (TP2);
~2× headroom. Padding/weight-loading
audit mapped the exact expert tensor/block layout (`moe_intermediate_size=2304`, FP4 block32
scales, per-rank intermediate 1152, all 384 experts replicated per rank unless EP).

Sub-ladders, cheap→expensive:

1. **Microbenchmark the actual transfer path** (no model changes): measure bandwidth of
   (a) one large contiguous pinned H2D copy, (b) the same bytes split into the expert tensor
   sizes/shapes vLLM loads per layer, (c) copies interleaved with kernel launches. This separates
   hardware/DMA-size overhead from scheduling/synchronization overhead. Record before touching
   model code.
2. **Trace expert accesses:** per layer, which experts are routed across a representative
   batch (c=1 and c=12); measure expert frequency skew, hash-layer determinism, repeated experts
   within/across steps. If hot experts exist, test a **GPU hot-expert cache** using available
   margin (P1 can fund it); if routing is uniform, skip caching.
3. **Packed host-side expert layout:** if microbenchmark shows per-tensor/small-DMA overhead,
   pack offloaded expert weights+scales into contiguous per-layer/per-expert buffers in our own
   patch (official vendor weights, P12-clean; no quant change) so a single large H2D streams
   each active expert (or layer's active set) near bulk bandwidth. Keep semantics identical;
   validate logits/output equivalence.
4. **Expert-aware async prefetch / overlap:** current prefetch offloader was ruled out as
   layer-granular bulk DMA (R-100), not expert-selection prefetch. Investigate overlapping the
   next layer's active-expert copy with current compute/attention/mHC using a side stream;
   hash-MoE layers may allow token-id-only lookahead, non-hash layers may only prefetch after
   gate routing or within-layer. Prototype only after P0 shows H2D wait dominant and (1)/(3)
   quantify the ceiling.
5. Any implementation must stay manual-only (`restart: no`), use launcher/overlay mounts, pin
   image/version, record every attempt in `RUN-LOG.md`; target **≥10% single-stream** and no
   aggregate regression; if it does not beat that, keep it as negative evidence.

### 2.1 P2 RESULT — 2026-12-18 (R-114 … R-124) — **unique-expert dedup + vectorized UVA→GPU staging PROVEN & PROMOTED**

**Measured end-to-end (same 512K/seqs12/cap90/experts/6GiB/graphs config; 384-tok benches, warmup discarded):**

| Attempt | c=1 tok/s (ITL) | c=12 agg tok/s (ITL) | Accuracy | Verdict |
|---|---|---|---|---|
| Baseline (R-105/R-119) | 9.25 (103.8 ms) | 17.23 (688.3 ms) | reference | — |
| R-118 stride/byte `index_select` staging | 7.88 (122.8) −14.8 % | 12.76 (932.8) −25.9 % | token_ids + logprobs exact (0.0) | negative (slow copy) |
| R-120 vectorized `flat_i64` `index_select` staging | 12.30 (76.7) +33.0 % | 12.71 (935.9) −26.2 % | exact (0.0) | c=1 win; c=12 duplicate-bytes loss |
| R-122 `flat_i64` + Triton unique dedup (fork) | 12.19 (77.7) +31.8 % | 24.38 (481.7) +41.5 % | exact (0.0) | **both gates PASS** |
| **R-124 promoted canonical (1 pass)** | **12.20 (77.8) +31.9 %** | **23.54 (497.7) +36.6 %** | **broad 6/6 exact; 7.15e-7 max logprob ULP (3923-tok long needle); tool_calls exact** | **PROMOTED, :8094 serving** |

Concurrency curve on promoted canonical (R-124 single-pass): c=1 12.20 (base 9.25, +31.9 %), c=2 13.86 (10.87, +27.5 %), c=4 17.13 (12.37, +38.5 %), c=8 21.21 (15.30, +38.6 %), c=12 23.54 (17.23, +36.6 %). Access log clean (all 172.17.0.1), 0 CE / 0 Xid, readbacks exact (offload 90.7, loading 50.56 GiB, KV 2,445,538 = 4.66×, graphs 7/5/6), VRAM 62,970 MiB/card launch → margin 10.20 GiB pre-deep, 64,000 MiB / 9.19 GiB after sweep (watch rule).

**Mechanism (as promoted):** `recipe/experiments/deep_gemm_moe_p2.py` is bind-mounted over vLLM's `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py` (official image + official weights; P12-clean local overlay). In `DeepGemmFP4Experts.apply`, when `VLLM_P2_EXPERT_STAGING=1`, the UVA-offloaded Parameter carries `_vllm_is_uva_offloaded`, `rows<=12`, `slots=rows*topk<=72`, no `expert_map`/`expert_tokens_meta` and not `apply_router_weight_on_input` (prefill rows=8192 and 13 GPU-resident layers bypass untouched):
1. **Dedup (Triton `_p2_dedup_kernel`, 0.028 ms):** S≤72 global ids → first-appearance unique ids[0..U−1], local remap[0..S−1], U on GPU; fixed S_PAD=128, −1-padding safe; no host sync (graph-safe).
2. **Copy only unique experts (Triton `_p2_copy_unique_kernel`):** grid `(slots, cdiv(row_elems, 4096))`; each expert row viewed as contiguous int64 flat block; only `slot<U` copies from UVA host into a 0.63 GiB GPU staging buffer; destination flat allocation is viewed with the source's exact TMA N-major scale strides (`w1s (92160,1,2304)`, `w2s (46080,1,5120)` — DeepGEMM `layout.hpp:124` assert). Measured **25.6 GB/s** = 91 % of bulk DMA ceiling (28.0 GB/s) and **1.81×** the PyTorch stride/byte `index_select` path (14.1 GB/s at slots=6). At c=12 dedup shrinks staged bytes 637→~430 MB (U≈48 of 72 slots).
3. **Same DeepGEMM kernels** run on local slot ids; topk_ids replaced with local remap; prewarm Triton kernels during `profile_run` before CUDA-graph capture. Raw byte copies + same GEMM arithmetic ⇒ numerics preserved (token_ids bit-identical, logprobs 0.0 or one ULP).
**Rollback:** canonical launcher env `P2_EXPERT_STAGING=0` removes mount + env and restores the baseline UVA in-kernel path. Other knobs: `P2_DEDUP=1 P2_MAX_ROWS=12 P2_MAX_SLOTS=72 P2_COPY_MODE=flat_i64 P2_COPY_BLOCK=4096 P2_PATCH_FILE=...`. Evidence: `evidence/v41-p2-staging/`, `evidence/v41-p2-promotion/`, `evidence/v41-p2-microbench/`.

### P2.5 RESULT — 2026-12-19 (R-125/R-126) — the promoted P2 step is a serial copy chain

**Method:** torch-profiler capture of the promoted-P2 canonical config on a loopback fork
(`recipe/serve-deepseek-v41-flash-p2prof.sh`, `:8194` 127.0.0.1, dev-copy MODEL; byte-identical
serving flags + `/profiles` + `--profiler-config`); warmups discarded, first profiled iteration
excluded (R-111/R-113 method); steady c=1 = 5 steps × 2 ranks, c=12 = 6 steps × 2 ranks; analyzer
`recipe/experiments/p2_analyze_trace.py`; evidence `evidence/v41-p2-profile/`. Capture ITL median
≈78 ms = promoted-P2 baseline reproduced (not 103.8).

| Component (kernel self-time, mean ms/step) | c=1 (wall **77.55 ms**) | c=12 trace (wall **164.47 ms**) |
|---|---:|---:|
| **p2_copy (`_p2_copy_unique_kernel`, 108 = 27 layers × 4 tensors)** | **65.749 (84.8 %)** | **142.532 (86.6 %)** |
| other (act_and_mul 9.21, MXFP8 quant 2.79, gemvx 1.59, topk/indexer…) | 14.884 (19.2 %) | 13.412 (8.2 %) |
| fi_gemm (flashinfer MXFP8, n=210) | 7.423 (9.6 %) | 5.317 (3.2 %) |
| moe_gemm (27 staged local 1.856 + 13 resident 1.118) | 2.998 (3.9 %) | 7.914 (4.8 %) |
| nccl all-reduce / all-gather | 1.247 / 0.028 | 3.069 / 0.098 |
| mHC / sparse_mla / **p2_dedup** / gather / uncat | 0.822 / 0.617 / **0.263 (0.3 %)** / 0.361 / 0.096 | 1.262 / 0.811 / 0.271 / 0.450 / 0.128 |
| busy / idle / kernel-sum / overlap | 77.20 / 0.35 / 94.49 / **1.22×** | 163.55 / 0.92 / 175.26 / **1.07×** |

- **Critical chain = per-layer copy** (27 × ~2.44 ms). Copy active 85.5 % of wall c=1, **solo 68.7 %,
  overlapped with compute only 16.5 %** (c=12: solo 81.2 %, overlap 5.1 %); GPU busy 99.5 %.
- Effective in-server copy bandwidth **~23.2 GB/s** (U=6/layer ⇒ ~1.52 GB / 1.42 GiB/step) = ~90 % of
  the 25.6 GB/s bare-copy bench / ~83 % of 28.0 GB/s bulk DMA; remaining copy gap ≈ 0.3 ms/layer
  overhead (4 launches + dedup + staging bookkeeping). P0's 94.18 ms in-kernel UVA wait became
  65.75 ms dedicated copy + 1.86 ms local GEMMs (−27 ms = the +31.9 % win).
- **c=12 probe caveat:** trace wall 164 ms ≪ R-124 bench ITL 497.7 ms because 12 homogeneous short
  prompts imply routing union **U≈15/layer vs U≈48** in the diverse 384-tok campaign bench. Copy
  bytes = U × 8.96 MiB × 27 ⇒ **step time scales directly with routing union** — P2.3 is the next
  diagnostic, and any U-reduction (hot-expert cache P2.7) scales the whole step.
- **Decision inputs:** P2.4 copy tuning (+8 % copy ≈ −5 ms c=1 → **+6–7 % single**); P2.6 overlap
  headroom is bounded (wall−copy ≈ 11.8 ms c=1 / 21.9 ms c=12, and copy solo 69/81 % because
  copy i+1 needs router i+1; cross-layer prefetch router-blocked); P2.8/P1 moving one host layer
  resident now skips both copy + local GEMM ≈ **~4 ms/layer ≈ 5.6 %/layer single** (pre-P2 3.3 %).
  P2.3 → P2.4 are the next two rungs; P2.6 only if a concrete overlap mechanism emerges.

### P2.3 RESULT — 2026-12-19 (R-127/R-128) — routing union is the copy-bytes law; static hot set is margin-blocked

**Method:** loopback fork `recipe/serve-deepseek-v41-flash-p2route.sh` (`:8194`, promoted-P2 config
byte-identical + `--enable-return-routed-experts`; one variable = instrumentation flag only).
OpenAI responses carry `routed_experts` = base64 .npy, **uint16** shape `(num_tokens-1, 40, 6)`,
logical ids captured at the router before the P2 remap. Probe `recipe/experiments/p2_routing_probe.py`
(warmup discarded; 6 sequential c=1 diverse prompts + 12 concurrent bench-mimic prompts, max_tokens
24, temp 1.0, thinking on, ignore_eos; 23 pure-decode rows/request); refinement
`p2_routing_refine.py`; evidence `evidence/v41-p2-routing/`. Launch readbacks exact vs R-124
(offload 90.7, 50.56 GiB, KV 2,445,538/4.66×, graphs 7/5/6, margin 10.2 GiB, 0 Xid/CE,
access log 172.17.0.1 only).

| Metric | c=1 | c=12 (12 concurrent, 24-tok bench-mimic) |
|---|---|---|
| union U per (step,layer) | **6.00 exactly** (dedup structurally neutral) | mean **20.22**, steady steps 8+ **23.55**, min 6 / max 41, p50 21, p90 29; per-layer mean **16.6–25.6** (flat; host≈resident) |
| distinct experts/layer | 151 of 384 | **80.3** of 384 |
| skew (selection share) | top1 8.0 %, top8 33.7 %, top16 47.9 %, top10 %=69.9 %, norm-entropy 0.728 | **top1 11.4 %, top8 47.7 %, top16 65.1 %, top10 %=87.7 %**, norm-entropy 0.614 |
| step stability | Jaccard 0.239, prev-union contains 35.4 % | **Jaccard 0.404, prev-union contains 55.5 %** |
| steady copy bytes | 1.417 GiB/step | **5.57 GiB/step** (3.9× bytes) |

**Hot-set coverage** (train first half of c12 steps → test second half, per layer; 27 host layers):
H=4 13.9 % @0.94 GiB · H=8 23.4 % @1.89 · H=16 37.0 % @3.78 · **H=32 55.1 % @7.56 GiB** ·
H=64 74.3 % @15.1 (not fit) · H=128 79.8 % @30.2. Cross-workload c1→c12 transfer is ~9 points
worse (H=32 46.3 %); c1 split-half H=32 48.1 %. **U caveat:** 24-tok same-template bench-mimic
diverges less than the real 384-tok campaign bench — U ramps with context divergence (~7
batch-fill → ~24 steady 24-tok → **≈48** R-124 diverse bench), so short-probe coverage is an
upper bound for real workloads.

**Decision inputs (P2.3 → next):**
- **Copy = U × 8.96 MiB × 27 confirmed**; U-reduction scales the whole step, but no layer is hot
  and **static frequency-pinned P2.7 is margin-blocked**: only H≤32 fits (7.56 GiB) and it breaches
  the ≥5 GiB post-sweep margin watch (leaves ~1.6 GiB); H=64 cannot fit; transfer is weak.
- **Dynamic delta-cache is the viable P2.7 shape:** 55.5 % of each c12 step's union was already in
  the previous step's union (union-minus-prev-union staging), but needs graph-safe eviction/remap
  bookkeeping and still misses ~45 %/step.
- **P2.4 copy-engine tuning is the workload-independent win now FIRST** (copy 84.8 % of c1 wall;
  in-server ~23.2 GB/s vs bare-copy 25.6 / slice DMA 27.7 / bulk 28.0; +8 % copy ≈ +6–7 % single).
- First-order wall-vs-U model calibrated at U=6→77.55 ms over-predicts 8–13 % at U≥15
  (U=16→187 vs 164.5 observed; U=48→538 vs ~498 bench) → conservative; effective copy bandwidth
  improves at larger contiguous U.

**Ladder ledger + remaining candidates (anything not yet tried is written down here):**

- **DONE (negative, recorded):** R-114 microbench (UVA zero-copy kernel read 24.5–24.8 GB/s contiguous / 22.9 slices; bulk pinned H2D 28.0 GB/s; DeepGEMM UVA stream 13.7–14.5 GiB/s is access-pattern/dispatch-bound, not DMA-size/launch-interleave) · R-116/R-118 bare-container DeepGEMM JIT selftest blocked (`cuLaunchKernelEx` 719 + Xid 43; allocator-env and serve-flag hypotheses falsified; fork serve containers launch fine; upstream filing still open) · R-118 stride staging (accuracy exact, throughput negative) · R-120 flat_i64 without dedup (c=1 win, c=12 duplicate-bytes regression) · R-122/R-124 win (promoted).

**NEXT PLANNED — prioritized order (updated 2026-12-19 after P2.5; written down so the ladder is explicit):**

1. **P2.5 — Profile the promoted P2 step — ✅ DONE 2026-12-19 (R-125/R-126; result above).** p2_copy 65.75 ms = 84.8 % of the 77.55 ms c=1 step (108 launches = 27 layers × 4 tensors), copy solo 68.7 %, dedup 0.263 ms (0.3 %), moe_gemm 3.0 ms, fi_gemm 7.4 ms (I/O overlap 1.22×); c=12 trace 164.5 ms with copy 142.5 ms (86.6 %) and U≈15/layer; effective copy ~23.2 GB/s (~90 % of bare-copy bench). **Decision: next = P2.3 routing-union probe, then P2.4 copy engine; P2.6 overlap bounded (~15 %) / router-blocked; P1 layer now ~4 ms (~5.6 %)/layer; P3/P4 still negligible.**
2. **P2.3 — Routing-skew / union-size probe — ✅ DONE 2026-12-19 (R-127/R-128; result above).** U_mean 20.22 (steady 23.55; max 41; c1 U=6.00 exactly), per-layer 16.6–25.6 flat; skew top10 %=87.7 %, distinct 80.3/384; stability c12 Jaccard 0.404 / prev-union contains 55.5 %; hot-set union coverage H=32 55.1 % @7.56 GiB (margin-blocked), H=8 23.4 % @1.89 GiB, c1→c12 transfer −9 pts. **Decision: static hot cache P2.7 margin-blocked; dynamic delta-cache is the live P2.7 idea; P2.4 copy-engine is now FIRST.**
3. **P2.4 — Copy-engine / Triton kernel micro-optimization — ✅ DONE 2026-12-19 (R-129/R-130): clean NEGATIVE/NULL.** Bare-container screen (`recipe/experiments/p2_copy_tune_bench.py`, both GPUs, 23 variants × 2 sets, all `copy_ok=True`): every variant at **25.4–25.6 GB/s = 91 % of the 28.0 GB/s bulk-DMA ceiling**; block 2048–16384 × warps 4/8 × `.cg`/`.cv`/`.cs` × `evict_first` × hint × 1D grid order ±0.1 %; fused 1-launch-per-layer and persistent grid-stride only −0.29 % c=1 / −0.04 % c=12. Promoted `flat_i64 block=4096` already at Triton ceiling; the 25.5→28.0 gap is the UVA source-read path itself; in-server 23.2-vs-25.6 gap is NOT 4-launch structure. No fork justified (fused upper bound ~0–2 %). Evidence `evidence/v41-p2-copy-tune/`. Wrapper fixed post-run to forward `${EXTRA_ARGS[@]}`.
4. **P2.8 / P1 — Boundary cap + arena squeeze — ✅ DONE 2026-12-20 (R-131…R-134; R-136 relaunch; result above).** P2.8b PROMOTED to canonical: arena 4 GiB + cap 87.374 → offload 87.41 (26 full layers, layer26 resident), c=1 12.58/75.5 ms (+3.0 %), c=12 24.95 mean, margin 8.51 pre / 6.04 post-deep, KV 3.11× @512K; boundary mechanism verified exactly. P2.8d (arena 3 + cap 84.012, two resident layers) measured c=1 13.00/72.9 ms (+6.6 % vs R-124) but post-deep 4.00 GiB < 5 watch → **rejected**. Evidence `evidence/v41-p2-boundary/`.
5. **P2.7 — Per-host-layer persistent GPU LFU expert cache — ✅ DONE + PROMOTED 2026-12-20 (R-137/R-138; validation R-139; result below).** P2.3's static/union-delta intuition was turned into a feasible K=4 LFU cache with HBM gathers (0.91 GiB/rank, arena 3 neutral): c=1 **14.76 tok/s / 63.7 ms (+17.3 %)**, c=12 **26.81 (+7.5 %)**, accuracy bit-exact (broad 6/6, 256-token 256/256 logprob 0.0, deep needles), margin 8.98/6.14 GiB. K=8 (~1.8 GiB) leaves ~5.2 GiB post-deep — rejected as thin. Evidence `evidence/v41-p2-cache/`.
6. **P2.6 — Side-stream overlap / prefetch — ✅ CLOSED BY DEPENDENCY ANALYSIS 2026-12-21 (R-140 timeline).** Fresh P2.7 profile shows copy+compute overlap collapsed to **0.3 % c=1 / 0.0 % c=12** (R-125's 16.5 % was interval slop/aux-stream slop; non-copy work is dependency-locked between per-layer copy chains: gate_{i+1} needs MoE_i output → dense/attn_{i+1} → copy_{i+1}). Only same-layer FC1+act (~43 µs/layer ≈ 1.1 ms = 1.9 % c=1) can hide behind w2/w2s copy by splitting w1 vs w2 streams; shared experts already run on aux before the gate and finish during dedup/plan. Realistic ceiling **≤~2–3 %** — below the 10 % bar, not worth a load window; cross-layer prefetch remains router-blocked. Revisit only if a new routing-lookahead mechanism appears.
7. **P3/P4 — ✅ RE-RANKED NEGLIGIBLE 2026-12-21 (R-140).** P3 gathers 0.370/0.445 + all-gather 0.028/0.099 ms = **0.7 %/0.4 %** wall; P4 sparse_mla 0.619/0.809 + mHC 0.829/1.259 ms = **2.4 %/1.5 %**; fi_gemm 4.286/3.870 ms (7.2 %/2.7 %). Zeroing all P3+P4+fi_gemm still moves c=1 by only ~14.3 ms; none is the critical path while copy is 79–84 %.
8. **P2.7b — Funded cache geometry (cap 90.735 + K=16) — ✅ DONE + PROMOTED 2026-12-21 (R-142/R-143; R-144; validation R-145).** Funding control R-142 (cap 87.374→90.735 → 27 full host layers 0–26 = 90.769 GiB/wkr, loading 53.86→50.50 GiB, frees 3.3618 GiB/rank) costs −2.7 % c=1 / −3.1 % c=12; ONE variable R-143 `P2_CACHE_SLOTS=4→16` (27×16×8.96 MiB = 3.78 GiB/rank; net margin +0.49 GiB) → **c=1 18.61 tok/s / 49.45 ms (+25.0 % vs R-139; +29.5 % vs control), c=12 31.79 / 368.7 ms (+18.5 %; +22.4 % vs control)**, margin **9.40 launch / 7.00 post-deep**, accuracy broad 6/6 + long gate 256/256 logprob 0.0 vs valid R-137-era chain (R-144 confirmatory; 09:29 pre-window baseline was a busy-server outlier), deep 306,875-tok needles / 0 preemptions. Evidence `evidence/v41-p2-cache-k16/`. Next candidate: **K=32** needs another funding layer (+3.73 GiB/rank → ~−3 % drag; predicted cache win +? ; must stay ≥5 GiB post-deep) — untested.

### P2.8/P1 RESULT — 2026-12-20 (R-131…R-134; relaunch R-136) — boundary cap + arena squeeze: P2.8b promoted, d rejected on margin

**One variable per attempt; canonical launcher env overrides only; loopback :8096; dev-copy MODEL; 384-tok bench warmup discarded, windowed `/metrics` deltas; evidence `evidence/v41-p2-boundary/`.**

| Attempt | ONE variable | offload / loading GiB | KV @512K | c=1 tok/s (ITL) | c=12 tok/s (ITL) | margin pre → post-deep | Verdict |
|---|---|---|---|---|---|---|---|
| Baseline R-124/R-130 | — (P2 cap90 arena6) | 90.7 / 50.56 | 2,445,538 = 4.66× | 12.20 (77.8 ms) | 23.54 (497.7) [R-122 2-pass 24.38] | 10.20 → — (post-sweep 9.19) | proven |
| R-131 · P2.8a | arena 6→4 GiB | 90.7 / 50.56 | 1,630,343 = 3.11× | 12.21/12.22 (77.5) | 24.48/24.91 → **24.70** | 12.21 → — | neutral setup |
| R-132 · P2.8b | cap 90→**87.374** | **87.41** / **53.86** | 3.11× | **12.57/12.58/12.58 (75.5)** = +3.0 % | **25.21/24.71/24.93 → 24.95** | **8.51 → 6.04** | **WIN — PROMOTED** |
| R-133 · P2.8c | arena 4→3 GiB | 87.41 / 53.86 | 1,222,747 = 2.33× | 12.57/12.56 (75.5/75.6) | 24.95/24.69 → 24.82 | 9.51 → — | neutral |
| R-134 · P2.8d | cap 87.374→**84.012** | **84.05** / **57.22** | 2.33× | **12.99/13.00 (72.9)** = +6.6 % | **25.46/24.94 → 25.20** | 6.28 → **4.00** | throughput WIN, **margin GATE FAIL** |

- **Offloader boundary mechanism confirmed twice, exactly:** `UVAOffloader._maybe_offload_to_cpu` checks `cpu_offload_bytes >= max_bytes` BEFORE each whole parameter, so committed total = first prefix-sum ≥ cap. Per-rank layer = 3.36181640625 GiB (w1 2.109375 + w1s 0.1318359375 + w2 1.0546875 + w2s 0.06591796875). cap 87.374 → offload 87.4072265625 = 26 full layers (0–25), layer26 resident (loading +3.296 = its w1+w1s+w2; w2s already resident at cap 90); cap 84.012 → offload 84.04541015625 = 25 full layers (0–24), layers 25+26 resident. Logs show resident layers `is_uva=False can=False marker=None`. Per-layer rate confirmed ≈ **+3.0–3.5 % single** (~predicted 3.3 %).
- **The margin wall is the durable constraint:** deep-context workspace is a fixed **~2.3–2.5 GiB/card** tax; ≥5 GiB post-deep watch caps the ladder at one resident layer on arena 4 (b = 6.04 ✓). Arena 3 + two resident layers leaves 4.00 GiB ✗ even though it wins +6.6 % single; 4 transient `expandable_segments` OOM-retry warnings during profile_run rose 0→2→2→4 across a/b/c/d (all recovered — another reason not to run at 4 GiB margin).
- **Corrected prediction:** the pre-run estimate for d (post-deep ~5.5 GiB) was optimistic because it counted only ~1 GiB of deep cost; measured deep cost is ~2.3–2.5 GiB. **Use:** budget launch margin ≥7.6 GiB for any 5 GiB post-deep gate on this model.
- **Accuracy/deep checks:** `17×23→'391'` finish=stop every rung; tool_calls exact on b/restore; 306,875-tok deep probes (b/d) prefill 1.134/1.125 ms/tok linear, deep ITL 75.8/73.4 ms = short-ctx, both needles `ZR-1-5540-FOXTROT`/`WR-7-3328-LIMA` verbatim, 0 preemptions. EDAC 0 new, 0 new Xids, capture fresh, access log local-only.

### P2.7 RESULT — 2026-12-20 (R-137/R-138; validation R-139) — per-host-layer LFU expert cache K=4 + arena 3 GiB: PROMOTED

**One new lever vs canonical P2.8b (R-136):** per-host-layer persistent GPU LFU expert cache
(`P2_CACHE_SLOTS=4`, overlay `recipe/experiments/deep_gemm_moe_p27.py`) funded by arena 4→3 GiB
(proven neutral, R-133). Evidence `evidence/v41-p2-cache/`.

| Attempt | Config | offload / loading | KV @512K | c=1 tok/s (ITL) | c=12 tok/s (ITL) | margin pre → post-deep | Verdict |
|---|---|---|---|---|---|---|---|
| Canonical R-136 (P2.8b) | arena 4, no cache | 87.41 / 53.86 | 1,630,343 = 3.11× | 12.58 (75.5 ms) | 24.95 mean (~467–474) | 8.51 → 6.04 | baseline |
| R-133 arena-3 control | arena 3, no cache | 87.41 / 53.86 | 1,222,747 = 2.33× | 12.57 (75.5) | 24.82 | 9.51 → — | neutral setup |
| **R-137 · P2.7** | arena 3 + **cache K=4** | 87.41 / 53.86 | 1,222,746 = 2.33× | **14.66/14.85 → 14.76 (63.7)** = **+17.3 %** | **26.99/26.62 → 26.81 (433.0/442.5)** = **+7.5 %** | **8.98 → 6.14** | **WIN — PROMOTED** |
| R-139 validation | canonical defaults (same) | 87.41 / 53.86 | 1,222,746 = 2.33× | **14.89 (63.0)** = +18.4 % | **26.82 (438.9)** = +7.5 % | 8.98 → 8.83 post-bench | reproduces exactly |

- **Mechanism:** the P2 step's serial UVA copy (84.8 % of wall, R-125) is bypassed for cache hits.
  Each host layer owns a persistent GPU cache of K=4 experts (4 × 35.9 MiB = 0.91 GiB/rank across
  26 host layers). Graph-safe Triton kernels (no host sync): `_p2_cache_plan_kernel` (per-layer
  LFU over global expert frequency, empty-first eviction), `_p2_stage_copy_cache_kernel`
  (gathers hits from HBM cache, misses from UVA into shared staging), `_p2_cache_insert_kernel`
  (copies misses from staging into evicted cache slots). Same DeepGEMM arithmetic/staging layout;
  prefill rows>12 and 13 GPU-resident layers bypass. Exactly 26 per-rank cache state lines
  (layers=1→26, 52 total, no key churn).
- **Accuracy/deep:** broad gate **6/6 exact** (token_ids exact; max logprob 9.54e-7/5.05e-5 one-ULP),
  256-token deterministic **256/256 token_ids exact + max logprob diff 0.0**, deep 306,875-tok
  prefill 1.132 ms/tok, deep ITL 71.2 ms, both needles verbatim, 0 preemptions.
- **Margin/health:** KV 2.33× @512K (≥2× gate PASS; thinner full-ctx concurrency than pre-P2.7
  3.11× — 2 concurrent full-ctx requests still fit and KV admission self-throttles). 0 new
  CE/Xid, capture fresh, access local-only, 2 transient `expandable_segments` retries (same
  class/count as R-132/R-136). K=8 would add ~1.8 GiB → post-deep ~5.2 GiB (too thin under watch).
- **Lesson:** a small per-layer GPU cache funded by neutral arena margin beats kernel micro-tuning
  and layer residency on payoff: K=4 captured ~23 % c1 / ~14 % c12-short trace hit rates and
  converted to +17.3 % single / +7.5 % aggregate wall (hit weights gather from HBM at ~TB/s
  instead of UVA at ~23 GB/s). The cache state must be keyed per layer (data_ptr+shape+dtype) and
  all planning/eviction must be fixed-shape Triton kernels for CUDA-graph replay.

### P2.7 profile RESULT — 2026-12-21 (R-140/R-141) — fresh profile of promoted P2.7: copy still 79–84 % of wall, overlap collapsed to 0 %

**Method:** instrumentation-only loopback fork `recipe/serve-deepseek-v41-flash-p27prof.sh` (`:8198`, P2.7 canonical flags + `/profiles` + `--profiler-config` torch CPU+CUDA); captures `p2_profile_capture.py` / `_c12.py`; analyzer `recipe/experiments/p27_analyze_trace.py` (categorizes cache plan/stage-copy/insert); `--exclude 1`; evidence `evidence/v41-p27-profile/`. Window R-140, canonical restore R-141.

| Component (mean ms/step) | c=1 (wall **59.589 ms**) | c=12 trace (wall **142.035 ms**) |
|---|---:|---:|
| **p2_stage_copy (`_p2_stage_copy_cache_kernel`, 104 = 26 layers × 4)** | **47.279 (79.3 %)** | **119.583 (84.2 %)** |
| fi_gemm | 4.286 (7.2 %) | 3.870 (2.7 %) |
| other_elems_index | 3.112 (5.2 %) | 5.246 (3.7 %) |
| moe_gemm | 3.008 (5.0 %) | 7.989 (5.6 %) |
| nccl AR / AG | 1.071 / 0.028 | 2.717 / 0.099 |
| mHC / sparse_mla | 0.829 / 0.619 | 1.259 / 0.809 |
| gather_embed_logits | 0.370 | 0.445 |
| **p2_cache_plan / insert / dedup** | 0.309 / 0.305 / 0.252 (1.5 % total) | 0.459 / 0.317 / 0.263 |
| busy / idle / kernel-sum / overlap | 59.23 / 0.36 / 61.57 / **1.04×** | 141.09 / 0.94 / 143.18 / **1.015×** |
| copy active / **solo** / **overlap** | 79.1 % / **78.8 %** / **0.28 %** | 83.8 % / **83.8 %** / **0.0 %** |

- **K=4 cache works** (copy 65.75→47.28 ms c=1 = −28.1 %; c=12 142.5→119.6 = −16.1 %; trace wall 164.5→142.0 = −13.7 % on the same homogeneous prompts; c=1 client ITL median 62.0 ms ≈ promoted P2.7) but implied hit rate only **~20–25 %** of unique-expert bytes — motivates P2.7b.
- **Overlap is zero and dependency-bound:** per-layer timeline is serial `copy_i → cache_insert_i → FC1_i → act → FC2_i → reduce_i → dense/attn_{i+1} → gate_{i+1} → copy_{i+1}`; between copy chains ~290–440 µs of dependency-locked compute. Shared experts launch on an aux stream before the gate but finish during dedup/plan (~11 µs/layer). Only splitting w1/w2 copy could hide FC1+act (~43 µs/layer ≈ 1.1 ms c=1 ≈ 1.9 %). **P2.6 structurally ≤~2–3 %, not the earlier 10–15 % guess.**
- **P3/P4 negligible:** P3 0.7 %/0.4 %, P4 2.4 %/1.5 %, fi_gemm 7.2 %/2.7 %; all-copy floor ~47 ms at K=4.

### P2.7b RESULT — 2026-12-21 (R-142/R-143; R-144 confirmatory; validation R-145) — funded K=16 cache: PROMOTED

**Ladder (one variable per attempt, dev-copy, loopback :8199 `serve-deepseek-v41-flash-p27b.sh`, 2-pass warmup-discarded bench, windowed `/metrics`; evidence `evidence/v41-p2-cache-k16/`):**

| Attempt | Config (ONE variable) | offload / loading GiB | cache lines | c=1 tok/s (ITL) | c=12 tok/s (ITL) | margin launch → post-deep | Verdict |
|---|---|---|---:|---|---|---|---|
| Canonical R-139 (P2.7) | cap 87.374 (26 host layers), K=4 | 87.41 / 53.86 | 26×K4 35.9 MiB (52) | 14.89 (63.0) | 26.82 (438.9) | 8.98 → 6.14 | baseline |
| R-142 · A funding control | cap 87.374→**90.735** (27 layers 0–26) | **90.77 / 50.5** | 27×K4 35.9 MiB (54) | 14.37 (65.4) **−2.7 %** | 25.97 (452.0) **−3.1 %** | 12.44 → 12.31 post-bench | funding setup (expected drag) |
| **R-143 · B K=16** | `P2_CACHE_SLOTS` 4→**16** on cap 90.735 | **90.77 / 50.5** | **27×K16 143.4 MiB (54) = 3.78 GiB/rank** | **18.61 (49.45) +25.0 % vs R-139 / +29.5 % vs A** | **31.79 (368.7) +18.5 % / +22.4 %** | **9.40 → 7.00 post-deep** | **WIN — PROMOTED** |

- **Mechanism:** same P2.7 Triton plan/stage/insert kernels with K=16 per host layer (power-of-two); cache state 143.4 MiB/layer × 27 = 3.78 GiB/rank (+2.87 GiB vs K=4 over 26 layers), funded by offloading layer26 too (cap 90.735 = first prefix-sum ≥ cap → 27×3.36181640625 = 90.769 GiB; loading 53.86→50.50 GiB). Net margin +0.49 GiB vs old canonical. KV readback unchanged 1,222,746 = 2.33× @512K; graphs 7/5/6; 0 preemptions; 0 new CE/Xid.
- **Attribution:** cap held constant between A and B; pure cache effect = +29.5 % c=1 / +22.4 % c=12; funding rung cost is already inside the vs-canonical numbers.
- **Accuracy/deep:** smokes exact; broad gate 6/6 (max logprob 5.05e-5 one-ULP); long gate vs valid R-137-era chain **256/256 token_ids exact, max logprob diff 0.0** (R-144 confirmatory; the pre-window 09:29 baseline was captured on a busy server and flipped a near-tie at token 29 — canonical K=4 and fork K=16 both match the historical chain; process lesson: verify `num_requests_running=0` before capturing a temp-0 reference). Deep probe 306,875 tok prefill 1.142 ms/tok, deep ITL 72.2 ms, both needles verbatim, post-deep margin 7.00 GiB.
- **Validation (R-145):** canonical relaunched on the promoted launcher defaults with `MODEL=` only — readbacks byte-identical to R-143 (offload 90.77, loading 50.5 GiB, KV 2.33×, 54 K=16 cache lines), broad gate 6/6, long gate 256/256 diff 0.0, bench c=1 18.12 / repeat 18.91 (mean 18.52; wider ±2.2 % single-pass spread than K=4 — run 2–3 passes for single-stream comparisons), c=12 31.65/366.7 ms, margin 9.40 launch / 8.35 post-bench.
- **Rollback:** canonical P2.7 K=4 = `P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374` (margin 8.98/6.14, 14.76/63.7, 26.81/438.9); P2.8b = `P2_CACHE_SLOTS=0 CPU_OFFLOAD_GB=87.374 KV_CACHE_MEMORY_BYTES=4294967296 P2_PATCH_FILE=recipe/experiments/deep_gemm_moe_p2.py`. K=32 would need +3.73 GiB/rank and another funding layer (~−3 % drag) — untested/unfunded; keep post-deep ≥5 GiB.

### P3 — Engram/logits all-gathers and replicated work (profile-driven)

TP2 Engram uses normal NCCL/P2P TP all-gather on SM120 because `supports_column_gathers`
requires SM80/SM90 + custom all-reduce. Per token:

- Engram layer 1 & 14 each gather hash-head embeddings (`24×256` BF16 total; 12 heads/rank) and
  `wkv` output (`25600` columns; 12800/rank).
- `lm_head` vocab-parallel logits are gathered across TP every decode step (129280 vocab;
  64640/rank) before sampling.

Candidate experiments, in order:

1. Profile whether these collectives matter (P0). If small, stop here.
2. **Replicate Engram `wkv`** on each rank (remove its output all-gather): weights are
   `[25600, 6144]` FP8; full-vs-half extra is ~75 MiB/layer → ~150 MiB/rank for both layers
   (≈0.15 GiB; verify quant scales). Test with a new experimental launcher/patch, measure
   c1/c12 and GPU margin; this removes one collective per Engram layer at tiny VRAM cost.
3. **Engram/logits gather kernel:** investigate porting an SM120-friendly side-by-side P2P
   all-gather (the SM80/90 `columns.py` Lamport kernel is gated off and custom all-reduce is
   disabled on sm120) or otherwise overlap/fuse the hash-head + `wkv` gathers with the
   prefetch/aux streams. Treat as optional kernel work only if P0 shows meaningful time.
4. Leave indexer/compressor TP-sharding and KV-cache sharding (DCP) for later: indexer
   `ReplicatedLinear` heads 32→16 would need cross-rank top-k score combine/agreement each
   indexer layer; KV is replicated for MLA sparse attention and DCP constraints are untested.
   Do a read-only source audit before investing.

### P4 — Attention/kernel leftovers (defer unless profiling says hot)

- TP2 has no head padding (`n_local_heads=32` = supported); no padding kernel work needed.
- `_can_fuse_wo_a` is SM100-only; SM120 uses split inverse-RoPE/FP8-quant + `fp8_einsum` +
  `wo_b`. If P0 shows attention projection time is significant, consider porting/approximating
  the fused WO-A/RopeQuant epilogue for SM120 (our patch, official weights) — medium/high effort.
- Reflected FlashInfer SM120 dispatch envelope accepts heads 1..128 with dedicated
  specializations at 8/16/32/64/128; TP2 at 32 hits a dedicated path. This is a TP3 probe topic,
  not a TP2 speed lever.

---

## 3. Explicit non-goals / dead ends (do not re-run without new evidence)

- Padding/vocab/Engram/group padding for TP2: none of the TP3 padding shapes exist at TP2.
- Worker NUMA `numactl --preferred-many` (E1/R-106): negative/neutral; ghost pages ignore
  process mempolicy; worker NUMA retired.
- CUDA graphs off/on (R-089): perf-neutral; keep graphs ON as verified config.
- DSpark spec decode (R-091): rejected 0.51× in this stall-bound regime; ngram/lookup retired
  by knee arithmetic (R-100).
- PP2-vs-TP2: retired by P-I + identical streaming bytes (PROJECT-TODOS A8).
- KV-footprint FP4 shrink on sm120: kernel-gated; upstream issue vllm#75012.
- Cap ladder at declaration-order placement: exhausted (R-098); under experts-only placement
  re-walk only via boundary-aware P1 with watch rule.
- `--dummy` for DSV4.1: forbidden (R-045/R-046 host OOM).
- Third-party images/quants/draft models: P12-blocked; study/port only.

## 4. Next-session checklist

- [ ] Confirm canonical `:8094` proven server healthy; snapshot status.
- [x] P0: run a profiled decode step on canonical config (dev-copy window), append `RUN-LOG`
      entry with component breakdown; choose P1/P2/P3 focus from data — **R-111/R-113: host-MoE
      chain 94.18 ms (91 % wall) is the critical path; P2 main budget, P1 cheap support, P3/P4 defer.**
- [x] **P2 DONE + PROMOTED (R-122/R-124):** unique-expert dedup + vectorized UVA→GPU staging overlay;
      c=1 12.20 tok/s (+31.9 %), c=12 23.54 tok/s (+36.6 %), broad accuracy 6/6 exact; canonical :8094
      serving P2.
- [x] **P2.5 DONE (R-125/R-126):** promoted-P2 profile — copy chain 65.75 ms = 84.8 % wall c=1
      (solo 68.7 %), dedup 0.263 ms, moe_gemm 3.0 ms, fi_gemm 7.4 ms, overlap 1.22×; c=12 trace
      164.5 ms copy 142.5 ms (86.6 %, U≈15/layer — step scales with union); canonical restored.
- [x] **P2.3 DONE (R-127/R-128):** routing-union probe — c12 U_mean 20.22 (steady 23.55, max 41),
      c1 U=6.00 exactly; skew top10 %=87.7 %, distinct 80.3/384; c12 stability Jaccard 0.404 /
      prev-union contains 55.5 %; hot-set coverage H=32 55.1 % @7.56 GiB (margin-blocked), H=8
      23.4 % @1.89 GiB, c1→c12 transfer −9 pts; U law confirmed; static P2.7 margin-blocked,
      dynamic delta-cache is the live idea. Remaining ladder: P2.8/P1 boundary cap + arena
      squeeze FIRST → P2.7 dynamic delta-cache (needs P2.8/P1 VRAM funding) → P2.6 overlap/prefetch
      (parked, bounded) → P3/P4 re-ranked.
- [x] **P2.4 DONE 2026-12-19 (R-129/R-130): copy-engine/Triton screen clean NEGATIVE/NULL** —
      all 23 variants 25.4–25.6 GB/s = 91 % of 28.0 bulk ceiling; fused/persistent ≤−0.29 %;
      `flat_i64 block=4096` already optimal; no fork; canonical restored unchanged.
- [x] **P2.8/P1 DONE 2026-12-20 (R-131…R-134; relaunch R-136):** arena 6→4 GiB neutral (3.11× @512K); cap **87.374** → offload 87.41 = 26 full layers / layer26 resident, c=1 12.58/75.5 ms (+3.0 %), c=12 24.95 mean, margin 8.51 pre / 6.04 post-deep → **PROMOTED**; arena 4→3 neutral (2.33×); cap **84.012** → two resident layers c=1 13.00/72.9 ms (+6.6 %) but post-deep 4.00 GiB < 5 watch → **rejected**.
- [x] **P2.7 DONE + PROMOTED 2026-12-20 (R-137/R-138; validation R-139; evidence `evidence/v41-p2-cache/`):** per-host-layer persistent GPU LFU expert cache K=4 (0.91 GiB/rank) + arena 3 GiB; c=1 **14.76 tok/s / 63.7 ms (+17.3 %)**, c=12 **26.81 (+7.5 %)**, accuracy bit-exact (broad 6/6, 256-tok 256/256 logprob 0.0, deep needles), margin **8.98/6.14 GiB**, KV 2.33× @512K; canonical `:8094` relaunched on defaults (R-139: 14.89/63.0, 26.82/438.9, all readbacks exact). Remaining ladder: **P2.6 parked → P3/P4 re-rank after profile**.
- [x] P3/P4 re-ranked from P2.5 profile: still negligible at c=1 (NCCL AR 1.25, allgather 0.028, mHC 0.82, sparse MLA 0.62, gather 0.36 ms) — do not pursue while copy is 84.8 % of wall (now lower after cache hits).
- [x] **P2.7 fresh profile DONE 2026-12-21 (R-140/R-141; evidence `evidence/v41-p27-profile/`):** copy 47.28 ms = 79.3 % c=1 wall / 119.58 = 84.2 % c=12; overlap 0.3 %/0.0 % (dependency-locked); K=4 hit ~20–25 %; P2.6 structurally ≤~2–3 %, P3/P4 ≤2.5 % combined; canonical restored.
- [x] **P2.7b DONE + PROMOTED 2026-12-21 (R-142/R-143; R-144; validation R-145; evidence `evidence/v41-p2-cache-k16/`):** cap 90.735 funding control −2.7 % / −3.1 %; K=16 on top → c=1 **18.61 tok/s / 49.45 ms (+25.0 %)**, c=12 **31.79 / 368.7 ms (+18.5 %)**, margin **9.40/7.00 GiB**, accuracy bit-exact vs valid reference chain, deep needles exact. Canonical defaults updated (cap 90.735, P2_CACHE_SLOTS=16).
- [x] Promote only measured wins to canonical launcher defaults; update recipe §0/§6,
      catalog, KNOWLEDGE, PROJECT-TODOS, RUN-LOG; restore `:8094` after every experiment window.
      **P2.7b promotion done + validation R-145.**

## 5. Next-session resume — P2 (the biggest lever)

**Checkpoint 2026-12-21 (after P2.7b R-142/R-143; R-144; validation R-145): P0 → P2 → P2.5/P2.3/P2.4 →
P2.8/P1 → P2.7 → P2.7-profile/P2.7b all COMPLETE; P2.7b PROMOTED and live on :8094.** Canonical config
(`P2_EXPERT_STAGING=1`, `P2_CACHE_SLOTS=16`, overlay `deep_gemm_moe_p27.py`, arena 3 GiB, cap
90.735 → 27 full host layers 0–26 / loading 50.50 GiB, K=16 cache 3.78 GiB/rank): c=1 **18.61 tok/s /
49.45 ms**, c=12 **31.79 tok/s / 368.7 ms**, margin **9.40 launch / 7.00 post-deep**, KV 1,222,746 =
2.33× @512K, accuracy bit-exact. Rollback to P2.7 K=4: `P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374`
(14.76/63.7, 26.81/438.9, margin 8.98/6.14); to P2.8b: `P2_CACHE_SLOTS=0` + 4 GiB + p2 overlay.
Remaining candidates: **K=32** (needs another funding layer, +3.73 GiB/rank, ~−3 % drag; test only
with margin watch), P2.6 tiny (~≤2–3 %, dependency-bound), P3/P4 ≤2.5 %.
Order on resume:

1. Read `KNOWLEDGE.md` §3 DeepSeek-V4.1-Flash P0 bullet + §4 P-P, `RUN-LOG.md` R-113, recipe §0/§6.
   Verify canonical `:8094` health (`bash recipe/serve-deepseek-v41-flash.sh --status`).
2. **Safety:** `:8094` may be powering the parent session — use the `dsv41-throughput-tester`
   subagent for any takedown/fork/restore, never stop `:8094` from the parent; use a loopback-only
   forked launcher (pattern: `recipe/serve-deepseek-v41-flash-p0.sh`, port 8194), leave the
   canonical launcher/defaults untouched, restore canonical before returning, and snapshot with
   `recipe/run-log.sh` before teardown.
3. **P2.1 microbenchmark the transfer path (no model changes):** measure effective bandwidth for
   (a) one large contiguous pinned H2D, (b) the same bytes split into the per-layer expert tensor
   shapes/sizes vLLM loads (`gate_up 2304×5120` + `down 5120×1152`, FP4 block-32 scales), (c) copies
   interleaved with kernel launches; compare against the ~13.7–14.5 GiB/s UVA decode rate and
   27.5 GB/s bulk pinned ceiling (R-103). This separates DMA-size/scheduling overhead from
   hardware/link limits before touching model code.
4. **Routing-skew probe:** inspect how expert indices are selected per layer (routed 6-of-384;
   hash layers vs router layers) and measure per-layer active-expert frequency/reuse at c=1 and
   c=12 over representative batches — informs hot-expert cache vs uniform packing. Prefer read-only
   source + a capture/probe over model changes; one variable per attempt (P2).
5. **Choose prototype from data:** (i) packed host-side expert layout (official weights, P12-clean,
   identical semantics; validate logits/output equivalence) and/or (ii) expert-aware async prefetch
   on a side stream (hash-MoE layers can look ahead from token IDs; router layers only after gate).
   Target **≥10 % single-stream** with no c=12 regression; measure c=1/c=12 windowed ITL, readbacks,
   GPU margins (post-deep ≥5 GiB), CE/telemetry, access-log audit; record every attempt in
   `RUN-LOG.md`. If it misses the 10 % bar, keep it as negative evidence.
6. **P1 fallback only:** if P2 implementation is blocked or needs VRAM margin, run the cheap P1
   step (arena 4→3 GiB + whole-layer boundary cap; ~+3.3 % per host layer moved at ~3.36 GiB/rank).

*Steps 1–5 above are DONE (R-114…R-124; see §2.1 for the result table, promoted mechanism,
rollback knob, ladder ledger and remaining P2.3–P2.7 open items). Do not re-run the negative
staging variants (stride/flat-without-dedup) without a new hypothesis.*
