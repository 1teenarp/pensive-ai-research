# DeepSeek-V4.1-Flash TP2 optimization plan — next ladders on the 2-card box

Date: 2026-12-18
Status: **P0 COMPLETE (R-111/R-113) → P2 COMPLETE + PROMOTED 2026-12-18 (R-122/R-124): Triton unique-expert dedup + vectorized UVA→GPU staging overlay — c=1 12.20 tok/s / 77.8 ms (+31.9 %), c=12 23.54 tok/s / 497.7 ms (+36.6 %), broad accuracy 6/6 exact (one 7.15e-7 logprob ULP at 3923-tok depth); canonical :8094 serving promoted P2.** Remaining P2 ladder (routing-union sensitivity, copy-engine tuning, promoted-P2 profile, hot-set cache) + P1/P3/P4 next-floor follow-ups documented in §2.1/§5. Mainline stays on proven TP2
`recipe/serve-deepseek-v41-flash.sh` (port `:8094`): `TP2`, `MAX_MODEL_LEN=524288`,
`CPU_OFFLOAD_GB=90` + `CPU_OFFLOAD_PARAMS=experts`, `KV_CACHE_MEMORY_BYTES=6 GiB`,
`MAX_NUM_SEQS=12`, graphs/parsers + **P2 expert-staging overlay (`P2_EXPERT_STAGING=1`, R-122/R-124)**;
measured **12.20 tok/s single (ITL 77.8 ms), 23.54 tok/s aggregate @ c=12, prefill ~1.15 ms/tok
linear to 438K+** (baseline pre-P2: 9.25 / 17.23, R-105/R-102; promoted P2 R-124; rollback `P2_EXPERT_STAGING=0`).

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
| **P1** *(parked fallback)* | **Offload tensor-boundary cap + KV arena squeeze** | low-medium | Free VRAM/margin without tensor-granularity waste: arena 6→4→**3 GiB** (maybe 2 only if readback≥1×) + cap cuts chosen at cumulative tensor boundaries (not arbitrary 90→88); expected a few % (not 10%) | 512K KV readback ≥1× (prefer ≥2×), post-deep margin ≥5 GiB, c1/c12 no regression |
| **P2 ✅ PROMOTED** | **Host→GPU expert stream: unique-expert dedup + vectorized UVA→GPU staging (overlay)** | done (R-114…R-124; §2.1) | **c=1 9.25→12.20 tok/s (+31.9 %); c=12 17.23→23.54 tok/s (+36.6 %); accuracy 6/6 exact; margin 10.20 GiB launch / 9.19 GiB post-sweep** | **MET — promoted to canonical launcher defaults, canonical :8094 serving P2 (R-124)** |
| **P3** | **Engram/logits collectives + replicated work** | low-medium | SM120 falls back from SM80/90 Lamport side-by-side all-gather; 2 Engram layers do hash-head + `wkv` gathers; logits gathered every step. Replicate `wkv` (~150 MiB/rank) to drop one gather/layer, test over-gather/faster P2P gather/overlap; defer heavy indexer/compressor sharding | profile shows collective share worth attacking; correctness + c1/c12 measurement |
| **P4** | **Attention/kernel leftovers** | medium-high | Port/mimic SM100 fused WO-A/RopeQuant for SM120 or optimize indexer/compressor; only if P0 shows attention/indexer is a real fraction of ITL | profile evidence; avoid kernel work for <5% potential |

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

**Ladder ledger + remaining candidates (anything not yet tried is written down here):**

- **DONE (negative, recorded):** R-114 microbench (UVA zero-copy kernel read 24.5–24.8 GB/s contiguous / 22.9 slices; bulk pinned H2D 28.0 GB/s; DeepGEMM UVA stream 13.7–14.5 GiB/s is access-pattern/dispatch-bound, not DMA-size/launch-interleave) · R-116/R-118 bare-container DeepGEMM JIT selftest blocked (`cuLaunchKernelEx` 719 + Xid 43; allocator-env and serve-flag hypotheses falsified; fork serve containers launch fine; upstream filing still open) · R-118 stride staging (accuracy exact, throughput negative) · R-120 flat_i64 without dedup (c=1 win, c=12 duplicate-bytes regression) · R-122/R-124 win (promoted).

**NEXT PLANNED — prioritized order (2026-12-19; written down so the ladder is explicit):**

1. **P2.5 — Profile the promoted P2 step (FIRST, diagnostic; open).** Re-run the P0 torch-profiler method on a loopback fork of the promoted config (warmups discarded, first step excluded) to find the new critical chain of the 77.8 ms c=1 / 497.7 ms c=12 step: how much is the 4 copy kernels + dedup (~60 ms naive copy estimate at c=1), local HBM GEMMs, 13 resident layers, or dense/shared flashinfer work previously hidden behind the 94 ms host chain. **Use:** decide whether P2.4 copy tuning, P2.6 overlap, P1, or P3/P4 gets the next budget; report per-category self-time + stream overlap as in R-111/R-113.
2. **P2.3 — Routing-skew / union-size probe (open).** Launch a fork with `--enable-return-routed-experts` and replay c=1/c=12 + diverse workload prompts; parse `routed_experts` base64 `.npy` (shape `(num_tokens-1, 40, 6)`, uint8/16/int32) to measure per-layer unique union U, frequency skew, hot-set overlap across steps. **Use:** quote the win-vs-U curve (copybench: U=48 → 17.6 ms/layer, U=62 → 22.7 ms/layer; even uniform U=62 predicts a win) and decide whether an adaptive fallback threshold or hot-expert cache is worth it.
3. **P2.4 — Copy-engine / Triton kernel micro-optimization (open).** `slice_copy` DMA reference is 27.69 vs Triton copy 25.6 GB/s (~8 % copy headroom); try cache modifiers (`.cg`), 128-bit/vector widths, TMA/`cp.async.bulk` copy, `num_warps`/block tuning, fused multi-tensor copy (cut 4 launches/layer), or a graph-safe DMA path. **Expected:** copy ~60 ms of 77.8 ms c=1 => +8 % copy ≈ +4 % end-to-end; similar relative taste at c=12. No accuracy risk (byte copies unchanged).
4. **P2.6 — Side-stream overlap / prefetch (open).** Shared experts already overlap on an aux stream before the gate; after P2.5, explore overlapping per-layer copy with shared-expert/dense work more explicitly or splitting copy streams/dependency; cross-layer expert prefetch remains blocked until a layer's router fires. Only pursue if P2.5 shows idle overlap headroom.
5. **P2.7 — Hot-expert persistent GPU cache (open; requires P2.3 proof first).** Use the ~9 GiB free VRAM margin to pin frequently reused experts (per layer, ~8.96 MiB each) across steps and copy only cold unique experts. Requires routing-stability proof (P2.3), graph-safe cache bookkeeping/eviction, and full accuracy re-validation; skip if routing is near-uniform. Potentially large if a stable hot set exists.
6. **P2.8 / P1 — Boundary cap + arena squeeze (parked support; open fallback).** Arena 6→4→3 GiB + whole-layer boundary cap at cumulative tensor boundaries (~+3.3 % per host layer moved at ~3.36 GiB/rank/layer pre-P2; lower incremental value now that UVA streaming is no longer the whole cost). Keep post-deep margin ≥5 GiB; with P2 launch margin 10.20 GiB this buys at most ~1–2 layers. Use as margin support for P2.7 or fallback if P2.3–P2.6 stall.
7. **P3/P4 — Re-rank after P2.5 (deferred; open only if profile says visible).** Pre-P2 P3 (Engram/logits collectives ~0.4 ms, NCCL all-gather 0.026 ms) and P4 (sparse MLA 0.61 ms, mHC 0.78 ms; dense flashinfer GEMMs 40.73 ms hidden behind host MoE) were ≤1.5 ms combined at c=1. After P2.5, if dense/shared GEMMs or attention are the new critical chain, prioritize specific dense/collective work (e.g., replicated Engram `wkv`, SM120 attention leftovers) from the fresh profile rather than pre-P2 assumptions.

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
      serving P2. Remaining ladder: §2.1 NEXT PLANNED 1–7 (P2.5 promoted-P2 profile → P2.3
      routing skew → P2.4 copy-engine tuning → P2.6 overlap/prefetch → P2.7 hot-expert cache →
      P2.8/P1 boundary/arena → P3/P4 re-ranked from the new profile).
- [ ] P1 (parked fallback/support): arena 4→3 GiB → measure readback/margin; boundary-aware cap.
- [ ] P3/P4: re-rank after profiling the promoted P2 step (P2.5).
- [ ] Promote only measured wins to canonical launcher defaults; update recipe §0/§6,
      catalog, KNOWLEDGE, PROJECT-TODOS, RUN-LOG; restore `:8094` after every experiment window.

## 5. Next-session resume — P2 (the biggest lever)

**Checkpoint 2026-12-18 (late): P0 complete → P2 complete AND PROMOTED (R-114…R-124; §2.1).**
The canonical :8094 is serving the promoted P2 config (`P2_EXPERT_STAGING=1`, Triton dedup +
vectorized staging) at c=1 12.20 tok/s / 77.8 ms and c=12 23.54 tok/s / 497.7 ms, broad accuracy
6/6 exact. The pre-P2 P0 breakdown is historical; next session resumes with the remaining P2
ladder in §2.1 "NEXT PLANNED" order: P2.5 promoted-P2 profile first → P2.3 routing skew → P2.4
copy-engine tuning → P2.6 overlap/prefetch → P2.7 hot-expert cache → P2.8/P1 boundary/arena →
P3/P4 re-ranked from the new profile.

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
