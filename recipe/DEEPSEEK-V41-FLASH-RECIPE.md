# DeepSeek-V4.1-Flash on "pensive" — recipe

Date: 2026-10-12 (intake); updated 2026-12-21; **reopened + Stage-2 PROVEN 2026-12-15**; **ctx
ladder 65K→256K→512K PROVEN 2026-12-17 (R-104/R-105)**; **TP2 P0 decode profile COMPLETE
2026-12-18 (R-111/R-113)**; **P2 UVA expert-stream staging PROVEN + PROMOTED 2026-12-18
(R-122/R-124)**; **P2.5 promoted-P2 profile COMPLETE 2026-12-19 (R-125/R-126)**; **P2.3 routing
probe COMPLETE (R-127/R-128)**; **P2.4 copy-engine/Triton screen NEGATIVE/NULL (R-129/R-130)**;
**P2.8/P1 boundary cap + arena squeeze COMPLETE 2026-12-20 (R-131…R-134; R-136) — P2.8b
PROMOTED**; **P2.7 dynamic LFU expert cache COMPLETE + PROMOTED 2026-12-20 (R-137/R-138;
validation R-139): K=4 0.91 GiB/rank + arena 3 GiB → c=1 14.76 tok/s / 63.7 ms (+17.3 %), c=12
26.81 (+7.5 %), margin 8.98/6.14**; **P2.7 fresh profile COMPLETE 2026-12-21 (R-140/R-141):
copy 47.28 ms = 79.3 % c=1 wall / 119.58 = 84.2 % c=12, overlap 0.3 %/0.0 %, K=4 hit ~20–25 %
→ P2.6 dependency-bound ≤~2–3 %, P3/P4 ≤2.5 %**; **P2.7b funded cache geometry COMPLETE +
PROMOTED 2026-12-21 (R-142/R-143; R-144 confirmatory; validation R-145): cap 90.735 (27 host
layers 0–26; funding control −2.7 %) + K=16 cache (3.78 GiB/rank) → c=1 18.61 tok/s / 49.45 ms
(+25.0 % vs R-139), c=12 31.79 / 368.7 ms (+18.5 %), margin 9.40 launch / 7.00 post-deep,
accuracy bit-exact**. Status: **FP8 path open, proven, optimized, long-context-proven, and
P2.7b-promoted** — serving `:8094` via `recipe/serve-deepseek-v41-flash.sh` +
`vllm/vllm-openai:nightly`, `MAX_MODEL_LEN=524288` (promoted default). Verified config: TP2,
**cap 90.735** (27 full host layers 0–26 = 90.77 GiB/wkr offloaded, loading 50.50 GiB) +
`--cpu-offload-params experts` + **3 GiB KV arena** + seqs 12 + graphs + parsers + **P2
expert-staging overlay with P2.7b LFU cache (`P2_EXPERT_STAGING=1`, `P2_CACHE_SLOTS=16`, §6)**
— **18.61 tok/s single-stream (ITL 49.45 ms; +25.0 % over P2.7 K=4 14.89/63.0; pre-P2 9.25/103.8),
31.79 tok/s aggregate @ c=12 (+18.5 % over 26.82/438.9), prefill ~1.15 ms/tok LINEAR to ≥438K
depth, deep-context ITL = short-context ITL; margin 9.40 GiB launch / 7.00 post-deep; KV
1,222,746 tok = 2.33× @512K**. The R-044 closure (751 GiB RAM wall) is retired: on 1003 GiB the
construction ramp **plateaus at 786 GiB Shmem**. New hard constraint found (R-085): **DeepGEMM's
sm_120 kernels require CUDA ≥ 13** — the cu129 image family is structurally dead for this model
on this GPU. NVFP4 path remains closed as of R-048, never retried — its RAM-bound closure is now
also retirable (reopen candidate, untested).
Launcher (FP8, active): `recipe/serve-deepseek-v41-flash.sh` (port 8094) — `--check` → `--serve` →
`--wait`/`--status` (**never `--dummy`** — R-045/R-046: the dummy tool OOMs the host).
Image: `vllm/vllm-openai:nightly` (0.34.1rc1.dev353, nvcc 13.2 — CUDA ≥ 13 REQUIRED). The
tcfix-derived image (R-043) is retained for history; it cannot serve this model on sm_120.

**Next optimization work (2026-12-21):** see **§6 "NEXT — TP2 optimization ladders"** and
`recipe/DEEPSEEK-V41-TP2-OPTIMIZATION-PLAN.md` §2.1 — **P0 (R-111/R-113)**; **P2 (R-114…R-124)**;
**P2.5/P2.3/P2.4**; **P2.8/P1 (R-131…R-136)**; **P2.7 (R-137…R-139)**; **P2.7 fresh profile
(R-140/R-141)**; **P2.7b funded K=16 (R-142/R-143; R-144; R-145)** all COMPLETE, latest PROMOTED.
Remaining: **P2.6 overlap closed by dependency analysis** (realistic ≤~2–3 %), **P3/P4 ≤2.5 %**,
**K=32 needs another funding layer (+3.73 GiB/rank, ~−3 % drag)** — next candidate if pursued.
Mainline remains TP2; the TP3 plan/iterator config live only on branch `dsv41-padded-tp3`.

## 0. Where this stands (read before running anything)

- **2026-12-21 (R-142/R-143; R-144 confirmatory; validation R-145): P2.7b FUNDED CACHE GEOMETRY
  COMPLETE — PROMOTED to canonical defaults; canonical :8094 serving it.** Evidence
  `evidence/v41-p2-cache-k16/`. Preceded by the fresh P2.7 profile (R-140/R-141; evidence
  `evidence/v41-p27-profile/`): c=1 wall **59.59 ms**, `p2_stage_copy` **47.28 ms = 79.3 %**
  (c=12 119.58 = 84.2 %), copy+compute overlap **0.3 %/0.0 %** (non-copy dependency-locked;
  P2.6 realistic ≤~2–3 %), K=4 implied hit ~20–25 %. **Two-attempt ladder (one variable each):**
  A funding control R-142 cap 87.374→**90.735** → 27 full host layers 0–26 = **90.77 GiB/wkr**
  offloaded, loading **50.5 GiB**, frees layer26's 3.3618 GiB/rank, costs −2.7 % c=1 / −3.1 %
  c=12 (14.37/65.4; 25.97/452.0; margin 12.44/12.31). B R-143 `P2_CACHE_SLOTS=4→16` on that cap:
  27 × 16 × 8.96 MiB = **3.78 GiB/rank**, exactly 27 per-rank cache-state lines K=16 143.4 MiB/layer
  (54 total), KV **1,222,746 = 2.33× @512K** unchanged → c=1 **18.61/18.61 tok/s (mean 18.61) /
  ITL 49.45 ms** (+25.0 % vs R-139 14.89/63.0; +29.5 % vs control), c=12 **31.95/31.62 (mean
  31.79) / ITL 368.7 ms** (+18.5 % vs R-139 26.82/438.9; +22.4 % vs control), margin **9.40 launch
  / 7.00 post-deep** (≥5 watch PASS), graphs 7/5/6, 0 preemptions, 0 new CE/Xid. Accuracy: smokes
  exact; broad gate **6/6** (max logprob 5.05e-5 one-ULP); long gate **256/256 token_ids exact +
  logprob 0.0 vs the valid R-137-era reference chain** (R-144 confirmatory: the pre-window 09:29
  baseline was a busy-server outlier — canonical K=4 and fork K=16 both match the historical
  chain; verify `num_requests_running=0` before temp-0 reference captures); deep 306,875-tok
  prefill 1.142 ms/tok, deep ITL 72.2 ms, both needles verbatim. R-145 promotion validation on
canonical defaults reproduced all readbacks byte-identically (broad 6/6, long gate 256/256
diff 0.0; bench c=1 18.12/18.91 mean 18.52 / ITL ~49.8, c=12 31.65/366.7; c=1 spread ±2.2 %
wider than K=4 — use 2–3 passes for single-stream comparisons). Rollback to P2.7 K=4:
  `P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374` (margin 8.98/6.14, 14.76/63.7, 26.81/438.9); to P2.8b:
  `P2_CACHE_SLOTS=0` + 4 GiB arena + `deep_gemm_moe_p2.py`. K=32 needs +3.73 GiB/rank + another
  funding layer — untested/unfunded.

- **2026-12-20 (R-137/R-138; promotion validation R-139): P2.7 DYNAMIC LFU EXPERT CACHE COMPLETE —
  PROMOTED to canonical defaults; canonical :8094 serving it.** Evidence `evidence/v41-p2-cache/`.
  Overlay `recipe/experiments/deep_gemm_moe_p27.py` (per-host-layer persistent GPU LFU cache,
  `P2_CACHE_SLOTS=4` = 0.91 GiB/rank across 26 host layers; cache hits gathered from HBM into the
  shared staging buffer instead of UVA; graph-safe Triton plan/copy kernels, no host sync).
  Funded by the proven-neutral arena 4→3 GiB (R-133; KV **1,222,746 tok = 2.33× @512K** ≥2× gate):
  launch margin **8.98 GiB → 6.14 GiB post-deep** (≥5 watch). Measured (2-pass warmup-discarded,
  R-137): c=1 **14.66/14.85 tok/s (mean 14.76) / ITL 64.1/63.3 ms** = **+17.3 %** vs R-136
  12.58/75.5; c=12 **26.99/26.62 tok/s (mean 26.81) / ITL 433.0/442.5 ms** = **+7.5 %** vs 24.95.
  Accuracy: broad **6/6 exact** (max logprob 9.5e-7/5.1e-5 one-ULP), 256-token deterministic
  **256/256 token_ids exact + logprob 0.0**, deep 306,875-tok prefill 1.132 ms/tok, both needles
  verbatim, 0 preemptions; exactly 26 per-rank cache state lines (52 total, no churn); 0 new
  CE/Xid. R-139 relaunch on the promoted defaults reproduces every readback byte-identically
  (offload 87.41, loading 53.86 GiB, KV 2.33×, margin 8.98, cache_slots=4, graphs 7/5/6) with
  c=1 14.89/63.0 ms, c=12 26.82/438.9 ms and 256/256 long-gate exact. Rollback: `P2_CACHE_SLOTS=0`
  + `KV_CACHE_MEMORY_BYTES=4294967296` + `P2_PATCH_FILE=…deep_gemm_moe_p2.py` (or
  `P2_EXPERT_STAGING=0` for pre-P2). K=8 would add ~1.8 GiB (post-deep ~5.2 GiB — thin) — not
  promoted. **KV concurrency trade:** 2.33× @512K vs 3.11× pre-P2.7 (still ≥2 full-ctx requests;
  KV admission self-throttles gracefully).

- **2026-12-20 (R-131…R-134; relaunch R-136): P2.8/P1 BOUNDARY CAP + ARENA SQUEEZE COMPLETE —
  P2.8b PROMOTED; P2.8d rejected on margin.** Evidence `evidence/v41-p2-boundary/`. One variable per
  attempt, canonical launcher env overrides, loopback :8096, dev-copy: (a) arena 6→4 GiB neutral,
  KV readback **1,630,343 tok = 3.11× @512K**, margin 12.21 pre-deep; (b) cap 90→**87.374** on
  arena 4 → offload **87.41** = `26 × 3.36181640625` = **26 full layers (0–25) offloaded, layer26
  fully resident** (loading 50.56→**53.86 GiB**) — the offloader checks the cap before each whole
  param, so committed total = first prefix-sum ≥ cap; c=1 **12.58 tok/s / 75.5 ms** (12.21→12.58 =
  **+3.0 %**, predicted +3.3 %), c=12 **24.95 tok/s mean** (3 passes; 24.70→24.95 = +3.0 % vs a,
  +6.0 % vs R-124 single-pass); margin **8.51 GiB pre-deep → 6.04 post-deep** (deep workspace fixed
  ~2.5 GiB/card); smokes + 306,875-tok needles exact, 0 preemptions, 0 new CE/Xid → **ALL GATES
  PASS, PROMOTED** to launcher defaults (cap 87.374 + 4 GiB arena). (c) arena 4→3 GiB neutral, KV
  **1,222,747 tok = 2.33× @512K**; (d) cap 87.374→**84.012** → offload **84.05** = 25 full layers
  (0–24), layers25+26 resident, c=1 **13.00 tok/s / 72.9 ms** (+6.6 % vs R-124), c=12 25.20 mean,
  but launch margin 6.28 → **post-deep 4.00 GiB < 5 GiB watch rule → GATE FAIL, NOT PROMOTED**.
  Watch item: transient `expandable_segments` OOM-retry warnings during profile_run rose 0→2→2→4
  across a/b/d (all recovered); watch VRAM creep at 8.51/6.04 — rollback cap 90 + 6 GiB arena
  (margin 10.20/9.19) if margin <5 GiB. **Corrected estimate:** deep-ctx cost is ~2.3–2.5 GiB/card
  (not ~1 GiB); budget launch margin ≥7.6 GiB for a 5 GiB post-deep gate. **Next: P2.7 dynamic
  delta-cache** (inherits the b margin, not d) — **superseded by the promoted P2.7 LFU cache
  above (R-137/R-138/R-139).**

- **2026-12-19 (R-129/R-130): P2.4 COPY-ENGINE/TRITON SCREEN COMPLETE — clean NEGATIVE/NULL.**
  Bare-container screening (`recipe/experiments/p2_copy_tune_bench.py` via
  `p2_copy_tune_bench_run.sh`; exact TP2 expert shapes w1/w1s/w2/w2s = 8.965 MiB/expert; sets
  c1_u6 and c12_u48; both GPUs; 23 variants, all `copy_ok=True`): every Triton variant sits at
  **25.4–25.6 GB/s = 91 % of the 28.0 GB/s bulk-DMA ceiling**; block 2048–16384 × warps 4/8 ×
  `.cg`/`.cv`/`.cs` × `evict_first` × contiguity hint × 1D grid order all ±0.1 %; fused
  1-launch-per-layer and persistent grid-stride only −0.29 % c=1 / −0.04 % c=12. The promoted
  `flat_i64 block=4096` kernel is already at the Triton-achievable ceiling; the 25.5→28.0 gap is
  the UVA source-read path, and the in-server 23.2-vs-25.6 gap is NOT launch structure (remaining
  suspects: offload-pool page placement/faulting + graph-replay bookkeeping). **No P2.4 fork A/B
  is justified** (fused upper bound ~0–2 %, below the ≥10 % bar); canonical `:8094` restored
  unchanged (R-130). Evidence `evidence/v41-p2-copy-tune/`. Harness fix after run: wrapper now
  forwards `${EXTRA_ARGS[@]}` (previously `--reps`/`--only` were silently dropped — flagged in
  R-129). **Next: P2.8/P1 boundary-aware cap + arena squeeze** (offloader commits whole
  parameters; exact fractional cap windows computed in plan §2.1).

- **2026-12-19 (R-127/R-128): P2.3 ROUTING-UNION PROBE COMPLETE — U law confirmed; static hot
  cache margin-blocked; dynamic delta-cache is the live P2.7 idea.** Loopback fork
  `recipe/serve-deepseek-v41-flash-p2route.sh` (`:8194`, promoted-P2 config byte-identical +
  `--enable-return-routed-experts` only); `routed_experts` = uint16 .npy `(num_tokens-1, 40, 6)`
  logical ids before the P2 remap; probe `recipe/experiments/p2_routing_probe.py` + refinement
  `p2_routing_refine.py`; evidence `evidence/v41-p2-routing/`. **c=12** (12 concurrent 24-tok
  bench-mimic prompts, warmup discarded): union **U_mean 20.22, steady (steps 8+) 23.55, min 6 /
  max 41, p50 21, p90 29**; per-layer mean 16.6–25.6 (flat; host≈resident); steady copy ≈
  **5.57 GiB/step** vs 1.417 GiB at c=1. **c=1:** U = **6.00 exactly** per (step,layer) — dedup
  structurally neutral. **Skew:** distinct 80.3/384; top1 11.4 %, top8 47.7 %, top16 65.1 %,
  top10 % (38 experts) **87.7 %**, norm-entropy 0.614; c=1 top10 %=69.9 %. **Stability:**
  c=12 consecutive-step union Jaccard 0.404, **prev-union contains 55.5 %**; c=1 0.239/35.4 %.
  **Hot-set coverage** (train half→test half, 27 host layers): H=4 13.9 % @0.94 GiB, H=8 23.4 %
  @1.89, H=16 37.0 % @3.78, **H=32 55.1 % @7.56 GiB**, H=64 74.3 % @15.1 (doesn't fit); c1→c12
  transfer −9 pts (H=32 46.3 %); c1 split-half H=32 48.1 %. **U caveat:** 24-tok same-template
  probe diverges less than the real 384-tok bench — U ramps ~7 (fill) → ~24 (this probe) → ≈48
  (R-124 diverse bench), so probe coverage is an upper bound. **Decision:** static frequency-pinned
  P2.7 is margin-blocked (H=32 leaves ~1.6 GiB, breaches ≥5 GiB watch); dynamic
  union-minus-prev-union delta staging is the viable P2.7 shape (55.5 % containment, but ~45 %
  miss and graph-safe eviction/remap cost); **P2.4 copy-engine tuning is the workload-independent
  next rung** (copy 84.8 % of c1 wall; +8 % copy ≈ +6–7 % single). Canonical :8094 restored
  unchanged (R-128).

- **2026-12-19 (R-125/R-126): P2.5 PROMOTED-P2 PROFILE COMPLETE — the copy chain is the critical
  path.** Torch-profiler capture on loopback fork `recipe/serve-deepseek-v41-flash-p2prof.sh`
  (`:8194`, promoted-P2 config byte-identical + `/profiles` + `--profiler-config`), warmups
  discarded, first step excluded; evidence `evidence/v41-p2-profile/`. c=1 steady wall **77.55 ms**
  (busy 77.20, idle 0.35, kernel sum 94.49, overlap **1.22×**): **`p2_copy` (`_p2_copy_unique_kernel`,
  n=108 = 27 layers × 4 tensors) = 65.749 ms = 84.8 % of wall** (27 × ~2.44 ms; copy active 85.5 %,
  **solo 68.7 %**, compute overlap 16.5 %); other 14.884 (act_and_mul 9.21, MXFP8 quant 2.79,
  gemvx 1.59), fi_gemm 7.423 (n=210), moe_gemm 2.998 (staged local 1.856 + 13 resident 1.118),
  nccl AR 1.247 / AG 0.028, mHC 0.822, sparse_mla 0.617, **p2_dedup 0.263 (0.3 %)**, gather 0.361,
  uncat 0.096. Effective in-server copy **~23.2 GB/s** = ~90 % of the 25.6 GB/s bare-copy bench /
  ~83 % of 28.0 GB/s bulk; residual copy gap ≈ 0.3 ms/layer overhead. c=12 trace (12 short
  homogeneous prompts): wall **164.47 ms**, **p2_copy 142.532 (86.6 %; solo 81.2 %, overlap 5.1 %)**,
  moe_gemm 7.914, other 13.412, fi 5.317, nccl AR 3.069, dedup 0.271 — trace time ≪ R-124 bench
  497.7 ms because this homogeneous batch implies **U≈15/layer vs U≈48** in the diverse bench ⇒
  **step time scales with routing union** (P2.3 is the right next probe). P0's 94.18 ms UVA wait
  became 65.75 ms copy + 1.86 ms local GEMMs (−27 ms = the +31.9 % win). Canonical :8094 restored
  unchanged (R-126). Decision inputs: P2.4 copy tuning (+8 % copy ≈ +6–7 % single); P2.6 overlap
  bounded (~15 % c=1 / 13 % c=12; copy solo 69/81 %, cross-layer prefetch router-blocked); P2.8/P1
  one host layer resident now saves both copy + GEMM ≈ ~4 ms/layer ≈ 5.6 %/layer single; P3/P4
  still negligible (≤1.5 ms combined).

- **2026-12-18 (R-114…R-124): P2 UVA EXPERT-STREAM STAGING PROVEN + PROMOTED — c=1 12.20 tok/s
  (+31.9 %), c=12 23.54 tok/s (+36.6 %), broad accuracy 6/6 exact; canonical `:8094` serving P2.**
  Mechanism: `recipe/experiments/deep_gemm_moe_p2.py` bind-mounted over vLLM's
  `fused_moe/experts/deep_gemm_moe.py`. For decode batches rows≤12 on UVA-offloaded layers only
  (prefill rows=8192 and 13 GPU-resident layers bypass): Triton `_p2_dedup_kernel` dedups S≤72
  routed ids to first-appearance unique ids + local remap (0.028 ms, graph-safe, −1-safe), then
  Triton `_p2_copy_unique_kernel` copies ONLY unique experts' w1/w1s/w2/w2s from UVA host into a
  0.63 GiB GPU staging buffer at **25.6 GB/s** (91 % of bulk DMA; 1.81× PyTorch stride/byte
  `index_select`), preserving TMA N-major scale strides `w1s(92160,1,2304)`/`w2s(46080,1,5120)`;
  same DeepGEMM kernels run on local slots. **Measured progression:** baseline 9.25 tok/s /
  ITL 103.8 ms (c=1), 17.23 / 688.3 ms (c=12) → R-118 stride staging 7.88/12.76 (accuracy exact
  but negative, copy 14 GB/s) → R-120 vectorized flat_i64 12.30 (+33 % c=1) but c=12 12.71
  (−26 %, duplicate bytes) → R-122 dedup 12.19 / 77.7 ms and 24.38 / 481.7 ms (U≈48, staged
  bytes 637→430 MB) → R-124 promoted canonical 12.20/77.8 ms and 23.54/497.7 ms single-pass;
  concurrency curve c=1/2/4/8/12 = **12.20 / 13.86 / 17.13 / 21.21 / 23.54** tok/s (baseline
  9.25 / 10.87 / 12.37 / 15.30 / 17.23; +27.5…38.6 %). **Accuracy:** token_ids bit-identical and
  logprobs max abs diff 0.0 across R-118/R-120/R-122; R-124 broad 6/6 exact (arithmetic, primes,
  code, logic, 3923-tok long needle with 7.15e-7 one-ULP max diff, tool_weather tool_calls exact).
  VRAM 62,970 MiB/card launch → margin 10.20 GiB pre-deep (10.84 baseline − 0.63 staging); after
  sweep 9.19 GiB (>5 watch). Rollback: `P2_EXPERT_STAGING=0`. Evidence:
  `evidence/v41-p2-{microbench,staging,promotion}/`; plan §2.1 ladder + remaining P2.3–P2.7.

- **2026-12-18 (R-111/R-112/R-113): P0 TP2 DECODE PROFILE COMPLETE — host-MoE chain is the
  critical path; P2 (UVA expert stream) prioritized, P3/P4 deferred.** Torch-profiler trace captured
  on a loopback fork of the canonical config (same 512K/cap90/experts/6GiB/seqs12/graphs; warmups
  discarded; ext=1 discarded as profiler-start artifact — one 140 ms NCCL kernel on rank0). Steady
  5 steps × 2 ranks: **wall 103.33 ms, GPU busy 102.97 ms (99.5 %), kernel sum 143.53 ms (1.39×
  overlap, 1–2 streams)**. Breakdown: **27 host-offloaded MoE layers = 94.18 ms serial
  (3.49 ms/layer; span 99.50 ms = 96.3 % of wall; in-kernel UVA wait, explicit H2D ≈ 0)**; **13
  GPU-resident MoE layers = 1.11 ms total (0.085 ms/layer, 41× faster)** + 3.56 ms tail; dense
  flashinfer GEMMs 40.73 ms (39 % wall active, mostly overlapped); other 4.68 ms; mHC 0.78;
  sparse-MLA 0.61; embed/gather 0.39; **NCCL all-reduce 0.95 ms** (81/step — NOT 24.2 ms, that was
  the profiler-start artifact; R-111 corrected in place); all-gather 0.026 ms. GPU 100 % util @
  90–106 W = stall-bound confirmed. Thus P2 (14→27.5 GB/s stream headroom; each host layer ~3.4 ms
  = 3.3 % single at ~3.36 GiB/rank) is the only ≥10 % lever; P1 arena 6→4→3 + whole-layer boundary
  cap can cheaply buy ~one layer; P3 gathers and P4 attention kernels are negligible at c=1.
  Artifacts: `evidence/v41-p0-profile/` (+ `recipe/experiments/p0_analyze_trace.py`, fork
  `recipe/serve-deepseek-v41-flash-p0.sh`). Canonical `:8094` restored unchanged (R-112).

- **2026-12-17 (R-104/R-105): CONTEXT LADDER 65K→256K→512K PROVEN — the A8 experiment, both rungs,
  one session.** ONE variable each (P2): `MAX_MODEL_LEN` 65536→262144→524288; everything else = the
  R-102/R-103 verified config; dev-copy loads (~9-19 min to bound). **Headline: the KV arena readback
  IMPROVES with ctx** — same 6 GiB arena reads back 777k tok @ 65k → **1.87M tok @ 256k (7.14×)** →
  **2.45M tok @ 512k (4.66×)** — the reported figure is *derived* (`max_concurrency ×
  max_model_len`, `kv_cache_utils.py:1146`) and per-request KV for this arch is **sublinear in ctx**
  (bounded `HiSparseHotManager` region + SWA replay on layers 21–39 + only 4 linear
  `DEEPSEEK_V41_INDEXER` k_cache layers — group composition printed in the R-105 log). **Measured
  probes:** prefill **linear at depth** (1.166/1.158/1.15/1.146 ms/tok @ 53K/107K/162K/438K — no
  quadratic indexer blowup; 512K prompt ≈ 10 min, extrapolated); **deep-context ITL = short-context
  ITL** (103.7–104.6 ms from 44 tok to 438K depth — decode does not slow with depth); needle
  retrieval **perfect at 30 % and 85 % depth of 438K** (`ZR-1-5540-FOXTROT`/`WR-7-3328-LIMA`);
  2×218K concurrent admitted wait=0 with chunked-prefill interleaving (aggregate ~1,627 tok/s ≈
  1.87× single-stream prefill); margin 65,000–65,040 MiB/card (one-time +2.7 GiB deep-ctx workspace,
  fixed, not cumulative); Shmem 608 / MemAvail ~330 GiB steady; 0 CECC/UECC. **Launcher default
  promoted to ctx=524288**; `--init` added to the launcher (R-029 zombie hygiene — the R-104
  `--stop` hit a ~2-min unreaped-pid window). Counter trap recorded: `num_preemptions` increments
  exactly once per request on this arch (hisparse spill path) — **not** KV-pressure preemption.
  **Cross-check flagged:** the backend line reads `FLASHINFER_MLA_SPARSE_DSV41` (DSV4.1-named) —
  verify against R-100's #75012 framing ("vLLM never passes the DSV4_1 kernels") before repeating
  that filing's premise.
- **2026-12-16 evening (R-102/R-103): seqs=12 promoted (17.23 tok/s aggregate) + the bandwidth
  picture corrected + two upstream filings.** (R-102) `MAX_NUM_SEQS` 8→12: **aggregate 17.23 tok/s
  (+12.6 % vs 15.30 @ c=8)**, ITL(12) 688.3 ms within 1.3 % of the union-law power fit, c=1
  reproduced exactly (9.25 / 103.8 ms), per-stream at saturation 1.44. 12 = the arena's honest
  full-context capacity (11.86× @ 65k); 16 rejected (+4 % extrapolated, 2.1× oversubscription).
  cap-85 ladder step **skipped on re-computed math** (~+5 % not +10 %: experts-only placement
  halves the exchange rate to ~1.1 ms/GiB, and margin would drop to ~5.9 GiB) — ladder confirmed
  exhausted. (R-103) Forensics: **"unattributed Shmem" solved — ~361 GiB of the 608 GiB plateau is
  driver-held ghost pages** (UVA offloader frees the pinned CPU tensor after the view; cgroup
  `memory.numa_stat` is the honest ledger); **node 0 holds ~185 GiB ≈ TP1's whole footprint →
  suspected remote hot path [inferred]**; **PCIe = Gen4 x16 under load** (old "Gen3-capped" entry
  corrected — old-board era); **bulk pinned H2D 27.5 / D2H 28.3 GB/s** (stale 10.2 retired); UVA
  decode stream ≈ 13.7–14.5 GiB/s ≈ **53 % of bulk → ~2× headroom**; **2026-12-17 correction:
  vLLM auto NUMA binding is already active** (`--preferred=3`/`--preferred=2` per worker) yet
  shmem still splits 224.8/6.8/227.1/194.3 GB N0–N3; E1 per-worker `--preferred-many` was then
  tested and **NEGATIVE/NEUTRAL (R-106)** — ghost pages are CUDA pinned-allocator memory that
  ignores process mempolicy; E2b arena4/cap88 small win held unpromoted (R-108/R-109); campaign
  closed by user (`recipe/DEEPSEEK-V41-THROUGHPUT-CAMPAIGN.md`). P-B/P-K byte-miscount corrections filed
  (the "124 MB/token" line dropped ×40 layers; "0.2 GB/s / 50× over-predict" was an artifact).
  **Filed: vllm#75012 + #54593 comment** (`evidence/upstream-issue-drafts-v41-sm120.md`). Method
  note: an external tailnet client touched the server mid-sweep — audit access logs around probe
  windows from now on.

- **2026-12-16 (R-100/R-101): PLACEMENT SEMANTICS BEAT CAP VALUE — 1.90× single-stream,
  `--cpu-offload-params experts` PROMOTED.** The UVA offloader fills the cap budget in
  declaration order (vLLM #54593; fix #54610 closed **unmerged** 2026-10-20 — verified in dev353
  source): at cap-90 the first ~23 layers' **dense/attention weights were host-resident** and
  re-streamed every token. One flag (`CPU_OFFLOAD_PARAMS=experts` — segment-matches routed
  experts only, all dense GPU-resident) at an identical cap: **ITL 196.7→103.7 ms (9.26 tok/s
  single-stream), aggregate 11.92→15.30 @ c=8**; GPU slice 51.34→50.56 GiB/rank, offload line
  90.33→90.7, margin **improved** (~10.9 GiB/card), Shmem 608 / MemAvail 330 GiB, 0 CE.
  Tool-call + parallel-call + reasoning-split smoke ✓. Same session also closed: the cap-90
  concurrency knee (R-100: 8 = operating point, marginal aggregate gain decays +1.9→+0.7 per
  4 streams), the KV-footprint question (sm_120 stores V4 records — both FP4 paths raise by
  kernel gate; the bundled FlashInfer 0.7.4 *has* sm120 DSV4_1 kernels vLLM never passes →
  integration gap, upstream issue drafted), the prefetch-offloader question (layer-granular bulk
  DMA per forward = prefill/fit mechanism, not expert prefetch), ngram spec-decode (retired by
  knee arithmetic), PP2-vs-TP2 (retired by P-I + identical streaming bytes), and KT regime B
  (yuzuri existence proof logged; P12-barred). Launcher default promoted; server left running.
  **Open follow-ups (resolved 2026-12-16 evening, R-102/R-103):** cap-85 re-check **skipped on
  re-computed math** (~+5 % not +10 % — experts-only placement halves the exchange rate to
  ~1.1 ms/GiB; margin would drop to ~5.9 GiB) → ladder exhausted; upstream filings **posted**
  (vllm#75012 + #54593 comment; drafts + status in `evidence/upstream-issue-drafts-v41-sm120.md`).
  `MAX_NUM_SEQS` 8→12 promoted (+12.6 % aggregate, 17.23 tok/s). **Planned next session:** the
  256K-context experiment (`MAX_MODEL_LEN` 65536→262144, feasible at 2.96× arena headroom — full
  plan + pre-computed math in `PROJECT-TODOS.md` A8) and the NUMA-locality entrypoint experiment
  (chases the ~2× UVA-vs-bulk headroom, R-103).

- **2026-12-16 (R-097/R-098): RESIDENCY LADDER CONTINUED — single-stream 5.09 tok/s, 8-way
  aggregate 11.6.** Arena 12→6 GiB (777k tok = 11.86× @ 65k — still covers the 8×65k worst case)
  funded two more cap steps: 95 → 209 ms/4.79 tok/s, 90 → **196 ms / 5.09 tok/s = 1.52× vs the
  298 ms baseline**. Marginal rate held ~2.3 ms/GiB down to the ~9.8 GiB/card margin floor —
  settled at cap 90 with a watch rule (overnight VRAM creep +2.1 GiB/18h → back off to 92/95 if
  margin <5 GiB). Launcher defaults promoted. *Answer to "can one stream reach the aggregate?":
  no — the ladder is exhausted; single-stream tops at ~5.1 on official weights, and 11.6 is batch
  amortization (2.28× scaling). The remaining single-stream swings are architectural: prefetch/
  tiering engines, KT regime B, or sub-Q8 bytes.*

- **2026-12-15 (R-086…R-096): OPTIMIZATION SESSION — verified config: single-stream 4.60 tok/s
  (ITL 217 ms), 8-way aggregate 10.6 tok/s.** Levers in measured order: CUDA graphs **1.0× null**
  (decode is stall-bound — 100 % util @ ~91 W, R-089; kept ON as verified config) → `seqs=8`
  **2.3× aggregate** (R-090) → dspark **rejected 0.51×** (rounds ~1.13 s at 31 % acceptance;
  R-091) → KV arena 57→12 GiB placement-neutral but frees ~45 GiB/card (R-092) → **offload cap
  200→120→100 = 1.37×** (caps above the offloader's natural ~138.74 GiB/wkr are inert, R-093;
  below it, ~2 ms ITL per GiB moved per rank, R-094/R-095) → final verification (R-096). Launcher
  defaults promoted to the verified config. NVMe dev-copy (`MODEL=` override) cut loads 66→~20 min
  (SOP step added to AGENTS.md §6). Also verified live: **parallel tool calling** (4 calls/response)
  and **`reasoning_effort`/`enable_thinking`** via `chat_template_kwargs` (the cheap UX dial on a
  thinking model). Server left running on :8094.

- **2026-12-15 (R-084→R-086): REOPENED — Stage 2 PROVEN, server live on :8094.** The
  `deepseek-ai/DeepSeek-V4.1-Flash-1214` re-release verified weight-identical to the R-044 build
  (48/48 shard sizes, config, index totals — R-084 stage 0 passed on tcfix AND nightly). Attempt #1
  (tcfix, R-085) validated the reopen — ramp **plateaued at 786 GiB Shmem** on 1003 GiB (ARC yielded
  479→38 GiB), weights loaded 54 min, P2P/CUMEM confirmed — then died at `profile_run`: DeepGEMM
  sm_120f JIT `#error "require CUDA 13.0 or newer"` (cu129 images = dead end, not tunable). Attempt
  #2 (`nightly`, nvcc 13.2, ONE variable — R-086): **PASSED** — bound in 66 min (weights 2596 s),
  steady **3.4 tok/s** decode (ITL 298 ms, eager c=1), TTFT 2.66 s, KV arena **7.4M tokens**
  (112.9× @ 65k), host steady Shmem 786 / MemAvail 112 GiB, 0 CE. Server left running; §2b/§6
  estimates superseded by measurement. **Next: Stage-3 levers (graphs → DSpark → ctx/offload), one
  per session (P2).**

- **2026-10-18 (R-045/R-046): the host-OOMs were the DUMMY TOOL, not the model.** Recovered
  unrecorded A6 (10-17, 120 GiB/wkr) from its still-inspectable container + boot klog: OOM at
  674.8 GB shmem with ARC absent — then A7 (cold RAM, 5 s sampler) measured the mechanism live:
  `dummy_loader.py` materializes every layer through the reload/meta path and **frees nothing** —
  shmem ramps ~2 GiB/s (~120 GiB/min) [corrected R-048] to 671.8 GiB (per-rank model ×2 + Engram), MemAvail 778→58 GB, and under
  that pressure the container wedges as a zombie `docker rm -f` can't kill. The real-weights
  loader (`default_loader.py`) has no such path. Also corrected: **Engram pins fp8-sized
  188.8 GiB at runtime** (mxfp4 is disk-only in v0.31.0 — §2a fixed); `--cpu-offload-gb` is an
  on-demand UVA cap, not a pre-allocated pool (120 vs 200 GiB/wkr dummy runs died identically).
  **Stage 1 is satisfied without a passing dummy:** every structural gate (PYNCCL init,
  `fp8_ds_mla` KV, `FLASHINFER_CUTLASS` NvFp4 MoE on sm_120, Engram pin, DSpark registered) was
  proven in A2–A7 before the dummy's memory path exhausted the host. **No further dummy runs.**
  Launcher fixes 2026-10-18: `--init` (zombie class, R-029 precedent); shard gate fixed (counted
  index *tensor entries* 188,245 instead of distinct *files* 48 — caught at the gate on the first
  `--serve` attempt); `glm53-nvfp4-serve` added to PEERS. **Stage 2 real serve launched
  2026-10-18 ~22:55** (conservative flags; sampler `/var/tmp/v41-s2-memsample.log`; klog capture
  + EDAC watch armed; power caps 300 W — 250 W still needs root). **Outcome (R-047/R-048): OOM at
  the same ~672 GiB as the dummy — the ramp is the real-load path too (`sharded_rdt_engine.py`
  materializes layers); instrumented probes found no plateau. Verdict: NVFP4 TP2 cannot complete
  construction in 751 GiB. Path closed.**

- **2026-10-16→17 (R-044 + NVFP4 pivot):** FP8 closed — A4 (16:41) and A5 (17:01) both
  host-OOM'd on clean RAM, no download: measured structural footprint ≈ 589 GiB
  (400 GB offload pool 2×200 GiB + 188.8 GiB Engram pinned) + ~78 GiB overhead ≈ 667 GiB peak
  vs 751 GiB RAM. `CPU_OFFLOAD_GB` floor ≈ 179/wkr ⇒ no knob fits FP8. 0 CECC/0 UECC this boot —
  not hardware. **Pivot to NVFP4** (`nvidia/DeepSeek-V4.1-Flash-NVFP4`, NVIDIA ModelOpt, P12):
  download complete 48/48 (429 GB = 399.5 GiB, index-verified), mxfp4 Engram halves the pinned
  host cost (≈97 vs 188.8 GiB). New launcher `serve-deepseek-v41-flash-nvfp4.sh` (port 8095,
  offload auto 120/wkr @ TP2); **Stage 0 PASS 2026-10-17 00:55** (`MODELCONFIG_OK | arch:
  DeepseekV41ForCausalLM | quant: fp8` — NVFP4 experts ride the `moe_quant_algo: NVFP4` group).
  GPUs free (qwen38-fp8-seqs2-serve exited 5 d ago; exclusivity gate in both launchers).
  **Next: Stage 1 `--dummy`** (no download running — R-044 RAM rule; EDAC watch + klog capture
  armed). Host-side margin ≈ 350 GiB vs the FP8 build's measured 84 GiB-overrun.
- **2026-10-13→16 (R-043):** the stock `v0.31.0-cu129` image **cannot serve any multimodal model** —
  it ships a cu13-built `torchcodec` wheel whose `libtorchcodec_image.so` needs versioned
  `libcudart.so.13`/`libnvrtc.so.13` symbols, `import torchcodec` raises `OSError`, and vLLM's
  import guards only catch `(ImportError, RuntimeError)`, so the error propagates and kills the
  launch at startup (Stage-1 A1 crash). Image decode is PIL (unaffected); torchcodec only serves
  audio/video. Fix: derived image **`v0.31.0-cu129-tcfix`** (`FROM` the official tag + a 3-line
  `sed` widening the import guards to include `OSError`) — official base, no third-party code (P12).
  Rebuild with `bash recipe/build-v41flash-image.sh` (build gate PASS; `AudioDecoder=None`
  placeholder, post-build import readback OK). Launcher now defaults to it; `--check` additionally
  asserts the multimodal import path and `ModelConfig` (v0.31.0 exposes `.architecture`, not
  `.model_arch` — that bug only surfaced once `model.safetensors.index.json` was on disk).
  **Stage 1:** A2 (10-14) OOM-killed and A3 (10-15) hung 36 h, both caused by running the 400 GB
  pinned-offload dummy **concurrently with the active 277 GB download** (400 GB pinned + 94 GiB
  Engram pinned + ~200+ GB page cache > 751 GiB host). Before dying, A2/A3 proved the sm_120
  backend-select path: `fp8_ds_mla` KV cache, `DEEPGEMM_MXFP4` MoE, FP8 indexer cache,
  `UVAOffloader`, Engram 47.21 GiB/rank pinned host, quant auto-resolved `deepseek_v4_fp8`,
  `tokenizer_mode=deepseek_v41`. **Rule: pause the download before any pinned-memory stage.** A5
  (10-16, clean RAM, no download) OOM'd 17:10 — closed by R-044, see top bullet). Host rebooted 10-16 16:09 (driver re-matched
  595.99.02; power caps back to 300 W — 250 W cap still needs root).
- **2026-10-12 (this session):** intake opened. Model card + live `config.json` captured;

- **2026-10-12 (this session):** intake opened. Model card + live `config.json` captured;
  `vllm/vllm-openai:v0.31.0-cu129` pulled and P7-checked: `DeepseekV41ForCausalLM` **and**
  `DSparkV41DraftModel` are registered, spec method is **`dspark`** (`"mtp"` is explicitly
  rejected for `deepseek_v41` — the draft stages ship inside the target checkpoint under
  `mtp.*`; `num_speculative_tokens` defaults to `n_predict=3`). `--cpu-offload-gb`,
  `--disable-custom-all-reduce`, `--max-parallel-loading-workers` all present in the v0.31.0 CLI.
  **The old patched image (`vllm/vllm-openai:qwen38-flash-next-patched`, 0.1.dev20073) has zero
  DeepSeek classes — never point `IMAGE=` at it.**
- **Download: BLOCKED on egress.** The official repo (510.3 GB, 48 shards, Xet-stored) cannot
  complete: `cas-server.xethub.hf.co` and `cas-bridge.xethub.hf.co` (Xet byte hosts) and
  `cdn-lfs.huggingface.co` (legacy LFS) are all unreachable from this box (curl → 000), while
  `huggingface.co` (API + small git files) works. 34/89 files (all small: config, templates,
  docs, `inference/` reference) are on disk; **0/48 weight shards**. Egress on this box is a
  selective allowlist (Tailscale tailnet, DNS 100.100.100.100) and has been flaky session to
  session (github.com was blocked earlier, recovered for other hosts) — a bounded retry loop
  (12 × ~10 min) runs in the background: `/var/tmp/hf-v41flash-retry.log`. Options: unblock
  `*.xethub.hf.co` + `cdn-lfs.huggingface.co` on the egress side (user), point the downloader at
  an HF mirror via `HF_ENDPOINT` (P12: transport-only, hash verification still applies), or
  stage the weights from another machine on the tailnet.
- **Container DNS is broken (host-wide, new):** after the 10-06 reinstall, Docker's built-in DNS
  falls back to 8.8.8.8 (unreachable from this network) because the host stub resolver
  (127.0.0.53) isn't forwardable. **Any container that needs egress must run `--network host`**
  (that's how the downloader runs). Serve containers need no outbound net (weights are local)
  and are unaffected. Permanent fix: `/etc/docker/daemon.json` `{"dns": ["100.100.100.100"]}` +
  daemon restart (user/root — and a daemon restart bounces every running container, so book it).
- **GPU window:** both GPUs are held by `qwen38-fp8-seqs2-serve` (port 8092, active external
  clients). Stages 1+ need it stopped — user decision.

## 1. Model facts (live `config.json` + model card, fetched 2026-10-12)

| Fact | Value |
|---|---|
| Repo / license | `deepseek-ai/DeepSeek-V4.1-Flash`, MIT, released 2026-09-10 |
| Arch | `DeepseekV41ForCausalLM` (`model_type: deepseek_v41`), **multimodal** (image-text-to-text: DeepSeek-ViT 32L h=1024 + 2-layer MLP projector) |
| Params | **763 B total = 552 B backbone + 196 B Engram** (2 × 384 M-entry × 256-dim lookup tables, layers 1 & 14, token-based sparse access) |
| Checkpoint | hybrid: 204 B params FP8 (block 32×32, ue8m0 scales) + **557 B params FP4 packed in I8 tensors** (`expert_dtype: fp4`) + ~2 B BF16 → **510.3 GB on disk, 48 shards** (HF `usedStorage`, API-measured) |
| Layout | **CED**: 40 layers = 20 causal-encoder + 20 decoder; the decoder's global KV is projected from the final encoder hidden state. Active params: **8 B prefill / 16 B decode** |
| Attention | **CSA2** sparse attention: per-layer static Full/Reindex/Reuse modes + Hierarchical Sparse Indexer; `num_key_value_heads=1`, `head_dim=512`, `q_lora_rank=1280`, `o_lora_rank=1024` (o_groups 8), sliding_window 128, SWA Bounded Replay |
| KV cache | **FP4 main KV** (E2M1, E4M3 scale per 16 ch) → **890 B/token** global footprint (~¼ of V4-Flash; ~437× less than V1 per card) |
| MoE | 384 routed + 1 shared expert/layer, **6 routed active per token**, `moe_intermediate_size=2304`, hidden 5120 |
| Spec decode | **DSpark** (semi-autoregressive draft, confidence-scheduled verification): 3 nextn layers under `mtp.*`, markov_rank 256, 128 routed experts / 3 active. vLLM: method `"dspark"` (draft synthesized from the target config; weights in-checkpoint) |
| Other | Single-Pass mHC (Mega-mHC kernel); 1 M native ctx (`max_position_embeddings=1048576`), YaRN base 65536 ×16 |
| Sampling (card) | `temperature=1.0, top_p=0.95`; continuously controllable reasoning effort 1–100 |
| Chat template | `chat_template.jinja` ships in the repo (vLLM picks it up) |
| Benchmarks (card, instruct @ effort 100) | HumanEval 79.4 · BigCodeBench 60.6 · MMLU-Pro 74.1 · GSM8K 93.0 · DocVQA 95.6 — V4-Pro (1.6 T/49 B) territory at 552 B/16 B active |

## 2. Fit math on this box (2 × 72 GB sm_120, live `free -h` 751 GiB / single NUMA node 0 / 112 CPUs)

### 2a. NVFP4 build (active — `nvidia/DeepSeek-V4.1-Flash-NVFP4`)

- Weights on disk: **429.0 GB = 399.5 GiB** (`du -sb` 429,008,993,076; 48/48 shards, index matches).
- Quant: `quant_method: fp8` (dense) + `moe_quant_algo: NVFP4` (experts, group_size 16) +
  `engram_embed_quant: mxfp4` (block 32, ue8m0 scales). Producer: `modelopt/dsv4-nvfp4-experts`.
- Usable VRAM @ `--gpu-memory-utilization 0.92`: 2 × 72 × 0.92 − ~4 GB (ctx+act+KV) ≈ **124 GB**
  total for weights ≈ 62 GB/rank.
- Offload floor: (399.5 GiB on-disk − 97 GiB Engram − ~115 GiB VRAM weights) ≈ **187 GiB total ≈ 94/wkr**.
  Launcher budget: **120/wkr** (26 GiB headroom over the floor; explicit `CPU_OFFLOAD_GB=` wins).
- Engram host-pinned **separately** from `--cpu-offload-gb` (measured in FP8 A2–A5 **and NVFP4 A6**;
  code: `vllm/models/deepseek_v41/common/engram.py`, `cpu_offload=True` default, DP=1 → per-rank
  pinned, TP-sharded rows). **CORRECTED 2026-10-18 (A6/R-045): the runtime materializes the tables
  as fp8 + ue8m0 (264 B/row → 47.21 GiB/rank/table = 188.8 GiB total at TP2) even when the
  checkpoint is mxfp4 — `engram_embed_quant: mxfp4` is disk-only in v0.31.0.** The earlier
  "~97 GiB Engram" line was wrong; budget 188.8 GiB.
- Host peak: A6 measured **674.8 GB shmem at its OOM kill** (120 GiB/wkr config) — not explained by
  pool+Engram (≈460 GB). Working hypothesis (R-045): the reload/layerwise dummy-load path stages
  ~full per-rank weights in pinned host memory → a **loading transient**, not the steady-state
  footprint. Steady-state estimate: offload 240 GB + Engram 188.8 GiB + overhead ≈ **~510 GiB** vs
  **751 GiB** RAM. A7 (2026-10-18, cold RAM + 5 s memory sampler) measures the actual curve.
- MoE H2D stream (P-B): unchanged from FP8 — experts still 4-bit on disk → ~124 MB/tok aggregate,
  ~62 MB/rank at TP2. Not the bottleneck at ~10 GB/s pinned H2D.

### 2b. FP8 build (closed — R-044; kept for measured numbers)

- Weights on disk: **510.3 GB** (484 GB measured `du -sh`).
- Usable VRAM @ `--gpu-memory-utilization 0.92`: 2 × 72 × 0.92 − ~4 GB (ctx+act) ≈ **128 GB** total.
- TP2 → ~255 GB/rank of weights ⇒ `CPU_OFFLOAD_GB ≈ 200`/worker (launcher auto-resolved TP2→200).
  Host demand 2 × 200 = 400 GB + 188.8 GiB Engram + ~78 GiB overhead ≈ **667 GiB peak > 751 GiB → OOM.**
  Floor ≈ 179/wkr; no knob makes it fit.
- **MoE H2D stream (P-B number) — ⚠️ CORRECTED 2026-12-16 (R-102): the original line dropped the
  ×40-layers factor and declared "not the bottleneck"; the UVA stream IS the bottleneck.**
  Original (wrong): "7 active experts × 3 × 2304 × 5120 ≈ 248M params/token ≈ 124 MB/token
  aggregate ≈ 62 MB/rank → ~160 tok/s ceiling". 248M params is **per layer**; per token it is
  ×40 ≈ 9.9B expert params ≈ 4.9 GB aggregate ≈ **2.2 GiB/rank**, plus ~2.0 GiB/rank of dense
  when the offloader parks dense on the host. Measured effective UVA rate ≈ **13.7–14.5 GiB/s**
  (three placements agreeing, R-101 A/B) → cap-200 ceiling ≈ 3.4 tok/s = exactly what was
  measured. See KNOWLEDGE P-B/P-K corrections + §1 (Gen4-x16 negotiated; ghost-page NUMA finding).
- **KV:** 890 B/token if the runtime uses the FP4 main-KV path [upstream] → even 1 M ctx ≈ 0.93 GB
  per sequence. **Open question:** whether vLLM v0.31.0 runs CSA2/FP4-KV natively for this arch or
  falls back to uncompressed bf16 KV (2 × 40 × 1 × 512 × 2 B ≈ 80 KB/token → 131 k ctx ≈ 10.5 GB,
  which would eat the arena). The Stage-2 log prints the KV dtype/arena — **read it back (P4) before
  raising `MAX_MODEL_LEN`**. Default start: 65536.
- Expected steady-state decode [inferred, P10]: comm-bound like the Qwen3.8 FP8 sibling (P-J:
  ~20–25 ms/token floor from host-bounce TP2 all-reduce over the silent-discard-P2P board, R-038)
  → **~20–45 tok/s at c=1 with DSpark enabled — measure, don't trust this line.** Prefill should be
  healthy (only 8 B active). Engram lookups are token-sparse → negligible per-token cost [inferred].
- Cold load [estimated]: 510 GB from ZFS at ~175–500 MB/s (trunk scrub was running 10-11/12) →
  **~20–50 min**; `--max-parallel-loading-workers 1` as always on this box.

## 3. Blockers & non-negotiable gates

1. **Weights download — DONE (NVFP4, 2026-10-17).** `nvidia/DeepSeek-V4.1-Flash-NVFP4` landed
   48/48 shards (429 GB = 399.5 GiB), index-verified. No active download.
2. **GPU window — FREE (2026-10-17).** `qwen38-fp8-seqs2-serve` exited 5 d ago; both GPUs idle.
   The exclusivity gate still runs in the launcher; stop any running peer before Stage 1.
3. **Stage 0 (PASSED 2026-10-17, NVFP4):** v0.31.0 registers `DeepseekV41ForCausalLM` +
   `DSparkV41DraftModel`; `MODELCONFIG_OK` on the NVFP4 config (quant auto-resolves to `fp8` with
   the NVFP4 expert group). Re-run via `--check` after any image change.
4. **Quant loader untested** — hybrid FP8-dense + FP4-expert (`expert_dtype: fp4`, block 32×32)
   is new; `expert_dtype` is recognized in v0.31.0's quant config utils, but the full load path is
   unexercised. Stage 1 (dummy) exercises the loader path; Stage 2 exercises real dequant. Watch
   for "unsupported quantization / shape mismatch" at model init.
5. **CSA2 backend on sm_120 untested** — v0.31.0 ships `vllm/v1/attention/backends/mla/` with
   `sparse_swa.py`, `indexer.py`, `compressor_utils.py` (CSA2-shaped), plus FlashInfer-MLA and
   Triton-MLA fallbacks; which one the selector picks on sm_120 only shows at Stage 1 backend-select.
6. **Engram placement — RESOLVED (R-044).** The 196 B Engram tables are pinned to host **separately**
   from `--cpu-offload-gb` (code: `vllm/models/deepseek_v41/nvidia/engram.py`, `cpu_offload=True`
   default; DP=1 → per-rank pinned, TP-sharded rows). The UVA offloader does NOT carry them (A5 log:
   UVA offloaded only 0.45 GiB of a 200 GB pool). mxfp4 → ≈97 GiB total. Any offload budget must
   EXCLUDE this ~97 GiB; it is a fixed extra term.
7. **Tool-call / reasoning parsers — RESOLVED 2026-12-15 (R-087).** Nightly registry keys are
   `deepseek_v41` for BOTH (`vllm/tool_parsers/__init__.py`, `vllm/reasoning/__init__.py`).
   Launcher defaults wire `--enable-auto-tool-choice --tool-call-parser deepseek_v41
   --reasoning-parser deepseek_v41` (OpenWebUI's `tool_choice:"auto"` 400s without the first two).
   Verification = post-restart tool-call smoke test (R-087 entry).

## 4. Staged plan

```bash
# Stage 0 — CPU-only, no GPU, no weights needed beyond config.json (already on disk).
bash recipe/serve-deepseek-v41-flash-nvfp4.sh --check        # [PASS 2026-10-17 00:55]

# Stage 0.5 — weights present: 48 shards + index.json, du ≈ 429 GB (the launcher's
# check_model_present "all" enforces shard count vs the index; download is resumable/hash-verified).
# [DONE 2026-10-17: 48/48, index-verified]

# Stage 1 — dummy weights. NEEDS GPUs FREE (exclusivity gate in the launcher; all peers idle 10-17).
bash recipe/serve-deepseek-v41-flash-nvfp4.sh --dummy     # then: --wait / --logs
# Watch: backend-select line (which CSA2/sparse-MLA backend on sm_120), KV dtype + arena,
# offload sizing, Engram pin (~24 GiB/rank/table), CUDA-graph capture. ~2-5 min (no disk read).
# RAM rule (R-044): no concurrent download; ZFS ARC is reclaimable (~620 GiB current) and will
# yield to the pinned pool — but confirm MemAvailable before launch and watch it during.

# Stage 2 — real load, conservative: TP2, offload 120/wkr, ctx 65k, seqs 1, eager, no spec.
bash recipe/serve-deepseek-v41-flash-nvfp4.sh --serve     # then: --wait (WAIT_TIMEOUT=3600 default)
# Gate: HTTP 200 + coherent output (P6: warmup discarded — first requests carry lazy compilation).
# Read back (P4): "GPU KV cache size" line + effective KV dtype + offload applied + 0 OOM.

# Stage 3 increments — COMPLETE 2026-12-15 (R-089…R-096). Measured results, in session order:
#   1. ENFORCE_EAGER=0 (graphs)   → 1.0× NULL — decode is stall-bound (100% util @ ~91 W; R-089).
#                                  Kept ON (verified config); set 1 for faster launches if desired.
#   2. MAX_NUM_SEQS=8             → 2.3× AGGREGATE (7.8 tok/s at cap-200; 10.6 after lever 5),
#                                  single-stream neutral (R-090).
#   3. SPEC_METHOD=dspark (3 tok) → REJECTED 0.51× — rounds ~1.13 s (3.8× a step) at 31% acceptance
#                                  (81% on greedy probes; still round-cost-bound). R-091.
#   4. KV arena 57.4→12 GiB       → placement-neutral alone (R-092) but frees ~45 GiB/card —
#                                  the PRECONDITION for lever 5.
#   5. CPU_OFFLOAD_GB 200→160→120→100 → THE WIN: caps ≥ ~138.74 (offloader natural size) inert
#                                  (R-093); below it, GPU residency at ~2 ms ITL per GiB moved per
#                                  rank: 298→260→217 ms = 1.37× single-stream (R-094/R-095).
#                                  95 rejected on VRAM margin (~9 GiB); 90 infeasible.
#   6. MAX_MODEL_LEN / interconnect → not speed levers (ctx doesn't change per-token cost);
#                                  iommu=pt already banked host-side (P2P/CUMEM verified, R-049…51).
```

## 5. Launcher reference — `recipe/serve-deepseek-v41-flash.sh` (ACTIVE, FP8; the NVFP4 launcher `serve-deepseek-v41-flash-nvfp4.sh` :8095 is retained for the untested reopen candidate)

Defaults below include the **P2.7b promoted config (R-142/R-143; R-144; validation R-145, 2026-12-21: cap 90.735 → 27 host layers + arena 3 GiB + K=16 LFU cache)** on top of P2.8/P2.7/P2 (R-131…R-139, R-122/R-124), R-105/R-102/R-101 config. Rollback: `P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374` (P2.7 K=4, margin 8.98/6.14), or `P2_CACHE_SLOTS=0 KV_CACHE_MEMORY_BYTES=4294967296 CPU_OFFLOAD_GB=87.374 P2_PATCH_FILE=$REPO_DIR/recipe/experiments/deep_gemm_moe_p2.py` (P2.8b, margin 8.51/6.04), or `P2_EXPERT_STAGING=0` (pre-P2 UVA path).

| Env | Default | Notes |
|---|---|---|
| `MODEL` | `/trunk/ai/huggingface/models/deepseek-ai/DeepSeek-V4.1-Flash-1214` | canonical archive path. **Dev/tuning: `MODEL=` override to an NVMe dev-copy** (AGENTS.md §6 SOP) — 11× faster loads; verify the copy first |
| `IMAGE` | `vllm/vllm-openai:nightly` | 0.34.1rc1.dev353, **nvcc 13.2 — CUDA ≥ 13 REQUIRED** (DeepGEMM sm_120 `#error`, R-085); cu129 family dead for this model |
| `NAME` / `PORT` | `deepseek-v41-flash-serve` / `8094` | |
| `SERVED_MODEL` | `deepseek-ai/DeepSeek-V4.1-Flash-1214` | |
| `TP` / `PP` | `2` / `1` | TP*PP must be 2; PP untested |
| `CPU_OFFLOAD_GB` | auto: **90.735 @ TP2** (440 @ TP1 — untested); promoted P2.7b 2026-12-21 (R-142/R-143) | **boundary-aware decode/residency lever (P-N + whole-param offloader):** checks budget BEFORE each param and commits whole params, so committed total = first prefix-sum ≥ cap. Per-rank MoE layer = 3.36181640625 GiB (w1 2.109375 + w1s 0.1318359375 + w2 1.0546875 + w2s 0.06591796875). Cap **90.735 → offload 90.76904296875 = 27 full layers (0–26), loading 50.5 GiB**; frees layer26's 3.3618 GiB/rank to fund the K=16 cache, costs −2.7 % single / −3.1 % c=12 alone (control R-142), net +25.0 %/+18.5 % with K=16. Previous: cap **87.374 → 87.4072265625 = 26 full layers (0–25), layer26 resident, loading 53.86 GiB** (+3.0 % single vs cap-90, R-132); cap 84.012 → 25 layers (R-134, post-deep 4.00 < 5, rejected). Ladder 200→90 = 1.52× (R-094…R-098). **Rollback to P2.7 K=4: `P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374`** |
| `CPU_OFFLOAD_PARAMS` | **`experts`** (promoted 2026-12-16, R-101) | space-separated name segments → `--cpu-offload-params` (UVA backend). dev353 lacks upstream #54610's expert-priority default (closed unmerged 2026-10-20), so the empty default fills the cap budget in declaration order — early layers' hot dense weights go host-resident (#54593). `experts` matches routed experts only (`ffn.experts.*`), NOT `ffn.shared_experts.*` — all dense/attention stays GPU-resident. **Measured @ cap-90: 196.7→103.7 ms ITL (1.90×), aggregate 11.92→15.30 @ c=8, margin improved.** `""` = restore R-098-era placement |
| `KV_CACHE_MEMORY_BYTES` | **`3221225472` (3 GiB)** — promoted 2026-12-20 (R-137/P2.7; was 4 GiB R-131/R-132) | **1,222,746 tok = 2.33× @ 512K** (≥2× gate PASS; ~6× @65k); arena shrink is decode-neutral (R-092/R-108/R-131/R-133) and funds the LFU cache margin (P2.7b K=16 cache = 3.78 GiB/rank, funded by cap 90.735). 4 GiB = 3.11× @512K (pre-P2.7). `0` = vLLM default (57 GiB arena) |
| `MAX_MODEL_LEN` | **`524288`** (promoted 2026-12-17, R-105; was 65536) | **ctx ladder 65K→256K→512K PROVEN (R-104/R-105)** — zero measured decode/TTFT cost; prefill ~1.15 ms/tok LINEAR (512K prompt ≈ 10 min TTFT); deep-context ITL = short-context ITL; needles perfect at 30/85 % of 438K. **The KV readback is ctx-dependent** — same 6 GiB arena reads back 777k@65k → 1.87M@256k → 2.45M@512k tokens (sparse-KV: bounded hot region + SWA replay; only 4 indexer layers linear) → **re-read the "Maximum concurrency" line after EVERY ctx change; never carry it across launches** (the A8 pre-computation underestimated 2.4× by carrying the 65k figure). 1M untested — readback would decide (one 1M request needs 0.74××2.45M… likely boots; NOT requested). |
| `MAX_NUM_SEQS` | `12` (promoted 2026-12-16, R-102) | admission cap; 8→12 = **+12.6 % aggregate**, single-stream unchanged, ITL(12) within 1.3 % of the union-law fit. With the promoted 4 GiB arena = 3.11× @512K (beyond full-ctx capacity KV-based admission waits gracefully). 16 rejected: +4 % extrapolated at 1.1 tok/s/stream. Per-stream at saturation under P2: ~2.08 tok/s (24.95/12) |
| `P2_EXPERT_STAGING` | **`1`** (promoted 2026-12-18, R-122/R-124) | enables bind-mount of the P2/P2.7 overlay over `.../fused_moe/experts/deep_gemm_moe.py` + `VLLM_P2_*` envs. `0` = rollback to baseline UVA in-kernel path (no mount/env). Allocates 0.63 GiB/GPU staging; with P2.7b cache margin **9.40 GiB launch / 7.00 post-deep**. Verified c=1 +31.9 %, c=12 +36.6 % (P2), +17.3 % / +7.5 % (P2.7 K=4), +25.0 % / +18.5 % (P2.7b K=16); broad accuracy 6/6 exact |
| `P2_CACHE_SLOTS` | **`16`** (promoted P2.7b 2026-12-21, R-143; power of two or 0) | per-host-layer persistent GPU LFU expert cache (16 × 8.96 MiB × 27 host layers = **3.78 GiB/rank**; was K=4 × 26 = 0.91 GiB); hits gather from HBM into staging instead of UVA, misses copy from UVA and update the cache; graph-safe Triton plan/gather/insert kernels, no host sync. `0` = pre-P2.7 behavior. K=32 (+3.73 GiB/rank) would need another funding layer (extra host layer ~−3 % drag) — untested |
| `P2_DEDUP` | `1` | graph-safe Triton unique-expert dedup (S≤72 → unique ids + local remap, 0.028 ms) before staging; required for c=12 (dedup cuts 637→430 MB at U≈48). Workload win scales with union size U (uniform U=62 predicted still ≥+20 % from copybench) |
| `P2_MAX_ROWS` / `P2_MAX_SLOTS` | `12` / `72` | gate staging to decode batches rows≤12 / rows×topk≤72; prefill (rows=8192) and >12 bypass untouched |
| `P2_COPY_MODE` / `P2_COPY_BLOCK` | `flat_i64` / `4096` | vectorized int64 flat-row Triton copy (25.6 GB/s, 91 % bulk DMA; BLOCK 1024–8192 tied ±0.1 %); `flat_i32`/`stride` are experiment fallbacks only |
| `P2_PATCH_FILE` | `$REPO_DIR/recipe/experiments/deep_gemm_moe_p27.py` | overlay source (P2 + P2.7 LFU cache); `--check` py_compiles it; missing file fails loudly unless `P2_EXPERT_STAGING=0`. Rollback to pre-P2.7: point at `deep_gemm_moe_p2.py` with `P2_CACHE_SLOTS=0` |
| `GPU_MEM_UTIL` | `0.92` | ignored when `--kv-cache-memory-bytes` is set (warns and skips profiling). Current promoted margin (P2.7b): **9.40 GiB/card launch, 7.00 post-deep** (>5 GiB watch; deep workspace ~2.5 GiB fixed). Rollback margins: P2.7 K=4 8.98/6.14, P2.8b 8.51/6.04 |
| `ENFORCE_EAGER` | `0` (graphs) | perf-neutral here (R-089); `1` = eager, faster launches |
| `SPEC_METHOD` / `SPEC_TOKENS` | `""` / `3` | **dspark REJECTED 0.51×** (R-091); `mtp` rejected for this model |
| `TOOL_CALL_PARSER` / `REASONING_PARSER` | `deepseek_v41` / `deepseek_v41` | nightly registry keys (R-087). Tool parser implies `--enable-auto-tool-choice` — OpenWebUI's `tool_choice:"auto"` requires it. `""` = disable that half |
| `NCCL_P2P_DISABLE` | `0` | iommu=pt preflight enforced (R-049/R-050 pattern) |
| `MEMSAMPLE_LOG` | `/var/tmp/v41fp8-memsample.log` | 5 s host-RAM curve on `--serve` |
| `VLLM_CACHE_HOST` | `/buffer/vllm-cache/deepseek-v41-flash` | persistent JIT/compile cache mount; **clear on image change** |
| `LOAD_FORMAT` | `auto` | **`--dummy` FORBIDDEN** (R-045/R-046: the dummy loader OOMs the host) |
| `GPU_POWER_CAP` | `250` | needs root; stays 300 W with warn-and-continue |
| `NCCL_CUMEM_HOST_ENABLE` | `auto` | probes GPU-local NUMA memory per launch |
| `BIND_HOST` / `API_KEY` | `""` / `""` | house conventions |

Fixed flags (box quirks, P3): `NCCL_P2P_DISABLE=1` (P2P writes silently discarded, R-038),
`--disable-custom-all-reduce` (sm_120), `--max-parallel-loading-workers 1`, spawn multiproc,
`SYS_PTRACE` caps, **`--init`** (R-029 zombie class — added 2026-12-17 after the R-104 `--stop`
hit a ~2-min unreaped-pid window; the NVFP4 sibling already carried it). No PLE/Qwen-specific env
(this model has no PLE table). `restart: no` always (P8).

## 6. Verdict

**PROVEN + OPTIMIZED + LONG-CONTEXT + P2-PROMOTED + P2.8b-PROMOTED + P2.7-PROMOTED + P2.7b-PROMOTED
(2026-12-14/21, R-084…R-145): the FP8 `-1214` build on `vllm/vllm-openai:nightly` is the servable
path on this box.** Verified config (now the launcher defaults): TP2, **boundary offload cap
90.735/wkr (27 full layers 0–26 offloaded = 90.77 GiB, loading 50.50 GiB) + `--cpu-offload-params
experts` + 3 GiB KV arena + seqs 12 + ctx 524288 + graphs + parsers + P2 expert-staging overlay
with P2.7b LFU cache (`P2_CACHE_SLOTS=16`, 3.78 GiB/rank)** — measured **18.61 tok/s
single-stream** at 49.45 ms ITL (R-143 2-pass mean, both passes 18.61; +25.0 % over R-139 P2.7
K=4 14.89/63.0; +29.5 % over R-142 funding control; pre-P2 9.25/103.8) and **31.79 tok/s aggregate
at c=12** (2-pass mean 31.95/31.62; ITL 368.7 ms; +18.5 % over 26.82/438.9; +22.4 % over control;
R-124 P2 23.54; pre-P2 17.23/688.3); tool calling, **parallel tool calls**, and reasoning split
verified live. **P2 mechanism:** Triton unique-expert dedup + int64 vectorized UVA→GPU staging of
only the active unique experts (25.6 GB/s = 91 % bulk DMA) into a 0.63 GiB GPU buffer, same
DeepGEMM kernels; prefill and GPU-resident layers bypass. **P2.7/P2.7b mechanism:** per-host-layer
persistent GPU LFU cache (graph-safe Triton plan/stage/insert kernels, no host sync; hits gather
from HBM into staging, misses copy from UVA and update the cache). P2.7b = K=16 × 27 host layers
= **3.78 GiB/rank** (was K=4 × 26 = 0.91 GiB), funded by moving layer26 into the host offload
(cap 87.374→90.735; the funding rung alone costs −2.7 % single / −3.1 % c=12, leaving a net
+25.0 %/+18.5 %). **Fresh profile R-140/R-141:** c=1 wall 59.59 ms, p2_stage_copy 47.28 ms =
79.3 % (c=12 119.58 = 84.2 %), copy+compute overlap 0.3 %/0.0 % — the step is a strictly serial
per-layer copy chain, so P2.6 overlap is structurally ≤~2–3 % and P3/P4 ≤2.5 % combined. **P2.8
mechanism:** UVA offloader commits whole params and checks cap before each → boundary-exact layer
placement. **Accuracy/deep:** broad deterministic 6/6 exact (token_ids bit-identical; max logprob
5.05e-5 one-ULP); 256-token deterministic **256/256 token_ids exact + logprob diff 0.0** vs valid
R-137-era reference chain (R-144 confirmatory; busy-server baseline warning); deep 306,875-tok
prefill 1.142 ms/tok, deep ITL 72.2 ms, both needles verbatim, 0 preemptions. Rollback: P2.7 K=4
= `P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374` (margin 8.98/6.14, 14.76/63.7, 26.81/438.9); P2.8b =
`P2_CACHE_SLOTS=0 KV_CACHE_MEMORY_BYTES=4294967296 CPU_OFFLOAD_GB=87.374 P2_PATCH_FILE=…p2.py`;
or `P2_EXPERT_STAGING=0` (pre-P2). **Context: 65K→256K→512K all proven (R-104/R-105) with zero
measured decode cost — prefill ~1.15 ms/tok linear (512K ≈ 10 min), deep-context ITL identical to
short-context, needle retrieval perfect at 30/85 % of 438K depth, 2×218K concurrent admitted
wait=0.** OpenWebUI: model id `deepseek-ai/DeepSeek-V4.1-Flash-1214`;
`chat_template_kwargs: {"reasoning_effort": N}` (1–100, card default 75) is the cheapest UX dial
on a thinking model. Concurrency knee measured at P2 cap-90 (R-124): 12.20 / 13.86 / 17.13 /
21.21 / 23.54 tok/s aggregate at c=1/2/4/8/12; P2.7 measured c=1 14.76 / c=12 26.81; P2.7b c=1
**18.61** / c=12 **31.79** (c=2/4/8 not re-run; expect same shape +cache gain). At 3 GiB the arena
covers **2.33 full-ctx requests @512K** and ~6× @65k. **VRAM margin 9.40 GiB/card launch, 7.00
GiB post-deep** (>5 GiB watch; deep workspace fixed ~2.5 GiB/card). **Rejected rung:** cap 84.012
+ arena 3 GiB (post-deep 4.00 GiB < 5) and pre-P2.7 K=8 (post-deep ~5.2). K=32 (+3.73 GiB/rank)
needs another funding layer (~−3 % drag) — untested.

The original "20–45 tok/s post-tuning" band was **not reached, and the reason is now measured**: decode is **host-weight-stall-bound** (R-089 — GPUs at 100 % util @ ~91 W pre-promotion, ~110 W after; UVA scattered reads run far below the P-B bulk ceiling). What moved, in measured order: **placement composition** (`--cpu-offload-params experts` — all dense/attention GPU-resident instead of the first ~23 layers' dense host-streamed per token; **1.90× single-stream**, R-101, KNOWLEDGE P-O) → **weight residency** via the offload-cap exchange (ladder 200→90: **1.52×**, ~2 ms ITL per GiB moved per rank, P-N; R-094…R-098) → **batch amortization** (2.28–2.39× at 8-way pre-promotion). What measured dead: CUDA graphs (1.0×), dspark spec decode (0.51× — **regime-conditional**; ngram/lookup retired by the same knee arithmetic, R-100), arena resize alone (placement-neutral), upstream prefetch offloader (layer-granular bulk DMA per forward = prefill/fit mechanism, not expert prefetch — R-100 source read), KV-footprint shrink (both FP4 paths kernel-gated off sm_120; the bundled FlashInfer *has* the kernels vLLM never passes → upstream issue drafted, R-100). **Hard constraint: CUDA ≥ 13 image** (DeepGEMM sm_120 `#error`, R-085) — any image swap re-runs stage 0 + that gate.

**NEXT — TP2 optimization ladders (2026-12-21, updated after P2.7b; mainline stays TP2):**
`recipe/DEEPSEEK-V41-TP2-OPTIMIZATION-PLAN.md` §2.1 captures the P2/P2.5/P2.3/P2.4/P2.8/P2.7/
P2.7-profile/P2.7b results. **P2.7b is DONE + PROMOTED (R-142/R-143; R-144; validation R-145):**
funding control cap 90.735 (27 host layers, loading 50.5 GiB) −2.7 % / −3.1 %, `P2_CACHE_SLOTS`
4→16 (3.78 GiB/rank) on top → c=1 **18.61 tok/s / 49.45 ms (+25.0 %)**, c=12 **31.79 / 368.7 ms
(+18.5 %)**, accuracy bit-exact (broad 6/6, 256-tok 256/256 logprob 0.0 vs valid chain, deep
needles), margin **9.40/7.00 GiB**. **P2.7 fresh profile DONE (R-140/R-141; evidence
`evidence/v41-p27-profile/`):** copy 79.3 % c=1 / 84.2 % c=12 wall, overlap 0.3 %/0.0 %
(dependency-bound), K=4 hit ~20–25 %. **P2.6 closed by dependency analysis** (realistic ≤~2–3 %:
only FC1/act behind w2 copy; cross-layer prefetch router-blocked). **P3/P4 re-ranked negligible
(≤2.5 % combined).** History: **P2.7 K=4 DONE + PROMOTED (R-137/R-138; R-139)** (14.76/63.7,
26.81, margin 8.98/6.14), **P2.8/P1 DONE (R-131…R-134; R-136)** (b promoted, d rejected), **P2.5/
P2.3/P2.4** (copy chain was 84.8 % at 27 layers; U law; copy tuning NEGATIVE/NULL), **P0 (R-111/
R-113)**, **P2 (R-114…R-124)**. **Next candidate: K=32** (needs +3.73 GiB/rank and another
funding layer ~−3 % drag; predicted cache win must beat ~3 % and keep post-deep ≥5 GiB — untested).

Remaining structural swings (expected-payoff order): **cap-floor re-check under the new placement** (cap-85 predicts ~6 GiB margin — thin vs the 5 GiB watch rule; user call; use P1 boundary-aware ladder instead of blind cap drop), **regime B for this family** (KT-class CPU-expert execution — the yuzuri stack proves it works for `deepseek_v41` + Engram at 57 tok/s on 2×16 GB cards, P12-barred as a serving path; P-K's GLM 2.4× suggests ~20+ tok/s here if it ever becomes servable), **upstream KV-layout wiring** (if the filed issue moves, the arena shrinks and the ladder gets room), and **sub-Q8 quantization** (P12-blocked absent an explicit user amendment — unsloth's UD-Q2_K_XL rung retains ~99.8 % on their 6-bench average and would cut the streamed expert bytes ~40 %). The residency ladder at declaration-order placement is **exhausted** (R-098); under experts-only placement its floor has moved (margin improved ~1.1 GiB) — re-walk only with the watch rule in hand.

*Survey note (2026-12-16; vendor/community claims — unverified, not ledger data):* **Basalt**
(github.com/jesdga95/basalt, MIT; a Blackwell-sm_120-specialized **fork of Strata**
(github.com/Niko1221/Strata), kernels adapted from Infernix/NInfer) productizes exactly the levers
missing here: dynamic expert **tiering** (VRAM→peer GPU→RAM, `resident-experts`), **predictive
prefetch** of expert layers 1–2 tokens ahead over async DMA, **mixed-bitrate per-expert quant**
(STQ-Trellis 1.5–4.0 bpw, supported for this model incl. 2-GPU split/peer), and **DSpark
drafter-by-default for DeepSeek-V4.1-Flash**. Basalt community-reported 80.2 tok/s on
DeepSeek-V4.1-Flash (4× RTX 5090, 945 W, third-party packs — 1017 revision) is not comparable to
our 2× RTX PRO 5000 + official checkpoint, but it independently corroborates our cost model:
residency + fewer bytes + cheap-step spec decode multiply (our dspark 0.51× rejection is
**regime-conditional** — it fails because steps cost 1.13 s in a stall-bound stack, not because
the method is wrong). Hardware here is Basalt-compatible (sm_120 ✓, driver 595 ≥ R580 ✓, CUDA 13 ✓)
but engine + packs are third-party artifacts → **P12 path = study/port, not adopt**: read Basalt's
expert-management source, check vLLM upstream for offloaded-MoE prefetch issues, file ours with the
P-N exchange-rate data. Sources: basaltllm.com · stratallm.org (affiliate-heavy; engine real,
numbers marketing) · both GitHub repos (verified live, stars/commits checked 2026-12-16).
