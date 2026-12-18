# DeepSeek-V4.1-Flash TP2 optimization plan — next ladders on the 2-card box

Date: 2026-12-18
Status: **PRIORITIZED NEXT WORK — proposed, not started.** Mainline stays on proven TP2
`recipe/serve-deepseek-v41-flash.sh` (port `:8094`): `TP2`, `MAX_MODEL_LEN=524288`,
`CPU_OFFLOAD_GB=90` + `CPU_OFFLOAD_PARAMS=experts`, `KV_CACHE_MEMORY_BYTES=6 GiB`,
`MAX_NUM_SEQS=12`, graphs/parsers; measured **9.25 tok/s single (ITL 103.8 ms), 17.23 tok/s
aggregate @ c=12, prefill ~1.15 ms/tok linear to 438K+** (R-105/R-102/R-101).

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
| **P0** | **Profile one TP2 decode round** | low (one profiled run, no config change) | Split 103.8 ms into UVA H2D wait, all-reduce wait, Engram/logits all-gathers, attention/indexer, MoE compute; choose P1–P4 from evidence | `RUN-LOG` entry; component breakdown table |
| **P1** | **Offload tensor-boundary cap + KV arena squeeze** | low-medium | Free VRAM/margin without tensor-granularity waste: arena 6→4→**3 GiB** (maybe 2 only if readback≥1×) + cap cuts chosen at cumulative tensor boundaries (not arbitrary 90→88); expected a few % (not 10%) | 512K KV readback ≥1× (prefer ≥2×), post-deep margin ≥5 GiB, c1/c12 no regression |
| **P2** | **Host→GPU expert stream: packing / async prefetch / hot-expert cache** | medium-high implementation | Attack the 53%→100% bulk bandwidth gap; target the only credible ≥10% single-stream gain on 2 cards; also check routing skew for hot-set caching | profile proves UVA H2D stream is dominant; packed/prefetch prototype correct + measured; memory margin safe |
| **P3** | **Engram/logits collectives + replicated work** | low-medium | SM120 falls back from SM80/90 Lamport side-by-side all-gather; 2 Engram layers do hash-head + `wkv` gathers; logits gathered every step. Replicate `wkv` (~150 MiB/rank) to drop one gather/layer, test over-gather/faster P2P gather/overlap; defer heavy indexer/compressor sharding | profile shows collective share worth attacking; correctness + c1/c12 measurement |
| **P4** | **Attention/kernel leftovers** | medium-high | Port/mimic SM100 fused WO-A/RopeQuant for SM120 or optimize indexer/compressor; only if P0 shows attention/indexer is a real fraction of ITL | profile evidence; avoid kernel work for <5% potential |

### P0 — FIRST: instrument one TP2 decode round (no flag change)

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

Expected: P1 alone likely a few percent; it is a cheap way to fund/validate P2 experiments and
find whether boundary-aware cap choice beats E2b's +1%. Do not push cap blindly to 84 without
the arena margin math.

### P2 — Attack the UVA expert stream gap (highest potential payoff)

Evidence to start from: effective UVA decode stream ~13.7–14.5 GiB/s vs 27.5 GB/s bulk pinned
H2D; per-rank active expert bytes ~1.45 GB/token (TP2); ~2× headroom. Padding/weight-loading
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
- [ ] P0: run a profiled decode step on canonical config (dev-copy window), append `RUN-LOG`
      entry with component breakdown; choose P1/P2/P3 focus from data.
- [ ] P1: arena 4→3 GiB (if not already 4) → measure readback/margin; compute offload tensor
      boundary caps from offloader source → run next cap boundary step.
- [ ] P2: microbenchmark UVA copy path + routing skew check; decide packed/prefetch prototype.
- [ ] P3: only if profile justifies; try replicated Engram `wkv` and/or gather kernel.
- [ ] Promote only measured wins to canonical launcher defaults; update recipe §0/§6,
      catalog, KNOWLEDGE, PROJECT-TODOS, RUN-LOG; restore `:8094` after every experiment window.
