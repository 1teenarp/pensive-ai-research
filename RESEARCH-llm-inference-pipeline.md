# LLM Inference Pipeline — Research: paths & techniques at every stage

Compiled 2026-12-16. A synthesis layer over this repo's evidence: **KNOWLEDGE.md** (durable facts),
**RUN-LOG.md** (the attempt ledger, R-001…R-099), the per-model recipes, and primary-source study of
third-party engines (**Strata**, **Basalt**) plus the Unsloth quant ladder and the KTransformers
path. Purpose: one document that maps every high-level path and technique at each stage of the
LLM inference pipeline, says what *this box measured*, and points at what is worth porting or
testing next.

**Evidence tags** (house discipline, P10):
- `[measured]` — measured on pensive, ledger reference given. Estimates are labelled as estimates.
- `[vendor]` — third-party-reported (Strata/Basalt/Unsloth docs, sites, community tables). Not
  verified here; directionally useful, numerically untrusted.
- `[upstream]` — from docs/source of a runtime or library, unverified on this box.
- `[inferred]` — reasoned, untested.

**P12 frame**: serving here = official images + vendor-published weights only. Third-party engines
and packs are **study sources**, not serving paths. The sanctioned move (P12 precedent: the GLM
NoPE vendor-fork case) is *extract the method → port to our own image or file upstream → record
provenance*. Section 6 lists the candidates.

---

## 1. The pipeline map

| # | Stage | The question it answers | Biggest measured lever on this box |
|---|---|---|---|
| A | Acquisition & storage | Where do bytes live; how fast can they be read | NVMe dev-copy: loads 66→~20 min (R-088) |
| B | Weight loading & placement | How weights get into the memory hierarchy at start | Load-time placement is fixed by `--cpu-offload-gb` (R-092/R-093) |
| C | Memory hierarchy & residency | Which tier holds what while serving | **Placement composition** (`--cpu-offload-params experts`: all dense GPU-resident): 1.90× single-stream (R-101, P-O); offload-cap↔residency exchange: 1.52× (R-094…R-098, P-N) |
| D | Compute & kernels | What executes the math, and what toolchain it needs | CUDA ≥ 13 gate for DeepGEMM sm_120 (R-085); graphs = 1.0× here (R-089) |
| E | Prefill | How the prompt is read | Chunking, prompt-skip, prefix caching, prefetch overlap `[vendor]` |
| F | Batching & scheduling | How concurrent requests share a step | seqs=8 → 2.3× aggregate `[measured R-090/R-096]` |
| G | Speculative decoding | How one step emits several tokens | Rejected on stall-bound steps: 0.51× `[measured R-091]` — regime-conditional |
| H | Parallelism & interconnect | How work splits across GPUs/hosts | `iommu=pt` P2P: 3.7× collective bandwidth (R-049/R-050) |
| I | Quantization & quality | What the bytes cost in accuracy | Official = lossless ceiling; sub-Q8 = P12-gated |
| J | Serving surface | How clients drive the engine | Parsers, parallel tool calls, reasoning effort (R-087/R-091) |
| K | Diagnostics & method | How we know any of the above | E2 forensics; spin signatures; exchange-rate method |

Stages A–K below. Each: **the problem → the technique space (what exists, who uses it) → what we
measured here → open questions.**

---

## 2. Stage A — Acquisition & storage

**Problem:** a 763 B MoE checkpoint is 380–510 GB; where it lives decides load time and every
offload calculation.

**Technique space:**
- *Archive volume*: this box's `/trunk/ai` = single-HDD ZFS pool "lake" (~250 MiB/s sequential
  ceiling, shared by all readers). Fine for cold storage; slow for repeated loads. `[measured]`
- *NVMe dev-copy* (SOP, AGENTS.md §6): for recipes needing repeated reloads, `rsync -a` the
  weights to local NVMe once and run attempts with a `MODEL=` override. Measured here: 510 GB at
  286 MB/s (~33 min), then **weight loads 2596 s → 154–238 s (11×)**; launch cycle 66 → ~20 min.
  Verify before trusting: per-file size+path fingerprint **and** sampled shard md5s (first/
  middle/last). Delete after user confirmation. `[measured R-088/R-096…R-098]`
- *Download integrity*: resumable + hash-verified fetchers (B1); completion = shard count + total
  bytes, not "the command exited". Re-release repos can be proven weight-identical in seconds
  (shard byte-sizes + config diff + index `total_size`) — R-084's `-1214` check avoided a full
  re-intake. `[measured]`
- *Third-party packs* `[vendor]`: Strata/Basalt/Unsloth distribute GGUF/pack quants (233–514 GB
  for this model); Basalt converts from Unsloth GGUFs **or builds "native" packs bit-for-bit from
  the official release**. P12 bars these as serving paths; they remain quantization-ladder
  references (Stage I).
- *Storage tiers below RAM*: Strata runs experts from SSD mmap with `MADV_SEQUENTIAL` read-ahead —
  without it, page-fault storms (1.35 M major faults/turn vs 115 K with) made turns 3× slower.
  Basalt's guidance: machines whose RAM holds most experts (~320 GB+) keep the NVFP4 pack fast;
  below that, SSD-resident experts collapse decode (their measured example: 2.8 tok/s). Our box's
  1 TB RAM makes the SSD tier irrelevant for experts — and our `/trunk` HDD would make it
  pathological. `[vendor]`

**Open:** ZFS ARC as a *deliberate* read-cache for repeated loads (it yielded 479→38 GiB under
pinned load, R-085/R-086 — reclaimable, not protective).

---

## 3. Stage B — Weight loading & placement

**Problem:** how the hierarchy gets filled at start — and the fact that most engines **freeze
placement at load time**.

**Technique space:**
- *vLLM `--cpu-offload-gb` (regime A)*: the UVA offloader takes `min(cap, offloadable)`.
  Measured semantics (R-093): natural offloadable size ~138.74 GiB/worker for this model at TP2;
  caps above that are **inert**; caps below force the difference GPU-resident at load. Read
  `Total CPU offloaded parameters` + `Model loading took X GiB` to know where you are.
  `[measured]`
- *KV arena sizing is separate and downstream*: `--kv-cache-memory-bytes` shrinks the arena but
  **never moves weights** (R-092) — it only buys VRAM headroom for a deeper cap cut (the coupled
  sequence, R-097/R-098). Size the arena to worst-case concurrency (seqs × ctx), not to capacity.
- *Loader path hazards*: multi-pass reads are normal (the "100%" placement bar is not done; the
  disk keeps saturating ~45 min after it on HDD — R-085); `--load-format dummy` **materializes and
  OOMs** on offloaded MoE here (R-045/R-046 — dummy-forbidden for this model);
  `--max-parallel-loading-workers` is a silent no-op on these builds. `[measured]`
- *Third-party engines* `[vendor]`: Basalt deals experts "in routing order" at start into
  homes (VRAM) → RAM tier (most-routed first) → file, with a published start line
  (`expert homes of 384 per layer: ...`); Strata copies profile-ranked experts into RAM/VRAM at
  start and *adapts during serving* (Stage C). Neither freezes placement — that adaptivity is the
  core architectural difference from vLLM's regime A.
- *Engram/embedding tables*: vLLM pins 188.8 GiB in host RAM outside the offload cap (fp8+ue8m0
  at runtime even when the checkpoint is mxfp4) `[measured R-085/R-086]`. Basalt offers
  `--ple-io direct` (read rows from the pack, **zero RAM**) or `--ple-io ram` (staged,
  hugetlb-backed, locked) `[vendor]`; Unsloth mmaps engram from SSD by default `[vendor]`.
  Our nightly exposes `EngramConfig(disk_offload=...)` — untested here; a RAM-headroom lever,
  not a speed lever (RAM reads beat SSD row reads).

**Open:** does vLLM's placement respond to *runtime* pressure at all (it didn't in R-092), or is
load-time the only point? (Evidence so far: load-time only.)

---

## 4. Stage C — Memory hierarchy & residency (the decisive stage on this box)

**Problem:** weights ≫ VRAM. Everything else is downstream of which tier each byte lives in.

**The two regimes** (P-K, generalized):
- **Regime A — GPU computes, weights stream** (vLLM `--cpu-offload-gb`/UVA): host-resident weights
  are fetched per token. Measured cost model (R-089/R-090): decode GPUs sit at **100 % util @
  ~91 W** — SMs spinning on memory stalls, not computing. The P-B bulk-H2D ceiling over-predicts
  by ~50× because UVA expert fetch is *scattered small reads* (~0.2 GB/s effective). Launch-side
  tuning is dead here (graphs: 1.0×, R-089).
- **Regime B — CPU computes experts, GPU does attention** (KTransformers; Strata's "processor
  works on them at the same time as the graphics card"): moves cost to host DRAM bandwidth + CPU
  GEMM. Measured on GLM-5.3-Flash: **5.81 vs 2.4–2.5 tok/s** (R-027, ~2.4× — P-K). AVX2-only GEMM
  runs ~50 % of the DRAM ceiling; this box's EPYC 7663 has no AMX. Strata's tuning surface for
  regime B `[vendor]`: `--pcie-frac` (copy-to-GPU vs compute-on-CPU split of misses — a
  fast-PCIe/slow-CPU ratio knob), `--pool-workers` (fewer can win on E-core CPUs), adaptive tier
  rates (`--adapt-every/swaps/decay`), zero-copy compute straight from page-cache-mapped experts
  (`STRATA_COLD_OVERLAP`), and router-predicted blob prefetch with a decode-window gate
  (`STRATA_IO_PREFETCH`, hysteresis 0.55/0.65).

**The residency exchange (P-N, the law this box measured):** below the offloader's natural size,
`--cpu-offload-gb` is a **VRAM↔host-stream exchange rate** — ~2 ms ITL per GiB moved per rank,
linear down to the margin floor: ladder 200→120→100→95→90 = 298→196 ms (**1.52×**,
3.4→5.09 tok/s; aggregate 7.8→11.6). Sequence: shrink arena → cut cap below `min(cap,
offloadable)` → stop at ~10–15 GiB margin → re-measure aggregate. Settle with a **watch rule**
(overnight VRAM creep +2.1 GiB/18 h observed; back off if margin <5 GiB). `[measured
R-092…R-098]`

**Adaptive expert caching (the third-party answer to static placement)** `[vendor]`:
- Strata: VRAM expert cache "fills the rest of VRAM with the most-used experts, keeps learning
  which while you use it"; LRU swaps per window (`--adapt-*`), profile-ranked homes
  (`make_profile.py` from `--dump-routing` traces), learned profiles **saved across restarts**;
  "More VRAM matters more than a faster GPU: every extra GB holds ~700 more experts."
- Basalt: homes/copies/slots per card, "slots follow routing" (LRU victim on either card),
  file-resident experts become a RAM-tier cache miss path with **CPU/GPU overlap** (CPU computes
  RAM-resident experts while file experts are read; `TIER final: N experts read into the RAM tier`).
- KV-vs-expert VRAM contention is *managed dynamically* in both: Strata `--kv-grow` (KV occupies
  VRAM only for cells requests reach; expert cache gives slots back as contexts grow) and
  `--kv-streaming` (KV in RAM, hot part in VRAM, freeing experts); Basalt's elastic KV pool with
  `kv_room_wanted`/`kv_room_take` (caches yield to experts and vice versa) and conversation
  parking (idle slots' KV → RAM tier → disk). **vLLM has none of this**: the arena is static after
  init — which is exactly why R-092's "arena shrink doesn't move weights" hurt, and why the
  exchange law had to be walked manually.

**Engram/n-gram tables**: sparse row access makes them the most streamable component (few rows per
token). Unsloth: SSD mmap, no RAM/VRAM. Basalt: direct row reads (no RAM) or staged-RAM with huge
pages. Ours: fully pinned (188.8 GiB) — safe but the largest single non-weight host consumer.

**Open questions:**
1. **KV footprint gap**: vLLM's `fp8_ds_mla` measured ~8.5 KB/token here (6 GiB arena = 777,527
   tokens) vs the vendor's native FP4-KV spec ~890 B/token and Basalt's 920 B/position `[vendor]`.
   ~9× more KV than the architecture needs → if vLLM's sparse-KV path ever stores at native
   footprint, the arena shrinks ~9× and the residency ladder has room for several more steps.
   (Recipe §2b flagged this; R-085/R-086 confirmed `fp8_ds_mla` selection but not the footprint.)
2. Would an LRU expert cache inside vLLM's regime A beat static residency on *mixed* workloads
   (our probes are uniform; real OpenWebUI traffic is not)?
3. Regime B for *this* model: KT support for `deepseek_v41` + Engram is unproven; P-K's 2.4× was
   GLM. The catalog keeps it as the standing reopen candidate.

---

## 5. Stage D — Compute & kernels

**Problem:** the same math runs through different toolchains, and the toolchain gates what loads.

- **Toolkit gates are structural, not tunable** (P-H shape): DeepGEMM's sm_120 kernels
  `#error "require CUDA 13.0 or newer"` — the cu129 image family is dead for this model on this
  GPU, and the gate fires at the **first forward** (profile_run), i.e. after a full weight load
  (R-085). The 10-second pre-check: `nvcc --version` in the image + grep vendored headers for
  `#error`. "Proven" stage-0 images prove *registration*, not *kernel toolchain compatibility*.
- **JIT everywhere**: DeepGEMM (nvcc JIT, cache at `/root/.cache/vllm/deep_gemm`), TileLang (mHC
  kernels, ~12–30 s each), FlashInfer autotune, torch inductor. Persistent cache mounts cut
  restart warmup (our `/buffer/vllm-cache` mount; Strata/Basalt ship prebuilt kernels instead —
  Basalt is C++/CUDA with runtime cuBLAS, no Python JIT).
- **Format changes speed structurally** (P-E): FP8 batch-1 grouped-MoE ran ~3.4× slower than NVFP4
  on this box at identical comm settings. Expert format is a decode-speed knob, not just a
  footprint knob.
- **Graphs vs eager is workload-dependent**: on comm/launch-bound models graphs gave ~4× (Qwen
  siblings, R-073); on this stall-bound model, **1.0×** (R-089 — capture verified, ITL unchanged).
  The E2 discriminator: GPU util at low power during decode = stall-bound = graphs/compile/AR
  micro-tuning are dead ends; residency and batching are the levers.
- **Attention backends**: MLA family selects on capability + shape (P-H): `fp8_ds_mla` requires
  `qk_rope_head_dim == 64` (DeepSeek ✓, GLM NoPE ✗ — P-A/R-014); CSA2 selects
  `FLASHINFER_MLA_SPARSE_DSV41` + FP8 indexer cache on sm_120 ✓ (R-085/R-086).
- **sm_120 specialization is a real product differentiator** `[vendor]`: Basalt's entire identity
  is "own sm120 optimizations + NVFP4 for Blackwell" (community-quoted), kernels adapted from
  Infernix/NInfer; its measured family is 62–65 tok/s plain / up to 82.6 with drafting on a
  ~260 GB IQ1_M pack (400 W+180 W cards, 121 GiB RAM) — vs our 5.09 tok/s on the 475 GiB official
  checkpoint. The delta is packs (bytes) + tiering + drafting + engine, not one trick.

**Open:** which of Basalt's kernel-level wins (NVFP4 tcgen05 paths? their MoE tile kernels?) are
extractable into vLLM's sm_120 path vs inherent to a purpose-built engine.

---

## 6. Stage E — Prefill

**Problem:** prompt ingestion speed and its memory behavior at long context.

- **Chunking**: Strata 8,192-token chunks with PCIe-overlapped expert streaming ("the experts of
  the next layer stream to the GPU over PCIe while the current layer's attention runs"); Basalt
  16,384-token chunks halved to fit, with prompt workspaces lending/borrowing tier slots by
  prompt length. vLLM: chunked prefill on by default in V1. `[vendor/measured]`
- **Prompt-skip / early-exit**: Basalt stops rows >2,668 positions from the read's end at layer
  20 by default ("the math is the same; rounding differs") — a lossy-but-declared prefill speedup.
  Strata's CED-style siblings exist in our own history (Qwen3.8 CED R-0xx). `[vendor]`
- **Prefix caching**: Basalt "a next turn that starts with the held tokens reads only the new
  tail" (`pp=N/M` in the done line); Strata keeps conversations and reports fresh-token prompt
  speed. vLLM: APC on by default. `[vendor/measured]`
- **Host-aware prefill planning** (Strata, `[vendor]`): when the page cache is smaller than the
  expert file set, a planner picks chunk size + ring from RAM copy, leftover cache, drive class
  and PCIe link ("chunk 8192 -> 3840 ..."). Nobody does this in vLLM.
- **Multi-card prefill sharing**: Basalt split-mode `PeerShare` borrows the idle partner GPU for
  prompts ≥128 tokens (gains scale with host DRAM + PCIe bandwidth); Strata `--prefill-pipe`
  keeps split cards reading concurrently. Our TP2 prefill has no such asymmetry handling (both
  cards work every chunk — TP's strength is decode amortization, not prefill scaling).
- Measured here: TTFT ~2.7–2.8 s at 65k-ctx config for short prompts (R-086/R-096/R-098);
  prefill was never the bottleneck for this model (8 B active prefill params per the card).

**Open:** long-context (≥128K) prefill behavior of our config is unmeasured; the KV footprint gap
(Stage C open #1) bites hardest here.

---

## 7. Stage F — Batching & scheduling

**Problem:** how concurrency shares a step — and the law that decides whether it pays.

- **The expert-union law** `[measured R-090 + vendor Basalt]`: R rows touch
  `E·(1−(1−k/E)^R)` distinct experts per layer (Basalt's formula; k of E experts per row). For
  this model (k=6, E=384): 1 row → 6, 8 rows → ≤48 (with overlap). Consequences measured here:
  8-way aggregate scaled **2.28–2.31×** (not 8×) because per-step time grew ~3.4× with the union.
- **Regime-dependence of batching** (the subtlety both sources agree on, from opposite sides):
  - *Streamed/compute-once experts (our regime A)*: the batch's expert lookup is shared — "each
    distinct expert computed once over the rows that routed to it" (Basalt) — so per-token cost
    falls with batch. **Batching pays: 2.3× measured.**
  - *CPU-computed experts (regime B / Basalt's RAM+file tier)*: "a batch costs close to linear in
    its slots where most routed pairs land in RAM" — Basalt's DeepSeek page says batching can be
    **slower than windows in turn** when most experts are RAM/file-resident. Strata's R-028-style
    GLM measurements (+21 % at 4×, P-L) show the same fingerprint. **Batching barely pays.**
  - `[measured/vendor]` — this box's regime A sits in the first case; a regime-B port would flip
    the batching economics.
- **Per-slot drafting under batch** (Basalt `[vendor]`): each slot drafts its own window; a
  calibrated cost model prices each draft row by acceptance chance vs the round's measured cost;
  low-value drafts pruned to one row/slot; high-confidence drafts kept in one unsplit batch
  window; >8 slots, the 64-row cap trims drafts.
- **Graphs per composition** (Basalt): one CUDA graph per (sessions × row-count) composition, LRU
  cache (16–128/slot) — how a batching engine keeps replay viable when window shapes vary.
- **Determinism caveat**: batched ≠ solo bits when experts straddle tiers ("a request's tokens
  are not the same alone and batched" — Basalt; "different RAM tier size can change the text" —
  Basalt DeepSeek page; Strata: CPU rounds 1-token vs multi-token expert groups differently,
  `STRATA_IQ_MT_MIN=1` for reproducibility at −1–3 %). vLLM's continuous batching has the same
  class of caveat for MoE. **Batching is a throughput lever with a (small) determinism tax.**
- Measured here: `MAX_NUM_SEQS=8` default (R-090/R-096); single-stream neutral; KV headroom
  11.86×–112× depending on arena — admission was never the constraint.

**Open:** the 2/4/8 knee for this model at the cap-90 config (R-090 measured at cap-200);
per-slot-vs-batch determinism on our stack.

---

## 8. Stage G — Speculative decoding

**Problem:** one step, several tokens — when does it actually pay?

- **The economics** (our measurement, R-091): effective speed = accepted tokens ÷ round cost.
  dspark on this stack: rounds ~1.13 s (3.8× a 298 ms step — draft passes + batch-verify re-pay
  the streaming toll, union grows), acceptance 31 % (temp 1.0) / 81 % (greedy) → 0.51×. Raising
  `num_speculative_tokens` makes it worse (draft cost ~linear in K, acceptance sublinear).
  **On stall-bound steps, spec decode is structurally negative.** `[measured]`
- **When it flips positive** `[vendor, mechanism-consistent]`: Basalt ships DSpark **on by
  default** for this exact model and measures plain 62–65 tok/s → `--spec 3` 82.6 code / 78.1
  conv / 69.6 prose (1.96–2.64 tokens/window) — because their block draft costs **1.4 ms** (VRAM-
  resident drafter with 32-of-128 experts per stage, profile-ranked) and their steps are cheap.
  Strata: MTP 1.6–1.8× + prompt-lookup "only where measured acceptance and cost say it pays"
  (code edits +6–11 %). Unsloth: DSpark 1.3–1.5× on 1017 with a separately trained drafter.
  **The method is sound; the regime decides.** Our 0.51× is regime-conditional, not a verdict on
  dspark.
- **The calibrated window policy** (Basalt `include/basalt/spec/draft_policy.hpp`, read 2026-12-16)
  — the most sophisticated artifact found this survey `[vendor/source]`:
  - Expected-committed-tokens-per-**millisecond** selection, learned online: EMA of committed
    tokens per window size; acceptance rates binned by the drafter's *stated* per-token chances
    (decayed counts, stated chance as prior); round costs = measured times per window size
    (scale × base(size), unmeasured sizes inferred from recent ones or a prior shape).
  - Lookup/suffix drafter competes with MTP on the same currency (takes over only when it beats
    MTP by a 3 % margin; learned 4-bucket match-length acceptance).
  - `may_verify()`: **early-stops drafting** when the remaining drafts cannot pay for any window.
  - "A row costs what it costs on this machine (more distinct experts on the CPU with every row
    where RAM holds many), so a window grows only where its drafts pay" — the cost model is
    explicitly regime-aware.
  - **This is the design vLLM's fixed `num_speculative_tokens` lacks.** It is portable as an
    idea (measure round times per window size online; select the window by expected tokens/ms;
    prune drafts by calibrated acceptance) without any third-party code.
- **Drafter provenance matters**: Basalt's DSpark drafter for DeepSeek comes from the **official
  release's `mtp.*` shards (44–46 of 48)** — the same in-checkpoint draft we tested (0.51× here).
  Strata's Qwen drafter is the model's own MTP layer (~0.7–1 GiB VRAM, droppable to free expert
  cache); prompt-lookup needs no weights at all. Unsloth's 1.3–1.5× used a separately trained
  +8 GB drafter (P12-barred as a serving path).
- **Draft-vocab subsets** (Strata `[vendor]`): the draft head proposes from a language subset
  (English ~110 MiB less VRAM, +1–2 %; CJK keeps full vocab). Measured on an **RTX PRO 5000** —
  our GPU family: e.g. Russian 180→227.6 tok/s with a cyrillic subset. A VRAM-for-acceptance
  trade no vLLM knob exposes.

**Open:** re-test dspark **after** any regime change that cheapens steps (deeper residency,
regime-B port); prototype the calibrated-window idea against vLLM upstream; ngram/lookup drafting
(zero-weight spec decode) is untested on this stack.

---

## 9. Stage H — Parallelism & interconnect

**Problem:** how two (or five) GPUs split the work — and what the interconnect charges for it.

- **vLLM TP2 on this box**: needs `iommu=pt` for P2P (R-049/R-050: NCCL P2P/CUMEM, 19.7–19.8 GB/s
  busbw = 3.7–3.8× the SHM host-bounce path; small-message latency flat ~48 µs @8K). Without it,
  P2P writes silently corrupt — the launcher preflight now refuses `NCCL_P2P_DISABLE=0` without
  `iommu=pt` on the cmdline. `--disable-custom-all-reduce` stays: the sm_120 CUSTOM-AR error is
  **arch-blocked even with iommu=pt** (R-053). GPU→NUMA mapping changed after the board
  replacement (GPU0→node 3, GPU1→node 2) — probe, never trust docs (P1). `[measured]`
- **The third-party alternatives** `[vendor]`: Basalt refuses `tensor` mode with its expert modes
  and offers instead — **`split`** (2 symmetric cards: layer cut at auto boundaries, each card
  runs its own expert tier over one shared CPU pool, drafter placed on the better-balanced card;
  "best for two symmetric smaller cards") and **`peer`** (up to 5 cards: each peer holds experts
  no other card has, computes its experts + prompt chunks over its own PCIe link; "best for
  asymmetric pairs or 3+ cards"). Strata: layer split with `--prefill-pipe` and per-link rate
  balancing for prompts.
- **Our symmetric 2× RTX PRO 5000 pair is Basalt's `split` case** — PP-style layer split with
  per-card expert tiers, which vLLM also supports (`--pipeline-parallel-size 2`) but which is
  untested for this model (PP>1 guards elsewhere on this box: PLE CPU-offload refuses PP>1;
  this model has no PLE, but Engram pinning + PP is unproven). TP wins when collectives are cheap
  (post-iommu=pt they are, for small messages); split/PP wins when per-card expert residency
  beats sharding. **Open:** TP2 vs PP2/split for this model at the cap-90 config.
- **Cross-card expert placement**: Basalt peer mode puts each expert on exactly one card and
  routes fetches over the peer's link "priced from each card's link and SM clock" — expert
  *aware* topology, not tensor *blind* sharding. vLLM's EP (`--enable-expert-parallel`) is the
  closest analog; untested for this model (AGENTS.md: needs >2 GPUs to pay off typically).

---

## 10. Stage I — Quantization & quality

**Problem:** bytes vs accuracy — and who is allowed to supply the bytes.

- **The official checkpoint is the lossless ceiling**: DeepSeek-V4.1-Flash = MXFP4 experts
  (bit-for-bit) + MXFP8 Engram + FP8 dense + BF16 remainder ≈ 475 GiB. Unsloth's lossless
  verification table confirms their Q8/BF16 GGUFs reconstruct it exactly; their Q4 keeps experts
  MXFP4 (so **Q4 ≈ Q8 in size** — experts dominate and are already 4-bit). `[vendor/measured-identity]`
- **The ladder below Q4** (Unsloth 1214, `[vendor]`, their 6-bench averages vs Q8 reference
  87.68): UD-Q2_K_XL 334.8 GB → 87.49 (**99.8 % retention**); UD-IQ2_XXS 300.5 → 86.63;
  UD-IQ1_M 250.4 → 85.55; UD-IQ1_S 233.0 → 83.53 (95 %). Their KLD/top-1 tables per task area;
  caveat they document: **lower quants think longer** (higher reasoning budget needed).
- **Per-expert mixed bitrate** (Basalt STQ-Trellis v8, `[vendor]`): each routed expert quantized
  individually between 1.50–4.00 bpw on a Q8_0 trunk, Q6_K head, Q5_K engram (disk-read), Q8_0
  drafter — "lower KLD at matched size" vs uniform quants; 1017 packs at 254–279 GiB disk /
  121–146 GiB loaded. The finest-grained size/quality dial seen in this survey.
- **Quality is placement-dependent** (honest caveat from both engines): with experts straddling
  VRAM/RAM/file tiers, output bits can depend on *where an expert ran* (GPU vs CPU rounding,
  activation order) — Basalt documents KLD 0.01 for CPU-vs-GPU expert rounding and "a different
  RAM tier size can change the text"; Strata: temp-0 answers can shift with drafting/cache state
  (mitigation: multi-token kernels everywhere, −1–3 %). **Residency tuning is not bit-neutral on
  tiered engines**; on vLLM regime A (all experts computed on GPU, wherever stored) placement
  changes should be bit-stable — unverified, flag if it matters.
- **P12**: sub-Q8 quants, STQ packs, GGUFs = third-party artifacts → not serving paths absent an
  explicit user amendment. The user's stated floor (2026-12-15): "nothing below Q8." The
  UD-Q2_K_XL rung (99.8 % retention, ~40 % fewer expert bytes) is the one that would most directly
  speed up *our* stall-bound decode (stream bytes ∝ expert bytes) — held in reserve for an
  explicit amendment. `[measured-diagnosis + vendor-quality-data]`

---

## 11. Stage J — Serving surface

**Problem:** the client-facing contract — parsers, tools, reasoning, APIs.

- **vLLM on this box** `[measured R-087/R-091/R-096]`: `--tool-call-parser deepseek_v41` +
  `--reasoning-parser deepseek_v41` (nightly registry keys); `--enable-auto-tool-choice` is
  mandatory for OpenWebUI's `tool_choice:"auto"`; **parallel tool calls verified** (4 well-formed
  calls in one response — the 1214 headline feature); reasoning splits into `reasoning`/
  `reasoning_content` instead of leaking into content; `reasoning_effort` 1–100 + `enable_thinking`
  supported via the shipped `chat_template.jinja` → `chat_template_kwargs` (the cheapest UX dial
  on a thinking model; card default 75; DeepSeek sampling rec: temp 1.0, top_p 1.0, no top-k/min-p).
- **Structured output**: Basalt "blocks malformed JSON while it generates" (grammar-constrained
  decoding); Strata ships `tool_call_recovery` (reads malformed tool calls from prose/alternate
  tags: 98.3 % vs 92.9 % on their corpus). vLLM has xgrammar-guided decoding — different mechanism
  (prevention vs recovery); both worth knowing.
- **API surface**: both third-party engines speak OpenAI **and** Anthropic APIs on one port, with
  per-slot status endpoints, Prometheus metrics **using vLLM's metric names** (drop-in dashboards),
  vram/unload control endpoints, and MCP servers. Strata's reasoning-budget aliases span providers
  (`thinking_token_budget` vLLM / `thinking_budget` Qwen / `thinking_budget_tokens` llama.cpp) —
  a portability lesson for our OpenWebUI guidance.
- **Lifecycle/VRAM sharing** `[vendor]`: idle-unload, lazy start, `before_load` hooks, elastic
  VRAM (`POST /v1/vram` shrinks the expert cache between requests in 512 MiB segments — serve
  while giving the card back to a desktop), saved expert profiles across restarts. vLLM's
  equivalent surface is thinner (no elastic VRAM; containers are all-or-nothing here).
- **Operational traps found in the wild** (Strata docs, transferable): Windows Task Scheduler
  throttling cut expert load 28× (0.05 vs 1.42 GiB/s) until priority+privilege were fixed;
  Windows sysmem-fallback silently pages an oversized expert cache (speed collapse, normal-looking
  start); WSL pins ~1 GB only (no KV streaming). On Linux: large pages need `SeLockMemory` +
  re-logon. `[vendor]`

---

## 12. Stage K — Diagnostics & method

**Problem:** knowing which stage actually binds — the meta-skill this repo is built on.

- **The E2 rule-in/rule-out table** (AGENTS.md §8) + the signatures discovered here:
  - **100 % GPU util @ ~⅓ idle power during decode = spin/stall** (R-089) — launch-side levers
    are dead; residency/batching live.
  - **`ps %CPU` is a lifetime average** — instantaneous deltas (`/proc/pid/stat` utime) or
    container stats only (R-088 session).
  - **Disk saturation ≠ stuck**: the placement bar said 100 % while the loader kept reading for
    45 min (R-085); judge load health by read counters + Shmem curve, not the bar.
  - **memsample curves are the evidence** for host-RAM behavior (ramp → plateau → collapse);
    the 786 GiB plateau was found this way after October's "no plateau" fear. `[measured]`
- **The exchange-rate method** (P-N): identify the knob's *semantics* before walking it
  (`min(cap, offloadable)` — read the log line that reveals the natural size), move one step, read
  the placement readback (`Model loading took X GiB`), then measure tokens. Three of the five
  ladder steps were predicted within 1 % before measuring. `[measured]`
- **Counter-first benchmarking** (E1): server counters (ITL sum/count, spec_decode_*,
  generation_tokens_total) over wall-clock impressions; warmup discarded (P6); windowed evidence,
  never lifetime counters (P5).
- **Critique of vendor benchmarks** (this survey): Basalt's engine comparison measures the
  **first request after load, no warm-up** (compile-inclusive — the opposite of P6; fair across
  engines only if all behave alike); Strata's site tables are marketing-adjacent (affiliate links,
  "not affiliated" hub) while the repos are real and large (64.4k / 7.5k stars, verified);
  Basalt's own table ranks Strata *below* it — internally consistent, still vendor-reported.
  **None of these numbers enter the ledger; they orient, they do not decide.** `[method note]`
- **Infra forensics that paid off here**: `docker rm -f`'s exit status is untrustworthy in both
  directions on 786-GiB-pinned containers (immediate error, kill lands 20–25 min later — R-088);
  post-launch verification must check container *identity* (CreatedAt/Cmd), because a surviving
  old container makes `--wait` a false positive; never edit a launcher while one of its background
  verbs is executing (R-091 process note).

---

## 13. Cross-cutting laws (the compressed version)

1. **Placement is king** (Stages B/C): on host-resident-weight models, which tier a byte lives in
   dominates every execution-side knob. Measure residency first (P-N exchange).
2. **Stall-bound decode signature**: 100 % util @ low power → residency/batching only; graphs,
   compile, AR micro-tuning measure ~1.0× (R-089).
3. **The P-B ceiling is a bulk-transfer law**: scattered UVA expert reads run ~0.2 GB/s effective —
   bulk H2D numbers over-predict by ~50× (P-K refinement).
4. **Batching pays when experts are computed-once-shared (streamed/GPU), and barely pays when
   experts are computed per-row on CPU**: union law `E(1−(1−k/E)^R)` + regime decides (R-090 vs
   Basalt's MoE caveat vs R-028).
5. **Spec decode is regime-conditional**: accepted-tokens ÷ round-cost; round cost scales with the
   streaming toll on stall-bound stacks → 0.51× here (R-091), 1.96–2.64 tok/window on cheap-step
   engines `[vendor]`. Calibrated window policies (acceptance-binned, cost-measured) are the
   state of the art in design.
6. **Caps are ceilings, not targets**: `min(cap, offloadable)` semantics; read the offloader's
   actual size before doing pool arithmetic (R-093).
7. **Toolkit gates are structural**: JIT kernel libraries carry `#error` compatibility floors that
   fire at first forward — check `nvcc` + headers before any load (R-085, P-H).
8. **Residency-first hardware philosophy**: "every extra GB holds ~700 more experts; every expert
   on the GPU is one the CPU does not have to compute" (Strata) — consistent with our exchange
   rate: VRAM bytes are the scarcest resource in the hierarchy.
9. **Placement-dependent nondeterminism is real on tiered engines** (CPU-vs-GPU expert rounding);
   regime A should be bit-stable — verify before claiming.
10. **The progress bar is not the work**: multi-pass loads, post-bar processing, and delayed
    kills all hide behind "100 %" / "running" (R-085/R-088). Verify effects (P4), with identity.

---

## 14. Decision tree — "a big MoE that doesn't fit in VRAM on pensive"

```
1. Toolkit gate first (10 s): does the model's kernel stack need a CUDA/toolkit floor the image
   lacks? (nvcc --version + grep vendored headers for #error)  → R-085
2. Fit math on live state (B3): on-disk bytes vs usable VRAM vs RAM+ARC; Engram-style fixed pins
   accounted separately.
3. Regime choice:
   a. vLLM regime A (default): TP first; shrink KV arena to worst-case concurrency (seqs×ctx);
      walk --cpu-offload-gb below the offloader's natural size (~2 ms/GiB/rank, P-N) to the
      ~10 GiB margin floor; settle with a watch rule; THEN fix placement composition
      (--cpu-offload-params experts — 1.90×, P-O, R-101).  → 9.26 tok/s single, 15.3 aggregate
      here (post-R-101; was 5.09/11.6 at declaration-order placement)
   b. Regime B (KT/Strata-class): CPU-computed experts; wins when the PCIe stream is the wall
      (P-K: 2.4× on GLM). Needs runtime support for the arch — check before promising.
   c. Third-party engine (Basalt/Strata): P12-barred as a serving path; study source, port
      methods (§6 below). Hardware-compatible here (sm_120, driver ≥R580, CUDA 13) — noted,
      not adopted.
4. Execution levers in measured payoff order for regime A: **placement composition
   (`--cpu-offload-params experts` — 1.90×, R-101, P-O)** > residency ladder (1.52×) > seqs
   (2.3× agg pre-promotion; knee measured R-100) > graphs (1.0× here) > spec decode (negative
   until steps are cheap — every drafter family, R-091/R-100) > AR/compile micro-tuning.
5. Client surface: parsers at launch (startup-only args — a missed parser costs a full reload,
   R-087); reasoning_effort as the UX dial; parallel tool calls where the model supports them.
6. Diagnostics throughout: E2 table, spin signature, memsample curves, counter-first E1.
```

---

## 15. P12-compliant adoption roadmap (study → port → file)

Ranked by expected payoff for this box, all within "official image + vendor weights":

> **Status update 2026-12-16 (R-100/R-101 session)** — items executed, in order:
> **#1 KV footprint: CLOSED as a local knob, REFRAMED as an integration gap.** Both FP4 paths
> raise on sm_120 by explicit gate (`nvfp4_ds_mla`: "FlashMLA decodes only on SM100";
> `indexer_kv_dtype='mxfp4'`: "sm_120 (consumer Blackwell) … not supported") — but the bundled
> FlashInfer 0.7.4 *ships* the sm120 DSV4_1 kernels (`_sparse_mla_sm120`, `ue8m0_g32`,
> `extra_fp4`, `cake_sparse_mla_dsv41_mixed`) and vLLM passes only `pow2_fp32`; SGLang PR
> #45851 is the wiring precedent. Issue drafted (`evidence/upstream-issue-drafts-v41-sm120.md`),
> filing pending user decision. The arena-shrink-funds-more-cap-steps payoff therefore does not
> exist on this box today.
> **#2 Expert prefetch: NOT what upstream ships.** dev353's prefetch offloader (#29941/#51710
> lineage) is layer-granular whole-tensor DMA per forward — re-streams all 384 experts/token
> (decode disaster), a prefill/fit mechanism. No router-aware expert prefetch exists upstream;
> #66368 (EPLB residency, +5% theirs) + #57794 (no-lookahead argument) are the direction.
> Became comment material for #54593 instead.
> **#2b NEW — placement semantics (#54593): the session's biggest win, CONFIRMED (R-101).** Our
> build fills the cap budget in declaration order (attn-before-ffn per layer, layers 0→N; #54610
> closed **unmerged** 2026-10-20), so at cap-90 the earliest layers' *hot dense* weights were
> host-resident and re-streamed every token. `--cpu-offload-params experts` at the identical cap:
> **ITL 196.7→103.7 ms (1.90× single-stream), aggregate 11.92→15.30 @ c=8, margin improved**
> (GPU slice 51.34→50.56 GiB/rank — totals barely moved; composition did). Promoted to launcher
> default; KNOWLEDGE §2 + **P-O**. Their B70 reference point (2.6×) is the same mechanism.
> **#3 Spec decode: retired by arithmetic.** The R-100 knee curve (ITL 196.7/284.8/429.1/661.4 ms
> at c=1/2/4/8) prices ngram/lookup verification at c=K+1 steps before acceptance — prose
> acceptance lands ≤ baseline, consistent with R-091's structural verdict for every drafter
> family. Not run; the knee data bounds it.
> **#5 PP/split-vs-TP: retired by analysis + P-I.** Streaming bytes are identical under PP2
> (half the layers × full experts = half the experts × all layers), P2P collectives are already
> cheap post-`iommu=pt`, and P-I says PP never helps batch-1 decode. No experiment.
> **#6 Engram disk_offload:** still untested; RAM-headroom lever only (MemAvail 333 GiB — no
> pressure). Deferred.
> **Stage-F knee (open since R-090): CLOSED** — at cap-90 default placement the marginal aggregate
> gain decays +1.9→+1.1→+0.7 tok/s per 4 streams; after the R-101 placement fix + R-102's
> `MAX_NUM_SEQS` 8→12 the knee reads 9.25/10.87/12.37/15.30/**17.23** tok/s at c=1/2/4/8/12 with
> ITL ∝ rows^0.77 verified to c=12 — 12 = the arena's full-context capacity (11.86× @ 65k).
> **Post-script 2026-12-16 evening (R-102/R-103):** seqs=12 promoted (+12.6 % aggregate);
> cap-85 skipped on re-computed math (~+5 %: experts-only placement halves the exchange rate —
> moved bytes are pure experts, ~1.6 % touched per token); **"unattributed Shmem" solved =
> driver-held ghost pages (~361 GiB), NUMA placement uncontrolled (node 0 holds ~TP1's whole
> footprint)**; **PCIe = Gen4 x16 under load, bulk pinned 27.5 GB/s vs UVA stream ~14.7 → ~2×
> headroom**, NUMA-preferred-entrypoint experiment documented as the next candidate; P-B/P-K
> byte-miscount corrections filed; **vllm#75012 + #54593 comment posted** (user-approved).
> **Stage-C open #3 (KT regime B): evidence upgraded** — yuzuri-deepseek-v4.1-flash-1017
> (SGLang+kt-kernel, AVX2 MXFP4 experts, engram-from-disk, 1M ctx) reports 57 tok/s on 2×16 GB
> cards; P12-barred, kt-kernel patches offered upstream (KT #2276); standing reopen.

1. **KV footprint investigation** (Stage C open #1): determine why vLLM's sparse-KV arena costs
   ~8.5 KB/token vs the ~890 B/token native spec — if the FP4-KV path can be enabled/fixed, the
   arena shrinks ~9× and funds several more residency-ladder steps (or far longer context).
   *Action: read the backend's KV-size math in nightly source; compare `fp8_ds_mla` vs a
   `deepseek_v41`-native path; file upstream if it's a gap.*
2. **Expert prefetch/overlap for regime A**: Basalt/Strata both overlap next-layer expert fetch
   with current-layer compute (and Strata gates router-predicted file prefetch by measured payoff).
   vLLM's UVA offloader fetches on demand. *Action: study Basalt's tier/prefetch source; check
   vLLM upstream issues for offloaded-MoE prefetch; file with our exchange-rate + stall-signature
   data (they make the case concretely).*
3. **Calibrated spec-decode window policy** (Stage G): port the *idea* of `draft_policy.hpp`
   (measured round-time cost per window size × acceptance-binned expected tokens → adaptive
   `num_speculative_tokens`, with early-stop pruning) into vLLM's dspark path — or at minimum,
   re-test dspark with tokens=2 after any residency gain, and test ngram/lookup drafting
   (zero-weight) which sidesteps draft-streaming cost entirely.
4. **Elastic KV↔weight VRAM contention** (Stage C): Strata's `--kv-grow` / Basalt's pool
   negotiation are the design pattern for "arena gives room to weights when contexts are short."
   Today's manual ladder (arena shrink + cap walk) is the static version. *Upstream RFC material.*
5. **PP/split-vs-TP for symmetric pairs** (Stage H): untested here for this model; Basalt's
   split mode is the existence proof that per-card expert tiers + layer cut can beat tensor
   sharding on 2 symmetric cards. *Action: one PP2 experiment on the NVMe dev-copy.*
6. **Engram disk_offload test**: flip `EngramConfig(disk_offload=True)` — frees 188.8 GiB of
   pinned host RAM (headroom, not speed) and would matter if we ever move to smaller-RAM boxes.
7. **Draft-vocab subsets / profile-ranked expert homes**: no vLLM analog; record as design ideas
   for any future custom runtime work.

**Source map for further reading** (all fetched 2026-12-16): Basalt `docs/models/deepseek41.md`
(packs, memory tiers, drafting economics, MoE batching caveat), `docs/architecture/batching.md`
(union law, elastic KV pool, lossless-identity contract), `include/basalt/spec/draft_policy.hpp`
(calibrated window policy); Strata `docs/HOW_IT_WORKS.md` (tier architecture), `docs/DETAILS.md`
(speed tables, file-tier prefetch, kv-grow, draft-vocab, calibration); Unsloth
`deepseek-v4.1-flash` doc page (quant ladder + KLD tables + engram-on-SSD). Repos verified live:
github.com/jesdga95/basalt (7.5k★, MIT, fork of Strata; kernels adapted from Infernix/NInfer),
github.com/Niko1221/Strata (64.4k★, MIT).

---

## 16. Our own evidence base (quick index)

| Topic | Ledger / doc |
|---|---|
| This model: intake → reopen → stage 2 → optimization → ladder | R-042…R-048 (Oct), R-084…R-098 (Dec), `recipe/DEEPSEEK-V41-FLASH-RECIPE.md` |
| Residency exchange law | KNOWLEDGE **P-N**; R-092…R-098 |
| Stall-bound signature / graphs null | KNOWLEDGE **P-K refinement**; R-089 |
| Batching union scaling | R-090/R-096; Basalt batching.md cross-ref |
| Spec-decode regime-conditionality | R-091; R-020/R-027/R-028 (GLM regime A/B) |
| Toolkit gate | R-085; KNOWLEDGE §2/§3 |
| CUDA-13/CUDA-12 image matrix, nightly facts | KNOWLEDGE §2 |
| NVMe dev-copy SOP | AGENTS.md §6; R-088 |
| Interconnect (iommu=pt, P2P, custom-AR arch-block) | R-049…R-053; KNOWLEDGE §1 |
| KV-dtype-selects-kernel | KNOWLEDGE **P-A**; R-014 |
| Capability gates in backend selectors | KNOWLEDGE **P-H**; R-015 |

*Compiled from: RUN-LOG R-084…R-098 (2026-12-14/15/16 sessions), KNOWLEDGE.md, the DeepSeek
recipe, and primary-source reads of Basalt/Strata/Unsloth documentation (2026-12-16). Vendor
numbers are tagged `[vendor]` throughout and are not measurements of this box.*
