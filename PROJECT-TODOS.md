# PROJECT TODOs

Tracked tasks for this build. Primary groups: **A. Model serving / RAM+VRAM offload**, and **B. Stability / power-trip (currently stashed)**.
Related live detail lives in `README-ramoffload-research.md` (offload research/empirical) and `power-trip-diagnosis.md` (power fault).

---

## A. Model serving — RAM+VRAM offload

### A1. Prove offload on a supported model — ✅ DONE (2026-09-04)
**Result:** Qwen3.5-397B-A17B-NVFP4 served end-to-end on 1 GPU via
`vllm serve --tensor-parallel-size 1 --cpu-offload-gb 200 --quantization modelopt_fp4` (vLLM 0.27.1).
`/v1/models` up on `:8081`; coherent text generated. **~1 token/s**, bottleneck = RAM→GPU PCIe H2D ~10 GB/s (see README §11).
- Working flags: `--cpu-offload-gb 200 --gpu-memory-utilization 0.80 --max-model-len 2048 --max-num-seqs 1 --enforce-eager` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- (OOM'd at `--cpu-offload-gb 170` because resident weights + KV left no headroom.)

### A2. Diagnose the 2-GPU NCCL hang — ✅ ROOT-CAUSED + FIXED (2026-09-05)
**Root cause:** the two GPUs sit on **different NUMA nodes** (GPU0→NUMA3, GPU1→NUMA0) with only a
`SYS` (PCIe + SMP/QPI) connection and **no NVLink**. NCCL's topology detection selects **`P2P/CUMEM`
direct channels**, which hang on this cross-NUMA/no-NVLink link — `init_process_group` succeeds but
`all_reduce` never completes (watchdog timeout, threads 100%).
- **Test:** minimal `torch.distributed.init_process_group` + `all_reduce` on 2 GPUs with `NCCL_DEBUG=INFO`.
  Confirmed: default → `Channel 00/0 : 0->1 via P2P/CUMEM` then `all_reduce` hangs.
- **Fix (verified):** `NCCL_P2P_DISABLE=1` → NCCL falls back to the **Socket** path over the host
  interconnect; `all_reduce OK` on both ranks. (Migration path: GPUs on same NUMA node / NVLink/SLI.)
- Result: used TP2 successfully on `Qwen3.8-Flash-Next-NVFP4` (got past distributed init to weight-load).
  See `power-trip-instances.md` Instance 2 (the run then died on the memory power-trip, not NCCL).
- Confirmed also: SymmMemCommunicator unavailable (sm_120/Blackwell); vLLM falls back to CUSTOM/PYNCCL all-reduce.
- **Deeper mechanism found 2026-09-24** (KNOWLEDGE §1, `evidence/p2p-probe-2026-09-24/`): the hang is
  a *symptom*, not the fault. Peer writes on this box are **silently discarded** — `canAccessPeer`
  returns True, `cudaMemcpyPeer` returns success, and the data arrives as all zeros. NCCL hangs only
  because the flag it spins on is one of those discarded writes; it is the **loud** failure mode.
  That makes `NCCL_P2P_DISABLE=1` a **correctness** guard, not a perf workaround — never lift it to
  test throughput. The migration path noted above is now tracked as A4.5.

### A3. Keep debugging GLM-5.2 NVFP4 — PENDING
Get past the SGLang NVFP4 fused-MoE loader shape mismatch (`3072 vs 6144` in `_load_w13`) and/or find a working vLLM sparse-MLA backend on Blackwell.
- Flags to try: `--fp4-gemm-runner-backend` variants, disable fused MoE load, `--moe-dense-tp-size`, `--ep-size`/`--tp-size` combos, alternate `--quantization` (`nvidia_fp4`/`modelopt`), `--weight-loader-disable-mmap`.
- Note: vLLM has no sparse+MLA attention backend for sm_120 here (`compute capability not supported`); vendor-proven path is SGLang `dev-glm52-nvfp4`.
- Bleeding-edge checkpoint; deprioritize if it blocks.

### A4. Decode-throughput optimization — Qwen3.8-Flash-Next-FP8 (Recipe C) — OPENED 2026-09-16
Live baseline (server as configured 2026-09-16): ~20.8 tok/s @ seqs=1, MTP accept 55.9 % (~3.2 tok/round),
bottleneck = TP2 host-bounce collectives (~104 blocking all-reduces/round; 99 % util @ ~100 W spin —
KNOWLEDGE §1). Est. gains below are estimates (P10) — measure each. Rules: one variable per attempt (P2),
fork the launcher (`serve-qwen38-flash-next-fp8-<variant>.sh`) instead of mutating the proven one,
`--check`/`--dummy` first (P7), RUN-LOG entry per attempt (P9).

- **A4.0 · Full-ctx concurrency campaign — IN PROGRESS (opened 2026-10-09, R-039).** Original plan
  was KV-quant (fp8 → 4 seqs) — **retired the same day**: the model's QSA class hard-requires a bf16
  main KV cache (`qsa.py:187`, dead-end recorded in R-039 + catalog). Concurrency at full 262k ctx
  now comes from the bf16 arena ceiling: readback 580,063 tok = 2.21× → **seqs=2 is the ceiling**
  without further offload.
  - **Step 1 (PASSED 2026-10-10 02:20, R-041):** `serve-qwen38-flash-next-fp8-seqs2.sh` — ONE
    variable vs Recipe C: `MAX_NUM_SEQS` 1→2, full ctx, bf16 KV. Stage 2 real load READY (attempt 1
    interrupted at 77 s by accidental host reset — reset-pin 0x00010800, no memory-fault evidence).
    KV readback 580,063 tok = 2.21×, 0 preemptions, coherence OK. **Bench: c=1 25.0–25.2 tok/s;
    c=2 aggregate 25.8 (FLAT), per-req ~13.7 (halved).** → seqs=2 is a concurrency/capacity win,
    NOT a throughput win; the comm-amortization lever is falsified on this box (KNOWLEDGE P-J,
    corrected). Keep as opt-in config for concurrent 262k sessions; not a faster default.
  - **Step 2 (ON HOLD):** `CPU_OFFLOAD_GB` 8→16/worker to grow the arena toward seqs 3–4 — now known
    to buy only *more concurrent, slower* full-ctx slots (no aggregate gain, P-J corrected) plus
    slower H2D decode (P10: measure). One variable. **Worth it only if the target workload actually
    runs ≥3 concurrent 262k sessions — user decision (target workload).**
  - A4.1 (shorter-ctx concurrency) remains the alternative when 262k isn't actually needed.
  - **Open (user decision, deferred 2026-10-10):** target-workload question — running config stays
    seqs=2 on port 8092 (`qwen38-fp8-seqs2-serve`) for now. If the real job turns out to be
    single-stream, restart the proven `serve-qwen38-flash-next-fp8.sh` (seqs=1) and close A4.0 at
    Step 1; if it runs concurrent full-ctx sessions, seqs=2 is the config and Step 2 remains an
    optional capacity buy.

- **A4.1 · Concurrency at shorter ctx — do first (env-only).** `MAX_MODEL_LEN=65536 MAX_NUM_SEQS=4`
  on a restart (needs a window; current server stays as-is until then). Expected 2–4× *aggregate*
  via P-J amortization; KV fits (4×65k ≪ 580k pool). Sweep concurrency 1/2/4 with representative
  agent prompts; report per-client latency alongside aggregate. **Gate first:** confirm tailnet
  clients tolerate 65k max ctx (target-workload question — ask user).
- **A4.2 · NCCL socket-path tuning — second attempt.** `NCCL_NSOCKS_PERTHREAD` /
  `NCCL_SOCKET_NTHREADS` raises + pin each worker to its GPU-local NUMA node; est. 10–30 % (inferred,
  untested). Re-verify topology after RMA DIMMs land (node 3 memory interacts).
- **A4.3 · Newer-vLLM probe.** Does a current build get CUSTOM all-reduce or symm-mem working on
  sm_120 (both fail in today's build — §1)? Retest `SPEC_TOKENS=5` too (§3: ceiling was image-specific).
  `--check` → `--dummy` first; retire the whole path fast if the selector already says no (R-015 rule).
- **A4.4 · `iommu=pt` host change — needs USER decision + reboot window** (§1). Demoted
  2026-09-24, then **partially reinstated the same day** by the data-integrity probe (KNOWLEDGE §1 +
  `evidence/p2p-probe-2026-09-24/`). The demotion assumed P2P was *structurally* impossible, but that
  was **inferred from topology and never tested** — `iommu=pt` has still never been tried on this
  host. What the probe did establish: peer writes are **silently discarded** (all zeros, no error at
  any layer), AMD-Vi is in `Translated` mode, and the **root cause was not reached** (ACS / AtomicOp
  bits need root). So this is **untested lever (a)**, not ruled out.
  - **Cheap pre-step, no reboot:** `sudo lspci -vvv -s 00:01.1 | grep -E 'ACSCap|ACSCtl|AtomicOp'`
    (and `c0:03.1`). An `ACSCtl: … RequestRedirect+` / `UpstreamForwarding+` would explain the dropped
    writes and is what justifies booking the reboot window.
  - Then: GRUB flag → reboot → `journalctl -k | grep 'Default domain type'` (expect `Passthrough`) →
    re-run `evidence/p2p-probe-2026-09-24/` and **gate on payload, not bandwidth**.
  - **Ceiling if it works:** fallback measures **8.0 GB/s** busbw; a working P2P path is bounded by
    the Gen3 x16 link at ~13–14 GB/s → **~1.7× on comm bandwidth**, and end-to-end decode gain is a
    *fraction* of that since comm is not the whole round. So the old 1.5–2.5× estimate was optimistic
    as a decode figure but not absurd as a comm one — treat it as ~1.7× comm, unquantified decode.
    ⚠️ Do **not** cite the probe's 13.89 GB/s peer-copy figure as evidence of a working path: that
    measurement was dropped writes moving zero bytes (KNOWLEDGE §1).

- **A4.5 · Re-slot both GPUs onto one root complex — needs USER decision + physical access.**
  `[new 2026-09-24]` Untested lever (b). Moving both GPUs under one root complex would remove the
  Infinity-Fabric crossing entirely. **⚠️ CORRECTED 2026-09-25 — this is not a free-slot move.** The
  first draft of this item claimed `0000:c0` "exposes five x16 root ports (`c1`–`c5`)"; it conflated
  *PCIe root ports* with *available expansion slots*. All five are populated by onboard devices:
  `c1`/`c2` = Intel I226-V NICs, `c3`/`c4` = NVMe, `c5` = GPU1. Root complex `0000:00` likewise
  exposes only `00:01.1` (GPU0). **So there may be no pair of physical x16 slots sharing a root
  complex on this board at all** — that is a board-layout question, not a configuration one.
  **Do first (free, no downtime):** read the H12D-8D manual / block diagram and establish whether any
  two x16 slots share a root complex. If not, this lever is dead and lever (a) + A4.6 are all that
  remain. If yes: move → `nvidia-smi topo -m` (expect `PHB`/`NODE` instead of `SYS`) → re-run the
  probe, gating on payload.

- **A4.6 · Lift the PCIe Gen3 cap — BIOS, needs USER decision + reboot window.** `[measured
  2026-09-24]` Both GPU root ports advertise `max_link_speed` **8.0 GT/s** while the cards advertise
  32.0 GT/s and EPYC Milan is Gen4-capable — platform-level (BIOS setting or slot/riser wiring),
  not GPU silicon (KNOWLEDGE §1). This throttles the host-bounced collective path **and** H2D offload
  — both things every TP2 decode round depends on — so it **pays off even if P2P is never revived**,
  which makes it the best expected-value of the three host changes. Look for a "PCIe Link Speed" /
  "Gen Speed" option on the GPU slots; measure `nccl-tests` all_reduce_perf + an H2D benchmark
  before/after. Resizable BAR is already fully on (BAR1 = 64 GB both cards) — not a factor.
- **Ruled out — do not re-attempt:** TP2→PP2 (vLLM PLE guard, KNOWLEDGE §2; and batch-1 bubble
  kills it anyway, P-I). CPU side is not a bottleneck (~3 cores of 56).

### A6. Serve GLM-5.3-Flash (zai FP8) via KTransformers CPU-experts — ✅ STAGE 2 SERVING @ 5.81 tok/s, ctx 501025, long-prompt path proven (R-031, 2026-10-01)
**Why:** R-020's 2.4–2.5 tok/s is structurally comm-bound (TP2 host-bounce collectives + per-token
H2D expert stream). KTransformers moves the 305 GB of routed experts into host RAM where they
**execute on the CPU** (kt-kernel, AVX2 variant — this EPYC has no AVX-512/AMX); GPU0 does
attention/dense/shared; TP1 → zero all-reduces. P10 estimate: 3–12 tok/s.
- **Done:** image `pensive/glm53-kt:latest` (kt-kernel + sglang-kt 0.7.0.post4 from official PyPI
  wheels, `recipe/Dockerfile.glm53-kt`); launcher `recipe/serve-glm-53-flash-kt.sh`
  (`--check` → `--smoke` → `--serve`, port 8093); recipe `GLM-53-FLASH-KT-RECIPE.md`;
  `--check` PASSED (R-022).
  - **AVX2 FP8 expert path: RESOLVED** — all 42 layers create `AVX2_FP8_MOE_TP 0..3` pools
    (R-024/025/026); the tutorial's "AVX-512" line was conservative.
  - **sm_120 DSA/KDA attention: RESOLVED at init** — sglang-kt logs `GPU profile=blackwell_fp8`,
    `NSA dispatcher=trtllm … on SM86/SM89/SM120`, `arch=compute_120a`.
  - **Image toolchain: RESOLVED** — the `-base` image lacked `cc` (R-024), `python3-dev`/`Python.h`
    (R-025) and `nvcc` (R-026); each died at CUDA-graph capture JIT. Now `devel` base +
    `build-essential` + `python3-dev`.
- **Done (R-027):** `--smoke` passed — READY ~27 min, correctness probes pass (arithmetic + factual),
  **5.81 tok/s steady** (2.4× vLLM baseline).
- **Done (R-028):** concurrency sweep (N=1/2/4) — per-request 5.81→3.23→1.76 tok/s, aggregate
  5.83→6.48→7.05 tok/s. Sublinear: shared DRAM expert-stream bound; concurrency not the lever.
  Container left at `MAX_RUNNING_REQUESTS=4`.
- **Done (R-029):** Stage 2 `--serve` at CTX=501025 (tutorial-validated full context; ONE variable
  vs R-028). Fixed user's client `400 Bad Request` (was the 8192 ctx cap on max_tokens). READY
  ~21 min; probes pass; `max_model_len` 501025 confirmed.
- **Done (R-030→R-031):** A user's "very long prompt" crashed the R-029 server (exit 137, host fine)
  with `RuntimeError: KT shared-memory NUMA setup failed`. Root cause was NOT NUMA — the
  layerwise-prefill CPU-expert path lazily dlopens `libnuma.so.1`, which the image lacked.
  Fix: `+libnuma1` in `Dockerfile.glm53-kt` (image now `3cf104f7ddcb`) + a 5 s in-image
  `ctypes.CDLL("libnuma.so.1")` gate in `--check`. Regression-tested the exact crash path:
  3442-token prompt → HTTP 200, clean prefill+decode (prefill ~10.6 tok/s first-use). A second 400
  class (client `reasoning_effort:"max"`) documented in KNOWLEDGE §5 — client must use low/medium/high.
- **Open:** GPU-expert residency for short prompts (raise `KT_GPU_PREFILL_THRESHOLD`), threadpool
  sweep (`KT_THREADPOOL` 4→8/16, `KT_CPUINFER` 56→48), MOE_INT8 A/B.
- **Fallbacks:** `KT_METHOD=MOE_INT8` (AMD-BLIS source build + `convert_cpu_weights.py
  --quant-method moe_int8`; P12-clean) → `KT_METHOD=LLAMAFILE` + unsloth GGUF (**third-party quant —
  explicit user OK required, P12**).
- **P12 exception on record:** user-directed 2026-09-30 (third-party runtime, official wheels, our
  image, vendor weights). Provenance in recipe §0 + KNOWLEDGE.md §2.

### A5. Serve GLM-5.3-Flash-NVFP4 on the ported NoPE image — ✅ SERVED 2026-09-24 (RUN-LOG R-020)
Blocker R-014/R-015 lifted in software: `pensive/glm53-flash:nope-sm120-617d0cc` (vendor-fork base +
Apache-2.0 `glm53_sparse_mla` plugin, RUN-LOG R-016, recipe §0). `--check` green. Launcher defaults
set to the shipped code's limits: `KV_CACHE_DTYPE=bfloat16` (never `auto` — R-017), `BLOCK_SIZE=256`
(R-018), `ENFORCE_EAGER=1` (CG `NEVER`), plugin gate on. Sequence executed: `--dummy` **PASSED**
(R-019, READY 1537 s) → `--serve` **PASSED** (R-020, READY 2637 s; correctness probe: coherent
output, no silent garbage) → measured steady **~2.4–2.5 tok/s, comm-bound** (TP2 host-bounce +
eager + no MTP + 32 GB/wkr offload).
- **Open / next:** stage-3 increments — **MTP first** (`SPEC_CONFIG` `num_speculative_tokens=2`,
  expect ~2.5–3× on a comm-bound box per P-J), then a `VLLM_TORCH_PROFILER_DIR` round to split one
  decode round (NCCL-wait vs kernel vs H2D-gather); fp8-KV and CUDA-graph support only after the
  plugin's README-vs-code claims are tested, one variable each.

### A7. GLM-5.3-Flash-NVFP4 on the NEW board: rebuild + P2P re-baseline — OPENED 2026-10-06 (R-037)
The 2.4–2.5 tok/s baseline was measured with the old board's mandatory host-bounce NCCL path.
The new board same-NUMAs both GPUs and reports `topo -p2p r/w/wr` OK — but per A2/KNOWLEDGE §1,
driver-level OK proved compatible with silent data loss last time, so re-validation is gated on the
integrity probe, not the flag. Steps (recipe §4 "Stage 3-NB", one variable each):
1. **Rebuild `pensive/glm53-flash:nope-sm120-617d0cc`** (lost in the OS reinstall; CPU-only):
   vendor tree re-fetched @ `617d0cc` via jsDelivr to `~/Workspace/vendor/glm53-flash-vllm-gb10-617d0cc`
   (github egress broken 2026-10-06); base tag confirmed live on Docker Hub. Then `--check`.
2. ~~`bash recipe/nccl-comm-bench.sh both`~~ **DONE 2026-10-23 (R-049/R-050)** — after the user
   added `iommu=pt`: integrity gate PASSED (first correct peer writes ever recorded here), NCCL
   selects `P2P/CUMEM`, busbw@256M 19.7–19.8 GB/s ≈ 3.7–3.8× the SHM-off path; legacy `P2P/IPC`
   also CORRECT. Small-message latency (~48 µs @8K) FLAT → bandwidth-only win. The BIOS settings
   change alone did NOT fix it (R-049). H2D/PCIe Gen4-vs-Gen5 under load still unmeasured.
3. ~~`--dummy` with `NCCL_P2P_DISABLE=0` → `--serve` A/B → then `CUSTOM_ALL_REDUCE=1`~~
   **DONE 2026-10-23 (R-051/R-052/R-053/R-054).** Dummy PASSED (first P2P-on model load, KV
   readback identical); serve A/B: 22.7–30.1 tok/s vs the 20.6–25.2 band → **decode unchanged —
   FP8 decode is kernel-bound (batch-1 MoE), not comm-bound** (~104 ARs × ~48 µs ≈ 5 ms floor vs
   ~35–48 ms/round measured). TTFT ref ~1.7 s @ ~4.4k tok (same-boot reference, no baseline).
   `CUSTOM_ALL_REDUCE=1` still fails (`custom_all_reduce.cuh:164 'invalid argument'`, R-053) —
   arch-blocked on sm_120, NOT the IOMMU fault; keep disabled. `NCCL_PROTO=LL128/LL` probes moved
   nothing (R-054). No stale vLLM p2p-access cache existed (ephemeral containers, no cache mount).
   **Launcher defaults updated:** `NCCL_P2P_DISABLE=0` + `iommu=pt` preflight (dies loudly without
   the flag). Old Stage-3 list (MTP etc.) — MTP/4 already on; 5-crash ceiling stands.
4. ~~Host proposals if P2P measures weak: `iommu=pt`, ACS settings~~ — **`iommu=pt` applied by the
   user 2026-10-23 and CONFIRMED as the fix (R-050)**; the same-day BIOS settings change alone was
   not it (R-049). Which BIOS settings changed is unrecorded. Old Stage-3 list (MTP etc.) resumes
   after the launcher A/B — it re-prices every lever.
- Also rebuild `pensive/glm53-kt:latest` (same reinstall casualty; `recipe/Dockerfile.glm53-kt`,
  official PyPI wheels only) if the KT/FP8 path (A6) is needed again.

---

### A8. DeepSeek-V4.1-Flash — ✅ REOPENED + PROVEN + OPTIMIZED + LONG-CONTEXT + P0-PROFILED + P2-PROMOTED + P2.5-PROFILED + P2.3-PROBED + P2.4-SCREENED + P2.8/P1-PROMOTED + P2.7-PROMOTED + P2.7b-PROMOTED (2026-12-14/21, R-084…R-145); serving :8094
Most-capable model this box can plausibly serve: 763B total (552B backbone + 196B Engram), 16B
active, 1M native ctx (YaRN ×16 over 65K base — 256K/512K both inside the envelope), MIT,
vendor-published (P12-clean). 510 GB on disk (FP8 dense + FP4 experts).
*(Supersede note: the 2026-10-18 "CLOSED — both paths blocked by host RAM" verdict was the
751-GiB-wall era. On 1003 GiB the FP8 path reopened (R-086) and the optimization arc ran
R-087…R-098: single-stream 5.09 tok/s, 8-way aggregate 11.9, knee measured R-100.)*
- **Current state (2026-12-21, after P2.7b R-142/R-143; R-144; validation R-145):** FP8 `-1214` on
  `vllm/vllm-openai:nightly` — **boundary cap 90.735 (27 full host layers 0–26 offloaded = 90.77
  GiB/wkr; loading 50.50 GiB) + `--cpu-offload-params experts` + 3 GiB arena** + **seqs 12** +
  graphs + parsers + **ctx 524288** + **P2/P2.7b overlay** (`P2_EXPERT_STAGING=1`,
  `P2_CACHE_SLOTS=16`, per-host-layer persistent GPU LFU cache K=16 = 3.78 GiB/rank, overlay
  `recipe/experiments/deep_gemm_moe_p27.py`; rollback to P2.7 K=4: `P2_CACHE_SLOTS=4
  CPU_OFFLOAD_GB=87.374`; to P2.8b: `P2_CACHE_SLOTS=0` + 4 GiB arena + `deep_gemm_moe_p2.py`,
  or `P2_EXPERT_STAGING=0`); **18.61 tok/s single (ITL 49.45 ms; +25.0 % over P2.7 K=4
  14.89/63.0; +29.5 % over funding control 14.37/65.4; pre-P2 9.25/103.8), 31.79 tok/s aggregate
  @ c=12 (ITL 368.7 ms; +18.5 % over 26.82/438.9), KV 1,222,746 tok = 2.33× @512K, boundary
  readback exact (offload 90.77, loading 50.5 GiB, 54 cache-state lines K=16 143.4 MiB/layer),
  accuracy/deep exact (broad 6/6, 256-token 256/256 logprob 0.0 vs valid chain, 306,875-tok
  needles verbatim), prefill ~1.15 ms/tok linear, 512K verified end-to-end**. Margin **9.40 GiB
  launch / 7.00 post-deep** (>5 watch; rollback P2.7 K=4 8.98/6.14, P2.8b 8.51/6.04). R-145
  promotion validation reproduced all readbacks byte-identically on canonical defaults (c=1 mean
  18.52/49.75, c=12 31.65/366.7, broad 6/6 exact, 256/256 long gate exact). **P2.7 fresh profile
  R-140/R-141:** copy 47.28 ms = 79.3 % c=1 wall (84.2 % c=12), overlap 0.3 %/0.0 % (dependency
  serialized), K=4 hit ~20–25 %. P2.6 closed by dependency analysis (≤~2–3 %); P3/P4 ≤2.5 %.
  History: recipe §0/§6, plan §2.1.
- **P2.7b ✅ DONE + PROMOTED 2026-12-21 (R-142/R-143; R-144 confirmatory; validation R-145;
  evidence `evidence/v41-p2-cache-k16/`):** funding control R-142 cap 87.374→90.735 (27 full host
  layers 0–26 = 90.769 GiB/wkr, loading 50.5 GiB; frees 3.3618 GiB/rank; costs −2.7 % c=1 /
  −3.1 % c=12) then ONE variable R-143 `P2_CACHE_SLOTS` 4→16 (27×16×8.96 MiB = 3.78 GiB/rank;
  net margin +0.49 GiB) → **c=1 18.61 tok/s / 49.45 ms (+25.0 % vs R-139; +29.5 % vs control),
  c=12 31.79 / 368.7 ms (+18.5 % / +22.4 %), margin 9.40/7.00 GiB, accuracy bit-exact** (broad
  6/6; long gate 256/256 token_ids + logprob 0.0 vs valid R-137-era chain; R-144 showed the
  09:29 pre-window baseline was a busy-server outlier — verify quiesced `num_requests_running=0`
  before temp-0 baseline capture; deep 306,875-tok prefill 1.142 ms/tok, needles verbatim, 0
  preemptions). Canonical defaults updated; K=32 would need another funding layer (+3.73 GiB/rank,
  ~−3 % drag) — untested.
- **P2.7 ✅ DONE + PROMOTED 2026-12-20- **P2.7 ✅ DONE + PROMOTED 2026-12-20 (R-137/R-138; validation R-139; evidence
  `evidence/v41-p2-cache/`):** per-host-layer persistent GPU LFU expert cache K=4 (0.91 GiB/rank,
  `recipe/experiments/deep_gemm_moe_p27.py`) funded by neutral arena 4→3 GiB. Graph-safe Triton
  plan/gather/insert kernels, no host sync; cache hits gather HBM→staging instead of UVA; exactly
  26 per-rank state allocations (52 total). c=1 **12.58→14.76 tok/s / 63.7 ms (+17.3 %)**, c=12
  **24.95→26.81 (+7.5 %)**, accuracy bit-exact (broad 6/6; 256-token 256/256 token_ids exact +
  logprob 0.0; deep needles), KV **2.33× @512K**, margin **8.98/6.14 GiB**; K=8 (~1.8 GiB more)
  would leave ~5.2 GiB post-deep → rejected as thin. Canonical :8094 serving P2.7 (R-139 exact
  reproduction, 14.89/63.0 single, 26.82/438.9 c12). Rollback: `P2_CACHE_SLOTS=0` + 4 GiB arena +
  p2 overlay.
- **P2.8/P1 ✅ DONE + PROMOTED b 2026-12-20 (R-131…R-134; relaunch R-136; evidence
  `evidence/v41-p2-boundary/`):** offloader commits whole params (checks cap before each param) so
  fractional windows land exact layers: arena 6→4 GiB neutral (**1,630,343 tok = 3.11× @512K**,
  margin +2 GiB); cap 90→**87.374** → offload **87.41** = 26×3.36181640625 (layers 0–25
  offloaded, layer26 fully resident; loading 50.56→**53.86 GiB**), c=1 **12.57/12.58/12.58
  (ITL 75.5)** = +3.0 %, c=12 **25.21/24.71/24.93 → 24.95 mean**, margin **8.51 pre / 6.04
  post-deep** → ALL GATES PASS, **promoted to canonical defaults**. Arena 4→3 GiB neutral
  (**1,222,747 tok = 2.33×**); cap **84.012** → offload **84.05** (25 layers, layers25+26
  resident; loading 57.22 GiB), c=1 **13.00/72.9 ms** (+6.6 % vs R-124), c=12 25.20 mean, but
  launch margin 6.28 → **post-deep 4.00 GiB < 5 GiB watch rule → GATE FAIL, not promoted**
  (deep workspace fixed ~2.3–2.5 GiB; transient expandable_segments retries 0→2→2→4; budget
  launch margin ≥7.6 GiB for a 5 GiB post-deep gate).
- **P2.5 ✅ DONE 2026-12-19 (R-125/R-126; evidence `evidence/v41-p2-profile/`):** profiled the
  promoted P2 step (loopback fork, torch profiler, warmups discarded, first step excluded):
  c=1 wall **77.55 ms** → **p2_copy (`_p2_copy_unique_kernel`, n=108 = 27 layers × 4) = 65.749 ms
  = 84.8 %** (copy solo 68.7 %, compute overlap 16.5 %; GPU busy 99.5 %, overlap 1.22×); dedup
  0.263 ms (0.3 %), moe_gemm 2.998 ms (staged local 1.856 + 13 resident 1.118), fi_gemm 7.423,
  other 14.884, nccl AR 1.247, mHC 0.822, sparse_mla 0.617; effective copy ~23.2 GB/s (~90 % of
  bare-copy bench). c=12 trace wall 164.47 ms, copy 142.532 ms (86.6 %, solo 81.2 %) with
  U≈15/layer vs U≈48 diverse bench ⇒ **step scales with routing union**. P2.4 copy +8 % ≈ +6–7 %
  single (later screened NEGATIVE); P2.6 overlap bounded (~15 %); one resident host layer ~2.5 ms
  ≈ 3.3 %/layer single (confirmed by P2.8b/d); P3/P4 still negligible. Canonical :8094 restored unchanged.
- **P2.3 ✅ DONE 2026-12-19 (R-127/R-128; evidence `evidence/v41-p2-routing/`):** routing-union
  probe on a `--enable-return-routed-experts` loopback fork (uint16 .npy `(num_tokens-1,40,6)`,
  logical ids before P2 remap; 6×c1 diverse + 12×c12 24-tok bench-mimic prompts). **c=12** U_mean
  **20.22**, steady (8+) **23.55**, min 6/max 41, p50 21, p90 29; per-layer mean 16.6–25.6 flat;
  steady copy ≈5.57 GiB/step. **c=1** U=6.00 exactly (dedup neutral). **Skew:** distinct 80.3/384,
  top1 11.4 %, top8 47.7 %, top16 65.1 %, top10 %=87.7 %, norm-entropy 0.614. **Stability:** c12
  Jaccard 0.404 / prev-union contains 55.5 %; c1 0.239/35.4 %. **Hot-set coverage:** H=4 13.9 %
  @0.94 GiB, H=8 23.4 % @1.89, H=16 37.0 % @3.78, **H=32 55.1 % @7.56 GiB**, H=64 74.3 % @15.1
  (no fit); c1→c12 transfer −9 pts. U ramps with divergence (~7 fill → ~24 probe → ≈48 diverse
  bench) so coverage is an upper bound. **Decision:** static P2.7 frequency cache is margin-blocked
  (H=32 breaches ≥5 GiB post-sweep watch); dynamic union-minus-prev-union delta staging is the
  viable P2.7 shape. Canonical :8094 restored unchanged.
- **P2.4 ✅ DONE 2026-12-19 (R-129/R-130; evidence `evidence/v41-p2-copy-tune/`): clean
  NEGATIVE/NULL for kernel tuning.** Bare-container screen on exact TP2 expert shapes (both GPUs,
  23 variants × 2 sets, all `copy_ok=True`): every Triton variant **25.4–25.6 GB/s = 91 % of the
  28.0 GB/s bulk-DMA ceiling**; block 2048–16384 × warps 4/8 × `.cg`/`.cv`/`.cs` × `evict_first` ×
  contiguity hint × 1D grid order all ±0.1 %; fused 1-launch-per-layer / persistent grid-stride
  only −0.29 % c=1 / −0.04 % c=12. Promoted `flat_i64 block=4096` already optimal; the 25.5→28.0
  gap is the UVA source-read path; in-server 23.2-vs-25.6 gap is NOT launch structure (suspects:
  offload-pool page placement/faulting + graph-replay bookkeeping). No fork justified; canonical
  :8094 restored unchanged. **P2.8/P1 boundary cap + arena squeeze DONE 2026-12-20**: b promoted
  (cap 87.374 + arena 4 GiB, +3.0 % single, margin 8.51/6.04); d two layers rejected (post-deep
  4.00 < 5 watch). **P2.7 cache DONE + PROMOTED 2026-12-20**: K=4 LFU cache + arena 3 GiB →
  +17.3 % single / +7.5 % c12. **Fresh profile R-140/R-141** closed P2.6 by dependency analysis
  (≤~2–3 %) and re-ranked P3/P4 ≤2.5 %; **P2.7b K=16 promoted 2026-12-21 (top bullets).**
- **Open:**
  - **NEXT — TP2 optimization ladders (2026-12-18, prioritized; mainline stays TP2):**
    `recipe/DEEPSEEK-V41-TP2-OPTIMIZATION-PLAN.md` — distilled from the padded-TP3 lower-level
    source audit (full TP3 plan on branch `dsv41-padded-tp3`). TP2 has no padding waste; the
    transferable findings are replicated modules, collectives, offload tensor granularity, and the
    UVA stream gap. Priority order:
    - **P0 ✅ DONE 2026-12-18 (R-111/R-112/R-113):** profiled on canonical config (loopback fork;
      artifacts `evidence/v41-p0-profile/`). Steady round wall **103.33 ms**: **27 host-offloaded
      MoE layers = 94.18 ms serial (3.49 ms/layer; 96 % of wall span)** vs **13 GPU-resident layers
      = 1.11 ms total (0.085 ms/layer, 41× faster)**; dense flashinfer GEMMs 40.73 ms mostly
      overlapped; NCCL all-reduce **0.95 ms** (not 24.2 — that was the profiler-start artifact),
      all-gather 0.026 ms, sparse MLA 0.61 ms, mHC 0.78 ms. Canonical :8094 restored unchanged.
    - **P2 ✅ DONE + PROMOTED 2026-12-18 (R-114…R-124; plan §2.1):** unique-expert dedup +
      vectorized UVA→GPU staging overlay. Negative ladder evidence: stride/byte staging (R-118,
      accuracy exact, −14.8 %/−25.9 %); flat_i64 without dedup (R-120, c1 +33 %, c12 −26 %
      duplicate-bytes). Win: Triton dedup (0.028 ms) + int64 copy unique experts at 25.6 GB/s
      (91 % bulk DMA) → c=1 12.20 tok/s/77.8 ms (+31.9 %), c=12 23.54/497.7 ms (+36.6 %),
      broad accuracy 6/6 exact (R-122/R-124). Canonical :8094 serving P2.
      Ladder continuation: (1) **P2.7 K=4 DONE + PROMOTED (R-137/R-138; R-139)**, then fresh
      profile R-140/R-141 (copy 79.3/84.2 %, overlap 0.3/0.0 %); (2) **P2.7b funded K=16 DONE +
      PROMOTED 2026-12-21 (R-142/R-143; R-144; R-145)**: cap 90.735 (27 host layers) + K=16 cache
      → 18.61 tok/s / 49.45 ms c=1 (+25.0 %), 31.79 / 368.7 ms c=12 (+18.5 %), margin 9.40/7.00;
      (3) P2.6 dependency-bound (≤~2–3 %) / P3/P4 ≤2.5 % — parked; next candidate K=32 (unfunded).
    - **P1 / P2.8 ✅ DONE + PROMOTED b 2026-12-20 (R-131…R-134; R-136):** offload tensor-boundary
      cap tuning + KV arena squeeze — arena 4 GiB neutral (3.11×), cap **87.374** → 26 full layers
      offloaded / layer26 resident (+3.0 % single, margin 8.51/6.04); cap **84.012** + arena 3 GiB
      → two resident layers (+6.6 % single) but post-deep 4.00 GiB < 5 watch → rejected.
    - **P3 (deferred):** Engram/logits collectives measured ≤0.4 ms/step at c=1 (all-gather
      0.026 ms + gather/logits 0.39 ms) → revisit only after P2 shifts the floor.
    - **P4 (deferred):** SM120 attention leftovers (sparse MLA 0.61 ms, mHC 0.78 ms; dense GEMMs
      currently hidden) — revisit only after P2 shifts the floor.
  - **✅ DONE 2026-12-17 (R-104/R-105): the 256K/512K-context experiment — both rungs PROVEN,
    better than pre-computed, launcher default promoted to `MAX_MODEL_LEN=524288`.** The A8
    pre-computation (2.96× @ 256K from the stale 65k readback) **underestimated 2.4×**: the KV
    arena readback is ctx-DEPENDENT for this sparse-KV arch (bounded HiSparseHot region + SWA
    replay; only 4 indexer layers linear in L) — same 6 GiB arena reads back 777k@65k → 1.87M@256k
    (7.14×) → 2.45M@512k (4.66×). Measured: prefill LINEAR ~1.15 ms/tok (four depths 53K→438K; 512K
    prompt ≈ 10 min TTFT); deep-context ITL = short-context ITL (103.7–104.6 ms, 44 tok → 438K
    depth); needle retrieval perfect at 30 %+85 % of 438K; 2×218K concurrent wait=0, aggregate
    prefill ~1.87× single-stream via chunked interleaving; margin −2.7 GiB one-time (deep-ctx
    workspace, fixed). 1M untested (readback would decide; not requested). Remaining follow-up only
    if long-prefill TTFT matters: `--max-num-batched-tokens` (launcher surgery required).
  - **Throughput campaign (NUMA/residency) — CLOSED 2026-12-17 by user; no promotion.**
    E1 per-worker `--preferred-many=3,2` **NEGATIVE/NEUTRAL** (R-106): worker policy took effect
    (TP0 mapped spill 75→21 GB, N1 spill gone) but **N0 ghost shmem stayed ~223 GB — the ~361 GB
    pinned-allocator ghost pages ignore the process mempolicy**, and c=1 was exact / c=12 noise;
    worker `numactl` NUMA is retired as a lever. E2a arena 6→4 GiB neutral / +2.1 GiB margin
    (R-108); E2b cap 90→88 **small win +1.0 % single (9.34 tok/s / 102.9 ms), +1.1 % aggregate
    (17.42), margin 11.7 pre / 8.9 post-deep, KV concurrency 4.66→3.11×** (R-109) — superseded by
    P2.8b promotion (cap 87.374 + arena 4 GiB, R-132). E2c/E5 superseded/not run. Plan + results:
    `recipe/DEEPSEEK-V41-THROUGHPUT-CAMPAIGN.md`; mechanism: KNOWLEDGE §1 ghost-pages entry,
    RUN-LOG R-103/R-106/R-108/R-109.
  - **Upstream watch:** vllm#75012 (SM120 V4.1 KV-layout integration gap — filed 2026-12-16) and
    the #54593 comment thread (A/B data + corrections). Draft 4 (ghost-page accounting/placement
    hazard) in `evidence/upstream-issue-drafts-v41-sm120.md` — file after a minimal repro.
  - **Engram `disk_offload=True`** (research roadmap #6): RAM-headroom lever, untested; no
    pressure today (MemAvail ~330 GiB).
  - **Regime-B (KT-class) standing reopen:** yuzuri-deepseek-v4.1-flash-1017 proves CPU-expert
    execution for this family (57 tok/s on 2×16 GB, AVX2 MXFP4, engram-from-disk) —
    P12-barred as a serving path; watch KT #2276 upstreaming. P-K's GLM 2.4× suggests ~12 tok/s
    here if it ever becomes servable.
- **Closed 2026-12-16 (R-100…R-103):** R-101 A/B promoted (1.90×); cap-85 re-check **skipped on
  re-computed math** (~+5 % not +10 % — experts-only placement halves the exchange rate to
  ~1.1 ms/GiB; margin would drop to ~5.9 GiB) → ladder exhausted; seqs=12 promoted (+12.6 %);
  Stage-F knee at cap-90 (marginal gains decay; union-law power fit verified to c=12); roadmap #1
  KV footprint (= sm_120 kernel-gated records; integration gap → #75012); roadmap #2 prefetch
  offloader (= layer-granular prefill/fit mechanism, not expert prefetch); ngram spec-decode
  (retired by knee arithmetic); PP2-vs-TP2 (retired by P-I + identical streaming bytes).
- **Original closure note (kept for the record):** FP8 closed R-044 (structural footprint
  ≈667 GiB peak vs 751 GiB); NVFP4 closed R-045→R-048 (construction ramp ≥672 GiB — **corrected
  by R-085:** the ramp plateaus at 786 GiB; the wall was the host, not structure. NVFP4 remains
  an untested reopen candidate; CUDA ≥ 13 image required).
- Original intake notes (kept for the record):
- **Runtime:** official `vllm/vllm-openai:v0.31.0-cu129` (pulled 2026-10-12) — native
  `DeepseekV41ForCausalLM` + `DSparkV41DraftModel`; spec method `"dspark"` (`"mtp"` is rejected
  for v41); P7 gate passed. No patches needed.
- **BLOCKER: egress** — HF's Xet byte hosts (`cas-server`/`cas-bridge.xethub.hf.co`) + legacy
  `cdn-lfs.huggingface.co` are unreachable from this box (API host works; 0/48 shards). Options:
  unblock those hosts, `HF_ENDPOINT` mirror, or stage from another tailnet machine. Bounded retry
  loop (12 × 10 min) running → `/var/tmp/hf-v41flash-retry.log`.
- **After weights land:** Stage 0.5 (48 shards + du ≈ 510 GB) → **GPU window** (stop
  `qwen38-fp8-seqs2-serve` — user call, active clients) → `--dummy` (backend select / KV arena /
  offload sizing on sm_120) → `--serve` (TP2, offload 200 GB/wkr, ctx 65536, seqs 1, eager, no spec)
  → stage-3 increments: CUDA graphs → `SPEC_METHOD=dspark` (tokens 3→2) → ctx 131k+ → seqs 2 →
  offload trim 200→180→160.
- Artifacts: `recipe/serve-deepseek-v41-flash.sh` (port 8094) + `recipe/DEEPSEEK-V41-FLASH-RECIPE.md`.

### A9. Qwen-Image-2.1 (vLLM-Omni diffusion) — ✅ PROVEN 2026-12-08 (R-080); Stage 3 tuning OPEN
**Result:** whole-card resident on GPU0 :8102 beside bge-m3 (32.5 GiB, no offload); ~20 s per
1024² image (50 steps @ ~2.7 it/s, engine counter 19.73 s); UP 105 s; EDAC CE delta 0.
Artifacts: `recipe/serve-qwen-image-21.sh` + `recipe/QWEN-IMAGE-21-RECIPE.md`; Stage 5 pushed
(R-081). MiniMax-H3-Image stopped per user to free GPU0 (R-079; restore = its launcher).
- **Open — Stage-3 levers (one variable per attempt):** steps override (biggest latency lever),
  resolution sweep, `n>1` batching.
- **Done 2026-12-08 (R-082) — edits/multimodal path:** multipart `/v1/images/edits` verified
  identity-preserving IT2I (portrait → Bond spy shot); first request per shape pays ~10 s
  decode-graph capture, steady ~23 s at 1024²/50 steps. Remaining knobs (`strength`,
  `mask_image`, LoRA, `negative_prompt`) unexercised.
- **Note:** omni image tags lie — `:qwen-image21` is vLLM 0.29 with no QwenImage21 support;
  the serving image is `:minimax-h3-image` (0.33). KNOWLEDGE §2.

---

## B. Stability / power-trip — STASHED (hardware debug)

Root cause of the sudden power-off: **uncorrectable memory error → data-fabric sync-flood reset + CPU internal thermal-limit trip** (reset reason `0x08000a00`). ECC errors concentrated on **channel G / slot MM4** (2,294 of 2,741), with MM2 (H) and MM6 (F) secondary. See `power-trip-diagnosis.md` + `power-debug-collect.sh`.

### B1. Fix the failing memory (slot MM4) — ✅ RESOLVED (both DIMMs RMA'd + board replaced; full 1.0 TiB live 2026-12-03)
- **Outcome:** two bad DIMMs identified — the channel-G/MM4 suspect (memtest86+ errors) and a second
  stick with physically damaged PCB pads (silent). Both went out for RMA and are back; a new board
  was also installed (the original CPU's marginal memory controller). Live probe 2026-12-03: full
  8-DIMM config, all 4 NUMA nodes ~254–258 GiB. Details: `power-trip-diagnosis.md`,
  `power-trip-instances.md`, `SYSTEM-SPEC.md` §3.
- Original plan (kept for the record):
- Reseat / swap / replace the DIMM in **slot MM4 (channel G)**; also try **MM2 (H)** and **MM6 (F)**.
- **Downclock memory** (3200 → 2933/2666) — 8× Micron 128 GB DDR4-3200 8-rank ECC on a single socket is aggressive and is a plausible cause of the CECC/UE.
- Run **memtest86** on channel G to confirm.
- Verify: no new corrected-ECC on channel G, no `uncorrected error / sync flood` reset reason.

### B2. Capture temperature telemetry next time — ✅ LIVE CAPTURE IN PLACE (2026-09-05)
Now have an on-box, crash-safe telemetry logger: `powertrip-capture.sh` + `powertrip-capture:local`
image (launcher `run-powertrip-capture.sh`). Runs privileged, writes every ~1 s to persistent
`/buffer/powertrip/` (survives reboot): CPU Tctl+8 chiplets, RAPL package/core watts, freq, load, mem,
both GPUs (temp/power/mem/util/PCIe link/ECC), raw `dmesg` snapshots, EDAC table, DIMM map.
See `powertrip-capture-readme.md`. Plus `recipe/edac-ce-watch.sh` for a corrected-ECC pre-trip alert.
- **Manual by design:** capture + edac-ce-watch are `restart: no` and armed on-demand by
  `recipe/serve-qwen38-flash-next-nvfp4.sh --start` for a model-load/debug session. NOT auto-start on boot.

### B3. Investigate CPU thermal trip — TODO
- `thermald` won't run on this AMD EPYC (unsupported) → no OS thermal governor; the CPU relies on its internal SMU limit.
- Determine whether the thermal trip is a real overtemp under sustained all-core+GPU, a cooling shortfall, or a side-effect of the sync-flood reset; decide on CPU power/thermal cap or cooling improvements.

### B4. Investigate the software `0xCF9` reset class — TODO
Distinct failure signature first seen with GLM-5.3-Flash (see `power-trip-instances.md` Instance 8):
reset reason `0x00080a00`/`0x00080800` = **software wrote 0x6 to reset control register 0xCF9** +
thermal-limit bit — explicitly **not** the `0x08000a00` sync-flood/channel-G-DIMM signature that
Instances 1/2/4/5/7 share. First occurrence died at the fp8-MoE-finalize stage of a GLM-5.3-Flash
`--dummy` TP2 load; two more of the same signature turned up later, undocumented until found in this
session (2026-09-08 00:06 and 01:41 local), cause unknown, no capture coverage for any of the three.
- **Root cause open — two live hypotheses, neither confirmed:**
  1. Kernel panic → auto-reboot path (`nmi_watchdog` is enabled on this host — `cat
     /proc/sys/kernel/nmi_watchdog` = 1 — an NMI-watchdog-triggered panic during a CUDA-kernel hang
     would plausibly write `0xCF9` on its own reboot path).
  2. BMC/IPMI hardware watchdog. **Not yet checked** — `ipmitool sel list` / `ipmitool mc watchdog get`
     both need interactive sudo, which this session doesn't have non-interactively.
- **If it recurs:** immediately capture (before the next reboot overwrites state) —
  `journalctl -k -b -1` for a panic backtrace, `ipmitool sel list` for a BMC-logged watchdog event,
  and cross-check `powertrip-capture`'s klog file was actually still writing at the time (per the
  Instance 8/3/6/7 capture-gap pattern — verify with the klog-liveness check now built into
  `recipe/serve-glm-53-flash.sh`'s `arm_safety()` before trusting "no capture" as "nothing happened").
- **When to prioritize:** low urgency while GLM-5.3-Flash itself is blocked on RAM capacity (Instance 9);
  revisit once that's resolved and Stage 1 is retried, since that's the natural next chance to reproduce it.

### B3a. Reusable debug artifacts (already created)
- `power-debug-collect.sh` — safe, idle evidence collector (reset reason, per-channel ECC tally, CPU/GPU temps, freq/governor, package power, containers, DMI map).
- `power-trip-diagnosis.md` — findings, DIMM slot↔channel map, and the 5-step runbook (collect → DMI → ECC tally → controlled CPU/RAM/GPU isolation → re-run).
- Controlled tests done so far: CPU 8/32/112 threads all clean (≤60 °C, no ECC); memory `write64` 24×16 GB clean (no ECC) — short tests do NOT reproduce; the fault needed sustained (hours) heavy load.

### B5. Un-imported ZFS pools (post-reinstall) — TODO (needs root)
Three `zfs_member` disks (16.4 T × 2, 931 G) are present but their pools are not imported — `sudo zpool import`
after deciding whether the workbench wants them back. (SYSTEM-SPEC banner refes.)

### B6. CECC (corrected-ECC) root cause — new board (opened 2026-10-06)
Post-reinstall + motherboard swap, the new board shows sustained **corrected** ECC (0 uncorrected) reported by
the CPU's UMCs. Boot 2026-10-04: 991 CE, **96 % on UMC1**; boot 2026-10-06 (RAM fans installed, user): 56 CE in
~80 min, **100 % on UMC3** — the dominant channel moved between boots; all DIMMs passed extended memtest86+ [user].
Decode + facts: RUN-LOG R-035/R-036. Monitor: `/var/tmp/cecc/ce-mon.csv` (30 s, ranks + Tctl + GPU power).
- **Open — the DIMM-vs-UMC question.** Candidates: (a) multiple marginal DIMMs, (b) CPU UMC / signal path on
  those channels. Discriminator = **swap test** (user's physical decision): move the *currently dominant*
  channel's DIMM into the empty slot (**P0 CHANNEL D** = UMC2), reboot, watch whether CEs follow the DIMM or
  stay in the slot. Design constraint: the dominant channel differs per boot, so repeat per boot until the
  pattern holds.
- **Naming the slots (root-gated):** `sudo dmidecode -t memory` (full SPD + serials) · `sudo rasdaemon` /
  `ras-mc-decode` (full MCA register decode incl. rank/row) · `sudo ipmitool sdr` + `sel list` (DIMM temps +
  BMC memory events). Non-root anchors established: UMC2 = P0 CHANNEL D (both EDAC + dmidecode agree on the
  single empty slot); kernel channel = `(IPID & 0xffffffff) >> 20` [driver source, `umc_get_err_info()`].
- **Thermal variable in play:** fans installed 2026-10-06; Tctl 44–55 °C; rate dropped ~4× but a ~1/min
  background persists at idle — need a multi-hour post-fan baseline before calling the thermal hypothesis.
- The old-board story (MM4/MM2/MM6, `0x08000a00` sync floods, pre-reinstall board) is **historical** —
  different board, different slot labels (now P0 CHANNEL A–H); do not conflate the two datasets.
