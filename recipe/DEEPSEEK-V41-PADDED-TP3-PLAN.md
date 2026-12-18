# DeepSeek-V4.1-Flash padded TP3 — engineering plan

Date: 2026-12-17
Status: **PROPOSED — not started.** Canonical TP2 server on `:8094` remains the serving default
(`recipe/serve-deepseek-v41-flash.sh`, 512K, 9.25 tok/s single / 17.23 aggregate @ c=12).
Scope: 3× RTX PRO 5000 72 GB (sm_120), official `vllm/vllm-openai:nightly` + our own patches,
vendor `deepseek-ai/DeepSeek-V4.1-Flash-1214` weights, **P12-clean** (no third-party serving
images/quants/draft models).

> **First follow-up (do this before writing model patches): Step 0 — confirm FlashInfer SM120
> sparse-MLA accepts `h_q = 24` (and decode/prefill/CUDA-graph paths).** That single kernel fact
> decides whether padded TP3 is a modest padding/weight-loader patch or also needs FlashInfer
> kernel work. See §2 Step 0.

---

## 0. Objective, constraints, and current hardware reality

**Objective:** serve DSV4.1 on 3 GPUs with tensor parallelism instead of 2, using model-level
zero-padding where the checkpoint geometry is not divisible by 3. Expected payoff is lower
host-streamed expert bytes per rank and roughly 1.5× lower host-stream ITL (estimate only —
measure; do not promote on the estimate).

**Constraints (from AGENTS.md + local history):**

- **P12:** official serving image + vendor weights only; our patches are allowed and must record
  provenance/digest.
- **No `--dummy` for DSV4.1:** R-045/R-046 showed the dummy loader materializes every layer and
  OOMs the host. Use tiny standalone probes and one conservative real `--serve`.
- **Manual-only serving:** `restart: no`; stop/restore deliberately; no auto-restart on a heavy
  load path.
- **One variable per attempt; every stage gets a `RUN-LOG.md` entry before the next attempt.**
- **Keep the canonical TP2 launcher/defaults untouched** until TP3 clears correctness and
  performance gates. Build against an experimental launcher/patch mount.
- **Current host state (read-only check 2026-12-17):** only **2 GPUs** are visible (`nvidia-smi
  -L` shows GPU0, GPU1; both PCIe Gen4 x16). A third RTX PRO 5000 is a **hardware prerequisite**
  for the full TP3 serve. Steps 0–4 do not require the third card and can proceed first.

### Target serving baseline to beat

| Metric | TP2 canonical (R-105/R-102) |
|---|---:|
| Single-stream decode | 9.25 tok/s, ITL 103.8 ms |
| Aggregate @ c=12 | 17.23 tok/s, ITL(12) 688.3 ms |
| Prefill | ~1.15 ms/tok linear to ≥438K |
| Context | 524288 (512K) |
| KV readback | 2,445,538 tokens / 4.66× at 6 GiB arena |
| GPU margin | ~8.9 GiB/card post-deep-context (baseline 65K ~10.9) |
| Host Shmem | ~608 GiB (incl. ~361 GiB pinned-allocator ghost pages) |

---

## 1. Geometry and padding contract

Config facts (`text_config` + `quantization_config`):
`num_attention_heads=64`, `o_groups=8`, `heads_per_group=8`, `head_dim=512`, `q_lora_rank=1280`,
`o_lora_rank=1024`, `hidden_size=5120`, `moe_intermediate_size=2304`, `n_routed_experts=384`,
`num_experts_per_tok=6`, `vocab_size=129280`, `index_n_heads=32`, `index_head_dim=128`,
`engram_n_heads=8`, `max_ngram_size=4`, `engram_head_dim=256`, `hc_mult=4`,
dense FP8 blocks `[32, 32]` / UE8M0, experts MXFP4.

### Chosen padding rule

Do **not** split attention heads 22/21/21: that crosses `o_a` group boundaries. Preserve
`8 heads per wo_a group` and pad whole groups:

```text
padded_groups   = ceil(n_groups / TP) * TP      # 8 -> 9 at TP3
local_groups    = padded_groups // TP           # 3
heads_per_group = 8                             # invariant
local_heads     = local_groups * 8              # 24 (slots)
total_slots     = padded_groups * 8             # 72 (64 real + 8 zero)
```

Mapping for TP3:

- rank 0: original groups 0–2 → 24 real heads
- rank 1: original groups 3–5 → 24 real heads
- rank 2: original groups 6–7 → 16 real heads in slots 0–15; padded group 8 in slots 16–23 is
  all zero weight/scale
- TP2 rule stays identical (`padded_groups=8`, `local_heads=32`)

### Complete shard/padding table

| Component | Original | TP3 local | Padding / action |
|---|---:|---:|---|
| `fused_wqa_wkv` (`wq_a`+`wkv`) | `[1792, 5120]` | replicated | none (`disable_tp=True`) |
| `wq_b` | `[32768, 1280]` | `[12288, 1280]` = 24 slots | per-head/group map; rank 2 slots 16–23 zero |
| `attn_sink` | `[64]` | `[24]` | fill real slots; padded slots `-inf` |
| `wo_a` grouped | 8 × `[1024, 4096]` | 3 × `[1024, 4096]` = `[3072, 4096]` | pad groups 8→9; rank 2 group 8 zero |
| `wo_b` | `[5120, 8192]` | `[5120, 3072]` | pad input groups 8→9; full hidden 5120 all-reduced |
| routed experts | 384 × intermediate 2304 | all 384 × intermediate 768 | **exact**, no padding (768 = 24×32, divisible 64/128) |
| shared expert MLP | intermediate 2304 | intermediate 768 | **exact**; existing block rounding lands on 2304 |
| router gate | `[384, 5120]` | replicated | none |
| compressor `fused_wkv_wgate` | `disable_tp=True` | replicated | none |
| indexer (`wq_b`, `weights_proj`, `wk`, `k_cache`) | 32 heads, replicated | replicated | none |
| MLA + indexer KV caches | replicated | replicated | per-GPU cache geometry unchanged |
| mHC / RMSNorm / residual | hidden 5120 replicated | replicated | none; SM120 does not use fused SM90/SM100 mHC all-reduce |
| Engram table | 24 hash cols | 8 hash cols/rank | **exact** (`24/3=8`); no empty shard |
| Engram `wkv` | `[25600, 6144]` | `[8544, 6144]` | 25600 → 25632 (801×32 blocks); 32 zero tail rows; slice after all-gather |
| `embed_tokens` / `lm_head` | vocab 129280 | 43136 rows/rank | pass `padding_size=lcm(64,TP)=192`; pad vocab to 129408; 128 tail zeros |

### Quant block-scale alignment

Every padded dense projection stays whole-32×32 blocks:

- `wq_b`: N `12288=384×32`, K `1280=40×32`
- `wo_a`: group N `1024=32×32`, group K `4096=128×32`, local N `3072=96×32`
- `wo_b`: N `5120=160×32`, K `3072=96×32`
- Engram `wkv`: N `8544=267×32`, K `6144=192×32`
- routed/shared experts: intermediate `768=24×32` (also divisible by 64 and 128)
- vocab padded per rank `43136=1348×32`

Padded weights **and** their scale blocks must be explicitly initialized: zero weights plus
neutral UE8M0 scale code `127` (`1.0`). Never leave uninitialized scale bytes.

Padded attention slots can produce a nonzero attention output (they share the MLA KV latent),
but `wo_a` group 8 is all zero, so its contribution is exactly zero. As a safety guard, zero-mask
the padded local head slots before `wo_a` so no NaN/denormal can propagate.

### Estimated TP3 memory/offload shape (estimates — re-verify live)

| Item | TP2 | TP3 |
|---|---:|---:|
| Total weights/rank (logical) | ~185.1 GiB | ~158.4 GiB |
| Engram host table/rank | ~94.4 GiB | ~63 GiB (total across ranks ≈189 GiB) |
| Expert pool/rank | ~138.7 GiB | ~92.5 GiB |
| Dense/GPU-fixed weights/rank | ~2.5 GiB | ~1.7 GiB |
| GPU weight load/rank | ~50.56 GiB | ~50 GiB at ~44 GiB expert offload |
| Suggested `CPU_OFFLOAD_GB` | 90 | **~44** budget; start conservative ~50 GiB/rank, trim by measurement |
| Host logical footprint | ~370 GiB | ~320 GiB |

Do not inherit the TP2 `CPU_OFFLOAD_GB=90`: at TP3 it would offload almost the entire 92.5 GiB
expert pool per rank and starve GPU residency.

---

## 2. Work plan (ordered; first action is the h_q=24 kernel probe)

### Step 0 — FIRST FOLLOW-UP: confirm `h_q = 24` on FlashInfer SM120 sparse MLA

**Question:** does the actual SM120 DSV4.1 sparse-MLA kernel dispatch accept a local query-head
count of 24 (our padded group-aligned count) without vLLM's `pad_to_supported_q_heads` rounding
it to 32?

Why there is ambiguity from source:
- `vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py:80` has
  `_SPARSE_MLA_SUPPORTED_Q_HEADS = (8, 16, 32, 64, 128)` and `pad_to_supported_q_heads(24) → 32`.
- FlashInfer's `flashinfer/mla/_sparse_mla_sm120/_policy.py` `_DECODE_DSV4_1_DISPATCH` static
  envelope accepts `1 <= num_q_heads <= 128` (dedicated/calibrated heads are 8/16/32/64/128, and
  the C++ dispatcher is authoritative). The Python probe alone is not proof.

**Probe design (small, synthetic, no model weights, no `--dummy`):**

- Work inside a checkout/container with the pinned `vllm/vllm-openai:nightly` image; record image
  ID and `vllm.__version__`. Use a short standalone script under `recipe/experiments/`
  (suggested: `recipe/experiments/tp3_probe_hq.py`) that touches no model checkpoint.
- Allocate the smallest legal synthetic sparse-MLA problem on one GPU:
  - SM120 DSV4.1 cache geometry (`d_qk=512`, block size 64, topk=512, sink tensor, FP8/UE8M0
    cache layout as used by `DeepseekV4FlashInferSM120Attention`).
  - matrix of `h_q ∈ {8, 16, 24, 32}` (include controls; 32 is the fallback padded shape).
  - call the actual wrapper used by vLLM (`flashinfer_trtllm_batch_decode_sparse_mla_dsv4` via
    `vllm.utils.flashinfer`) for both **decode-form** (1 token) and **prefill-form** (small
    multi-token query, chunk path) with both SWA-only and extra compressed-cache indices.
  - verify: output shape matches `h_q`, values finite (no NaN/Inf), no CUDA illegal-memory
    error; sink shape works; run one capture/replay under `torch.cuda.CUDAGraph` to simulate the
    CUDA-graph replay path (metadata buffers static, same as vLLM).
- Because the canonical `:8094` server currently owns both GPUs, schedule a short maintenance
  window or wait for an idle GPU; do not run the probe against a live loaded server. Stop
  `:8094` with its launcher (`--stop`), run the probe, then restore TP2 if TP3 work is not
  continuing immediately. Record the image ID, GPU, exact `h_q` result and crash signature in
  `RUN-LOG.md` as a new entry (next R-id after R-110; no requirement to promote anything yet).

**Decision branches (record explicitly before continuing):**

| Result | Action / consequence |
|---|---|
| All decode/prefill/graph calls succeed for `h_q=24` | **Preferred.** Patch `get_padded_num_q_heads()` for SM120 to return 24 (subject to the capability probe), total kernel heads = 72 vs 64 (+12.5% attention compute). Proceed with group padding 8→9. |
| Only 32 works / `h_q=24` rejected | Fallback A: keep vLLM `pad_to_supported_q_heads` → 32 local kernel heads (3×32=96 vs 64, +50% attention compute) while keeping 24 real weight/group slots and zero-padded slots. Measure prefill/decode cost; this may still be acceptable because decode is host-stream-bound. Fallback B (only if attention is measured hot): add a 24-head FlashInfer specialization/compile variant — significantly larger scoped work, not first choice. |
| Illegal memory access / hang / nondeterministic failure | Stop immediately; classify as kernel/software (no host reset assumed); record last line/GPU state; do not proceed to full model until fallback is chosen. |

**Timebox:** one small GPU session. Do not implement the model patch before the branch is chosen.

---

### Step 1 — Freeze the patch contract and CPU-only unit tests

Create the patch/test scaffolding before touching GPU serving:

- Keep patched modules as an overlay mounted into the official image (follow the
  `recipe/serve-deepseek-v41-flash-e1.sh` bind-mount precedent where practical), not an
  in-place edit of the image. Record base image ID/digest + vLLM version; keep canonical
  launcher untouched.
- Suggested repo additions (implement later):
  - `recipe/patches/deepseek-v41-tp3/` — patched Python files or generated patch bundle.
  - `recipe/experiments/test_dsv41_tp3_shards.py` — CPU-only synthetic-weight unit tests.
  - `recipe/serve-deepseek-v41-flash-tp3.sh` — experimental fork of canonical launcher
    (distinct name/port, e.g. `deepseek-v41-flash-tp3-serve`, port 8096); canonical stays
    default. `--push` disabled in the experimental fork.
- Unit tests must prove:
  1. Padding rule returns TP2-identical values at TP=2 and valid padded values at TP=3.
  2. For every padded projection (`wq_b`, `wo_a`, `wo_b`, `attn_sink`), synthetic original
     weights loaded through the head/group-aware loaders across 3 ranks reconstruct exactly to
     the original weights after rank-gathering; padded slots are zero and padded scales neutral.
  3. Same round-trip for contiguous padded pieces (Engram `wkv` 25632 rows, vocab 129408 rows);
     shape/rounding assertions fail loudly if a future geometry changes.
  4. Vocab padded rows are masked out of logits.
  5. No uninitialized memory in any padded parameter/scale; deterministic for a fixed seed.
  6. TP1/TP2 paths are unaffected by the new generic padding helpers.

### Step 2 — Implement the minimal vLLM patch set

Files/functions identified from source inspection:

1. **Config admission** — `vllm/config/model.py:verify_with_parallel_config`
   - Replace blanket `total_num_attention_heads % tp_size == 0` failure with an explicit
     DeepSeek-V4.1 padded-TP capability/override path; keep other architectures strict.
   - Launcher passes/asserts the override and refuses TP3 for other architectures.

2. **Attention layer** — `vllm/models/deepseek_v41/attention.py`
   - Replace `assert n_heads % tp_size == 0` / `n_heads // tp_size` with padded group/head
     partition above.
   - `n_local_groups = padded_groups // tp_size`, `local_heads = local_groups * 8`.
   - Build `attn_sink` at local head count; load real head slots; padded slots `-inf`.
   - Pass padded dimensions to `wq_b`, `wo_a`, `wo_b`.
   - Ensure `_o_proj` uses local slot count; zero-mask padded slots before `wo_a`.

3. **Grouped output projection** — `vllm/models/deepseek_v4/common/grouped_wo_a.py` and
   `vllm/models/deepseek_v41/nvidia/ops/o_proj.py`
   - Remove `divide(n_groups, tp_size)` assumption; use padded group count / local group count.
   - Load group weights into local group slots (group 8 zero); keep `heads_per_group=8`,
     `o_lora_rank=1024`, `weight.view(local_groups, 1024, 4096)`.
   - Validate `deep_gemm_fp8_o_proj`/`fp8_einsum` with 3 groups (SM120 does not use the SM100
     fused `_can_fuse_wo_a` path).
   - Register new warmup key `(n_local_groups=3, n_local_heads=24, o_lora_rank=1024)` in
     `specialized_decode/runtime/warmup.py` / related caches if present.

4. **Padded linears + loaders** — `vllm/model_executor/layers/linear.py`
   - Add padded-output/padded-input support (or focused subclasses) for `ColumnParallelLinear`
     and `RowParallelLinear` that:
     - lets local output/input size include explicit zero tail blocks,
     - maps checkpoint tensor slices into per-rank pads,
     - handles padded scale tensors with neutral entries,
     - keeps `gather_output` returning padded width until the caller slices.
   - Implement head/group-aware loaders for `wq_b`, `wo_a`, `wo_b`, `attn_sink`; contiguous
     padded loaders for Engram `wkv`; loader assertions for row/scale counts.

5. **SM120 head-count dispatch** — `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py`,
   `vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py`, `vllm/utils/flashinfer.py`
   - Based on Step 0: allow `padded_heads = 24` for SM120 DSV4.1 when the runtime probe/capability
     check passes; otherwise keep 32.
   - Make the init-time check fail loudly with the exact `(num_q_heads, top_k)` and build
     requirement; add a dedicated Stage-0/CPU config check plus standalone GPU probe.

6. **Engram** — `vllm/models/deepseek_v41/common/engram.py`
   - Keep hash-table head sharding exact (`24/3=8`); assert nonempty ranks.
   - Pad `wkv` global output 25600→25632, local rows 8544, gather across TP, then slice
     `[:, :25600]` before `_post_wkv()`; apply to both normal `gather_output` and any custom
     column-gather path.

7. **Vocabulary / model construction** — `vllm/models/deepseek_v41/nvidia/model.py`
   - Pass `padding_size=lcm(64, tp_size)=192` to both `VocabParallelEmbedding` and
     `ParallelLMHead` (or compute once and share), verify `LogitsProcessor` masks padded rows.
   - Confirm `embed_tokens` reduction/all-reduce path with 3 ranks.

8. **Out of scope for first baseline** (audit only if enabled later):
   - MTP/DSpark draft heads are disabled in the canonical baseline; if speculative decoding is
     ever tried with TP3, its projections need the same padded contract.
   - EP (`--enable-expert-parallel`) is a separate topology; no need to mix it into this plan.

### Step 3 — Single-GPU microkernel validation (after Step 0, still no full model)

Use small swap-only probes to falsify the remaining shape assumptions before a long load:

- DeepGEMM `fp8_einsum` with `n_groups=3`, `heads_per_group=8`, `o_lora_rank=1024`,
  `recipe=(1,1,32)` / `tma_aligned_scales` as configured for SM120; finite output.
- Dense MXFP8 linear kernels for `[12288,1280]`, `[5120,3072]`, `[8544,6144]` with block
  scales loaded from synthetic data.
- MXFP4 MoE expert path with local intermediate 768 and 6 active experts; verify gate/up/down
  and scales; also shared expert 768.
- Engram `wkv` all-gather and slice: 8544×3 → 25632 → 25600, output finite/correct.
- Vocab embedding/lm_head padded rows mask: first 129280 rows match reference, rows above mask.
- If Step 0 chose fallback 32-head attention, re-check attention buffer shapes/sinks at 32 vs 24.

Record each probe result in `RUN-LOG.md`; no model serving yet.

### Step 4 — Third-GPU hardware / topology gate (requires physical GPU)

Only after a third RTX PRO 5000 72 GB is installed and visible to `nvidia-smi`:

- Preflight per AGENTS §A1: driver/module match, GPU memory, power limits readback, CPU/NUMA,
  RAM live, storage free, runtime image.
- Probe `nvidia-smi topo -m`; record third GPU's `numa_node`; check all 3 root complexes/slots.
- Probe **all pairs** (0–1, 0–2, 1–2) with a payload correctness test, not just
  `canAccessPeer` / copy bandwidth (previous board had silently discarded peer writes).
  Keep `--disable-custom-all-reduce` (sm_120 arch block, R-053). Keep `iommu=pt` preflight;
  do not blanket-enable `NCCL_P2P_DISABLE=1` unless a pair fails payload.
- `nccl-tests` all-reduce/all-gather with 3 ranks at sizes matching hidden 5120 BF16/FP32 and
  Engram gather widths; verify deterministic completion and no hang.
- Probe `NCCL_CUMEM_HOST_ENABLE=0` guard for the third GPU's NUMA node (if memory-less local
  node); verify telemetry and CE watcher writing (mtime), power cap read back, CE baseline.
- Host memory/NUMA check live: 3 workers, pinned Engram/expert placement, `/dev/shm`, cgroup
  `memory.numa_stat`; remember ghost pinned pages ignore worker mempolicy (E1/R-106).
- Record topology + payload result and classify any failure per §10; do not launch a full load
  into a failed pair/NUMA condition.

### Step 5 — Conservative TP3 real serve (Stage 2 equivalent; NO `--dummy`)

Single maintenance window; canonical `:8094` stopped first; restore if TP3 fails.

- Experimental launcher defaults:
  - `TP=3`, `MAX_MODEL_LEN=524288`, `MAX_NUM_SEQS=1`, `ENFORCE_EAGER=1` (conservative first;
    graphs off until correctness passes), `GPU_MEM_UTIL=0.92`,
    `CPU_OFFLOAD_GB=50` (per-rank; conservative; target ~44),
    `CPU_OFFLOAD_PARAMS=experts`, `KV_CACHE_MEMORY_BYTES=6442450944` (6 GiB arena),
    `SPEC_METHOD=""` (no draft), tool/reasoning parsers same as canonical.
  - `TP=3` auto-resolve must not fall through to the TP2/TP1 only `die`; add a TP3 resolution
    (default 50 technical starting cap, call out it is a starting point, not calibrated).
  - Serialized loading (`--max-parallel-loading-workers 1` as canonical), distinct container
    name/port/log/memsample paths; `restart: no`; safety armed + verified live.
- Load using the real weights (prefer an approved NVMe dev-copy if available to shorten
  repeated loads; canonical model path/default stays archive; record copy verification per
  AGENTS §6 and delete after confirmation).
- Gates at readiness:
  - container reaches HTTP 200 and coherent output; no OOM; per-rank GPU margin ≥ ~5 GiB
    floor (target ~8–10 GiB pre-deep-context); host Shmem/MemAvail stable, no CE delta/UECC;
  - KV readback printed and matches ~2.45M tokens / 4.66× at 512K (geometry unchanged);
  - tool-call + reasoning-parser smoke tests pass;
  - correctness comparison against TP2 canonical on fixed short prompts and one long/needle
    prompt: no NaN, top-1/top-k agreement (allow small floating-sum-order differences from
    3-rank reduce; investigate any deterministic divergence). Compare zero-padding behavior by
    checking rank-2 padded slots do not affect outputs.
- Record full `--status` snapshot + logs before stopping/cleaning up (P9/P4).

### Step 6 — Stage-3 increments, measurement, and promotion decision

One variable per session, measure after each, record every attempt in `RUN-LOG.md`:

1. **CUDA graphs ON** (`ENFORCE_EAGER=0`): verify capture/replay with graph heads (24 or
   fallback 32), `n_local_groups=3`, 3-rank NCCL collectives, and warmup cache keys; measure
   decode/prefill.
2. **Concurrency** `MAX_NUM_SEQS` 1→4→8→12: measure c=1 ITL and aggregate; verify KV admission
   and no OOM; watch 3-rank collective scaling.
3. **Offload cap trim** 50→46→43 GiB/rank (one step per session): measure ITL, GPU margin,
   host memory; stop before margin floor.
4. **Optional attention overhead check** if Step 0 chose fallback 32-head padding: compare
   h_q=24 vs32 where possible or profile attention/prefill to quantify the 96-vs-64 head cost;
   only escalate to FlashInfer specialization if it is a real bottleneck.
5. **Soak/stability**: sustained decode + long prompt, capture telemetry mtime, CE window
   deltas, no reset; manual serving stays no auto-restart.

**Promotion gate (proposed; confirm with user before switching default):**

- Correctness + stability gates pass, and
- Single-stream improvement over TP2 canonical `103.8 ms` ITL is meaningful (target ≥10%,
  i.e. ≤~94 ms, consistent with the user's earlier ≥10% bar), and aggregate @ c=12 does not
  regress below `17.23 tok/s` (ideally improves); and
- The third-GPU cost/benefit is acceptable to user (3 cards vs 2).
- If not met, record as a negative/partial result, keep TP2 canonical default, and retain the
  experimental TP3 launcher/results for follow-up. Only after promotion: update canonical
  launcher defaults, `recipe/DEEPSEEK-V41-FLASH-RECIPE.md` §0/§6, `MODEL-CATALOG.md`,
  `KNOWLEDGE.md` durable findings, `PROJECT-TODOS.md`, and Stage-5 `push-to-pensive.sh` if
  appropriate.

---

## 3. Risks and stop conditions

| Risk | Early detector / mitigation |
|---|---|
| FlashInfer SM120 rejects `h_q=24` or breaks in prefill/graphs | Step 0 probe first; fallback padded 32 or defer kernel specialization. Do not patch model first. |
| Third GPU physical install unavailable / different root complex / silent P2P discard | Hardware/topology payload gate; fallback `NCCL_P2P_DISABLE=1` or block TP3; don't assume canAccessPeer means payload works. |
| Quant scale misalignment or stale padding rows | CPU round-trip tests + neutral scale checks + logits/token comparison vs TP2; zero-mask padded attention slots. |
| NCCL/global-shape mismatch at TP3 (all-reduce/all-gather/graph metadata) | 3-rank nccl-tests + graph capture test; `--disable-custom-all-reduce` remains; verify each collective path. |
| Host RAM/NUMA/ghost-page pressure with 3 workers | Live `numactl` / `/dev/shm` / cgroup accounting; conservative offload 50 then trim; no simultaneous TP2 server; host sampler + CE watcher armed. |
| Weight load / compile time and repeated reload cost | Pin image ID; mount patches; persistent JIT cache; optional verified NVMe dev-copy; expect long load per AGENTS. |
| vLLM nightly drift invalidates patches | Pin exact image ID/version at start; record patch diff/provenance; never silently use a newer image. |
| DSpark/MTP or other paths accidentally enabled with wrong shapes | Disable spec (`SPEC_METHOD=""`) in TP3 baseline; audit before enabling. |

---

## 4. Deliverables checklist

- [ ] **Step 0:** `h_q=24` SM120 sparse-MLA probe script + RUN-LOG entry + explicit branch decision.
- [ ] Patch bundle/overlay under `recipe/patches/deepseek-v41-tp3/` (or equivalent pinned-patch dir).
- [ ] CPU unit tests proving padding/loader/scale/vocab invariants and TP1/TP2 regression.
- [ ] Single-GPU microkernel validation notes (all shapes/probes above).
- [ ] Third-GPU topology/P2P/NCCL/host-memory gate record.
- [ ] Experimental launcher `recipe/serve-deepseek-v41-flash-tp3.sh` with TP3 conservative defaults + `--check`/`--serve`/`--wait`/`--status`/`--stop` semantics (no `--dummy`).
- [ ] Conservative TP3 serve + correctness comparison + KV readback evidence.
- [ ] Stage-3 sweep results and promotion verdict (promote or preserve TP2 default).
- [ ] Updated recipe/catalog/KNOWLEDGE/PROJECT-TODOS/RUN-LOG for durable results.
