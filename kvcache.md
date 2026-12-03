# KV-cache research — quantization options & the stepped campaign for Qwen3.8-Flash-Next

**Date: 2026-10-09 (updated 2026-10-10). Status: campaign A4.0 — Step 1 (seqs 1→2, bf16 KV, full
262k ctx) COMPLETE: Stage 2 real load PASSED (R-041), c=1/c=2 benched. Verdict: seqs=2 fits
(readback 580,063 tok = 2.21×) and admits 2 concurrent full-ctx requests, but aggregate throughput
is flat (c=1 25.0–25.2 → c=2 25.8 tok/s, +2.8 %) with per-request halved — a capacity win, not a
throughput win; the "comm-amortized" lever is falsified on this box (KNOWLEDGE P-J, corrected).
Step 2 (offload 8→16, arena → seqs 3–4) ON HOLD pending the target-workload decision (does the
real job run ≥2 concurrent 262k sessions?).**

> TL;DR — **KV-cache quantization is NOT available for this model in our vLLM build.** The model's
> QSA attention class hard-requires a BF16 main KV cache (`NotImplementedError` at
> `vllm/models/qwen3_8_flash_next/nvidia/qsa.py:187`). The build has fp8/int4/nvfp4/turboquant KV
> paths — the model refuses them. The "shrink KV dtype to buy concurrency" lever is retired; the
> campaign now buys concurrency from the **bf16 arena ceiling** (seqs 2 at full ctx) and **weight
> offload** (arena growth). Full details below; attempt record in RUN-LOG R-039.

---

## 1. What the KV cache holds for this model (the numbers everything rests on)

Architecture: `Qwen4ExpForConditionalGeneration`, 48 layers, **hybrid attention** —
`full_attention_interval=4` → **12 full-attention layers + 36 linear-attention (GDN) layers**.
Only the 12 full-attention layers keep per-token KV; the GDN layers keep a **fixed-size recurrent
state** per sequence (~38 MB/seq, independent of context length).

Per-token KV bytes (bf16):

```
bytes/token = full_attn_layers × 2 (K+V) × kv_heads × head_dim × bytes
            = 12 × 2 × 2 × 256 × 2  = 24,576 B  ≈ 24 KiB/token   (base)
            + 1 MTP draft layer     ≈ +2 KiB/token
```

Measured (proven serve startup log, 2026-10-08 17:51 — the only surviving readback; re-verify on
every launch, P4):

```
GPU KV cache size: 580,063 tokens
Maximum concurrency for 262,144 tokens per request: 2.21x
```

→ effective ~30–33 KiB/token once page/block overhead and draft-layer state are included.
**Consequence: at full native context the arena holds 2 full requests (2.21×). That is the ceiling
for `--max-num-seqs` until the arena grows.** KV halving (fp8) *would have* bought ~4.4× →
`--max-num-seqs 4`. That was the original Step 1. It is dead (see §3).

## 2. Why KV quantization is "safe" in general (and how to judge quality)

- KV-quant error enters **only the attention read path**: K-quant error mildly perturbs the
  attention logits; V-quant error gets averaged out by the softmax-weighted sum. At equal bit
  width the damage is structurally smaller than weight-quant error.
- The error **compounds with context length** — quantized keys are re-read on every decode step.
  Short-context PPL is the wrong gate; **long-context needle probes** (retrieve a fact planted at
  100k+ tokens) are the quality gate.
- Published deltas for the turboquant family in this build (in-tree config,
  `model_executor/layers/quantization/turboquant/config.py`):
  `turboquant_k8v4` +1.17 % PPL (2.6×), `turboquant_4bit_nc` +2.71 % (3.8×),
  `turboquant_k3v4_nc` +10.63 %, `turboquant_3bit_nc` +20.59 %. The 3-bit presets were skipped on
  accuracy alone.

## 3. What this build supports — and the model-side wall

**Platform (verified in-tree, vLLM `0.1.dev20073+g8e685d198`, our patched image):**
`CacheDType` includes `fp8`/`fp8_e4m3`/`fp8_e5m2`, `int8_per_token_head`, `int4_per_token_head`,
`fp8_per_token_head`, `nvfp4`/`nvfp4_4over6`, and the turboquant family. Backend routing
(`v1/attention/backends/registry.py` → `get_kv_quant_mode` + per-backend `validate_configuration`;
sm_120 non-MLA priority FLASH_ATTN → FLASHINFER → TRITON_ATTN → FLEX → TURBOQUANT) accepts them.
`--kv-cache-dtype-skip-layers` allows per-layer native precision.

Per-dtype backend dispatch (verified in-tree at intake; preserved from the pre-R-039 research
draft — all of it is now *unreachable for this model* via the QSA wall below, but the next reader
should not have to re-derive it):

| KV dtype | Backend that serves it | Notes |
|---|---|---|
| auto / fp16 / bf16 | FLASH_ATTN (default) | native |
| fp8 / fp8_e4m3 / fp8_e5m2 (+fp8_per_token_head) | FLASH_ATTN / TRITON_ATTN | — |
| int8 / int4_per_token_head | TRITON_ATTN | per-token-head dynamic scales; int4 needs even head_dim (256 ✓) |
| nvfp4 / nvfp4_4over6 | FLASHINFER | needs the trtllm-gen wrapper path — most fragile option on sm_120 |
| turboquant_* | dedicated TURBOQUANT backend (Triton decode) | Hadamard rotation + Lloyd-Max key quant, interleaved K/V slot packing; presets k8v4 (+1.17 % PPL, 2.6×) / 4bit_nc (+2.71 %, 3.8×) / k3v4_nc (+10.63 %) / 3bit_nc (+20.59 %) — the build's own docstring numbers |

Per-layer precision is a **binary choice** (`--kv-cache-dtype-skip-layers`): listed layers keep
native precision, the rest run the global dtype, sharing one block pool (mixed page sizes aligned
in `interface.py::_align_heterogeneous_kv_block_size`). Caveat: the build's automatic "boundary
protection" (skipping first/last N attention layers for aggressive presets) deliberately returns
`[]` for hybrid models — any 3-bit KV experiment on this model would have **no** automatic
protection and would need its own quality gate.

**Model (the wall):** the QSA attention class — the owner of this model's full-attention layers,
selected because `indexer_n_heads` is present in `config.json` (**config-driven; no flag or env
opt-out**) — guards its constructor:

```python
# vllm/models/qwen3_8_flash_next/nvidia/qsa.py:~187
if model_config.dtype != torch.bfloat16:
    raise NotImplementedError("Qwen3.8-Flash-Next QSA currently requires BF16")
if cache_config.cache_dtype not in ("auto", "bfloat16"):
    raise NotImplementedError("Qwen3.8-Flash-Next QSA requires a BF16 main KV cache")
if getattr(quant_config, "kv_cache_scheme", None) is not None:
    raise NotImplementedError("Qwen3.8-Flash-Next QSA does not support KV quantization")
```

Measured 2026-10-09 (R-039): `--kv-cache-dtype fp8` + seqs=4 clone **failed in ~90 s at model
construction, before any weight load**. The guard makes sense given the design: QSA is a
sparse-attention scheme with a ring buffer and an indexer page table; a compressed main KV cache
would break the indexer's token-level addressing assumptions.

**Implications:**
- *No flag, env, or backend selection bypasses it.* The only routes are patching vLLM's QSA class
  or a model re-export without the indexer fields — both out of scope (P12: official images,
  vendor weights; and the indexer is load-bearing for the model's long-context design).
- Any *newer* vLLM that keeps QSA will carry the same guard unless upstream explicitly adds a
  quantized-KV path for QSA. Worth a one-grep check when A4.3 (newer-vLLM probe) lands, nothing
  more.
- **Generalized lesson (promoted to KNOWLEDGE §3):** KV-cache dtype is a contract between the
  *model's attention implementation* and the platform, not a platform-wide capability. Before
  promising any `--kv-cache-dtype`, grep the model's attention class for a `cache_dtype` guard —
  ~10 s of source reading instead of a load cycle.

## 4. The stepped approach (campaign A4.0 — concurrency at full 262k ctx)

Premise (user directive): **no context reduction**; raise `--max-num-seqs` to what the memory
math delivers. One variable per step (P2), one forked launcher per step (never mutate the proven
`serve-qwen38-flash-next-fp8.sh`), read back the engine's own numbers (P4), record every step
(P9).

| Step | Lever | Expectation | Status |
|---|---|---|---|
| **S1** | `--max-num-seqs` 1→2 (bf16 KV, full ctx) | Arena readback ≥ 2.0×; c=2 works, no preemption; aggregate throughput up, per-request roughly unchanged (comm cost amortized over 2 seqs — the tertiary lever from the bottleneck forensics) | **PASSED w/ caveat (R-041)**: Stage 2 READY 02:20:58, readback 580,063 tok = 2.21×, 0 preemptions, coherence OK (391 / Seine). Bench (temp 0, 256-tok, warmup discarded): c=1 25.0–25.2 tok/s; c=2 per-req 12.9–14.6, **aggregate 25.8 (FLAT, +2.8 %)** — the throughput clause of the gate did not hold: host-bounce all-reduce payload ∝ batch, no amortization (P-J corrected). seqs=2 = concurrent capacity only, not speed. |
| **S2** | `CPU_OFFLOAD_GB` 8→16 per worker (arena growth) | read back new "Maximum concurrency"; if ≥3×, S3 with seqs=3 | planned; cost = slower decode from the H2D weight stream (measure, P10) |
| **S3** | `--max-num-seqs` to the readback ceiling (3–4) | c-sweep to the saturation knee | gated on S2 |
| (alt) | ctx 32–64k + seqs 2–4 (A4.1) | near-linear aggregate at shorter ctx | only if 262k turns out to be unnecessary for the workload |
| **DEAD** | `--kv-cache-dtype` any dtype | — | QSA guard, `qsa.py:187` (R-039). Do not re-attempt without an upstream change. |

**Per-step gate protocol:**
1. **Stage 1 — dummy** (`LOAD_FORMAT=dummy`, ~9 min, no weight I/O): engine init, backend select,
   MTP draft load, CUDA-graph capture at the new batch sizes, HTTP up. Falsifies
   config/shape/backend issues cheaply.
2. **Stage 2 — real load** (~24 min): READY, coherence probes (17×23=391, Paris→Seine), then
   **read back** `GPU KV cache size` / `Maximum concurrency for 262,144 tokens` from the startup
   log and trust *that* number, not the estimate.
3. **Bench (P6):** discard warmup (first 1–2 requests carry lazy compilation); sweep
   concurrency 1/2(/3,4); record steady-state output tok/s, TTFT, aggregate,
   `gpu_cache_usage_perc`, spec-acceptance from `/metrics`; representative shapes, not a toy
   prompt.
4. **Quality (only when KV precision actually changed — not needed for S1–S3, bf16 KV):**
   long-context needle probe at deep positions.
5. RUN-LOG entry before the next step (P9) — raw logs under `/var/tmp/` and `docker logs` are
   overwritten by the next launch.

## 5. Open questions

1. Does an upstream vLLM with a quantized-KV QSA path exist? (One-grep the model file in newer
   tags when A4.3 lands.) Until then the bf16 guard stands.
2. Is S2's H2D cost acceptable? The comm floor (~20–25 ms/token, R-038 bench) dominates; offload
   adds a per-token weight-stream component. Measure at S2 — don't estimate (P10).
3. What is the actual workload's context need? If 262k is rarely used, A4.1 (shorter ctx, higher
   concurrency) beats S2/S3 on aggregate throughput — a user decision (target workload, P11).

## 6. Reproduce / inspect

```bash
# KV arena readback from any run:
docker logs qwen38-fp8-seqs2-serve 2>&1 | grep -E "GPU KV cache size|Maximum concurrency|Available KV cache"
# the guard (any container on the patched image):
docker run --rm --entrypoint sh vllm/vllm-openai:qwen38-flash-next-patched \
  -c "sed -n '180,195p' /usr/local/lib/python3.12/dist-packages/vllm/models/qwen3_8_flash_next/nvidia/qsa.py"
# KV dtype list in this build:
docker run --rm --entrypoint sh vllm/vllm-openai:qwen38-flash-next-patched \
  -c "python3 -c 'from vllm.config.cache import CacheDType; print(list(CacheDType))'"
```

**Cross-refs:** RUN-LOG R-039 (attempt + host driver incident) · `recipe/MODEL-CATALOG.md`
Recipe C (arena snapshot, "tried and rejected") · `KNOWLEDGE.md` §3 Qwen Flash-Next (bf16-KV
fact) · `PROJECT-TODOS.md` A4.0 (campaign) · `serve-qwen38-flash-next-fp8-seqs2.sh` (Step-1
launcher, header carries the full fork rationale).
