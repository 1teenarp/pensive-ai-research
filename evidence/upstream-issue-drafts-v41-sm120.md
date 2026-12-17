# Upstream issue drafts — DeepSeek-V4.1 on sm_120 (2026-12-16 session)

> **FILED 2026-12-16 (user-approved, via gh as 1decodemaster):**
> - Draft 1 → **https://github.com/vllm-project/vllm/issues/75012** (body adapted below; adds the
>   verified `kv_cache_format` signature discovery: the TRTLLM entry point vLLM already calls
>   accepts `nvfp4`/`fp8_dsv41`/`fp8_dsv41_fp4_ca`/`*_inline` and defaults to `"fp8"` — vLLM
>   passes neither `kv_layout` nor `kv_cache_format`).
> - Draft 2 → **comment on https://github.com/vllm-project/vllm/issues/54593#issuecomment-7779755605**
>   (full A/B table + the exchange-rate-changes-with-composition note).
> - Bodies as filed: `/tmp/opencode/gh-issue-kv-sm120.md`, `/tmp/opencode/gh-comment-54593.md`.
> - SGLang PR #45851 status verified via API: **closed unmerged 2026-11-06** (CI red) — cited as
>   prior art with its own measurements, not as merged precedent.

Drafts prepared from RESEARCH-llm-inference-pipeline.md roadmap items #1/#2. **Not filed** —
filing needs the user's GitHub identity (P11). Each draft lists what would make it stronger
at filing time.

---

## Draft 1 — vLLM: V4.1 KV-cache layouts (ue8m0_g32 main + FP4 extra/indexer) not wired for
## SM120/SM121 despite FlashInfer kernel support  → vllm-project/vllm

**Title:** `[Bug/Feature] DeepSeek-V4.1 KV layouts (ue8m0_g32 / FP4) gated to SM100 on SM120 —
FlashInfer 0.7.x ships the sm120 DSV4_1 kernels; vLLM never passes the formats`

**Environment:** `vllm/vllm-openai:nightly` 0.34.1rc1.dev353+g94e09ea83 · flashinfer 0.7.4 ·
2× RTX PRO 5000 Blackwell workstation (sm_120) · TP2 · `deepseek-ai/DeepSeek-V4.1-Flash-1214`
(official checkpoint) · `--cpu-offload-gb 90 --kv-cache-memory-bytes 6442450944 --max-model-len
65536 --max-num-seqs 8`.

**Observation.** On sm_120 the DSV4.1 sparse-MLA path stores the **V4 record set**:

- `models/deepseek_v41/attention.py::_use_v41_mxfp8_kv_record()` returns True only for
  capability family 100 (or Ampere's specialized decode). Every other arch keeps the V4 record:
  *"448 fp8 NoPE + 64 bf16 RoPE plus 7 UE8M0 scales of 64 dims and a pad byte (584 B, 576 B
  pages)"* — used for both the SWA cache and the compressed cache
  (`compressed_bytes_per_token = swa_bytes_per_token` unless `nvfp4_ds_mla`).
- `nvfp4_ds_mla` (288 B compressed record) raises: *"needs the V4.1 KV records, which FlashMLA
  decodes only on SM100"* — but the backend actually selected on sm_120 is
  `FLASHINFER_MLA_SPARSE_DSV41` (FlashInfer-based), not FlashMLA.
- `indexer_kv_dtype='mxfp4'` (68 B/token indexer K rows) raises: *"requires Blackwell datacenter
  GPUs (sm_10x …); sm_120 (consumer Blackwell) and earlier architectures are not supported."*
  The sm_120 indexer therefore runs FP8 rows (132 B/token/layer: 128 fp8 + 4 fp32 scales).
- `v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py::_kv_scale_format_for_model()`
  special-cases only GLM (`arbitrary_fp32`); everything else gets `pow2_fp32`.

**Measured cost (this box, 2026-12-16).** A 6 GiB arena (`--kv-cache-memory-bytes`) yields
**777,527 tokens ≈ 8.3 KB/token effective** (windowed, steady serving). The model's native
FP4-KV spec is ~890 B/token (DeepSeek card + vendor engines report ~920 B/position). On a
host-weight-streamed deployment this converts directly into decode speed: we measured a
**~2 ms/token ITL cost per GiB of VRAM moved between the KV arena and weight residency**
(linear over a 200→90 GiB/worker offload-cap ladder, 1.52× total) — every GiB the KV cache
occupies is a GiB not spent on weights, and on stall-bound decode (100% SM util at ~⅓ idle
power) weight residency *is* the bottleneck.

**The kernels exist in the bundled FlashInfer.** flashinfer 0.7.4 ships
`flashinfer/mla/_sparse_mla_sm120/` whose `_api.py` documents, for `d_qk=512`:
`kv_scale_format="ue8m0_g32"` → **DSV4_1** layout, `ue8m0_g32_inline` → DSV4_1_INLINE, plus an
`extra_fp4` extra-cache argument and a `cake_sparse_mla_dsv41_mixed` JIT family — i.e. the
sm120 kernels read both V4.1 caches (528 B ue8m0_g32 main record; 288 B FP4 extra) already.

**Precedent.** sgl-project/sglang **PR #45851** ("deepseek-v4.1: the V4.1 KV cache layouts on
SM120 / SM121", 2026-10-22) wired exactly this for SGLang: `select_dsv4_kv_layout` returning
V41/V41_FP4 on SM12x behind `SGLANG_DSV4_KV_LAYOUT=v41`, with
`flash_mla_with_kvcache_sm120` passing `kv_scale_format="ue8m0_g32"` + `extra_kv_fp4` to
FlashInfer's `SparseMLASm120Wrapper`. Same FlashInfer kernels, same problem, solved engine-side.

**Ask.** Expose the V4.1 layouts on SM120/SM121 in vLLM's DeepseekV41 path (cache writers +
plan-time `kv_scale_format` + indexer dtype), initially behind an opt-in env/flag with the V4
layout as default. If the SM100-only gates are deliberate for sm_120 (accuracy? untested
kernels?), a pointer to the reason would let us stop re-deriving it — today the raise text
attributes the limit to *FlashMLA*, while the selected sm_120 backend is FlashInfer-based,
which suggests the gate may be backend-confused rather than kernel-absent.

**Data we can add on request:** per-token footprint arithmetic by component (SWA/compressed/
indexer/SWA-window), the cap↔residency exchange-rate ladder, stall-signature traces (SM util vs
power during decode), A/B of arena size vs decode ITL.

---

## Draft 2 — comment material for vllm-project/vllm#54593 (do NOT open a duplicate issue)

**Status verified 2026-12-16 (PR page read):** #54593 is still **open**; PR #54610 (expert-
priority default) was **closed unmerged 2026-10-20** by its author — so the declaration-order
pathology is in *every* public build, including our dev353 (verified: no prioritization logic
anywhere in `model_executor/offloader/uva.py`; `make_layers` feeds layer order 0→N).
The thread's own measurements (Arc Pro B70 32 GiB, TP1, Qwen3.8-Flash-Next MXFP4+FP8,
`--cpu-offload-gb 47`): main default **2.74–3.04 tok/s** vs `--cpu-offload-params experts`
**7.11–9.03 tok/s** — **2.6× from placement semantics alone**, on a model shape similar to
ours (small dense, dominant experts). Also in-thread: #62060 (stage UVA-offloaded experts in
VRAM for large steps, open) and #57472 (respect the budget for UVA params, draft) are adjacent.

Our A/B (`--cpu-offload-params experts` vs default at an identical 90 GiB cap on
DeepSeek-V4.1-Flash-1214 TP2, dev353) contributes: placement readbacks ("Total CPU offloaded
parameters", "Model loading took X GiB") + ITL delta + the concurrency-knee curve, quantifying
how much the declaration-order fill costs on a wide-MoE + host-streaming setup. **File as a
comment with the measured numbers once the A/B result is in.** Caveat to include: TSUMUGI-XE's
finding that identical prompts under concurrency share expert fetches (inflates aggregate) —
our probes use varied prompts.

Related, already-open and covering the *adaptive* direction (no action, cite only):
- #66368 (EPLB-slot-tier expert residency; learned placement +5% decode on their setup)
- #57794 (RFC: expert-granular MoE residency from EPLB statistics — includes the
  no-lookahead argument for why per-token swap-on-demand prefetch can't work)
- #51710 / #29941 (prefetch offloader — **layer-granular bulk DMA per forward**, see KNOWLEDGE
  §2 note: it re-streams entire offloaded layers every forward, so it is a prefill/fit
  mechanism, not a decode accelerator for wide MoE; do not cite it as "expert prefetch" support)

---

## Draft 4 — vLLM: UVA offloader's pinned CPU tensor is freed immediately; pages survive only as
## driver-held registrations ("ghost pages") — invisible in RSS, NUMA placement uncontrolled
## → vllm-project/vllm  **[NOT FILED — mechanism is [inferred]; repro + minimal probe first]**

**Observation (2026-12-16, dev353, DeepSeek-V4.1-Flash-1214 TP2, `--cpu-offload-gb 90
--cpu-offload-params experts`).** `UVAOffloader._maybe_offload_to_cpu` does:

```python
cpu_data = p.data.to(device="cpu")
if self.pin_memory: cpu_data = cpu_data.pin_memory()
...
p.data = get_accelerator_view_from_cpu_tensor(cpu_data)   # cpu_data is a LOCAL
```

`cpu_data` goes out of scope at return → the pinned CPU tensor is freed (munmap) while the device
view keeps pointing at the pages. Measured: host Shmem 608 GiB vs ~247 GiB summed RSS of all living
container processes; the container cgroup `memory.numa_stat` charges the full 608 GiB as shmem
(~360 GiB mapped by nobody). The GPU still reads those pages correctly (DMA needs no CPU mapping —
the driver registration holds them), so this is not (yet) a correctness bug, but:

1. **Host-RAM accounting is opaque** — every process-level tool (RSS, numastat -p, top) undercounts
   an offloaded serve by ~60 %; only cgroup numa_stat tells the truth. We spent a prior session
   ("319 GiB unattributed Shmem") unable to explain our own footprint.
2. **NUMA placement of the hot path is uncontrolled** — pages land wherever the allocating thread
   faulted, not per any affinity policy; we observed a node with no GPU holding ~185 GiB ≈ one
   rank's entire offloaded footprint, i.e. a plausible remote-read penalty on a stall-bound decode.
3. **Teardown hazard** — pages whose only liveness is a driver registration are at the mercy of
   unregistration ordering (we have seen 20–25-min delayed SIGKILLs on containers with large
   pinned footprints).

**Ask (if confirmed by a minimal repro):** keep the pinned CPU tensor alive alongside the view
(a reference in the offloader's state), or expose a memory policy hook so deployments can control
placement; either makes the footprint auditable and locality-tunable.

**Repro sketch:** serve any UVA-offloaded MoE with a binding cap; compare `Shmem` in
/proc/meminfo + cgroup `memory.numa_stat` against summed process RSS; expect a large gap equal to
the offloaded volume.

---

## Draft 3 — KTransformers regime-B status (no filing; tracking note)

KT issue kvcache-ai/ktransformers#2213 ("Support for Deepseek V4.1 Flash", open since
2026-09-21, last update 2026-10-25) — no native KT support yet. The working regime-B path for
this family today is third-party patch stacks (05yuki/yuzuri-deepseek-v4.1-flash-1017: SGLang +
patched kt-kernel, CPU MXFP4 experts on AVX2, engram read from disk; **57.0 tok/s decode on
2× 16 GB GPUs**, 1M ctx, accuracy verified against the reference implementation) — P12-barred
as a serving path, but it is the existence proof that regime B works for `deepseek_v41` +
Engram, on hardware far weaker than ours, and its kt-kernel patches are being offered upstream
(KT issue #2276). **Use:** standing reopen candidate for this box (EPYC 7663 has no AMX — the
AVX2 MXFP4 kernels are the relevant ones); revisit if/when #2276's patches land upstream or the
user amends P12.
