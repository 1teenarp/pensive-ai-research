# Model Catalog & Recipes — "pensive" build

Date: 2026-09-06, RAM/driver notes updated 2026-09-10 (RAM figure below is nameplate; **live RAM is
currently ~751 GiB, 6 of 8 DIMMs — 2 confirmed-bad ones pulled for RMA** — see `SYSTEM-SPEC.md`'s
hardware-status banner for the live table, do not assume 1 TiB is available right now. The
driver/library version mismatch found 2026-09-10 that was blocking all GPU containers host-wide is
**resolved as of 2026-09-15** — both `/proc/driver/nvidia/version` and `modinfo nvidia` now read
580.178.04. Re-check that pair if any container fails at init; it looks model-specific but isn't.)
Purpose: a catalog of models present under `/trunk/ai/huggingface/models/`, with the **serving
settings that are known to work (or worked in the past)** on this box (2× RTX PRO 5000 72 GB Blackwell
= ~144 GB VRAM, 1 TiB RAM nameplate, EPYC 7663 56c, single socket 4-NUMA (NPS4)).

> Recipe launchers live in the sibling `recipe/` folder. The launch script that reproduces the
> currently-working server is `recipe/serve-qwen38-27b-fp8.sh` (Recipe B — since 2026-11-15).

---

## Quick reference — the models we've actually served

| Model | Format | On-disk | VRAM needs | Status | Settings |
|---|---|---|---|---|---|
| **Qwen/Qwen-Image-2.1** | T2I + edit DiT (`QwenImage21Pipeline`: DiT ~7.1B bf16 32L + Qwen3-VL ~8.8B TE + VAE), via **vLLM-Omni** whole-card residency (NO offload); 50 steps; `/v1/images/generations` | 31 GB on disk | **32.5 GiB VRAM** (GPU0 beside bge-m3) + 0 host RAM | ✅ **Proven 2026-12-08 (R-080): ~20 s per 1024² image** (2 reqs, seed 7, valid coherent PNGs; engine counter 19.73 s), UP 105 s, EDAC CE delta 0, bge-m3 unaffected. On GPU0 per user directive (MiniMax stopped R-079, restore = its launcher). Stage 5 pushed (R-081). Edits/IT2I path tested (R-082): identity-preserving multipart edits, ~23 s steady. | `QWEN-IMAGE-21-RECIPE.md`, `serve-qwen-image-21.sh`, R-080…R-082 |
| **MiniMaxAI/MiniMax-H3-Image** | T2I + image-edit DiT (33.1B bf16) + Qwen3-VL-32B TE + FP32 VAE, via **vLLM-Omni** DLO layerwise offload (dit+text_encoder); 6-step no-CFG; `/v1/images/generations` + `/v1/images/edits` | 123 GB on disk | **~8 GiB idle VRAM** (9.9 GB total on GPU0 incl. bge-m3) + ~124 GiB pinned host RAM | ✅ **Proven 2026-12-08 (R-077): 16 s per 1024² image, co-located with bge-m3 on GPU0 :8101, bge-m3 unaffected, EDAC CE delta 0.** 4/4 grocery PNGs. Stage 5 pushed (R-078): `run.sh` + `pensive.metadata` in the model dir. | `MINIMAX-H3-IMAGE-RECIPE.md`, `serve-minimax-h3-image.sh`, R-077 |
| **BAAI/bge-m3** | Embedding (XLMRobertaModel, 568M dense, CLS+normalize; **dense vectors only** — no sparse/ColBERT via vLLM) | 2.27 GB fp32 | **1.06 GiB** bf16 — trivial | ✅ **Proven 2026-12-06 (R-076): 8.9 ms single / 1284 emb/s @ batch-256 (compiled); cos 0.9999 vs fp32 reference. No KV pool (encoder-only).** Serving :8100 / GPU0 — replaced inkling2-mini per user (restore = inkling launcher defaults) | `BGE-M3-RECIPE.md`, `serve-bge-m3.sh`, R-076 |
| **Qwen/Qwen4-35B-A3B-FP8** | FP8 MoE (35B / 3B act + 20B ngram table + 2B MTP; 40L: 3× GDN + 1× QSA per block, 256 exp/8+1 tok, native 1M ctx, multimodal, `Qwen4MoeForConditionalGeneration`) | 57 GB | **whole GPU** (~36.5 w + 20.5 host ngram + KV at 1M) | 🟡 **Stage 0–3b PASSED 2026-12-04/05 (R-071/072/073/075, first run): arch registered, 33/33 shards, full 1M ctx, graphs ON + MTP 2 tok → ~157 tok/s bs=1** (~10.5 → ~157 from eager). KV 3,499,341 tok (3.34× @1M). Coherent outputs; 1,035,023-tok prompt served. Serving :8099 / GPU1 (GPU0 held by non-pensive). | `QWEN4-35B-A3B-FP8-RECIPE.md`, `serve-qwen4-35b-a3b-fp8.sh`, RUN-LOG R-071…R-075 |
| **thinkingmachines/Inkling-2-Mini** | NVFP4 MoE loop (24L, 128 exp/8 tok, 3-pass core, 20 SWA+4 full attn, ViT, DSpark-7 draft) | 19.5 GB | **whole card** (util 1.0: 23.1 w + 4.1 act + 1.2 graphs + 43.9 KV) | ✅ **Proven 2026-12-04 (R-064…R-070): ctx ceiling 512,000 tok (1.01×, native 1M unreachable), decode 152–172 tok/s bs=1, long prefill ~3,900 tok/s.** **Stopped 2026-12-06 (R-076) per user — GPU0 re-assigned to bge-m3 (:8095); restore = `bash recipe/serve-inkling2-mini.sh --serve`** (defaults :8098; inspect snapshot `evidence/2026-12-06-inkling2-mini-serve-inspect.json`) | `INKLING2-MINI-RECIPE.md`, `serve-inkling2-mini.sh`, R-064…R-070 |
| **sarvamai/sarvam-30b-gguf** | GGUF Q4_K_M MoE (30B total / **2.4B act**, `bailingmoe2`) | 18 GB | 21.2 GB — **1 GPU** | ✅ **Proven 2026-12-04 (R-060/R-061/R-062): 318.8 tok/s @ bs=1, ~610 tok/s aggregate @ np=4, full 131k ctx, 40 s load — fastest per-active-param serve in this catalog.** Thinking model (budget ~600–900 tok for the think block). Serving on :8097 / GPU1 (inkling-llamacpp stopped to make room — restore cmd in launcher header) | `SARVAM-30B-RECIPE.md`, `serve-sarvam-30b-gguf.sh`, R-060 … R-062 |
| **nvidia/Qwen3.8-Flash-Next-NVFP4** | NVFP4 MoE (125B total / 6B act, +51B ngram) | 124 GB | ~54 GB/GPU + KV (PLE to RAM) | ✅ **Proven — re-proven 2026-11-14 (R-055/R-056) with P2P on: 72–74 tok/s; serving now** | See "Recipe A" below |
| **Qwen/Qwen3.8-27B-FP8** | FP8 dense (27B, hybrid linear-attn, VLM-capable, in-ckpt MTP) | 29 GB | ~1 GPU (29.3 w + 32.6 KV = 479,960 tok) | ✅ **Proven 2026-11-15 (R-057/R-058): 22.6–24 tok/s eager + MTP ~2.8×; 262k-native ctx; serving now** | See "Recipe B" below |
| **unsloth/Qwen3.8-27B-NVFP4** | NVFP4 dense (27B) | 22 GB | ~1 GPU comfortable | ✅ **Worked in past** (llama.cpp/vLLM) | See "Recipe B" below |
| **Qwen/Qwen3.8-Flash-Next-FP8** | FP8 MoE (same arch as Recipe A, heavier weights) | 173 GB | ~60.5 GB/GPU weight (8GB/wkr offloaded) + KV | ✅ Proven (was CURRENT; superseded 2026-11-15 by Recipe B for the fast/lean tier), 256K ctx, ~20-24 tok/s | See "Recipe C" below |
| **nvidia/GLM-5.3-Flash-NVFP4** | NVFP4 MoE (320B total / 18B active, ModelOpt, bf16 KV per ported kernel) | 190.5 GiB | TP2 + 32 GB/wkr CPU offload | 🟠 **Offload tier — PROVEN 2026-09-24 (R-020), serving: ~2.4–2.5 tok/s measured** (eager, no MTP, comm-bound — NCCL spin-wait signature; correctness probe passed, coherent output). sm_120 NoPE block (R-014/R-015) solved in `pensive/glm53-flash:nope-sm120-617d0cc` (vendor-fork base + Apache-2.0 `glm53_sparse_mla` kernel, P12-clean). Kernel limits settled: **bf16 KV (never `auto`), `BLOCK_SIZE=256` (R-017/R-018), eager (CG `NEVER`), 32 heads/rank (=TP2)**. Stage 3 next: MTP. | `GLM-53-FLASH-NVFP4-RECIPE.md`, RUN-LOG R-014 … R-020 |
| **zai-org/GLM-5.3-Flash (KTransformers)** | FP8 MoE (320B/18B), CPU-expert path | 305 GB on disk; GPU0 attention only | ✅ **Serving since 2026-10-01 (R-029/R-031): ~5.81 tok/s bs=1 (2.4× the vLLM NVFP4 path), full 501,025 ctx, long-prompt layerwise prefill regression-tested.** Concurrency swept (R-028): aggregate 5.83→7.05 tok/s at N=1→4 — sublinear, DRAM-bound. | `GLM-53-FLASH-KT-RECIPE.md`, RUN-LOG R-022 … R-031 |
| **nvidia/DeepSeek-V4.1-Flash-NVFP4** | NVFP4 MoE 763B (16B act) + mxfp4 Engram (ModelOpt), 1M ctx, DSpark spec | 429 GB on disk | 🔴 **Blocked 2026-10-18 (R-045→R-048): model *construction* ramps host memory ≥672 GiB with no plateau — cannot complete at TP2 in 751 GiB** (UVA offloader during `make_layers`; ~243 GiB pinned unattributed). FP8 variant closed earlier (R-044). Reopen conditions: more RAM (**met 2026-12-15** — FP8 sibling PROVEN on 1003 GiB, R-086; ramp plateaus at 786 GiB per R-085 correction), KT-style CPU-expert path, or upstream pinning fix. NVFP4 itself untested; needs CUDA ≥ 13 image (R-085). | `DEEPSEEK-V41-FLASH-RECIPE.md`, RUN-LOG R-042 … R-048, R-084…R-086 |

---

## Recipe A — Qwen3.8-Flash-Next-NVFP4 (native context, CUDA graphs)

> **2026-11-14 (R-055/R-056): re-proven end-to-end with the P2P guard retired — 72–74 tok/s.** The
> launcher was modernized to match the FP8 sibling: `NCCL_P2P_DISABLE` knob (default **0**) +
> `iommu=pt` preflight + a `LOAD_FORMAT=dummy` stage + exclusivity/model-present/capture-liveness
> gates. Proof chain: integrity gate PASSED on the boot (0/1,048,576 mismatches; NCCL `P2P/CUMEM`;
> 19.76 GB/s @256M) → dummy ~10 min → real 124 GB ~18 min cold-cache → probes 391/Seine ✓ →
> **74.3/72.5/72.3 tok/s** steady (ITL counters agree). Attribution open (P10): new board, all 8
> DIMMs, driver 595, P2P large-msg 3.7× — decode small-msg AR latency is flat (~48 µs), so P2P
> alone does not explain decode. Probe gotcha: answers arrive in `message.reasoning` +
> `message.content`, and ~43 reasoning tokens precede the answer — `max_tokens` ≤16 reads as an
> empty/failed response.

**Model:** `nvidia/Qwen3.8-Flash-Next-NVFP4` — `Qwen4ExpForConditionalGeneration`
(48 layers, hidden 2560, 24 heads / 2 KV heads, 512 experts / 10 per tok, native **262,144** context,
51B n-gram/PLE table, MTP). Routed experts NVFP4; attention/shared BF16; MTP+ngram FP8 (separate
`model-fp8-mtp-ple.safetensors`).

**Working settings (launched via `recipe/serve-qwen38-flash-next-nvfp4.sh`):**
- Image: `vllm/vllm-openai:qwen38-flash-next-patched` (base `qwen38-flash-next`, patched
  `_get_ple_embedding_quant_method` to select the FP8 PLE method under NVFP4).
  Base is a **public Docker Hub tag** (vllm org, cu130); the patch layer is local and now
  reproducible via `recipe/build-qwen38-image.sh` (build context in `recipe/qwen38-image-build/`,
  not `/tmp`). Rebuilt 2026-10-05 after the OS reinstall (R-032/R-033): the September patch was
  re-based — the env-gated block now inserts BEFORE the `Fp8Config` guard, because upstream
  `ple_layer.py` gained an `is_checkpoint_fp8_serialized` guard that the old insertion point
  landed inside. In-image vLLM `0.1.dev20073+g8e685d198` verified identical to the Sept reference.
- TP2 (`--tensor-parallel-size 2`), `--quantization modelopt`.
- `--max-model-len 262144 --max-num-seqs 2` (native context; need low concurrency for KV budget).
- `--gpu-memory-utilization 0.90 --disable-custom-all-reduce`.
- `--max-parallel-loading-workers 1` (serialize weight-load burst).
- **CUDA graphs ON** (do NOT pass `--enforce-eager` — gives ~4× decode).
- Env: `NCCL_P2P_DISABLE=0` (**retired 2026-11-14, R-055/R-056** — was hardcoded `1` since R-000c;
  `iommu=pt` fixed peer DMA, R-049/R-050; the launcher preflights the kernel flag and dies loudly
  without it), `VLLM_PLE_CPU_OFFLOAD=1`, `VLLM_QWEN38_PLE_FP8_SCALE=1`, `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Docker opts: `--cap-add SYS_PTRACE`, `--security-opt seccomp=unconfined/apparmor=unconfined`
  (for the PLE-offload `pidfd` handshake).
- Host: GPU power cap `nvidia-smi -pl 250` (reduces fabric draw on this marginal DIMM).
- **While DIMM isolation testing is in progress** (see `SYSTEM-SPEC.md` banner): the script also
  auto-detects a memory-less GPU-local NUMA node and sets `NCCL_CUMEM_HOST_ENABLE=0` when needed, to
  avoid a `cuMemCreate` segfault at NCCL init. Launch via the script, not a hand-copied command, so this
  stays correct as DIMMs are added back.

**Measured performance (native context):**
- **2026-09-06 baseline (pre-repair box): ~39–55 tok/s** decode with CUDA graphs (~4× faster than
  `--enforce-eager` ~12 tok/s).
- **2026-11-14 re-proof (R-056, new board, all 8 DIMMs, driver 595, P2P on): 72–74 tok/s** steady
  (3× 256-tok, warmup discarded, ITL counters agree). Treat the old band as machine-state-dependent;
  re-baseline after hardware changes.
- GPU VRAM during serve: ~65 GB/GPU — weights 39.8 GiB/rank + KV arena 22.57 GiB
  (**1,804,670 tokens = 6.88×** concurrency at full 262k ctx).

**Hardware caveat:** this model's heavy both-GPU weight-load + PLE host-RAM offload has triggered the
**data-fabric sync-flood reset** multiple times (see `power-trip-instances.md` Instances 2/4/5) on the
marginal DIMM (channel G / MM4). The burst-reduction flags + 250 W cap + PLE offload (**not** `--enforce-eager`)
keep it stable. Expected final fix = memtest + RAM downclock + GPU→Gen3.

---

## Recipe B — Qwen3.8-27B (PROVEN 2026-11-15 — currently serving)

**Launcher:** `recipe/serve-qwen38-27b-fp8.sh` (`--check` → `--dummy` → `--serve` → `--wait`).
Staged ladder proven in RUN-LOG **R-057** (dummy, 166 s) and **R-058** (real, 302 s). Port **8096**,
container `qwen38-27b-fp8-serve`.

**Model:** `Qwen/Qwen3.8-27B-FP8` (29 GiB) — `Qwen3_5ForConditionalGeneration`: 27B **dense
hybrid-attention** — 64 layers, 48 linear-attention + 16 full-attention (`full_attention_interval:
4`), GQA 4 KV heads × head_dim 256, native **262,144** ctx, vision tower (`outside.safetensors`),
**in-checkpoint MTP draft head** (`mtp.safetensors`). Block-scaled FP8 e4m3 (128×128);
`lm_head`/embeddings/visual unquantized. 68 shards (66 `layers-N` + mtp + outside) + index.

**Serving config (all measured 2026-11-15):**
- Image `vllm/vllm-openai:qwen38` (vLLM 0.1.dev19754, transformers 5.15.0 — vendor recipe requires
  ≥ 0.17 / transformers ≥ 5.8). **No `--quantization` flag** — block-scaled FP8 auto-detects; on
  sm_120 vLLM disables DeepGEMM for `qwen3_5_text` and falls back to CUTLASS (vendor-verified on
  2×5090, confirmed here).
- TP1 on one 72 GB card: weights 29.3 GiB + KV 32.6 GiB → **479,960 KV tokens**, 1.83× concurrency
  at full 262k ctx. No PLE, no CPU offload, no TP comm machinery.
- Backend: FLASH_ATTN (v2) for full-attn layers. `--enforce-eager` (graphs = next lever).
- MTP: `{"method":"mtp","num_speculative_tokens":3}` — drafter resolved (`Qwen3_5MTP`), emb+lm_head
  shared with target. **Measured 2.81 tok/round ≈ 2.8× decode** (889 gen / 316 rounds);
  ~60 %/position acceptance (eager; vendor saw 0.771 on 5090 with graphs).
- Parsers: `--reasoning-parser qwen3 --tool-call-parser qwen3_coder --enable-auto-tool-choice`
  (vendor). Plus `--mm-encoder-tp-mode data`, `VLLM_USE_RUST_FRONTEND=1`.
- **Measured decode: 22.6 / 24.0 tok/s** at bs=1, 256-tok completions, eager (warmup discarded).
  Expect a solid jump from CUDA graphs (house lever #1, ~4× elsewhere on this box) — untested here.

**What changed vs the old Recipe B note:** the "recommended" command below was a reference snippet
(violating P3 — no launcher, unverified flags like `--quantization modelopt`, which is wrong for
this checkpoint — it's block-scaled FP8, not ModelOpt). The staged run replaced it. The old note is
kept below for history.

<details><summary>Old (pre-launcher) reference note — superseded</summary>

**Model:** `unsloth/Qwen3.8-27B-NVFP4` (22 GB) — `Qwen3_5ForConditionalGeneration`
(64 layers, hidden 5120, 24 heads / 4 KV heads, native 262,144 context), `compressed-tensors`
quantization. Also on disk: `Qwen/Qwen3.8-27B` (BF16, 52 GB), `Qwen/Qwen3.8-27B-FP8` (29 GB),
`ggml-org/Qwen3.8-27B-GGUF` (57 GB), and abliterated variants.

**Past usage** (from `README-ramoffload-research.md` / earlier work):
- Served via llama.cpp (`Qwen3.8-27B-BF16`, 51 GB GGUF) + draft/MTP model, ~72.7 GB VRAM footprint
  (67.8 GB GPU0 + 5 GB GPU1), using a 2-GPU **speculative decode** split.
- The **NVFP4 (22 GB)** and **FP8 (29 GB)** variants fit comfortably on a **single GPU** — the ideal
  fast/lean tier alongside a larger model.

**Recommended (vLLM, single GPU or TP2):**
```
vllm serve /trunk/ai/huggingface/models/unsloth/Qwen3.8-27B-NVFP4 \
  --tensor-parallel-size 1 --quantization modelopt --max-model-len 131072 \
  --gpu-memory-utilization 0.90 --enable-auto-tool-choice --tool-call-parser qwen3_xml
```
(For a 27B dense model TP1 is fine — it fits one 72 GB card with headroom; no PLE/offload needed.)
</details>

---

## Recipe C — Qwen3.8-Flash-Next-FP8 (current, native 256K context, spec decode)

> **Re-verified on the reinstalled host 2026-10-05 (R-033/R-034):** images rebuilt (R-032),
> `--dummy` PASSED ~9 min, real 173 GB load READY ~24 min, coherence probes passed, **20.6 tok/s
> steady state** (3× 256-tok, warmup discarded) — back in the proven band. Host survived, but
> **67 CECC corrected machine-check events since boot (several in the load window)**: pre-fault
> signature — keep telemetry armed (B5) and apply `sudo nvidia-smi -pl 250` before sustained use.
> Model path now `/trunk/ai/huggingface/models/Qwen/Qwen3.8-Flash-Next-FP8` (launcher default).

> **2026-10-23 (R-051/R-052): P2P enabled — decode unchanged, comm concern retired.** After
> `iommu=pt` fixed peer DMA (KNOWLEDGE §1, R-050), the launcher's `NCCL_P2P_DISABLE` default
> flipped 1→0 (with an `iommu=pt` preflight). Stage-1 dummy PASSED (KV readback identical,
> 578,668 tok); Stage-2 A/B: **22.7–30.1 tok/s vs the 20.6–25.2 P2P-off band — no significant
> decode change**, as predicted by the bench (small-message AR latency flat ~48 µs @8K; only
> large-message busbw improved 3.7–3.8×). TTFT reference (same boot, no historical baseline):
> **~1.7 s @ ~4,400-token prefill** (~3.9k tok/s prefill). Decode on this recipe is now
> demonstrably **kernel-bound (batch-1 FP8 MoE), not comm-bound**: ~104 ARs/round × ~48 µs ≈ 5 ms
> comm floor vs ~35–48 ms/round measured. `CUSTOM_ALL_REDUCE=1` retested and still fails
> (`custom_all_reduce.cuh:164 'invalid argument'`, R-053) — arch-blocked on sm_120 independent of
> the peer-DMA fix. `NCCL_PROTO=LL128/LL` probes moved nothing (R-054).

**Model:** `Qwen/Qwen3.8-Flash-Next-FP8` — same `Qwen4ExpForConditionalGeneration` architecture as
Recipe A (48 layers, 512 experts/10-per-tok, native 262,144 ctx, 51B-param n-gram/PLE table), just
native FP8 (1 byte/param) instead of NVFP4 (0.5 byte/param) — chosen over NVFP4 for precision, at the
cost of ~2x the GPU-resident weight footprint. Launcher: `recipe/serve-qwen38-flash-next-fp8.sh`
(defaults already match the config below — see the script header for the full "what was tried" log).

**Working settings:**
- Same patched image as Recipe A (`vllm/vllm-openai:qwen38-flash-next-patched`) — this checkpoint's
  PLE table has the identical layout the image's FP8-PLE-selector patch targets, confirmed via
  config.json/index.json inspection, no new patching needed.
- TP2, `--cpu-offload-gb 8` per worker (shaves GPU-resident weight to make room for full-context KV —
  without it, `--gpu-memory-utilization 0.95` alone isn't enough headroom at 262144 ctx).
- `--max-model-len 262144 --max-num-seqs 1` (native context; tight VRAM margin needs low concurrency).
- `--gpu-memory-utilization 0.95` (higher than Recipe A's 0.90 — margin is much tighter here).
- **CUDA graphs ON** (do NOT pass `--enforce-eager`) — smaller win than Recipe A's ~4x (only ~1.4x,
  11.5 vs ~8 tok/s), itself evidence the bottleneck is cross-GPU TP communication over this box's
  no-NVLink/no-P2P interconnect, not kernel-launch overhead.
- **MTP speculative decoding**: `--speculative-config '{"method":"mtp","num_speculative_tokens":4}'`.
  Confirmed working despite the comm-bound TP setup (~65-70% avg per-token acceptance). **5 crashes**
  (`QSA ring capacity 12 must divide the attention block size 1616` — the attention block size is
  computed dynamically from mamba/attention page-size alignment, not a simple formula; 4 is the
  tested ceiling, don't assume higher values work without retesting).
- Env: `NCCL_P2P_DISABLE=0` (default since 2026-10-23, R-050/R-052 — needs `iommu=pt` on the
  kernel cmdline, which the launcher preflights; was 1 as a correctness guard until the fix),
  `VLLM_PLE_CPU_OFFLOAD=1`, `VLLM_QWEN38_PLE_FP8_SCALE=1`,
  `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `NCCL_CUMEM_HOST_ENABLE` auto-detected per-launch (as of
  2026-09-10 both GPU-local NUMA nodes have memory again, so this resolves to unset/default — it was
  forced to `0` during the 4-DIMM isolation-testing low point when GPU0's local node was memory-less;
  the check is harmless to keep running for whenever DIMMs move again).
- **Do NOT** set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` if also using
  `--kv-offloading-size` — the two are incompatible (vLLM raises a pydantic ValidationError). Not used
  in the final config (see "tried and rejected" below).
- **Pipeline parallelism (TP=1 PP=2) is a dead end for this model** — `VLLM_PLE_CPU_OFFLOAD` has an
  explicit vLLM guard against PP, since the mandatory PLE offload doesn't support it.
- **KV-cache CPU offload (`--kv-offloading-size`) doesn't extend a single sequence's live context** —
  it's for cross-request prefix-cache reuse, not paging one request's active KV beyond GPU capacity.
  Didn't help reach 256K context; weight offload (`--cpu-offload-gb`) is the right lever for that.
- **KV-cache quantization (`--kv-cache-dtype fp8` / int4 / nvfp4 / turboquant) is a dead end for
  this model** (2026-10-09, R-039) — the QSA attention class (this model's full-attention owner,
  selected because `indexer_n_heads` is in config.json; no flag/env opt-out) hard-requires the main
  KV cache to be bf16: `cache_dtype not in ("auto","bfloat16")` →
  `NotImplementedError: QSA requires a BF16 main KV cache` (`qsa.py:187`), and any
  `kv_cache_scheme` is rejected too. The build has all those KV dtype paths — the model refuses them.
  Concurrency at full 262k ctx therefore comes from the bf16 arena ceiling (read back 2.21x =
  580,063 tok → `--max-num-seqs 2`) or from more weight offload, **not** from KV shrinking.
- **Concurrent sequences as a *throughput* lever is FALSIFIED on this box** (2026-10-10, R-041,
  measured): `serve-qwen38-flash-next-fp8-seqs2.sh` (`MAX_NUM_SEQS 1→2`, one variable vs this
  recipe) benched at full ctx — temp 0, 256-tok gens, warmup discarded: c=1 25.0–25.2 tok/s;
  c=2 per-req 12.9–14.6, **aggregate 25.8 (flat, +2.8 %)**; 0 preemptions; arena readback 580,063
  tok = 2.21×. Mechanism: host-bounce all-reduce payload ∝ batch (no NVLink/P2P), so per-token comm
  cost is invariant under batching (KNOWLEDGE P-J, corrected). The seqs2 clone is kept as an opt-in
  **capacity** config (2 concurrent 262k-ctx sessions at ~half speed each), not a faster default.

**Measured performance (native 262144 context, real weights, steady-state via vLLM `/metrics`):**
- **~20-24 tok/s** with CUDA graphs + spec decode (vs. ~8 tok/s eager baseline, ~11.5 tok/s CUDA
  graphs alone) — a ~2.5-3x overall improvement. **Judge throughput only after a couple of warm-up
  requests** — the first 1-2 requests after a fresh restart are much slower (one-time lazy compilation
  on the spec-decode path), not representative of steady state.
- GPU-resident weight: 54.48 GiB/rank (with the 8GB/worker offload applied); KV cache: ~8.9-10.5 GiB
  available per GPU at `gpu-memory-utilization 0.95`, comfortably covering the ~3.28 GiB/GPU that full
  262144-token context needs.
- Per-user real-world experience ranges ~10-24 tok/s depending on prompt/acceptance; the numbers above
  are vLLM-side steady state. See the bottleneck investigation below for *why* it sits there.
- **seqs=2 @ full ctx (R-041, 2026-10-10, temp 0):** c=1 steady 25.0–25.2 tok/s (3×256-tok);
  c=2 per-req 12.9–14.6, **aggregate 25.8 tok/s — throughput-neutral**. So `--max-num-seqs 2`
  buys concurrency, not speed (see the falsified-lever bullet above).

### Live runtime memory-location snapshot (2026-09-10 12:54, healthy serve, DRIVER NOW MATCHED)

Verified against a live `qwen38-flash-fp8-serve` using `nvidia-smi --query-compute-apps`, `/proc/*/status`
(RSS), `/proc/*/fd`, and the model `index.json`. This shows *where each inference component actually
lives* at runtime (the "disk vs RAM" split the header's VRAM math estimates):

| Component | Location | Live size | Notes |
|---|---|---|---|
| Transformer/MoE weights (FP8) | GPU, TP2 split | ~57.6 GiB/card (~115 GiB total) | among "weights + non-torch" consumed memory |
| PLE n-gram lookup table | **Host RAM** (`PleOffloadWorker`) | ~48.7 GiB (~50 GB RSS) | `VLLM_PLE_CPU_OFFLOAD=1` streams it from RAM |
| KV cache + Mamba state | GPU | ~8.87 GiB/card | 580,063 tokens, `--max-model-len 262144` |
| CUDA graphs | GPU | 0.32 GiB/card | capture sizes 1,2,4,8 |
| Activations (peak) | GPU | ~1.03 GiB | — |
| Checkpoint (read-only) | Disk `/buffer/cache/models/Qwen3.8-Flash-Next-FP8` | 173 GiB / 131 shards | 48.7 GiB is the PLE table retained on disk |
| Host RAM total | System | ~751 GiB, ~660 GiB free | — |

Key takeaway: the model is **RAM-heavy, not just VRAM-heavy** — the ~48.7 GiB n-gram/PLE table is the
single largest component and lives in **host RAM**, not video memory. This is why `VLLM_PLE_CPU_OFFLOAD=1`
+ `--cpu-offload-gb 8` are load-bearing for this recipe: without PLE offload the table would have to
fit in VRAM (~115 GiB weights + ~49 GiB PLE ≫ 146 GB usable).

Useful one-shot status check:
```bash
docker logs qwen38-flash-fp8-serve 2>&1 | grep -E "Available KV cache memory|GPU KV cache size|consumed memory"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
# PLE offload worker host-RAM footprint:
docker top qwen38-flash-fp8-serve | awk '{print $2}' | while read p; do
  [ -n "$p" ] && grep -qs PleOffload /proc/$p/comm && awk '/VmRSS/{print "PleOffloadWorker rss=" $2/1024 " MB"}' /proc/$p/status
done
```

### Generation-speed bottleneck investigation (2026-09-09, live server forensics)

Question: why does decode top out at ~10-24 tok/s? Investigated a 7-h-old live serve via vLLM
`/metrics`, `nvidia-smi`/DCGM, `nvidia-smi topo -m`, `numactl -H`, kernel cmdline, and model
config.json. Evidence:

| Observation | Value | Rules in/out |
|---|---|---|
| Mean inter-token latency | 156 ms/token (lifetime); steady MTP rounds ~154 ms ÷ ~3.2 accepted ≈ 48 ms/token | — |
| SM clock / mem clock | 2610 MHz / 13365 MHz, no throttling | rules out thermal/power/clock throttling |
| GPU power draw | ~100 W of 300 W | rules out compute saturation |
| GPU memory throughput | 9-12 % (`utilization.memory`) | rules out VRAM bandwidth |
| GPU "util" 99 % | constant **even with no request in flight** | it's NCCL spin-wait, not work |
| KV cache usage | 5.3 % during decode | rules out KV/attention pressure |
| `nvidia-smi topo -m` | GPU0↔GPU1 = **SYS** (PCIe + cross-NUMA hop), no NVLink; `NCCL_P2P_DISABLE=1` + `--disable-custom-all-reduce` | every TP collective bounces through host RAM |
| NUMA | nodes 2/3 memory-less (interim DIMM pull) → GPU0's rank stages ALL comm buffers + the PLE table on remote node 0/1 via Infinity Fabric | extra cross-node hop on every collective |
| Kernel cmdline | **no `iommu=pt`**; IOMMU default domain = Translated | classic cause of the historic NCCL P2P hangs on AMD |
| MTP acceptance (lifetime counters) | 29095/52076 = ~56 % per draft token; per-position 0.75/0.59/0.48/0.40; mean acceptance length ~3.2 | spec decode is working as designed |

Architecture context (config.json): hybrid 48 layers = 36 linear-attention + 12 full-attention;
512 experts / 10-active, `moe_intermediate_size` 640 (small experts); 20M-entry n-gram PLE table
(51B params) CPU-offloaded; MTP draft = 1 full-attention layer.

**Bottleneck decomposition.** One ~154 ms MTP round = ~104 *blocking* collectives (verify pass:
48 layers × 2 all-reduces; plus 4 draft passes), plus FP8 batch-1 MoE/LM-head kernels, plus the PLE
host→GPU gather ×5 passes:
1. **Primary (structural): TP2 all-reduce latency over the host-bounce, cross-NUMA path.** ~100
   sequential GPU→host→(remote node)→GPU round-trips per round. The "99 % util @ 100 W @ 9 % mem"
   signature is GPUs spinning on NCCL waits. Recipe A's NVFP4 sibling measured 39-55 tok/s on the
   *same* interconnect, which puts the comm floor around ~20-25 ms/token.
2. **Secondary (format): the FP8 batch-1 execution path.** CUDA graphs only bought 1.4× here (vs ~4×
   on NVFP4), and FP8 runs ~3.4× slower than NVFP4 at identical comm settings — the FP8 grouped-MoE /
   blockwise-scale kernel path at batch 1 is intrinsically expensive on this stack, independent of the
   wire. (Exact comm-vs-kernel split not yet measured — see fix #1.)
3. **Tertiary (config): `--max-num-seqs 1`** — zero latency hiding; every collective/kernel is exposed
   serially. Aggravated by the memory-less node 3 (interim DIMM config).
4. **Ruled out:** clocks, power cap, VRAM bandwidth, KV pressure, storage, CPU.

**Improvement levers, ranked:**
1. *Profile to settle 1 vs 2* (~10 min): relaunch with `VLLM_TORCH_PROFILER_DIR` (or nsys — the
   container already has `SYS_PTRACE`), send a 30-s decode, split the 154 ms round into NCCL-wait vs
   kernel vs H2D-PLE time.
2. *Repair PCIe P2P instead of disabling it* (biggest architectural lever): the historic NCCL P2P hang
   smells like the translated-IOMMU problem — add `iommu=pt` to the kernel cmdline, verify with
   `p2pBandwidthLatencyTest` / `nccl-tests all_reduce_perf`, then drop `NCCL_P2P_DISABLE=1` and
   `--disable-custom-all-reduce`. Direct GPU↔GPU PCIe transfers (even cross-root) would slash the
   per-all-reduce latency floor.
3. *Reinstall the DIMMs* (restores node 3 memory): GPU0's rank gets local host memory for NCCL staging
   + the PLE buffer; also re-test P2P afterwards (part of the old "hangs" may have been the
   memory-less-node cuMem bug, not the topology).
4. *Trade context for concurrency:* KV math only fits one 262k sequence, but at e.g. 32-64k ctx,
   `--max-num-seqs 2-4` amortizes the same per-round fixed cost across requests → near-linear
   aggregate throughput.
5. *NVFP4 as the daily driver, FP8 for quality-critical traffic* — 39-55 tok/s is already proven on
   this box (Recipe A).
6. Marginal: `SPEC_TOKENS=3` (pos-4 acceptance is only ~40 %); NCCL buffer/thread tuning; note the
   250 W power cap may not even be applying (script warns `nvidia-smi -pl` needs interactive sudo —
   verified draw was ~100 W, so the cap is not what's limiting speed either way).

Reproduce the forensics:
```bash
curl -s localhost:8092/metrics | grep -E "^vllm:(inter_token_latency_seconds_(sum|count)|spec_decode_num_(drafts|accepted_tokens)_total|generation_tokens_total)"
nvidia-smi --query-gpu=utilization.gpu,utilization.memory,clocks.sm,power.draw --format=csv
nvidia-smi topo -m; numactl -H | grep size; cat /proc/cmdline   # no iommu=pt
docker logs qwen38-flash-fp8-serve 2>&1 | grep -A2 SpecDecoding | tail   # per-position acceptance
```

---

## Catalog — all models present under /trunk/ai/huggingface/models/

Sizes are on-disk. "Fit" is based on ~128–135 GB usable VRAM (single process) unless noted.

| Model (path) | Size | Type / notes | Range | Fit / status |
|---|---|---|---|---|
| **Qwen/Qwen-AgentWorld-35B-A3B** | 65 GB | MoE 35B/3B | tiny | ✅ Fits 1-2 GPU (fast MoE) |
| **Qwen/Qwen3.8-27B** | 52 GB | dense 27B BF16 | small | ✅ 1 GPU (tight) |
| **Qwen/Qwen3.8-27B-FP8** | 29 GB | dense 27B FP8 | small | ✅ **Proven (Recipe B, 2026-11-15)** — serving now |
| **unsloth/Qwen3.8-27B-NVFP4** | 22 GB | dense 27B NVFP4 | small | ✅ 1 GPU comfortable (Recipe B) |
| **unsloth/Qwen3.6-35B-A3B-NVFP4-Fast** | 22 GB | MoE 35B/3B NVFP4 | small | ✅ 1 GPU |
| **Qwen/Qwen3.5-122B-A10B-FP8** | 115 GB | MoE FP8 | small | ⚠️ 2 GPU (tight) |
| **Qwen/Qwen3.5-122B-A10B** | 234 GB | MoE BF16 | large | ❌ needs split/offload |
| **Qwen/Qwen3.5-397B-A17B-FP8** | 361 GB | MoE FP8 | large | ❌ offload only |
| **nvidia/Qwen3.5-397B-A17B-NVFP4** | 223 GB | MoE NVFP4 | large | ⚠️ offload/RAM (ran at ~1 tok/s) |
| **Qwen/Qwen3-Coder-Next** | 149 GB | MoE coder | large | ⚠️ 2 GPU / offload |
| **Qwen/Qwen3-Coder-Next-FP8** | 75 GB | MoE coder FP8 | small | ✅ 2 GPU |
| **nvidia/Qwen3.8-Flash-Next-NVFP4** | 124 GB | MoE 125B/6B, 262k ctx | large | ✅ Proven (Recipe A) — not running now, superseded by FP8 (Recipe C) for precision |
| **Qwen/Qwen3.8-Flash-Next-FP8** | 173 GB | MoE FP8, 262k ctx | large | ✅ **CURRENT (Recipe C)** — 2 GPU + 8GB/wkr weight offload |
| **Qwen/Qwen3.8-Flash-Next** | 336 GB | MoE BF16 | large | ❌ offload only |
| **DeepSeek-V4-Flash / -FP variants** | 146–153 GB | MoE | large | ⚠️ 2 GPU (tight) |
| **nvidia/DeepSeek-V4-Flash-NVFP4** | 150 GB | MoE NVFP4 | large | ⚠️ just fits 2 GPU |
| **deepseek-ai/DeepSeek-V4.1-Flash** (FP8; `-1214` re-release weight-identical, R-084) | 510 GB | MoE 763B (552B + 196B Engram), FP8-dense+FP4-expert hybrid, 16B active, **1M native ctx (YaRN ×16; 256K/512K verified here)**, CSA2 sparse attn + DSpark spec | huge | ✅ **PROVEN + OPTIMIZED + LONG-CONTEXT + P2.7b-PROMOTED 2026-12-14/21 (R-084…R-145)** — R-044's closure was the 751 GiB host wall; on 1003 GiB the ramp **plateaus at 786 GiB Shmem** (~360 GiB of it driver-held ghost pages, R-103). Serving :8094 via `serve-deepseek-v41-flash.sh` + **`nightly` (CUDA ≥ 13 required — cu129 images die at profile_run, R-085)**. **Verified config (PROMOTED 2026-12-21, P2.7b R-142/R-143; R-144 confirmatory; validated R-145): boundary offload cap 90.735 (27 full host layers 0–26 offloaded = 90.77 GiB/wkr, loading 50.50 GiB) + `--cpu-offload-params experts` + 3 GiB arena + seqs 12 + ctx 524288 + graphs + parsers + P2/P2.7b overlay (`P2_EXPERT_STAGING=1`, `P2_CACHE_SLOTS=16`, `deep_gemm_moe_p27.py`) → single 18.61 tok/s (ITL 49.45 ms; +25.0 % over P2.7 K=4 14.89/63.0; +29.5 % over funding control 14.37/65.4; pre-P2 9.25/103.8), aggregate 31.79 tok/s @ c=12 (ITL 368.7 ms; +18.5 % over 26.82/438.9; +22.4 % over control); boundary readback exact (loading 50.5 GiB, 54 cache-state lines K=16 143.4 MiB/layer = 3.78 GiB/rank), KV 1,222,746 tok = 2.33× @512K, margin 9.40 GiB launch / 7.00 post-deep; R-145 validation c=1 mean 18.52/49.75, c=12 31.65/366.7; accurate bit-exact; P2.8d below.** P2/P2.7 mechanism: bind-mounted `deep_gemm_moe_p27.py` over vLLM deep_gemm_moe.py; graph-safe Triton unique-expert dedup + int64 vectorized UVA→GPU staging of only unique active experts at 25.6 GB/s (91 % bulk DMA) into 0.63 GiB/GPU, plus per-host-layer persistent GPU LFU cache K=16 (3.78 GiB/rank across 27 host layers, funded by offloading layer26 too; hits gather from HBM into staging instead of UVA; graph-safe plan/gather/insert Triton kernels, no host sync); prefill >12 rows and GPU-resident layers bypass; rollback to P2.7 K=4 `P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374`, to P2.8b `P2_CACHE_SLOTS=0` + 4 GiB arena + p2 overlay, or `P2_EXPERT_STAGING=0`. P2.8/P1 mechanism: whole-param UVA offloader (cap checked before each param) → fractional cap lands exact layers; per-layer ~+3.0–3.5 % single; P2.8d arena 3 + cap 84.012 (two resident layers, 13.00/72.9 ms = +6.6 %) rejected (post-deep 4.00 GiB < 5 watch); K=8 cache rejected (~5.2 GiB post-deep too thin). Context ladder 65K→256K→512K PROVEN (R-104/R-105) — prefill ~1.15 ms/tok LINEAR (512K ≈ 10 min), deep-ctx ITL = short-ctx ITL, needles perfect at 30/85 % of 438K; the KV readback is ctx-DEPENDENT (3 GiB: 1.22M@512k = 2.33×; 4 GiB: 1.63M = 3.11×; 6 GiB: 777k@65k → 1.87M@256k → 2.45M@512k).** Levers in measured order: **placement composition** (experts-only offload — all dense GPU-resident instead of early layers' dense host-streamed per token; **1.90×**, vLLM #54593 shape, #54610 closed unmerged; R-101, KNOWLEDGE P-O) → **P2 expert staging** (dedup + vectorized UVA→GPU, +31.9 % single / +36.6 % c12; R-122/R-124) → **P2.7 LFU cache K=4** (+17.3 % single / +7.5 % c12; R-137/R-138) → **P2.7b funded K=16 cache** (+25.0 % single / +18.5 % c12 vs K=4; R-142/R-143; funding cap 90.735 −2.7 % included; R-145 validated) → **residency boundary cap** (cap 90→87.374 +3.0 % single; R-132) → **admission cap** (seqs 8→12 = +12.6 % aggregate; R-102) → batching (union-law knee measured). Dead: dspark spec (0.51×, regime-conditional; ngram retired by knee arithmetic), graphs (1.0×, stall-bound), KV-footprint shrink (FP4 records kernel-gated off sm_120 — integration gap, **filed: vllm#75012**), P2.4 copy-engine tuning (NEGATIVE/NULL, UVA path 25.5 GB/s ceiling). Pre-P2 decode stream ≈ 13.7–14.5 GiB/s ≈ 53 % of the 27.5 GB/s bulk pinned ceiling (Gen4-x16; R-103); P2 staging moves unique active experts at 25.6 GB/s (91 % ceiling); P2.5 profile, P2.3 routing probe, P2.4 screen, P2.8/P1 boundary-cap promotion, P2.7 cache promotion, P2.7 fresh profile (R-140/R-141: copy 79.3 %/84.2 % of wall, overlap 0.3 %/0.0 %), P2.7b funded K=16 promotion complete 2026-12-19/21 — remaining: P2.6 closed dependency-bound (≤~2–3 %), P3/P4 ≤2.5 %; next candidate K=32 (needs another funding layer). Parallel tool calls + `reasoning_effort` knob verified live. History + open follow-ups: recipe §0/§6. |
| **nvidia/DeepSeek-V4.1-Flash-NVFP4** | 429 GB | MoE 763B, FP8-dense + NVFP4-experts + mxfp4 Engram (ModelOpt), 16B active, 1M ctx, DSpark spec | huge | 🔴 **closed 2026-10-18 (R-045→R-048)** — Stage 2 real serve + instrumented probes: model *construction* ramps host memory ≥672 GiB with **no plateau** (UVA offloader pinning during `make_layers`); kernel OOM at 672 GiB with ARC holding ~51 GB of margin. **NVFP4 TP2 cannot complete construction in 751 GiB.** *Correction 2026-12-14 (R-085): "no plateau" was bounded by the 751 GiB wall — the FP8 sibling's ramp plateaus at 786 GiB on 1003 GiB. NVFP4 reopen candidate (lower floor 94/wkr), untested; same CUDA ≥ 13 image requirement applies.* Launchers + evidence retained; see `DEEPSEEK-V41-FLASH-RECIPE.md` |
| **deepseek-ai/DeepSeek-V4-Pro** | 786 GB | MoE | huge | ❌ multi-node/offload |
| **nvidia/DeepSeek-V4-Pro-NVFP4** | 819 GB | MoE NVFP4 | huge | ❌ |
| **nvidia/GLM-5.2-NVFP4** | 426 GB | MoE NVFP4, sparse-attn | huge | ❌ (no Blackwell sparse-MLA backend) |
| **zai-org/GLM-5.3-Flash** | 305 GB | MoE 320B/18B FP8, KDA+sparse-MLA, 1M ctx | huge | ✅ **KTransformers CPU-experts — SERVING since 2026-10-01 (R-027/R-029/R-031)** — image `pensive/glm53-kt` (`-devel` base + build-essential + python3-dev + **libnuma1**, the last one added by R-030/031: the layerwise-prefill CPU-expert path lazily dlopen's it), GPU0/TP1, **ctx 501025 (full, Stage 2)**, `MAX_RUNNING_REQUESTS=4`, **~5.81 tok/s measured bs=1** (2.4× the 2.4–2.5 vLLM NVFP4 baseline, R-020); concurrency swept (R-028): aggregate 5.83→6.48→7.05 tok/s at N=1/2/4 — sublinear, DRAM-bound, so concurrency isn't the lever; **long-prompt layerwise CPU prefill regression-tested (R-031: 3442 tok → 200, ~10.6 tok/s prefill first-use)**. vLLM RAM-offload path still ~1–2 tok/s est (needs vllm glm53-flash image). See `GLM-53-FLASH-KT-RECIPE.md` |
| **nvidia/GLM-5.3-Flash-NVFP4** | 190 GiB | MoE 320B/18B NVFP4 (ModelOpt), KDA+sparse-MLA, 1M ctx, MTP | huge | 🟠 **Offload tier — SERVING since 2026-09-24 (R-020)** — derived image `pensive/glm53-flash:nope-sm120-617d0cc` (ported NoPE sparse-MLA kernel); real-weights serve proven, **~2.4–2.5 tok/s measured** (eager, no MTP, 32 GB/wkr offload, comm-bound). Earlier estimate ~5–10 tok/s was optimistic; the comm floor + eager + no-MTP dominate. Stage 3: MTP next. See `GLM-53-FLASH-NVFP4-RECIPE.md` |
| **madeby561/GLM-5.2-MXFP8-NVFP4-NF3-Hybrid** | 336 GB | MoE | huge | ❌ |
| **nvidia/Kimi-K2.7-Code-NVFP4** | 543 GB | MoE | huge | ❌ |
| **moonshotai/Kimi-K2.7-Code** | 546 GB | MoE | huge | ❌ |
| **moonshotai/Kimi-K3** | 1.4 TB | MoE | huge | ❌ |
| **nvidia/MiniMax-M3-NVFP4** | 232 GB | MoE | large | ❌ offload only |
| **MiniMaxAI/MiniMax-M3** | 664 GB | MoE | huge | ❌ |
| **MiniMaxAI/MiniMax-Music3** | 54 GB | audio | small | ✅ |
| **nvidia/Llama-3.1-Nemotron-70B-Instruct-HF** | 132 GB | dense 70B BF16 | large | ⚠️ 2 GPU (offload) |
| **poolside/Laguna-S-2.1-NVFP4** | 66 GB | MoE | small | ✅ 1-2 GPU |
| **upstage/Solar-Open2-250B** | 467 GB | MoE | huge | ❌ |
| **thinkingmachines/Inkling** | 1.8 TB | MoE | huge | ❌ |
| **tencent/Hy3** | 557 GB | MoE | huge | ❌ |
| **nvidia/LocateAnything-3B** | 7.3 GB | small | tiny | ✅ |
| **Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice** | 4.2 GB | TTS | tiny | ✅ |
| **baidu/Unlimited-OCR** | 6.4 GB | OCR | tiny | ✅ |
| **Wan-AI/Wan-Dancer-14B** | 80 GB | video | small | ✅ 2 GPU |
| **(GGUF variants)** ggml-org/*, HauhauCS/*, heretic-org/*, huihui-ai/*, orcarouter/* | var | GGUF | var | ✅ llama.cpp (Q8/Q4) |
| **unsloth/Qwen3.8-Flash-Next-GGUF** | var | GGUF | large | ⚠️ llama.cpp split |

> "✅" = runs on this box; "⚠️" = tight / needs offload or reduced context; "❌" = too large for a
> single-process 2×72 GB serve (would need multi-node or CPU/RAM offload).

---

## Recurring hardware caveat

The box has a **recurring data-fabric sync-flood reset** (`0x08000a00`, see
`power-trip-instances.md`) traced to a failing/marginal DIMM on **channel G / slot MM4**, aggravated by
high host-RAM/fabric traffic (large MoE weight-loads, PLE host-RAM offload, RAM+VRAM offload serving).
- **Mitigations in use:** burst-reduction flags, PLE CPU offload, GPU power cap (250 W), `NCCL_P2P_DISABLE=1`.
- **Status (2026-09-08):** the suspect DIMM and its NUMA-node half are **physically removed** for
  isolation/RMA testing (memtest86 clean on the remaining ~512 GB) — see `SYSTEM-SPEC.md` and
  `power-trip-diagnosis.md` for the live status and reinstall plan. Not yet the final fix.
- Keep `powertrip-capture` running (auto-restarts) so any future trip is captured.
