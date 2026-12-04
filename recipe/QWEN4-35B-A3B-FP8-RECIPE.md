# Qwen4-35B-A3B-FP8 on "pensive" — recipe
Date: 2026-12-04. Status: **Stage 0–3 proven (first run, R-071/072) — graphs+MTP+autotune, ~157 tok/s (R-073).**
Launcher: recipe/serve-qwen4-35b-a3b-fp8.sh  (--check → --dummy → --serve | --wait | --status | --stop)

## 0. Where this stands (read before running anything)
Stage 0/1/2 ✅ + Stage 3 ✅ (R-073, 2026-12-04): graphs ON (PIECEWISE 4/4 + FULL 1/1), MTP
(2 tok, index_share_for_mtp_iteration), flashinfer autotune on (best prefill). Steady ~157 tok/s
(3 timing rounds, warmup discarded; eager stage measured ~10 tok/s → 15×). Launcher defaults flipped.
Coherent outputs; 18.61× concurrency @ 131,072 ctx (KV 2,439,078 tok). GPU1 65.1 GB, 243 W.
Host: GPU1 free (GPU0 held by non-pensive `inkling2-mini-serve`, :8098). iommu=pt present.
Next (unmeasured, P10): concurrency (MAX_NUM_SEQS 1→2/4), native 1M ctx, text-only bench.

## 1. Model facts
- Arch: `Qwen4MoeForConditionalGeneration` (`qwen4_moe_text`, native 1M ctx, multimodal)
- 35B total / 3B active + 20B n-gram table (host-offloaded) + 2B MTP (1 layer)
- 40 layers; 10 × (3× Gated DeltaNet + 1× Qwen Sparse Attention); 256 experts / 8 routed + 1 shared
- Heads: 16 / KV 2 (head_dim 256); DeltaNet heads: 32 V / 16 QK (head_dim 128)
- Indexer MQA: 4 Q heads / 1 shared K head, head_dim 128, budget 2048 tok, compress ratio 4
- Weights FP8 (Qwen4ExpPLEFp8EmbeddingMethod for ngram; TritonOrDeepGemmExperts for routed)
- Native NVFP4 KV cache (--kv-cache-dtype nvfp4) + indexer cache fp8 (--attention-config.indexer_kv_dtype fp8)

## 2. Fit math (this box, 2026-12-04)
GPU-resident weight ≈ 36.5 GiB (recipe: 39.7 GB incl. non-offloaded extras); N-gram table 20.5 GB host
RAM (recipe: 20.5 GB). KV (R-073, 131,072 ctx, nvfp4): KV cache 2,439,078 tok = 18.61× concurrency @128k; graphs+MTP, GPU1 65.1 GB, 243 W. Native 1M at nvfp4 unmeasured.
Box: 2× 72 GB (one GPU held), ~1 TiB RAM (NUMA 1: node2, 251 GiB), iommu=pt.

## 3. Blockers & gates (numbered)
1. **Exclusivity:** GPU1 only — GPU0 held by non-pensive container (launcher checks free mem).
2. **Dedicated image required:** qwen4 arch needs `vllm/vllm-openai:qwen4` (P12 official).
3. **Model mounted:** official recipe does not bind any host path inside the container — pass
   `-v $MODEL:/model:ro` and use `/model` (HF "Repo id" error otherwise). The launcher does this.
4. Tokenizer: slow tokenizer warning ("Using a slow tokenizer") — vLLM warns; not blocked.
5. EAGER default: CUDA graphs off for the conservative first run; graphs not yet proven on this arch.

## 4. Staged plan
Stage 0: `bash recipe/serve-qwen4-35b-a3b-fp8.sh --check`
Stage 1: `bash recipe/serve-qwen4-35b-a3b-fp8.sh --dummy`
Stage 2: `bash recipe/serve-qwen4-35b-a3b-fp8.sh --serve` (default: 128k, graphs, MTP 2 tok, nvfp4 KV, qwen4 tool parsers, autotune on)
Stage 3: concurrency (`MAX_NUM_SEQS` 1→2/4), native 1M ctx, text-only bench; one variable per session; measure.

## 5. Launcher reference
Env overrides: IMAGE MODEL NAME PORT GPU_INDEX TP MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEM_UTIL
  ENFORCE_EAGER KV_CACHE_DTYPE INDEXER_KV_DTYPE TEXT_ONLY SPEC_CONFIG SERVE_LOG BIND_HOST API_KEY

| Var | Default | Notes |
|---|---|---|
| GPU_INDEX | 1 | 0 held by inkling; set 0 only when GPU0 idle |
| MAX_MODEL_LEN | 131072 | 128k (user-directed 2026-12-04); recipe default "auto" (1M) |
| MAX_NUM_SEQS | 1 | keep 1 for streaming; raise for aggregate throughput (unmeasured) |
| ENFORCE_EAGER | 0 | graphs ON (R-073) — proven; flip to 1 for touch-upgrades only |
| TOOL_PARSER | qwen4 | `""` to disable (auto tool choice) |
| REASONING_PARSER | qwen4 | `""` to disable |
| KV_CACHE_DTYPE | nvfp4 | blackwell recipe default; "auto" to disable |
| INDEXER_KV_DTYPE | fp8 | blackwell recipe default; "auto" to disable |
| TEXT_ONLY | 0 | 1 = --language-model-only (unmeasured) |
| SPEC_CONFIG | mtp × 2 tok, index_share_for_mtp_iteration | recipe default 3 tok measured WORSE (53%→38% acceptance) — keep 2 |
| PORT | 8099 | |

## 6. Verdict
Not yet a production recipe — Stage 0–3 proven end-to-end at 128k+graphs+MTP+1seq (R-071/072/073, ~157 tok/s).
Expected steady-state: to measure (P10). MTP and graphs are the next levers.
