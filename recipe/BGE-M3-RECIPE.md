# BAAI/bge-m3 on "pensive" — recipe
Date: 2026-12-06. Status: **✅ Proven end-to-end (R-076)** — staged ladder 0→3 complete; serving :8100 / GPU0.
Launcher: `recipe/serve-bge-m3.sh`  (`--check` → `--dummy` → `--serve` → `--wait` → `--verify`)

## 0. Where this stands (read before running anything)

- **2026-12-06 (R-076): PROVEN.** All stages passed first try after the stage-0 check caught the
  vLLM 0.33 CLI rename (`--task` removed → `--convert`). Serve is up on GPU0 :8095 with measured
  numbers and a reference-implementation cross-check (§6). It **replaced** `inkling2-mini-serve`
  on GPU0 per user request (inkling had been up 22 h; stopped cleanly; restore = its launcher's
  defaults; inspect snapshot: `evidence/2026-12-06-inkling2-mini-serve-inspect.json`).
- Host-wide: driver 595.112.07 matched, `iommu=pt` live, full 1 TiB RAM. GPU1 is held by
  `qwen4-fp8-serve` (:8099) — untouched by this recipe.
- This is an **embedding (pooling) serve**, not a chat serve: endpoint is `/v1/embeddings`
  (`POST {"input": [...], "model": "BAAI/bge-m3"}`). There is no `/v1/chat/completions`.

## 1. Model facts

| | |
|---|---|
| Arch | `XLMRobertaModel` (model_type `xlm-roberta`) — encoder-only |
| Params / resident | 568M · **1.06 GiB** at bf16 (fp32 checkpoint is 2.27 GB `pytorch_model.bin`, no safetensors — loads fine) |
| Layers | 24 × hidden 1024, 16 heads (MHA), intermediate 4096 |
| Embedding recipe | **CLS token of last hidden state, L2-normalized** (dense mode). `1_Pooling/config.json`: cls_pooling=true |
| Native context | **8192** (`max_position_embeddings` 8194; `sentence_bert_config.json` max_seq_length 8192) |
| Multi-function caveat | HF repo ships dense + **sparse (lexical)** + **ColBERT multi-vector** (`colbert_linear.pt`, `sparse_linear.pt`). **vLLM serves DENSE ONLY** — the sparse/ColBERT adapters are ignored. |
| Not a reranker | bge-m3 is not `bge-reranker-v2-m3`; no `/v1/rerank` from this checkpoint |
| Quantization | none (vendor fp32; we serve bf16 — cross-check shows cos 0.9999 vs fp32 reference) |
| Tokenizer | XLM-R sentencepiece; `tokenizer.json` fast tokenizer present |
| KV cache | **none allocated** — encoder-only pooling models skip the KV pool entirely in vLLM 0.33 (no KV log lines, no max_num_seqs KV constraint) |

## 2. Fit math on this box

Trivial: 1.06 GiB resident + activations on a 72 GB card. The only sizing decision that mattered
was `gpu_memory_utilization` (0.90 default) — and since **no KV pool is allocated**, the budget is
effectively all headroom. No offload, no TP>1 consideration (TP1 single GPU, zero collectives).
Re-verify live with `bash recipe/serve-bge-m3.sh --status`.

## 3. Blockers & non-negotiable gates

1. **vLLM 0.33 CLI rename — resolved.** `--task` no longer exists; the pooling switch is
   `--convert embed` (EngineArgs fields: `convert`, `pooler_config`). The launcher default handles it.
2. **Pooler correctness — resolved by measurement.** v0.33's auto PoolerConfig for this arch logged
   `use_activation=True`, which *looked* wrong for bge-m3's normalized-CLS recipe. Cross-check vs the
   HF fp32 reference: **cos 0.9999 on 5 texts** — the auto pooler is correct; no `--pooler-config`
   override needed. Do not "fix" this without a failing cross-check.
3. **Exclusivity — live gate.** Launcher refuses to start while GPU0 holds another serve (names the
   stop command). To restore inkling: `bash recipe/serve-inkling2-mini.sh --serve`.
4. **Dense-only — open, by design.** Sparse/ColBERT embeddings are not reachable through vLLM. If a
   workload needs them: FlagEmbedding (CPU/GPU python) or the repo's ONNX exports — different path,
   not this recipe.

## 4. Staged plan (what ran, 2026-12-06)

```bash
bash recipe/serve-bge-m3.sh --check    # CPU-only: image, 6 model files, XLMRobertaModel registered,
                                       #   pooling switch present (EngineArgs introspection, NOT --help
                                       #   grep — v0.33 can't build its parser without a GPU)
bash recipe/serve-bge-m3.sh --dummy    # UP 60 s: runner=pooling, arch resolved, CLS pooler auto,
                                       #   FLASH_ATTN backend, fp32->bf16 downcast warnings (benign)
bash recipe/serve-bge-m3.sh --serve    # UP 65 s: weights 1.73 s / 1.06 GiB; Supported tasks [embed, token_embed]
bash recipe/serve-bge-m3.sh --wait     # poll /health vs container death
bash recipe/serve-bge-m3.sh --verify   # P4 gate: norm==1.0, similar>0.8, unrelated<0.6
bash recipe/serve-bge-m3.sh --status | --logs | --stop | --push
```

**Correctness cross-check (the embed-serve equivalent of the coherence probe)** — run once per image
change, not per launch: fetch `/v1/embeddings` for 5 texts, compare against HF transformers fp32
(CLS + normalize) in the same image on CPU. Result 2026-12-06: **cos = 0.9999 on all 5** (incl.
cross-lingual). Template in the R-076 ledger entry.

## 5. Launcher reference (`serve-bge-m3.sh`)

| Env var | Default | Notes |
|---|---|---|
| `MODEL` | `/trunk/ai/huggingface/models/BAAI/bge-m3` | |
| `IMAGE` / `IMAGE_FALLBACK` | `vllm/vllm-openai:latest` / `:nightly` | latest = **v0.33.0** (pinned in facts table) |
| `NAME` / `PORT` | `bge-m3-serve` / **8100** | 8090-8099 fully assigned; 8095 = deepseek-v41-flash-nvfp4 |
| `GPU_ID` | `0` | TP1, no collectives → light-load recipe (no NUMA/NCCL guards) |
| `SERVED_MODEL` | `BAAI/bge-m3` | clients address it by HF id |
| `MAX_MODEL_LEN` | `8192` | native; can lower for latency, never raise |
| `MAX_NUM_SEQS` | `0` (engine default) | no KV constraint exists for encoder-only pooling |
| `GPU_MEM_UTIL` | `0.90` | |
| `DTYPE` | `bfloat16` | bf16 validated vs fp32 reference (cos 0.9999); fp32 would double size, slower |
| `ENFORCE_EAGER` | **`0`** | compile measured faster on every shape (§6); set 1 to compare |
| `CONVERT` | `embed` | v0.33 pooling switch (`--task` is gone) |
| `LOAD_FORMAT` | `auto` | `dummy` for stage 1 |

Fixed: `--served-model-name`, `--convert embed`, `--tensor-parallel-size 1`, `HF_HUB_OFFLINE=1`,
`--ipc=host --shm-size 8g`, `restart: no`, exclusivity gate, `--verify` semantic gate.

## 6. Verdict

**✅ Proven. Worth running here — it is the cheapest useful serve this catalog has.**

Measured 2026-12-06 (n≥2, warmup discarded, eager vs compile A/B):

| Probe | Eager | Compiled (default) |
|---|---|---|
| Single short text | 16.2 ms | **8.9 ms** |
| Batch 32 | 508 emb/s | **698 emb/s** |
| Batch 256 | 1168 emb/s | **1284 emb/s** |
| ~5000-word text prefill | ~65k words/s | **~67k words/s** |

- Correctness: cos 0.9999 vs fp32 reference; L2-norm 1.0000; semantic ordering sane.
- Engine facts: no KV pool; compile pass ~7 s; cold start to UP ~65–75 s.
- **Open questions (low priority):** sustained-throughput knee beyond batch 256 unmeasured;
  `/metrics` counters not yet wired into a sweep — wall-clock only so far. 8192-ctx long-input
  latency measured at one point (76.7 ms) — representative real workloads untested.
- **If you need sparse or ColBERT vectors:** not this recipe (vLLM = dense only).
