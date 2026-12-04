# Inkling-2-Mini on "pensive" — recipe

Date: 2026-12-04. Status: **✅ Proven** — staged ladder passed (R-064/R-065/R-066); max-context
ceiling measured at **512,000** by bracketing probes (R-067…R-070). Serving on GPU0 :8098.
Launcher: `recipe/serve-inkling2-mini.sh` (`--check` → `--dummy` → `--serve`).

## 0. Where this stands

- **2026-12-04 (R-064…R-068): proven in one session.** The model was ALREADY serving as a
  user-launched manual container (`inkling-vllm`, :8000, GPU0, 120k ctx, 4 h+ stable) — this recipe
  codifies that exact invocation, pins the image, and raises the context to the measured ceiling.
  The manual container was stopped per user direction (inspect:
  `evidence/2026-12-04-inkling-vllm-inspect.json`); the recipe replaces it (port 8098).
- Max-context hunt: 208k ✓ (1.50×) → 400k ✓ (1.16×) → 1M ✗ (52.64 GiB KV needed > 43.53 avail,
  engine estimate 783,040) → 768k ✗ (43.01 > 33.78 avail, estimate 499,200) → 640k ✗ (38.62 >
  34.22, estimate 512,000) → **512k ✓ (1.01×) = the ceiling**. **Lesson (R-068): the engine's
  "estimated maximum model length" is probe-dependent** — warmup/activation scale with
  max-model-len, so "available KV" shrinks as the target grows. Only a started-and-verified
  config counts; here the low-side estimate (512,000) was the accurate one.
- Port 8098 (8000 belonged to the retired manual instance; 8090-8097 are other models).

## 1. Model facts

Source: `config.json` + engine logs (vLLM v0.34.1rc1.dev353+g94e09ea83).

| Fact | Value |
|---|---|
| Repo / files | `thinkingmachines/Inkling-2-Mini` — 1× 19.5 GB safetensors + `mtp.safetensors` (636 MB) |
| Arch | **`Inkling2LoopForConditionalGeneration`** (model_type `inkling2_loop`) |
| Quantization | **NVFP4** (modelopt), vendor-published; BF16 attention/embed/lm_head + BF16 ViT + BF16 DSpark draft |
| Text tower | hidden 2304, 24 layers, GQA 24q/8kv × 128 dim, vocab 201,024 |
| **Loop** | core layers 6–18 run **3 passes** (gate_rank 64) — the "loop" in the name |
| Attention | **Hybrid: 20 sliding-window (1024) layers + 4 full-attention layers** |
| MoE | 128 routed experts / 8 per token, no shared, intermediate 1152, route_scale 8.0 |
| Vision | 23-layer ViT (patch 20) — VLM-capable; encoder cache 8192 image tokens (0.04 GiB from KV) |
| Draft | 3-layer MTP → served as **DSpark** (`num_speculative_tokens=7`, probabilistic draft sampling) |
| Native context | **1,048,576** (model card: "up to 1M tokens") |
| Resident vs on-disk | 19.5 GB on disk → **23.06 GiB GPU-resident** (BF16 components + draft + ViT + runtime) |
| Thinking model | Yes — `inkling` reasoning parser; ~40+ reasoning tokens even for trivial asks; streaming deltas use `delta.reasoning` (not `reasoning_content`) |
| Context | **512,000** (measured ceiling; native 1,048,576 unreachable on one 72 GB card) |

## 2. Fit math on this box (measured, one 72 GB card — util 1.0)

```
weights + non-torch   23.06 GiB   (19.5 GB on disk; BF16 attn/embed/ViT/draft add ~3.5)
peak activation        4.13 GiB   (profiling reserve; grows with max-model-len)
CUDA graphs            1.19 GiB   (FULL_AND_PIECEWISE, capture ≤ 512)
KV cache              ~43.9 GiB   → 312,662 tok @ 208k ctx; 462,466 tok @ 400k ctx
usable device         71.12 GiB
```

- Per-request KV need ≈ **52–66 KB/token effective** at long ctx (LBNHC layout + padding — the
  hybrid SWA/full split is NOT exploited cheaply; a naive 4-full-layer estimate would predict ~16).
- **Ceiling (R-066…R-070 bracket hunt): MAX_MODEL_LEN = 512,000** — KV pool 519,396 tok, concurrency
  1.01×. 640k/768k/1M all fail to start (their engine estimates — 512,000 / 499,200 / 783,040 —
  are probe-dependent and mutually contradictory; the low-side 512,000 estimate was the accurate one).
- **Long-prefill measured (R-070): ~3,900 tok/s cold** — a 432,606-token prompt prefills in ~110 s
  (two consistent trials, nonce-first to defeat prefix caching). Identical prompts return in ~1 s
  (prefix cache).

## 3. Blockers & gates

1. ~~Arch/quant support~~ — resolved: nightly build registers `Inkling2LoopForConditionalGeneration`
   + `inkling2` quant + `inkling` tokenizer (auto-selected, no flags).
2. ~~Image drift~~ — resolved: pinned retag `pensive/inkling2-mini:v0.34.1rc1.dev353-g94e09ea83`
   (image id 3f80650e4049); fallback to stock `:nightly` if the retag is deleted.
3. **Whole-card requirement** — util 1.0 by design (max-ctx recipe); exclusivity gate refuses while
   anything else holds the target GPU. GPU1 hosting sarvam-30b-serve (21 GB) → run on a FREE GPU.
4. **Empty-content probes** — thinking model: `max_tokens` must exceed the reasoning prefix
   (~40-100 tok typical) or `content` is null. Same gotcha as Sarvam/Qwen families.

## 4. Staged plan (as run)

```bash
bash recipe/serve-inkling2-mini.sh --check     # CPU-only: image, 6 model files, arch+quant assertions
bash recipe/serve-inkling2-mini.sh --dummy     # ~7 min (autotune + graph capture); proves the stack
bash recipe/serve-inkling2-mini.sh --serve     # real weights; GPU_ID=0 PORT=8098 by default
bash recipe/serve-inkling2-mini.sh --wait      # polls /health vs container death
bash recipe/serve-inkling2-mini.sh --logs | --status | --stop
# ceiling probes: MAX_MODEL_LEN=400000|640000|... bash recipe/serve-inkling2-mini.sh --serve
```

Stage-3 levers: ctx (the ceiling hunt above) → concurrency (MAX_NUM_SEQS at lower ctx — 1.50× at
208k) → spec tokens (dspark 7; acceptance unmeasured) → ENFORCE_EAGER (graphs already ON).

## 5. Launcher reference (`serve-inkling2-mini.sh`)

| Env var | Default | Notes |
|---|---|---|
| `MODEL` | `/trunk/ai/huggingface/models/thinkingmachines/Inkling-2-Mini` | mounted ro at /models/model |
| `IMAGE` / `IMAGE_FALLBACK` | `pensive/inkling2-mini:v0.34.1rc1.dev353-g94e09ea83` / `vllm/vllm-openai:nightly` | pinned retag; fallback unpinned |
| `NAME` / `PORT` | `inkling2-mini-serve` / `8098` | replaces manual :8000 instance |
| `GPU_ID` | `0` | single GPU, TP1; `--gpus device=$GPU_ID` |
| `MAX_MODEL_LEN` | see §6 | ceiling hunt default |
| `GPU_MEM_UTIL` | `1.0` | whole-card recipe |
| `SPEC_CONFIG` | dspark-7 probabilistic | the vendor's own speculative path |
| `ENFORCE_EAGER` / `MAX_NUM_SEQS` / `LOAD_FORMAT` | 0 / 0 (engine default) / auto | |
| Fixed | `--reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice`, `HF_HUB_OFFLINE=1`, `--ipc=host --shm-size 64g`, `restart: no` | mirrors the proven manual invocation |

## 6. Verdict

- ✅ **Proven (R-070, 2026-12-04)**: serving at launcher defaults — ctx **512,000** (measured
  ceiling), util 1.0, DSpark-7, GPU0 :8098. **Decode 152–172 tok/s** (two n=5 rounds, bs=1, warmup
  discarded; spread is reasoning-length variance — wall-clock includes the reasoning prefix).
  Long prefill ~3,900 tok/s cold; 432,606-token request verified end-to-end.
- **Max context: 512,000** — at 1.01× concurrency there is no headroom for parallel max-length
  requests; drop ctx (e.g. 208k → 1.50×) when concurrency matters.
- Open questions: (1) DSpark acceptance rate at long ctx; (2) concurrency curve at reduced ctx;
  (3) image-input path (ViT) untested; (4) whether fewer/smaller CUDA-graph capture sizes would
  raise the ceiling a notch (the startup error hints graphs+warmup eat ~10 GiB at high ctx).
