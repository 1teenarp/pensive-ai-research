# Sarvam-30B on "pensive" — recipe

Date: 2026-12-04. Status: **✅ Proven end-to-end** (R-060/R-061) — serving config below, measured
318.8 tok/s gen @ bs=1 (608–618 aggregate @ np=4, R-062). Next: KV quant / long-context prefill if
a workload asks for them.
Launcher: `recipe/serve-sarvam-30b-gguf.sh` (`--check` → `--serve`; no `--dummy` — llama.cpp has no
dummy-load mode and the load is 40 s, so Stage 1 is unnecessary here).

## 0. Where this stands

- **2026-12-04 (R-060/R-061): PROVEN on first serve.** llama.cpp `ghcr.io/ggml-org/llama.cpp:server-cuda`
  (build 12888) serves `bailingmoe2` with zero non-default flags: 40 s to serving, full native
  131,072 ctx on one GPU, 21.2 GB / 72 GB used. **318.8 ± 0.1 tok/s** gen @ bs=1; fresh-prompt TTFT
  193 ms @ 788 tok. Coherent English + Hindi. No host stress, no EDAC events.
- **GPU note:** this recipe runs on **GPU 1**. GPU 0 is held by `inkling-vllm` (:8000). GPU 1 was
  freed for this by stopping `inkling-llamacpp` (user-approved 2026-12-04) — restore command is in
  the launcher header and `evidence/2026-12-04-inkling-llamacpp-inspect.json` has the full inspect.
- Not tried yet: `CACHE_TYPE=q8_0`, long-context prefill (>~800 tok), GPU 0. `PARALLEL=4` measured
  2026-12-04 (R-062): ~610 tok/s aggregate. Ledger: RUN-LOG R-060 … R-062.

## 1. Model facts

Source: GGUF header (parsed directly) + model card `sarvamai/sarvam-30b-gguf`.

| Fact | Value |
|---|---|
| Repo / files | `sarvamai/sarvam-30b-gguf`, `Q4_K_M/` — 6 shards, **18 GiB** on disk |
| llama.cpp arch | **`bailingmoe2`** (supported by build 12888, first try) |
| Params | 30B total / **2.4B active** (MoE) |
| Layers | 19 (`block_count`), 1 leading dense block |
| Experts | 128 routed, **top-6** per token + 1 shared; `moe_intermediate_size` 1024 (shared same) |
| Attention | GQA: 64 query heads / **4 KV heads** × 64 head dim; rope_theta **8e6**, no scaling |
| Native context | **131,072** |
| Vocab | 262,144, BPE (`tokenizer.ggml.model = llama`) |
| KV per token (f16) | 2 × 19 × 4 × 64 × 2 B ≈ **19.0 KB** → ~2.4 GB at full 131k |
| Behavior | **Thinking model** — long think block (~600–900 tok typical); template emits `<think>`/`</think>`; `--jinja` parses reasoning into `reasoning_content` |
| Chat template | Embedded in GGUF (`tokenizer.chat_template`); Sarvam turn format `<|start_of_turn|>` / `<|end_of_turn|>` / `<|nothink|>` |
| License | Apache-2.0 |
| Vendor serve path | llama.cpp (llama-cli/llama-server) — their docs; we mirror it |

## 2. Fit math on this box

Trivial fit — on-disk bytes as truth:

```
weights (Q4_K_M)   18 GiB
KV @ 131,072 f16   ~2.4 GB
CUDA ctx/buffers   ~1 GB
total              ~21.2 GiB  ← measured on GPU1 after load
per-GPU VRAM       72 GB      → 34% utilized, single card, TP1
```

No offload, no TP, no expert streaming. Even 2–3 concurrent full-131k slots would fit. The only
reason this isn't on GPU 0 is occupancy (inkling-vllm), not capacity.

## 3. Blockers & gates

1. ~~Arch support~~ — **resolved**: `bailingmoe2` in build 12888.
2. ~~GPU availability~~ — **resolved 2026-12-04**: inkling-llamacpp stopped (user-approved), GPU 1 free.
   Re-check with `nvidia-smi --query-gpu=index,memory.used --format=csv` before any start; the
   launcher's exclusivity gate does this.
3. **Empty-content probes** — not a bug: thinking model. `max_tokens` must exceed the think block
   (~600–900 tok typical) or `content` arrives empty with everything in `reasoning_content`.
   Same probe gotcha as Qwen3.8-Flash-Next (R-056). Untested whether a build/template update can
   disable thinking (`enable_thinking=false` and literal `<|nothink|>` both failed here).

## 4. Staged plan (as run)

```bash
# Stage 0 — CPU-only (seconds): image, shards, arch+fit via fit-params
bash recipe/serve-sarvam-30b-gguf.sh --check

# Stage 2 — real weights (40 s): exclusivity + arch + shards gates, then launch
bash recipe/serve-sarvam-30b-gguf.sh --serve
bash recipe/serve-sarvam-30b-gguf.sh --wait

# Probe (budget tokens for the think block!)
curl -s localhost:8097/v1/chat/completions -H 'Content-Type: application/json' -d \
  '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":1500,"temperature":0.3}' \
  | python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; print(m['content'])"

bash recipe/serve-sarvam-30b-gguf.sh --logs     # docker logs -f
bash recipe/serve-sarvam-30b-gguf.sh --status
bash recipe/serve-sarvam-30b-gguf.sh --stop
```

Stage-3 levers: `PARALLEL=4` — **measured 2026-12-04 (R-062): ~608–618 tok/s aggregate, ~2× bs=1**;
`CACHE_TYPE=q8_0` (untested); GPU 0 if it frees up.

## 5. Launcher reference (`serve-sarvam-30b-gguf.sh`)

| Env var | Default | Notes |
|---|---|---|
| `MODEL_DIR` | `/trunk/ai/huggingface/models/sarvamai/sarvam-30b-gguf/Q4_K_M` | first shard + 5 siblings |
| `IMAGE` | `ghcr.io/ggml-org/llama.cpp:server-cuda` | build 12888 proven |
| `NAME` / `PORT` | `sarvam-30b-serve` / `8097` | port block 809x |
| `GPU_ID` | `1` | GPU 0 held by inkling-vllm as of 2026-12-04 |
| `MAX_CTX` | `131072` | native; KV f16 ≈ 2.4 GB |
| `PARALLEL` | `1` | llama.cpp `-np`; KV is split across slots (total = MAX_CTX) |
| `THREADS` | `8` | host threads (prompt processing / samplers) |
| `CACHE_TYPE` | `f16` | KV dtype; `q8_0` = untested lever |
| `FLASH_ATTN` | `auto` | build decides; Blackwell → on |
| `JINJA` / `METRICS` | `1` / `1` | chat template from GGUF; prometheus /metrics |

Fixed: `-ngl 99` (all layers GPU), `--restart no` (P8), bridge network (no egress needed),
`--gpus device=$GPU_ID`, log `/var/tmp/serve-sarvam-30b.log` (container ID only — real output is
`docker logs`), verbs `--check --serve --wait --logs --status --stop`.

## 6. Verdict

**Worth running — yes, and cheap.** This is the fastest-serving model in the catalog per active
parameter, and the simplest launcher (no NCCL/NUMA/dummy stages).

- ✅ **Proven (measured 2026-12-04, R-061/R-062):** 318.8 ± 0.1 tok/s gen @ bs=1, np=1, ctx 131,072,
  Q4_K_M, single RTX PRO 5000 72 GB. Fresh TTFT 193 ms @ 788-tok prompt. 21.2 GB VRAM.
  At `PARALLEL=4`: **aggregate ~608–618 tok/s** (~2× bs=1), ~155 tok/s per stream, 32,768 ctx/slot.
- Open questions: (1) does any flag/template path actually disable thinking on this build?
  (2) longer-output / more-slot scaling beyond the 2× at np=4; (3) long-context prefill throughput
  at 64k+ (KV is fine; prefill compute untested beyond ~800 tok).
- When done with it: `--stop`, then restore `inkling-llamacpp` (command in launcher header).
