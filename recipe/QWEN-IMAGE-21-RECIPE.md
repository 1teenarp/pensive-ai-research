# Qwen-Image-2.1 on "pensive" — recipe

Date: 2026-12-08. Status: **✅ PROVEN end-to-end (R-080)** — served as-is on first attempt, GPU0 :8102,
~20 s per 1024² image; edits/IT2I path proven (R-082) and hardened into a chained-edit playbook
for multi-element edits (R-083). Stage 3 tuning levers (steps/resolution/`n>1`) still untested.
Launcher: `recipe/serve-qwen-image-21.sh` (`--check` → `--serve` → `--wait` → `--verify`)

## 0. Where this stands (read before running anything)

- **2026-12-08 (R-080): first run, as-is, PASSED.** User directive: take down MiniMax-H3-Image
  (R-079, was :8101, proven state preserved — restore = `bash recipe/serve-minimax-h3-image.sh --serve`)
  to free GPU0 for Qwen-Image-2.1. Launched with the omni 0.33.0 image, **no offload config**:
  UP in 105 s; two 1024×1024 renders (seed 7) returned valid, coherent PNGs at ~19.8–20.0 s wall
  each; EDAC CE delta 0; no host reboot; bge-m3 (:8100) unaffected throughout.
- **The image-tag trap (the one thing that could waste an hour here):** the local tag
  `vllm/vllm-omni:qwen-image21` is vLLM **0.29.0** and has **zero** QwenImage21 support — it carries
  Qwen-Image **1.0** only (`vllm_omni/diffusion/models/qwen_image/`). The image that serves this
  model is `vllm/vllm-omni:minimax-h3-image` (vLLM **0.33.0**), whose `vllm_omni` registers
  `QwenImage21Pipeline` in `diffusion/registry.py`, `model_extras/registry.py` (with an
  image-to-image prompt builder), and `diffusion/model_metadata.py`
  (`supports_multimodal_inputs=True`). `--check` asserts all of this; the negative test
  (`IMAGE=vllm/vllm-omni:qwen-image21 … --check`) fails loudly, as designed.
- **2026-12-08 (R-082): `/v1/images/edits` (IT2I) tested — PASSED.** Multipart portrait edit
  (→ James-Bond spy shot) preserved identity (face/glasses/beard) and delivered a valid PNG.
  First IT2I request per shape pays a one-time decode-graph capture (~10 s → 33.3 s wall);
  steady-state IT2I is **~23.3 s** at 1024×1024/50 steps. Same seed → identical output.
- No `--dummy` stage exists for vLLM-Omni diffusion (same as the h3 sibling) — `--check` is the
  cheap gate, `--serve` is the first GPU event.
- Host-wide: nothing broken. Driver 595.112.07 matched, `iommu=pt`, P2P live (SYSTEM-SPEC banner).

## 1. Model facts

| Fact | Value |
|---|---|
| Repo | `Qwen/Qwen-Image-2.1` (vendor bf16, diffusers layout) — 31 GiB on disk |
| Pipeline class | `QwenImage21Pipeline` (model_index.json, diffusers 0.37.0.dev0 export) |
| Transformer | `QwenImage21Transformer2DModel` — 32 layers, 32 heads × 128 (hidden 4096), `mlp_ratio` 3, `context_in_dim` 4096, `in_channels` 64, `patch_size` 1, `causal_condition: true` — **14.23 GB bf16 ≈ 7.1 B params** |
| Text encoder | `Qwen3VLForConditionalGeneration` (`qwen3_vl`, 36 L, hidden 4096, vocab 151 936) — **17.54 GB bf16 ≈ 8.8 B params**, bundled in-repo under `text_encoder/` |
| VAE | `AutoencoderKLQwenImage21` — 1 350 989 512 B exact |
| Processor / scheduler | `Qwen3VLProcessor` / `FlowMatchEulerDiscreteScheduler` (dynamic shifting, 1000 train timesteps) |
| Sampling | **50 steps default** (observed progress bar 0→50), no CFG observed; `size` = `WIDTHxHEIGHT`, `response_format: b64_json`, `seed` honored (same seed → same image) |
| Shards | transformer 2, text_encoder 4, VAE 1 (presence gate checks counts + exact VAE size) |
| API | `POST /v1/images/generations`; omni registry also wires an image-to-image prompt builder for this pipeline (**edits path untested here**) |
| Vendor target | n/a — single-GPU diffusers pipeline; our box runs it whole-card, no parallelism knobs needed |

## 2. Fit math on this box *(re-verify live: `nvidia-smi`, `free -h`)*

```
weights_on_disk   = 14.23 (DiT) + 17.54 (TE) + 1.35 (VAE) GB ≈ 33.1 GB ≈ 30.9 GiB   [measured bytes]
resident (measured) = 33 318 MiB ≈ 32.5 GiB on GPU0 (nvidia-smi proc line, R-080)
                     = weights + CUDA ctx + activations + torch-inductor cache
GPU0               = 73 415 MiB total − bge-m3 1 896 MiB → ~69.5 GiB free before launch
headroom gate      = 42 000 MiB free required (launcher GPU_FREE_MIB_MIN) — passes with ~27 GiB spare
host RAM           = 880 GiB available at launch; no pinning, no offload → trivially fine
KV math            = none — diffusion pipeline, no autoregressive KV pool
```

**No offload, no DLO, no TP.** Unlike MiniMax-H3-Image (135 GiB resident → layerwise DLO), this
model is a third of that and fits whole on one card with room for bge-m3 beside it.

## 3. Blockers & non-negotiable gates

1. **Image must register `QwenImage21Pipeline`** — status: **resolved** (`--check` asserts it;
   `:minimax-h3-image` passes, `:qwen-image21` fails by design).
2. **GPU0 headroom ≥ 42 GiB free** (bge-m3 may stay) — status: **resolved** at launch; re-checked
   every `--serve`.
3. **No dummy stage** — `--serve` is the first GPU event; on failure, snapshot before cleanup
   (`recipe/run-log.sh --container qwen-image-21-serve --stage serve`).
4. **Edits / multimodal input path** — status: **resolved (R-082)**. `/v1/images/edits` is
   OpenAI-style **multipart** (`image=@file` + form fields), always IT2I; identity-preserving at
   1024×1024. First request per input shape pays a ~10 s decode-graph capture; steady ~23 s.
5. **Stage-3 levers** — status: **untested** (steps, resolution, `n>1`, any distill/guidance
   config). Everything below is the as-is default, nothing tuned.

## 4. Staged plan

```bash
# Stage 0 — CPU-only, seconds: image + pipeline registration + shard counts/sizes
bash recipe/serve-qwen-image-21.sh --check

# Stage 2 — real load (no dummy exists for omni diffusion). Gates: headroom, host RAM, no container.
bash recipe/serve-qwen-image-21.sh --serve

# Wait (bind / death / timeout — never blind-sleep)
bash recipe/serve-qwen-image-21.sh --wait

# Verify the EFFECT: /v1/models lists it + one real 1024×1024 render → valid PNG (default ON)
bash recipe/serve-qwen-image-21.sh --verify     # GEN_VERIFY_IMAGE=0 to skip the render

# Record (always, pass or fail):
bash recipe/run-log.sh --container qwen-image-21-serve --stage serve
```

Stage 3 (one variable per attempt, measure after each — all untested):
`EXTRA_ARGS` with fewer diffusion steps if the pipeline honors a steps override → resolution sweep
(`size`) → `n>1` batching → edits/multimodal path.

Request examples:

```bash
# text-to-image (JSON)
curl -s localhost:8102/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image-21","prompt":"a red apple on a wooden table, studio light",
       "n":1,"size":"1024x1024","response_format":"b64_json","seed":7}'

# image edit / IT2I (multipart — NOT JSON; R-082)
curl -s localhost:8102/v1/images/edits \
  -F "image=@/path/to/portrait.jpg" -F "model=qwen-image-21" \
  -F "prompt=Edit this portrait into … (keep the face identical, …)" \
  -F "n=1" -F "size=1024x1024" -F "response_format=b64_json" -F "seed=42"
# knobs exposed on the edits form: negative_prompt, num_inference_steps, guidance_scale,
# strength, true_cfg_scale, mask_image, reference_image, lora — all untested here.
```

## 5. Launcher reference

| Env var | Default | Notes |
|---|---|---|
| `MODEL` | `/trunk/ai/huggingface/models/Qwen/Qwen-Image-2.1` | mount-ro into container |
| `IMAGE` | `vllm/vllm-omni:minimax-h3-image` | **not** `:qwen-image21` — see §0 trap |
| `NAME` | `qwen-image-21-serve` | |
| `PORT` | `8102` | 8101 freed by the MiniMax take-down; reuse only if h3 stays stopped |
| `GPU_ID` | `0` | co-located with bge-m3 (:8100) by design |
| `SERVED_MODEL` | `qwen-image-21` | |
| `GPU_FREE_MIB_MIN` | `42000` | headroom gate (33.3 GiB resident measured + margin) |
| `HOST_RAM_AVAIL_GIB_MIN` | `64` | generous; nothing is pinned |
| `WAIT_TIMEOUT` | `1800` | measured UP at 105 s |
| `GEN_VERIFY_IMAGE` | `1` | render smoke test on `--verify` (~20 s here, vs minutes on the h3 sibling) |
| `EXTRA_ARGS` | *(empty)* | stage-3 levers go here |
| `SERVE_LOG` | `/var/tmp/serve-qwen-image-21.log` | holds only the container ID on success; real output: `docker logs` |

Fixed flags: `--omni --num-gpus 1 --usp 1 --text-encoder-tp-size 1 --tensor-parallel-size 1`,
`HF_HUB_OFFLINE=1`, `--restart no`, `--ipc=host --shm-size 8g`.

## 6. Verdict

**Worth running here — proven, and cheap.** First attempt as-is passed; no tuning was needed to
serve it.

| Metric | Value | Kind |
|---|---|---|
| Cold start | UP 105 s (weights 30.2 GiB / 66.6 s; engine init 87.3 s) | measured R-080 |
| VRAM resident | 32.5 GiB GPU0 (bge-m3 beside it, total GPU0 34.4 GiB used) | measured |
| 1024×1024 render | **~19.8–20.0 s wall** (50 steps @ 2.66–2.70 it/s; 2 requests, seed 7) | measured |
| Output quality | coherent photoreal PNG (4.2 MB), deterministic per seed | observed |
| Host impact | EDAC CE delta 0; no reboot; bge-m3 unaffected | measured |

Comparison (both measured on this box): MiniMax-H3-Image = 6-step distilled DiT at 16 s/image but
needs ~124 GiB pinned host RAM + DLO; Qwen-Image-2.1 = 50-step at ~20 s/image with **zero** host-RAM
commitment. For this box's profile (RAM is the scarce resource under offload), the Qwen path is the
cleaner resident T2I serve.

Open questions, priority order:
1. Does a steps override (e.g. 20–30) hold quality? Untested — biggest latency lever.
2. `n>1` / resolution scaling behavior (throughput vs. per-image latency curve).
3. The rest of the edits form knobs (`negative_prompt`, `strength`, `mask_image`, LoRA) — the
   happy path works (R-082), the control knobs are unexercised.
4. Coexistence ceiling: MiniMax (DLO, ~8 GiB) + this (33 GiB) + bge-m3 ≈ 43 GiB on GPU0 — fits on
   paper, never tested together.

Measured addendum (R-082): IT2I edits ≈ **23.3 s** steady at 1024×1024/50 steps (~20 s for T2I);
first request per input shape pays a ~10 s decode-graph capture — measure on request #2.

**Chained-edit playbook for multi-element edits (R-083).** One long descriptive prompt applied
only 1 of 4 requested changes. What works: feed the *previous output* back in with
"keep EVERYTHING identical — change ONLY <one element>", one element per pass (~25 s/pass);
identity held across 5 passes. `size=auto` preserves the input aspect (a 704×1568 portrait
returns 704×1568), so portrait framings survive. Verification gotcha: this PNG encoder emits a
constant byte length per canvas — compare **md5**, not file size, to tell passes apart.
