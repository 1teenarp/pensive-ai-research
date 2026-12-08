# MiniMax-H3-Image on "pensive" — recipe

Date: 2026-12-08. Status: **✅ PROVEN (R-077)** — served end-to-end on GPU0 co-located with bge-m3, 16 s/image @ 1024², 4/4 grocery PNGs delivered. Stage 3 (bigger canvases, speed tuning) optional.
Launcher: `recipe/serve-minimax-h3-image.sh`  (`--check` → `--serve` → `--wait` → `--verify`)

## 0. Where this stands (read before running anything)

- **2026-12-08 — R-077 (in progress).** User directive: serve MiniMax image gen **on GPU0 next to
  `bge-m3-serve` (:8100) without disrupting it**, then generate Indian-grocery PNGs. First asked for
  `unsloth/MiniMax-H3-Image-GGUF` (stable-diffusion.cpp path); then pivoted to **"see if vLLM-Omni
  works"** — this recipe is that path. NOT via ComfyUI (user directive).
- vLLM-Omni cannot load GGUF, so this path uses the **official bf16 weights** (P12-clean:
  official image + vendor weights). The GGUF/sd.cpp path stays as fallback — blocked on: no VAE or
  Qwen3-VL TE GGUF on disk, and host nvcc is 12.4 (cannot target sm_120; needs CUDA ≥ 12.8 build).
- **2026-12-08 (R-078) — Stage 5 done:** `run.sh` + `pensive.metadata` pushed into the model dir on
  `/trunk` (`bash recipe/serve-minimax-h3-image.sh --push`). `--plan` → SKIP while the serve is live
  (correct: container + :8101 in use); `run.sh --status` from the dir works.
- Done so far: `vllm/vllm-omni:minimax-h3-image` pulled (digest sha256:c43cd048…); Stage-0 runtime
  assertions PASS inside the image (vLLM **0.33.0**, `vllm_omni/model_extras/minimax_h3.py` present,
  `vllm` CLI on PATH). Model download (~135 GB, `transformer/` + `text_encoder/` + `vae/` + heads,
  skipping the redundant `*_diffusers/` copies) running to
  `/trunk/ai/huggingface/models/MiniMaxAI/MiniMax-H3-Image`.
- Local `vllm/vllm-omni:qwen-image21` is vLLM **0.29.0** — too old; do not use for this model.

## 1. Model facts

| Fact | Value |
|---|---|
| Architectures | DiT: H3 single-stream (audio layers removed), 33.1B dense, 50 layers, hidden 5376, 56 heads, FFN 14336, 3D multimodal RoPE |
| Text encoder | MiniMax-H3's Qwen3-VL-32B, bf16, ~66 GB — bundled in-repo under `text_encoder/` (14 shards) |
| VAE | CNN enc + 2D ViT dec (24 layers), FP32, 2.34 GB, 16× spatial downsample, 24 latent ch |
| Heads | `pdd_fused_heads.safetensors` (12 MB) + `pdd_config.json` — per-step PDD output heads |
| Precision | bf16 DiT (embed/timestep/output layers fp32); distilled **6 steps, no CFG** |
| Output | up to ~16 MP (4096×4096 … 6272×2688); best around 16 MP; small requests render on ≥2048² canvas then LANCZOS-resize |
| API | `POST /v1/images/generations` (JSON; `size`, `seed`, `response_format: b64_json`) · `POST /v1/images/edits` (multipart refs → `<Picture N>`) |
| Constraints | `num_inference_steps`/`guidance_scale` must be omitted or 6/1 (else HTTP 400); no `negative_prompt` |
| License | MiniMax-H3-Image Community License (repo `gated: false` — no accept-click needed) |
| Disk | ~135 GB needed of the repo's ~190 GiB (we skip `transformer_diffusers/`, `vae_diffusers/`, assets, examples) |

## 2. Fit math on this box

- **Resident layouts don't fit**: DiT bf16 (66.3 GB) + TE bf16 (~66 GB) ≈ 135 GB ≫ 72 GB card.
- **Chosen: single-GPU DLO** (`--diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"]}'`):
  - VRAM peak **14.7 GiB** (H200-measured, vLLM recipe table) + bge-m3's 1.9 GiB → ~17 GiB of 73 GiB on GPU0. **Fits with huge margin.**
  - Host RAM: **~124 GiB pinned** for streamed weights — 864 GiB available. Fits.
  - Speed cost: per-layer PCIe streaming. H200 reference: 8.3 s per 2048² t2i; RTX 4090 community report: ~20 s end-to-end for 1024² (cold-state unknown). **Our estimate: 30–120 s/image at 1024–2048² — ESTIMATE, measure it (P10).**
- GPU0 NUMA note: GPU0 sits on node 3 (~254 GiB); pinned allocs may straddle nodes — 864 GiB total available makes this a non-issue.

## 3. Blockers & non-negotiable gates

1. Download completeness — 12 DiT shards + 14 TE shards + exact VAE/heads sizes (`--check` enforces counts+bytes, not exit codes). Status: **in flight**.
2. `model_index.json` TE-conflict trap (older omni builds): `ValueError: model_index.json loads text_encoder from 'MiniMaxAI/MiniMax-H3', but … also has text_encoder/`. Fix documented in the launcher header + 4090 recipe: remove the THIRD `text_encoder` array entry (the remote-source object), keep the first two, validate JSON. `--check` prints the entries so we know in advance. Status: **untested on this image**.
3. Co-location gates: GPU headroom ≥ 20 GiB free on GPU0 (launcher-enforced); bge-m3 must stay UP (`--status` checks :8100 health); no cache drops, no GPU resets, `--restart no`.
4. Host RAM ≥ 160 GiB available at launch (launcher-enforced) — DLO pins ~124 GiB.
5. EDAC CE baseline **0** (2026-12-08, mc0, host up since 12-05) — re-check deltas after load (`recipe/edac-ce-watch.sh --status`).
6. Power cap: 300 W currently; 250 W needs interactive root (skipped — noted, not bypassed silently). DLO is a light compute profile; the historical trips came from 190 GB+ load bursts, and the DIMMs/board were replaced 12-03.

## 4. Staged plan

```bash
# Stage 0 — CPU-only (image, arch, model presence, model_index trap preview)
bash recipe/serve-minimax-h3-image.sh --check

# Stage 2 — real load (no dummy path exists for omni diffusion)
bash recipe/serve-minimax-h3-image.sh --serve
bash recipe/serve-minimax-h3-image.sh --wait      # cold start: ~135 GB ZFS read + 124 GiB pinned alloc; many minutes

# Verify — metadata, then (optionally) one real 1024×1024 render
GEN_VERIFY_IMAGE=1 bash recipe/serve-minimax-h3-image.sh --verify

# Generate (example)
curl -s localhost:8101/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model":"h3-image","prompt":"...","n":1,"size":"1024x1024","response_format":"b64_json","seed":42}' \
  -o resp.json && python3 -c "import base64,json;open('out.png','wb').write(base64.b64decode(json.load(open('resp.json'))['data'][0]['b64_json']))"

# Always after: bash recipe/run-log.sh --container minimax-h3-image-serve --stage serve
```

## 5. Launcher reference

| env | default | notes |
|---|---|---|
| `MODEL` | `/trunk/ai/huggingface/models/MiniMaxAI/MiniMax-H3-Image` | mounted ro at `/models/model` |
| `IMAGE` | `vllm/vllm-omni:minimax-h3-image` | vLLM 0.33.0 + omni (minimax_h3.py present) |
| `NAME` / `PORT` | `minimax-h3-image-serve` / `8101` | bge-m3 owns 8100, qwen4 8099 |
| `GPU_ID` | `0` | co-located with bge-m3 ON PURPOSE |
| `SERVED_MODEL` | `h3-image` | |
| `DLO_MODE` / `DLO_COMPONENTS` | `layer` / `dit,text_encoder` | the 14.7 GiB-peak profile |
| `GPU_FREE_MIB_MIN` | `20000` | headroom gate (replaces exclusivity gate) |
| `HOST_RAM_AVAIL_GIB_MIN` | `160` | pinned-weights gate |
| `WAIT_TIMEOUT` | `3600` | cold start is slow by design |
| `GEN_VERIFY_IMAGE` | `0` | `1` = --verify renders a smoke PNG |
| `EXTRA_ARGS` | — | appended to the vllm serve line |
| `--push` | — | Stage 5: publishes `run.sh` + `pensive.metadata` into the model dir (R-078) |

Fixed flags: `--omni --num-gpus 1 --usp 1 --text-encoder-tp-size 1 --tensor-parallel-size 1
--diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"]}'`,
`HF_HUB_OFFLINE=1`, `--restart no`, `--ipc=host --shm-size 8g`.

## 6. Verdict

**✅ PROVEN 2026-12-08 (R-077).** Measured on this box:

| Item | Measured |
|---|---|
| Cold start | 300 s to `/health` (123 GB ZFS read + ~124 GiB pinned alloc) |
| 1024×1024 t2i, steady | **16.0–16.7 s/image** (5 requests incl. first; engine 16.25–16.74 s) |
| GPU0 footprint | ~8 GiB idle during serve (9.9 GB total with bge-m3's 1.9) of 73.4 GB |
| Host RAM | 196.6 GiB for the container (pinned weights ~124 GiB) of 1003 GiB |
| Co-location | bge-m3 :8100 UP throughout, 0.85% CPU; GPU1 untouched; EDAC CE delta 0 |
| Output | 4/4 grocery PNGs, 3.1 MB each, valid PNG magic |

Note the resize behavior: small requests are rendered on a ≥2048² canvas then LANCZOS-resized —
the 16 s already includes that pipeline. Direct 2048²/4096² requests skip the resize (probably
slower per image, native detail).

**Open questions, priority order:**
1. Speed: 16 s/image is fine for batches, slow for interactive. Levers: bigger DLO headroom
   (only ~8 of 71 GB used — try keeping more resident, e.g. DLO components `["text_encoder"]`
   only, or `--diffusion-offload-config` layer tuning), CUDA-graph decode already on.
2. Quality vs GGUF path: bf16 DiT here beats the Q8_0 GGUF (LPIPS 0.083 vs bf16) — the GGUF/sd.cpp
   path would only win on speed-per-image if built for sm_120 (needs CUDA ≥ 12.8).
3. `min_generation_area` / direct large canvases for print-quality output.