#!/bin/bash
# push-to-pensive.sh — Stage 5 of every recipe: publish the launcher + metadata into the model dir.
#
# For each model we onboard, this writes TWO files next to the weights:
#   run.sh            — a copy of the recipe launcher, self-locating (MODEL/MODEL_DIR defaults to the
#                       dir run.sh lives in), with repo-internal paths patched to absolute. Single-GPU
#                       recipes take ONE optional arg = GPU id (`./run.sh 1`); multi-GPU recipes take
#                       none. Everything else is env-var overridable exactly like the repo launcher.
#   pensive.metadata  — JSON: model facts, resource requirements, measured status, and the skip/run
#                       decision inputs a serving helper needs (port, GPUs, VRAM, RAM, conflicts).
#
# Usage:
#   bash recipe/push-to-pensive.sh --from-launcher recipe/serve-sarvam-30b-gguf.sh   # push one
#   bash recipe/push-to-pensive.sh --all                                            # push every entry whose model dir exists
#   bash recipe/push-to-pensive.sh --plan /trunk/ai/huggingface/models/sarvamai/sarvam-30b-gguf/Q4_K_M
#                                    # read pensive.metadata, compare vs live state -> RUN / SKIP + reasons
#
# Every repo launcher also carries a `--push` verb that calls this with its own path, so the stage is
# triggerable from the recipe itself (AGENTS.md §6 Stage 5, §7 launcher contract).
#
# The per-model facts below are the hand-written half (arch, params, tiers, measured numbers) — the
# machine-readable half (image, port, container, paths) is parsed from the launcher at push time.
# Keep this table in sync with recipe/MODEL-CATALOG.md; when they disagree, the catalog wins and the
# correction is a one-line edit here, then re-push (--from-launcher is idempotent: it regenerates
# both files from the repo launcher + this table).

set -u
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_ROOT="/trunk/ai/huggingface/models"

log(){ echo "[push] $*"; }
die(){ log "ERROR: $*"; exit 1; }

# ─────────────────────────────────────────────────────────────────────────────
# Facts table — one entry per recipe launcher. Fields:
#   DIR        model dir run.sh is placed in (the quantized variant's root)
#   REPO       HF repo id                     VARIANT  subdir label ("" if root)
#   RUNTIME    llama.cpp | vllm | ktransformers | sglang
#   FORMAT     weights format string
#   ARCH       llama.cpp/vLLM arch string     PTOT  PACT  params (B)
#   CTX        native context                 SEQ   max_num_seqs default
#   GPU        "param:VARNAME" | "param:CUDA_VISIBLE_DEVICES" | "fixed:0,1"
#   GPUC       gpu count                      VRAM  per-GPU GB needed (measured ~ or estimated)
#   RAM        host RAM GB needed             OFFL  cpu_offload_gb (0 = none)
#   TIER       proven | should-fit | offload | blocked | not-on-disk
#   MEASURED   measured summary ("" if none)  PROVEN date or ""
#   RUNLOG     ledger refs                    RECIPE doc path (or catalog anchor)
#   PORT       default port (parsed from launcher too; table is authoritative for metadata)
#   NOTES      semicolon-separated notes      ALT   "name=path" alternates ("" if none)
#   BLOCKED    why blocked (TIER=blocked only)
# ─────────────────────────────────────────────────────────────────────────────
facts_for(){
  # reset all outputs first (the --all loop reuses them across calls)
  DIR=""; REPO=""; VARIANT=""; RUNTIME=""; FORMAT=""; ARCH=""; PTOT=0; PACT=0; CTX=0; SEQ=1
  GPU=""; GPUC=0; VRAM=0; RAM=0; OFFL=0; TIER=""; MEASURED=""; PROVEN=""
  RUNLOG=""; RECIPE=""; PORT=0; NOTES=""; ALT=""; BLOCKED=""; SKIP_ALL=0; VHEADROOM=4
  case "$1" in
    serve-qwen-image-21.sh)
      DIR="$MODELS_ROOT/Qwen/Qwen-Image-2.1"; REPO="Qwen/Qwen-Image-2.1"; VARIANT=""
      RUNTIME="vllm-omni"; FORMAT="bf16 DiT ~7.1B (QwenImage21Transformer2DModel, 32L) + Qwen3-VL ~8.8B TE + VAE (diffusers layout, QwenImage21Pipeline)"
      ARCH="QwenImage21Pipeline"; PTOT=16.6; PACT=7.1; CTX=0; SEQ=0
      GPU="param:GPU_ID"; GPUC=1; VRAM=33; RAM=0; OFFL=0
      TIER="proven"; MEASURED="~19.8-20.0 s per 1024x1024 t2i (50 steps @ ~2.7 it/s, 2 reqs seed 7, valid coherent PNGs); UP 105 s; 32.5 GiB VRAM resident GPU0 beside bge-m3 (unaffected); EDAC CE delta 0 (2026-12-08)"; PROVEN="2026-12-08"
      RUNLOG="R-079..R-081"; RECIPE="recipe/QWEN-IMAGE-21-RECIPE.md"; PORT=8102
      NOTES="diffusion serve, NOT chat: POST /v1/images/generations (JSON, size WIDTHxHEIGHT, response_format b64_json, seed honored, deterministic); needs a vllm-omni image that REGISTERS QwenImage21Pipeline — vllm/vllm-omni:minimax-h3-image (vLLM 0.33) does; the :qwen-image21 tag (vLLM 0.29, Qwen-Image 1.0 only) does NOT — pick by registry grep, not tag; whole-card residency, NO offload config (~124 GiB pinned host RAM saved vs the h3 DLO profile); edits/multimodal path wired in the omni registry but untested; CO-LOCATED with bge-m3 on GPU0 by design (headroom gate); stop via ./run.sh --stop"
      ALT=""; BLOCKED="" ;;
    serve-minimax-h3-image.sh)
      DIR="$MODELS_ROOT/MiniMaxAI/MiniMax-H3-Image"; REPO="MiniMaxAI/MiniMax-H3-Image"; VARIANT=""
      RUNTIME="vllm-omni"; FORMAT="bf16 DiT 33.1B + Qwen3-VL-32B bf16 TE + FP32 VAE (diffusers layout)"
      ARCH="MiniMaxH3ImagePipeline"; PTOT=67; PACT=33.1; CTX=4096; SEQ=1
      GPU="param:GPU_ID"; GPUC=1; VRAM=15; RAM=200; OFFL=0
      TIER="proven"; MEASURED="16.0-16.7 s per 1024x1024 t2i (5 reqs incl. warm smoke); UP 300 s; ~8 GiB VRAM idle on GPU0 + ~197 GiB host RAM (pinned DLO weights); bge-m3 co-located unaffected (2026-12-08)"; PROVEN="2026-12-08"
      RUNLOG="R-077..R-078"; RECIPE="recipe/MINIMAX-H3-IMAGE-RECIPE.md"; PORT=8101
      NOTES="diffusion serve, NOT chat: POST /v1/images/generations (+ /v1/images/edits multipart); needs the vllm/vllm-omni image (vLLM 0.33 + --omni); layerwise DLO offload of dit+text_encoder keeps VRAM ~8 GiB at the cost of ~16 s/image; params: DiT 33.1B (active per step) + TE 33.4B (once per request) + VAE 0.6B; CO-LOCATED with bge-m3 on GPU0 by design (headroom gate, not exclusivity); model_index.json remote-TE entry removed pre-launch per the 4090-recipe fix (backup model_index.json.bak-20261208 in dir); 6 steps no CFG; size WIDTHxHEIGHT rendered on a >=2048^2 canvas then LANCZOS-resized; stop via ./run.sh --stop"
      ALT="unsloth/MiniMax-H3-Image-GGUF=stable-diffusion.cpp path (NOT taken: needs a CUDA >=12.8 build for sm_120 + VAE/Qwen3-VL TE GGUF downloads)"; BLOCKED="" ;;
    serve-bge-m3.sh)
      DIR="$MODELS_ROOT/BAAI/bge-m3"; REPO="BAAI/bge-m3"; VARIANT=""
      RUNTIME="vllm"; FORMAT="fp32 checkpoint (served bf16), dense embeddings"; ARCH="XLMRobertaModel"; PTOT=0.568; PACT=0.568; CTX=8192; SEQ=0
      GPU="param:GPU_ID"; GPUC=1; VRAM=2; RAM=1; OFFL=0
      TIER="proven"; MEASURED="8.9 ms single short text; 1284 emb/s @ batch-256 (compiled); cos 0.9999 vs HF fp32 reference (2026-12-06)"; PROVEN="2026-12-06"
      RUNLOG="R-076"; RECIPE="recipe/BGE-M3-RECIPE.md"; PORT=8100
      NOTES="embedding (pooling) serve: /v1/embeddings, DENSE vectors only (no sparse/ColBERT via vLLM; no /v1/rerank — bge-m3 is not bge-reranker-v2-m3); no KV pool allocated (encoder-only pooling); vLLM 0.33 pooling switch is --convert embed (--task removed); replaced inkling2-mini-serve on GPU0 per user 2026-12-06 (restore: recipe/serve-inkling2-mini.sh, :8098)"
      ALT=""; BLOCKED="" ;;
    serve-inkling2-mini.sh)
      DIR="$MODELS_ROOT/thinkingmachines/Inkling-2-Mini"; REPO="thinkingmachines/Inkling-2-Mini"; VARIANT=""
      RUNTIME="vllm"; FORMAT="NVFP4 MoE loop (modelopt), VLM-capable + DSpark-7 draft"; ARCH="Inkling2LoopForConditionalGeneration"; PTOT=30; PACT=6; CTX=512000; SEQ=0
      GPU="param:CUDA_VISIBLE_DEVICES"; GPUC=1; VRAM=69; RAM=4; OFFL=0; VHEADROOM=2
      TIER="proven"; MEASURED="ctx ceiling 512,000 tok (KV pool 519,396 @ 1.01x; 640k+ fails); decode 152-172 tok/s bs=1; long prefill ~3,900 tok/s cold (2026-12-04)"; PROVEN="2026-12-04"
      RUNLOG="R-064..R-068"; RECIPE="recipe/INKLING2-MINI-RECIPE.md"; PORT=8098
      NOTES="whole-card recipe (gpu_memory_utilization=1.0, dedicated GPU, exclusivity-enforced); thinking model (inkling reasoning parser) — budget max_tokens >= 100 for reasoning prefix; replaces the manual inkling-vllm :8000 instance (stopped 2026-12-04, inspect in evidence/); image is a pinned retag of vllm/vllm-openai:nightly build 3f80650e4049 (v0.34.1rc1.dev353+g94e09ea83); dspark-7 probabilistic draft from mtp.safetensors; hybrid attention 20 SWA-1024 + 4 full layers; 23-layer ViT (image input works)"
      ALT=""; BLOCKED="" ;;
    serve-sarvam-30b-gguf.sh)
      DIR="$MODELS_ROOT/sarvamai/sarvam-30b-gguf/Q4_K_M"; REPO="sarvamai/sarvam-30b-gguf"; VARIANT="Q4_K_M"
      RUNTIME="llama.cpp"; FORMAT="GGUF Q4_K_M"; ARCH="bailingmoe2"; PTOT=30; PACT=2.4; CTX=131072; SEQ=1
      GPU="param:GPU_ID"; GPUC=1; VRAM=21.2; RAM=4; OFFL=0
      TIER="proven"; MEASURED="318.8 tok/s @ bs=1 np=1; ~610 tok/s aggregate @ np=4 (2026-12-04)"; PROVEN="2026-12-04"
      RUNLOG="R-060..R-062"; RECIPE="recipe/SARVAM-30B-RECIPE.md"; PORT=8097
      NOTES="thinking model: budget max_tokens >= 1000 or content arrives empty (reasoning_content holds the think block); GPU0 held by inkling-vllm as of 2026-12-04"
      ALT=""; BLOCKED="" ;;
    serve-qwen38-27b-fp8.sh)
      DIR="$MODELS_ROOT/Qwen/Qwen3.8-27B-FP8"; REPO="Qwen/Qwen3.8-27B-FP8"; VARIANT=""
      RUNTIME="vllm"; FORMAT="FP8 dense"; ARCH="Qwen3_5ForConditionalGeneration"; PTOT=27; PACT=27; CTX=262144; SEQ=1
      GPU="param:CUDA_VISIBLE_DEVICES"; GPUC=1; VRAM=62; RAM=4; OFFL=0
      TIER="proven"; MEASURED="22.6-24 tok/s eager @ bs=1; MTP ~2.8x; 479,960-tok KV @ 262k (2026-11-15)"; PROVEN="2026-11-15"
      RUNLOG="R-057..R-059"; RECIPE="recipe/MODEL-CATALOG.md (Recipe B)"; PORT=8096
      NOTES="in-checkpoint MTP drafter; enable via SPEC_CONFIG (see launcher); TP1 = any free GPU via ./run.sh <gpu_id>"
      ALT=""; BLOCKED="" ;;
    serve-qwen38-flash-next-nvfp4.sh)
      DIR="$MODELS_ROOT/nvidia/Qwen3.8-Flash-Next-NVFP4"; REPO="nvidia/Qwen3.8-Flash-Next-NVFP4"; VARIANT=""
      RUNTIME="vllm"; FORMAT="NVFP4 MoE + 51B ngram/PLE table"; ARCH="Qwen4ExpForConditionalGeneration"; PTOT=125; PACT=6; CTX=262144; SEQ=2
      GPU="fixed:0,1"; GPUC=2; VRAM=54; RAM=56; OFFL=0
      TIER="proven"; MEASURED="72-74 tok/s steady @ bs=1 x3 (2026-11-14 re-proven, P2P on)"; PROVEN="2026-11-14"
      RUNLOG="R-055..R-056 (orig R-0xx 2026-09)"; RECIPE="recipe/MODEL-CATALOG.md (Recipe A)"; PORT=8090
      NOTES="PLE n-gram table (~52 GB) must live in host RAM (VLLM_PLE_CPU_OFFLOAD=1); answers arrive in message.reasoning + content — budget max_tokens for the ~43-tok reasoning prefix; CUDA graphs ON by default (warmup burst: riskiest moment, prove on dummy first)"
      ALT=""; BLOCKED="" ;;
    serve-qwen38-flash-next-fp8.sh)
      DIR="$MODELS_ROOT/Qwen/Qwen3.8-Flash-Next-FP8"; REPO="Qwen/Qwen3.8-Flash-Next-FP8"; VARIANT=""
      RUNTIME="vllm"; FORMAT="FP8 MoE"; ARCH="Qwen4ExpForConditionalGeneration"; PTOT=125; PACT=6; CTX=262144; SEQ=1
      GPU="fixed:0,1"; GPUC=2; VRAM=61; RAM=20; OFFL=8
      TIER="proven"; MEASURED="~20-24 tok/s (superseded 2026-11-15 by Recipe B for the fast/lean tier)"; PROVEN="2026-10"
      RUNLOG="R-0xx; see catalog Recipe C"; RECIPE="recipe/MODEL-CATALOG.md (Recipe C)"; PORT=8092
      NOTES="8 GB/worker weight offload; same arch as Recipe A with heavier weights"
      ALT="serve-qwen38-flash-next-fp8-seqs2.sh=MAX_NUM_SEQS=2 tuning variant (same dir, same port — not pushed as a separate run.sh)"; BLOCKED="" ;;
    serve-glm-53-flash-kt.sh)
      DIR="$MODELS_ROOT/zai-org/GLM-5.3-Flash"; REPO="zai-org/GLM-5.3-Flash"; VARIANT=""
      RUNTIME="ktransformers"; FORMAT="FP8 MoE, CPU-resident experts (FP8-AVX2)"; ARCH="Glm5NextForConditionalGeneration"; PTOT=320; PACT=18; CTX=501025; SEQ=1
      GPU="param:GPU"; GPUC=1; VRAM=50; RAM=460; OFFL=0
      TIER="proven"; MEASURED="5.81 tok/s @ bs=1; aggregate 5.83->7.05 @ N=1->4 (2026-10-01)"; PROVEN="2026-10-01"
      RUNLOG="R-022..R-031"; RECIPE="recipe/GLM-53-FLASH-KT-RECIPE.md"; PORT=8093
      NOTES="experts execute on CPU (needs ~448 GiB free RAM, measured peak); GPU does attention only; full 501,025 ctx; needs the pensive/glm53-kt image (build: recipe/Dockerfile.glm53-kt)"
      ALT="serve-glm-53-flash.sh=vLLM FP8 TP1 + 280 GB offload (~1 tok/s, superseded); serve-glm-53-flash-nvfp4.sh=vLLM NVFP4 TP2 (different model dir: nvidia/GLM-5.3-Flash-NVFP4)"; BLOCKED="" ;;
    serve-glm-53-flash-nvfp4.sh)
      DIR="$MODELS_ROOT/nvidia/GLM-5.3-Flash-NVFP4"; REPO="nvidia/GLM-5.3-Flash-NVFP4"; VARIANT=""
      RUNTIME="vllm"; FORMAT="NVFP4 MoE (ModelOpt)"; ARCH="Glm5NextForConditionalGeneration"; PTOT=320; PACT=18; CTX=8192; SEQ=1
      GPU="fixed:0,1"; GPUC=2; VRAM=66; RAM=70; OFFL=32
      TIER="offload"; MEASURED="2.4-2.5 tok/s @ bs=1 eager, comm-bound (NCCL spin-wait) (2026-09-24)"; PROVEN="2026-09-24"
      RUNLOG="R-014..R-020"; RECIPE="recipe/GLM-53-FLASH-NVFP4-RECIPE.md"; PORT=8092
      NOTES="needs the pensive/glm53-flash:nope-sm120-617d0cc image (stock vLLM blocked on sm_120, R-014/R-015); bf16 KV mandatory (never auto); eager (CUDA graphs NEVER); 32 heads/rank = TP2; Stage 3 next: MTP"
      ALT=""; BLOCKED="" ;;
    serve-glm-53-flash.sh)
      DIR="$MODELS_ROOT/zai-org/GLM-5.3-Flash"; REPO="zai-org/GLM-5.3-Flash"; VARIANT=""
      RUNTIME="vllm"; FORMAT="FP8 MoE"; ARCH="Glm5NextForConditionalGeneration"; PTOT=320; PACT=18; CTX=8192; SEQ=1
      GPU="fixed:0,1"; GPUC=2; VRAM=72; RAM=310; OFFL=150
      TIER="offload"; MEASURED="~1 tok/s expected (never promoted; superseded by the KT path)"; PROVEN=""
      RUNLOG="see GLM-53-FLASH-RECIPE.md"; RECIPE="recipe/GLM-53-FLASH-RECIPE.md"; PORT=8091
      NOTES="superseded: same model dir as the KT recipe — KT (5.81 tok/s) owns run.sh there; this launcher stays available in the repo"
      ALT=""; BLOCKED=""; SKIP_ALL=1 ;;
    serve-deepseek-v41-flash.sh)
      DIR="$MODELS_ROOT/deepseek-ai/DeepSeek-V4.1-Flash-1214"; REPO="deepseek-ai/DeepSeek-V4.1-Flash-1214"; VARIANT=""
      RUNTIME="vllm"; FORMAT="FP8 MoE"; ARCH="DeepseekV41ForCausalLM"; PTOT=763; PACT=16; CTX=1048576; SEQ=12
      GPU="fixed:0,1"; GPUC=2; VRAM=66; RAM=786; OFFL=87.374
      TIER="proven"; MEASURED="P2.7 PROMOTED 2026-12-20 (R-137/R-138; validation R-139): 14.76 tok/s single (ITL 63.7 ms; +17.3% over P2.8b 12.58/75.5; pre-P2 9.25/103.8 +36.0%), 26.81 aggregate @ c=12 (2-pass mean; +7.5% over 24.95; pre-P2 17.23 +44.8%); per-host-layer LFU expert cache K=4 (0.91 GiB/rank) + arena 3 GiB KV = 1,222,746 tok = 2.33x @512K; boundary cap 87.374 = 26 full layers offloaded/layer26 resident; margin 8.98 GiB pre-deep / 6.14 post-deep; accuracy bit-exact (broad 6/6, 256-tok 256/256 logprob 0.0, deep needles); R-139 confirmation 14.89/63.0, 26.82/438.9; K=8 rejected (~5.2 GiB post-deep too thin); P2.8d 84.012 rejected (4.00 GiB post-deep); ctx ladder 65K->256K->512K PROVEN: prefill ~1.15 ms/tok LINEAR (512K prompt ~10 min), deep-ctx ITL = short-ctx ITL, needles perfect at 30/85% of 438K, 2x218K concurrent wait=0 (2026-12-17)"; PROVEN="2026-12-15"
      RUNLOG="R-042..R-105, R-114..R-139"; RECIPE="recipe/DEEPSEEK-V41-FLASH-RECIPE.md"; PORT=8094
      NOTES="NEVER --dummy (the dummy tool OOMs the host, R-045/R-046). Image: vllm/vllm-openai:nightly (0.34.1rc1.dev353) — CUDA >= 13 REQUIRED (DeepGEMM sm_120 #error on cu129, R-085). Verified config (P2.7b PROMOTED 2026-12-21, R-142/R-143; validation R-145): TP2, boundary-aware offload cap 90.735/wkr + --cpu-offload-params experts (all dense GPU-resident; declaration-order default re-streams early dense per token, #54593; UVA offloader commits whole params so 90.735 lands 27 full layers 0-26 = 90.77 GiB offloaded, loading 50.50 GiB; 3.3618 GiB/layer), 3 GiB KV arena (--kv-cache-memory-bytes 3221225472; 1,222,746 tok = 2.33x @512K; 4 GiB = 3.11x pre-P2.7), seqs 12, ctx 524288, graphs, deepseek_v41 tool+reasoning parsers, + P2/P2.7b overlay (P2_EXPERT_STAGING=1, P2_CACHE_SLOTS=16; bind-mount recipe/experiments/deep_gemm_moe_p27.py over vLLM deep_gemm_moe.py; Triton unique-expert dedup + int64 vectorized UVA->GPU staging at 25.6 GB/s + per-host-layer persistent GPU LFU cache K=16 = 3.78 GiB/rank across 27 host layers gathering hits from HBM; 0.63 GiB/GPU staging; rollback to P2.7 K=4: P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374; to P2.8b: P2_CACHE_SLOTS=0 + 4 GiB arena + deep_gemm_moe_p2.py; or P2_EXPERT_STAGING=0). Measured c=1 18.61 tok/s / ITL 49.45 ms (+25.0 % vs P2.7 K=4), c=12 31.79 tok/s / ITL 368.7 ms (+18.5 %). Host steady: Shmem ~595.5 GiB canonical (forks ~608; construction peak 786), MemAvail ~343. VRAM launch margin 9.40 GiB pre-deep, 7.00 GiB post-deep (>5 watch; deep workspace fixed ~2.5 GiB). The KV arena readback is ctx-DEPENDENT (sparse-KV: bounded HiSparseHot + SWA replay; only 4 indexer layers linear) — re-read 'Maximum concurrency' after every ctx change. preempt counter = 1/request (hisparse spill path), NOT KV pressure. 1M ctx untested (arena readback would decide)."
      ALT="serve-deepseek-v41-flash-nvfp4.sh=NVFP4 sibling (different model dir, blocked/untested)"; BLOCKED="" ;;
    serve-qwen4-35b-a3b-fp8.sh)
      DIR="$MODELS_ROOT/Qwen/Qwen4-35B-A3B-FP8"; REPO="Qwen/Qwen4-35B-A3B-FP8"; VARIANT=""
      RUNTIME="vllm"; FORMAT="FP8 MoE (dedicated qwen4 image, native NVFP4 KV)"; ARCH="Qwen4MoeForConditionalGeneration"; PTOT=35; PACT=3; CTX=1048576; SEQ=1
      GPU="param:GPU_INDEX"; GPUC=1; VRAM=65; RAM=24; OFFL=0
      TIER="proven"; MEASURED="~157 tok/s steady bs=1 (graphs ON + MTP 2 tok, 0.90 util, 131,072 ctx, 3 timing rounds warmup-discarded); eager baseline ~10 tok/s; KV 2,439,078 tok (18.61x @128k) (2026-12-04)"; PROVEN="2026-12-04"
      RUNLOG="R-071..R-073"; RECIPE="recipe/QWEN4-35B-A3B-FP8-RECIPE.md"; PORT=8099
      NOTES="multimodal (Qwen4MoeForConditionalGeneration); GPU1 only (GPU0 held by non-pensive inkling2-mini-serve, :8098); dedicated vllm/vllm-openai:qwen4 image required; model mounted in-container (/model:ro); qwen4 tool/reasoning parsers on (OpenWebUI auto tool choice needs --enable-auto-tool-choice --tool-call-parser); n-gram table (~20.5 GB) pinned host RAM"
      ALT=""; BLOCKED="" ;;
    serve-deepseek-v41-flash-nvfp4.sh)
      DIR="$MODELS_ROOT/nvidia/DeepSeek-V4.1-Flash-NVFP4"; REPO="nvidia/DeepSeek-V4.1-Flash-NVFP4"; VARIANT=""
      RUNTIME="vllm"; FORMAT="NVFP4 MoE + mxfp4 Engram"; ARCH="DeepseekV4ForCausalLM"; PTOT=763; PACT=16; CTX=1000000; SEQ=1
      GPU="fixed:0,1"; GPUC=2; VRAM=72; RAM=672; OFFL=0
      TIER="blocked"; MEASURED=""; PROVEN=""
      RUNLOG="R-042..R-048"; RECIPE="recipe/DEEPSEEK-V41-FLASH-RECIPE.md"; PORT=8095
      NOTES="weights ARE on disk (429 GB, download completed after R-042) but cannot serve: model *construction* ramps host memory >=672 GiB with no plateau (R-045/R-046); dummy loader accumulation measured live"
      ALT=""; BLOCKED="construction-time host-RAM ramp (R-045..R-048) — measured on the 751 GiB host; the FP8 sibling is PROVEN on 1003 GiB (ramp plateaus 786 GiB, R-085/R-086) so the reopen condition is MET, but NVFP4 itself was never retried (untested); needs a CUDA >= 13 image (R-085)" ;;
    *) return 1 ;;
  esac
}

# ─────────────────────────── helpers ───────────────────────────

# Parse the launcher's MODEL / MODEL_DIR default (first match) — informational; DIR in the table is
# authoritative for placement.
launcher_model_default(){
  grep -m1 -E '^MODEL(_DIR)?="\$\{MODEL(_DIR)?:-' "$1" | sed -E 's/^MODEL(_DIR)?="\$\{MODEL(_DIR)?:-([^}]*)\}.*/\3/'
}

repo_rev(){ git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown; }

gen_run_sh(){
  local launcher="$1" out="$2" gpu_mode="$3"   # gpu_mode: param:VAR | param:CUDA_VISIBLE_DEVICES | fixed:...
  local preamble gpu_block

  case "$gpu_mode" in
    param:*)
      local var="${gpu_mode#param:}"
      gpu_block="case \"\${1:-}\" in
  ''|-*) ;;                      # no arg, or a verb (--status/--stop/...) — pass through
  *) ${var}=\"\$1\" ;;           # bare integer = GPU id
esac"
      ;;
    param:CUDA_VISIBLE_DEVICES)
      gpu_block="case \"\${1:-}\" in
  ''|-*) ;;                      # no arg, or a verb — pass through
  *) export CUDA_VISIBLE_DEVICES=\"\$1\" ;;
esac"
      ;;
    fixed:*)
      gpu_block="case \"\${1:-}\" in
  ''|-*) ;;                      # verbs pass through
  *) echo \"run.sh takes no GPU argument (multi-GPU recipe; override env vars instead)\"; exit 2 ;;
esac"
      ;;
    *) die "unknown gpu mode: $gpu_mode" ;;
  esac

  preamble="
# === pensive push preamble (generated $(date +%F) by recipe/push-to-pensive.sh; source of truth: recipe/$(basename "$launcher")) ===
# run.sh lives inside the model dir: default the model path to this directory.
_PUSH_DIR=\"\$(cd \"\$(dirname \"\${BASH_SOURCE[0]}\")\" && pwd)\"
MODEL_DIR=\"\${MODEL_DIR:-\$_PUSH_DIR}\"
MODEL=\"\${MODEL:-\$_PUSH_DIR}\"
${gpu_block}
# === end pensive push preamble ===
"

  # Rebuild from the repo launcher (single source of truth -> idempotent re-push):
  #  1. copy verbatim
  #  2. patch REPO_DIR (launchers resolve it relative to their own location; a copy two levels
  #     deeper would resolve to the wrong place)
  #  3. insert the preamble right after `set -u` (before the launcher's own ${VAR:-default} lines,
  #     so the preamble's values win while remaining env-overridable)
  awk -v preamble="$preamble" '
    !done && /^set -u[[:space:]]*$/ { print; printf "%s", preamble; done=1; next }
    { print }
    END { if (!done) { print "ERROR: no `set -u` line found in launcher" > "/dev/stderr"; exit 1 } }
  ' "$launcher" \
  | sed -E "s|^REPO_DIR=.*|REPO_DIR=\"$REPO_DIR\"  # patched by push-to-pensive.sh (was relative to the recipe dir)|" \
  > "$out"
  chmod +x "$out"
}

bundle_p2_overlay(){
  # If the launcher carries a P2_PATCH_FILE default, bundle that overlay into the model dir
  # next to run.sh and rewrite the pushed run.sh to use the bundled local copy (offline-safe),
  # while recording a pinned GitHub raw URL at the current commit as provenance/fallback.
  local out="$1" dir="$2"
  grep -q '^P2_PATCH_FILE=' "$out" || return 0
  local line rel base
  line=$(grep -m1 '^P2_PATCH_FILE=' "$out")
  rel=$(printf '%s\n' "$line" | grep -oE 'recipe/experiments/[A-Za-z0-9_.-]+\.py' | head -1)
  [ -n "$rel" ] || rel="recipe/experiments/deep_gemm_moe_p2.py"
  base=$(basename "$rel")
  local src="$REPO_DIR/$rel"
  [ -f "$src" ] || { log "  warn: P2 overlay source not found at $src — not bundled"; return 0; }
  mkdir -p "$dir/.pensive-patches" || die "cannot create $dir/.pensive-patches"
  cp -f "$src" "$dir/.pensive-patches/$base" || die "copy P2 overlay failed: $src"
  local sha remote url=""
  sha=$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo main)
  remote=$(git -C "$REPO_DIR" remote get-url origin 2>/dev/null || true)
  case "$remote" in
    https://github.com/*)
      local gh="${remote#https://github.com/}"; gh="${gh%.git}"
      url="https://raw.githubusercontent.com/${gh}/${sha}/${rel}" ;;
    git@github.com:*)
      local gh="${remote#git@github.com:}"; gh="${gh%.git}"
      url="https://raw.githubusercontent.com/${gh}/${sha}/${rel}" ;;
  esac
  python3 - "$out" "$url" "$sha" "$rel" "$base" <<'PYEMB'
import pathlib, sys
out, url, sha, rel, base = sys.argv[1:6]
p = pathlib.Path(out)
lines = p.read_text().splitlines()
res = []
for line in lines:
    if line.startswith("P2_PATCH_URL="):
        continue
    if line.startswith("P2_PATCH_FILE="):
        res.append(f"# P2 overlay bundled by push-to-pensive.sh from {rel} @ {sha}")
        if url:
            res.append(f"# pinned source URL: {url}")
            res.append(f'P2_PATCH_URL="${{P2_PATCH_URL:-{url}}}"')
        else:
            res.append('P2_PATCH_URL="${P2_PATCH_URL:-}"')
        res.append(f'P2_PATCH_FILE="${{P2_PATCH_FILE:-$_PUSH_DIR/.pensive-patches/{base}}}"')
    else:
        res.append(line)
p.write_text("\n".join(res) + "\n")
PYEMB
  chmod +x "$out"
  log "  bundled P2 overlay -> $dir/.pensive-patches/$base (git ${sha}${url:+, url $url})"
}

write_metadata(){
  local out="$1" launcher="$2"
  # machine-readable half from the launcher
  local l_image l_name l_port l_tp l_len l_seqs l_util l_offl
  l_image=$(grep -m1 -oE '^IMAGE="\$\{IMAGE:-[^}]+\}' "$launcher" | sed -E 's/.*:-([^}]+).*/\1/' | cut -d'#' -f1 | xargs)
  l_name=$( grep -m1 -oE '^NAME="\$\{NAME:-[^}]+\}'   "$launcher" | sed -E 's/.*:-([^}]+).*/\1/' | cut -d'#' -f1 | xargs)
  l_port=$( grep -m1 -oE '^PORT="\$\{PORT:-[0-9]+\}'  "$launcher" | grep -oE '[0-9]+' | head -1)
  l_tp=$(   grep -m1 -oE '^TP="\$\{TP:-[0-9]+\}'      "$launcher" | grep -oE '[0-9]+' | head -1)
  l_len=$(  grep -m1 -oE '^MAX_MODEL_LEN="\$\{MAX_MODEL_LEN:-[0-9]+\}' "$launcher" | grep -oE '[0-9]+' | head -1)
  l_seqs=$( grep -m1 -oE '^MAX_NUM_SEQS="\$\{MAX_NUM_SEQS:-[0-9]+\}'   "$launcher" | grep -oE '[0-9]+' | head -1)
  l_offl=$( grep -m1 -oE '^CPU_OFFLOAD_GB="\$\{CPU_OFFLOAD_GB:-[0-9]+\}' "$launcher" | grep -oE '[0-9]+' | head -1)
  l_util=$( grep -m1 -oE '^GPU_MEM_UTIL="\$\{GPU_MEM_UTIL:-[0-9.]+\}' "$launcher" | grep -oE '[0-9.]+' | head -1)
  l_port="${l_port:-$PORT}"; l_tp="${l_tp:-1}"; l_len="${l_len:-$CTX}"; l_seqs="${l_seqs:-$SEQ}"; l_offl="${l_offl:-$OFFL}"
  l_util="${l_util:-0.90}"

  # on-disk truth (GB, 1e9)
  local disk_gb
  disk_gb=$(du -sb "$DIR" 2>/dev/null | awk '{printf "%.1f", $1/1e9}')
  disk_gb="${disk_gb:-0}"

  # GPU ids string for metadata
  local gpu_ids run_cmd min_gpu_free vhead
  vhead="${VHEADROOM:-4}"
  case "$GPU" in
    param:*)           gpu_ids="any-single (./run.sh <gpu_id>)"; run_cmd="./run.sh <gpu_id>"; min_gpu_free=$VRAM ;;
    param:CUDA_VISIBLE_DEVICES) gpu_ids="any-single (./run.sh <gpu_id>)"; run_cmd="./run.sh <gpu_id>"; min_gpu_free=$VRAM ;;
    fixed:*)           gpu_ids="${GPU#fixed:}"; run_cmd="./run.sh"; min_gpu_free=$VRAM ;;
  esac
  # headroom for CUDA context + activations (whole-card recipes set VHEADROOM lower)
  min_gpu_free=$(python3 -c "import math; print(math.ceil($min_gpu_free + $vhead))")

  # JSON-escape the free-text fields (backslash, double quote, then newlines)
  jesc(){ python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$1"; }
  local notes_j alt_j measured_j blocked_j recipe_j
  notes_j=$(jesc "$NOTES"); alt_j=$(jesc "$ALT"); measured_j=$(jesc "$MEASURED")
  blocked_j=$(jesc "$BLOCKED"); recipe_j=$(jesc "$RECIPE")

  cat > "$out" <<EOF
{
  "schema": "pensive.metadata/1",
  "generated": "$(date +%Y-%m-%dT%H:%M:%S%z)",
  "generator": "recipe/push-to-pensive.sh (repo $REPO_DIR @ $(repo_rev))",
  "source_recipe": "recipe/$(basename "$launcher")",

  "model": {
    "repo": "$REPO",
    "variant": "$VARIANT",
    "path": "$DIR",
    "on_disk_gb": $disk_gb,
    "format": $(jesc "$FORMAT"),
    "arch": "$ARCH",
    "params_total_b": $PTOT,
    "params_active_b": $PACT,
    "context_native": $CTX
  },

  "serve": {
    "runtime": "$RUNTIME",
    "image": "$l_image",
    "container": "$l_name",
    "port": $l_port,
    "run_command": "$run_cmd",
    "gpu": { "count": $GPUC, "ids": "$gpu_ids", "tp": $l_tp, "vram_per_gpu_gb": $VRAM },
    "host_ram_gb": $RAM,
    "cpu_offload_gb": $l_offl,
    "max_model_len": $l_len,
    "max_num_seqs": $l_seqs,
    "gpu_mem_util": $l_util
  },

  "status": {
    "tier": "$TIER",
    "measured": $measured_j,
    "proven_date": "$PROVEN",
    "run_log_refs": "$RUNLOG",
    "recipe_doc": $recipe_j,
    "blocked_reason": $blocked_j
  },

  "requires": {
    "gpus_free": $GPUC,
    "min_gpu_free_gb_per_gpu": $min_gpu_free,
    "min_host_ram_avail_gb": $RAM,
    "port_free": $l_port,
    "exclusive": true,
    "weights_present": true
  },

  "skip_if": {
    "port_in_use": $l_port,
    "container_name_exists": "$l_name",
    "fewer_than_gpus_free": $GPUC,
    "tier": "$TIER"
  },

  "alternates": $alt_j,
  "notes": $notes_j
}
EOF
}

push_one(){
  local launcher="$1"
  local base; base=$(basename "$launcher")
  facts_for "$base" || die "no facts-table entry for $base — add one to recipe/push-to-pensive.sh first"
  [ -f "$launcher" ] || die "launcher not found: $launcher"
  [ -d "$DIR" ] || die "model dir missing: $DIR (for $base — not pushed; weights not on disk?)"
  # ownership guard: another recipe already owns this dir -> require --force (prevents clobber;
  # e.g. the superseded serve-glm-53-flash.sh vs the proven KT recipe in zai-org/GLM-5.3-Flash)
  if [ -f "$DIR/pensive.metadata" ] && [ "${FORCE:-0}" != 1 ]; then
    local cur
    cur=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_recipe"])' "$DIR/pensive.metadata" 2>/dev/null || echo "?")
    [ "$cur" = "recipe/$base" ] || die "$DIR is owned by $cur — $base would clobber it. Use --force if intentional."
  fi
  local lmodel; lmodel=$(launcher_model_default "$launcher")
  log "pushing $base -> $DIR (launcher default model: ${lmodel:-?})"
  [ "$lmodel" = "$DIR" ] || log "  note: launcher default MODEL differs from placement dir (placement wins: $DIR)"
  gen_run_sh  "$launcher" "$DIR/run.sh" "$GPU"
  bundle_p2_overlay "$DIR/run.sh" "$DIR"
  write_metadata "$DIR/pensive.metadata" "$launcher"
  log "  wrote run.sh ($(wc -c < "$DIR/run.sh") bytes) + pensive.metadata ($(wc -c < "$DIR/pensive.metadata") bytes)"
}

# ─────────────────────────── --plan: the run/skip decision ───────────────────────────
# Reference implementation of what a serving helper does with pensive.metadata:
# weights present? -> tier blocked? -> container exists? -> port free? -> GPUs free? -> RAM?
plan(){
  local dir="$1"
  local meta="$dir/pensive.metadata"
  [ -f "$meta" ] || die "no pensive.metadata in $dir (push first)"
  python3 - "$meta" "$dir" <<'PYEOF'
import json, socket, subprocess, sys, os, shutil

meta, dirpath = json.load(open(sys.argv[1])), sys.argv[2]
req, skip = meta["requires"], meta["skip_if"]
reasons, ok = [], True
def bad(msg): globals()["ok"] = False; reasons.append("SKIP: " + msg)
def good(msg): reasons.append("ok: " + msg)

# 1. weights
if not os.path.isdir(dirpath) or not os.listdir(dirpath): bad(f"weights missing: {dirpath}")
else: good(f"weights present ({meta['model']['on_disk_gb']} GB on disk)")

# 2. tier
if meta["status"]["tier"] in ("blocked", "not-on-disk"):
    bad(f"tier={meta['status']['tier']} — {meta['status']['blocked_reason'] or 'see recipe'}")
else: good(f"tier={meta['status']['tier']}")

# 3. container name
name = skip["container_name_exists"]
try:
    st = subprocess.run(["docker","inspect","-f","{{.State.Status}}",name],capture_output=True,text=True)
    if st.returncode == 0: bad(f"container '{name}' already {st.stdout.strip()} — stop it first")
    else: good(f"container '{name}' absent")
except FileNotFoundError: good("docker not queryable (skipped container check)")

# 4. port
port = skip["port_in_use"]
s = socket.socket()
try:
    s.bind(("0.0.0.0", port)); good(f"port {port} free")
except OSError: bad(f"port {port} in use")
finally: s.close()

# 5. GPUs (free VRAM per GPU >= min_gpu_free_gb_per_gpu)
need = req["gpus_free"]; minfree = req["min_gpu_free_gb_per_gpu"]
try:
    out = subprocess.run(["nvidia-smi","--query-gpu=index,memory.used,memory.total",
                          "--format=csv,noheader,nounits"], capture_output=True,text=True).stdout
    free_gpus = []
    for l in out.strip().splitlines():
        i,u,t = (x.strip() for x in l.split(","))
        free_gb = (int(t) - int(u))/1024
        if free_gb >= minfree: free_gpus.append(i)
    if len(free_gpus) < need: bad(f"only {len(free_gpus)} GPU(s) with >= {minfree} GB free (need {need})")
    else: good(f"{len(free_gpus)} GPU(s) with >= {minfree} GB free (need {need})")
except Exception as e: bad(f"GPU check failed: {e}")

# 6. host RAM
ram_need = req["min_host_ram_avail_gb"]
with open("/proc/meminfo") as f:
    for line in f:
        if line.startswith("MemAvailable"):
            avail = int(line.split()[1])/1024/1024  # GiB
            break
if avail < ram_need: bad(f"host RAM avail {avail:.0f} GiB < needed {ram_need} GB")
else: good(f"host RAM avail {avail:.0f} GiB >= {ram_need} GB")

verdict = "RUN" if ok else "SKIP"
print(f"\n== {verdict}: {meta['model']['repo']}"
      + (f" [{meta['model']['variant']}]" if meta["model"]["variant"] else "")
      + f" ({meta['serve']['runtime']}, tier={meta['status']['tier']}) ==")
for r in reasons: print("  " + r)
if ok: print(f"  -> {meta['serve']['run_command']}  (dir: {dirpath})")
sys.exit(0 if ok else 1)
PYEOF
}

# ─────────────────────────── entry ───────────────────────────
case "${1:---help}" in
  --from-launcher)
    FORCE=0; target=""
    for a in "${@:2}"; do
      if [ "$a" = "--force" ]; then FORCE=1; else target="$a"; fi
    done
    [ -n "$target" ] || die "usage: $0 --from-launcher <recipe/serve-X.sh> [--force]"
    push_one "$REPO_DIR/recipe/$(basename "$target")" ;;
  --all)
    pushed=0; skipped=0
    for f in "$REPO_DIR"/recipe/serve-*.sh; do
      base=$(basename "$f")
      if facts_for "$base" 2>/dev/null && [ "${SKIP_ALL:-0}" != 1 ]; then
        if [ -d "$DIR" ]; then push_one "$f"; pushed=$((pushed+1))
        else log "skip $base — model dir absent: $DIR"; skipped=$((skipped+1)); fi
      elif [ "${SKIP_ALL:-0}" = 1 ]; then log "skip $base — marked SKIP_ALL (dir owned by another recipe)"; skipped=$((skipped+1))
      else log "skip $base — no facts-table entry"; fi
    done
    log "done: $pushed pushed, $skipped skipped" ;;
  --plan)
    [ -n "${2:-}" ] || die "usage: $0 --plan <model-dir-with-pensive.metadata>"
    plan "$2" ;;
  --help|*)
    cat <<EOF
usage: $0 --from-launcher <recipe/serve-X.sh> | --all | --plan <model-dir>

  --from-launcher   regenerate run.sh + pensive.metadata in that recipe's model dir (idempotent)
  --all             push every launcher that has a facts-table entry AND an existing model dir
  --plan            read a dir's pensive.metadata, compare vs live state, print RUN or SKIP + reasons

Facts table lives in this script (hand-written half); launcher env defaults are parsed at push time
(machine half). Keep in sync with recipe/MODEL-CATALOG.md. AGENTS.md §6 Stage 5 / §7 --push verb.
EOF
  ;;
esac
