# DeepSeek-V4.1-Flash on "pensive" — recipe

Date: 2026-10-12 (intake); updated 2026-10-18. Status: **both paths closed.** FP8 closed as a dead
end (R-044): structural footprint ~589 GiB + ~78 GiB overhead > 751 GiB RAM, no tuning knob fits.
NVFP4 closed 2026-10-18 (R-045→R-048): Stage 2 real serve + instrumented py-spy probes show model
*construction* ramping host memory ≥672 GiB with **no plateau** (UVA offloader pinning during
`make_layers`, ~2 GiB/s; ~243 GiB pinned unattributed) — **NVFP4 TP2 cannot complete construction
in 751 GiB**. Downloads complete (FP8 484 GB, NVFP4 429 GB); launchers and evidence retained.
Reopen only with more RAM, a KTransformers-style CPU-expert path, or an upstream fix to
construction-time pinning.
Launcher (NVFP4, active): `recipe/serve-deepseek-v41-flash-nvfp4.sh` (port 8095) — `--check` → `--dummy` → `--serve` → `--wait`/`--status`.
The FP8 launcher `recipe/serve-deepseek-v41-flash.sh` (port 8094) is retained for reference; its path is closed (R-044).
Image: `vllm/vllm-openai:v0.31.0-cu129-tcfix` (derived 2026-10-13 from the official `v0.31.0-cu129`; `recipe/build-v41flash-image.sh` — P12-clean, see below).

## 0. Where this stands (read before running anything)

- **2026-10-18 (R-045/R-046): the host-OOMs were the DUMMY TOOL, not the model.** Recovered
  unrecorded A6 (10-17, 120 GiB/wkr) from its still-inspectable container + boot klog: OOM at
  674.8 GB shmem with ARC absent — then A7 (cold RAM, 5 s sampler) measured the mechanism live:
  `dummy_loader.py` materializes every layer through the reload/meta path and **frees nothing** —
  shmem ramps ~2 GiB/s (~120 GiB/min) [corrected R-048] to 671.8 GiB (per-rank model ×2 + Engram), MemAvail 778→58 GB, and under
  that pressure the container wedges as a zombie `docker rm -f` can't kill. The real-weights
  loader (`default_loader.py`) has no such path. Also corrected: **Engram pins fp8-sized
  188.8 GiB at runtime** (mxfp4 is disk-only in v0.31.0 — §2a fixed); `--cpu-offload-gb` is an
  on-demand UVA cap, not a pre-allocated pool (120 vs 200 GiB/wkr dummy runs died identically).
  **Stage 1 is satisfied without a passing dummy:** every structural gate (PYNCCL init,
  `fp8_ds_mla` KV, `FLASHINFER_CUTLASS` NvFp4 MoE on sm_120, Engram pin, DSpark registered) was
  proven in A2–A7 before the dummy's memory path exhausted the host. **No further dummy runs.**
  Launcher fixes 2026-10-18: `--init` (zombie class, R-029 precedent); shard gate fixed (counted
  index *tensor entries* 188,245 instead of distinct *files* 48 — caught at the gate on the first
  `--serve` attempt); `glm53-nvfp4-serve` added to PEERS. **Stage 2 real serve launched
  2026-10-18 ~22:55** (conservative flags; sampler `/var/tmp/v41-s2-memsample.log`; klog capture
  + EDAC watch armed; power caps 300 W — 250 W still needs root). **Outcome (R-047/R-048): OOM at
  the same ~672 GiB as the dummy — the ramp is the real-load path too (`sharded_rdt_engine.py`
  materializes layers); instrumented probes found no plateau. Verdict: NVFP4 TP2 cannot complete
  construction in 751 GiB. Path closed.**

- **2026-10-16→17 (R-044 + NVFP4 pivot):** FP8 closed — A4 (16:41) and A5 (17:01) both
  host-OOM'd on clean RAM, no download: measured structural footprint ≈ 589 GiB
  (400 GB offload pool 2×200 GiB + 188.8 GiB Engram pinned) + ~78 GiB overhead ≈ 667 GiB peak
  vs 751 GiB RAM. `CPU_OFFLOAD_GB` floor ≈ 179/wkr ⇒ no knob fits FP8. 0 CECC/0 UECC this boot —
  not hardware. **Pivot to NVFP4** (`nvidia/DeepSeek-V4.1-Flash-NVFP4`, NVIDIA ModelOpt, P12):
  download complete 48/48 (429 GB = 399.5 GiB, index-verified), mxfp4 Engram halves the pinned
  host cost (≈97 vs 188.8 GiB). New launcher `serve-deepseek-v41-flash-nvfp4.sh` (port 8095,
  offload auto 120/wkr @ TP2); **Stage 0 PASS 2026-10-17 00:55** (`MODELCONFIG_OK | arch:
  DeepseekV41ForCausalLM | quant: fp8` — NVFP4 experts ride the `moe_quant_algo: NVFP4` group).
  GPUs free (qwen38-fp8-seqs2-serve exited 5 d ago; exclusivity gate in both launchers).
  **Next: Stage 1 `--dummy`** (no download running — R-044 RAM rule; EDAC watch + klog capture
  armed). Host-side margin ≈ 350 GiB vs the FP8 build's measured 84 GiB-overrun.
- **2026-10-13→16 (R-043):** the stock `v0.31.0-cu129` image **cannot serve any multimodal model** —
  it ships a cu13-built `torchcodec` wheel whose `libtorchcodec_image.so` needs versioned
  `libcudart.so.13`/`libnvrtc.so.13` symbols, `import torchcodec` raises `OSError`, and vLLM's
  import guards only catch `(ImportError, RuntimeError)`, so the error propagates and kills the
  launch at startup (Stage-1 A1 crash). Image decode is PIL (unaffected); torchcodec only serves
  audio/video. Fix: derived image **`v0.31.0-cu129-tcfix`** (`FROM` the official tag + a 3-line
  `sed` widening the import guards to include `OSError`) — official base, no third-party code (P12).
  Rebuild with `bash recipe/build-v41flash-image.sh` (build gate PASS; `AudioDecoder=None`
  placeholder, post-build import readback OK). Launcher now defaults to it; `--check` additionally
  asserts the multimodal import path and `ModelConfig` (v0.31.0 exposes `.architecture`, not
  `.model_arch` — that bug only surfaced once `model.safetensors.index.json` was on disk).
  **Stage 1:** A2 (10-14) OOM-killed and A3 (10-15) hung 36 h, both caused by running the 400 GB
  pinned-offload dummy **concurrently with the active 277 GB download** (400 GB pinned + 94 GiB
  Engram pinned + ~200+ GB page cache > 751 GiB host). Before dying, A2/A3 proved the sm_120
  backend-select path: `fp8_ds_mla` KV cache, `DEEPGEMM_MXFP4` MoE, FP8 indexer cache,
  `UVAOffloader`, Engram 47.21 GiB/rank pinned host, quant auto-resolved `deepseek_v4_fp8`,
  `tokenizer_mode=deepseek_v41`. **Rule: pause the download before any pinned-memory stage.** A5
  (10-16, clean RAM, no download) OOM'd 17:10 — closed by R-044, see top bullet). Host rebooted 10-16 16:09 (driver re-matched
  595.99.02; power caps back to 300 W — 250 W cap still needs root).
- **2026-10-12 (this session):** intake opened. Model card + live `config.json` captured;

- **2026-10-12 (this session):** intake opened. Model card + live `config.json` captured;
  `vllm/vllm-openai:v0.31.0-cu129` pulled and P7-checked: `DeepseekV41ForCausalLM` **and**
  `DSparkV41DraftModel` are registered, spec method is **`dspark`** (`"mtp"` is explicitly
  rejected for `deepseek_v41` — the draft stages ship inside the target checkpoint under
  `mtp.*`; `num_speculative_tokens` defaults to `n_predict=3`). `--cpu-offload-gb`,
  `--disable-custom-all-reduce`, `--max-parallel-loading-workers` all present in the v0.31.0 CLI.
  **The old patched image (`vllm/vllm-openai:qwen38-flash-next-patched`, 0.1.dev20073) has zero
  DeepSeek classes — never point `IMAGE=` at it.**
- **Download: BLOCKED on egress.** The official repo (510.3 GB, 48 shards, Xet-stored) cannot
  complete: `cas-server.xethub.hf.co` and `cas-bridge.xethub.hf.co` (Xet byte hosts) and
  `cdn-lfs.huggingface.co` (legacy LFS) are all unreachable from this box (curl → 000), while
  `huggingface.co` (API + small git files) works. 34/89 files (all small: config, templates,
  docs, `inference/` reference) are on disk; **0/48 weight shards**. Egress on this box is a
  selective allowlist (Tailscale tailnet, DNS 100.100.100.100) and has been flaky session to
  session (github.com was blocked earlier, recovered for other hosts) — a bounded retry loop
  (12 × ~10 min) runs in the background: `/var/tmp/hf-v41flash-retry.log`. Options: unblock
  `*.xethub.hf.co` + `cdn-lfs.huggingface.co` on the egress side (user), point the downloader at
  an HF mirror via `HF_ENDPOINT` (P12: transport-only, hash verification still applies), or
  stage the weights from another machine on the tailnet.
- **Container DNS is broken (host-wide, new):** after the 10-06 reinstall, Docker's built-in DNS
  falls back to 8.8.8.8 (unreachable from this network) because the host stub resolver
  (127.0.0.53) isn't forwardable. **Any container that needs egress must run `--network host`**
  (that's how the downloader runs). Serve containers need no outbound net (weights are local)
  and are unaffected. Permanent fix: `/etc/docker/daemon.json` `{"dns": ["100.100.100.100"]}` +
  daemon restart (user/root — and a daemon restart bounces every running container, so book it).
- **GPU window:** both GPUs are held by `qwen38-fp8-seqs2-serve` (port 8092, active external
  clients). Stages 1+ need it stopped — user decision.

## 1. Model facts (live `config.json` + model card, fetched 2026-10-12)

| Fact | Value |
|---|---|
| Repo / license | `deepseek-ai/DeepSeek-V4.1-Flash`, MIT, released 2026-09-10 |
| Arch | `DeepseekV41ForCausalLM` (`model_type: deepseek_v41`), **multimodal** (image-text-to-text: DeepSeek-ViT 32L h=1024 + 2-layer MLP projector) |
| Params | **763 B total = 552 B backbone + 196 B Engram** (2 × 384 M-entry × 256-dim lookup tables, layers 1 & 14, token-based sparse access) |
| Checkpoint | hybrid: 204 B params FP8 (block 32×32, ue8m0 scales) + **557 B params FP4 packed in I8 tensors** (`expert_dtype: fp4`) + ~2 B BF16 → **510.3 GB on disk, 48 shards** (HF `usedStorage`, API-measured) |
| Layout | **CED**: 40 layers = 20 causal-encoder + 20 decoder; the decoder's global KV is projected from the final encoder hidden state. Active params: **8 B prefill / 16 B decode** |
| Attention | **CSA2** sparse attention: per-layer static Full/Reindex/Reuse modes + Hierarchical Sparse Indexer; `num_key_value_heads=1`, `head_dim=512`, `q_lora_rank=1280`, `o_lora_rank=1024` (o_groups 8), sliding_window 128, SWA Bounded Replay |
| KV cache | **FP4 main KV** (E2M1, E4M3 scale per 16 ch) → **890 B/token** global footprint (~¼ of V4-Flash; ~437× less than V1 per card) |
| MoE | 384 routed + 1 shared expert/layer, **6 routed active per token**, `moe_intermediate_size=2304`, hidden 5120 |
| Spec decode | **DSpark** (semi-autoregressive draft, confidence-scheduled verification): 3 nextn layers under `mtp.*`, markov_rank 256, 128 routed experts / 3 active. vLLM: method `"dspark"` (draft synthesized from the target config; weights in-checkpoint) |
| Other | Single-Pass mHC (Mega-mHC kernel); 1 M native ctx (`max_position_embeddings=1048576`), YaRN base 65536 ×16 |
| Sampling (card) | `temperature=1.0, top_p=0.95`; continuously controllable reasoning effort 1–100 |
| Chat template | `chat_template.jinja` ships in the repo (vLLM picks it up) |
| Benchmarks (card, instruct @ effort 100) | HumanEval 79.4 · BigCodeBench 60.6 · MMLU-Pro 74.1 · GSM8K 93.0 · DocVQA 95.6 — V4-Pro (1.6 T/49 B) territory at 552 B/16 B active |

## 2. Fit math on this box (2 × 72 GB sm_120, live `free -h` 751 GiB / single NUMA node 0 / 112 CPUs)

### 2a. NVFP4 build (active — `nvidia/DeepSeek-V4.1-Flash-NVFP4`)

- Weights on disk: **429.0 GB = 399.5 GiB** (`du -sb` 429,008,993,076; 48/48 shards, index matches).
- Quant: `quant_method: fp8` (dense) + `moe_quant_algo: NVFP4` (experts, group_size 16) +
  `engram_embed_quant: mxfp4` (block 32, ue8m0 scales). Producer: `modelopt/dsv4-nvfp4-experts`.
- Usable VRAM @ `--gpu-memory-utilization 0.92`: 2 × 72 × 0.92 − ~4 GB (ctx+act+KV) ≈ **124 GB**
  total for weights ≈ 62 GB/rank.
- Offload floor: (399.5 GiB on-disk − 97 GiB Engram − ~115 GiB VRAM weights) ≈ **187 GiB total ≈ 94/wkr**.
  Launcher budget: **120/wkr** (26 GiB headroom over the floor; explicit `CPU_OFFLOAD_GB=` wins).
- Engram host-pinned **separately** from `--cpu-offload-gb` (measured in FP8 A2–A5 **and NVFP4 A6**;
  code: `vllm/models/deepseek_v41/common/engram.py`, `cpu_offload=True` default, DP=1 → per-rank
  pinned, TP-sharded rows). **CORRECTED 2026-10-18 (A6/R-045): the runtime materializes the tables
  as fp8 + ue8m0 (264 B/row → 47.21 GiB/rank/table = 188.8 GiB total at TP2) even when the
  checkpoint is mxfp4 — `engram_embed_quant: mxfp4` is disk-only in v0.31.0.** The earlier
  "~97 GiB Engram" line was wrong; budget 188.8 GiB.
- Host peak: A6 measured **674.8 GB shmem at its OOM kill** (120 GiB/wkr config) — not explained by
  pool+Engram (≈460 GB). Working hypothesis (R-045): the reload/layerwise dummy-load path stages
  ~full per-rank weights in pinned host memory → a **loading transient**, not the steady-state
  footprint. Steady-state estimate: offload 240 GB + Engram 188.8 GiB + overhead ≈ **~510 GiB** vs
  **751 GiB** RAM. A7 (2026-10-18, cold RAM + 5 s memory sampler) measures the actual curve.
- MoE H2D stream (P-B): unchanged from FP8 — experts still 4-bit on disk → ~124 MB/tok aggregate,
  ~62 MB/rank at TP2. Not the bottleneck at ~10 GB/s pinned H2D.

### 2b. FP8 build (closed — R-044; kept for measured numbers)

- Weights on disk: **510.3 GB** (484 GB measured `du -sh`).
- Usable VRAM @ `--gpu-memory-utilization 0.92`: 2 × 72 × 0.92 − ~4 GB (ctx+act) ≈ **128 GB** total.
- TP2 → ~255 GB/rank of weights ⇒ `CPU_OFFLOAD_GB ≈ 200`/worker (launcher auto-resolved TP2→200).
  Host demand 2 × 200 = 400 GB + 188.8 GiB Engram + ~78 GiB overhead ≈ **667 GiB peak > 751 GiB → OOM.**
  Floor ≈ 179/wkr; no knob makes it fit.
- **MoE H2D stream (the P-B number):** 7 active experts (6 routed + 1 shared) × 3 × 2304 × 5120
  ≈ 248 M params/token × 0.5 B (FP4) ≈ **124 MB/token aggregate ≈ 62 MB/rank at TP2** → at the
  measured ~10 GB/s pinned H2D that's a ~160 tok/s ceiling — **not the bottleneck.** (Card: 16 B
  active decode.)
- **KV:** 890 B/token if the runtime uses the FP4 main-KV path [upstream] → even 1 M ctx ≈ 0.93 GB
  per sequence. **Open question:** whether vLLM v0.31.0 runs CSA2/FP4-KV natively for this arch or
  falls back to uncompressed bf16 KV (2 × 40 × 1 × 512 × 2 B ≈ 80 KB/token → 131 k ctx ≈ 10.5 GB,
  which would eat the arena). The Stage-2 log prints the KV dtype/arena — **read it back (P4) before
  raising `MAX_MODEL_LEN`**. Default start: 65536.
- Expected steady-state decode [inferred, P10]: comm-bound like the Qwen3.8 FP8 sibling (P-J:
  ~20–25 ms/token floor from host-bounce TP2 all-reduce over the silent-discard-P2P board, R-038)
  → **~20–45 tok/s at c=1 with DSpark enabled — measure, don't trust this line.** Prefill should be
  healthy (only 8 B active). Engram lookups are token-sparse → negligible per-token cost [inferred].
- Cold load [estimated]: 510 GB from ZFS at ~175–500 MB/s (trunk scrub was running 10-11/12) →
  **~20–50 min**; `--max-parallel-loading-workers 1` as always on this box.

## 3. Blockers & non-negotiable gates

1. **Weights download — DONE (NVFP4, 2026-10-17).** `nvidia/DeepSeek-V4.1-Flash-NVFP4` landed
   48/48 shards (429 GB = 399.5 GiB), index-verified. No active download.
2. **GPU window — FREE (2026-10-17).** `qwen38-fp8-seqs2-serve` exited 5 d ago; both GPUs idle.
   The exclusivity gate still runs in the launcher; stop any running peer before Stage 1.
3. **Stage 0 (PASSED 2026-10-17, NVFP4):** v0.31.0 registers `DeepseekV41ForCausalLM` +
   `DSparkV41DraftModel`; `MODELCONFIG_OK` on the NVFP4 config (quant auto-resolves to `fp8` with
   the NVFP4 expert group). Re-run via `--check` after any image change.
4. **Quant loader untested** — hybrid FP8-dense + FP4-expert (`expert_dtype: fp4`, block 32×32)
   is new; `expert_dtype` is recognized in v0.31.0's quant config utils, but the full load path is
   unexercised. Stage 1 (dummy) exercises the loader path; Stage 2 exercises real dequant. Watch
   for "unsupported quantization / shape mismatch" at model init.
5. **CSA2 backend on sm_120 untested** — v0.31.0 ships `vllm/v1/attention/backends/mla/` with
   `sparse_swa.py`, `indexer.py`, `compressor_utils.py` (CSA2-shaped), plus FlashInfer-MLA and
   Triton-MLA fallbacks; which one the selector picks on sm_120 only shows at Stage 1 backend-select.
6. **Engram placement — RESOLVED (R-044).** The 196 B Engram tables are pinned to host **separately**
   from `--cpu-offload-gb` (code: `vllm/models/deepseek_v41/nvidia/engram.py`, `cpu_offload=True`
   default; DP=1 → per-rank pinned, TP-sharded rows). The UVA offloader does NOT carry them (A5 log:
   UVA offloaded only 0.45 GiB of a 200 GB pool). mxfp4 → ≈97 GiB total. Any offload budget must
   EXCLUDE this ~97 GiB; it is a fixed extra term.
7. **Tool-call / reasoning parsers** — v0.31.0's parser names for `deepseek_v41` are unverified;
   stage 2 runs with no parser flags (text-only baseline). Before exposing tool calling, grep the
   image's parser registry for a deepseek v4/v41 entry (Stage 3).

## 4. Staged plan

```bash
# Stage 0 — CPU-only, no GPU, no weights needed beyond config.json (already on disk).
bash recipe/serve-deepseek-v41-flash-nvfp4.sh --check        # [PASS 2026-10-17 00:55]

# Stage 0.5 — weights present: 48 shards + index.json, du ≈ 429 GB (the launcher's
# check_model_present "all" enforces shard count vs the index; download is resumable/hash-verified).
# [DONE 2026-10-17: 48/48, index-verified]

# Stage 1 — dummy weights. NEEDS GPUs FREE (exclusivity gate in the launcher; all peers idle 10-17).
bash recipe/serve-deepseek-v41-flash-nvfp4.sh --dummy     # then: --wait / --logs
# Watch: backend-select line (which CSA2/sparse-MLA backend on sm_120), KV dtype + arena,
# offload sizing, Engram pin (~24 GiB/rank/table), CUDA-graph capture. ~2-5 min (no disk read).
# RAM rule (R-044): no concurrent download; ZFS ARC is reclaimable (~620 GiB current) and will
# yield to the pinned pool — but confirm MemAvailable before launch and watch it during.

# Stage 2 — real load, conservative: TP2, offload 120/wkr, ctx 65k, seqs 1, eager, no spec.
bash recipe/serve-deepseek-v41-flash-nvfp4.sh --serve     # then: --wait (WAIT_TIMEOUT=3600 default)
# Gate: HTTP 200 + coherent output (P6: warmup discarded — first requests carry lazy compilation).
# Read back (P4): "GPU KV cache size" line + effective KV dtype + offload applied + 0 OOM.

# Stage 3 increments (one per session, P2), in payoff order:
#   1. ENFORCE_EAGER=0            CUDA graphs (biggest historical lever; validate capture survives
#                                  on a load-fragile box first, per the Qwen-FP8 lesson)
#   2. SPEC_METHOD=dspark         built-in DSpark; starts at num_speculative_tokens=3 (its n_predict);
#                                  drop to 2 if capture/acceptance misbehaves
#   3. MAX_MODEL_LEN 65536→131072→262144 (only after reading the KV-dtype line from Stage 2)
#   4. MAX_NUM_SEQS 2
#   5. CPU_OFFLOAD_GB 120→105→94 trim (floor ≈94/wkr; each GB back in VRAM = KV headroom + faster expert fetch)
#   6. Interconnect levers (A4.4 iommu=pt, A4.6/A7 re-baseline) only after 1-5 are in
```

## 5. Launcher reference

| Env | Default | Notes |
|---|---|---|
| `MODEL` | `/trunk/ai/huggingface/models/nvidia/DeepSeek-V4.1-Flash-NVFP4` | |
| `IMAGE` | `vllm/vllm-openai:v0.31.0-cu129-tcfix` | derived 2026-10-13 (torchcodec guard, P12-clean) |
| `NAME` / `PORT` | `deepseek-v41-flash-nvfp4-serve` / `8095` | next free block after 8090–8094 |
| `SERVED_MODEL` | `nvidia/DeepSeek-V4.1-Flash-NVFP4` | |
| `TP` / `PP` | `2` / `1` | TP*PP must be 2; PP untested for this arch |
| `CPU_OFFLOAD_GB` | auto: **120 @ TP2, 260 @ TP1** | per-worker `--cpu-offload-gb` (GiB); floor ≈94/wkr @ TP2 (see §2a); explicit value wins; Engram ~97 GiB is NOT part of this pool |
| `MAX_MODEL_LEN` | `65536` | raise per Stage-3 lever 3 after KV-dtype readback |
| `MAX_NUM_SEQS` | `1` | |
| `GPU_MEM_UTIL` | `0.92` | |
| `ENFORCE_EAGER` | `1` (stage 2) | `0` = stage-3 lever 1 |
| `SPEC_METHOD` / `SPEC_TOKENS` | `""` / `3` | set `SPEC_METHOD=dspark` for stage-3 lever 2; `mtp` is rejected for this model |
| `LOAD_FORMAT` | `auto` | `--dummy` forces `dummy` |
| `GPU_POWER_CAP` | `250` | needs root; read-back + warn (P4) |
| `NCCL_CUMEM_HOST_ENABLE` | `auto` | probes GPU-local NUMA memory per launch (P3) |
| `BIND_HOST` / `API_KEY` | `""` / `""` | house conventions (tailscale0 / localhost bind, Bearer auth) |

Fixed flags (box quirks, P3): `NCCL_P2P_DISABLE=1` (P2P writes silently discarded, R-038),
`--disable-custom-all-reduce` (sm_120), `--max-parallel-loading-workers 1`, spawn multiproc,
`SYS_PTRACE` caps. No PLE/Qwen-specific env (this model has no PLE table). `restart: no` always (P8).

## 6. Verdict

**Worth running — the NVFP4 build is the servable path on this box.** 763 B total / 16 B active,
1 M native context, ~890 B/token KV footprint (KV is not the constraint; weights are),
vendor-published ModelOpt NVFP4 quant (P12), official vLLM v0.31.0 support including the native
DSpark speculative head. Host footprint ≈ 400 GiB vs 751 GiB RAM → fits with ~350 GiB headroom;
the FP8 build did **not** fit (667 GiB measured peak, A4/A5, R-044). Realistic expectation:
comm-bound decode ~20–45 tok/s single stream [inferred] — comparable to the Qwen3.8 FP8 workhorse;
the win is *capability per token*, not speed. NVFP4 experts should also beat the FP8 grouped-MoE
kernel path (batch-1 FP8 was ~3.4× slower here — NVFP4 improvement [inferred], measure).

Remaining in order: (1) Stage 1 `--dummy` (GPUs free as of 2026-10-17), (2) Stage 2 conservative
real load, (3) bench + Stage-3 increments. Everything else (image, arch support, download,
launcher, fit math) is done.
