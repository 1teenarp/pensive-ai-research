# pensive-ai-research

**Running frontier-class LLMs on one workstation — the research, the recipes, and the tooling that
makes it repeatable.**

"pensive" is a single-socket AMD EPYC workstation with two NVIDIA Blackwell RTX PRO 5000 72 GB cards
and ~1.0 TiB of RAM (8×128 GB; full config restored after DIMM RMA 2026-12-03). This repo is the working record of everything it took to get **125B- and
320B-parameter models actually serving on it** — what fits, what it costs, which flags matter, which
blockers were real, and how to do it again for the next model.

> Mostly co-developed with a **locally-hosted LLM driven through opencode**, with the assistant
> authoring most of the scripts and documentation here interactively. The repo is written to be read
> by agents as much as by people — [`AGENTS.md`](AGENTS.md) is the operating manual.

---

## What this repo actually is

Three things, in order of what's most reusable to someone else:

1. **A method.** A tested way to take an arbitrary model from "a folder of safetensors" to "a served
   endpoint with measured throughput" on hardware it doesn't obviously fit on — staged, gated, and
   documented so a failed attempt still teaches you something. → [`AGENTS.md`](AGENTS.md)
2. **Proven recipes with real numbers.** Not "should work" — measured tok/s, measured VRAM residency,
   measured acceptance rates, and the full list of what was tried and rejected.
   → [`recipe/`](recipe/)
3. **Research findings and forensics.** The offload bandwidth law, the cross-NUMA NCCL story, the
   FP8-vs-NVFP4 kernel gap, and a nine-instance hardware failure investigation that ended in a
   root cause. → the research docs below

It is *not* primarily a hardware-fault repo. This machine had a genuine memory fault and the
forensics tooling here is unusually good because of it — but most run failures on this box turned out
to be **software or capacity**, and that is where most of the work went.

---

## The machine

| Component | Spec |
|---|---|
| **GPU** | 2× NVIDIA RTX PRO 5000 72 GB Blackwell (`sm_120`) — ~147 GB VRAM, **~128–135 GB usable** for a single serving process. Native FP8 **and NVFP4**. |
| **Interconnect** | **No NVLink**; the two cards sit on different root complexes / NUMA nodes (`SYS` in `topo -m`). This single fact shapes almost every recipe here. |
| **CPU** | AMD EPYC 7663 — 56c/112t, 1 socket, **NPS4 (4 NUMA nodes)** |
| **RAM** | 1.0 TiB (8× 128 GB DDR4-3200 RDIMM) — **full config live again** (RMA replacements + new board installed; re-verify with `free -h`) |
| **Host→GPU** | **~27.5–28.0 GB/s pinned H2D** (Gen4 x16 under load; R-103/R-114; older ~10 GB/s figure superseded) — the ceiling on every offloaded model |
| **Storage** | `/trunk/ai` ZFS 17 T (~175 MB/s, model library) · `/buffer` NVMe 1 T (images, telemetry) · root NVMe 512 G |
| **Software** | Docker + vLLM (incl. a patched image) + SGLang + llama.cpp, NVIDIA Container Toolkit |

Full detail, with a "currently broken" banner at the top: [`SYSTEM-SPEC.md`](SYSTEM-SPEC.md).

---

## What runs today — measured

| Model | Format / size | Config | Measured | Recipe |
|---|---|---|---|---|
| **DeepSeek-V4.1-Flash-1214** | FP8 dense + FP4-expert MoE, 763B/16B, 510 GB | TP2, boundary cap **90.735** (27 full host layers 0–26 offloaded = 90.77 GiB/wkr; loading 50.50 GiB) + experts-only offload, **3 GiB** KV arena (2.33× @512K), full **524,288 ctx**, seqs 12, graphs, parsers, **P2/P2.7b staging + LFU cache K=16 (3.78 GiB/rank)** | **18.61 tok/s single (ITL 49.45 ms), 31.79 tok/s @ c=12 (ITL 368.7 ms); +25.0 % / +18.5 % over P2.7 K=4; margin 9.40 launch / 7.00 post-deep — serving `:8094`** | `DEEPSEEK-V41-FLASH-RECIPE.md` |
| **Qwen3.8-Flash-Next-FP8** | FP8 MoE, 125B/6B, 173 GB | TP2, 8 GB/wkr weight offload, **native 262,144 ctx**, CUDA graphs + MTP spec decode (4) | **~20–24 tok/s** steady state (vs ~11.5 graphs-only, ~8 eager); 54.5 GiB/rank resident | Recipe C |
| **Qwen3.8-Flash-Next-NVFP4** | NVFP4 MoE, 125B/6B, 124 GB | TP2, native 262,144 ctx, CUDA graphs, PLE offloaded to RAM, P2P on | **72–74 tok/s** re-proven 2026-11-14 on the new board (R-055/R-056; Sept band was 39–55) | Recipe A |
| **Qwen3.8-27B-FP8** | FP8 dense, 27B, 29 GB | single GPU, native 262,144 ctx, in-checkpoint MTP | **22.6–24 tok/s** eager, MTP ~2.8× — proven 2026-11-15 (R-057/R-058) | Recipe B |
| **Qwen3.8-27B-NVFP4** | NVFP4 dense, 22 GB | single GPU | comfortable; the fast/lean tier (worked in past) | — |
| **GLM-5.3-Flash (KTransformers)** | FP8 MoE, 320B/18B, 305 GB | GPU0 attention + CPU experts, full 501k ctx | **~5.81 tok/s** bs=1 (2.4× the vLLM path) — serving since 2026-10-01 (R-031) | GLM KT recipe |
| **GLM-5.3-Flash-NVFP4** | NVFP4 MoE, 320B/18B, 190.5 GiB | TP2 + 32 GB/wkr offload, NoPE image, eager | **~2.4–2.5 tok/s** (comm-bound) — proven 2026-09-24 (R-020) | GLM NVFP4 recipe |
| **Qwen3.5-397B-A17B-NVFP4** | NVFP4 MoE, 223 GB | TP1 + 200 GB host-RAM weight offload | **~1.0 tok/s** — and we can tell you exactly why (see below) | offload research |

Recipes A/B/C with the complete flag sets, the rejected alternatives, and the bottleneck forensics:
[`recipe/MODEL-CATALOG.md`](recipe/MODEL-CATALOG.md).

**Latest promoted (2026-12-21):** **DeepSeek-V4.1-Flash-1214** — **18.61 tok/s single (ITL 49.45 ms),
31.79 tok/s aggregate @ c=12 (ITL 368.7 ms), margin 9.40 launch / 7.00 post-deep** on the canonical
`:8094` server (P2.7b funded cache geometry: boundary cap 90.735 → 27 full host layers 0–26 =
90.77 GiB/wkr, loading 50.50 GiB + K=16 LFU expert cache 3.78 GiB/rank + 3 GiB arena; R-142/R-143,
R-144 confirmatory, validated R-145: KV 1,222,746 = 2.33× @512K, accuracy bit-exact; +25.0 %
single / +18.5 % c12 over P2.7 K=4 14.76/26.81; funding control −2.7 % included). P2/P2.7b
overlay stays on; rollback to P2.7 K=4 `P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374`, or P2.8b
`P2_CACHE_SLOTS=0` + 4 GiB arena + p2 overlay, or `P2_EXPERT_STAGING=0`. Fresh profile (R-140/
R-141) closed P2.6 overlap as dependency-bound (≤~2–3 %) and P3/P4 ≤2.5 %; next candidate K=32
(needs another funding layer). → `RESUME-NOTE.md`, [`recipe/DEEPSEEK-V41-FLASH-RECIPE.md`](recipe/DEEPSEEK-V41-FLASH-RECIPE.md)

**Still closed:** `nvidia/DeepSeek-V4.1-Flash-NVFP4` (429 GB) — model *construction* ramps host
memory ≥672 GiB with no plateau; untested since the 1.0 TiB restore (R-045→R-048; reopen candidate).
The FP8 `-1214` sibling that had closed earlier (R-044) is now **reopened, proven, optimized,
long-context-proven, and P2-promoted** on this box. → [`recipe/DEEPSEEK-V41-FLASH-RECIPE.md`](recipe/DEEPSEEK-V41-FLASH-RECIPE.md)

---

## How work is done here — the staged ladder

Every model goes up the same ladder. Each rung is cheap relative to the next and falsifies a
different class of assumption, so a failure tells you *which* assumption was wrong.

| Stage | Command | Cost | Proves |
|---|---|---|---|
| **0 · check** | `--check` | seconds, **CPU-only** | architecture registered in the runtime, library versions satisfied, quant loader present |
| **1 · dummy** | `--dummy` | minutes, **no weight read** | distributed init on this topology, backend selection, offload sizing, CUDA-graph capture |
| **2 · serve** | `--serve` | 10–60 min, first real risk | weights load, KV fits, HTTP 200, coherent output |
| **3 · increments** | env overrides | one lever per session | context → spec decode → concurrency → KV dtype → graphs → EP |

Plus the rules that made the difference: **one variable per attempt** · **never hand-copy a launch
command** (several flags are derived from live NUMA topology at launch) · **liveness ≠ working**
(check that the telemetry file is growing, read the power cap back) · **windowed evidence, never
lifetime counters** · **discard warmup before quoting throughput** · **write down the failures**.

The full method — reading a system from scratch, model intake and fit math, strategy selection, the
launcher contract, benchmarking, failure triage, and the documentation templates — is
[`AGENTS.md`](AGENTS.md).

---

## Quick start

```bash
# Bring up the current server (arms telemetry + watchers + power cap, then serves) — P2 default
bash recipe/serve-deepseek-v41-flash.sh --serve   # DeepSeek-V4.1-Flash-1214, port 8094
bash recipe/serve-deepseek-v41-flash.sh --status
bash recipe/serve-deepseek-v41-flash.sh --stop

# (historical example) single-GPU dense recipe, port 8096
bash recipe/serve-qwen38-27b-fp8.sh --serve
bash recipe/serve-qwen38-27b-fp8.sh --status

# Take a new model up the ladder (cheap stage first — --check needs no GPU at all)
bash recipe/serve-glm-53-flash-nvfp4.sh --check
bash recipe/serve-glm-53-flash-nvfp4.sh --dummy
bash recipe/serve-glm-53-flash-nvfp4.sh --serve

# Acquire a model (resumable, hash-verified, token auto-resolved)
python recipe/hf_bulk_download_v3.py nvidia/GLM-5.3-Flash-NVFP4

# Something died — classify before theorising
bash recipe/reset-reason-decoder.sh --history   # did the HOST reset, and why?
bash recipe/ecc-per-window.sh --boot -1         # fresh memory errors in that boot only
bash recipe/diag-dimm-fault.sh                  # full, RMA-ready DIMM report
```

Serving is **manual-only by design** (`restart: no`) — an auto-restarting heavy load on a
load-fragile box is a reboot loop. Same for the telemetry containers: armed per session, not on boot.

---

## Research findings worth knowing

The transferable results — the parts that would still be true on someone else's box.

### Interconnect and parallelism
- **Cross-NUMA, no-NVLink GPUs hang NCCL.** Default P2P/CUMEM channels complete
  `init_process_group` and then never finish `all_reduce`. Reproducible on **both vLLM and SGLang**.
  Interim fix was `NCCL_P2P_DISABLE=1`; the deeper root cause (peer writes silently discarded) was
  **fixed 2026-10-23 by `iommu=pt`** (R-049/R-050) — peer access restored both directions, NCCL
  selects `P2P/CUMEM` at 3.7× large-message busbw, and the disable-guard is retired (launchers
  default it to 0 with an `iommu=pt` preflight). → `PROJECT-TODOS.md` A2, `KNOWLEDGE.md` §1
- **TP is not free when the wire is slow.** With collectives bouncing through host RAM, one decode
  round is ~104 *blocking* all-reduces — the GPUs sit at 99 % "utilization" drawing 100 W of 300 W
  with 9 % memory throughput. That signature is **NCCL spin-wait, not work**, and it put a
  ~20–25 ms/token floor under everything. On such a box, one model per GPU at TP1 can beat TP2.
- **A memory-less GPU-local NUMA node segfaults NCCL** (`ncclCuMemHostEnable` → `cuMemCreate`)
  instead of degrading. The launchers probe for it every launch and set `NCCL_CUMEM_HOST_ENABLE=0`
  only when needed — a derived flag, not a hardcoded one.
- **Pipeline parallelism is a hard dead end** for models needing vLLM's PLE CPU offload: there's an
  explicit guard against `PP>1`. Not tunable.

### Offload economics
- **The bandwidth law.** For an offloaded MoE, decode speed is predicted by
  `active_weight_bytes_per_token ÷ host→GPU H2D bandwidth`, before compute enters the picture.
  ~9.5 GB/token ÷ ~10 GB/s ≈ **~1 tok/s** — and the 397B model measured exactly 1.0 tok/s. Halving
  the weight bytes (NVFP4 instead of FP8) roughly doubles it. Compute is *not* the constraint: the
  GPU showed 100 % SM with ~0 % HBM utilization — starved on weight delivery.
- **Unique-expert dedup + vectorized staging beats in-kernel UVA reads for sparse MoE decode.**
  On DeepSeek-V4.1-Flash TP2, DeepGEMM's in-kernel UVA reads ran at ~14–16 GB/s single-stream; a
  graph-safe Triton dedup followed by an int64 vectorized copy of only the unique active experts
  into a 0.63 GiB GPU staging buffer runs at **25.6 GB/s (91 % of bulk DMA)** and reuses the same
  DeepGEMM kernels. Result: **c=1 9.25→12.20 tok/s (+31.9 %), c=12 17.23→23.54 tok/s (+36.6 %)**,
  token IDs bit-identical / logprobs exact on broad prompts (R-122/R-124). Dedup first is essential:
  staging duplicated 72-slot routes lost −26 % at c=12 until unique rows were copied (637→~430 MB).
  → `KNOWLEDGE.md` pattern P-Q, `recipe/DEEPSEEK-V41-TP2-OPTIMIZATION-PLAN.md` §2.1
- **KV-cache offload does not extend one request's context.** `--kv-offloading-size` is for
  cross-request prefix reuse; **weight** offload is the lever that buys you context headroom.
- **Staging weights to NVMe is a cold-start optimization only** — it doesn't reduce the engine's
  tensor-RAM requirement. And ZFS ARC caches raw on-disk bytes, which is a separate allocation from
  the engine's deserialized tensors.
- **Budget against live NUMA, not nameplate RAM.** A nominally-fitting offload budget OOM'd the whole
  host because one worker's buffer had to land on remote nodes. → Instance 9
- Full theory and the empirical table: [`README-ramoffload-research.md`](README-ramoffload-research.md)

### Quantization and kernels
- **Format changes speed structurally, not just footprint.** The FP8 batch-1 grouped-MoE kernel path
  ran ~3.4× slower than NVFP4 at identical comm settings. CUDA graphs bought ~4× on NVFP4 but only
  ~1.4× on FP8 — which is itself evidence about where each one's bottleneck lives.
- **Prefer vendor-published quantized builds** (NVIDIA ModelOpt, RedHatAI, Unsloth): they ship
  `hf_quant_config.json`, published accuracy deltas, and a reference serve recipe.
- Runtime support is checkpoint-specific, not just arch-specific: GLM-5.2-NVFP4 failed **seven
  different ways** across vLLM and SGLang (no Blackwell sparse-MLA backend; a fused-MoE loader shape
  mismatch after successfully loading 656 GiB into host RAM), while GLM-5.3-Flash's newer runtime
  initialized `FLASHINFER_MLA_SPARSE_SM120` cleanly on the same hardware.

### Throughput levers, ranked by what they actually paid here
CUDA graphs (up to ~4×) → **MTP speculative decoding** (~2.5–3×, at 65–70 % per-token acceptance,
even on a comm-bound setup) → trading context for concurrency → FP8 KV → offload trim. Note
`num_speculative_tokens=5` **crashes** (`QSA ring capacity 12 must divide the attention block size
1616` — computed dynamically, no clean formula); 4 was the tested ceiling. Measure with the server's
own `/metrics` counters and throw away the first couple of requests — lazy compilation on the
spec-decode path makes them wildly unrepresentative.

### Host and kernel
- An apt upgrade can update the NVIDIA userspace libraries while leaving the **old kernel module
  loaded** — breaking `nvidia-smi` and every GPU container host-wide, with an error that looks
  model-specific but isn't. Always compare `/proc/driver/nvidia/version` against `modinfo nvidia`.
- `iommu=pt` was absent on this host and was the leading suspect for the historic P2P hangs —
  **taken 2026-10-23 (R-049/R-050)**: peer writes correct in both directions, NCCL selects
  `P2P/CUMEM`, large-message busbw 3.7–3.8×. Decode speed did not move (FP8 decode is
  kernel-bound, not comm-bound) — the fix bought correctness and large-transfer bandwidth, not
  small-message latency. → `recipe/MODEL-CATALOG.md`, bottleneck investigation

---

## The model library

~46 model repos (~14 TB) under `/trunk/ai/huggingface/models/`, each with a fit verdict against the
~128–135 GB usable-VRAM budget — from 4 GB TTS models up to a 1.8 TB MoE that will never run here.
The rough shape:

| Tier | Examples |
|---|---|
| **Comfortable, 1 GPU** | 27B dense at NVFP4/FP8, 35B/3B MoE, OCR/TTS/vision models |
| **2 GPUs, proven** | Qwen3.8-Flash-Next at NVFP4 and FP8 (125B/6B, 262k ctx), Qwen3-Coder-Next-FP8 |
| **2 GPUs, tight / offload** | DeepSeek-V4.1-Flash-1214 (510 GB, proven, P2.7b-promoted `:8094`), 122B MoE FP8, DeepSeek-V4-Flash NVFP4 (~150 GB) |
| **Offload tier** | 397B-A17B NVFP4 (~1 tok/s), GLM-5.3-Flash FP8 305 GB / NVFP4 190 GiB |
| **Out of reach** | Kimi-K3 (1.4 TB), Inkling (1.8 TB), DeepSeek-V4-Pro (786 GB), MiniMax-M3 (664 GB) |

Full table with sizes, types and per-model verdicts: [`recipe/MODEL-CATALOG.md`](recipe/MODEL-CATALOG.md).

---

## The hardware chapter

The box used to hard-reset under heavy memory load. That investigation ran across **nine documented
failure instances** and ended in a root cause: **two bad DIMMs** — the channel-G/MM4 suspect that
threw memtest86+ errors, and a second stick with physically damaged PCB pads that memtest alone would
never have caught. Both went out for RMA and are back; the board was replaced too, and the full
1.0 TiB / 8-DIMM config is live again (live probe 2026-12-03).

What makes it worth reading even if your hardware is fine:

- **Three distinct reset classes, decoded** — a data-fabric sync flood (`0x08000a00`, real memory
  fault) vs. a software `0xCF9` warm reset (`0x00080a00`) vs. an ACPI transition (`0x00200a00`).
  Conflating them costs days. → `recipe/reset-reason-decoder.sh`
- **Cumulative ECC counters lie for per-event attribution.** 96 % of one channel's lifetime errors
  came from a single unrelated burst. Per-boot windows are the only valid evidence.
  → `recipe/ecc-per-window.sh`
- **Why a fabric sync flood cannot be intercepted in software** — an accessible explanation of
  corrected vs. uncorrectable errors and why the reset is a fail-safe, not a malfunction.
  → [`why-databric-syncflood-not-interceptable.md`](why-databric-syncflood-not-interceptable.md)
- **A reusable fault-isolation runbook** and RMA-ready diagnostic output.
  → [`power-trip-diagnosis.md`](power-trip-diagnosis.md), `recipe/diag-dimm-fault.sh`

Evidence trail: [`power-trip-instances.md`](power-trip-instances.md) (Instances 1–9, including the
corrections where later evidence overturned an earlier conclusion) and [`evidence/`](evidence/).

---

## Tooling

| Tool | What it does |
|---|---|
| `recipe/serve-*.sh` | Staged launchers — the only supported way to start a server. Derive topology-dependent flags live, arm safety, refuse unsafe preconditions. |
| `recipe/hf_bulk_download_v3.py` | Resumable, hash-verified HF downloads; single-repo or CSV bulk; token resolved from env/file/cache without manual pasting. |
| `recipe/run-log.sh` | Snapshots an attempt into a pre-filled [`RUN-LOG.md`](RUN-LOG.md) entry — host state, exit code, launch args, capture liveness, failure signature — so recording a run costs one command. |
| `powertrip-capture.sh` + `run-powertrip-capture.sh` | Per-second crash-safe telemetry to `/buffer/powertrip/` (survives reboot): CPU Tctl + chiplets, RAPL watts, both GPUs, raw dmesg, EDAC table, DIMM map. |
| `recipe/edac-ce-watch.sh` | Corrected-ECC **pre-fault** alerting on per-interval deltas (not cumulative totals). |
| `recipe/ecc-per-window.sh` · `diag-dimm-fault.sh` · `reset-reason-decoder.sh` | Windowed ECC accounting, RMA-ready DIMM diagnostics, AMD reset-reason decoding. |
| `power-debug-collect.sh` | One-shot full system snapshot — the basis for rebuilding `SYSTEM-SPEC.md`. |

A Prometheus-style metrics stack (Grafana Alloy + node, DCGM and RAS exporters) also runs on the
host; it isn't documented in this repo yet.

---

## Repo map

| Path | What it is |
|---|---|
| [`AGENTS.md`](AGENTS.md) | **Operating manual** — read first. Method, staged ladder, launcher contract, triage, templates. |
| [`SYSTEM-SPEC.md`](SYSTEM-SPEC.md) | Hardware/software spec + live status banner of anything currently broken. |
| [`recipe/MODEL-CATALOG.md`](recipe/MODEL-CATALOG.md) | Every model on disk, fit verdicts, Recipes A/B/C with measured numbers and bottleneck forensics. |
| [`recipe/GLM-53-FLASH-RECIPE.md`](recipe/GLM-53-FLASH-RECIPE.md) · [`-NVFP4-`](recipe/GLM-53-FLASH-NVFP4-RECIPE.md) · [`-KT-`](recipe/GLM-53-FLASH-KT-RECIPE.md) | Staged per-model recipes for the GLM-5.3-Flash paths: FP8, NVFP4 (offload tier), and KTransformers CPU-experts (fastest). |
| [`recipe/DEEPSEEK-V41-FLASH-RECIPE.md`](recipe/DEEPSEEK-V41-FLASH-RECIPE.md) | DeepSeek-V4.1-Flash — intake, the October closures (R-044…R-048), then the **December reopen: PROVEN on nightly + optimized (R-084…R-098)** — 5.09 tok/s single, 11.6 tok/s 8-way aggregate; residency ladder (P-N), CUDA-13 gate, Strata/Basalt survey. |
| [`kvcache.md`](kvcache.md) | KV-cache research: quantization options and the A4.0 stepped campaign for Qwen3.8-Flash-Next (seqs=2 verdict). |
| [`README-ramoffload-research.md`](README-ramoffload-research.md) | Serving models larger than VRAM: theory, provider comparison, empirical results, bottleneck benchmark. |
| [`README-3gpu.md`](README-3gpu.md) | What a third GPU would unlock (~220 GB VRAM) — speculative capability assessment. |
| [`why-databric-syncflood-not-interceptable.md`](why-databric-syncflood-not-interceptable.md) | Educational deep-dive: CE vs. UE, fabric floods, why software can't catch it. |
| [`power-trip-diagnosis.md`](power-trip-diagnosis.md) · [`power-trip-instances.md`](power-trip-instances.md) | Root-cause analysis + fix runbook; the nine-instance failure catalog. |
| [`dmesg-report.md`](dmesg-report.md) | Kernel/dmesg error survey (MCE history, network link-flap). |
| [`powertrip-capture-readme.md`](powertrip-capture-readme.md) | What the telemetry logger captures and how. |
| [`KNOWLEDGE.md`](KNOWLEDGE.md) | **Decision-shaping facts** — this hardware, each runtime image, each model *family*, the generalized patterns, and the known non-issues. Read before designing a recipe. |
| [`RESEARCH-llm-inference-pipeline.md`](RESEARCH-llm-inference-pipeline.md) | **Pipeline research synthesis** — stages A–K of the LLM inference pipeline: every high-level path and technique, this box's measured evidence, third-party engine study (Strata/Basalt/Unsloth/KT), cross-cutting laws, and the P12-compliant adoption roadmap. |
| [`RUN-LOG.md`](RUN-LOG.md) | **Attempt ledger** — every stage run against every model, chronological, pass or fail, with the one variable that changed and what was learned. |
| [`RESUME-NOTE.md`](RESUME-NOTE.md) | "Bring the server back up" quick note + standing decisions. |
| [`PROJECT-TODOS.md`](PROJECT-TODOS.md) | Open and closed work, split serving vs. stability. |
| [`evidence/`](evidence/) | Raw traces: telemetry CSVs, kernel and serve logs, reset reasons. |
| [`extras/`](extras/) | Stand-alone research memos outside the core docs (e.g. the 2×DGX Spark GLM-5.3-Flash stack compared against pensive). |

---

## Status snapshot — 2026-12-03 (live-verified)

- **Host healthy.** Driver matched at 595.99.02 (`/proc/driver/nvidia/version` = `modinfo nvidia`).
  **Full 1.0 TiB RAM is back** — RMA replacement DIMMs plus a new board are installed; all 4 NUMA
  nodes populated at ~254–258 GiB (~222 GiB available at probe). `iommu=pt` is on the kernel cmdline
  and GPU peer access works (R-050).
- **No pensive serve is running.** The GPUs are currently held by non-pensive containers
  (`inkling-vllm` :8000, `inkling-llamacpp` :8001, ~64 GB each) — the launchers' exclusivity gate
  will refuse to start until those stop. One-command path back: Recipe B
  (`bash recipe/serve-qwen38-27b-fp8.sh --serve`, port 8096).
- **Proven stack:** Recipe A NVFP4 **72–74 tok/s** (R-055/R-056, 2026-11-14) · Recipe B FP8
  **22.6–24 tok/s** + MTP ~2.8× (R-057/R-058, 2026-11-15) · GLM-5.3-Flash via KTransformers
  **~5.8 tok/s** at full 501k ctx (R-031) and via vLLM NVFP4 offload **~2.4–2.5 tok/s** (R-020).
- **Blocked:** DeepSeek-V4.1-Flash — FP8 closed (R-044, no knob fits), NVFP4 closed at model
  construction (R-045→R-048: ≥672 GiB ramp, no plateau, cannot complete in 751 GiB at TP2).
  A KTransformers-style CPU-expert approach is the untested alternative.
- **Open questions, in priority order:** GLM-5.3-Flash-NVFP4 Stage 3 (MTP on the offload tier);
  attribution of Recipe A's 39–55 → 72–74 tok/s jump (board vs DIMMs vs driver vs P2P); whether
  DeepSeek-V4.1 is reachable at all on 2 GPUs.
- **Outstanding hardware: none.** Both RMA DIMMs are back and the board was replaced;
  `SYSTEM-SPEC.md` §3 reflects the 2026-12-03 live probe.

---

## Notes on safety and honesty

This box has served 125B-parameter models at native 262k context while carrying a known marginal
DIMM, and the docs capture all of it — the evidence, the mitigations, the dead ends, and the
corrections where a confident earlier conclusion turned out to be wrong. Two house rules that the
rest of the repo depends on:

- **Estimates are labelled as estimates.** A computed fit number is never presented as a measurement.
  "Expect ~5–10 tok/s — measure, don't trust this line" is the style.
- **Negative results are kept.** Every failed run gets an entry with its evidence. Two attempts that
  fail for two different reasons are two findings, not one repeat.

Licensed under the terms in [`LICENSE`](LICENSE).
