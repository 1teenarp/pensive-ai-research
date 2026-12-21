# RESUME NOTE — DeepSeek-V4.1-Flash-1214 serving (current) — P2.7b funded K=16 cache promoted; ladder re-ranked
Last updated: 2026-12-21 (P2.7 fresh profile R-140/R-141; P2.7b R-142/R-143/R-144; validation R-145).

## One-line status
✅ **`deepseek-v41-flash-serve` (deepseek-ai/DeepSeek-V4.1-Flash-1214, port 8094) is the CURRENT
server** — canonical **P2.7b-promoted config**: TP2, ctx 524288, **cap 90.735 auto (boundary:
27 full host layers 0–26 offloaded = 90.77 GiB/wkr; loading 50.50 GiB)** + `--cpu-offload-params
experts`, **3 GiB KV arena** (1,222,746 tok = 2.33× @512K), seqs 12, graphs, parsers, **P2/P2.7b
overlay** (`P2_EXPERT_STAGING=1`, `P2_CACHE_SLOTS=16`; Triton unique-expert dedup + vectorized
int64 UVA→GPU staging + per-host-layer persistent GPU LFU cache K=16 = 3.78 GiB/rank from
`recipe/experiments/deep_gemm_moe_p27.py`, 0.63 GiB staging; rollback to P2.7 K=4:
`P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374`; to P2.8b: `P2_CACHE_SLOTS=0` + 4 GiB arena +
`deep_gemm_moe_p2.py`, or `P2_EXPERT_STAGING=0`). Measured **18.61 tok/s single (ITL 49.45 ms;
+25.0 % over P2.7 K=4 14.89/63.0; +29.5 % over funding control 14.37/65.4; pre-P2 9.25/103.8),
31.79 tok/s aggregate @ c=12 (ITL 368.7 ms; +18.5 % over 26.82/438.9), loading 50.5 GiB, margin
9.40 GiB launch / 7.00 post-deep (>5 watch; deep workspace fixed ~2.5 GiB), accuracy bit-exact
(broad 6/6, 256-token 256/256 token_ids/logprob 0.0 vs valid chain, 306,875-tok needles verbatim,
0 preemptions), prefill ~1.15 ms/tok linear, 512K verified**. R-145 promotion validation
reproduced readbacks byte-identically on canonical defaults (c=1 mean 18.52/49.75, c=12
31.65/366.7, broad 6/6 exact, 256/256 long gate exact). Serving from NVMe dev-copy
(`MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214`; launcher default stays `/trunk`).
Watch VRAM creep at 9.40/7.00; **rollback** to P2.7 K=4 (`P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374`,
margin 8.98/6.14), P2.8b (`P2_CACHE_SLOTS=0 KV_CACHE_MEMORY_BYTES=4294967296
P2_PATCH_FILE=recipe/experiments/deep_gemm_moe_p2.py`, margin 8.51/6.04), or pre-P2
(`P2_EXPERT_STAGING=0`).

## Bring the current server back up
```bash
MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 bash recipe/serve-deepseek-v41-flash.sh --serve
MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 bash recipe/serve-deepseek-v41-flash.sh --wait
bash recipe/serve-deepseek-v41-flash.sh --status    # container + GPUs + HTTP + memsample
bash recipe/serve-deepseek-v41-flash.sh --stop      # idempotent (R-088b slow teardown: verify GPU/Shmem free)
# Rollback to P2.7 K=4 (margin 8.98/6.14, 14.76/63.7 single):
# MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374 bash recipe/serve-deepseek-v41-flash.sh --serve
# Rollback to P2.8b (pre-P2.7, margin 8.51/6.04, KV 3.11x):
# MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 P2_CACHE_SLOTS=0 KV_CACHE_MEMORY_BYTES=4294967296 CPU_OFFLOAD_GB=87.374 P2_PATCH_FILE="$PWD/recipe/experiments/deep_gemm_moe_p2.py" bash recipe/serve-deepseek-v41-flash.sh --serve
# Rollback staging (pre-P2 UVA path):
# MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 P2_EXPERT_STAGING=0 bash recipe/serve-deepseek-v41-flash.sh --serve
```
**Pushed recipe on pensive:** `/trunk/ai/huggingface/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/run.sh`
bundles the P2.7 overlay at `.pensive-patches/deep_gemm_moe_p27.py` (offline-safe) and pins
`P2_PATCH_URL` to the raw GitHub commit URL as fallback/provenance; `--check` py_compiles it.
Re-push after any launcher/patch change: `bash recipe/push-to-pensive.sh --from-launcher recipe/serve-deepseek-v41-flash.sh`.
**⚠️ `:8094` may be powering the parent OpenCode session** — delegate any takedown/fork/restore to
the `dsv41-throughput-tester` subagent; never stop `:8094` from the parent session. Never `--dummy`
(host OOM, R-045/R-046). Official image `vllm/vllm-openai:nightly` only (CUDA ≥ 13 required).

## Next session: ladder re-ranked after P2.7 profile (P2.6 closed, P3/P4 negligible; K=32 next candidate)
**P2.7 fresh profile R-140/R-141 (evidence `evidence/v41-p27-profile/`):** c=1 wall 59.59 ms,
p2_stage_copy **47.28 ms = 79.3 %** (c=12 119.58 = 84.2 %), **copy+compute overlap 0.3 % c=1 /
0.0 % c=12** (per-layer chain is dependency-serialized: gate_{i+1} depends on MoE_i output);
K=4 implied hit only ~20–25 % of unique-expert bytes. **P2.6 closed by dependency analysis**
(realistic ≤~2–3 %: only FC1+act behind w2 copy; cross-layer prefetch router-blocked). **P3/P4
re-ranked negligible** (gathers/all-gather 0.7 %/0.4 %, sparse MLA+mHC 2.4 %/1.5 %, fi_gemm
7.2 %/2.7 %).
**P2.7b is DONE + PROMOTED (R-142/R-143; R-144 confirmatory; validation R-145; evidence
`evidence/v41-p2-cache-k16/`):** funding control R-142 cap 87.374→90.735 (27 full host layers 0–26
= 90.769 GiB/wkr, loading 50.5 GiB; frees layer26's 3.3618 GiB/rank; costs −2.7 % c=1 / −3.1 %
c=12), then ONE variable R-143 `P2_CACHE_SLOTS` 4→16 (27×16×8.96 MiB = 3.78 GiB/rank, net margin
+0.49 GiB) → c=1 **18.61 tok/s / 49.45 ms (+25.0 % vs R-139; +29.5 % vs control)**, c=12 **31.79
/ 368.7 ms (+18.5 %; +22.4 % vs control)**, margin **9.40 launch / 7.00 post-deep**, accuracy
bit-exact (broad 6/6; long gate 256/256 token_ids + logprob 0.0 vs valid R-137-era chain; deep
306,875-tok needles verbatim). R-144 lesson: verify `num_requests_running=0` before capturing a
temp-0 long-gate baseline (the busy-server 09:29 baseline flipped a near-tie at token 29).
**History (2026-12-18/20):** P0 R-111/R-113, P2 R-114…R-124, P2.5/P2.3/P2.4, P2.8/P1 b promoted
(R-131…R-134/R-136; d rejected post-deep 4.00 GiB < 5), P2.7 K=4 promoted (R-137…R-139; 14.76/63.7
single, 26.81/438.9 c12, margin 8.98/6.14) — all in `recipe/DEEPSEEK-V41-TP2-OPTIMIZATION-PLAN.md`
§2.1, recipe §0/§6, KNOWLEDGE §3 bullets + §4 P-P…P-W, ledger R-111…R-145.
Open candidates, prioritized: **1) K=32** — needs +3.73 GiB/rank and another funding layer
(~−3 % drag; keep post-deep ≥5 GiB; predicted cache win must beat ~3 % — untested); **2) upstream**
bare-container DeepGEMM JIT 719/Xid43 filing (R-116) and vllm#75012 KV-layout integration gap;
**3) P2.6/P3/P4** parked (≤2–3 % / ≤2.5 %). Claimed next structural swings remain as in recipe §6.

---

# HISTORICAL — Qwen3.8-27B-FP8 serving + power-trip capture (superseded 2026-12-14 by DeepSeek-V4.1-Flash)
Last updated: 2026-11-15 (Recipe B proven and serving; retained for history)

## One-line status (historical)
✅ **`qwen38-27b-fp8-serve` (Qwen/Qwen3.8-27B-FP8, port 8096) was the server** — proven
2026-11-15 (RUN-LOG R-057/R-058): TP1, native 262,144 ctx, in-checkpoint MTP (2.8×), 22.6–24 tok/s
eager. 29 GiB weights on GPU0; GPU1 idle.

## Bring the current server back up
```bash
bash recipe/serve-qwen38-27b-fp8.sh --serve     # arms safety, loads real weights (~5 min)
bash recipe/serve-qwen38-27b-fp8.sh --wait      # poll until READY / dead / timeout
bash recipe/serve-qwen38-27b-fp8.sh --status    # container + GPUs + HTTP + log tail
bash recipe/serve-qwen38-27b-fp8.sh --stop      # idempotent
```
See `recipe/MODEL-CATALOG.md` "Recipe B" for the measured config and env overrides
(MAX_MODEL_LEN, SPEC_CONFIG, KV_CACHE_DTYPE, ENFORCE_EAGER, BIND_HOST, API_KEY, …).

---

# HISTORICAL — Qwen3.8-Flash-Next-NVFP4 serving (superseded 2026-11-15; kept for the
# PLE/offload/CUDA-graph findings that Recipe A/C still rely on)

Last updated: 2026-09-06 (manual-only serve decision)

## One-line status
✅ **The model now SERVES successfully on this box (TP2, PLE CPU offload), and this run did NOT
power-trip.** The software path is fully validated end-to-end (weight load → PLE registration → KV init
→ CUDA-graph capture → server startup → real inference with correct answers).

## IMPORTANT — serve is MANUAL-ONLY (do NOT auto-start)
- **`qwen38-flash-serve` is intentionally `restart: no`** and must NOT be set to auto-restart.
  Reason: the recurring hardware fault (channel G / MM4 data-fabric sync-flood, see
  `power-trip-instances.md`) fires during the heavy ~80 GB weight-load burst. If the serve auto-started
  on boot it could trip the box and loop reboots.
- `powertrip-capture` (the telemetry logger) and `edac-ce-watch` are **also manual** (`restart: no`) —
  they are armed by `recipe/serve-qwen38-flash-next-nvfp4.sh --start` for a model-load/debug session,
  and do NOT auto-start on boot. This keeps all specialized metric containers on-demand.
- To run the server after a boot/reboot, launch **manually** with the command in "The exact serve
  command" below. The patched image and patched `ple_layer.py` survive reboots (they're in Docker layer
  cache), so no rebuild is needed unless the image is pruned.

## What worked / how to bring the server back up
The software fixes for the Qwen3.8-Flash-Next-NVFP4 TP2 serve (all validated; reached weight-load →
PLE registration → CUDA-graph capture):
1. **NCCL P2P hang** — GPUs on different NUMA nodes, no NVLink → `NCCL_P2P_DISABLE=1`.
2. **FP8 PLE selector** (vLLM issue #54765) — patch `_get_ple_embedding_quant_method` in
   `ple_layer.py` to select the FP8 method under ModelOpt NVFP4; opt-in via `VLLM_QWEN38_PLE_FP8_SCALE=1`.
3. **CUSTOM all-reduce CUDA error** — add `--disable-custom-all-reduce` (falls back to PYNCCL).
4. **pidfd_getfd permission** — add `--cap-add SYS_PTRACE --security-opt seccomp=unconfined
   --security-opt apparmor=unconfined`.
5. **NCCL host-cuMem segfault on a memory-less GPU-local NUMA node** (2026-09-08, after 4 DIMMs were
   pulled for isolation/RMA testing — see `SYSTEM-SPEC.md` hardware-status banner) — `ncclCuMemHostEnable`
   segfaults in `cuMemCreate` instead of degrading gracefully when a GPU's local NUMA node has 0 MB.
   Fixed via a NUMA-topology auto-detect in the script, which sets `NCCL_CUMEM_HOST_ENABLE=0` only when
   needed. **This is NUMA-state-dependent, not a static flag** — see the caveat on the command below.

### The exact serve command (patched image) — CURRENT BEST (native context, CUDA graphs)
> ⚠️ **Don't hand-copy this raw command while the DIMM testing is in progress (see `SYSTEM-SPEC.md`
> banner).** It's missing blocker #5's conditional `NCCL_CUMEM_HOST_ENABLE=0` — pasting it as-is will hit
> the cuMem segfault whenever a GPU's local NUMA node is currently memory-less. **Use
> `recipe/serve-qwen38-flash-next-nvfp4.sh` instead** — it derives this flag live from the actual NUMA
> topology every launch, so it stays correct as DIMMs go back in. This block is kept for reference only.
```bash
MODEL=/trunk/ai/huggingface/models/nvidia/Qwen3.8-Flash-Next-NVFP4
docker run -d --name qwen38-flash-serve --gpus all --shm-size 16g --ipc=host \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  -v "$MODEL":/model:ro -p 8090:8000 \
  -e NCCL_P2P_DISABLE=1 -e VLLM_PLE_CPU_OFFLOAD=1 -e VLLM_QWEN38_PLE_FP8_SCALE=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  vllm/vllm-openai:qwen38-flash-next-patched \
  /model --tensor-parallel-size 2 --quantization modelopt \
  --max-model-len 262144 --max-num-seqs 2 \
  --gpu-memory-utilization 0.90 --disable-custom-all-reduce \
  --max-parallel-loading-workers 1 \
  --host 0.0.0.0 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 --trust-remote-code
```

> **Tool-choice flags are required** for the opencode client: opencode sends `tool_choice: "auto"`, which
> vLLM rejects unless the server is launched with `--enable-auto-tool-choice --tool-call-parser qwen3_xml`.
> Without these you get: `"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set`.
>
> `--host 0.0.0.0` binds to all interfaces (docker `-p 8090:8000` already publishes on 0.0.0.0).

### Context length vs. concurrency (KV budget)
Native context is **262,144**. KV scales linearly; the box has ~24 GiB KV budget (PLE offloaded, gpu-util
0.90). To run full native context you MUST lower concurrency: `--max-model-len 262144 --max-num-seqs 2`
(verified working; KV ~15 GiB). `--max-num-seqs 64` only fits ~32k context. Use
`--max-model-len 131072 --max-num-seqs 4` for a middle ground.

### CUDA graphs vs `--enforce-eager` (measured)
- **CUDA graphs ON (no `--enforce-eager`):** ~**39–55 tok/s** (214 tokens in ~3.9 s).
- **`--enforce-eager` ON:** ~**12 tok/s** (~17.5 s for the same).
- **Conclusion:** drop `--enforce-eager` to enable CUDA graphs for ~4× decode speed. It is SAFE as long as
  the other burst-reduction flags (below) keep the warmup burst low; verified no trip while capturing graphs.

### Data-fabric burst-reduction flags (why these matter)
The sync-flood reset (see `power-trip-instances.md`, Instances 2/4/5) is triggered by the **weight-loading
burst** (~80 GB host→GPU over the Infinity Fabric / PCIe). These reduce the instantaneous fabric load and
were validated by the `--load-format dummy` isolation test (structure-only load did NOT trip):
- `VLLM_WORKER_MULTIPROC_METHOD=spawn` — workers launch via `spawn` instead of `fork` (avoids the big
  copy-on-write memory storm of the 1 TB map at worker startup).
- `--max-parallel-loading-workers 1` — serialize concurrent disk→VRAM weight workers (default parallelizes
  across GPUs = massive simultaneous fabric burst).
- Plus an off-container **GPU power cap** (`nvidia-smi -pl` e.g. 250 W) to reduce peak draw.
- (Optional/fallback only if CUDA-graph warmup trips: add `--enforce-eager` — but it costs ~4× decode speed.)

**Still a hardware-figure gap:** these reduce *load* but do not fix the marginal DIMM (channel G / MM4) /
fabric timing. Long-term fix = memtest + RAM downclock + GPU→Gen3 (see `power-trip-instances.md`).

### Patched image / build
- Image: `vllm/vllm-openai:qwen38-flash-next-patched` (based on `qwen38-flash-next`).
- Build context lives in `/tmp/patched-build/` ({Dockerfile, ple_layer.py}) — **note `/tmp` is volatile
  across reboot**; if the image is gone, rebuild from `qwen38-flash-next` + `ple_layer.py` patch
  (patch is also described in `power-trip-instances.md` Instance 4 and `README-ramoffload-research.md`).

## Capture (manual; armed by the --start script)
- Container `powertrip-capture` (`restart: no`), image `powertrip-capture:local` — started on-demand via
  `recipe/serve-qwen38-flash-next-nvfp4.sh --start` (or `run-powertrip-capture.sh start`). Not auto-start.
- Also armed by the script: `edac-ce-watch` (corrected-ECC pre-trip monitor) and the GPU power cap.
- Launcher: `bash /home/praneet/Workspace/pensive-ai-research/run-powertrip-capture.sh start`.
- Captures to **`/buffer/powertrip/`** (persistent). Readable docs: `powertrip-capture-readme.md`.
- It writes telemetry CSV, raw klog (dmesg), edac CSV, summary. Sample interval ~1 s.
- **Manual, not auto-start** (per decision). Start it with the serve script (`--start`) or
  `run-powertrip-capture.sh start` before a model-load/debug session.

## Evidence / next deep-dive pointers
- Instance catalog: `power-trip-instances.md` (Instances 1–4). Evidence: `evidence/power-trips/`.
- Instance 4 crash-window telemetry: `evidence/power-trips/run-20260905-trip/telemetry-crashwindow.csv`
  and `ecc-mce-evidence.txt` (**channel 6 = channel G = slot MM4** CECC escalation → UC → sync-flood reset).
- Reset-reason check after any boot: `grep -a "Previous system reset" /var/log/syslog` and
  `journalctl -k -b -1 | grep -iE "mce|edac|channel#6|sync flood"`.

## Hardware fix (the gating item)
- **Reseat/swap DIMM slot MM4 (channel G)**, downclock memory 3200→2933/2666, run memtest86 on channel G.
  See `power-trip-diagnosis.md`. Until fixed, heavy both-GPU loads will keep tripping.

## On resume, run in this order
1. `bash run-powertrip-capture.sh status` (or `start`) → confirm capture live.
2. Verify reset reason from the prior boot (`journalctl -k -b -1 | grep -iE "mce|edac|reset"`).
3. Rebuild/confirm the patched image exists (`docker images | grep qwen38-flash-next-patched`).
4. Launch the serve command above; watch `/var/tmp/serve.log` (persistent, not `/tmp`).
5. Watch capture via `tail /buffer/powertrip/telemetry-*.csv` (pkgW=$13, tctl=$4, g0W=$23,g1W=$27).
6. Verify serving: `curl -s localhost:8090/v1/models` and a chat completion (use `max_tokens>=150` so
   the qwen3 reasoning block finishes and `content` is emitted).

## Proven-signature success run (2026-09-06 ~00:18 UTC)
- Startup reached `Started server process` + `Application startup complete` + `/v1/models` -> 200.
- Chat test: "What is 2+2?" -> `content: '4'` (29 reasoning tokens), both GPUs ~85-91% util.
- Software flags that made this work (all required together):
  `NCCL_P2P_DISABLE=1`, `VLLM_PLE_CPU_OFFLOAD=1`, `VLLM_QWEN38_PLE_FP8_SCALE=1`,
  `--disable-custom-all-reduce`, `--cap-add SYS_PTRACE` + unconfined seccomp/apparmor,
  `--quantization modelopt`.
- Startup is **slow** (~14 min load + ~1 min graph capture on this host; ZFS disk-bound), so don't
  mistake the long 82% shard plateau for a hang — sample worker CPU TIME to confirm it's advancing.
