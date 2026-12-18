# DeepSeek-V4.1-Flash-1214 — throughput campaign / GLM-tester handoff

Date: 2026-12-17. Status: **CLOSED 2026-12-17 — stopped by user; no canonical promotion.**
Tested: E1 negative/neutral (R-106), E2a neutral (R-108), E2b small win +1.0 % single / +1.1 %
aggregate held unpromoted (R-109) — below the user's ≥10 % improvement bar. E2c/E5 not executed.
Current server: `deepseek-v41-flash-serve` on `:8094`, canonical proven config restored (R-110).
Launcher: `recipe/serve-deepseek-v41-flash.sh` (do not edit it from the tester subagent).

## 0. Why this document exists

The `-1214` release card advertises stronger infra/framework/kernel/fault-triage capability
(internal RSI benchmarks). Applied here, that is ordinary evidence-driven performance
engineering — read the runtime source, read back live state, and test one variable at a time.
This document turns that research into a bounded test plan that a remote-model subagent
(`dsv41-throughput-tester`, running on `spark-c081-vllm/nvidia/GLM-5.3-Flash-FP4-Local`) can
execute while the local DSV4.1 server on `:8094` is stopped/reloaded.

**Goal:** raise DSV4.1 token throughput **at the current 512K context window**
(`MAX_MODEL_LEN=524288`) without changing accuracy or the serving contract.
**Non-goal:** shrinking context, changing model weights, adopting third-party runtime/quant/draft
artifacts (P12), or changing host/BIOS/root-only settings.

## 1. Proven baseline (do not regress; compare every attempt against this)

From R-101/R-102/R-105 (launcher defaults):

```text
TP2, --max-model-len 524288, --max-num-seqs 12, --gpu-memory-utilization 0.92
--cpu-offload-gb 90 --cpu-offload-params experts --kv-cache-memory-bytes 6442450944 (6 GiB)
graphs ON (ENFORCE_EAGER=0), parsers deepseek_v41, image vllm/vllm-openai:nightly
MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214   (NVMe dev-copy; kept per user)
```

| Metric | Measured baseline |
|---|---|
| Single-stream decode (c=1) | **9.25 tok/s**, windowed ITL **103.8 ms** |
| Aggregate decode (c=12) | **17.23 tok/s**, ITL(12) **688.3 ms**, per-stream 1.44 tok/s |
| Prefill at depth | **~1.15 ms/tok linear** (512K prompt ≈ 10 min TTFT), deep-context ITL = short |
| KV readback @ 512K | `2,445,538 tokens`, `Maximum concurrency: 4.66x` |
| VRAM margin after deep ctx | ~8.2–8.4 GiB/card (`65,040 MiB/card`, 73415 MiB total, 250 W caps read back) |
| Host steady | Shmem **608 GiB**, MemAvailable ~329 GiB, 0 CECC/UECC; memsample 5 s |

Readbacks to capture on every launch: `Total CPU offloaded parameters` (90.7), `Model loading
took` (50.56 GiB), `GPU KV cache size` + `Maximum concurrency`, per-GPU MiB margin, Shmem /
MemAvailable, and cgroup `memory.numa_stat`.

> Note from the running log: with `--kv-cache-memory-bytes` set, vLLM logs that it **skipped
> memory profiling and does not respect `gpu_memory_utilization`** (`gpu_worker.py:775`).
> Therefore `GPU_MEM_UTIL` is NOT a useful throughput knob in this config — do not spend an
> attempt on it. Move residency with `CPU_OFFLOAD_GB` / `KV_CACHE_MEMORY_BYTES`.

## 2. Live state audit (read-only, 2026-12-17 ~12:00 UTC) — and a correction to R-103

Live cgroup `memory.numa_stat` (container `deepseek-v41-flash-serve`, absolute shmem split):

```text
N0 = 224.8 GB   N1 = 6.8 GB   N2 = 227.1 GB   N3 = 194.3 GB   total = 653.0 GB (608 GiB)
GPU0 -> NUMA node 3;  GPU1 -> NUMA node 2;  nodes 0/1 have no GPU.
```

Live worker `/proc/<pid>/numa_maps` view (mapped pages only; ghost pages are invisible here):

```text
Worker_TP0 (RSS 266 GB): N3 = 191 GB (local)  N0 = 70 GB  N1 = 5 GB     policy: prefer:3
Worker_TP1 (RSS 149 GB): N2 =  99 GB (local)  N0 = 46 GB  N1 = 2.7 GB   policy: prefer:2
```

**CORRECTION (source + live logs, 2026-12-17): the claim “no per-worker mempolicy hook exists
in vLLM” is false on this image.** `vllm/vllm-openai:nightly` has built-in auto NUMA binding
(`vllm/utils/numa_utils.py`, `config/parallel.py`) and the running server is already using it:

```text
Auto-detected NUMA nodes for GPUs: [3, 2]
Launching EngineCore subprocess ... with numactl --cpunodebind=2,3 --preferred-many=2,3
Launching worker subprocess (local_rank=0) ... with numactl --cpunodebind=3 --preferred=3
Launching worker subprocess (local_rank=1) ... with numactl --cpunodebind=2 --preferred=2
```

Consequences for the next experiment:
1. The old TODO candidate (`entrypoint set_mempolicy(MPOL_PREFERRED,{2,3})`) was doubly wrong:
   `MPOL_PREFERRED` with a two-node mask selects only the **first** node (man 2 set_mempolicy);
   the multi-node primitive is `MPOL_PREFERRED_MANY` (`numactl --preferred-many=2,3`, kernel
   7.0 here), and setting a non-default policy at container entry makes vLLM's
   `_is_auto_numa_available(require_unbound_process=True)` skip auto binding altogether
   (losing the per-worker CPU binding) unless you also patch/preserve it.
2. `numactl --preferred-many` requires `get_mempolicy` to work inside the container — verified
   that it works with the launcher's existing `--security-opt seccomp=unconfined`.
3. Placement is already local-first per worker; node-0/1 spill still happens (hard ceiling:
   608 GiB footprint > ~500 GiB on nodes 2+3; and per-worker soft `--preferred` falls back to
   remote nodes when the local node is low on free memory / cache-filled). The testable question
   is whether giving each worker the **GPU-node set** as its preferred pool (instead of one
   node) reduces the node-0/1 spill and improves ITL — and whether any spill remains on other
   GPU-node pages that are still remote to one rank.

## 3. Experiments (run only those named by the parent; ONE variable per attempt, P2)

### E1 (primary, low risk) — per-worker `--preferred-many=2,3` while keeping CPU binding

> **Result 2026-12-17 (R-106): NEGATIVE/NEUTRAL.** c=1 exact 9.25 tok/s / 104.1 ms; c=12
> 17.82 / 17.16 (mean 17.49 vs 17.23, ±1.9 % pass spread = noise). The policy took effect
> (`prefer (many):2-3`; TP0 mapped spill 75→21.4 GB), but **N0 shmem stayed ~223 GB**: ~361 GB
> of driver-held ghost pages are allocated by the CUDA pinned allocator and ignore the process
> mempolicy — that is the actual streamed-weight hot path. TP1's mapped Engram pin also landed
> on N0. `numa_balancing=1` did not migrate. Artifacts left for parent review:
> `recipe/serve-deepseek-v41-flash-e1.sh`, `recipe/experiments/numa_utils_e1.py`; proven :8094
> recipe restored in R-107. NUMA via worker `numactl` is retired as a serving lever.

One variable: change auto worker memory policy from `--preferred=<local node>` to
`--preferred-many=3,2` (GPU nodes only), keeping `--cpunodebind=<local node>` and every other
flag identical. EngineCore already uses `--preferred-many=2,3`.

Why it might win: worker allocations can use both GPU nodes before spilling to GPU-less
node 0/1; cgroup shmem on node 0/1 is currently 232 GB, with a theoretical floor of ~116 GB
(608 GiB > nodes 2+3). Why it might be neutral/negative: a page on the other GPU's node is still
remote to the consuming rank (all remote NUMA distances are 12 here), so only the
non-GPU-node spill reduction can help. Measure, don't assume.

Implementation (tester may do this in a fork/mount, never in the canonical launcher):
- In `numa_utils.py` `_get_numactl_worker_args`, for the auto branch use the GPU-node set:
  e.g. `--preferred-many=3,2` instead of `--preferred={numa_node}` while leaving the
  `--cpunodebind={numa_node}` prefix unchanged. Keep strict `--membind` behavior untouched when
  `_numa_bind_auto` is false.
- Safest dev path: copy `numa_utils.py` from the image to a repo experiment artifact, patch it,
  bind-mount the single file over
  `/usr/local/lib/python3.14/dist-packages/vllm/utils/numa_utils.py` in a **forked** launcher
  (or build an official-base derived image if a persistent recipe is later promoted). Do not
  mutate canonical `recipe/serve-deepseek-v41-flash.sh`.
- Verify the effect (P4): launch logs must read `numactl --cpunodebind=3 --preferred-many=3,2`
  / `--cpunodebind=2 --preferred-many=3,2`; worker `numa_maps` must show `prefer (many):2-3`
  (or 3,2); record cgroup `memory.numa_stat` per-node shmem and mapped totals.
- Preconditions: current `:8094` test window authorized; compliance with all AGENTS §11 gates;
  dev-copy verified; `MAX_MODEL_LEN=524288` unchanged; no `--dummy`.
- Success gate: reproducible reduction in node-0/1 shmem and meaningful ITL/aggregate gain at
  c=1 and c=12 with unchanged readbacks and margin. Otherwise record negative in RUN-LOG and
  stop (do not stack another change without parent direction).

### E2 (cheap residency trade, only if parent asks) — shrink arena, then cap step

**Parent-selected 2026-12-17:** E2a `KV_CACHE_MEMORY_BYTES` 6 GiB (6442450944) → **4 GiB
(4294967296)**; E2b on top of E2a: `CPU_OFFLOAD_GB` **90 → 88**. Both leave `MAX_MODEL_LEN=524288`
and all other proven defaults unchanged; two separate RUN-LOG entries / snapshots between steps,
and an E2a readback gate before E2b. Restore proven :8094 after E2b regardless of outcome.

> **Result 2026-12-17 (R-108/R-109/R-110): E2a neutral, E2b SMALL WIN.** E2a: KV readback
> 2,445,538→**1,630,343 tok / 3.11× @512K** (gate ≥2× passed), c=1 exact 9.24 / 103.9 ms,
> c=12 mean 17.02 (−1.2%, within noise), margin 12.9 pre-deep. E2b (cap 88): c=1 **9.34 tok/s /
> 102.9 ms (+1.0%)**, c=12 **17.42 (+1.1%)**, offload 89.52 / loading 51.75 GiB (+1.19 GiB/rank
> into VRAM — tensor-granular pool means ~0.6 GiB residency per nominal GiB under `experts`),
> margin **11.7 pre-deep / 8.9 post-deep** (better than baseline 10.8 / 8.18), deep 306K probe
> linear 1.143 ms/tok, needles ✓, 0 CE. Proven :8094 restored (R-110).

Two separate attempts, one variable each:
1. `KV_CACHE_MEMORY_BYTES` 6 GiB → **4 GiB** (conservative) or **3 GiB** (more aggressive).
   Expected alone ~placement-neutral (R-092) but frees 2–3 GiB/card of VRAM margin. Re-read
   `GPU KV cache size` / `Maximum concurrency` after the change: at 512K the 6 GiB arena reads
   4.66×; 4 GiB predicts ~3.1× full-ctx capacity (verify; do not carry the readback across).
   **Stop / restore if the readback cannot admit a full 512K request with headroom** (e.g. <2×
   full-ctx).
2. Only after E2a succeeds and margin is comfortably ≥ the 5 GiB watch rule (target ~8 GiB after
   the next step): change `CPU_OFFLOAD_GB` 90 → **88** (moves ~2 GiB/card into VRAM; expected
   ~2–3% single-stream at ~1.1 ms/GiB/rank — accept only if pre-deep-ctx margin stays safe and
   post-deep-context margin stays >5 GiB). Do NOT jump to 85; do not touch `GPU_MEM_UTIL` (it is
   ignored when `--kv-cache-memory-bytes` is set).

### E3 (separate, parent decision — NOT first batch) — NVFP4 sibling reopen

`nvidia/DeepSeek-V4.1-Flash-NVFP4` (429 GB on disk, NVIDIA ModelOpt, P12-clean) was closed in
Oct only by the 751 GiB host wall; this box now has 1003 GiB. Its old launcher points at the
CUDA-12.9 image (`tcfix`) which is structurally dead for this model (DeepGEMM requires CUDA≥13),
so a reopen would need a nightly launcher, stage 0/2, and a full new measurement arc. Do not run
it in this campaign unless the parent explicitly says so.

### E3b (NOT EXECUTED — campaign stopped by user 2026-12-17) — cap 88→84, then seqs 12→16

Plan kept for a future explicit request only; do not run while campaign is closed.

- **E2c:** on the E2b config (`KV_CACHE_MEMORY_BYTES=4294967296`, `CPU_OFFLOAD_GB=88`), change
  only `CPU_OFFLOAD_GB` **88 → 84** (nominal 4 GiB → ~2.4 GiB/rank actual residency; predicted
  margin ~9.3 pre-deep / ~6.5 post-deep, still >5 GiB watch; stop/restore if margin <5 or OOM).
  Expected ~+2–2.5% single-stream if the ~1.1 ms/GiB/rank rate holds; verify c=1 and c=12.
- **E5:** on the winning config above (or E2b if E2c is negative), change only `MAX_NUM_SEQS`
  **12 → 16** (KV arena unchanged at 4 GiB / 3.11× full-ctx; short contexts fit 12+ requests
  with tiny KV usage, full-ctx requests self-throttle gracefully). Measure c=1, c=12, **and c=16**
  aggregate + per-stream + windowed ITL; report the throughput/latency trade explicitly (union-law
  fit predicts ~+4–6% aggregate at c=16, per-stream ~1.1 tok/s). Keep `MAX_MODEL_LEN=524288`.
  Restore the proven :8094 recipe afterward regardless.

### E4 (not decode; only if long-prompt TTFT matters later)

Current chunked-prefill `max_num_batched_tokens=8192` (log line at startup). A launcher knob +
one-variable A/B could test 16384/32768 for 512K prefill TTFT. This does not target decode tok/s
and needs launcher surgery; park it.

### Parked/research-only (P12 or parent-gated)

- Hot-expert residency / learned placement (upstream EPLB #66368; requires routing stats/patch).
- Engram `disk_offload=True` / `use_thp` (roadmap #6; RAM/THP experiment, not expert-stream knob).
- Regime-B KT-class CPU experts (P12-barred as a serving path; standing upstream watch).
- Sub-Q8 quantized checkpoint (P12-blocked absent explicit user amendment).

## 4. Measurement protocol (E1/E2 — follow exactly)

1. **Baseline first on the live server if it is idle** (or use the recorded R-102/R-105 values if
   the test window starts by replacing it): warmup request discarded (P6), c=1 and c=12 with
   distinct prompts, 384 output tokens, temp 1.0, `enable_thinking: true`; use windowed `/metrics`
   deltas for ITL (`inter_token_latency_seconds_sum/count`) and `generation_tokens_total`,
   not lifetime counters (P5). Prior method reference: `/tmp/opencode/knee-sweep-seqs12.py`
   (artifact from R-102; copy to `/tmp/opencode/` if absent).
2. **Audit access logs around every probe window** (`docker logs` request lines): external
   tailnet clients have hit :8094; a contaminated c=8 leg happened in R-102. Note contamination
   or re-run.
3. **Readbacks (P4)** from launch + runtime: offload total, loading GiB, KV readback, GPU
   margin (`nvidia-smi`), Shmem/MemAvailable (`/proc/meminfo` + memsample), cgroup
   `memory.numa_stat` per-node shmem, worker `numa_maps` policy and node totals, launch log
   numactl lines. Check capture klog mtime and EDAC CE/UE delta around the run.
4. **RUN-LOG discipline (P9):** after every attempt (pass/fail/negative) and before the next
   launch, snapshot with `bash recipe/run-log.sh --container <name> --stage tune --note '...'`
   while container/logs are still inspectable, fill the judgement half, prepend to `RUN-LOG.md`
   and add the one-line ledger row. Never let raw logs be overwritten before recording.
5. **Failure handling:** on exit/OOM/trip, stop and classify per AGENTS §10; do not retry
   blindly and do not change multiple flags. OOM on host or GPU is a failed experiment, not a
   cue to lower offload.
6. **Host gates every load (AGENTS §11):** capture armed + klog fresh, EDAC watch baseline,
   power caps read back, `iommu=pt` preflight, peer containers absent, NUMA guard probe,
   memsample armed, model dev-copy fingerprint verified; `--init` is already in launcher;
   `restart: no`.

## 5. Restore procedure (when parent directs restore; otherwise report and leave state as asked)

The last-known-good recipe that powers the current session is the R-102/R-105 default config
(512K, cap 90, experts, 6 GiB arena, seqs 12, graphs, parsers). To restore after tests:

1. Snapshot the test container with `run-log.sh` (for its failure/success evidence) before
   stopping it.
2. Stop any test server via the forked launcher `--stop` (or canonical `--stop` for the name),
   verify no `deepseek-v41-flash-serve`/peer remains, GPUs idle.
3. Launch the canonical proven recipe **unchanged** from the NVMe dev-copy (same as R-105):
   ```bash
   MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 \
     bash recipe/serve-deepseek-v41-flash.sh --serve
   bash recipe/serve-deepseek-v41-flash.sh --wait
   ```
   (All other env defaults stay as committed; do not pass test overrides.)
4. Verify `GET /v1/models` reports `max_model_len: 524288` for
   `deepseek-ai/DeepSeek-V4.1-Flash-1214`; run a coherence smoke (e.g. `17×23=391`) plus a
   reasoning/tool-call smoke if budget allows; confirm logs show 512K, cap-90/experts, KV
   `2,445,538 / 4.66x`, ~8.4 GiB margin, 0 CE; leave server running on `:8094`.
5. Record the restore as a RUN-LOG entry (stage `tune`/serve as appropriate) and report to parent.
6. **Never** delete `/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214`, edit canonical
   launcher/recipe defaults, promote a winning experiment, or push to git — the parent agent owns
   promotion after reviewing measurements.

If the parent task says “do not restore / leave GPUs free”, stop the test container and report
its final state instead of launching anything.

## 6. Parent invocation example

```text
Use the dsv41-throughput-tester subagent with this task:
Run experiment E1 from recipe/DEEPSEEK-V41-THROUGHPUT-CAMPAIGN.md against the current
:8094 proven baseline (MAX_MODEL_LEN=524288 unchanged). GPU window is authorized:
replace deepseek-v41-flash-serve via a forked launcher as needed. Record RUN-LOG entries
for test and restore; never edit canonical launcher/defaults. When done, restore the
proven :8094 recipe and report baseline vs test numbers, readbacks, and RUN-LOG IDs.
```
