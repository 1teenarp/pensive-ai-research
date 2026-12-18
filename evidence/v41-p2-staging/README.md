# P2 expert-staging window — 2026-12-18 (R-116) — evidence notes

Author: `dsv41-throughput-tester` subagent (GLM-5.3-Flash remote model), parent-assigned P2.2
selftest + P2-fork GPU window. **The P2 fork was NOT launched** — the parent's hard gate
("selftest error → do not launch the model fork") tripped. Canonical :8094 was restored
unchanged (R-117) and verified end-to-end.

## What was attempted

1. **Preflight** — all gates green: driver 595.112.07 matched, iommu=pt, 250 W caps read back,
   capture klog fresh (1 s), EDAC 0/0, dev-copy 48 shards/476 G verified, memsample running.
   Canonical snapshot taken (`run-log.sh`, machine-readable half in the RUN-LOG R-116 entry).
2. **Canonical stop** — `docker stop` timed out (10 s, "did not receive an exit event");
   R-088b wrapper (SIGKILL → wait-for-exit → rm): container exited 137, GPUs → 2 MiB,
   Shmem 7.6 MB (unpin completed faster than the 10–13 min worst case).
3. **P2.2 selftest** (`p2_staging_selftest.py`, both GPUs, with and without the warm JIT cache):
   **FAILED deterministically** before any staging measurement — first DeepGEMM JIT GEMM call.
   One harness bug fixed en route: the `w2_scale` transform call passed `k=2304`; the correct
   unpacked GEMM2 K is **1152** (36 blocks × 32; matches `oracle/mxfp4.py` `k = w2.shape[2]*2`).
4. **Diagnosis probes** (this dir; all `--rm` one-off containers, no model weights):

| Probe | Variable tested | Result |
|---|---|---|
| `selftest-gpu0/1.log` | baseline (cold cache, GPU0 then GPU1) | FAIL — `cuBLASLt error (csrc/runtime/runtime.hpp:53): 3` + **Xid 43** (GPU0 11:50:16, GPU1 11:54:32) |
| `probe-gpu0.log` | staged A/B/C/D with tiny GEMM (E=2) | FAIL at JIT kernel load/launch — `driver::lazy_cuKernelGetFunction … CUDA error 719` |
| `probe-gpu0-canonical.log` | canonical container flags (`--init --cap-add SYS_PTRACE apparmor=unconfined --shm-size 16g`) | FAIL identically → container env ruled out |
| `probe2-gpu0.log` | driver-API NVRTC PTX load+launch / cupy / precompiled deep_gemm transform | **ALL OK** → GPU + driver-API module loading healthy |
| `probe2-lb-gpu0.log` | `CUDA_LAUNCH_BLOCKING=1` | true first fault = `lazy_cuLaunchKernelEx` → **719** at the JIT kernel launch |
| `probe2 + DG_USE_PYTORCH_CUBLASLT_HANDLE=1` | bypass deep_gemm's self-managed cuBLASLt handle | cuBLASLt error gone, 719 remains → cuBLASLt init is a secondary symptom |
| `probe3-gpu0.log` / `probe3-numa-gpu0.log` | server's exact cached config (E=384, M_sum=768 → cache hit `a62c5d4b…`); numactl `--cpunodebind=3 --preferred=3` | FAIL both → kernel config + NUMA affinity ruled out |
| `probe4-gpu0.log` | other deep_gemm JIT kernels (fp8 dense/grouped, tf32 prenorm) | sticky 719 appears even behind a host-side layout assert → deep_gemm first-use GPU path faults |

5. **Decision-critical check — canonical restore**: relaunched the UNCHANGED proven recipe
   (R-117). Model load, **DeepGEMM JIT kernel launches (graph capture PIECEWISE 7/7 + FULL 5/5 +
   decoder-replay 6/6), KV init, HTTP, smokes all PASSED** → the GPU is healthy; the failure is
   specific to fresh probe-container processes, not to the serve container or the P2 patch.

## Failure signature (exact)

```
RuntimeError: Panic error (third-party/deep_jit/include/deep_jit/backend/cuda/driver.hpp:52):
  driver::lazy_cuLaunchKernelEx(...) failed with CUDA error 719 (CUDA_ERROR_LAUNCH_FAILED)
  ... at deep_gemm::SM120FP8FP4Gemm1D1DRuntime::compile_and_launch (sm120_fp8_fp4_gemm_1d1d.hpp:106)
# variant seen when runtime init runs first:
RuntimeError: cuBLASLt error (csrc/runtime/runtime.hpp:53): 3 (the resource allocation failed)
# klog, once per failing process:
NVRM: Xid (PCI:0000:01:00|45:00): 43, pid=<python3>, channel 0x00000002
```
Sticky: `cuCtxSynchronize` → `CUDA_ERROR_LAUNCH_FAILED (719)` for the rest of the process.

## What the failing vs working kernel configs look like

Fresh-compiled (faulting) vs server-cached (working) `sm120_fp8_fp4_gemm_1d1d` instantiations
(`probe-fresh-compiled-kernel.cu` vs `server-cached-kernel-a62c5d4b.cu`): the deep_gemm heuristic
picked **BLOCK_N=64, stages=3** for the probe's tiny shape vs the server's **BLOCK_N=128,
stages=2** — but the server's own cached config ALSO faults in a probe container (probe3), so the
config is not the differentiator; the serve-container environment is (unresolved: first suspects
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — set by the serve container, absent from every
probe; testing it requires stopping :8094 again, not done in this window).

## Xids this boot

All 10 Xid 43 events (12-18 11:50→12:34) are from this window's probe/selftest `python3`
processes, one per failing container run. Zero Xids from the restore's serve container. No EDAC
CE/UE delta (0/0). No host reset. Classification per AGENTS §10: **Class 1 software**
(deep_gemm JIT launch path in bare containers on this driver/image combination) — not hardware
(no CEs, host up, both cards otherwise fully functional via torch/cuBLASLt/driver-API paths).

## Left for the parent to decide

- Re-run the P2.2 selftest with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (and/or
  inside a serve-style container) in a future window — one env var, likely unblocks the gate.
- Whether to file the deep_gemm probe-container JIT-launch fault upstream (vllm#…/deep_gemm)
  with the evidence here.
- The P2 fork (`recipe/serve-deepseek-v41-flash-p2.sh`) remains untested — the staging patch
  itself is NOT implicated by any evidence from this window.

---

# Window 2 — 2026-12-18 13:08→14:40 (R-118/R-119): selftest env retry + fork A/B

## 1. Selftest env retry — hypothesis FALSIFIED

`p2_staging_selftest_run.sh` gained `--mode` (expandable | canonical | bare):

| Mode | Env/flags | Result |
|---|---|---|
| `expandable` | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | **FAIL — same `cuBLASLt error (runtime.hpp:53): 3`** (`selftest-gpu0-expandable.log`) |
| `canonical` | + `--init --shm-size 16g --cap-add SYS_PTRACE` apparmor/seccomp unconfined, `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `NCCL_P2P_DISABLE=0` | **FAIL — identical** (`selftest-gpu0-canonical.log`) |

→ The bare-container DeepGEMM JIT-launch fault is NOT allocator-env-dependent. The R-117
serve container remains the only observed context where these JIT kernels launch. (2 more
Xid 43s, still only ever from probe `python3` processes — 14 total this boot, 0 from any serve.)

## 2. Fork run 1 — staging engaged, then a patch layout bug (documented, fixed)

The fork (serve-shaped container) launched the DeepGEMM JIT stack **fine** — the staging gate
engaged exactly as designed:

```
P2_STAGING: allocated staging buffers device=cuda:0 slots=72 bytes=0.630 GiB ...
P2_STAGING: staging active rows=2 topk=6 slots=12 M_sum 1536->1536 ...
P2_STAGING: gate check rows=2 ... is_uva=True expert_map=False meta=False can=True marker=True
```
(`is_uva=False can=False` lines are the 13 GPU-resident MoE layers — the gate correctly
skips them; 27 offloaded layers stage. This is expected, not a marker failure.)

Then it died at `layout.hpp:124: sf.stride(-3) == sf.stride(-1) * sf.size(-1)` — the patch
allocated the staging SCALE buffers contiguous `(72, 2304, 40)` (strides `(92160, 40, 1)`)
while DeepGEMM's 1d1d kernel requires the source's **TMA-aligned N-major layout**
(strides `(92160, 1, 2304)`; same assert family as R-116's `layout.hpp:119`). The weight (u8)
buffers were fine. Original patch preserved: `deep_gemm_moe_p2.run1-original.py`.

**Fix (run 2):** staging scale buffers are now allocated flat and viewed with the SOURCE's
strides (`_p2_strided_stage`); `torch.index_select(..., out=strided_view)` writes correctly
into non-contiguous outs (CPU-verified). Same fix applied to the selftest's staged buffers.
Log now prints the strides: `w1s_strides=(92160, 1, 2304) w2s_strides=(46080, 1, 5120)` ✓.

## 3. Fork run 2 — accuracy PERFECT, throughput clearly NEGATIVE

Readbacks (all exact vs canonical): offload 90.7, loading 50.56 GiB, KV 2,445,538 tok / 4.66×,
graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6, staging buffers 0.630 GiB/GPU,
GPU 62,970 MiB/card (margin **10.20 GiB** = canonical 10.84 − 0.64 staging, matching the
predicted ~0.66 GiB), Shmem 608 GiB, 0 CE, 0 Xid, loopback-only :8195 (access log 100% local).

**Accuracy gate (recipe/experiments/p2_accuracy_gate.py → patched-accuracy.json): PASS with
zero divergence.** Both baseline requests replayed verbatim (temp 0, logprobs, top_logprobs 5,
return_token_ids): `17×23 → '391'` and primes `101, 103, 107` — token_ids **exactly equal**
(17 and 57 tokens), chosen-token logprobs **max abs diff = 0.0** (bit-identical), content
identical. The staged path is numerically exact on the real model.

**Benchmark (recipe/experiments/p2_bench.py, campaign §4 protocol: 384 tok, temp 1.0,
enable_thinking, warmup discarded, windowed /metrics deltas; loopback-only so no external
clients possible):**

| Metric | Baseline R-102/R-105 | P2 fork | Delta |
|---|---|---|---|
| c=1 tok/s | 9.25 | 7.87 / 7.89 / 7.88 (mean **7.88**) | **−14.8 %** |
| c=1 windowed ITL | 103.8 ms | 122.8 ms (tight ±0.05) | **+19.0 ms (+18.3 %)** |
| c=12 aggregate | 17.23 tok/s | 12.82 / 12.70 (mean **12.76**) | **−25.9 %** |
| c=12 windowed ITL | 688.3 ms | 932.8 ms | +244.5 ms (+35.5 %) |
| c=12 per-stream | 1.44 tok/s | 1.07 | −26 % |

All passes finish=length, 384 tok each; passes tight (±0.2 % c=1, ±0.5 % c=12) — the
regression is real and large.

**Mechanism (why it loses; consistent with R-113/R-114 numbers):** `torch.index_select`
gathers FROM the UVA-mapped host memory — it pays the same UVA/PCIe read the in-kernel path
pays, then ADDS an HBM write pass, a second read of the same bytes in the GEMM, and extra
kernel launches. Staged ≈ 58.6 MB/22.9 GB/s (R-114 UVA kernel-read rate) ≈ 2.6 ms + HBM
GEMM ≈ 1.5 ms ≈ 4.1 ms/layer vs in-kernel UVA GEMM 3.49 ms (R-113) — matches the measured
+0.68 ms/layer at c=1. At c=12 the patch stages rows×topk entries **with duplicates**
(up to 72 slots vs ≤ ~48 unique experts), roughly doubling the copied bytes and amplifying
the loss.

**VERDICT: P2 option (i) "packed/copy-then-compute staging via index_select" is FALSIFIED —
accuracy-exact but −15 %/−26 % throughput.** Success gate (≥10 % single-stream, no c=12
regression) fails. Do not promote. The negative is decision-shaping: the UVA in-kernel
consumption is already faster than staging round-trips at these shapes; P2 should pivot to
option (ii) expert-aware side-stream PREFETCH (overlap, not copy-then-compute) or the P1
whole-layer residency fallback (plan §5 step 6).

## 4. Restore (R-119)

Canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy: `/v1/models`
max_model_len 524288, smoke `17×23 → '391'`, readbacks 90.7 / 50.56 GiB / KV 2,445,538 / 4.66×,
margin **10.84 GiB/card** (62,318 MiB), Shmem 608 GiB, caps 250 W, EDAC 0, 0 new Xids,
mounts = model + vllm-cache only, 0 `VLLM_P2_*` env, access log local-only. :8094 serving.

---

# Window 3 — 2026-12-18 16:02→16:53 (R-120/R-121): vectorized copy (flat_i64) — c=1 +33 %, c=12 −26 %

## 1. Copybench (P2.2b, no DeepGEMM import — no 719/Xid)

`copybench-gpu0.{json,log}` — exact-shape sources, correctness spot-check flat_i32/flat_i64 = True:

| method | slots=6 (c=1) | slots=72 (c=12) |
|---|---|---|
| stride (run-2 path) | 3.9905 ms / 14.13 GB/s | 26.4665 ms / 25.57 GB/s |
| flat_i32 | 2.2100 / 25.52 | 26.4725 / 25.57 |
| **flat_i64** | **2.2064 / 25.56** | 26.4758 / 25.56 |
| slice_copy (DMA ref) | 2.0405 / 27.64 | 24.4456 / 27.69 |
| bulk_ref (ceiling) | 2.0128 / 28.02 | — |

flat_i64 = 1.81× stride at slots=6 (91 % of bulk DMA) — gate PASSED → fork with
`P2_COPY_MODE=flat_i64`. At slots=72 every index_select variant converges at ~25.6 GB/s:
bandwidth-bound on **duplicated** expert bytes (72 slots × 8.85 MB = 637 MB vs ~48-unique
union ≈ 425 MB). slice_copy (24.4 ms / 27.69 GB/s) quantifies the dedup headroom.

## 2. Fork run 3 (flat_i64) — accuracy exact, c=1 big win, c=12 unchanged-negative

- `P2_STAGING: allocated staging buffers ... copy_mode=flat_i64 modes=w1:flat_i64
  w1s:flat_i64 w2:flat_i64 w2s:flat_i64 ... strides=w1s(92160, 1, 2304) w2s(46080, 1, 5120)`
  — all four vectorized, no stride fallback; prefill batches (rows=8192) correctly rejected.
- Readbacks exact (90.7 / 50.56 GiB / KV 2,445,538 / 4.66× / graphs 7-5-6 / margin 10.20 GiB),
  0 CE, 0 Xid, loopback-only.
- **Accuracy gate: PASS, zero divergence again** (token_ids exactly equal, logprob diff 0.0).
- **Benchmark: c=1 12.30 tok/s / 76.7 ms (+33.0 % vs 9.25 / 103.8); c=12 12.71 tok/s /
  935.9 ms (−26.2 % vs 17.23 / 688.3, unchanged from run-2 — as copybench predicted).**

## 3. Decision left with the parent

Not promotable as-is (c=12 regression). Quantified next lever: **unique-expert dedup + id
remap** — staged bytes drop to the ~425 MB union → ≤24.4 ms/layer at 27.69 GB/s vs the UVA
path's ~25.5 ms/layer ⇒ c=12 could flip positive; c=1 unchanged. Alternative: ship flat_i64
as a single-stream-optimized profile only if a −26 % aggregate regression is acceptable.

## 4. Restore (R-121)

Canonical proven recipe relaunched UNCHANGED: `/v1/models` 524288, smoke `391`, readbacks
90.7 / 50.56 GiB / KV 2,445,538 / 4.66×, margin 10.84 GiB, Shmem 608 GiB, 250 W, EDAC 0,
0 new Xids, no P2 mount/env, access log local-only. :8094 serving.

---

# Window 4 — 2026-12-18 18:13→18:54 (R-122/R-123): Triton dedup + vectorized copy — BOTH gates MET

## 1. Dedup microbench (`dedupbench-gpu0.{json,log}` — bare-container safe, CPU-reference verified)

| set | U/S | copy | dedup | all | GB/s |
|---|---|---|---|---|---|
| slots6_unique | 6/6 | 2.21 ms | 0.028 | 2.21 ms | 25.57 (53.8 MiB) |
| slots72_uniform | 62/72 | 22.70 ms | 0.028 | 22.71 ms | 25.67 (555.8 MiB) |
| slots72_skew48 | 48/72 | **17.58 ms** | 0.027 | 17.59 ms | 25.66 (430.3 MiB) |
| pad_mixed (−1s) | 3/6 | 1.11 ms | 0.027 | 1.12 ms | 25.46 (26.9 MiB) |

`dedup_ok=True` + `copy_ok=True` on every set (incl. −1 padding and duplicates); BLOCK
1024/2048/4096/8192 tied ±0.1 % → 4096; all ≥22 GB/s → fork gate PASSED.

## 2. Fork run 4 (flat_i64 + `VLLM_P2_DEDUP=1`, block=4096) — accuracy exact, BOTH gates MET

- Logs: `prewarmed triton dedup/copy kernels ... block=4096` (profile_run, pre-capture);
  `allocated staging buffers ... copy_mode=flat_i64 modes=w1:flat_i64 w1s:flat_i64
  w2:flat_i64 w2s:flat_i64`; `dedup copy path active slots=48/24 topk=6 block=4096`;
  `staging active rows=8/4 ...`; `gate check ... is_uva=True marker=True can=True` on the
  27 offloaded layers; prefill rows=8192 → can=False.
- Readbacks exact (90.7 / 50.56 GiB / KV 2,445,538 / 4.66× / graphs 7-5-6 / margin 10.20 GiB),
  0 CE, 0 Xid, loopback-only, 0 external clients.
- **Accuracy gate (`patched-accuracy-dedup.json`): PASS, ZERO divergence** — third consecutive
  implementation (stride → flat_i64 → +dedup) with token_ids exact and logprob diff 0.0.
- **Benchmark: c=1 12.19 tok/s / 77.7 ms (+31.8 % vs baseline; dedup-neutral at U=6);
  c=12 24.38 tok/s / 481.7 ms (+41.5 % vs baseline 17.23/688.3; +91.7 % vs run-3).**

| | baseline | run-2 (stride) | run-3 (flat) | **run-4 (dedup)** |
|---|---|---|---|---|
| c=1 tok/s | 9.25 | 7.88 | 12.30 | **12.19** |
| c=1 ITL | 103.8 ms | 122.8 | 76.7 | **77.7** |
| c=12 aggregate | 17.23 | 12.76 | 12.71 | **24.38** |
| c=12 ITL | 688.3 ms | 935.9 | 935.9 | **481.7** |

## 3. Promotion caveat (for the parent)

The c=12 gain scales with the routing-union size: bench hit U≈48 (skew48-like). The
copybench uniform-U=62 case predicts ~+22 % aggregate (still a win). Re-check real-workload
unions with the routing-skew probe (plan §5 step 4) before quoting a single number.

## 4. Restore (R-123)

Canonical proven recipe relaunched UNCHANGED: `/v1/models` 524288, smoke `391`, readbacks
90.7 / 50.56 GiB / KV 2,445,538 / 4.66×, margin 10.84 GiB, Shmem 608 GiB, 250 W, EDAC 0,
0 new Xids, no P2 mount/env, access log local-only. :8094 serving.



