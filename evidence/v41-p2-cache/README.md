# P2.7 — dynamic LFU expert-cache window (R-137) + canonical restore (R-138)

Date: 2026-12-20 05:54→06:46 local. Author: `dsv41-throughput-tester` subagent (parent task
steps 1–10). Canonical artifacts untouched; the fork launcher/overlay/gates are parent-authored
artifacts used unmodified.

## One variable (P2)

Per-host-layer persistent GPU **LFU expert cache, `P2_CACHE_SLOTS=4`** (overlay
`recipe/experiments/deep_gemm_moe_p27.py`, bind-mounted over vLLM `deep_gemm_moe.py`):
K=4 experts × 35.9 MiB × 26 host layers = **0.91 GiB/rank**; cache hits are gathered from HBM
staging instead of UVA host reads; graph-safe Triton kernels, no host sync. Funded by
`KV_CACHE_MEMORY_BYTES` 4→**3 GiB** (arena-3 neutrality established separately in R-133, so the
measured delta is attributable to the cache). Fork identity `deepseek-v41-flash-p27-serve`,
loopback `127.0.0.1:8197`, dev-copy MODEL, every other flag canonical P2.8b (R-136).

## Timeline

| t (local) | event |
|---|---|
| 05:54–05:57 | preflight (host up 5d13h, iommu=pt, EDAC mc0 CE=1/UE=0, 14 Xids all Dec-18 probes, Shmem 595.6 GiB, capture klog fresh) + canonical :8094 health (readbacks exact R-136, access log local-only, 0 in-flight) |
| 05:56 | long-gate baseline captured from :8094 (`baseline-long.json`, 256 tok, finish=length) |
| 05:57 | canonical snapshot (`runlog-snapshot-canonical-pre.md`) |
| 05:58→06:00 | canonical teardown (R-088b: launcher `--stop` internal `docker rm -f` errored while the SIGKILL landed → exit 137 @ ~75 s; GPUs 2 MiB + Shmem 6.9 MB verified) |
| 06:00:25 | fork launched (all §11 gates armed; `cache_slots=4`, arena 3 GiB) |
| 06:12 | READY on :8197; launch verification exact (see below) |
| 06:13–06:15 | smokes + broad gate + long gate — all PASS |
| 06:15–06:21 | bench c=1/c=12 × 2 passes |
| 06:21–06:28 | deep probe 306,875 tok |
| 06:29–06:30 | numa_maps + snapshot |
| 06:30→06:31 | fork teardown (R-088b; exit 137; GPUs 2 MiB + Shmem 6.8 MB) |
| 06:32→06:46 | canonical restore + verification + smokes — exact vs R-136 |

## Launch readbacks (fork, all exact vs prediction)

- offload **87.41**/wkr, loading **53.86 GiB** (367.1/536.8 s per rank) — placement untouched
- KV **1,222,746 tok = 2.33×** @512K (≥2× gate PASS; predicted)
- staging 0.630 GiB flat_i64, strides w1s(92160,1,2304)/w2s(46080,1,5120)
- prewarm `cache_slots=4`; **exactly 26 per-rank `allocated P2.7 cache state … K=4 … 35.9 MiB/layer`
  lines** (layers=1→26 monotonic, 52 total = 0.91 GiB/rank, **no state-key churn**)
- graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6
- numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--preferred=3`/`--preferred=2`);
  `numa_maps` TP0 `prefer:3` (N3=39.5 GiB of 46.1 mapped), TP1 `prefer:2` (ghost-dominated, R-103)
- cgroup shmem N0 216.4 / N1 0.007 / N2 254.9 / N3 168.2 GB = 639.5 GB ≈ 595.6 GiB (canonical-equal)
- margin **8.98 GiB** launch (64,222 MiB) → 7.89 post-bench → **6.14 post-deep** (≥5 watch PASS; canonical 6.04)

## Bench (`p2_bench.py --port 8197 --levels 1,12 --passes 2`; warmup discarded; windowed /metrics)

| Level | P2.7 fork | Canonical R-136 | Δ |
|---|---|---|---|
| c=1 | **14.66 / 14.85 tok/s (mean 14.76)**, ITL 64.1 / 63.3 ms | 12.58 tok/s, ITL 75.5 ms | **+17.3 %** |
| c=12 | **26.99 / 26.62 tok/s (mean 26.81)**, ITL 433.0 / 442.5 ms | 24.95 mean, ITL ~467–474 | **+7.5 %** |

All passes finish=length at 384 tok; metrics-aggregate == client-aggregate.
Vs the R-133 arena-3-only control (12.57 / 24.82) the cache alone is +17.4 % c=1 / +8.0 % c=12.

## Accuracy gates (all zero-divergence)

- smoke `17×23 → '391'` finish=stop; tool `get_weather({"location":"San Francisco"})` finish=tool_calls
- **broad gate 6/6 PASS** (`p27_accuracy_gate.py` vs `evidence/v41-p2-staging/baseline-accuracy-broad.json`):
  token_ids exact ×6, max logprob diffs 0/0/0/9.54e-7/5.05e-5 (one-ULP class), content/reasoning/tool_calls/finish exact
- **long gate PASS** (`p27_long_gate.py`): 256-tok deterministic essay (thinking ON, cache hit/eviction
  stress) captured from :8094 BEFORE teardown → replayed on fork: **256/256 token_ids exact,
  max logprob diff 0.0**, content/reasoning/finish exact
- deep probe: 306,875 tok, prefill 1.132 ms/tok (linear), deep ITL 71.2 ms, both needles verbatim, 0 preemptions

## Health / host

- 0 new Xids, EDAC mc0 CE=1/UE=0 (0 new), capture klog fresh throughout, caps 250 W
- 2 transient `expandable_segments` OOM-retry warnings during profile_run only (same class/count as R-132/R-136)
- access log local-only (127.0.0.1/172.17.0.1); zero external tailnet clients in any window

## Files

| file | what |
|---|---|
| `baseline-long.json` | 256-tok deterministic baseline from :8094 (pre-teardown) |
| `patched-long.json` | fork replay + comparison (LONG GATE: PASS) |
| `patched-accuracy-broad.json` | broad 6/6 gate detail |
| `p27-knee.json` | bench passes (c=1/c=12 × 2) |
| `p27-deep-probe.json` | deep probe result |
| `p27-docker-logs.txt` / `p27-inspect.json` | full fork logs + inspect (pre-teardown) |
| `p27-memsample.log` | 5 s MemAvailable/Shmem ramp |
| `numa_maps_tp0.txt` / `numa_maps_tp1.txt` | worker NUMA maps (TP0 prefer:3, TP1 prefer:2) |
| `runlog-snapshot-canonical-pre.md` / `runlog-snapshot-p27.md` / `runlog-snapshot-restore.md` | run-log.sh machine-readable snapshots |

## Verdict

**PASS — promotion candidate.** c=1 +17.3 % (≥10 % gate), c=12 +7.5 % (no regression), accuracy
bit-exact on every gate, margin 6.14 GiB post-deep (≥5 watch). Parent decides promotion; if promoted,
K=8 (+0.91 GiB/rank) would land post-deep margin ~5.2 GiB on arena 3 (razor-thin) and fails on arena 4 —
not recommended without new margin. RUN-LOG entries: R-137 (attempt), R-138 (restore).
