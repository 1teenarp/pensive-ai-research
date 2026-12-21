# P2.8/P1 — boundary-aware offload cap + KV arena squeeze (DeepSeek-V4.1-Flash-1214, TP2)

Date: 2026-12-19 23:00 → 2026-12-20 02:00 local. Author: `dsv41-throughput-tester` subagent
(parent-assigned P2.8/P1 procedure; one variable per attempt; canonical launcher untouched, env
overrides only; loopback `127.0.0.1:8096`, distinct NAME per attempt; dev-copy MODEL
`/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214` — verified 48/48 shards, sizes = ZFS archive
exactly, md5 sampled first/middle/last `f9fa4e72…`, `cf8a7894…`, `010b4f96…`).

## Baseline & attempts

| Run | ONE variable | offload GiB/wkr | loading GiB | KV tok (=× @512K) | graphs | c=1 tok/s (ITL ms) | c=12 tok/s (ITL ms) | margin pre-deep | margin post-deep | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| **R-124/R-130 baseline** (canonical) | — | 90.7 | 50.56 | 2,445,538 (4.66×) | 7/5/6 | 12.20 (77.8) | 23.54 (497.7) [R-122 2-pass 24.38/481.7] | 10.20 | 9.19 (post-sweep) | proven |
| **R-131 · P2.8a** | KV arena 6→**4 GiB** | 90.7 | 50.56 | 1,630,343 (3.11×) | 7/5/6 | 12.21/12.22 (77.5) | 24.48/24.91 mean 24.70 (481.2/473.1) | **12.21** | — | NEUTRAL (as designed); setup rung MET |
| **R-132 · P2.8b** | cap 90→**87.374** | **87.41** = 26×3.36181640625 | **53.86** (+3.296) | 1,630,343 (3.11×) | 7/5/6 | **12.57/12.58/12.58 (75.5)** | **25.21/24.71/24.93 mean 24.95 (467.7–474.2)** | **8.51** | **6.04** | **WIN — all gates PASS; promotion candidate** |
| **R-133 · P2.8c** | KV arena 4→**3 GiB** | 87.41 | 53.86 | **1,222,746 (2.33×)** | 7/5/6 | 12.57/12.56 (75.5/75.6) | 24.95/24.69 mean 24.82 (472.3/477.8) | **9.51** | — | NEUTRAL; ≥2× KV gate PASS |
| **R-134 · P2.8d** | cap 87.374→**84.012** | **84.05** = 25×3.36181640625 | **57.22** (+3.3618) | 1,222,746 (2.33×) | 7/5/6 | **12.99/13.00 (72.9)** | **25.46/24.94 mean 25.20 (463.0/473.1)** | 6.28 | **4.00 — GATE FAIL (<5)** | throughput WIN, **NOT promotable** under the watch rule |
| **R-135 · restore** | none (canonical defaults) | 90.7 | 50.56 | 2,445,538 (4.66×) | 7/5/6 | smoke 391 ✓ | — | **10.20** | — | canonical serving :8094 |

Deltas vs R-124 baseline (c=1): **P2.8b +3.0 %** (12.20→12.58; predicted +3.3 %/layer), **P2.8d +6.6 %**
(→13.00). c=12: P2.8b **+6.0 %** vs R-124 single-pass (24.95 vs 23.54; +1.5 % vs the R-122 2-pass mean
24.38), P2.8d **+7.1 %** (25.20). Per-layer marginal rate confirmed ≈ +3.0–3.5 % single per whole host
layer moved resident (parent model: copy 2.44 ms + GEMM 0.07 ms ≈ +3.3 %).

## Boundary mechanism (verified twice, exact)

`UVAOffloader._maybe_offload_to_cpu` checks the cap BEFORE each whole param and commits whole params,
so the committed total is the **first prefix-sum ≥ cap** — the readback always lands *on or just
above* the boundary. Two exact landings this window:
- cap **87.374** → offload **87.41** = 26 × 3.36181640625 (layers 0–25 host, **layer 26 fully
  resident**); loading +3.296 = layer26 w1+w1s+w2 (its w2s was already GPU-resident at cap-90:
  90.703125 = 26 full + w1+w1s+w2).
- cap **84.012** → offload **84.05** = 25 × 3.36181640625 (layers 0–24 host, **layers 25+26
  resident**); loading +3.3618 = layer25 whole.

Per-rank host-MoE layer tensors: w1 2.109375 · w1s 0.1318359375 · w2 1.0546875 · w2s 0.06591796875
GiB = 3.36181640625 GiB/layer. Serving logs show the resident layer as `gate check … is_uva=False
can=False marker=None` vs `is_uva=True can=True marker=True` for host layers.

## Margin arithmetic (the binding constraint)

Deep-ctx workspace is a fixed **~2.5 GiB/card** tax (b: 64,698→67,230 MiB = +2.47; d: 66,986→69,318
= +2.33) on top of any bench-sweep KV growth. The ≥5 GiB post-deep watch rule therefore caps the
ladder: arena 4 + one resident layer (b) leaves 6.04 GiB ✓; arena 3 + two resident layers (d) leaves
4.00 GiB ✗ — **the second layer does not fit inside the watch rule at arena 3.**

## Accuracy & safety

- Smokes: `17×23 → '391'` finish=stop on every rung + restore; tool smoke
  `get_weather({"location":"San Francisco"})` finish=`tool_calls` exact on b + restore.
- Deep probes (306,875-tok needle prompt, `e2-deep-probe.py`): b prefill 1.134 ms/tok / ITL 75.8,
  d 1.125 ms/tok / ITL 73.4 (= short-ctx), both needles `ZR-1-5540-FOXTROT` / `WR-7-3328-LIMA`
  verbatim, 0 preemptions, finish=stop — deep-ctx behavior unchanged at every rung.
- EDAC mc0 CE=1/UE=0 **0 new** across the whole window; **0 Xids** in the kernel log since 23:00;
  capture klog fresh; power caps 250 W read back throughout.
- Access logs: 172.17.0.1 only on every container (0 non-local IPs; the two 100.75.31.117 lines in
  the pre-window canonical log were `GET /v1/models` at 18:32 — no generation traffic).
- Teardowns: all four via the R-088b pattern (rm -f silent fail → kill "no exit event" → exit 137 @
  75–85 s → rm; GPUs 2 MiB + Shmem <11 MB verified before each relaunch).
- **Watch item:** transient `expandable_segments: memory mapping failed with OOM … (free: 19.8 MiB)`
  allocator warnings during profile_run — count 0→2→2→4 across a/b/c/d (all retried and completed;
  capture + serving unaffected). Rising count with shrinking margin — at margin <5 GiB this class
  may stop being benign; one more reason the d rung stays unpromoted.

## Files

- `pre-window/` — canonical R-130 snapshot: docker inspect, logs (readback extracts), nvidia-smi,
  meminfo, EDAC, access-log audit, worker numa_maps, cgroup numa_stat.
- `p28a/…p28d/` — per-attempt: docker logs (full), docker inspect, launch readback lines, bench JSON
  (`p28{a,b,c,d}-knee.json` at this level), deep-probe JSONs (`p28b/`, `p28d/`), nvidia-smi
  pre/post-deep, meminfo, memsample tails, run-log snapshots, access audits, EDAC.
- `restore/` — canonical relaunch verification: logs, readbacks, /v1/models, binds/env/port,
  smokes, EDAC, access audit, worker numa_maps, cgroup shmem.
- Bench harness: `recipe/experiments/p2_bench.py` (parent-authored, unmodified). Deep probe:
  `/tmp/opencode/e2-deep-probe.py` (parent-authored, unmodified).

## RUN-LOG entries

R-131 (P2.8a) · R-132 (P2.8b) · R-133 (P2.8c) · R-134 (P2.8d, gate FAIL) · R-135 (restore).

## Recommendation to parent

**Promote P2.8b** (arena 4 GiB + boundary cap 87.374): +3.0 % single / +6.0 % aggregate vs R-124
single-pass, boundary-exact readback, post-deep margin 6.04 GiB ≥ 5 watch, accuracy smokes exact.
P2.8d delivers +6.6 %/+7.1 % but breaches the watch rule (4.00 GiB post-deep) — do not promote
unless the user accepts a thinner margin. If promoted, P2.7 (dynamic delta-cache) inherits the b
margin, not the d one.
