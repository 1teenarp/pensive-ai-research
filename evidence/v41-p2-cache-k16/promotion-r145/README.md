# R-145 — P2.7b PROMOTION VALIDATION (canonical relaunch on the promoted defaults), 2026-12-21

Parent-assigned validation (R-139 precedent): relaunch canonical `deepseek-v41-flash-serve`
`:8094` on the parent-promoted launcher defaults — auto `CPU_OFFLOAD_GB` TP2 **90.735**
(27 full host layers 0–26 = 90.769 GiB/wkr) + `P2_CACHE_SLOTS` **16** (27×16×8.96 MiB =
3.78 GiB/rank) + arena 3 GiB / KV 2.33× unchanged + p27 overlay — with **NO test env
overrides** (only `MODEL=` dev-copy), verify every readback vs R-143/R-142, run the promotion
battery, and leave the new canonical serving. Author: `dsv41-throughput-tester` subagent.
Canonical launcher/docs untouched (parent owns promotion + docs). RUN-LOG: **R-145**.

## Timeline

| When (local) | Event |
|---|---|
| 11:07–11:24 | Preflight on the OLD-defaults canonical (P2.7 K=4, R-144 state): `/v1/models` 524288 ✓, EDAC mc0 CE=1/UE=0 (0 new), 14 Xids = boot baseline, klog fresh, caps 250 W, host up (boot 2026-12-14 unchanged), dev-copy re-verified (48/48 shards, config+index sha256 = ZFS source). One parent-generation request in flight (15 tok/s decode, 172.17.0.1) — dies with the container per the designed parent-survives-reload workflow (noted in R-145). Pre-stop snapshot saved. |
| 11:24:56–11:26:39 | Teardown R-088b: `--stop` rm -f silent fail → `docker kill` "no exit event" → **exit 137 @ ~65 s** → second `--stop` removed the exited container. GPUs **2 MiB**, Shmem **15.8 MB**, MemAvail ~954 GiB verified before relaunch. |
| 11:27:07 | Launch on promoted defaults (console below). Sampler armed, capture/EDAC already up, NUMA guard probed (all GPU-local nodes have memory → CUMEM_HOST default), drop_caches root-gated (warn, continuing). |
| 11:40:06 | **READY** (~13 min load; weights 423.2 s TP0 / 562.5 s TP1). |
| 11:40–11:44 | Readbacks (P4) — all exact (table below). |
| 11:44–11:47 | Smokes + broad gate + long gate (quiesce-checked pre-capture). |
| 11:47–11:51 | Confirmation bench (c=1, c=12) + labelled c=1 repeat. |
| 11:51–11:55 | Post-bench health + records. **Server LEFT RUNNING on :8094.** |

## Launch-console + container proof (the defaults carried the config — no env overrides)

```
auto-resolved CPU_OFFLOAD_GB=90.735 per worker (TP=2, ~181.470 GB host total)
explicit KV arena: --kv-cache-memory-bytes 3221225472 (~3 GiB)
P2 expert staging ENABLED (patch=…/deep_gemm_moe_p27.py … cache_slots=16)
```
`docker inspect`: args `--cpu-offload-gb 90.735 --kv-cache-memory-bytes 3221225472
--max-model-len 524288 --max-num-seqs 12 --cpu-offload-params experts` · env
`VLLM_P2_CACHE_SLOTS=16` (+ P2 knobs) · mounts = **dev-copy model + vllm-cache + p27
overlay only** · `restart: no`.

## Readbacks vs R-143/R-142 expectations

| Readback | Expected (R-143) | R-145 measured | Verdict |
|---|---|---|---|
| `Total CPU offloaded parameters` /wkr | 90.77 (27×3.36181640625) | **90.77 both ranks** | ✓ exact |
| `Model loading took` | ~50.50 GiB | **50.5 GiB** (423.2/562.5 s) | ✓ |
| KV cache | 1,222,746 tok = 2.33× @524288 | **1,222,746 tok = 2.33×** | ✓ |
| prewarm `cache_slots` | 16 | **16** (both ranks) | ✓ |
| per-rank cache-state lines | 27 × `K=16 bytes=143.4 MiB/layer` (54 total, layers 1→27 = 3.78 GiB/rank) | **54 total, all K=16 143.4 MiB/layer, layers 1→27, no churn** | ✓ |
| staging buffers | 0.630 GiB flat_i64 strides w1s(92160,1,2304) w2s(46080,1,5120) | **exact** | ✓ |
| graphs PIECEWISE / FULL / decoder-replay | 7/7, 5/5, 6/6 (×2 ranks) | **7/7, 5/5, 6/6 (×2 ranks)** | ✓ |
| numactl | engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2` | **canonical** | ✓ |
| VRAM/card at launch → margin | 63,794 MiB → 9.40 GiB | **63,794 MiB → 9.40 GiB (byte-identical)** | ✓ |
| caps | 250 W | **250 W both** (launch `-pl` root-gated warn as always; setting persists) | ✓ |
| `expandable_segments` retries | 2 (same class/count) | **2** (one per rank, load-time only) | ✓ |
| EDAC / Xids | CE=1/UE=0 (0 new); 14 boot Xids | **CE=1/UE=0 (0 new); 14 (0 new)** | ✓ |
| Shmem / MemAvail | 608.3 GiB / ~346 | **608 GiB / 333–347 GiB** | ✓ |
| cgroup shmem per-node | N0 241.6/N1 9.4/N2 239.9/N3 162.3 GB = 608.2 GiB | **N0 243.4/N1 7.2/N2 240.5/N3 162.0 GB = 608.4 GiB** | ✓ |
| numa_maps | TP0 prefer:3 local-dominant; TP1 prefer:2 | **TP0 prefer:3 N3=152.9 GiB mapped-local-dominant (N0 45.1); TP1 prefer:2, RSS 26.3 GiB mostly ghost pages (N0 22.9 mapped)** — pre-bench capture point; R-143's post-bench figures (TP0 N3=38.1/TP1 N2=24.0) differ by lifecycle state, not config | ✓ (policy lines canonical) |
| access log | local-only | **40 lines, all 172.17.0.1** | ✓ |
| preemptions | 0 | **0** | ✓ |
| klog | fresh | **fresh (age 0–1 s at every check)** | ✓ |

## Battery

| Gate | Result |
|---|---|
| Smoke `17*23` | **PASS** — content `'391'`, finish=stop, 16 tok (reasoning isolated) |
| Smoke tool call | **PASS** — finish=`tool_calls`, `get_weather({"location": "San Francisco"})` name+arguments exact |
| Broad accuracy gate (`p27_accuracy_gate.py` vs `evidence/v41-p2-staging/baseline-accuracy-broad.json`) | **PASS 6/6 token_ids exact**; max chosen-token logprob diff **2.38e-07** (one-ULP class, long_needle); content/reasoning/tool_calls/finish exact on all 6 |
| Long gate (`p27_long_gate.py compare` vs the VALID R-137-era chain `evidence/v41-p2-cache/baseline-long.json`; quiesce-checked `running=0/waiting=0` immediately pre-capture per R-144 lesson) | **PASS — 256/256 token_ids exact, max logprob diff 0.0**; content/reasoning/finish equal |
| Confirmation bench (`p2_bench.py --levels 1,12 --passes 1`, warmup discarded, windowed /metrics) | **c=1 18.12 tok/s / ITL 50.9 ms** (first pass; labelled repeat **18.91/48.6** → mean **18.52**, in-band vs parent band 18.4–18.8 on the mean) · **c=12 31.65 tok/s / ITL 366.7 ms** (in the 31.5–32.0 band) — metrics==client aggregate |
| Post-bench margin | **8.35 GiB/card (64,864 MiB)** ≥ 5 GiB watch PASS |
| Deep probe | skipped per parent (R-143's 7.00 GiB post-deep inherited on the identical config) |

### Bench vs prior points

| Point | c=1 tok/s / ITL | c=12 tok/s / ITL |
|---|---|---|
| R-139 canonical K=4 (old default) | 14.89 / 63.0 ms | 26.82 / 438.9 ms |
| R-142 control (cap 90.735, K=4) | 14.37 / 65.4 ms | 25.97 / 452.0 ms |
| R-143 fork K=16 (promotion candidate) | 18.61 mean / 49.45 ms | 31.79 mean / 368.7 ms |
| **R-145 canonical K=16 (this validation)** | **18.12 / 50.9 (repeat 18.91 / 48.6; mean 18.52)** | **31.65 / 366.7 ms** |

The promoted config's throughput survives the canonical relaunch: **c=1 +24 % and c=12 +18 %
vs the old K=4 canonical** (R-139), matching R-143's fork numbers within the single-pass
spread.

## Anomalies / notes for the parent (non-blocking)

1. **c=1 single-pass spread is wider at K=16** (18.12 vs 18.91 = ±2.2 %) than the historical
   ±0.4 % at K=4. The two passes bracket the parent's expected band (18.4–18.8) on the mean.
   Plausible mechanism: LFU hit-state variance across prompt draws [inferred]. c=12 remains
   tight (31.65 vs R-143 mean 31.79 = −0.4 %). If a future comparison hinges on a single c=1
   pass, run 2–3 passes.
2. One **parent-generation request was in flight at stop time** (15 tok/s decode, keep-alive
   client 172.17.0.1). It died with the container — the designed parent-survives-reload
   workflow; recorded for completeness.
3. numa_maps node totals differ from R-143's capture in absolute size (TP0 N3 152.9 vs 38.1
   GiB) — capture-lifecycle difference (this capture ~8 min post-READY pre-bench; R-143's was
   post-bench) and the driver-ghost-page visibility state per R-103; the canonical gate
   strings (policy `prefer:3`/`prefer:2`, numactl lines) match exactly.

## Artifacts

- `r145-launch-console.log` — launch console (defaults proof)
- `r145-docker.log` — full runtime log (readbacks, cache-state lines, graphs, numactl)
- `r145-inspect.json` — container inspect (args/env/mounts/restart policy)
- `patched-accuracy-broad.json` — broad gate result (6/6)
- `patched-long.json` — long-gate compare result (256/256 diff 0.0)
- `r145-knee.json` + `r145-knee-c1-repeat.json` — bench + labelled c=1 repeat
- `r145-worker-numa_maps.txt` — worker policy + per-node mapped totals
- `r145-cgroup-numa_stat.txt` — per-node shmem/anon
- `r145-memsample.log` — 5 s MemAvailable/Shmem for this run window
- `runlog-snapshot-pre-stop.md` — pre-stop snapshot of the old-defaults canonical

## Final state

**`deepseek-v41-flash-serve` UP on 0.0.0.0:8094** with the promoted P2.7b defaults
(cap 90.735 auto / K=16 / arena 3 GiB / p27 overlay / experts / ctx 524288 / seqs 12 /
graphs / parsers), HTTP 200, 0 preemptions, 0 new CE/Xid, klog fresh, access log
local-only. **Left running.**
