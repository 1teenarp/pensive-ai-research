# P2.7b — funded LFU cache-geometry ladder (K=16), 2026-12-21

Parent-assigned two-attempt ladder (ONE variable between attempts) + restore. Author:
`dsv41-throughput-tester` subagent. Fork launcher `recipe/serve-deepseek-v41-flash-p27b.sh`
(parent-authored, unmodified; loopback 127.0.0.1:8199, NAME `deepseek-v41-flash-p27b-serve`,
dev-copy MODEL). Canonical `deepseek-v41-flash-serve` :8094 was snapshotted + torn down
before attempt A (R-088b pattern) and restored after attempt B (R-144).

## Ladder

| Attempt | RUN-LOG | Config (ONE variable each) | Container |
|---|---|---|---|
| reference | R-139/R-141 | canonical P2.7: cap 87.374 (26 host layers 0–25), **K=4**, arena 3 GiB | `deepseek-v41-flash-serve` :8094 |
| A — funding control | **R-142** | cap 87.374→**90.735** (27 host layers 0–26, offload 90.77/wkr, loading 50.5 GiB), K=4 unchanged | `deepseek-v41-flash-p27b-serve` :8199 |
| B — K=16 | **R-143** | `P2_CACHE_SLOTS` 4→**16** (cap 90.735 + everything else identical to A) | `deepseek-v41-flash-p27b-serve` :8199 |
| restore | **R-144** | canonical UNCHANGED from dev-copy | `deepseek-v41-flash-serve` :8094 |

## Launch readbacks (P4)

| Readback | canonical R-139/R-141 | A control (R-142) | B K=16 (R-143) | B predicted |
|---|---|---|---|---|
| `Total CPU offloaded parameters` /wkr | 87.41 | **90.77** (27×3.36181640625) | **90.77** | 90.769 ✓ |
| `Model loading took` GiB | 53.86 | **50.5** (410.0/522.1 s) | **50.5** (448.0/528.4 s) | ~50.50 ✓ |
| KV tokens @ 512K | 1,222,746 = 2.33× | **1,222,746 = 2.33×** | **1,222,746 = 2.33×** | ✓ (arena 3 GiB) |
| prewarm `cache_slots` | 4 | **4** | **16** | ✓ |
| per-rank cache-state lines | 26 × K=4 35.9 MiB/layer (52 total) | **27 × K=4 35.9 MiB/layer (54 total)** | **27 × K=16 143.4 MiB/layer (54 total, 3.78 GiB/rank)** | ✓ |
| graphs PIECEWISE / FULL / replay | 7/7, 5/5, 6/6 | **7/7, 5/5, 6/6** | **7/7, 5/5, 6/6** | ✓ |
| VRAM/card at launch → margin | 64,222 MiB → 8.98 GiB | 60,674 MiB → **12.44 GiB** (pred 12.31) | 63,794 MiB → **9.40 GiB** (pred 9.47) | ✓ |
| caps | 250 W | **250 W** | **250 W** | ✓ |
| `expandable_segments` retries | 2 | 2 (same class/count) | 2 (same class/count) | ✓ |
| EDAC mc0 / Xids | CE=1/UE=0, 0 new | **CE=1/UE=0, 0 new** | **CE=1/UE=0, 0 new** | ✓ |
| access log | local-only | 28 POSTs all 172.17.0.1 | 38 POSTs all 172.17.0.1 | ✓ |
| preemptions | 0 | 0 | 0 | ✓ |

Post-run VRAM: A 60,802 MiB post-bench (12.31 GiB); B 66,246 MiB post-deep (**7.00 GiB** ≥5 gate PASS, predicted 6.63).

Host: driver 595.112.07 matched · uptime unchanged (boot 2026-12-14 16:37) · `iommu=pt` live ·
numactl canonical every launch (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers
`--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`) · Shmem 637.9 GB ≈ 608.2 GiB ·
cgroup shmem (B) N0 241.6 / N1 9.4 / N2 239.9 / N3 162.3 GB · numa_maps (B): TP0 prefer:3
N3=38.1 GiB mapped-local-dominant, TP1 prefer:2 N2=24.0 GiB · klog fresh at every check.

## Bench (p2_bench.py: distinct temp-1.0 thinking essays, 384 tok, warmup discarded, windowed /metrics)

| Metric | canonical R-139 (K=4, cap 87.374) | A control R-142 (K=4, cap 90.735) | B K=16 R-143 (cap 90.735) | B vs canonical | B vs control |
|---|---|---|---|---|---|
| c=1 pass1 / pass2 tok/s | 14.89 (R-137 mean 14.76) | 14.34 / 14.40 (mean 14.37) | **18.61 / 18.61 (mean 18.61)** | **+25.0 %** | **+29.5 %** |
| c=1 windowed ITL ms | 63.0 (R-137 63.7) | 65.5 / 65.3 (mean 65.4) | **49.4 / 49.5 (mean 49.45)** | −21.5 % | −24.4 % |
| c=12 pass1 / pass2 tok/s | 26.82 (R-137 mean 26.81) | 26.41 / 25.52 (mean 25.97) | **31.95 / 31.62 (mean 31.79)** | **+18.5 %** | **+22.4 %** |
| c=12 windowed ITL ms | 438.9 | 445.7 / 458.2 (mean 452.0) | **366.7 / 370.7 (mean 368.7)** | −16.0 % | −18.4 % |

Attribution is clean: cap is held constant at 90.735 between A and B, so the A→B delta
(+29.5 % c=1 / +22.4 % c=12) is the pure cache-geometry effect. The canonical→A delta
(−2.7 % c=1 / −3.1 % c=12) is the measured price of the funding rung (layer26 added to the
host copy chain; parent predicted ~−2–3 %).

Interpretation: R-140's fresh profile put p2_stage_copy at 79.3 % of the c=1 step with an
implied K=4 hit rate of ~20–25 % of unique-expert bytes. K=16 (+2.87 GiB/rank of LFU cache)
cut the c=1 ITL 63.0→49.45 ms and c=12 ITL 438.9→368.7 ms — consistent with a large hit-rate
rise. [inferred — no in-server hit counter; the ITL deltas are the evidence.]

## Accuracy

| Gate | Result |
|---|---|
| Smokes | `17*23 → '391'` finish=stop; tool `get_weather({"location":"San Francisco"})` finish=tool_calls exact (both attempts) |
| Broad gate (B) | **6/6 PASS** — token_ids exact, max logprob diff 5.05e-5 (R-137's one-ULP class), long_needle 2.38e-7 |
| Long gate (B) vs fresh pre-window baseline (09:29 from :8094) | **FORMAL FAIL** — first mismatch token 29, max diff 1.5912 (deterministic across 2 runs) |
| Long gate (B) vs R-137-era reference chain (`../v41-p2-cache/baseline-long.json`) | **256/256 token_ids EXACT, max logprob diff 0.0** (compare AND repeat) |
| Long gate (fresh baseline) vs R-137-era chain | **DIVERGES at the same token 29, same max diff 1.5912** — baseline " ensure" −0.9967 vs chain " likely" −1.0065 (near-tie flip) |
| **R-144 confirmatory: quiesced canonical re-capture (`r144-canonical-long.json`) vs R-137-era chain** | **256/256 token_ids EXACT, max logprob diff 0.0** — token 29 " likely"; ≠ the 09:29 baseline → **canonical K=4 and fork K=16 both sit on the historical bit-exact chain; K=16 accuracy gate effectively PASSES** |

**Root cause of the formal FAIL: the baseline, not the fork — CONFIRMED by R-144.** The 09:29
baseline capture from canonical :8094 (K=4) itself flipped the near-tie at token 29 vs the
2026-12-20 chain (R-137 baseline, validated 256/256 diff-0.0 by R-139). The K=16 fork reproduces
the historical chain bit-for-bit through 256 decode steps of cache hits + evictions. Probable
mechanism [inferred]: the capture ran minutes after a burst of parent probes (GPU 66,740 MiB
deep-workspace signature, 5–6 POSTs immediately before it) — scheduler/batch-composition
state flipping a 0.0098-logprob near-tie. **Process gap:** the parent's step-1 checklist said
"no in-flight requests"; the access log was audited for external clients but quiescence at
capture time was not verified, and the canonical docker log was destroyed at teardown before
timestamps could be reconstructed.

**R-144 confirmatory capture (`r144-canonical-long.json`):** re-captured from the restored
canonical :8094 at 10:47:55 on a **verified-quiesced** server (`num_requests_running=0`,
`waiting=0`): **256/256 token_ids EXACT, max logprob diff 0.0 vs the R-137-era chain**,
token 29 = " likely" −1.0065; ≠ the 09:29 baseline (" ensure" −0.9967). Final picture:
canonical-K4-today == 2026-12-20 chain == R-143 fork-K16, all bit-exact → **canonical K=4 and
fork K=16 are token-for-token and logprob-for-logprob identical on the long gate; the K=16
accuracy gate effectively PASSES** (the formal verdict vs the invalid baseline remains FAIL
on record, per P10 honesty).

## Deep probe (B) — `p27b-deep-probe.json`

306,875-tok prompt · prefill **1.142 ms/tok** (linear law) · deep ITL **72.2 ms** = short-ctx
class (K=4 R-137: 71.2) · **both needles verbatim** (ZR-1-5540-FOXTROT, WR-7-3328-LIMA) ·
0 preemptions · finish=stop · post-deep margin **7.00 GiB** (66,246 MiB/card; ≥5 gate PASS).

## Verdict (for the parent)

- **Throughput: clear win.** c=1 +25.0 % / c=12 +18.5 % vs canonical R-139; +29.5 %/+22.4 %
  vs the funding control (pure cache effect). Margins healthy (9.40 launch / 7.00 post-deep).
- **Accuracy: bit-exact vs the historical reference chain; formal long-gate FAIL is a
  baseline artifact** (see above + R-144 confirmatory capture).
- **Caveats for a promotion decision:** (1) launch time unchanged (~12.3 min from dev-copy);
  (2) the funding rung costs ~3 % on its own but is already paid for inside the K=16 numbers;
  (3) plan-kernel overhead unchanged (cache machinery 1.5 % at K=4 in R-140; K=16 uses the
  same kernels, bigger tables); (4) post-deep margin 7.00 GiB leaves no room for a K=32 rung
  (+3.73 GiB/rank) without another funding layer (~3 % more drag).
- Files: `control-knee.json`, `k16-knee.json`, `baseline-long.json` (09:29, outlier),
  `r144-canonical-long.json` (quiesced confirmatory capture), `patched-long.json` +
  `patched-long-repeat.json`, `patched-accuracy-broad.json`,
  `p27b-deep-probe.json`, `control-*` / `k16-*` (docker log, inspect, memsample, launch log),
  `k16-cgroup-numa_stat.txt`, `k16-worker-numa_maps.txt`.
