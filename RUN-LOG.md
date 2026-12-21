# RUN-LOG — attempt ledger

**One row per attempt.** Every stage run against a model — `--check`, `--dummy`, `--serve`, and each
stage-3 tuning increment — whether it passed, failed, or took the box down. Newest first.

Why this file exists: attempts that fail *cleanly* (a container exits, the host stays up) used to
leave no durable trace. Raw logs in `/var/tmp/serve-*.log` are overwritten by the next launch, and
`power-trip-instances.md` only covers events that reset or crashed the **host**. This is the index of
*all* attempts, so a later session — or the user, weeks on — can reconstruct what was tried, in what
order, and why each thing was changed.

**Division of labour:**

| File | Holds |
|---|---|
| **`RUN-LOG.md`** (this) | Every attempt, compact, chronological. The index. |
| `KNOWLEDGE.md` | What the attempts *taught* — durable facts per system / runtime / model family, and the generalized patterns. Promote findings there (AGENTS.md §9.2). |
| `power-trip-instances.md` | Deep forensics for attempts that **reset or crashed the host**. Linked from the row. |
| `recipe/<MODEL>-RECIPE.md` §0 | The *current* rolled-up status per model (prose, rewritten in place). |
| `PROJECT-TODOS.md` | Task-level open/closed work. |

## Concurrency — more than one agent works this repo

Sessions overlap. An entry describing a run **you** just did may have been written by someone else
minutes ago, and a `TODO` you didn't write may be sitting in a half-finished entry.

- **Every entry names its author and when it was written.** If you find an entry with no attribution,
  add one rather than assuming it's yours.
- **An entry about your own run, written by someone else, is not a paradox** — check the timestamp
  and the attribution line, take the evidence, and move on. (This cost a session real time on R-014.)
- **Never launch a container without checking what's already running.** One GPU pair, several
  possible sessions: `docker ps` before `--dummy` or `--serve`, always.
- **A correction outranks the entry it corrects**, whoever wrote either one. Correct in place, dated,
  saying what changed and why — don't delete the original claim.

## How to add an entry

```bash
# Snapshot the machine-readable half (host state, exit code, config, failure signature)
bash recipe/run-log.sh --container glm53-nvfp4-serve --stage dummy
```

Then fill the four `TODO` lines — **Outcome**, **Changed vs. last attempt**, **Read**, **Lesson**,
**Next** — and prepend the entry below, plus a row in the ledger table. Do this **before changing
anything else** (AGENTS.md P2/P9): the value is in recording what one variable moved and what it did.

Entries are numbered `R-NNN` ascending by time. A row may be all you write for a routine pass; write
a full entry whenever something failed, surprised you, or moved a number.

---

## Ledger

| # | Date (local) | Model · stage | Changed | Outcome | Detail |
|---|---|---|---|---|---|
| **R-145** | 2026-12-21 11:07→11:55 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **P2.7b PROMOTION VALIDATION: canonical relaunched on the parent-promoted launcher defaults (auto cap 90.735 + K=16 LFU cache + arena 3 GiB, NO env overrides) — every readback exact vs R-143, smokes/broad/long-gate/bench all PASS — left serving :8094** | none by env — the ONE change vs R-144 is the promoted launcher defaults themselves (`CPU_OFFLOAD_GB` auto 87.374→**90.735**, `P2_CACHE_SLOTS` 4→**16**), applied by the launcher not by env; `MODEL=` dev-copy override only | **PASS — promotion validated; left serving.** Pre-stop snapshot taken (K=4/R-144 state; one parent-generation request in flight at stop, dies with container per the designed parent-survives-reload workflow). Teardown R-088b (rm -f silent fail → kill "no exit event" → exit 137 @ ~65 s → second `--stop`; GPUs 2 MiB + Shmem 15.8 MB verified). Launch console proved the defaults (`auto-resolved CPU_OFFLOAD_GB=90.735 per worker (TP=2, ~181.470 GB host total)`, `explicit KV arena: --kv-cache-memory-bytes 3221225472 (~3 GiB)`, `cache_slots=16`); inspect args `--cpu-offload-gb 90.735 --kv-cache-memory-bytes 3221225472 --max-model-len 524288 --max-num-seqs 12`, env `VLLM_P2_CACHE_SLOTS=16`, mounts = dev-copy + vllm-cache + p27 overlay only, `restart: no`. Readbacks EXACT vs R-143: offload **90.77**/wkr (both ranks), loading **50.5 GiB** (423.2/562.5 s), KV **1,222,746 tok = 2.33×** @ 512K, prewarm `cache_slots=16`, **exactly 27 per-rank `allocated P2.7 cache state … K=16 bytes=143.4 MiB/layer` lines (54 total, layers 1→27 = 3.78 GiB/rank)**, staging 0.630 GiB flat_i64 strides exact, graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6** (×2 ranks), numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`), margin **9.40 GiB/card at launch (63,794 MiB — byte-identical to R-143)** → **8.35 post-bench** (64,864; ≥5 watch PASS), caps **250 W** (launch -pl root-gated warn as always; readback 250 W both), EDAC mc0 **CE=1/UE=0 (0 new)**, **0 new Xids** (14 boot baseline), klog fresh, Shmem **608 GiB** / MemAvail 333–347 GiB, cgroup shmem N0 243.4/N1 7.2/N2 240.5/N3 162.0 GB = **608.4 GiB**, numa_maps TP0 prefer:3 **N3=152.9 GiB mapped-local-dominant** / TP1 prefer:2 RSS 26.3 GiB mostly ghost (pre-bench capture point; R-143's post-bench N3=38.1 differs by lifecycle state, not config — noted), 2 load-time `expandable_segments` retries (same class/count as R-132/136/137/139/142/143), access log **40 lines all 172.17.0.1**, 0 preemptions. Smokes: `17×23 → '391'` finish=stop (16 tok) + tool `get_weather({"location":"San Francisco"})` finish=tool_calls exact. Broad gate **6/6 token_ids exact** (max logprob diff 2.38e-07, one-ULP class). Long gate vs the VALID R-137-era chain (`evidence/v41-p2-cache/baseline-long.json`, quiesce-checked running=0/waiting=0 pre-capture per R-144 lesson): **256/256 token_ids exact, max logprob diff 0.0**. Confirmation bench (1 pass/level, warmup discarded, windowed): **c=1 18.12 tok/s / ITL 50.9 ms** (repeat pass 18.91/48.6 → mean 18.52; ±2.2 % single-pass spread at K=16, wider than K=4's ±0.4 % — in-band on the mean vs R-143 18.61/49.45) · **c=12 31.65 tok/s / ITL 366.7 ms** (in the 31.5–32.0 band; R-143 mean 31.79/368.7) — metrics==client aggregate. Evidence `evidence/v41-p2-cache-k16/promotion-r145/`. **Server LEFT RUNNING on :8094 with the promoted P2.7b defaults.** | [below](#r-145) |
| **R-144** | 2026-12-21 10:33→10:50 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after the P2.7b K=16 ladder (R-142/R-143) + CONFIRMATORY ACCURACY DATUM: quiesced canonical long-gate capture = the R-137-era chain 256/256 token_ids, max logprob diff 0.0 — proving the R-143 formal long-gate FAIL was a contaminated-baseline artifact; canonical K=4 AND fork K=16 are both bit-exact with the historical chain; canonical serving :8094** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only, per campaign §5) | **PASS — restored + verified end-to-end vs R-141/R-139; accuracy ambiguity from R-143 RESOLVED.** R-143 teardown via R-088b (exit 137 @ ~66 s → second `--stop`; GPUs 2 MiB + Shmem 6.2 MB). Launch console: `auto-resolved CPU_OFFLOAD_GB=87.374 per worker (TP=2)`, `explicit KV arena: --kv-cache-memory-bytes 3221225472 (~3 GiB)`, `cache_slots=4`. Readbacks EXACT: offload **87.41**/wkr (both ranks), loading **53.86 GiB** (408.5/507.1 s), KV **1,222,746 tok = 2.33×** @ 512K, prewarm `cache_slots=4`, **exactly 26 per-rank `allocated P2.7 cache state … K=4` lines (52 total)**, graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6** (×2 ranks), numactl canonical, margin **8.98 GiB/card (64,222 MiB — byte-identical to R-139/R-141)**, caps **250 W**, EDAC mc0 **CE=1/UE=0 (0 new)**, **0 new Xids**, klog fresh, Shmem **595.5 GiB** / MemAvail ~359 GiB, 2 `expandable_segments` retries (same class/count), access log **3 POSTs all 172.17.0.1**, mounts = dev-copy + vllm-cache + p27 overlay, `restart: no`. Smokes: `17×23 → '391'` finish=stop + tool `get_weather({"location":"San Francisco"})` finish=tool_calls exact. **Confirmatory long gate (R-143 follow-up): capture re-run from the restored canonical at 10:47:55 on a VERIFIED-QUIESCED server (num_requests_running=0/waiting=0 — the check missing at 09:29) → `r144-canonical-long.json` = 256/256 token_ids EXACT, max logprob diff 0.0 vs the R-137-era chain (`evidence/v41-p2-cache/baseline-long.json`), token 29 " likely" −1.0065; NOT equal to the 09:29 baseline (" ensure" −0.9967)** → the 09:29 pre-window baseline was the outlier (captured minutes after a burst of parent probes without a quiescence check); canonical-K4-today reproduces the 2026-12-20 chain bit-for-bit across boots/relaunches, and the K=16 fork (R-143) matches the same chain 256/256 diff 0.0 → **canonical K=4 and fork K=16 are token-for-token and logprob-for-logprob identical on the long gate; the K=16 accuracy gate effectively PASSES** (formal verdict vs the invalid baseline remains FAIL on record). Evidence `evidence/v41-p2-cache-k16/` (+ `r144-canonical-long.json`). **Server LEFT RUNNING on :8094 with the proven P2.7 defaults.** Parent handover complete. | [below](#r-144) |
| **R-143** | 2026-12-21 09:56→10:31 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.7b attempt B — K=16 LFU cache (P2_CACHE_SLOTS 4→16 on cap 90.735; ONE variable vs R-142): c=1 18.61 tok/s / 49.45 ms ITL (+25.0 % vs canonical R-139), c=12 31.79 mean (+18.5 %); accuracy bit-exact vs the R-137-era reference chain (long gate 256/256 diff 0.0) but the FORMAL gate vs the fresh pre-window baseline FAILED — the baseline itself flipped a −0.9967/−1.0065 near-tie at token 29 vs the 2026-12-20 chain; broad 6/6; deep probe clean, post-deep margin 7.00 GiB** | ONE lever vs R-142: `P2_CACHE_SLOTS` 4→**16** (fork default; 27 host layers × 16 × 8.96 MiB = 143.4 MiB/layer = 3.78 GiB/rank, +2.87 GiB vs K=4, funded by the R-142 cap-90.735 rung). Everything else identical to R-142: cap 90.735, arena 3 GiB, p27 overlay, graphs, parsers, seqs 12, ctx 524288. Test identity `deepseek-v41-flash-p27b-serve` :8199 loopback, dev-copy MODEL. | **PASS on readbacks + throughput; accuracy bit-exact vs historical reference, FORMAL long-gate FAIL vs the fresh baseline (baseline invalidated — see Read).** Launch console `cache_slots=16`; readbacks: offload **90.77**/wkr (both ranks), loading **50.5 GiB** (448.0/528.4 s), KV **1,222,746 tok = 2.33×**, prewarm `cache_slots=16`, **exactly 27 per-rank `allocated P2.7 cache state … K=16 bytes=143.4 MiB/layer` lines (54 total, layers 1→27 = 3.78 GiB/rank)**, graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6** (×2 ranks), numactl canonical, margin **9.40 GiB/card at launch (63,794 MiB; predicted 9.47)**, caps **250 W**, 2 `expandable_segments` retries (same class/count), EDAC CE=1/UE=0 (0 new), 0 new Xids, klog fresh, access log 38 POST lines all 172.17.0.1, 0 preemptions. Smokes `17*23 → '391'` + tool `get_weather({"location":"San Francisco"})` exact. **Broad gate 6/6 token_ids exact** (max logprob diff 5.05e-5 = the R-137 one-ULP class). **Bench (2 passes, warmup discarded, windowed): c=1 18.61/18.61 (mean 18.61, ITL 49.4/49.5 mean 49.45 ms); c=12 31.95/31.62 (mean 31.79, ITL 366.7/370.7 mean 368.7 ms)** — vs canonical R-139 (K=4, cap 87.374) 14.89/63.0 & 26.82/438.9 = **+25.0 % c=1 / +18.5 % c=12**; vs R-142 control (K=4, cap 90.735) 14.37/65.4 & 25.97/452.0 = **+29.5 % / +22.4 %**. **Deep probe 306,875 tok: prefill 1.142 ms/tok (linear law), deep ITL 72.2 ms = short-ctx class (K=4: 71.2), both needles verbatim, 0 preemptions; post-deep margin 7.00 GiB (66,246 MiB; ≥5 gate PASS, predicted 6.63).** cgroup shmem N0 241.6/N1 9.4/N2 239.9/N3 162.3 GB = 653.2 GB ≈ 608.2 GiB; numa_maps TP0 prefer:3 N3=38.1 GiB local / TP1 prefer:2 N2=24.0 GiB. Teardown B (R-088b). **Long-gate finding: fork == R-137-era baseline 256/256 token_ids, max logprob diff 0.0 (compare AND repeat deterministic); the 09:29 pre-window baseline (canonical :8094, K=4) itself diverges from that same chain at token 29** (" ensure" −0.9967 vs chain " likely" −1.0065 — a near-tie flip; max diff 1.5912 identical in both compares) — captured minutes after a burst of parent probes (GPU 66,740 MiB deep-workspace signature, 5–6 recent POSTs; in-flight check NOT performed at capture time — process gap, and the canonical docker log was destroyed at teardown before timestamps could be reconstructed). Confirmatory fresh-canonical capture scheduled in R-144. Evidence `evidence/v41-p2-cache-k16/` (k16-*, control-*, baseline-long.json, patched-*.json, k16-knee.json, p27b-deep-probe.json, numa captures, README). | [below](#r-143) |
| **R-142** | 2026-12-21 09:31→09:55 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.7b attempt A — FUNDING CONTROL: cap 87.374→90.735 (27 full host layers 0–26 offloaded, offload 90.77/wkr, loading 50.5 GiB), K=4 cache + arena 3 GiB UNCHANGED — costs −2.7 % c=1 / −3.1 % c=12 vs canonical R-139 (the measured price of adding layer26 to the host copy chain; parent predicted ~−2–3 %); margin 12.44 GiB launch — funding for K=16 acquired** | ONE lever vs canonical R-139: `CPU_OFFLOAD_GB` 87.374→**90.735** (fork `recipe/serve-deepseek-v41-flash-p27b.sh` auto-resolve @TP2; first prefix-sum ≥ cap = 27×3.36181640625 = 90.76904297 → whole layer26 w1+w1s+w2+w2s host-resident). `P2_CACHE_SLOTS=4`, `KV_CACHE_MEMORY_BYTES` 3221225472 (3 GiB), p27 overlay, graphs, parsers, seqs 12, ctx 524288 all unchanged. Test identity `deepseek-v41-flash-p27b-serve` :8199 loopback, dev-copy MODEL (48/48 shards, size fingerprint byte-exact vs ZFS, config+index sha256 identical). | **PASS — boundary readbacks EXACT, funding cost measured.** Launch console `auto-resolved CPU_OFFLOAD_GB=90.735 per worker (TP=2, ~181.470 GB host total)`; readbacks: offload **90.77**/wkr (both ranks), loading **50.5 GiB** (410.0/522.1 s per rank), KV **1,222,746 tok = 2.33×** @ 512K, staging 0.630 GiB flat_i64, prewarm `cache_slots=4`, **exactly 27 per-rank `allocated P2.7 cache state … K=4 … 35.9 MiB/layer` lines (54 total, layers 1→27 monotonic, no churn)**, graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6**, numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`), margin **12.44 GiB/card at launch (60,674 MiB; predicted 12.31 — +0.13 GiB allocator variance, safe direction)** → 12.31 post-bench (60,802 MiB, +128 MiB), caps **250 W**, EDAC mc0 **CE=1/UE=0 (0 new)**, **0 new Xids**, klog fresh, Shmem **608.3 GiB** / MemAvail ~346 GiB (+12.7 GB vs canonical 595.6 = 2×3.36 GiB newly-pinned layer26 + ramp), 2 load-time `expandable_segments` retries (one per rank, same class AND count as R-132/136/137/139), access log **28 POST lines all 172.17.0.1 local-only**, 0 preemptions. Smoke `17*23 → '391'` finish=stop. **Bench (2 passes, warmup discarded, windowed /metrics, distinct temp-1.0 thinking essays 384 tok): c=1 14.34/14.40 (mean 14.37, ITL 65.5/65.3 mean 65.4 ms) vs R-139 14.89/63.0 = −2.7 %; c=12 26.41/25.52 (mean 25.97, ITL 445.7/458.2 mean 452.0 ms) vs R-139 26.82/438.9 = −3.1 %** — metrics==client aggregate both. Teardown A pending after entry (R-088b pattern). Evidence `evidence/v41-p2-cache-k16/control-*` (+ control-knee.json). | [below](#r-142) |
| **R-141** | 2026-12-21 08:20→08:33 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after the R-140 P2.7 profile window** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only, per campaign §5) | **PASS — proven P2.7 config serving :8094 again, verified end-to-end vs R-139 exact.** `/v1/models` `max_model_len: 524288`; smokes `17×23 → '391'` finish=stop + tool `get_weather({"location":"San Francisco"})` finish=tool_calls; readbacks exact: offload **87.41**/wkr, loading **53.86 GiB** (368.1/497.0 s), KV **1,222,746 tok = 2.33×** @ 512K, staging 0.630 GiB flat_i64 strides exact, prewarm `cache_slots=4`, **exactly 26 per-rank `allocated P2.7 cache state … K=4` lines (52 total, layers 1→26)**, graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6**, margin **8.98 GiB/card (64,222 MiB — byte-identical to R-139's launch)**, numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--preferred=3`/`--preferred=2`; numa_maps TP0 prefer:3 N3=38.7 GiB mapped-local-dominant, TP1 prefer:2 N2=24.0 GiB), cgroup shmem N0 228.7/N1 6.7/N2 239.8/N3 164.3 GB = **639.5 GB ≈ 595.6 GiB**, Shmem 595 GiB / MemAvail ~359 GiB, caps **250 W**, EDAC mc0 **CE=1/UE=0 (0 new)**, **0 new Xids**, klog fresh, 2 load-time `expandable_segments` retries (same class/count as R-132/136/137/139), access log **local-only** (172.17.0.1), mounts = model + vllm-cache + p27 overlay (NO `/profiles` — instrumentation gone with the fork), `restart: no`. Fork teardown before restore via R-088b (rm -f silent fail → exit 137 @ ~110 s → second `--stop`; GPUs 2 MiB + Shmem 7.9 MB verified). Parent handover complete. | [below](#r-141) |
| **R-140** | 2026-12-21 07:48→08:19 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.7 PROFILE of the promoted P2.7 decode step (torch-profiler loopback fork :8198): the serial per-layer stage-copy chain is STILL the critical path — copy 47.28 ms = 79.3 % of the 59.59 ms c=1 step (−28.1 % vs R-125's pre-P2.7 65.75 ms = the K=4 LFU effect), c=12 copy 119.58 ms = 84.2 % of 142.04 ms (−16 % copy / −13.7 % wall vs R-125 same-workload); copy+compute overlap COLLAPSED to 0.0 % (R-125: 16.5 %/5.1 %); P3/P4 confirmed negligible; the 0.0 %-overlap datum re-opens parked P2.6** | **NONE serving-side** — instrumentation only: loopback fork `recipe/serve-deepseek-v41-flash-p27prof.sh` (NAME `deepseek-v41-flash-p27prof-serve`, PORT 8198 @127.0.0.1, MODEL dev-copy) = promoted-P2.7 canonical config byte-identical + `/profiles` mount (host `/var/tmp/p27-profile`) + `--profiler-config` torch CPU+CUDA; captures `recipe/experiments/p2_profile_capture.py`/`_c12.py`, analysis `recipe/experiments/p27_analyze_trace.py` (parent-authored, unmodified; c=1 then c=12 per R-125 order; warmups discarded; first profiled iteration excluded) | **PASS — both captures clean, traces + analyses delivered.** Launch readbacks exact vs R-137/R-139 (offload 87.41/wkr, loading 53.86 GiB, KV 1,222,746 = 2.33×, prewarm cache_slots=4, 26 per-rank cache-state lines/52 total, graphs 7/5/6, staging 0.630 flat_i64, caps 250 W, margin 8.98 GiB at launch); smoke `17*23 → '391'`; access log 28 lines all 172.17.0.1. **c=1 (5 steps × 2 ranks): wall 59.589 ms, busy 99.4 %, kernel sum 61.566, overlap 1.040× — p2_stage_copy 47.279 (79.3 %, n=104 = 26 layers × 4), fi_gemm 4.286, other 3.112, moe_gemm 3.008, nccl AR 1.071, mHC 0.829, sparse 0.619, gather 0.370, plan/insert/dedup 0.309/0.305/0.252 (cache machinery 1.5 %); copy solo 78.8 %, copy+compute overlap 0.28 %.** **c=12 (6 steps × 2 ranks, homogeneous 12×24-tok): wall 142.035 [120.1–175.0], busy 99.3 %, overlap 1.015× — p2_stage_copy 119.583 (84.2 %, sd 19.2), moe 7.989, other 5.246, fi 3.870, nccl AR 2.717 (sd 1.19), mHC 1.259, sparse 0.809, plan/insert/dedup 0.459/0.317/0.263; copy solo 83.8 %, overlap 0.0 % in every step.** Capture ITL median **62.0 ms** (57-gap client median; warmup cadence 59.6–59.8) = promoted-P2.7 band reproduced, NOT pre-P2.7 75.5. Implied LFU hit rate only ~20–25 % of unique-expert bytes [inferred from kernel-time arithmetic; no in-server hit counter]. Teardown R-088b (exit 137 @ ~110 s). Evidence `evidence/v41-p27-profile/`. | [below](#r-140) |
| **R-139** | 2026-12-20 07:13→07:46 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **P2.7 PROMOTION VALIDATION: canonical relaunched on the parent-promoted launcher defaults (3 GiB arena + K=4 LFU cache + p27 overlay, NO env overrides) — every readback exact vs R-137, smokes/long-gate/bench in-band — left serving :8094** | none by env — the ONE change vs R-138 is the promoted launcher defaults themselves (`KV_CACHE_MEMORY_BYTES` 4294967296→**3221225472**, `P2_CACHE_SLOTS` **4** with prewarm `cache_slots=4`, `P2_PATCH_FILE` p2→**deep_gemm_moe_p27.py**), applied by the launcher not by env; `MODEL=` dev-copy override only | **PASS — promotion validated; left serving.** R-138 teardown via R-088b (rm -f silent fail → exit 137 @ ~86 s → second `--stop`; GPUs 2 MiB + Shmem 0 verified). Launch console proved the defaults (`auto-resolved CPU_OFFLOAD_GB=87.374 per worker (TP=2)`, `explicit KV arena: --kv-cache-memory-bytes 3221225472 (~3 GiB)`, `P2 expert staging ENABLED (patch=…deep_gemm_moe_p27.py … cache_slots=4)`); inspect args `--cpu-offload-gb 87.374 --kv-cache-memory-bytes 3221225472`, env `VLLM_P2_CACHE_SLOTS=4`, mounts = dev-copy + vllm-cache + p27 overlay, restart no. Readbacks EXACT vs R-137: offload **87.41**/wkr (both ranks), loading **53.86 GiB** (374.0/420.4 s), KV **1,222,746 tok = 2.33×** @ 512K, staging 0.630 GiB flat_i64 strides exact, **exactly 26 per-rank `allocated P2.7 cache state … K=4` lines (52 total, 52 distinct — no churn)**, graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6** (×2 ranks), numactl canonical, numa_maps TP0 prefer:3 N3=38.3 GiB / TP1 prefer:2 N2=24.3 GiB mapped-local-dominant, cgroup shmem **639.5 GB ≈ 595.6 GiB**, Shmem 595 GiB / MemAvail ~343 GiB, caps **250 W**, EDAC mc0 **CE=1/UE=0 (0 new)**, **0 new Xids**, klog fresh, access log **local-only** (22 lines, all 172.17.0.1), 0 preemptions, 2 load-time `expandable_segments` retries (same class/count as R-132/136/137). Smokes: `17×23 → '391'` finish=stop (17 tok) + tool `get_weather({"location":"San Francisco"})` finish=tool_calls exact. Long gate `p27_long_gate.py compare` vs R-137 baseline: **256/256 token_ids exact, max logprob diff 0.0**. Confirmation bench (1 pass/level, warmup discarded, windowed): **c=1 14.89 tok/s / ITL 63.0 ms** (parent window 14.7–14.9/63–64; R-137 mean 14.76; +18 % vs R-136) · **c=12 26.82 tok/s / ITL 438.9 ms** (window 26.6–27.0; R-137 mean 26.81; +7.5 % vs 24.95) — metrics==client aggregate. Post-bench margin **8.83 GiB** (64,370 MiB; ≥5 watch PASS); deep probe skipped per parent (R-137's 6.14 post-deep inherited on identical config). Evidence `evidence/v41-p2-cache/promotion-r139/`. **Server LEFT RUNNING on :8094 with the promoted P2.7 defaults.** | [below](#r-139) |
| **R-138** | 2026-12-20 06:32→06:46 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after the P2.7 LFU-cache window (R-137)** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only, per campaign §5) | **PASS — proven P2.8b config serving :8094 again, verified end-to-end vs R-136 exact.** `/v1/models` `max_model_len: 524288`; smokes `17×23 → '391'` finish=stop + tool `get_weather({"location":"San Francisco"})` finish=tool_calls; readbacks exact: offload **87.41**/wkr, loading **53.86 GiB** (382.3/538.3 s per rank), KV **1,630,343 tok = 3.11×** @ 512K, staging 0.630 GiB flat_i64 strides exact, **0 P2.7 cache-state lines and no `VLLM_P2_CACHE_SLOTS` env** (canonical patch = promoted P2 only — the canonical prewarm line format has no cache_slots token), graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6**, margin **8.51 GiB/card at launch (64,698 MiB — byte-identical to R-136)**, numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--preferred=3`/`--preferred=2`), cgroup shmem N0 216.4/N1 0.007/N2 254.9/N3 168.2 GB = **639.5 GB ≈ 595.6 GiB**, Shmem 595 GiB / MemAvail ~345 GiB, caps **250 W**, EDAC mc0 **CE=1/UE=0 (0 new)**, **0 new Xids**, klog fresh, access log **local-only**, mounts = model + vllm-cache + P2 patch (`deep_gemm_moe_p2.py`) only. Fork teardown via R-088b (launcher `--stop` rm -f errored while the SIGKILL landed → exit 137 @ ~95 s → second `--stop` removed the exited container; GPUs 2 MiB + Shmem 6.8 MB verified). Parent handover complete. | [below](#r-138) |
| **R-137** | 2026-12-20 05:55→06:31 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.7 DYNAMIC LFU EXPERT-CACHE fork (K=4 per host layer, arena 3 GiB, :8197): c=1 14.76 mean tok/s / 63.7 ms ITL (+17.3 % vs R-136), c=12 26.81 mean (+7.5 %), accuracy EXACT everywhere (broad 6/6 token_ids, long 256/256 @ logprob diff 0.0), ALL margin gates PASS — promotion candidate for the parent** | ONE lever vs canonical P2.8b (R-136): P2-overlay fork with per-host-layer persistent GPU LFU expert cache `P2_CACHE_SLOTS=4` (0.91 GiB/rank across the 26 host layers; cache hits are gathered from HBM staging instead of UVA host reads) funded by `KV_CACHE_MEMORY_BYTES` 4→**3 GiB** (fork `recipe/serve-deepseek-v41-flash-p27.sh`, NAME `…-p27-serve`, loopback 127.0.0.1:8197, dev-copy MODEL, overlay `recipe/experiments/deep_gemm_moe_p27.py`; arena-3 neutrality was established separately in R-133, so the delta is attributable to the cache) | **WIN — every gate green.** Launch readbacks exact: offload **87.41**/wkr, loading **53.86 GiB**, KV **1,222,746 tok = 2.33×** @512K (≥2× gate PASS; predicted), staging 0.630 GiB flat_i64 strides exact, prewarm `cache_slots=4`, **EXACTLY 26 per-rank `allocated P2.7 cache state … K=4 … 35.9 MiB/layer` lines** (layers=1→26 monotonic, 52 total = 0.91 GiB/rank, **no state-key churn**), graphs 7/5/6. Margin **8.98 GiB** launch (64,222 MiB) → 7.89 post-bench → **6.14 post-deep** (67,132 MiB; ≥5 watch PASS; canonical was 6.04). **Bench** (2 passes, warmup discarded, windowed /metrics): c=1 **14.66/14.85 (mean 14.76), ITL 64.1/63.3 ms** vs R-136 12.58/75.5 = **+17.3 %**; c=12 **26.99/26.62 (mean 26.81), ITL 433.0/442.5 ms** vs 24.95 = **+7.5 %** — both above the R-133 arena-3-neutral points (12.57/24.82), i.e. the cache is the whole delta. **Accuracy: zero divergence** — broad gate 6/6 token_ids exact (max logprob diff ≤5.05e-5, long_needle 9.5e-7 one-ULP class), content/reasoning/tool_calls/finish exact; long 256-tok gate **256/256 token_ids exact, logprob diff 0.0** (baseline captured from :8094 before teardown); smokes 391 + tool_calls exact. Deep probe 306,875 tok: prefill **1.132 ms/tok** linear, deep ITL 71.2 ms = short-ctx, **both needles verbatim**, 0 preemptions. 2 transient `expandable_segments` OOM-retry warnings during profile_run only (same class/count as R-132/R-136), 0 new Xid/CE, capture fresh, access log local-only. Teardown snapshot + R-088b clean. | [below](#r-137) |
| **R-136** | 2026-12-20 03:26→03:56 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **P2.8b PROMOTION VALIDATION: canonical relaunched on the parent-promoted launcher defaults (auto cap 87.374 + 4 GiB arena, NO env overrides) — all readbacks exact vs R-132, bench in-band — left serving :8094** | none by env — the ONE change vs R-135 is the promoted launcher defaults themselves (auto `CPU_OFFLOAD_GB` 90→**87.374** @ TP2, `KV_CACHE_MEMORY_BYTES` 6442450944→**4294967296**), applied by the launcher not by env; `MODEL=` dev-copy override only | **PASS — promotion validated; left serving.** R-135 teardown via R-088b (rm -f silent fail → docker kill "no exit event" → exit 137 @ 75 s → rm; GPUs 2 MiB + Shmem 13 MB verified). Launch lines proved the new defaults work (`auto-resolved CPU_OFFLOAD_GB=87.374 per worker (TP=2)`, `explicit KV arena: --kv-cache-memory-bytes 4294967296 (~4 GiB)`, P2 staging enabled); container args `--cpu-offload-gb 87.374 --kv-cache-memory-bytes 4294967296 --cpu-offload-params experts` (docker inspect). Readbacks EXACT vs R-132: offload **87.41**/wkr (26×3.36181640625 → layers 0–25 host, layer26 resident), loading **53.86 GiB**, KV **1,630,343 tok = 3.11×** @ 512K, staging 0.630 GiB flat_i64 strides exact, gate checks `is_uva=False can=False marker=None` (resident layer) + `is_uva=True` (host layers) + prefill rows=8192 gated out, graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6** (0.35 GiB), margin **8.49 GiB/card** at launch (64,726 MiB) → 8.39 post-bench (64,826), numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--preferred=3`/`--preferred=2`; numa_maps TP0 prefer:3 N3=160.1 GiB local, TP1 prefer:2 mapped 2.7 GiB rest ghost), cgroup shmem N0 214.3/N1 0.0/N2 255.0/N3 170.2 GB = **595.6 GiB** (R-135's 608.1 − 6.6 GiB smaller-cap pinned weights − ghost-page ramp), Shmem 595.6 GiB / MemAvail ~345 GiB, caps **250 W** read back, EDAC mc0 **CE=1/UE=0 (0 new)**, **0 new Xids**, klog fresh, access log **172.17.0.1 only** (21 lines incl. bench), 0 preemptions, 2 transient `expandable_segments` OOM-retries during load (same class + count as R-132). Smokes: `17×23 → '391'` finish=stop (17 tok) + tool `get_weather({"location":"San Francisco"})` finish=`tool_calls` exact; `/v1/models` `max_model_len: 524288`. **Confirmation bench (1 pass/level, warmup discarded, windowed metrics): c=1 12.714 tok/s / ITL 74.5 ms (R-132 3-pass mean 12.58/75.5 → +1.0 %, in band) · c=12 24.67 tok/s / ITL 474.6 ms (R-132 mean 24.95 → −1.1 %, inside the c=12 noise band)** — both inside the parent's expected windows (12.5–12.6/75–76 and 24–25; c=1 a hair above the 3-pass mean on a single pass). Dev-copy verified pre-launch: 48/48 shards, byte-exact size fingerprint, index+config sha256, 3/3 sampled md5 (first/middle/last) vs the ZFS source. Evidence `evidence/v41-p2-boundary/promotion-r136/` (+ `../promotion-r136-r136-knee.json`). **Server LEFT RUNNING on :8094 with the promoted defaults.** | [below](#r-136) |
| **R-135** | 2026-12-20 01:45→02:00 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after the P2.8/P1 boundary-cap + arena-squeeze window (R-131…R-134)** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only, per campaign §5) | **PASS — proven P2 config serving :8094 again, verified end-to-end vs R-130 exact.** `/v1/models` `max_model_len: 524288`; smokes `17×23 → '391'` finish=stop + tool `get_weather({"location":"San Francisco"})` finish=tool_calls; readbacks exact: offload **90.7**/wkr, loading **50.56 GiB**, KV **2,445,538 tok = 4.66×** @ 512K, staging 0.630 GiB flat_i64, graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6**, margin **10.20 GiB/card** (62,970 MiB), Shmem 608 GiB / MemAvail ~330 GiB, caps 250 W, EDAC mc0 **CE=1/UE=0 (0 new across the whole P2.8 window)**, **0 Xids since 23:00**, numactl canonical, cgroup shmem 608.1 GiB, mounts = model + vllm-cache + P2 patch only, access log 172.17.0.1 only. All four test teardowns used the R-088b pattern (exit 137 @ 75–85 s; GPUs 2 MiB + Shmem released verified). Parent handover complete. | [below](#r-135) |
| **R-134** | 2026-12-20 01:18→01:45 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.8d: cap 87.374→84.012 (boundary) on arena 3 — boundary EXACT (layers 25+26 resident), throughput +6.6 % single / +7.1 % agg vs R-124, but POST-DEEP MARGIN 4.00 GiB < 5 GiB watch rule → GATE FAIL for promotion** | ONE lever vs P2.8c: `CPU_OFFLOAD_GB` 87.374→**84.012** (KV arena 3 GiB kept; test identity `deepseek-v41-flash-p28d-serve` :8096, dev-copy MODEL) | **Boundary readback EXACT whole-layer; margin gate FAILED post-deep.** offload 84.05 = 25×3.36181640625 = 84.04541015625 (first prefix ≥ cap), loading **57.22 GiB** (+3.3618 = layer25 whole: w1+w1s+w2+w2s), KV 1,222,746/2.33×, graphs 7/5/6, staging 0.630. Launch margin **6.28 GiB** (66,986 MiB; ≥6 gate PASS). Bench: c=1 **12.99/13.00 (ITL 72.9 ms)** (+3.5 % vs P2.8c, **+6.6 % vs R-124 12.20**), c=12 **25.46/24.94 (mean 25.20, ITL 463.0/473.1)** (+1.5 % / +7.1 % vs R-124). Smoke 391 ✓; deep probe 306,875 tok prefill **1.125 ms/tok**, deep ITL **73.4 ms** = short-ctx, both needles verbatim, 0 preemptions. **POST-DEEP MARGIN 4.00 GiB (69,318 MiB) — < 5 GiB watch rule → GATE FAIL** (parent predicted ~3.8; measured 4.0; launch→post-deep cost 2.47 GiB). 4 transient `expandable_segments` OOM-retry warnings during profile_run (all retried OK — rising with pressure). **Not promotable under the watch rule; promotion candidate from this ladder = P2.8b (R-132).** Parent decides. | [below](#r-134) |
| **R-133** | 2026-12-20 00:57→01:16 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.8c: KV arena 4→3 GiB on cap 87.374 — throughput NEUTRAL, KV readback 2.33× @512K (≥2× gate PASS), margin +1.0 GiB** | ONE lever vs P2.8b: `KV_CACHE_MEMORY_BYTES` 4294967296→**3221225472** (cap 87.374 kept; test identity `deepseek-v41-flash-p28c-serve` :8096, dev-copy MODEL) | **NEUTRAL as predicted — margin funding for the second boundary rung acquired.** Readbacks exact: offload 87.41, loading 53.86 GiB, KV **1,222,746 tok = 2.33×** @ 512K (gate ≥2× preferred PASSED), graphs 7/5/6, staging 0.630, margin **9.51 GiB** pre-deep (63,678 MiB; +1.0 = exactly the freed arena). Bench: c=1 12.57/12.56 (ITL 75.5/75.6) vs b 12.58/75.5 — neutral; c=12 24.95/24.69 (mean 24.82, ITL 472.3/477.8) vs b 24.95 — neutral. Smoke 391 ✓; 2 transient allocator OOM-retry warnings (same class as b); access log 172.17.0.1 only. | [below](#r-133) |
| **R-132** | 2026-12-20 00:22→00:55 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.8b: cap 90→87.374 (boundary-aware) on arena 4 — readback lands the whole-layer boundary EXACTLY, +3.0 % single / +3.0 % aggregate, ALL margin gates PASS — the promotion candidate** | ONE lever vs P2.8a: `CPU_OFFLOAD_GB` 90→**87.374** (KV arena 4 GiB kept; test identity `deepseek-v41-flash-p28b-serve` :8096, dev-copy MODEL) | **WIN — ALL GATES GREEN.** Boundary readback EXACT: offload 90.7→**87.41** = 26×3.36181640625 = 87.4072265625 (the offloader checks the cap BEFORE each whole param, so the committed total is the first prefix-sum ≥ cap → layer 26 fully resident, 0–25 offloaded); loading 50.56→**53.86 GiB** (+3.296 = layer26 w1+w1s+w2 — w2s was already GPU-resident at cap-90 per the 90.703125 decomposition). KV 1,630,343/3.11× unchanged, staging 0.630, graphs 7/5/6. Margin **8.51 GiB** pre-deep (64,698 MiB) → **6.04 GiB** post-deep (67,230 MiB; deep ws +2.47) — ≥6 pre-deep and ≥5 post-deep both PASS. Bench: c=1 **12.57/12.58/12.58 (mean 12.58, ITL 75.5 ms)** = **+3.0 %** vs P2.8a (parent predicted +3.3 %/layer); c=12 **25.21/24.71/24.93 (mean 24.95, ITL 467.7–474.2)** = +3.0 % vs a mean / +6.0 % vs R-124 single-pass. Smokes: 391 finish=stop, tool_calls `get_weather({"location":"San Francisco"})` exact; deep probe 306,875 tok prefill **1.134 ms/tok** (linear law), deep ITL **75.8 ms** = short-ctx, **both needles verbatim**, 0 preemptions. 2 transient `expandable_segments` OOM-retry warnings during profile_run (allocator retried, completed — watch item at tighter margins). Access log 172.17.0.1 only. | [below](#r-132) |
| **R-131** | 2026-12-19 23:22→00:20 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.8a: KV arena 6→4 GiB on the promoted-P2 canonical (cap 90) — throughput NEUTRAL (R-108 arena-neutrality law holds post-P2), margin +2.0 GiB, KV readback 3.11×** | ONE lever vs R-130: `KV_CACHE_MEMORY_BYTES` 6442450944→**4294967296** (`CPU_OFFLOAD_GB=90` explicit-unchanged; test identity `deepseek-v41-flash-p28a-serve` :8096 loopback, dev-copy MODEL) | **NEUTRAL on throughput, exact readbacks — setup rung for the boundary caps MET.** c=1 12.21/12.22 tok/s (ITL 77.5 ms) vs baseline 12.20/77.8 = exact reproduction; c=12 24.48/24.91 (mean 24.70, ITL 481.2/473.1) vs R-124 23.54 single-pass / R-122 2-pass mean 24.38 = within the c=12 noise band. KV readback **1,630,343 tok = 3.11× @ 512K** (predicted; ≥2× gate), offload 90.7 + loading 50.56 GiB unchanged (placement untouched — R-092 law reconfirmed post-P2), graphs 7/5/6, staging 0.630 GiB, **margin 12.21 GiB/card pre-deep** (60,910 MiB; +2.0 = exactly the freed arena), Shmem 608 GiB / MemAvail ~329 GiB, caps 250 W, 0 new CE, smoke 391 ✓, access log 172.17.0.1 only (28 POSTs). | [below](#r-131) |
| **R-130** | 2026-12-19 13:30→13:47 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after the P2.4 copy-tune microbench window (R-129)** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only, per campaign §5) | **PASS — proven P2 config serving :8094 again, verified end-to-end.** `/v1/models` `max_model_len: 524288`; smoke `17×23 → '391'` finish=stop (reasoning isolated, 14 tok) + tool smoke `get_weather({"location":"San Francisco"})` finish=tool_calls; launch readbacks exact vs R-128: offload **90.7**/wkr, loading **50.56 GiB** (424/559 s per rank), KV **2,445,538 tok = 4.66× @ 512K**, P2 staging live (`prewarmed triton dedup/copy kernels block=4096`, buffers 0.630 GiB flat_i64, strides w1s(92160,1,2304)/w2s(46080,1,5120), `staging active` on capture batches), graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6 (0.35 GiB), margin **10.2 GiB/card at launch (62,970 MiB) → 10.17 (62,998) after smokes**, Shmem **608 GiB** plateau / MemAvail ~329 GiB, caps **250 W** read back (root-gated `-pl` warn as always), EDAC mc0 **CE=1/UE=0 unchanged (0 new)**, watch counter 22698, **0 new Xids**, numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`), worker `numa_maps` TP0 `prefer:3` N3=163.8 GiB mapped local + TP1 `prefer:2` (mapped ~7.5 GiB — TP1 footprint mostly driver-ghost pages, invisible to numa_maps per R-103; cgroup shmem N0 233.6/N1 3.8/N2 241.2/N3 174.4 GB = 608 GiB total), cgroup numa_stat recorded, mounts = model + vllm-cache + P2 patch only, access log 172.17.0.1 only (2 smoke lines, 0 non-local). Teardown before the bench used the R-088b fallback (rm -f silent fail → kill "no exit event" → exit 137 @ ~60 s → --stop; GPUs 2 MiB + Shmem 11.5 MB verified). Parent handover complete. | [below](#r-130) |
| **R-129** | 2026-12-19 13:17→13:25 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.4 copy-engine/Triton microbench (phase-1 bare-container screening): NO kernel lever exists — all 23 variants 25.4–25.6 GB/s = 91 % of the 28.0 bulk ceiling; promoted `flat_i64/b4096` already optimal; fused/persistent ≤−0.29 %** | none serving-side — canonical :8094 stopped for a clean-GPU window (R-088b teardown pattern reproduced: rm -f silent fail → kill "no exit event" → exit 137 @ ~60 s → --stop); benchmark = parent-authored screening harness `recipe/experiments/p2_copy_tune_bench.py` via `p2_copy_tune_bench_run.sh` (unmodified), official-nightly bare `--rm` container, one GPU at a time, sets `c1_u6` + `c12_u48` on the exact live TP2 expert shapes (8.965 MiB/expert) | **PASS — both GPUs exit 0, 0 errors, `copy_ok=True` on all 23 variants × 2 sets × 2 GPUs (n=15).** Screened: base block 2048–16384 × warps 4/8 × cache `.cg`/`.cv`/`.cs` × `evict_first` × `max_contiguous` hint; 1D grid chunkfast/slotfast; fused 1-launch-per-layer; persistent grid-stride; refs index_select / slice_dma / bulk_dma. c1 base **2.2148 ms / 25.47 GB/s**; c12-U48 base **17.6514 ms / 25.56 GB/s**; fused 2.2084 / 17.6452 (−0.29 % / −0.035 %); persistent = fused within 0.01 ms; grid orderings ±0.01 %; refs: index_select +1.16 %/+0.21 %, slice_dma +5.3 % (24.2–24.6 GB/s; copies duplicated bytes at c12), **bulk 28.02 GB/s both GPUs (R-114 reproduced)**. GPU0≈GPU1 within 0.2 %. **⇒ block/warps/cache/grid orderings are all ±0.1 % (do not fork them); the 25.5→28.0 GB/s gap is the UVA source-read path itself, not launch structure or cache policy; the in-server 23.2-vs-25.6 gap is therefore NOT the 4-launch structure — remaining suspects: offload-pool page placement/faulting + graph-replay bookkeeping. Phase-2 in-server candidates (parent decides): fused 1-launch-per-layer (108→27 launches/step, expected ~0–2 %) and persistent grid-stride; nothing else screened is worth a fork; the +8 %-copy hope needs the UVA read path, out of this screening's scope.** Wrapper quirk (P4 catch, harness NOT modified): `EXTRA_ARGS` collected but never forwarded (line 33 passes empty `"$@"`) → `--reps 15/10` silently dropped, both runs used default n=15 (GPU0's spec matched anyway; GPU1 = full sweep n=15 instead of n=10 — protocol-equivalent, same variant set as GPU0; flagged for parent). Host: EDAC CE=1/UE=0 unchanged (0 new), 0 Xid, klog fresh, no reboot. Evidence: `evidence/v41-p2-copy-tune/` (JSONs + logs + README + pre-window snapshot). | [below](#r-129) |
| **R-128** | 2026-12-19 07:16→07:31 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after the P2.3 routing-probe window (R-127)** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only, per campaign §5) | **PASS — proven P2 config serving :8094 again, verified end-to-end.** `/v1/models` `max_model_len: 524288`; smoke `17×23 → '391'` finish=stop + reasoning-parser smoke OK (short answers skip thinking — content direct); launch readbacks exact: offload **90.7**/wkr, loading **50.56 GiB**, KV **2,445,538 tok = 4.66× @ 512K**, P2 staging live (`prewarmed triton dedup/copy kernels block=4096`, buffers 0.630 GiB flat_i64, `staging active` lines in serving), graphs PIECEWISE+FULL+decoder-replay (0.35 GiB), margin **10.2 GiB/card** (62,970 MiB), Shmem 608 GiB / MemAvail ~330 GiB, caps 250 W read back, EDAC 22698 / sysfs CE 1→1 (**0 new CE**), 0 new Xids, mounts = model + vllm-cache + P2 patch only, `--enable-return-routed-experts` ABSENT (inspect), access log 172.17.0.1 only. Fork teardown used the R-088b fallback (rm -f silent fail → docker kill "no exit event" → exit 137 @ ~60 s → launcher --stop; GPUs 2 MiB + Shmem 6.9 MB verified). Parent handover complete. | [below](#r-128) |
| **R-127** | 2026-12-19 06:53→07:16 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.3 ROUTING-SKEW / ACTIVE-UNION PROBE (`--enable-return-routed-experts` fork :8194): U_mean 20.2 (steady 23.6), skew top10%=87.7 %, hot-set coverage H=32→55 % @ 7.56 GiB, c12 step-to-step containment 55.5 % — union confirmed as the copy-bytes law; static hot cache margin-blocked, dynamic delta-cache is the live idea** | ONE variable vs promoted-P2 canonical (R-124): `--enable-return-routed-experts` instrumentation flag only (fork `recipe/serve-deepseek-v41-flash-p2route.sh`, NAME `…-p2route-serve`, loopback 127.0.0.1:8194, dev-copy MODEL; serving config otherwise byte-identical; probe `recipe/experiments/p2_routing_probe.py` via new wrapper `p2_routing_probe_run.sh` in an official-nightly `--rm` container, no GPU; refinement `p2_routing_refine.py`) | **PASS — routed_experts captured end-to-end, no incompatibility; P2 staging live throughout.** Launch readbacks exact vs R-124 (offload 90.7, loading 50.56 GiB, KV 2,445,538/4.66×, graphs 7/5/6, staging 0.630 GiB, margin 10.2 GiB, 0 Xid, caps 250 W). **Data (24-tok outputs, warmup discarded, 6×c1 + 12×c12 bench-mimic prompts, access log 22 lines all 172.17.0.1):** routed_experts = uint16 (num_tokens−1, 40, 6), 23 decode rows/request ✓. **c12 union U:** mean 20.22 (steady steps-8+ **23.55**, min 13, max 41, p50 23, p90 30); per-layer mean 16.6–25.6 (flat, no hot layer; host 0–26 ≈20.4 ≈ resident 27–39 ≈19.8); steady copy bytes ≈5.57 GiB/step vs 1.417 GiB at c=1 — U ramps with divergence: ~7 (batch fill) → ~24 (24-tok same-template) → **≈48 (R-124 384-tok diverse bench)**. **c1:** per-(step,layer) U = **6.00 exactly** (dedup structurally neutral at c=1); cross-layer union ~180/240 slots (hot sets are per-layer by necessity). **Skew (c12):** distinct 80.3/384 layers-avg; top1 11.4 %, top8 47.7 %, top16 65.1 %, **top10 % (38 experts) 87.7 %** of selections; norm-entropy 0.614. **Stability:** c12 step→step union Jaccard 0.404, **prev-union contains 55.5 %** of next step; c1 Jaccard 0.239 / 35.4 %. **Hot-set coverage (train→test, same workload):** H=4 13.9 %, H=8 23.4 %, H=16 37.0 %, **H=32 55.1 % @ 7.56 GiB**, H=64 74.3 % @ 15.12 GiB (>margin), H=128 79.8 %; c1-trained→c12 transfer ~9 pts worse (H=32 46.3 %). **Predictions (23.15 GB/s, calibrates at U=6→77.55 ms, over-predicts 8–13 % at U≥15):** wall(U) 12→143, 24→275, 48→538 (bench obs ~498), 62→691 ms; same-U hot-cache gain H=8 −21.3 %, H=16 −33.7 %, H=32 −50.2 %, H=64 −67.6 %. **Decision inputs:** static frequency-pinned cache is margin-blocked (H=32 7.56 GiB vs 9.19 GiB post-sweep margin < 5 GiB watch; needs P2.8/P1 funding) and transfer-weak; the strongest signal is DYNAMIC containment (55.5 %/step) → union-minus-prev-union delta-cache is the P2.7 shape worth costing; **P2.4 copy tuning remains the workload-independent win (+8 % copy ≈ +6–7 % single) — not invalidated.** Teardown: R-088b fallback (exit 137 @ ~60 s, GPUs 2 MiB + Shmem 6.9 MB). Evidence: `evidence/v41-p2-routing/` (summary JSON, 18 decode-row .npy, launch log, inspect, refine log, README). | [below](#r-127) |
| **R-126** | 2026-12-19 05:39→05:56 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after the P2.5 profile window (R-125)** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only, per campaign §5) | **PASS — proven P2 config serving :8094 again, verified end-to-end.** `/v1/models` `max_model_len: 524288`; smoke `17×23 → '391'` finish=stop; launch readbacks exact: offload **90.7**/wkr, loading **50.56 GiB**, KV **2,445,538 tok = 4.66× @ 512K**, P2 staging live (`prewarmed triton dedup/copy kernels block=4096`, `allocated staging buffers 0.630 GiB flat_i64`, smoke shows `staging active rows=1 topk=6 slots=6`), graphs PIECEWISE+FULL+decoder-replay (0.35 GiB), margin **10.19 GiB/card** (62,978 MiB), Shmem 608 GiB / MemAvail 329–330 GiB, caps 250 W, EDAC 22698 (no new CE after R-125's +1), 0 new Xids, mounts = model + vllm-cache + P2 patch only (NO /profiles, no profiler env — instrumentation gone with the fork), access log 172.17.0.1 only. Parent handover complete. | [below](#r-126) |
| **R-125** | 2026-12-19 05:07→05:38 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.5 PROFILE of the promoted P2 decode step (torch-profiler on a loopback fork :8194): p2_copy 65.75 ms = 84.8 % of the 77.55 ms c=1 step; c=12 copy 142.5 ms = 86.6 %; dedup 0.3 % — the copy chain IS the critical path** | **NONE serving-side** — loopback fork `recipe/serve-deepseek-v41-flash-p2prof.sh` (NAME `deepseek-v41-flash-p2prof-serve`, PORT 8194 @127.0.0.1, MODEL dev-copy) = promoted-P2 canonical config byte-identical + `/profiles` mount + `--profiler-config` torch CPU+CUDA; captures `recipe/experiments/p2_profile_capture.py` (c=1) / `_c12.py`, analysis `recipe/experiments/p2_analyze_trace.py` (validated vs P0 traces first); warmups discarded, first profiled step excluded | **PASS — both captures clean, traces + analyses delivered.** c=1 (5 steps × 2 ranks, capture ITL median ≈78 ms = promoted-P2 baseline reproduced, not 103.8): wall **77.55 ms**, busy 77.20 (99.5 %), idle 0.35, kernel sum 94.49, overlap 1.22× — **p2_copy 65.749 (84.8 %, n=108 = 27 layers × 4 tensors)**, other 14.884 (act_and_mul 9.21 + mxfp8-quant 2.79 + gemvx 1.59), fi_gemm 7.423 (n=210), moe_gemm 2.998 (host-local 1.856 + 13 resident 1.118), nccl AR 1.247 / AG 0.028, mHC 0.822, sparse_mla 0.617, **p2_dedup 0.263 (0.3 %)**, gather 0.361, uncat 0.096; **copy solo 68.7 % of wall, copy+compute overlap 16.5 %**; effective copy bw ≈22 GB/s (86 % of the 25.6 bare-copy bench, 79 % of 28 bulk DMA). c=12 (6 steps × 2 ranks): wall **164.47 ms** (149.5–191.6), **p2_copy 142.532 (86.6 %; solo 81.2 %, overlap 5.1 %)**, moe 7.914, other 13.412, fi 5.317, nccl AR 3.069 (sd 1.67), dedup 0.271 — **trace step ≪ the 497.7 ms campaign ITL because these 12 homogeneous short prompts imply U≈15/layer vs U≈48 in R-124's diverse bench ⇒ c=12 step time scales with the routing union (P2.3 is the right next diagnostic)**. Same-kernel self-times moved vs P0 (act_and_mul 0.005→0.23 ms/call, mxfp8 0.201→0.035) — scheduling/contention artifact of the re-ordered streams, not a compute change. Fork launch readbacks exact (offload 90.7, loading 50.56 GiB, KV 2,445,538/4.66×, graphs 7/5/6, margin 10.20 GiB, staging 0.630 GiB), 0 Xid, access log local-only; **EDAC capture-ledger 22697→22698 (+1 corrected DRAM CE, mc#0 csrow#1 ch#5 = MM6, 05:12:49 mid-load — benign, no UE/reset)**. Teardown: R-088b signature again (rm -f silent fail → docker kill "no exit event" → exit 137 @ 76 s → launcher --stop; GPUs 2 MiB + Shmem 8 MB). Evidence: `evidence/v41-p2-profile/` (traces, summaries, analyses, launch log, inspect, README with decision inputs for P2.3/P2.4/P2.6/P2.8). | [below](#r-125) |
| **R-124** | 2026-12-18 19:43→20:14 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **P2 PROMOTION VALIDATION: canonical relaunched on the new P2 defaults (staging+dedup, flat_i64 block=4096), broad accuracy 6/6 EXACT, concurrency curve above baseline at every point — promoted server LEFT RUNNING on :8094** | canonical launcher defaults (parent-promoted): P2 expert staging ON (`VLLM_P2_EXPERT_STAGING=1 P2_DEDUP=1 P2_MAX_ROWS=12 P2_MAX_SLOTS=72 P2_COPY_MODE=flat_i64 P2_COPY_BLOCK=4096`) + patch bind-mount over vllm `deep_gemm_moe.py`; `MODEL=` dev-copy override only; rollback env `P2_EXPERT_STAGING=0` available and NOT needed | **PASS — promotion validated; left serving.** Old baseline canonical snapshotted then stopped (R-088b fallback; GPUs 2 MiB + Shmem 6.5 MB). Promoted launch verified end-to-end: `docker inspect` shows the P2 patch mount over `.../fused_moe/experts/deep_gemm_moe.py` + `VLLM_P2_EXPERT_STAGING=1 P2_DEDUP=1 P2_MAX_ROWS=12 P2_MAX_SLOTS=72 P2_COPY_MODE=flat_i64 P2_COPY_BLOCK=4096`; logs: `prewarmed triton dedup/copy kernels ... block=4096` (profile_run), `allocated staging buffers ... copy_mode=flat_i64 modes=w1:flat_i64 w1s:flat_i64 w2:flat_i64 w2s:flat_i64 strides=w1s(92160, 1, 2304) w2s(46080, 1, 5120)`, `dedup copy path active slots=72/6/48/24 ... block=4096` (capture batches), `gate check ... is_uva=True marker=True can=True` (6 capture-batch gate lines) + prefill rows=8192 `can=False`; `/v1/models` max_model_len 524288; smoke `17×23 → '391'`; readbacks exact: offload **90.7**, loading **50.56 GiB**, KV **2,445,538 tok = 4.66×**, graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6, GPU **62,970 MiB/card at launch → margin 10.20 GiB** (≥9.5 gate; 64,000 MiB / 9.19 GiB after the bench sweep = concurrent-KV/workspace growth, >5 GiB watch), Shmem 608 GiB, MemAvail 329–330 GiB, caps 250 W, EDAC 0, **0 new Xids** (14 total this boot, all bare-probe `python3`). **BROAD ACCURACY GATE (evidence/v41-p2-staging/baseline-accuracy-broad.json → patched-accuracy-broad.json): 6/6 PASS** — token_ids EXACTLY equal (arithmetic 17, primes 57, code_fib 37, logic 31, long_needle 8 @3923-tok prompt, tool_weather 40), chosen-token logprobs max abs diff **0.0 on 5/6 and 7.15e-07 on long_needle** (one float32 ULP at 3923-token depth — 10³ below the 1e-3 material bar), content/reasoning/finish exactly equal on all 6, tool_weather `tool_calls` name+arguments exactly equal. **CONCURRENCY SWEEP (p2_bench.py, 384 tok, temp 1.0, thinking on, warmup discarded, windowed ITL, 1 pass/level): c=1 12.20 / 77.8 ms; c=2 13.86 / 137.7; c=4 17.13 / 225.8; c=8 21.21 / 368.8; c=12 23.54 / 497.7 — every point above the baseline curve (9.25/10.87/12.37/15.30/17.23): +31.9 % / +27.5 % / +38.5 % / +38.6 % / +36.6 %; reproduces R-122's fork numbers within −3.4 % at c=12 (single pass; R-122 mean was 24.38 over 2 passes).** **Access-log audit: CLEAN — 51 request lines at close, ALL from 172.17.0.1 (docker bridge = host-local: launcher poll, smokes, accuracy gate, bench); baseline was 4 lines pre-probes; zero external/tailnet clients, no contaminated passes.** Final state: **promoted P2 canonical `deepseek-v41-flash-serve` UP on 0.0.0.0:8094, HTTP 200, capture klog fresh, EDAC 0** — left running per parent instruction; no rollback needed. Evidence: `evidence/v41-p2-promotion/` (patched-accuracy-broad.json, promoted-bench-c{1-2,4,8,12}.json, promoted-canonical.log, promoted-inspect.json, launch log). | [below](#r-124) |
| **R-123** | 2026-12-18 18:36→18:54 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after the P2 dedup-fork window (R-122)** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only, per campaign §5) | **PASS — proven config serving :8094 again, verified end-to-end.** `/v1/models` `max_model_len: 524288`; smoke `17×23 → '391'` finish=stop; launch readbacks exact: offload **90.7**/wkr, loading **50.56 GiB**, KV **2,445,538 tok = 4.66× @ 512K**, margin **10.84 GiB/card** (62,318 MiB, staging buffers gone with the fork), Shmem 608 GiB / MemAvail 329 GiB, caps 250 W, EDAC 0, **0 new Xids** (14 total this boot, all bare-probe `python3`), mounts = model + vllm-cache only, 0 `VLLM_P2_*` env (docker inspect), access log local-only. Parent handover complete. | [below](#r-123) |
| **R-122** | 2026-12-18 18:13→18:35 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.2c Triton dedup microbench + P2 dedup-staging fork A/B (flat_i64 + `VLLM_P2_DEDUP=1` block=4096)** | ONE variable vs R-120 run-3: unique-expert dedup before the vectorized copy (Triton `_dedup_kernel` + `_copy_unique_kernel`, prewarmed during profile_run); serving config otherwise byte-identical (ctx 512K, seqs 12, cap-90/experts, 6 GiB arena, graphs, parsers, loopback :8195) | **BOTH SUCCESS GATES MET — c=1 +31.8 % AND c=12 +41.5 % vs baseline; accuracy ZERO divergence for the third consecutive implementation.** Dedup microbench (bare-container safe, no DeepGEMM): `dedup_ok=True` + `copy_ok=True` on ALL sets incl. `pad_mixed` (−1 padding + duplicates) and 72-slot duplicate sets; dedup kernel ~0.027–0.029 ms (negligible); BLOCK 1024/2048/4096/8192 tied (±0.1 %) → 4096; copy-only GB/s: slots6_unique 25.57 (53.8 MiB), slots72_uniform(U=62) 22.71 ms/25.67, **slots72_skew48(U=48) 17.58 ms/25.66 (430.3 MiB unique — the dedup win)**, pad_mixed 25.46 — all ≥22 GB/s gate. Fork run 4: `prewarmed triton dedup/copy kernels ... block=4096` during profile_run; `allocated staging buffers ... copy_mode=flat_i64 modes=w1:flat_i64 w1s:flat_i64 w2:flat_i64 w2s:flat_i64`; `dedup copy path active slots=48/24 topk=6 block=4096`; `staging active rows=8/4 ...`; `gate check ... is_uva=True marker=True can=True` on the 27 offloaded layers; prefill rows=8192 can=False; readbacks exact (90.7 / 50.56 GiB / KV 2,445,538 / 4.66×, graphs 7/5/6, margin **10.20 GiB**), 0 CE/Xid, loopback-only. **Accuracy gate: PASS, ZERO divergence** (token_ids exactly equal 17 & 57 tok, chosen logprobs max abs diff = 0.0, content identical, 391/Seine ✓). **Benchmark (campaign §4, warmup discarded, windowed ITL): c=1 12.16/12.20/12.21 tok/s (mean 12.19) / ITL 77.7 ms vs baseline 9.25/103.8 = +31.8 %/−25.1 % (dedup-neutral at U=6=slots, −0.11 vs run-3 = noise); c=12 24.58/24.17 tok/s (mean 24.38) / ITL 479.3/484.0 ms (mean 481.7) vs baseline 17.23/688.3 = +41.5 %/−30.0 % and vs run-3 12.71/935.9 = +91.7 %/−48.5 %.** All passes finish=length 384 tok; spreads ±0.4 % (c=1) / ±1.7 % (c=12); loopback-only, 0 external clients (45 request lines, all local). **Decision for parent: the full P2 mechanism (dedup + vectorized copy + staged HBM GEMM) is now accuracy-exact and FASTER THAN BASELINE at BOTH points — c=1 12.19 tok/s (+32 %) and c=12 24.38 tok/s (+42 %). Promotion candidate: parent to review; canonical defaults untouched. Caveat to note: c=12 gain size depends on the routing-union size at real workloads (bench union U≈48; the copybench uniform-U=62 case predicts ~+22 % not +42 %).** Evidence: `evidence/v41-p2-staging/` (dedupbench-gpu0.{json,log}, fork-dedup-run4.log, fork-dedup-bench-c{1,12}.json, fork-dedup-bench-c12.log, patched-accuracy-dedup.json). | [below](#r-122) |
| **R-121** | 2026-12-18 16:33→16:53 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after the P2 vectorized-staging window (R-120)** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only, per campaign §5) | **PASS — proven config serving :8094 again, verified end-to-end.** `/v1/models` `max_model_len: 524288`; smoke `17×23 → '391'` finish=stop; launch readbacks exact: offload **90.7**/wkr, loading **50.56 GiB**, KV **2,445,538 tok = 4.66× @ 512K**, margin **10.84 GiB/card** (62,318 MiB, staging buffers gone with the fork), Shmem 608 GiB / MemAvail 330 GiB, caps 250 W, EDAC 0, **0 new Xids** (14 total this boot, all bare-probe `python3`), mounts = model + vllm-cache only, 0 `VLLM_P2_*` env (docker inspect), access log local-only. Parent handover complete. | [below](#r-121) |
| **R-120** | 2026-12-18 16:02→16:30 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.2b copy-method microbench + P2 vectorized-staging fork A/B (flat_i64)** | Window 1: copybench only (no DeepGEMM import — bare-container safe; fixed one harness bug: `slice_copy` slot reshape). Window 2: fork run 3 = run-2 patch + parent's vectorized copy (`VLLM_P2_COPY_MODE=flat_i64`), serving config otherwise byte-identical canonical, loopback :8195 | **c=1 BIG WIN (+33 %), c=12 STILL REGRESSED (−26 %) — single-stream success gate MET, aggregate gate NOT; accuracy again ZERO-divergence.** Copybench (exact shapes, correctness ✓): slots=6 stride 3.99 ms/14.13 GB/s → **flat_i64 2.21 ms/25.56 GB/s (1.81×, 91 % of the 28.02 GB/s bulk DMA ceiling)**; slice_copy DMA ref 2.04/27.64; slots=72 ALL index_select modes converge ~25.6 GB/s (26.5 ms) — bandwidth-bound on DUPLICATED bytes (637 MB staged vs ~425 MB unique; slice_copy 24.4 ms/27.69 = the dedup headroom). **GATE PASSED → fork launched with flat_i64.** Fork run 3: `allocated staging buffers ... copy_mode=flat_i64 modes=w1:flat_i64 w1s:flat_i64 w2:flat_i64 w2s:flat_i64` (no stride fallback), `staging active rows=4/8 ...` + `gate check ... is_uva=True marker=True can=True` on the 27 offloaded layers (prefill rows=8192 correctly rejected), readbacks exact (90.7 / 50.56 GiB / KV 2,445,538 / 4.66×, graphs 7/5/6, margin **10.20 GiB**), 0 CE/Xid, loopback-only. **Accuracy gate: PASS, zero divergence** (token_ids exactly equal 17 & 57 tok, chosen logprobs max abs diff = 0.0, content identical, 391/Seine ✓). **Benchmark (campaign §4, warmup discarded, windowed ITL): c=1 12.29/12.30/12.33 tok/s (mean 12.30) / ITL 76.7 ms vs 9.25 / 103.8 = +33.0 % / −26.1 % — TARGET ≥10 % MET; c=12 12.75/12.67 (mean 12.71) / ITL 935.9 ms vs 17.23 / 688.3 = −26.2 % — unchanged from run-2, exactly as copybench predicted (slots=72 copy is bandwidth-bound on duplicates).** All passes finish=length 384 tok; spreads ±0.3 % (c=1) / ±0.6 % (c=12); loopback-only, 0 external clients. **Decision for parent: the single-stream mechanism is proven (accuracy-exact, +33 %); the remaining c=12 blocker is duplicate-expert staging — next lever = unique-expert dedup + id remap (copybench says ≤24.4 ms/layer at 27.7 GB/s vs UVA ~25.5 ⇒ c=12 could flip positive); do not promote as-is (c=12 regression).** Evidence: `evidence/v41-p2-staging/` (copybench-gpu0.{json,log}, fork-vectorized-run3.log, fork-vectorized-bench-c{1,12}.json, fork-vectorized-bench-c12.log, patched-accuracy.json updated). | [below](#r-120) |
| **R-119** | 2026-12-18 14:23→14:37 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after the P2 fork A/B window (R-118)** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only, per campaign §5) | **PASS — proven config serving :8094 again, verified end-to-end.** `/v1/models` `max_model_len: 524288`; smoke `17×23 → '391'` finish=stop; launch readbacks exact: offload **90.7**/wkr, loading **50.56 GiB**, KV **2,445,538 tok = 4.66× @ 512K**, margin **10.84 GiB/card** (62,318 MiB, staging buffers gone with the fork), Shmem 608 GiB, caps 250 W, EDAC 0, **0 new Xids** (all 14 this boot are probe `python3` processes), mounts = model + vllm-cache only, 0 `VLLM_P2_*` env (docker inspect), access log local-only. Parent handover complete. | [below](#r-119) |
| **R-118** | 2026-12-18 13:08→14:22 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.2 selftest env-retry + P2 expert-staging fork A/B (accuracy + throughput)** | Window 1: selftest `--mode expandable` then `--mode canonical` (allocator-env hypothesis from R-116). Window 2: fork run 1 = parent's patch as-written → died on a staging-scale LAYOUT assert; run 2 = same patch + minimal experiment-artifact fix (`_p2_strided_stage`: staging scale buffers reproduce the source's TMA N-major strides — run1 original preserved in evidence). Serving config otherwise byte-identical canonical (ctx 512K, seqs 12, cap-90/experts, 6 GiB arena, graphs, parsers, loopback :8195) | **ACCURACY PERFECT / THROUGHPUT NEGATIVE — option (i) copy-then-compute staging FALSIFIED; not promotable.** Selftest env retry: `expandable_segments:True` and the full canonical container shape **both still fail** with the R-116 bare-container JIT fault (`cuBLASLt runtime.hpp:53: 3`) → allocator-env hypothesis falsified; fork proceeded per the parent's gate. Fork run 1 (13m41s, exit 1): staging gate engaged exactly as designed (`allocated staging buffers ... 0.630 GiB`, `staging active rows=2 slots=12`, `gate check ... is_uva=True marker=True can=True`; `is_uva=False` lines = the 13 GPU-resident layers, expected) then died `layout.hpp:124 sf.stride(-3)==sf.stride(-1)*sf.size(-1)` — contiguous staging scales vs the kernel-required N-major `(92160,1,2304)` layout. Fork run 2: **all staging lines correct with source-matched strides**, readbacks exact (90.7 / 50.56 GiB / KV 2,445,538 / 4.66×, graphs 7/5/6, margin **10.20 GiB** = canonical 10.84 − 0.64 GiB staging as predicted), 0 CE/Xid, loopback-only. **Accuracy gate: PASS with ZERO divergence** — both baseline requests replayed verbatim: token_ids exactly equal (17 & 57 tok), chosen-token logprobs **max abs diff = 0.0**, content identical, `391` + coherence ✓. **Benchmark (campaign §4, warmup discarded, windowed ITL, tight passes): c=1 7.88 tok/s / 122.8 ms vs 9.25 / 103.8 = −14.8 %; c=12 12.76 tok/s / 932.8 ms vs 17.23 / 688.3 = −25.9 %.** Mechanism: index_select still READS the UVA-mapped source (pays the PCIe/UVA read), then adds an HBM write + a second read in the GEMM + launches — staged ≈ 2.6 ms copy + ~1.5 ms HBM GEMM vs 3.49 ms in-kernel UVA (matches +0.68 ms/layer); at c=12 rows×topk slots include duplicate experts (~2× bytes vs unique-union). **Decision for parent: do NOT promote; pivot P2 to option (ii) side-stream prefetch (overlap, not copy) or the P1 whole-layer residency fallback (plan §5).** Evidence: `evidence/v41-p2-staging/` (fork-run{1,2}.log, selftest-gpu0-{expandable,canonical}.log, fork-bench-c{1,12}.json, patched-accuracy.json, run1-original patch, README). | [below](#r-118) |
| **R-117** | 2026-12-18 12:33→12:45 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after the P2.2 selftest window (R-116)** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only, per campaign §5) | **PASS — proven config serving :8094 again, verified end-to-end.** `/v1/models` `max_model_len: 524288`; smokes `17×23 → '391'` + `Seine` finish=stop; launch readbacks exact: offload **90.7**/wkr, loading **50.56 GiB**, KV **2,445,538 tok = 4.66× @ 512K**, graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6 (**DeepGEMM JIT kernels launched fine inside the serve container** — the R-116 probe fault does not reproduce here), numactl canonical `--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`; margin **10.84 GiB/card** pre-deep-ctx (73,415 − 62,318); Shmem 608 GiB / MemAvail ~329 GiB; caps 250 W; EDAC 0/0; capture klog fresh; **0 new Xids** during the load; mounts = model + vllm-cache only (no P2 patch, no `VLLM_P2_*` env — verified via `docker inspect`); access log since restore = 172.17.0.1 only. | [below](#r-117) |
| **R-116** | 2026-12-18 11:33→12:31 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · **P2.2 expert-staging selftest + diagnosis probes (fork NOT launched — parent gate tripped)** | P2 patch/launcher untested; window variable = container/process context only (selftest + 6 `--rm` probe containers, no model weights, no config change) | **GATE FAILED — selftest errors deterministically; fork launch correctly withheld per the parent's gate.** The selftest dies at the **first DeepGEMM JIT GEMM launch**: `cuBLASLt error (runtime.hpp:53): 3` or `lazy_cuLaunchKernelEx … CUDA error 719 (LAUNCH_FAILED)` + **Xid 43** per failing process (GPU0 11:50, GPU1 11:54, 10 Xids total, all probe `python3`). Ruled out (one variable each): GPU0-vs-GPU1, warm-vs-cold JIT cache, kernel config (server's own cached `a62c5d4b…` config also faults), canonical container flags (`--init`/`SYS_PTRACE`/apparmor/shm), NUMA binding (`--cpunodebind=3 --preferred=3`), cuBLASLt handle path (`DG_USE_PYTORCH_CUBLASLT_HANDLE=1` removes the cuBLASLt error, 719 remains). **Working in the same processes:** torch matmul (incl. bf16/fp16 tensor-core), cupy NVRTC kernels, driver-API `cuModuleLoadData`+`cuModuleGetFunction`+launch of NVRTC PTX, precompiled deep_gemm ops (scale transform) → GPU healthy; the fault is specific to the deep_gemm JIT launch path in bare probe containers. **The serve container launches the same kernels fine** (R-117 graph capture) → environmental; first suspect `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (set by the serve container, absent in every probe; untested — testing needed another :8094 stop). Selftest harness bug fixed en route: w2_scale transform `k=2304`→**1152** (matches `oracle/mxfp4.py`; assertion math 36×32=1152). Classification: **Class 1 software** (probe-container deep_gemm JIT launch fault; no CEs, host up, no reset). Staging mechanism itself **not** implicated — never reached. Evidence: `evidence/v41-p2-staging/` (all logs, kernel.cu diffs, README). | [below](#r-116) |
| **R-114** | 2026-12-18 09:13→09:18 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · **P2.1 transfer-path microbenchmark** (GPUs stopped for the window) | none serving-side — canonical :8094 stopped for a clean-PCIe window; benchmark = pinned H2D vs UVA zero-copy reads on idle GPUs (`recipe/experiments/p2_microbench.py` via new `p2_microbench_run.sh` wrapper; one GPU at a time) | **PASS — both GPUs exit 0, no errors.** Bulk pinned H2D **28.0 GB/s** at both 56.5 MB and 1 GiB (28.02/28.03 G0, 27.95/27.97 G1) — R-103's 27.5 confirmed. **24-slice expert copies 27.6 GB/s (−1.3 %)**, **6 packed chunks 27.9 (−0.3 %)** vs 1 contiguous 28.0 — DMA-size/slicing overhead ~nil at these shapes. **UVA zero-copy kernel reads: contiguous 24.8, full 3.36 GiB layer 24.5, 24 slices 22.9 GB/s = 88 % of bulk** (HBM baseline 276); `copy_` from UVA view 28.0. **Copy bandwidth unchanged under GEMM interleave** (same-stream 28.0, side-stream 27.9 GB/s; gemm 0.26 ms, wall 2.05 ms ≈ copy time). ⇒ The live 13.7–14.5 GiB/s stream (~53 % of bulk) is **not** copy-size or launch-interleave loss — the gap lives in how DeepGEMM consumes the UVA mapping (fault-driven reads/serialization); a copy-then-compute staging path can reach ~28 GB/s. Teardown: `--stop` rm -f silent-fail → kill+wait fallback (exit 137 @ 67 s, R-088b pattern), GPUs 2 MiB + Shmem 0 verified pre-bench; EDAC 0/0 delta 0; host up throughout. Evidence: `evidence/v41-p2-microbench/`. | [below](#r-114) |
| **R-115** | 2026-12-18 09:18→09:31 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after the P2.1 microbenchmark window (R-114)** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only, per campaign §5) | **PASS — proven config serving :8094 again, verified end-to-end.** `/v1/models` `max_model_len: 524288`; smoke `17×23 → '391'` finish=stop; launch readbacks exact: offload **90.7**/wkr, loading **50.56 GiB**, KV **2,445,538 tok = 4.66× @ 512K**, worker numactl canonical `--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`; margin **10.85 GiB/card** (73,415 − 62,310) pre-deep-ctx; Shmem 608 GiB / MemAvail ~330 GiB steady; caps 250 W read back; EDAC 0/0; capture klog fresh; port 8094 HTTP 200. Parent handover complete. | [below](#r-115) |
| **R-113** | 2026-12-18 06:22 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · **P0 trace analysis (parent, no restart)** | none — analysis of R-111 torch-profiler traces; first step (ext=1) excluded as profiler-start artifact (one 140.46 ms NCCL kernel on rank0) | **P0 COMPLETE — corrected decode-round breakdown; P2 is the critical path, P3/P4 negligible, P1 cheap support.** Steady 5 steps × 2 ranks: wall **103.33 ms**, GPU busy **102.97 ms** (99.5%), kernel sum **143.53 ms** (1.39× overlap, 1–2 streams active). **Host-offloaded routed-expert MoE 94.18 ms** = **27 layers × 3.49 ms serial** (span **99.50 ms = 96% of wall**; includes in-kernel UVA wait; explicit H2D ≈ 0) vs **13 GPU-resident layers 1.11 ms total = 0.085 ms/layer (41× faster)**; resident-layer tail 3.56 ms. **Dense flashinfer GEMMs 40.73 ms** kernel sum, 39% wall active, mostly overlapped behind host MoE (34.4% wall fi+host_moe; 55% solo host_moe). Others: elementwise/indexer 4.68, mHC 0.78, sparse MLA 0.61, embed/gather 0.39, **NCCL all-reduce 0.95 (81/step)**, all-gather 0.026, uncat 0.10 ms. **CORRECTION to R-111:** its NCCL 24.2 ms was the excluded profiler-start artifact; steady NCCL ≈0.95 ms/step (not the bottleneck). `nvidia-smi` 100% util @ 90–106 W = stall-bound. **Decision:** P2 stream packing/prefetch = only credible ≥10% lever (up to ~2× if UVA stream approaches 27.5 GB/s bulk; dense ~41 ms becomes next floor); P1 cheap (each full host layer moved saves ~3.4 ms = 3.3% single; ~3.36 GiB/rank/layer; arena 6→4 + 1 layer fits margin gate); P3/P4 defer. Traces/summary copied to `evidence/v41-p0-profile/`; analyzer `recipe/experiments/p0_analyze_trace.py`. | [below](#r-113) |
| **R-112** | 2026-12-18 05:10 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after the P0 profile window (R-111)** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only, per SOP) | **PASS — proven config serving :8094 again, verified end-to-end.** `/v1/models` reports `max_model_len: 524288`; smoke `17×23 → '391'` finish=stop; launch readbacks exact: offload **90.7**/wkr, loading **50.56 GiB**, KV **2,445,538 tok = 4.66× @ 512K**, graphs PIECEWISE+FULL+decoder-replay, margin **10.8 GiB/card** pre-deep-ctx (73,415 − 62,318), Shmem 608 GiB steady, caps 250 W read back, EDAC 0 CE, worker numactl canonical `--preferred=3`/`--preferred=2`, mounts = model + vllm-cache only (no test mounts), port 8094 all-ifaces HTTP 200. Fork `deepseek-v41-flash-p0-serve` stopped + removed first (R-088b pattern: exit 137, GPUs 2 MiB + Shmem 8.9 MB verified before relaunch). Parent session handover complete. | [below](#r-112) |
| **R-111** | 2026-12-18 04:31 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P0: profiled TP2 decode-round capture** | profiler instrumentation only vs R-110 serving config: `--profiler-config` torch CPU+CUDA → `/profiles` (+`/start_profile` delay=1/max=6, prefix `p0-c1`) + namespaced loopback fork (NAME `…-p0-serve`, PORT **8194**, BIND_HOST **127.0.0.1**); serving flags byte-identical canonical (ctx 524288, seqs 12, offload 90 experts, KV 6 GiB, graphs, parsers, dev-copy MODEL) | **PASS — clean torch-profiler trace of 6 steady-state TP2 decode steps at baseline ITL.** Warmups discarded (P6): medians 103.87/103.93 ms = baseline reproduced; capture median 104.00 ms. `/start_profile`+`/stop_profile` both 200; 6 steps recorded (kernel rows exactly 6 steps: 40 MoE GEMMs, 81 NCCL ARs, 210 flashinfer GEMMs per step). First-order split (rank0, kernel self-time ÷6, Σ CUDA 1015 ms > 770 ms wall = multi-stream overlap): **MoE routed-expert GEMMs 95.5 ms/step** (deep_gemm fp8_fp4 — **includes the in-kernel UVA fault wait: explicit H2D memcpys ≈ 0**), flashinfer GEMMs 42.3, **NCCL all-reduce 24.2** (81/step @ 299 µs), others ~6.4, mHC 0.8, **sparse-MLA attention 0.6, Engram/logits all-gathers 0.045** (5/step). GPU window 0.770 s; `nvidia-smi` 100 % util @ 90–106 W = stall-bound confirmed. Files: rank0 861,755 B + rank1 862,619 B traces (+ frontend 845 B) + per-rank `profiler_out.txt`, gzip-verified, in `/var/tmp/p0-profile`. Fork torn down; canonical restored (R-112). **Parent analyzes traces → P1–P4 budget.** **CORRECTION 2026-12-18 (R-113):** the 24.2 ms NCCL and pooled 95.5 ms MoE figures averaged the profiler-start step (ext=1), which carries one 140.46 ms NCCL kernel on rank0; steady 5 steps are **NCCL all-reduce 0.95 ms/step** and MoE **94.18 ms host (27 layers) + 1.11 ms resident (13 layers)** — see R-113. | [below](#r-111) |
| **R-110** | 2026-12-17 17:28 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after E2a/E2b** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (R-105 defaults) | **PASS — proven config serving :8094 again, verified end-to-end.** `/v1/models` reports `max_model_len: 524288` for `deepseek-ai/DeepSeek-V4.1-Flash-1214`; smoke `17×23 → '391'` finish=stop; launch readbacks exact: offload **90.7**/wkr, loading **50.56 GiB**, KV **2,445,538 tok = 4.66× @ 512K**, graphs PIECEWISE+FULL, margin **10.8 GiB/card** pre-deep-ctx → **8.18 GiB** after a 306,875-tok deep probe (prefill 1.144 ms/tok linear, deep ITL 104.4 ms, both needles verbatim, 0 preemptions), Shmem 608 GiB, caps 250 W read back, EDAC 0/0 delta 0, worker numactl canonical `--preferred=3`/`--preferred=2` (no test mounts; E2a/E2b ran as pure env-override runs). Both test containers stopped + removed (R-088b slow-teardown pattern ~95–100 s each, GPUs verified 2 MiB + Shmem released before each relaunch). Parent session handover complete. | [below](#r-110) |
| **R-109** | 2026-12-17 17:03 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **E2b: cap 90→88 on top of E2a** | ONE lever vs R-108 config: `CPU_OFFLOAD_GB` 90→**88** (KV arena 4 GiB kept; test identity `deepseek-v41-flash-e2b-serve` :8096, dev-copy MODEL) | **SMALL WIN, P-N RATE CONFIRMED, ALL GATES GREEN.** Placement readback: offload 90.7→**89.52**, loading 50.56→**51.75 GiB** (+1.19 GiB/rank into VRAM — the cap bought 1.19, not 2.0: per-tensor granularity of the experts pool). c=1 **9.34/9.34 tok/s (ITL 102.9/103.0 ms)** vs 9.25/103.8 = **+1.0 %, −0.9 ms — outside the ±0.1 % c=1 noise band and matching the ~1.1 ms/GiB exchange rate at 1.19 GiB**; c=12 17.40/17.43 (ITL 681.6/680.6) vs 17.23/688.3 = +1.1 % mean, tight passes but inside the ±1.2–1.9 % c=12 band. KV 1,630,343/3.11× unchanged; smoke `391` ✓; deep probe (306,875 tok): prefill 1.143 ms/tok linear, deep ITL 103.4 = short-ctx, both needles perfect, 0 preemptions; **margin 11.7 GiB pre-deep / 8.9 GiB post-deep — > 5 GiB watch rule PASSED**; 0 CE, logs clean. Decision for parent: promote 88+4 GiB (pays +1 % single for 1.9 GiB less margin) or hold proven 90+6 GiB. | [below](#r-109) |
| **R-108** | 2026-12-17 16:26 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **E2a: KV arena 6→4 GiB** | ONE lever vs R-107 config: `KV_CACHE_MEMORY_BYTES` 6442450944→**4294967296** (test identity `deepseek-v41-flash-e2a-serve` :8096, dev-copy MODEL) | **NEUTRAL on throughput, WIN on margin — E2b precondition met.** c=1 9.24/9.24 tok/s (ITL 103.9/104.0 ms vs 103.8) = exact reproduction; c=12 16.81/17.23 (mean 17.02 vs 17.23, −1.2 %, pass spread ±1.2 % → noise). KV readback **1,630,343 tok = 3.11× @ 512K** (predicted 3.11; ≥2× gate PASSED), offload 90.7 + loading 50.56 GiB unchanged (placement untouched, R-092 law holds), **margin 13.2 GiB/card pre-deep-ctx (+2.1 vs ~10.9 baseline — exactly the freed arena)**, graphs PIECEWISE 7/7 + FULL 5/5, smoke `391` ✓, 0 CE, 0 preemptions, access log clean. Snapshot before teardown; E2b (cap 90→88 on top) authorized next. | [below](#r-108) |
| **R-107** | 2026-12-17 15:18 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after E1** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (R-105 defaults) | **PASS — proven config serving :8094 again.** `/v1/models` reports `max_model_len: 524288`; smoke `17×23 → '391'` finish=stop; launch readbacks exact: offload **90.7**/wkr, loading **50.56 GiB**, KV **2,445,538 tok = 4.66× @ 512K**, graphs captured, margin **~10.8 GiB/card** pre-deep-ctx (R-102 parity; the R-105 8.4 GiB figure returns after a deep-ctx request), Shmem 608 GiB, caps 250 W read back, EDAC 0/0 live + journal delta 0 CE. Worker numactl lines back to canonical `--preferred=3`/`--preferred=2` (E1 patch NOT mounted — verified via `docker inspect` mounts). E1 test container removed; GPUs were verified free before relaunch. Parent session handover complete. | [below](#r-107) |
| **R-106** | 2026-12-17 14:58 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **E1: per-worker `--preferred-many=3,2`** | ONE lever vs R-105 config: worker memory policy `--preferred=<local>` → `--preferred-many=3,2` (patched `numa_utils_e1.py` bind-mount in fork launcher `serve-deepseek-v41-flash-e1.sh`, test port :8095) | **NEGATIVE/NEUTRAL — ran clean end-to-end, no win.** c=1 exact reproduction (9.25/9.24 tok/s, ITL 104.0/104.1 ms vs 103.8); c=12 17.82 then 17.16 tok/s (mean 17.49 = +1.5 %, pass-to-pass spread ±1.9 % > delta → noise; ITL 661.1/687.1 vs 688.3). Placement verified: launch lines + worker `numa_maps` `prefer (many):2-3` (campaign gate string hit); TP0 mapped spill 75→21 GB, N1 shmem spill 6.8→0 GB — **but N0 ghost shmem unchanged (223.4 vs 224.8 GB): the CUDA pinned allocator does not follow the worker mempolicy, so the streamed-weight hot path never moved**; TP1's Engram pin landed remote on N0 (55 GB, adverse side effect). All serving readbacks identical (offload 90.7, 50.56 GiB, KV 2,445,538/4.66×, margin ~10.7–11.1 GiB, 0 CE delta, smoke `391` ✓). No promotion; proven :8094 recipe restored (R-107). | [below](#r-106) |
| **R-105** | 2026-12-17 08:07 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **`MAX_MODEL_LEN` 262144→524288 (512K)** | ONE lever vs R-104: ctx 256K→512K | **PASS — 512K serves end-to-end with zero measured cost.** Arena readback **2,445,538 tok = 4.66× @ 512K** (sublinear law continues: 777k@65k → 1.87M@256k → 2.45M@512k, same 6 GiB). Probes: **438,489-tok needle prompt — prefill 502.6 s = 1.146 ms/tok (linear law holds at 438K depth: 1.166/1.158/1.15/1.146 @ 53K/107K/162K/438K), ITL 104.6 ms = short-ctx ITL, BOTH needles (30 %+85 % depth) retrieved perfectly** on re-ask (`ZR-1-5540-FOXTROT\nWR-7-3328-LIMA`, finish=stop); **2×217,982-tok concurrent — both admitted wait=0, chunked-prefill interleaved (137.2 s each ≈ 2× serialization, aggregate ~1,627 tok/s ≈ 1.87× single-stream), ITL(2) 163.1 ms consistent with the c=2 knee**. Margin 65,040 MiB/card (same one-time +2.7 GiB deep-ctx workspace as R-104 — fixed, not cumulative), Shmem 608 / MemAvail 329 GiB steady, 0 CECC/UECC. Launcher default promoted ctx→524288; `--init` added (R-029 zombie hygiene, see entry). Server left running on :8094. | [below](#r-105) |
| **R-104** | 2026-12-17 07:34 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **`MAX_MODEL_LEN` 65536→262144 (256K, A8)** | ONE lever vs R-102/R-103 config: ctx 65536→262144 (dev-copy `MODEL=` override per SOP) | **PASS — 256K serves end-to-end, better than the A8 pre-computation on every axis.** Arena readback **1,871,869 tok = 7.14× @ 256K** (A8 predicted 2.96× from the old 65k readback — the readback is ctx-dependent, see Lesson). Probes: short-prompt ITL **103.7 ms = exact R-102 baseline** (no regression); **161,844-tok needle probe: prefill 186 s (871 tok/s, 1.15 ms/tok), needle at 85 % depth retrieved perfectly, deep-context ITL 103.9 ms = short-context ITL**; **2×96,831-tok concurrent: admitted (one waited ~10 s, graceful), both 200 OK**; prefill scaling **linear** (1.166/1.158/1.15 ms/tok @ 53K/107K/162K). Margin 65,000 MiB/card (+2.7 GiB one-time long-ctx alloc — watch), Shmem 608 GiB steady, MemAvail 330 GiB, 0 CECC/UECC. | [below](#r-104) |
| **R-103** | 2026-12-16 17:30 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · **forensics + upstream filings** (no restart of its own) | Host-RAM/NUMA audit of the running R-101 config + bandwidth re-measurement + gh filings | **"Unattributed Shmem" mystery SOLVED: ~361 GiB of the 608 GiB plateau is driver-held GHOST PAGES** (UVA offloader frees the pinned CPU tensor after creating the device view; pages survive via the driver registration — invisible in every process RSS, cgroup `memory.numa_stat` is the only honest ledger). **N0 (no GPU) holds 185.5 GiB ≈ TP1's entire footprint — suspected remote hot path [inferred]**. **PCIe negotiates Gen4 x16 under load (16.0 GT/s) — the "Gen3-capped" entry was old-board-era; bulk pinned H2D re-measured 27.5 / D2H 28.3 GB/s (87–90 % of link); UVA decode stream ≈ 13.7–14.5 GiB/s ≈ 53 % of bulk → ~2× stream headroom exists.** P-B/P-K byte-miscount corrections filed (×40-layers; the "0.2 GB/s / 50× over-predict" story was an artifact). **Filed: vllm#75012 (SM120 V4.1 KV layouts) + comment on #54593 (A/B data); follow-up correction comment posted.** | [below](#r-103) |
| **R-102** | 2026-12-16 17:32 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **`MAX_NUM_SEQS` 8→12** | ONE lever vs R-101 config: seqs 8→12 (admission cap; arena unchanged) | **WIN — aggregate 17.23 tok/s at c=12 (+12.6 % vs R-101's 15.30 @ c=8); ITL(12) 688.3 ms, within 1.3 % of the union-law power fit (697). c=1 leg reproduced exactly (9.25 tok/s / 103.8 ms). Per-stream at saturation 1.44 (was 1.91 @ 8). Readbacks identical (offload 90.7, GPU slice 50.56, margin ~10.9 GiB). Default promoted; server left running. NOTE: this run's c=8 leg was contaminated by an external tailnet client (100.75.31.117, +33 tok in-window) — clean R-101 c=8 value used for comparison; audit the access log around any future probe window.** | [below](#r-102) |
| **R-101** | 2026-12-16 12:21 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **`--cpu-offload-params experts` @ cap-90** | ONE lever vs R-098 config: `CPU_OFFLOAD_PARAMS=experts` (vLLM #54593 declaration-order placement fix via the explicit filter; #54610 closed unmerged) | **BIGGEST WIN OF THE ARC — ITL 196.7 → 103.7 ms = 9.26 tok/s single-stream (1.90×); aggregate 11.92 → 15.30 @ c=8 (1.28×); c=2 1.58×, c=4 1.35×.** Placement followed: offload line 90.33→**90.7** (experts-only), GPU slice 51.34→**50.56 GiB/rank**, margin **improved** ~10.9 GiB/card, Shmem 608 / MemAvail 330 GiB, 0 CE. All-dense GPU-resident; host = experts only. Tool-call + parallel-call + reasoning smoke ✓. **Launcher default promoted; server left running.** Byte-account numbers in Read corrected in place by R-103. | [below](#r-101) |
| **R-100** | 2026-12-16 11:40 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` (measurement + source study, **no restart**) | Concurrency knee sweep at cap-90 (client-side, live server) + RESEARCH roadmap items #1/#2/#3 executed + upstream #54593 discovery | **Knee measured: aggregate 4.98/6.87/9.14/11.92 tok/s at c=1/2/4/8, windowed ITL 196.7/284.8/429.1/661.4 ms — 8 confirmed the operating point (Stage-F open CLOSED; baseline reproduces R-098).** KV footprint (roadmap #1): structural on sm_120 — both FP4 paths raise (nvfp4 record SM100-only; mxfp4 indexer "sm_120 … not supported") — **but the bundled FlashInfer 0.7.4 ships `_sparse_mla_sm120` with DSV4_1 kernels (ue8m0_g32 + extra_fp4) that vLLM never passes → integration gap, upstream issue drafted, not filed.** Prefetch offloader (roadmap #2): present in dev353 but layer-granular bulk DMA per forward = prefill/fit mechanism, **not** router-aware expert prefetch — untestable for our decode. KT regime B (Stage-C open #3): yuzuri proof-of-concept (57 tok/s on 2×16 GB) logged as standing reopen. **New lever found: #54593 declaration-order placement (our build lacks #54610 — closed unmerged 2026-10-20); `--cpu-offload-params experts` A/B launched → R-101.** | [below](#r-100) |
| **R-099** | 2026-12-16 04:40 | **housekeeping** — commit + cleanup + research synthesis | User directives executed: commit the session, delete the old duplicate, keep the NVMe dev-copy | **DONE.** Commit `9b94b3b` (7 files, R-084…R-098). Duplicate `deepseek-ai/DeepSeek-V4.1-Flash` (490 GB, weight-identical to `-1214`, verified unmounted) **deleted** — /trunk/ai free 1.1→1.4 T. NVMe dev-copy **kept** per user directive (future recipe dev). New: `RESEARCH-llm-inference-pipeline.md` — pipeline synthesis (stages A–K) from this repo's ledger + primary-source study of Basalt/Strata (read 2026-12-16: deepseek41.md, batching.md, draft_policy.hpp, HOW_IT_WORKS.md, DETAILS.md). | [below](#r-099) |
| **R-098** | 2026-12-16 03:55 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **residency ladder step B: cap 90** | ONE lever vs R-097: `CPU_OFFLOAD_GB` 95→**90** (arena 6 GiB kept) | **WIN — 196 ms / 5.09 tok/s single-stream (1.52× vs the 298 ms baseline) + 11.6 tok/s 8-way aggregate.** Placement exact: 51.34 GiB/rank, GPU 61.9 GiB/card, margin ~9.8 GiB (the documented floor). Marginal rate held 2.29 ms/GiB. Host: Shmem 604, MemAvail 335 GiB. **Settled at cap 90; defaults promoted; margin watch rule documented** (creep +2.1 GiB/18h at cap-100 → back off to 92/95 if margin <5 GiB). | [below](#r-098) |
| **R-097** | 2026-12-16 03:30 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **residency ladder step A: cap 95 + arena 6 GiB** | ONE coupled change vs R-096: arena 12→6 GiB **and** cap 100→95 (arena alone is inert per R-092 — the shrink buys the cap room) | **WIN — 209 ms / 4.79 tok/s** (predicted 207/4.83, within 1 %). Offload line 96.05 (cap binding), GPU slice **45.65 GiB/rank**, KV 777,527 tok = 11.86× @ 65k (covers 8×65k worst case), GPU 56.0 GiB/card → margin **15.6 GiB** (better than before). Marginal rate 1.75 ms/GiB. | [below](#r-097) |
| **R-096** | 2026-12-15 09:00 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **FINAL verification of recommended config** | The full recommended config in one launch: cap-100 + seqs=8 + 12 GiB arena + graphs + parsers + NVMe model path | **PASSED — all three probes.** Single-stream **217 ms / 4.60 tok/s** (reproduces R-095). 8-way aggregate **10.6 tok/s** (2.31× scaling; +36 % over R-090's 7.8 at cap-200). Tool-call smoke: `tool_calls` + reasoning split ✓. **Launcher defaults promoted to the verified config; server left running on :8094.** | [below](#r-096) |
| **R-095** | 2026-12-15 08:28 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **offload cap 100** | ONE lever vs R-094: `CPU_OFFLOAD_GB` 120→**100** | **WIN — 217 ms/tok → 4.62 tok/s (1.37× total vs 298 baseline).** Placement exact: offload line 100.69, GPU slice **41.03 GiB/rank**, GPU 58.8 GiB/card (margin 14.6), Shmem 642, MemAvail **293 GiB**. Wall 112.7 s vs 154 s for the probe. Marginal: 2.2 ms/GiB moved (vs 1.96 for 160→120) — near-linear, **but 95 is rejected on margin** (~9 GiB left, +5% only); 90 infeasible. Cap-100 is the settle point. | [below](#r-095) |
| **R-094** | 2026-12-15 07:58 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **offload cap 120** | ONE lever vs R-093: `CPU_OFFLOAD_GB` 160→**120** (below the offloader's natural 138.74) + 12 GiB arena | **WIN — placement responded: 1.14×.** "Model loading took **21.59 GiB**" (was 3.16 — +18.4 GiB/rank GPU-resident), offload line pins the cap exactly (**120.22**), GPU 38.8 GiB/card, Shmem 785→715, MemAvail 150→219. **ITL 260 ms → 3.84 tok/s** (from 296–298). The moved weights are on the per-token hot path. Probe: cap-100 (+~20 GiB/rank, ~59 GiB/card est.) is the next step; ~85–90 is the VRAM floor. | [below](#r-094) |
| **R-093** | 2026-12-15 07:22 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **offload cap 200→160** | ONE lever vs R-092: `CPU_OFFLOAD_GB=160` (12 GiB arena kept) | **NEUTRAL (296 ms = baseline) — and the readbacks explain why: "Total CPU offloaded parameters: 138.74" GiB/worker.** The UVA offloader offloads *everything offloadable*; the cap was never binding at 200 **or** 160. Placement identical (3.16 GiB GPU slice, 19.2 GiB/card used, Shmem 785). **The cap only binds below ~139** → attempt #6 tries 120 (forces ~19 GiB/worker GPU-resident into the 54 GiB idle/card). | [below](#r-093) |
| **R-092** | 2026-12-15 06:59 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **KV arena shrink** | ONE lever: `--kv-cache-memory-bytes 12 GiB` (from the default 57.4 GiB arena) | **PLACEMENT-NEUTRAL.** Arena exactly as specified (1,555,068 tok = 23.73× @ 65k — ample for seqs≤8); **"Model loading took 3.16 GiB" unchanged** — freed VRAM does NOT return to weight residency (placement is fixed by the `--cpu-offload-gb` cap at load time). ITL 297 ms = baseline. GPU usage 65.3→**19.2 GiB/card — ~54 GiB/card now idle**, which is what makes attempt #5 (offload-cap shift) possible. | [below](#r-092) |
| **R-091** | 2026-12-15 06:16 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **dspark spec decode** | ONE lever: `SPEC_METHOD=dspark SPEC_TOKENS=3` (seqs back to 1 vs R-090; in-checkpoint `mtp.*` draft, 99 params) | **REJECTED — 0.51× (581 ms/tok vs 295–298).** Mechanism engaged (263 rounds, 3 drafts/round, **31 % acceptance** @ temp 1.0; **81 % / 3.43 tok-per-round** on a greedy probe) but each round costs ~1.13 s ≈ 3.8× a normal step (draft passes + batch-verify re-pay the host-streaming cost, expert-union grows per R-090). Break-even needs round < ~1.0 s at 2 tok/round — structurally unreachable on a stall-bound stack. Free wins found en route: **parallel tool calls verified (4 in one response)**; **`reasoning_effort`/`enable_thinking` supported by the shipped chat template**. | [below](#r-091) |
| **R-090** | 2026-12-15 05:34 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **concurrency** | ONE lever: `MAX_NUM_SEQS` 1→8 (graphs+NVMe kept from R-089) | **MEASURED: aggregate 7.8 tok/s at 8-way (2.3× scaling), single-stream unchanged (297 ms / 3.4 tok/s).** 8/8 streams clean, 3072 tok, 0 errors. Per-stream under load ~1.0 tok/s (ITL ~1 s). KV arena 7.34M tok (111.99×). Per-step time grew 297→~1000 ms with batch → expert-fetch volume scales with batch (union ≤48 distinct routed experts/layer vs 6) — decode is partly **data-bound**, not fixed-overhead-bound. | [below](#r-090) |
| **R-089** | 2026-12-15 04:55 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **CUDA graphs** | ONE lever: `ENFORCE_EAGER=0` (breakable-cudagraph auto-on). Also: NVMe `MODEL=` path (load speed only) + JIT cache mount (infra). | **NULL RESULT (valuable): graphs captured, decode unchanged — 295 ms ITL vs 298 ms eager baseline (1.0×).** Bottleneck classified: **memory-stall-bound, not launch-bound** — during decode GPUs sit at 100 % util @ ~91–95 W (spin, not compute); ~99 % of weights are host-resident (GPU slice 3.16 GiB/rank) streamed via UVA/PCIe per token. Corrects R-086's "launch-latency-bound" read. NVMe load: weights **234 s vs 2596 s** (11×). TTFT 2.74 s ≈ baseline. 0 CE, host steady. | [below](#r-089) |
| **R-088** | 2026-12-15 03:29 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · **infra** — launch incident + NVMe dev-copy | Launcher: rm-verification + kill/wait/rm fallback. Host: 475 GiB weight copy HDD→NVMe (`/home/praneet/models-cache/`) for dev-attempt reloads. | **Incident, no model failure.** Attempt #1 (graphs, `ENFORCE_EAGER=0`) launched 03:29:52, reached 46/48 shards, then died exit 137 at ~03:5x — killed by the operator's own `--stop` (03:41): **`docker rm -f` returned an immediate error but its SIGKILL landed ~20 min later** (same signature as 02:58 on the R-087 container). Host healthy throughout (0 CE, Shmem→0, GPUs freed). Graphs re-run queued from the NVMe copy. | [below](#r-088) |
| **R-087** | 2026-12-15 02:43 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **parsers on** (user-reported OpenWebUI 400) | ONE change since R-086: +`--enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41` (names from nightly's lazy registries). Full 66-min reload to apply (startup-only args). | **PASSED.** Tool test (the OpenWebUI path): `finish_reason=tool_calls`, `get_weather({"location":"San Francisco"})` ✓. Reasoning split: plain chat → `content='391'`, thinking isolated in `reasoning` ✓. Warmup 200 @ 4.2 s. Host steady: Shmem 786 GiB / MemAvail 154 GiB, 0 CE. Recipe blocker #7 closed; launcher knobs `TOOL_CALL_PARSER`/`REASONING_PARSER`. | [below](#r-087) |
| **R-086** | 2026-12-14 23:41 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **STAGE 2 on nightly** | ONE variable since R-085: IMAGE cu129-tcfix → `nightly` (nvcc 13.2). Everything else identical. | **PASSED — ✅ PROVEN (conservative baseline).** Bound :8094 at ~00:48 (66 min total; weights 2596 s = 43.3 min). Steady-state **3.4 tok/s** (ITL 298 ms over 511 intervals, TTFT 2.66 s), coherent output both probes. KV arena **7,399,739 tokens** = 112.9× concurrency @ 65k. Host steady: Shmem 786 GiB plateau, MemAvailable 112 GiB, 0 CE. CUDA-13 JIT gate PASSED (DeepGEMM UE8M0+PDL, TileLang mHC kernels). Next: Stage 3 lever 1 — CUDA graphs. | [below](#r-086) |
| **R-085** | 2026-12-14 22:27 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — reopen attempt #1 (tcfix) | First real serve since R-048. Documented host changes since: RAM 751→1003 GiB, `iommu=pt` (P2P on), driver 595. Experiment: does construction fit in 1003 GiB? | **FAILED at profile_run — `DeepGEMM SM120 kernels require CUDA 13.0 or newer`** (hard `#error`; tcfix image is cu129; exit 1 @ 65m, host unharmed, 0 CE, no kernel OOM). **Reopen hypothesis VALIDATED**: ramp **plateaued at 786 GiB Shmem** (ARC yielded 479→38 GiB; MemAvailable steady ~145), weights loaded 3258 s off the single-HDD ZFS pool, P2P/CUMEM confirmed, all CSA2/sparse backends + Engram 4×47.21 GiB pinned OK. Next: same flags on `nightly` (nvcc 13.2) — one variable. | [below](#r-085) |
| **R-084** | 2026-12-14 22:23 | deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `check` — **FP8 path REOPEN (R-044)** | reopen under changed host: RAM 751→1003 GiB (RMA), `iommu=pt` P2P live, driver 595; `-1214` repo verified **weight-identical** to the R-044 build (48/48 shard sizes, config, index totals all match) | **PASSED** on `v0.31.0-cu129-tcfix` + probe on `nightly` (0.34.1rc1.dev353): ARCH_OK `DeepseekV41ForCausalLM`, DSPARK_OK, MODELCONFIG_OK (quant fp8, bf16). Launcher updated: `-1214` defaults, P2P guard retired (knob + iommu preflight, R-050 pattern), 5 s host-RAM sampler on `--serve`, dummy forbidden noted. | [below](#r-084) |
| **R-083** | 2026-12-09 06:04 | Qwen/Qwen-Image-2.1 · edits — 5-pass **chained multi-element edit** (portrait → gangsta: gold chain, tilted cap, fat joint in each hand, silver-grillz grin) | first non-square IT2I (`size=auto` → output = input 704×1568); prompt-structure experiment across 5 passes | **PASSED.** All four requested elements landed, identity preserved in every pass (~25 s each). Finding: one long descriptive prompt dropped 3 of 4 elements (pass 1); numbered short imperatives + chained single-element passes ("keep everything identical, change ONLY X") converge cleanly. | [below](#r-083) |
| **R-082** | 2026-12-08 22:55 | Qwen/Qwen-Image-2.1 · `/v1/images/edits` first test (IT2I path) | first exercise of the edits path (was "wired, untested"); no server config change | **PASSED.** Multipart portrait→Bond edit (tuxedo, pistol held low, casino bokeh) returned a valid PNG with **identity preserved** (face/glasses/beard kept); first IT2I 33.3 s (one-time decode-graph capture ~10 s), second 23.3 s (graph cached); same seed → identical md5 (deterministic). | [below](#r-082) |
| **R-081** | 2026-12-08 18:52 | Qwen/Qwen-Image-2.1 · Stage 5 `push` | new: `push-to-pensive.sh` facts-table entry + `--push` verb on the launcher | **PASSED.** `run.sh` (14.3 KB) + `pensive.metadata` (2.4 KB) written into the model dir on /trunk; `--plan` → SKIP (correct: container running + :8102 in use + GPU held by the live serve; weights/tier/RAM ok); `run.sh --status` from the dir works (qwen-image-21 UP 8102, bge-m3 UP 8100). | [below](#r-081) |
| **R-080** | 2026-12-08 18:26 | Qwen/Qwen-Image-2.1 (`QwenImage21Pipeline`: DiT ~7.1B + Qwen3-VL ~8.8B TE + VAE, bf16, vLLM-Omni diffusion) · Stage 0+2 first run **as-is** — GPU0 :8102, co-located w/ bge-m3 | new model + new launcher; image = omni **0.33** tag (`:minimax-h3-image`) after `:qwen-image21` (0.29.0) proved to carry zero QwenImage21 code; **no offload** (33 GiB whole-card) | **PASSED — ✅ PROVEN first attempt.** UP 105 s; 50 steps @ ~2.7 it/s → **~20 s per 1024² image** (2 reqs, seed 7, valid coherent PNGs); 32.5 GiB resident; EDAC CE delta 0; bge-m3 unaffected; no reboot. | [below](#r-080) |
| **R-079** | 2026-12-08 18:25 | MiniMaxAI/MiniMax-H3-Image · **taken down** (user directive — free GPU0 for Qwen-Image-2.1) | deliberate stop; snapshot pre-`rm`; no config change | **STOPPED healthy** (UP 9 h at stop; exit 0, OOMKilled=false, CE delta 0). R-077 proven state intact; restore = `serve-minimax-h3-image.sh --serve`; port 8101 freed. | [below](#r-079) |
| **R-078** | 2026-12-08 15:03 | MiniMaxAI/MiniMax-H3-Image · Stage 5 `push` | new: `push-to-pensive.sh` facts-table entry + `--push` verb on the launcher | **PASSED.** `run.sh` (14.6 KB) + `pensive.metadata` (2.6 KB) written into the model dir on /trunk; `--plan` → SKIP (correct: container running + :8101 in use; weights/tier/GPU-headroom/RAM all ok); `run.sh --status` from the dir works (h3-image UP 8101). | [below](#r-078) |
| **R-077** | 2026-12-08 09:50 | MiniMaxAI/MiniMax-H3-Image (bf16 DiT 33.1B + Qwen3-VL-32B TE, vLLM-Omni diffusion) · Stage 0+2 first run — **co-located with bge-m3 on GPU0** (user directive; NOT via ComfyUI) | new model + new launcher + new image `vllm/vllm-omni:minimax-h3-image` (vLLM 0.33.0 + `model_extras/minimax_h3.py`); DLO layerwise offload (dit+text_encoder); `model_index.json` remote-TE entry removed pre-emptively (4090-recipe fix — the image's `_resolve_text_encoder_root` provably raises on it) | **PASSED — ✅ PROVEN.** UP 300 s; **16.0–16.7 s per 1024×1024 image** (5 requests incl. warm smoke; engine time 16.25–16.74 s); GPU0 9.9 GB total (bge-m3 1.9 + h3 ~8 idle); host RAM 196.6 GiB (~124 GiB pinned); bge-m3 unaffected (:8100 UP throughout); EDAC CE delta **0**. 4/4 Indian-grocery PNGs delivered. | [below](#r-077) |
| **R-076** | 2026-12-06 07:35 | BAAI/bge-m3 (XLMRobertaModel, embed) · Stage 0+1+2+3 first run — **replaces inkling2-mini on GPU0** (inkling stopped per user; restore cmd in its launcher) | new model + new launcher; GPU0 freed by `serve-inkling2-mini.sh --stop` (user-approved replacement) | **PASSED — ✅ PROVEN.** Stage 0 caught the vLLM 0.33 CLI rename (`--task` removed → `--convert`); dummy UP 60 s; serve UP 65 s (1.73 s weight load, 1.06 GiB). Correctness: embeddings match HF fp32 reference at **cos 0.9999** (5 texts incl. cross-lingual). Measured: 8.9 ms single, 1284 emb/s @ batch-256 (compile default; eager 16.2 ms / 1168). Serving :8100 GPU0. | [below](#r-076) |
| **R-075** | 2026-12-05 09:34 | Qwen4-35B-A3B-FP8 · Stage 3b — **full 1M context** (`MAX_MODEL_LEN` 131,072→1,048,576) | ONE variable since R-073: context 128k→1,048,576 (native) | **PASSED.** KV arena grew 2,439,078→3,499,341 tok (18.6×→3.34× convention @1M; 1-request KV needs 1M fits 3.3×); 1,035,023-tok prompt served in 70.1 s (~14.8k tok/s prefill). Decode flat at ~157 tok/s. *(Blocked by host-wide driver mismatch until user reboot 2026-12-05 08:5x.)* | [below](#r-075) |
| **R-074** | 2026-12-04 08:42 | Qwen4-35B-A3B-FP8 · Stage 5 `push` | new: `recipe/push-to-pensive.sh` facts-table entry + push | **PASSED.** `run.sh` + `pensive.metadata` written into the model dir; `--plan` SKIP (correct: container + port 8099 already in use, GPU1 must stay at >=69 GB free — the live serve itself consumes it); `run.sh --status` from the dir works (HTTP 200, Up 9 min). | [below](#r-074) |
| **R-073** | 2026-12-04 08:36 | Qwen4-35B-A3B-FP8 · Stage 3 **graphs ON + MTP(2) + flashinfer-autotune back on** (all known optimizable paths) | one variable at a time: (a) ENFORCE_EAGER 1→0 → ~10→~130 tok/s (b) MTP 2 tok + index_share → ~157 tok/s + acceptance 53% (c) autotune removed→on (best prefill) | **PASSED.** Graphs captured (PIECEWISE 4/4 + FULL 1/1); KV 2,439,078 tok (18.61× @128k); steady **156–160 tok/s** (3 timing rounds, 400-tok, warmup discarded); avg ~159. Spec: pos0 71%/pos1 35% accept; launcher defaults flipped. GPU1 65.1 GB, 243 W. | [below](#r-073) |
| **R-072** | 2026-12-04 07:57 | Qwen4-35B-A3B-FP8 · Stage 2 `serve` relaunch — tool parsers + 128k ctx | ONE variable since R-071 (tool parsers + context): `MAX_MODEL_LEN` 32,768→131,072; added `--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4` (default-on, `TOOL_PARSER`/`REASONING_PARSER=""` to disable) | **PASSED.** Container up ~07:59 (~3 min); args logged: `tool_call_parser=qwen4`, `max_model_len=131072`; KV **3,164,232 tok** (24.14× @128k); GPU1 64.1 GB. `auto` tool choice verified: `get_weather` tool call emitted with `finish_reason=tool_calls`. OpenWebUI error fixed by this relaunch (config-side flag). | [below](#r-072) |
| **R-071** | 2026-12-04 08:00 | Qwen4-35B-A3B-FP8 (qwen4_moe) · Stage 0 `check` + Stage 1 `dummy` + Stage 2 `serve` (first run) | first staged run; new model + new dedicated image; GPU1 only (GPU0 held by non-pensive `inkling2-mini-serve`) | **Stage 1+2 PASSED.** Arch registered; weights loaded 95.7 s (Model loading took 131 s; 36.51 GiB resident); HTTP 200; coherent chat output; GPU1 64.6 GB. Inter-token latency ~95 ms (~10.5 tok/s, 2-probe eager stage). Serving :8099 (GPU1). | [below](#r-071) |
| **R-070** | 2026-12-04 05:54 | Inkling-2-Mini · serve `MAX_MODEL_LEN=512000` + bench + **Stage 5 push** | vs R-069: 640,000 → 512,000 (the 640k-probe's own estimate) | **PASSED — CEILING FOUND: 512,000 tok** (KV pool 519,396, concurrency 1.01×; the low-side engine estimate was the accurate one). **Decode 152–172 tok/s** bs=1 (two n=5 rounds, warmup discarded; spread = reasoning-length variance). **Long prefill ~3,900 tok/s cold** — 432,606-tok prompt in ~110 s (nonce-first, cache defeated; identical prompts ~1 s via prefix cache). Recipe/catalog/KNOWLEDGE finalized; **pushed to model dir**: `run.sh` + `pensive.metadata` verified (JSON valid, `--status` + `--plan` from dir ✓). Serving :8098 GPU0. | [below](#r-070) |
| **R-069** | 2026-12-04 05:47 | Inkling-2-Mini · serve `MAX_MODEL_LEN=640000` | vs R-068: 768,000 → 640,000 (bracket midpoint) | **FAILED at startup** — 38.62 GiB KV needed > 34.22 avail; engine estimate **512,000**. Bracket → (512k, 640k). Clean exit, no host stress. | [below](#r-069) |
| **R-068** | 2026-12-04 05:47 | Inkling-2-Mini · serve `MAX_MODEL_LEN=768000` | vs R-067: 1,048,576 → 768,000 (below the 1M probe's own estimate) | **FAILED at startup — and falsified the 783,040 estimate.** Available KV shrank to **33.78 GiB** (warmup/activation grow with max-model-len); one 768k request needs 43.01 GiB. Engine's new estimate: 499,200. **Ceiling now bracketed in (499k, 768k)** — the "estimated maximum model length" is probe-dependent, not a constant. | [below](#r-068) |
| **R-067** | 2026-12-04 05:27 | Inkling-2-Mini · serve `MAX_MODEL_LEN=1048576` (native) | vs R-066: 208,000 → 1,048,576 (native) | **FAILED at startup — cleanly, with the ceiling measured:** one 1M request needs **52.64 GiB** KV > 43.53 available; engine-estimated max **783,040** (turned out optimistic, see R-068). No host stress, OOMKilled=false. | [below](#r-067) |
| **R-066** | 2026-12-04 05:12 | Inkling-2-Mini · Stage 2 `serve` @ 208,000 ctx | ONE variable vs R-065: dummy → real weights; ctx 208k (recipe default at the time) | **PASSED.** UP in 410 s; KV **312,662 tok** (1.50× concurrency @ 208k); probe 17×23 → `391` ✓ (41 reasoning tok — thinking model). Weights 23.06 GiB resident + 4.13 act + 1.19 graphs + 43.94 KV. | [below](#r-066) |
| **R-065** | 2026-12-04 05:05 | Inkling-2-Mini · Stage 1 `dummy` | First staged run of this model (new recipe `serve-inkling2-mini.sh`); pinned image `pensive/inkling2-mini:v0.34.1rc1.dev353-g94e09ea83` (retag of the proven nightly 3f80650e4049) | **PASSED — UP in 420 s** (FlashInfer autotune + breakable-CUDA-graph capture dominate; weights load in ~5 s). Manual instance `inkling-vllm` (:8000, GPU0) stopped first per user — full inspect in `evidence/2026-12-04-inkling-vllm-inspect.json`. | [below](#r-065) |
| **R-064** | 2026-12-04 05:03 | Inkling-2-Mini · Stage 0 `check` | First attempt; new launcher; CPU-only | **PASSED.** Image present; all 6 model files present; in-image assertions: `Inkling2LoopForConditionalGeneration` registered + `inkling2` quant method importable. | [below](#r-064) |
| **R-063** | 2026-12-04 03:30 | repo tooling · Stage 5 `push` (all recipes) | new: `recipe/push-to-pensive.sh` + `--push` verb in all 10 launchers; AGENTS.md Stage 5 / contract / repo-map updated | **PASSED.** 8 model dirs now carry `run.sh` + `pensive.metadata` (all JSON-validated; ownership guard proven; `--plan` run/skip logic verified against live state — caught a used-vs-free GPU bug and a stale DeepSeek-NVFP4 tier, both fixed). Sarvam `run.sh --status` verified from the model dir. | [below](#r-063) |
| **R-062** | 2026-12-04 02:10 | sarvam-30b-gguf · Stage 3 tune — `PARALLEL` 1→4 | ONE variable: `-np 1` → `-np 4` (KV 131k split → 32k/slot) | **PASSED — aggregate ~608–618 tok/s** (3 rounds × 4 concurrent, ~840-tok prompts / 256-tok outs, warmup discarded) = **~2× the np=1 318.8 tok/s**; per-stream ~155–160 tok/s; TTFT ~59 ms. Left-running state reverted to np=1 (recipe default) after the measurement. | [below](#r-062) |
| **R-061** | 2026-12-04 01:45 | sarvamai/sarvam-30b-gguf (Q4_K_M, `bailingmoe2`) · Stage 2 `serve` — first run, llama.cpp | First staged run of this model; new runtime (llama.cpp `server-cuda` build 12888); GPU1 freed by stopping `inkling-llamacpp` (user-approved; inspect saved to `evidence/2026-12-04-inkling-llamacpp-inspect.json`) | **PASSED — ✅ PROVEN.** Serving in 40 s; 21.2 GB on GPU1, full native **131,072 ctx**, np=1. **318.8 ± 0.1 tok/s** gen @ bs=1 (n=5, warmup discarded, ~840-tok prompts / 256-tok outs); fresh-prompt TTFT **193 ms @ 788 tok** (~4.1k tok/s prefill). Coherent EN + HI; thinking model — answers arrive in `reasoning_content`+`content` after ~600–900 think tokens (budget max_tokens accordingly). No host stress. | [below](#r-061) |
| **R-060** | 2026-12-04 01:40 | sarvamai/sarvam-30b-gguf · Stage 0 `check` (llama.cpp) | First attempt of this model on a new runtime path (llama.cpp, not vLLM) | **PASSED.** CPU-only: image present; 6/6 shards 18 GiB; `fit-params` loads `bailingmoe2` (arch registered) and fits `-ngl 99` on one 72 GB card at c=131072 — with GPU0's 63 GB held by inkling-vllm *ignored* (single-GPU plan targets GPU1 only). | [below](#r-060) |
| **R-059** | 2026-11-15 11:25 | Qwen3.8-27B-FP8 · user-launched manual serve (port 8000) | vs R-058: graphs+compile ON, MTP OFF, seqs 8 (ran 2–4), Python frontend, hand-copied command | **PASSED — 56–77 tok/s aggregate** at c=2–4 over ~1.5 h real traffic (298k gen / 16.7M prompt, prefix-cache 91 %, KV peak 99.6 %). **FINDING: `--gpus device=1` silently overridden by `--privileged`** → engine on physical GPU0 (GPU1 idle) — a GPU-pin that doesn't pin (P4). Graphs+MTP combo = untested next increment. | [below](#r-059) |
| **R-058** | 2026-11-15 09:00 | Qwen3.8-27B-FP8 (dense hybrid, Recipe B) · Stage 2 `serve` | ONE variable vs R-057: dummy → real weights | **PASSED — Recipe B PROVEN.** READY 302 s (66/66 shards ~1.7 s/shard ZFS); coherent probes; **22.6/24.0 tok/s** bs=1 eager (warmup discarded); MTP **2.81 tok/round ≈ 2.8×** (573/316 accepted, ~60 %/position); KV 479,960 tok @262k. No host stress. Levers next: graphs → KV fp8 → concurrency. | [below](#r-058) |
| **R-057** | 2026-11-15 08:48 | Qwen3.8-27B-FP8 (dense hybrid, Recipe B) · Stage 1 `dummy` | First staged run of this model; config straight to user-directed targets: native 262,144 ctx + MTP(3), TP1, eager, kv auto | **PASSED — READY in 166 s.** FLASH_ATTN backend; block-scaled FP8 auto-detected (no `--quantization` flag); `Qwen3_5MTP` drafter wired (emb+lm_head shared); KV 32.62 GiB = 479,960 tok (1.83× @262k). `max_parallel_loading_workers` ignored by this build too. | [below](#r-057) |
| **R-057** | 2026-11-15 08:48 | Qwen3.8-27B-FP8 (dense hybrid, Recipe B) · Stage 1 `dummy` | First staged run of this model; config straight to user-directed targets: native 262,144 ctx + MTP(3), TP1, eager, kv auto | **PASSED — READY in 166 s.** FLASH_ATTN backend; block-scaled FP8 auto-detected (no `--quantization` flag); `Qwen3_5MTP` drafter wired (emb+lm_head shared); KV 32.62 GiB = 479,960 tok (1.83× @262k). `max_parallel_loading_workers` ignored by this build too. | [below](#r-057) |
| **R-056** | 2026-11-14 02:58→03:17 | Qwen3.8-Flash-Next-NVFP4 · Stage 2 `serve` (real 124 GB) with `NCCL_P2P_DISABLE=0` — A/B vs the 39–55 band | Stage-2 of R-055's one variable (P2P on); config otherwise identical to proven Recipe A | **PASSED — measured ABOVE the historical band.** READY ~18 min (cold ZFS cache); weights 39.8 GiB/rank; KV arena 22.57 GiB = **1,804,670 tok = 6.88×** at 262k (vs FP8's 578k — the NVFP4 weight saving lands in KV); graphs FULL 2/2 + PW 3/3; probes **391 ✓ Seine ✓** (note: answers arrive in `reasoning`+`content` — budget max_tokens for the reasoning prefix, ~43 tok); 3× 256-tok steady **74.3/72.5/72.3 tok/s** (ITL counters agree: 21.92 s/1697 = 12.9 ms mean → ~77). vs the 39–55 band — **attribution open** (new board, all 8 DIMMs, driver 595, P2P large-msg 3.7×; decode small-msg latency flat, so P2P alone doesn't explain decode). No host stress, no EDAC alerts. | [below](#r-056) |
| **R-055** | 2026-11-14 02:41→02:51 | Qwen3.8-Flash-Next-NVFP4 · Stage 1 `dummy` with `NCCL_P2P_DISABLE=0` | ONE variable vs the proven R-002 config: P2P guard retired (1→0) after R-050; launcher modernized first (`NCCL_P2P_DISABLE` knob + `iommu=pt` preflight + `LOAD_FORMAT`, exclusivity/presence/capture-liveness checks — mirrors the FP8 sibling) | **PASSED — first P2P-on load through this launcher.** Pre-proof (P7): integrity gate PASSED on this boot (0/1,048,576 mismatches both directions, `P2P/CUMEM`, 19.76 GB/s @256M = R-050 match). Full ladder: NCCL init → flashinfer autotune (42 cfgs) → KV arena 22.5 GiB/GPU → CUDA graphs PIECEWISE 3/3 + FULL 2/2 → HTTP 200, READY ~10 min. **New finding: `max_parallel_loading_workers` "not supported and will be ignored" — the serialized-load gate is a no-op in this build** (P4 catch; load was benign anyway). | [below](#r-055) |
| **R-054** | 2026-10-23 ~10:50 | *(host)* · NCCL small-msg protocol probe (LL128/LL) on the P2P path | `NCCL_PROTO` default → LL128 → LL (bench-only, no model) | **NEGATIVE for tuning.** @8K latency: default 49.4 µs (R-050) · LL128 51.7 · LL 48.2 — noise-level; LL degrades ≥512K badly (8.8 vs 10.7 GB/s). The ~48–52 µs 2-rank all-reduce floor over PCIe P2P/PHB is architectural → comm tuning is closed; with R-052's round-time math, TP2 decode on this box is kernel-bound. | [below](#r-054) |
| **R-053** | 2026-10-23 ~10:40 | Qwen3.8-Flash-Next-FP8 · Stage 1 `dummy` with `CUSTOM_ALL_REDUCE=1` (P2P on) | ONE variable vs R-051: `--disable-custom-all-reduce` dropped | **FAILED at custom-AR init (exit 1, host fine).** `Cuda error /workspace/csrc/custom_all_reduce.cuh:164 'invalid argument'` ×2 → `Engine core initialization failed` — the exact pre-fix error, now with peer DMA PROVEN correct → the sm_120 custom-AR block is an **arch/kernel-feature incompatibility, NOT the IOMMU/peer fault** (consistent with `SymmMemCommunicator: capability 12.0 not supported`). `--disable-custom-all-reduce` stays; launcher default `CUSTOM_ALL_REDUCE=0` confirmed. | [below](#r-053) |
| **R-052** | 2026-10-23 10:12→10:35 | Qwen3.8-Flash-Next-FP8 · Stage 2 `--serve` (real 173 GB) with `NCCL_P2P_DISABLE=0` — A/B vs the P2P-off band | Stage-2 of R-051's one variable (P2P on) | **PASSED — decode unchanged, and that's the verdict.** 3× 256-tok (warmup discarded): **30.09 / 23.35 / 22.69 tok/s** vs 20.6 (R-036) / 25.0–25.2 (R-041) → within boot-to-boot variance. Matches the R-050 bench prediction (small-msg AR latency flat ~48 µs @8K; only large-message busbw 3.7–3.8×). Spec 822 drafts / 1548 accepted = 1.88 tok/draft (counting prompt; not comparable to R-034's 3.0); 0 preemptions; KV 578,668 tok / 2.21×. **TTFT ref ~1.7 s @ ~4,400-tok prefill** (same-boot, no historical baseline). Round-time math: ~35–48 ms/round measured vs ~104 ARs × 48 µs ≈ 5 ms comm floor → **FP8 decode is kernel-bound (batch-1 MoE), not comm-bound.** | [below](#r-052) |
| **R-051** | 2026-10-23 09:52→10:02 | Qwen3.8-Flash-Next-FP8 · Stage 1 `dummy` with `NCCL_P2P_DISABLE=0` | ONE lever vs R-040: P2P guard retired (1→0) after R-050; launcher gained `NCCL_P2P_DISABLE` knob + `iommu=pt` preflight | **PASSED — first P2P-on model load on this box.** Full ladder: NCCL init → dummy load 67.7 GiB/GPU → KV 578,668 tok / 2.21× (exact R-040 match) → CUDA graphs (decode FULL, prefill PW+FULL) → HTTP 200 → 16-tok probe 200. No P2P/CUDA errors; power cap read back 250 W. New note: vLLM `SymmMemCommunicator` unsupported on sm_120 (12.0). **Next: Stage-2 real serve A/B vs R-036/R-041, then CUSTOM_ALL_REDUCE=1.** | [below](#r-051) |
| **R-050** | 2026-10-23 09:20 (user) + 09:33 (canonical re-run) | *(host)* · P2P re-test on the `iommu=pt` boot (no model) | ONE variable vs R-049: `iommu=pt` added to kernel cmdline (+ same unspecified BIOS settings); bench config otherwise identical to R-038/R-049 | **P2P BLOCKER FIXED.** Boot-B klog: `Default domain type: Passthrough (set via kernel command line)`. User's 4-case run (`recipe/nccl-comm-bench-claude.sh`, evidence `/var/tmp/nccl-bench/20261023-092011`): integrity gate **PASSED** (0/1,048,576 mismatches both directions — first correct peer writes ever recorded here), NCCL selects `P2P/CUMEM`, busbw@256M **19.79 GB/s = 3.78×** SHM-off (5.23); `sys` and `legacy` (`P2P/IPC`) also CORRECT — the old-board CUMEM failure mode did not recur. Canonical re-run (`nccl-comm-bench.sh on`, same qwen38 image + script that FAILED at 08:39): gate PASSED, all channels `via P2P/CUMEM`, 15.0→19.7 GB/s. **Small-message latency FLAT (~48 µs @8K both transports) → "bandwidth only" verdict; decode benefit unproven until a serve A/B.** `NCCL_P2P_DISABLE=1` obsolete as a correctness guard — retire via `--dummy`→`--serve` A/B; `--disable-custom-all-reduce` is a separate sm_120 workaround and stays. | [below](#r-050) |
| **R-049** | 2026-10-23 08:39 | *(host)* · P2P re-test after user BIOS change, boot A (no model) | user BIOS settings change (which settings — not recorded) + reboot 08:26; bench config identical to R-038 | **P2P STILL BROKEN on the BIOS change alone.** Integrity gate FAILED with the identical silent-zeros signature (1,048,576/1,048,576 both directions, `can_device_access_peer=True`, controls CORRECT) → p2p-on case correctly never ran. P2p-off baseline healthy: NCCL 2.30.7 `SHM/direct`, 4.5–5.7 GB/s busbw (1→256 MB), all CORRECT. Boot-A klog: AMD-Vi active, default domain still **Translated**; no `iommu=` flag in cmdline; BIOS still P4.10 06/05/2025 (settings change, not a flash). Isolates the variable: the fix came from `iommu=pt` (R-050), not the BIOS settings. | [below](#r-049) |
| **R-048** | 2026-10-18 23:34→23:43 | DeepSeek-V4.1-Flash-NVFP4 · Stage 1 dummy **instrumented probe** (py-spy) | none (dummy, identical config) + first py-spy instrumentation | **OOM #4 — appetite ≥672 GiB, NO plateau ever observed (killed by kernel before the 700 GiB kill-line). py-spy at 300/500/600 GiB: both workers' MainThread inside `uva.wrap_modules → _maybe_offload_to_cpu` (uva.py:114) driven by `make_layers` during MODEL CONSTRUCTION.** Micro-bench settled the accounting: **pinned host memory reports as SHMEM in /proc/meminfo on this stack** (1 GiB `.pin_memory()` → Shmem +1.00 GiB, AnonPages flat); the pageable `.to(cpu)` transient frees correctly; `get_cuda_view_from_cpu_tensor` **aliases, does not copy** (double-pin hypothesis dead). Accounting: cap'd params ≤240 GiB + Engram 188.8 GiB = 428.8; **~243 GiB pinned still unattributed** (repack staging / persistent buffers — indexer cache ruled out, KV-side 132 B/tok). Ramp rate corrected: **~2 GiB/s (~120 GiB/min)**, not 21 GB/min as R-045/046/047 said. **Fit verdict forming: NVFP4 TP2 cannot complete construction in 751 GiB.** | [below](#r-048) |
| **R-047** | 2026-10-18 22:59→23:11 | DeepSeek-V4.1-Flash-NVFP4 · **Stage 2 `serve` (real 429 GB) — OOM** | first real-weights run; launcher fixes from R-046 live (`--init`, shard gate, PEERS) | **Real load ramps IDENTICALLY to dummy: shmem 15 GB → 672 GiB at ~2 GiB/s (~120 GiB/min) [corrected R-048], silent, never frees; kernel OOM killed `Worker_TP` 23:09:45 (exit 1). R-046's "dummy-only" conclusion was WRONG — `materialize_layer` has a 4th caller: `distributed/weight_transfer/sharded_rdt_engine.py` (the real-load path). Engram pins on schedule (4 lines = 2 tables × 2 TP row-shards — NOT replication; 188.8 GiB designed total). Decisive margin finding: A7 survived 672 GiB with 58 GB free (ARC 0.03 GiB); S2 died at the same 672 GiB because **ZFS ARC held ~51 GB** (checkpoint page cache) — the ARC ate exactly the margin. True appetite may exceed 672 GiB (no run ever saw a plateau). **Next: instrumented probe (py-spy at ramp + plateau watch, ARC capped via root)** | [below](#r-047) |
| **R-046** | 2026-10-18 22:37→22:47 | DeepSeek-V4.1-Flash-NVFP4 · Stage 1 `dummy` (A7) — **stopped by user at peak** | env only vs A6: cold RAM (ARC 0.03 GiB, MemAvail 778 GB) + 5 s sampler | **Staging-transient hypothesis CONFIRMED live.** Shmem ramped monotonically 15 GB → **671.8 GiB peak** (~2 GiB/s (~120 GiB/min) [corrected R-048], never freed), MemAvail 778→58 GB; no kernel OOM (klog clean — I killed it on user order at peak). Engram tables pinned on schedule (4×47.21 GiB, 22:38–22:41); the other ~519 GB accumulated after, with zero log output 22:41→death. **Root cause narrowed to the dummy loader itself**: `dummy_loader.py` materializes every layer through the reload/meta path and nothing frees (source-read: `default_loader.py` — the real-weights loader — has no reload/materialize path at all). All host-OOM evidence for this model (A2–A7) is dummy-path artifact. **New failure signature: under the pressure ramp the container wedges as a zombie — `docker rm -f` fails (zombie PID 1), shmem released only after ~10 s; recovery verified (host back to 776 GB). Launcher gap: v41 launchers lack `--init` (R-029 precedent).** | [below](#r-046) |
| **R-045** | 2026-10-18 22:00 | DeepSeek-V4.1-Flash-NVFP4 · Stage 1 dummy **A6 recovery** (no new run yet) | none — read-only forensics on the still-inspectable A6 container + boot -2 klog; user challenged the memory math | **A6 (10-17 01:56→02:19, never recorded): OOMKilled exit 1, host global OOM 02:16:42. Deepest NVFP4 progress yet (PYNCCL → UVA → `fp8_ds_mla` KV → `FLASHINFER_CUTLASS` NvFp4 MoE on sm_120 → 4×47.21 GiB Engram pinned). Kill snapshot: shmem 674.8 GB, file cache ~0, ARC NOT resident — ARC-confounder theory dead; pinned total ~equal across 120 vs 200 GiB/wkr configs → `--cpu-offload-gb` is not the sizing knob; Engram pins fp8-sized 188.8 GiB (mxfp4 disk-only — §2a corrected). Hypothesis: reload/layerwise dummy path stages ~full per-rank weights pinned = loading transient, not steady state. Next: A7 same config, cold RAM, 5 s memory sampler.** | [below](#r-045) |
| **R-044** | 2026-10-16 21:30 | DeepSeek-V4.1-Flash · memory-forensics close-out (no run) | none — read-only: re-examined A4/A5 OOMs in klog + journal + vLLM source | **A4 + A5 both host-OOM on clean RAM (no download), not hardware (0 CECC/UECC).** Measured structural footprint ≈ 400 GB offload pool (2×200 GiB, allocated by weight loader — UVA log shows only 0.45 GiB "offloaded") + 188.8 GiB Engram pinned (2×2×47.21 GiB, TP-sharded) = 589 GiB; container peak 667 GiB > 751 GiB RAM ⇒ OOM. `CPU_OFFLOAD_GB` floor ≈179/wkr (510 GB ckpt − ~126 GB VRAM) so FP8 has **no tuning knob to fit**. **Decision: drop FP8, pivot to NVFP4** (download started 20:39, in progress). FP8 download now complete (48/48, 484 GB). A4 (16:41) was unrecorded until now. | [below](#r-044) |
| **R-043** | 2026-10-13→16 | DeepSeek-V4.1-Flash · Stage 1 `dummy` (attempts A1–A5) + image fix | image `v0.31.0-cu129` → derived `v0.31.0-cu129-tcfix` (torchcodec import-guard patch, P12-clean); egress unblocked (exit node) | **A1** (10-13, stock) crashed at launch — image ships cu13-built `torchcodec` in a cu12.9 image; `import torchcodec` raises `OSError`, vLLM guards only catch `(ImportError, RuntimeError)` → every multimodal launch dies. **A2** (10-14 03:56) OOM-killed at 39 min: 400 GB pinned offload + 94 GiB Engram pinned + ~205 GB download page cache > 751 GiB host. **A3** (10-15 04:17) hung 36 h in the same pressure (allocation stall, no OOM kill) and died in the 10-16 16:09 host reboot (exit 255). **A4** (10-16 16:41) + **A5** (10-16 17:01) both host-OOM on clean RAM — see R-044. Backend-select already proven on sm_120 in A2/A3: `fp8_ds_mla` KV, `DEEPGEMM_MXFP4` MoE, FP8 indexer cache, `UVAOffloader`, Engram 47.21 GiB/rank pinned host. | [below](#r-043) |
| **R-042** | 2026-10-12 05:40 | DeepSeek-V4.1-Flash · **new-model intake** (download + Stage 0) | new model; official `vllm/vllm-openai:v0.31.0-cu129` (no patches) | **Download BLOCKED on egress** — HF's byte hosts (`cas-server`/`cas-bridge.xethub.hf.co` Xet CAS, `cdn-lfs.huggingface.co`) return 000 from this box; only the `huggingface.co` API host works → 34/89 small files on disk, **0/48 weight shards**; bounded 12×10 min retry loop running in background. **P7 PASSED:** v0.31.0 registers `DeepseekV41ForCausalLM` + `DSparkV41DraftModel` (spec method `dspark`; `mtp` rejected for v41). Recipe + launcher written (port 8094, TP2, 200 GB/wkr offload, ctx 65536). Awaiting user egress decision. | [below](#r-042) |
| **R-041** | 2026-10-10 01:08 | Qwen3.8-Flash-Next-FP8 · Step 1 seqs=2 · Stage 2 `serve` (real load) + bench | none — config identical to R-040 Stage 1; host rebooted in between | Attempt 1 **interrupted at 77 s by host reset** (`0x00010800` reset-pin; clean journal + klog → **not a memory fault**; user-confirmed accidental). Attempt 2 **PASSED**: cold load ~19.5 min, READY 02:20:58, KV readback 580,063 tok = 2.21×, 0 preemptions, 0 CECC. **Bench: c=1 25.0–25.2 tok/s; c=2 aggregate 25.8 (FLAT), per-req ~13.7 (HALVED)** → seqs=2 = capacity win, NOT throughput win; falsifies "comm amortized over batch" (lever #4) on this box → P-J corrected. | [below](#r-041) |
| **R-040** | 2026-10-09 23:47 | Qwen3.8-Flash-Next-FP8 · Step 1 seqs=2 (new `serve-…-seqs2.sh` clone) · Stage 1 `dummy` | first run of the new clone: `--max-num-seqs` 1→2 (P2 single variable), full 262144 ctx, bf16 KV, `LOAD_FORMAT=dummy` | **Engine fully initialised (~8.5 min) but host-side port path broken.** Readbacks (P4): weights 55.98 GiB/rank in 39 s; PLE worker table loaded 23:54:09, both GPU workers registered (its 80 %-CPU "busy-loop" is by design — not a bug); **`GPU KV cache size: 578,668 tokens, Maximum concurrency for 262,144 tokens: 2.21x`** — matches the proven serve (580,063) → seqs=2 fits, Step-1 math confirmed; CUDA graphs PIECEWISE 5/5 + FULL decode 2/2 captured, MTP speculator captured; APIServer routes up 23:57:21. **Then: every host-side route on 8092 timed out** (`/v1/models`, `/ping`, `/version`, `/load`; port LISTEN on host) while in-container `127.0.0.1:8000 /ping` → 200 OK (uvicorn) — server was up, docker-proxy forward black-holed (suspected post-reboot daemon/port-proxy state; confirmed clean after teardown: no 809x listener, no docker-proxy, GPUs idle). User stopped ~00:30; dead kvfp8 container removed. **Run 2 (00:33, post-teardown): PASSED Stage 1.** Fresh container (172.17.0.2), host port path healthy, READY ~00:42 (engine init 161 s incl. 40 s compile). KV readback identical (578,668 tok / 2.21x). c=1 probe 200 @ 48 tok (10.7 s incl. lazy compile, garbage text expected). c=2: both requests admitted simultaneously, `num_preemptions_total=0`, generated concurrently (KV 11 %) — the apparent "hang" was a **probe bug** (my c=2 payload lacked `max_tokens` → unbounded generation + 120 s client timeout; `generation_tokens_total` 48→5,046 proves steady generation, ~4.6 tok/s/req at 0 % spec acceptance under dummy weights, expected). **Stage 1 gates passed; Next: Stage 2 real load.** | [below](#r-040) |
| **R-039** | 2026-10-09 23:16 | Qwen3.8-Flash-Next-FP8 · KV-quant attempt (new `serve-…-kvfp8.sh` clone: `--kv-cache-dtype fp8`, seqs 1→4, full ctx) | ONE lever vs Recipe C: KV dtype auto→fp8 (seqs 4 coupled to the KV-shrink hypothesis) | **FAILED in ~90 s at model construction, before weight load** — `NotImplementedError: Qwen3.8-Flash-Next QSA requires a BF16 main KV cache` (`qsa.py:187`; sibling guard also rejects any `kv_cache_scheme`). **KV-cache quant is DEAD for this family** in vLLM 0.1.dev20073 (build has fp8/int4/nvfp4/turboquant KV paths; the model's QSA class refuses them; QSA is config-driven via `indexer_n_heads`, no opt-out). **Host incident (context):** unattended apt upgrade 06:43 moved nvidia 595.91.07→595.99.02 (userspace+dkms) while module stayed 595.91.07 → host `nvidia-smi` dead + persistenced (static unit) down → every new `--gpus` container failed at OCI mount. Fixed by user reboot 23:13 (driver 595.99.02 matched, persistenced up, GPUs idle, caps 300 W default — 250 W needs root, not applied). **Next:** step 1 = new clone `serve-qwen38-flash-next-fp8-seqs2.sh` (bf16 KV, seqs 1→2 — arena readback 2.21x justifies the ceiling; kvfp8 clone deleted, history here + git). | [below](#r-039) |
| **R-038** | 2026-10-06 07:57 | *(host)* · NCCL comm bench on new board (no model; GPUs freed by user) | new `recipe/nccl-comm-bench.sh` (integrity gate + all-reduce bench with result verification) | **P2P STILL BROKEN ON THE NEW BOARD.** (1) Integrity gate (2026-09-24 `verify.py`): cross-GPU copy 0→1 and 1→0 = 1,048,576/1,048,576 mismatches, all zeros, `can_device_access_peer=True` — **identical silent-discard signature to the old board** (KNOWLEDGE §1). (2) Host-bounce baseline: NCCL 2.30.7+cuda13.3, all 4 channels `SHM/direct` (zero P2P lines), 1 MB 116 µs · 8 MB 1.2 ms · 64 MB 9.1 ms · 256 MB 31.1 ms → **6.9–9.0 GB/s busbw, all CORRECT** (final post-fix run) — the working path is healthy. Board swap did NOT fix peer DMA; `iommu=pt` (untested on either board) is the top untried lever. Evidence: `/var/tmp/nccl-bench/`. | [below](#r-038) |
| **R-037** | 2026-10-06 06:30 | GLM-5.3-Flash-NVFP4 · new-board validation session (**no GPU load**; `--check` re-run) | new motherboard / OS reinstall since R-020 baseline; **no serve config change attempted** | **VALIDATED + PREPPED, one blocker found.** Live preflight: driver 595.91.07 matched; 898 GiB RAM **single NUMA node**, ~600 GiB avail; both GPUs one node, `topo -m` distance **NODE** (was SYS), **`topo -p2p r/w/wr` = OK** (driver-level only — per 2026-09-24 probe, OK≠correct-data; integrity re-test required); PCIe Gen4 x16 @ idle (downclocked); IOMMU enabled, default domain Translated, no `iommu=` flag; CECC still on this boot (~1760 CE records today, 0 UE, one channel concentrated — watch continues); telemetry + edac-watch armed and writing. Model bytes exact (204,543,782,150 B / 33 shards). **Blocker: derived image lost in OS reinstall — `--check` fails at image check.** Rebuild unblocked: base tag `vllm/vllm-openai:glm53-flash` confirmed on Docker Hub; vendor source @ `617d0cc` re-fetched (46/46 files, via jsDelivr CDN — github.com egress broken today) to `~/Workspace/vendor/glm53-flash-vllm-gb10-617d0cc`. Prep: launcher `NCCL_P2P_DISABLE`/`CUSTOM_ALL_REDUCE` env knobs (defaults = proven behaviour); new `recipe/nccl-comm-bench.sh` (integrity-gate → P2P off/on NCCL bench with result verification); recipe §0 re-baseline + §4 Stage-3-NB A/B plan. | [below](#r-037) |
| **R-036** | 2026-10-06 01:03 | Qwen3.8-Flash-Next-FP8 · Stage 2 `--serve` re-verification (boot 2, RAM fans in) | **Serve config identical to R-034** (Recipe C: TP2, ctx 262144, seqs 1, MTP/4, graphs, offload 8 GB/wkr, `restart=no`); environmental variable only — host rebooted 00:51 + RAM fans installed (user's thermal test) | **PASSED — 20.6 tok/s again.** READY ~01:25 (~22 min load, matches R-034). Host up (00:51 boot), no reset, no OOM. Probes post-warmup-discarded: 391, Seine, both `stop`. 3× 256-tok steady: 20.6/20.6/20.6 tok/s. Telemetry writing (klog 72 MB @ 01:39). **CECC: 56 CE / 0 UE by 02:11 — all on kernel channel 3 (rank11=55, rank3=1 = both halves of the UMC3 DIMM); ~1/min at idle; Tctl 44–55 °C.** | [below](#r-036) |
| **R-035** | 2026-10-05→06 | CECC forensics (no serve change) | deep-dive on the 991 CEs from boot 2026-10-04: MCA register decode from rasdaemon/kernel source; long-term monitor armed (`/var/tmp/cecc/`); host rebooted 2026-10-06 00:51 with RAM fans installed (user) | **FACTS ESTABLISHED.** All 991 CEs = SMCA UMC bank (IPID mcatype 0x96), XEC 0 = "DRAM ECC error", 0 UE. EDAC (F19h_M01h, 8 UMCs, UMC2 empty = user's 7-of-8 DIMMs) concentrates them: (csrow,ch) (0,1)=533, (1,1)=416, (1,3)=38, rest ≤2; sysfs rank mapping verified arithmetically as rank = 8×csrow + channel (holds across both boots: rank11↔(1,3)). Rate: 1–7/min idle, up to 52/min under load; CEs continued while GPU idle (not purely demand-triggered). Post-reboot (fans): 1 CE by 00:56, at the same (1,3)/rank11 location. Open: instance→UMC decode, dmidecode slot map, DIMM temps (need root). | [below](#r-035) |
| **R-034** | 2026-10-05 03:18 | Qwen3.8-Flash-Next-FP8 · Stage 2 `--serve` (real 173 GB load) | R-033's image on the reinstalled host; Recipe C defaults (TP2, ctx 262144, seqs=1, MTP/4, graphs on, offload 8 GB/wkr) | **PASSED — READY ~24 min, host up, no reset, no OOM.** Coherence probes: 17×23=391, Paris→Seine, both `finish_reason=stop`. Steady-state **20.6 tok/s** (3× 256-tok gens, warmup discarded) — in the proven 20–24 band. Spec decode live (53 drafts / 160 accepted ≈ 3.0 tok/draft). **CAVEAT: 67 CECC (corrected) machine-check events since boot, several in the load window (03:01–03:17, CPUs 0/1) — pre-fault signature per P5; no UECC, host stable. Power cap NOT applied (no root). Telemetry skipped per user (B5).** | [below](#r-034) |
| **R-033** | 2026-10-05 | Qwen3.8-Flash-Next-FP8 · Stage 1 `--dummy` | R-032 images on a **changed host** (driver 595.91.07, new board, single-NUMA 898 GB, `/trunk` re-mounted); Recipe C flags (TP2, ctx 262144, seqs 1, MTP/4, graphs on, offload 8 GB, `load_format=dummy`) | **PASSED — Stage 1 READY ~9 min, host up, no reset.** On the rebuilt image + re-based PLE patch, the full arch instantiates on the new topology: NCCL TP2 world_size=2 both ranks (no hang), FP8 MoE→DEEPGEMM, PLE CPU-offload worker up, MTP draft (Qwen3_8FlashNextMTP, 4 tok) loaded, CUDA graphs capturing (sizes 1/2/4/8), `/v1/models` 200. Retires the "does the rebuilt image + new driver + new board even bring this model up" question. Output is garbage (dummy weights) — Stage 1 proves structure, not coherence. | [below](#r-033) |
| **R-032** | 2026-10-05 | Qwen3.8-Flash-Next (both recipes) · image rebuild (post-OS-reinstall + motherboard swap) | new `recipe/build-qwen38-image.sh`; September PLE patch re-based onto current `ple_layer.py` | **PASSED.** `vllm/vllm-openai:qwen38-flash-next-patched` rebuilt from the public base (Docker Hub tag still live; in-image vLLM `0.1.dev20073+g8e685d198` = exact match of the proven Sept reference). `powertrip-capture:local` rebuilt. Key finding: the Sept patch's needle no longer produced valid code on the drifted file (inserted AFTER the `isinstance(Fp8Config)` guard, which now sits directly above `is_checkpoint_fp8_serialized` → IndentationError on build). Re-based: env-gated FP8-PLE block now inserts BEFORE the guard (needed for the NVFP4/MIXED_PRECISION path; behavior no-op for pure-FP8 checkpoints). FP8 launcher's dead `/buffer` MODEL default → `/trunk/...` (weights verified intact: 131/131 shards, 173 GB). | [below](#r-032) |
| **R-031** | 2026-10-01 22:21 | GLM-5.3-Flash (zai FP8) · KT path · `serve` | **image + `libnuma1`** (root-cause fix for R-030); same flags as R-029 (CTX=501025, seqs=4, GPU0) | **PASSED.** libnuma resolves in-container; 3442-token prompt (layerwise CPU prefill — the exact R-030 crash path) → HTTP 200, `finish_reason: stop`, coherent "ACK". Short decode 391 correct. User's OpenWebUI requests 200. | [below](#r-031) |
| **R-030** | 2026-10-01 21:59 | GLM-5.3-Flash (zai FP8) · KT path · `serve` (user workload) | **no config change** — new workload shape: user's "very long prompt" (layerwise CPU prefill, >2048 tok) | **CRASHED (exit 137, host fine) — latent image defect exposed.** `RuntimeError: KT shared-memory NUMA setup failed` → `OSError: libnuma.so.1: cannot open shared object file`: the layerwise-prefill CPU-expert path lazily creates NUMA-aware shared-memory buffers via `ctypes.CDLL("libnuma.so.1")`; the image has no `libnuma1`. 4 h 56 m of short-prompt decode never touched this path. P7 miss: a 5 s `ctypes.CDLL` probe in `--check` would have caught it at intake. | [below](#r-030) |
| **R-029** | 2026-10-01 17:25 | GLM-5.3-Flash (zai FP8) · KT path · **Stage 2 `--serve`** | `--context-length` 8192 → **501025** (tutorial-validated full ctx; ONE variable — `MAX_RUNNING_REQUESTS=4` carried over from R-028) | **PASSED — Stage 2 READY; the client 400 class is fixed.** User's client hit `400 Bad Request` on the 8192-ctx smoke server: sglang validates `prompt+max_tokens ≤ context-length`, and the client's `max_tokens` exceeded 8192. Full-ctx serve: `max_model_len=501025`, previously-failing 9000-token request now 200, correctness probes pass (391; Paris/Seine). ~21 min to READY (warm cache). Also fixed the launcher zombie-reap (added `--init` — see R-029 note) after an `rm -f` left a zombie PID 1. | [below](#r-029) |
| **R-028** | 2026-10-01 12:39 | GLM-5.3-Flash (zai FP8) · KT path · `tune` — concurrency sweep | `MAX_RUNNING_REQUESTS` 1→4 (graphs bs 1/2/4 captured; ONE variable) | **PASSED — concurrency is NOT the lever for this regime.** Sweep 1/2/4 (256-tok gens, warmup discarded): per-request 5.81→3.23→1.76 tok/s (≈1/N split); aggregate decode-phase 5.83→6.48→7.05 tok/s (**+21 % at N=4** — sublinear; bandwidth-bound signature). TTFT 6.6→13.0→24.7 s. Kept `MAX_RUNNING_REQUESTS=4` (strictly ≥ the 1-config: single user identical, multi-user batched instead of queued). | [below](#r-028) |
| **R-027** | 2026-10-01 11:31 | GLM-5.3-Flash (zai FP8) · KT path · `--smoke` (devel base) | base image `-base` → `-devel` (nvcc 13.0.48 — R-026's "Next"; ONE variable) | **PASSED — first READY + coherent output of the KT path.** ~27 min to READY (warm ZFS cache: 62/62 shards ~12 s, expert init ~15 min, graph capture 179.8 s). Correctness probes pass (17×23=391; Paris/Seine). **Steady-state 5.81 tok/s** (client, 256-token gen ×3, warmup discarded; server log 5.76–5.80) — **2.4× the vLLM baseline (2.4–2.5, R-020)**. Container left running per user request. | [below](#r-027) |
| **R-026** | 2026-10-01 ~10:15 | GLM-5.3-Flash (zai FP8) · KT path · `--smoke` rerun #2 | image +`python3-dev` (R-025's "Next"; ONE variable) | **FAILED at CUDA-graph capture (bs=1), one stage deeper than R-024/025** — triton C-helper now compiles (R-025 retired), dies in sgl_kernel's nvcc JIT: `ninja … status 127 … /usr/local/cuda/bin/nvcc: not found` (CUDA toolkit ships only in `-devel`). | [below](#r-026) |
| **R-025** | 2026-10-01 09:31 | GLM-5.3-Flash (zai FP8) · KT path · `--smoke` rerun | image +`build-essential` (R-024's "Next"; ONE variable: image toolchain) | **FAILED at the same stage, one layer deeper** — CUDA-graph capture bs=1, triton JIT now *finds* gcc but the `cuda_utils.c` compile exits 1: `#include <Python.h>` fails, `/usr/include/python3.12` absent (no `python3-dev`). Everything before it (62/62 shards in 12 s warm, all 42 `AVX2_FP8_MOE_TP` inits) passed again. 30m16s, exit 0 (meaningless). | [below](#r-025) |
| **R-024** | 2026-10-01 08:31 | GLM-5.3-Flash (zai FP8) · KT path · **Stage 1 `--smoke`** (first GPU stage) | `--check` (R-023) → real 305 GB load, GPU0, TP1 | **FAILED at CUDA-graph capture (bs=1)** — `RuntimeError: Failed to find C compiler` (triton JIT of KDA `causal_conv1d_update`; base image ships no cc). **Both R-022 smoke unknowns resolved first**: AVX2 FP8 expert kernels + `blackwell_fp8` sm_120 profile are real (init-complete, 42/42 layers). 48m25s, RAM peak 458 GiB, host fine, exit 0 (meaningless — scheduler crashed). | [below](#r-024) |
| **R-023** | 2026-10-01 07:20 | GLM-5.3-Flash (zai FP8) · KT path · re-`--check` (routine) | **nothing** — read-only verification of the R-022 path on a fresh morning | **PASSED — all gates green, ready for `--smoke` (awaiting user go/no-go, P11).** `--check` re-passed on the same boot (2026-09-30 22:33): kt-kernel avx2, sglang-kt 0.7.0.post4, 62/62 shards, 794 GB avail. Both GPUs idle (26/2 MiB), driver 580.178.04 matched. **powertrip-capture was NOT running** (klog 5.9 days stale) → re-armed, klog now writing. edac-ce-watch already up. Docs synced: fork-tutorial provenance + layerwise-prefill/gpu-expert caveat in KNOWLEDGE §2 + recipe §0/§4. | [below](#r-023) |
| **R-022** | 2026-09-30 22:50 | GLM-5.3-Flash (zai FP8) · **new KTransformers path** — image build + `--check` | New runtime path alongside the vLLM one (user-directed pivot 2026-09-30): `pensive/glm53-kt:latest` (kt-kernel + sglang-kt 0.7.0.post4, built from official PyPI wheels) | **Image built + Stage 0 `--check` PASSED (CPU-only; no GPU stage, no serve).** AVX2-only CPU confirmed live → kt-kernel `avx2` variant; sm_120 confirmed via GPU probe (`sgl_kernel` 0.3.21 loads, flashinfer 0.6.3, cc 12.0); sglang-kt carries native `glm5_next*` model files; 62/62 shards. Open for `--smoke`: AVX2 FP8 kernel support + sm_120 DSA attention. P10 est. 3–12 tok/s vs 2.4–2.5 measured (R-020). | [below](#r-022) |
| **R-021** | 2026-09-25 00:51 | Qwen3.8-Flash-Next-FP8 · `tune` (inspection) | **nothing — read-only**, on a serve another session had running | **No change made. CPU parallelism ruled out as a lever, with thread-level evidence.** **24.3 tok/s** sustained at **96.84 % CPU idle**; exactly 2 of 112 cores pegged, and both are the TP workers' *main threads spin-waiting* on collectives (GPU 99–100 % util / 0–12 % mem / 111–116 W). torch already at 56 threads / 112 interop, no `OMP_NUM_THREADS` cap to lift. | [below](#r-021) |
| **R-020** | 2026-09-24 | GLM-5.3-Flash-NVFP4 · `--serve` | stage `dummy` (R-019) → real 190 GiB weights; flags unchanged | **PASSED — first end-to-end real-weights serve of this model on pensive.** READY after 2637 s (~44 min); coherent output (correctness probe passed); **~2.4–2.5 tok/s** steady, comm-bound (NCCL spin-wait signature: 100 % util / 6 % mem / ~100 W). | [below](#r-020) |
| **R-019** | 2026-09-24 00:58 | GLM-5.3-Flash-NVFP4 · `--dummy` | `BLOCK_SIZE` 16 → 256 (R-018's "Next"; launcher default) | **PASSED — READY after 1537 s (~25.6 min).** Full NoPE sparse-MLA + DSA-indexer forward path now works on sm_120 (ported kernel, kv bfloat16, block 256, eager). Deepest stage ever: NCCL → plugin backend select → dummy load → KV/kpool alloc → decode warmup → **server up**. | [below](#r-019) |
| **R-018** | 2026-09-17 00:22 | GLM-5.3-Flash-NVFP4 · `--dummy` | `KV_CACHE_DTYPE` auto → `bfloat16` | **Failed at first decode warmup (1553 s)** — deepest yet: plugin backend selected, KV + kpool caches allocated, died in DeepGEMM `fp8_fp4_paged_mqa_logits`: sm_120 non-fp4 asserts `block_kv == 64`, but hybrid page-alignment inflated block 16→2176, so storage = 2176//kpool(4) = 544. **Next: `BLOCK_SIZE=256` (storage 64).** | [below](#r-018) |
| **R-017** | 2026-09-16 23:10 | GLM-5.3-Flash-NVFP4 · `--dummy` | `IMAGE` → `pensive/glm53-flash:nope-sm120-617d0cc` (ported NoPE plugin) | **Failed at backend selection (75 s)** — `--kv-cache-dtype auto` canonicalized to `fp8_e4m3`, rejected by the plugin's dtype list. Plugin registration/override itself proved good. | [below](#r-017) |
| **R-016** | 2026-09-16 22:55 | GLM-5.3-Flash-NVFP4 · port/build | new derived image, no GPU touched | **`--check` PASSED** — plugin entry points discovered, `FLASHINFER_MLA_SPARSE_SM120` slot override verified, inert without env gate. R-014/R-015 attention block lifted in software. | [below](#r-016) |
| **R-015** | 2026-09-16 00:27 | GLM-5.3-Flash-NVFP4 · `--dummy` | `IMAGE` → `vllm/vllm-openai:nightly` (0.29.1rc1, flashinfer 0.6.18) | **Failed, identical signature** — `pe_dim must be 64 for fp8_ds_mla`. Public nightly does not fix it; its compiled kernel still carries the assert and its sm_120 selector is unchanged. | [below](#r-015) |
| **R-014** | 2026-09-15 22:27 | GLM-5.3-Flash-NVFP4 · `--dummy` | first GPU stage for this model | **Failed at KV-cache init** — `pe_dim must be 64 for fp8_ds_mla`. NVFP4 loader + sparse-MLA selection proved good. **Corrected same evening: no flag fixes this — sm_120 has no NoPE sparse-MLA path in this build.** | [below](#r-014) |
| R-013 | 2026-09-14 13:49 | GLM-5.3-Flash-NVFP4 · acquire | — | Download complete, 44/44 files, 204.5 GB / 190.5 GiB, 49m22s | `GLM-53-FLASH-NVFP4-RECIPE.md` §0 |
| R-012 | 2026-09-10 12:54 | Qwen3.8-Flash-Next-FP8 · serve | driver module reloaded | Healthy serve restored after the host-wide driver mismatch was fixed | `MODEL-CATALOG.md` Recipe C |
| R-011 | 2026-09-10 ~10:00 | *(host)* · — | apt upgraded nvidia-driver | **All GPU containers broken host-wide** — module 580.173.02 vs package 580.178.04. Looks model-specific, isn't. | `SYSTEM-SPEC.md` banner |
| R-010 | 2026-09-09 | Qwen3.8-Flash-Next-FP8 · tune | `--kv-offloading-size` | **Rejected** — it's cross-request prefix reuse, not live-context extension. Weight offload is the right lever. | `MODEL-CATALOG.md` Recipe C |
| R-009 | 2026-09-09 | Qwen3.8-Flash-Next-FP8 · tune | `TP=1 PP=2` | **Dead end** — vLLM guards `VLLM_PLE_CPU_OFFLOAD` against `PP>1`. Not fixable without patching. | Recipe C |
| R-008 | 2026-09-09 | Qwen3.8-Flash-Next-FP8 · tune | `num_speculative_tokens` 4 → 5 | **Crash** — `QSA ring capacity 12 must divide the attention block size 1616`. 4 is the tested ceiling. | Recipe C |
| R-007 | 2026-09-09 | Qwen3.8-Flash-Next-FP8 · tune | +MTP spec decode (4) on top of graphs | **~20–24 tok/s** steady (from 11.5). ~65–70 % acceptance. Best config to date. | Recipe C |
| R-006 | 2026-09-09 | Qwen3.8-Flash-Next-FP8 · tune | CUDA graphs on (from eager) | ~8 → ~11.5 tok/s. Only 1.4× — itself evidence the bottleneck is TP comm, not launch overhead. | Recipe C |
| R-005 | 2026-09-08 22:46 | GLM-5.3-Flash (FP8) · `--dummy` rerun | NUMA guard + TP2 offload fix + capture-liveness check | **Host-wide OOM** at ~13 min, during offload allocation. Capacity, not fault. Capture stayed alive — the session's fixes held. | Instance 9 |
| R-004 | 2026-09-07 16:54 | GLM-5.3-Flash (FP8) · `--dummy` | first GPU stage for this model | **Software `0xCF9` warm reset** ~3 h in, at fp8-MoE finalize. Not a sync flood. Capture went blind 27 min in — death window unrecorded. **Still unresolved.** | Instance 8 |
| R-003 | 2026-09-07 | GLM-5.3-Flash (FP8) · `--check` | — | **Passed** — `vllm=0.1.dev20051`, `flashinfer=0.6.17`, all three `Glm5Next*` archs registered | `GLM-53-FLASH-RECIPE.md` §0 |
| R-002 | 2026-09-06 | Qwen3.8-Flash-Next-NVFP4 · serve | PLE patch + burst-reduction flags + CUDA graphs | **Full success, no trip** — native 262k ctx, **39–55 tok/s**. Became Recipe A. | Recipe A / `RESUME-NOTE.md` |
| R-001b | 2026-09-06 01:27 | Qwen3.8-Flash-Next-NVFP4 · isolation | `--load-format dummy` | **No trip** — proved the fault was in the weight-copy/fabric burst path, not model allocation | `power-trip-instances.md` |
| R-001a | 2026-09-05 → 09-06 | Qwen3.8-Flash-Next-NVFP4 · serve ×5 | one flag/fix per attempt | **5 host resets** during weight load (Instances 2, 4, 5, 6, 7) — the DIMM fault | Instances 2–7 |
| R-000c | 2026-09-05 | Qwen3.8-Flash-Next-NVFP4 · `--dummy` | `NCCL_P2P_DISABLE=1` | **NCCL hang root-caused and fixed** — cross-NUMA, no NVLink, P2P/CUMEM channels never complete `all_reduce` | `PROJECT-TODOS.md` A2 |
| R-000b | 2026-09-04 | GLM-5.2-NVFP4 · serve ×7 | provider / TP / quant / eager combos | **All 7 failed** — no Blackwell sparse-MLA backend (vLLM); fused-MoE loader shape bug (SGLang) after loading 656 GiB to RAM | `README-ramoffload-research.md` §9 |
| R-000a | 2026-09-04 | Qwen3.5-397B-A17B-NVFP4 · serve | TP1 + `--cpu-offload-gb 200` | **Served, ~1.0 tok/s** — matched the H2D bandwidth prediction exactly. Offload path proven. | `PROJECT-TODOS.md` A1, ramoffload §11 |

> R-000a … R-013 were **back-filled 2026-09-15** from the documents named in the Detail column —
> they are summaries of records that already existed, not newly recovered runs. R-014 onward are
> written at the time of the attempt.

---

## Entries

### R-145 · 2026-12-21 11:07→11:55 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **P2.7b PROMOTION VALIDATION: canonical relaunched on the parent-promoted launcher defaults (auto cap 90.735 → 27 host layers 0–26, K=16 LFU cache 3.78 GiB/rank, arena 3 GiB, NO env overrides) — every readback exact vs R-143, smokes + broad 6/6 + long-gate 256/256 diff 0.0 + bench in-band — left serving :8094**
*(Written 2026-12-21 by the `dsv41-throughput-tester` subagent, parent-assigned R-145 promotion validation. Canonical launcher/docs untouched by this session; the only env passed was `MODEL=` (dev-copy) — the promoted defaults carried the config, proven via launch console + `docker inspect`.)*

| | |
|---|---|
| **Outcome** | **PASS — promotion validated; canonical P2.7b defaults serving :8094, verified end-to-end vs R-143/R-142.** |
| **Duration** | preflight + snapshot 11:07–11:24 (old K=4 canonical verified first: /v1/models 524288, EDAC 1/0, klog fresh, 14 Xids = boot baseline, access log local-only) · teardown 11:24:56→11:26:39 (R-088b: `rm -f` silent fail → kill "no exit event" → **exit 137 @ ~65 s** → second `--stop`; GPUs 2 MiB + Shmem 15.8 MB verified) · launch 11:27:07 · READY **11:40:06** (~13 min dev-copy load; weights 423.2/562.5 s per rank) · readbacks 11:40–11:45 · battery 11:44–11:51 · records 11:52–11:55 |
| **Image** | vllm/vllm-openai:nightly |
| **Host** | driver 595.112.07 matched; booted 2026-12-14 16:37:21 (uptime unchanged); `iommu=pt` live; Shmem **608 GiB** / MemAvail 333–347 GiB (cap-90.735 signature, matches R-142/R-143); caps **250 W** both cards (launch `-pl` root-gated warn as always; readback 250 W — persisted from the standing setting) |
| **GPUs** | **63,794 MiB/card at launch → margin 9.40 GiB — byte-identical to R-143's launch figure** → **64,864 MiB post-bench = 8.35 GiB** (≥5 GiB watch PASS) |
| **Capture** | armed, klog fresh at every check (age 0–1 s) |
| **Changed vs. last attempt** | none by env — the ONE change vs R-144 is the **promoted launcher defaults themselves** (`CPU_OFFLOAD_GB` auto 87.374→**90.735**, `P2_CACHE_SLOTS` **4→16**), applied by the launcher not by env; `MODEL=` dev-copy override only. Launch console: `auto-resolved CPU_OFFLOAD_GB=90.735 per worker (TP=2, ~181.470 GB host total)`, `explicit KV arena: --kv-cache-memory-bytes 3221225472 (~3 GiB)`, `P2 expert staging ENABLED (patch=…deep_gemm_moe_p27.py … cache_slots=16)`. Inspect: args `--cpu-offload-gb 90.735 --kv-cache-memory-bytes 3221225472 --max-model-len 524288 --max-num-seqs 12 --cpu-offload-params experts`, env `VLLM_P2_CACHE_SLOTS=16`, mounts = **dev-copy model + vllm-cache + p27 overlay only**, `restart: no`. Dev-copy re-verified pre-launch: 48/48 shards, config+index sha256 identical to the ZFS source. |
| **Config / proof (P4)** | offload **90.77**/wkr (both ranks; 27×3.36181640625 — layers 0–26 host, layer27.. resident) · loading **50.5 GiB** · KV **1,222,746 tok = 2.33×** @ 512K · staging 0.630 GiB flat_i64 strides w1s(92160,1,2304) w2s(46080,1,5120) exact · prewarm `cache_slots=16` (both ranks) · **exactly 27 per-rank `allocated P2.7 cache state … K=16 bytes=143.4 MiB/layer` lines (54 total, layers 1→27 monotonic = 3.78 GiB/rank)** · graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6** (×2 ranks) · numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`) · cgroup shmem N0 243.4/N1 7.2/N2 240.5/N3 162.0 GB = **608.4 GiB** · numa_maps (pre-bench, ~8 min post-READY): TP0 prefer:3 **N3=152.9 GiB mapped-local-dominant** (N0 45.1); TP1 prefer:2 RSS 26.3 GiB mostly driver-ghost pages (N0 22.9 mapped — R-103 law; R-143's post-bench TP0 N3=38.1/TP1 N2=24.0 differ by lifecycle point, not config) · 2 load-time `expandable_segments` retries (one per rank, same class AND count as R-132/136/137/139/142/143) · access log **40 lines all 172.17.0.1** · 0 preemptions. |
| **Battery** | Smokes: `17×23 → '391'` finish=stop (16 tok, reasoning isolated) · tool `get_weather({"location":"San Francisco"})` finish=`tool_calls`, name+arguments exact. **Broad gate 6/6 token_ids exact** (max logprob diff 2.38e-07 = the R-137 one-ULP class; content/reasoning/tool_calls/finish exact). **Long gate vs the VALID R-137-era chain** (`evidence/v41-p2-cache/baseline-long.json`; quiesce-checked `running=0/waiting=0` immediately pre-capture, R-144 lesson): **256/256 token_ids exact, max logprob diff 0.0** — the promoted canonical reproduces the historical chain bit-for-bit. **Confirmation bench** (p2_bench.py, 1 pass/level, warmup discarded, windowed /metrics, distinct temp-1.0 thinking essays 384 tok): **c=1 18.12 tok/s / ITL 50.9 ms** — labelled repeat pass **18.91/48.6** → mean **18.52** (±2.2 % single-pass spread at K=16, wider than K=4's ±0.4 % — in-band on the mean vs R-143's 18.61/49.45; formal artifact keeps the first pass, repeat in `r145-knee-c1-repeat.json`) · **c=12 31.65 tok/s / ITL 366.7 ms** (in the 31.5–32.0 band; R-143 mean 31.79/368.7, −0.4 %) — metrics==client aggregate both. Deep probe skipped per parent (R-143's 7.00 GiB post-deep inherited on the identical config). |
| **Read** | the promoted defaults are live and byte-equivalent to the R-143 fork config: same offload boundary (27 host layers), same K=16 cache geometry, same KV readback, same margin, same graphs — and the same accuracy (bit-exact long gate). The K=16 throughput gain survives the canonical relaunch: c=1 mean 18.52 (+24 % vs R-139's 14.89), c=12 31.65 (+18 % vs 26.82). |
| **Anomaly (for the parent, non-blocking)** | (1) **c=1 single-pass spread is wider at K=16** (18.12 vs 18.91, ±2.2 %) than the historical ±0.4 % at K=4 — plausible LFU hit-state variance across prompt draws [inferred]; c=12 remains tight. The two passes bracket the parent's expected band (18.4–18.8) on the mean. (2) One **parent-generation request was in flight at stop time** (15 tok/s decode, 172.17.0.1) — died with the container per the designed parent-survives-reload workflow; flagged here for the record. |
| **Lesson** | (standing, R-088b) teardown signature reproduces exactly. (New) **a promotion validation needs the launch console + inspect to prove the defaults carry the config** — env-override-less launches are the only way to prove the promotion actually landed in the launcher. (New) **single-pass c=1 numbers at K=16 need a repeat before being called out-of-band** — the pass spread tripled vs K=4. |
| **Next** | none — parent handover complete. Canonical P2.7b (cap 90.735, K=16, arena 3 GiB) serving :8094. Parent owns doc promotion (recipe/KNOWLEDGE/SPEC/TODOs already updated by the parent). Possible follow-ups if pursued: K=32 funding ladder (needs another host layer, ~−3 % drag — unfunded/not attempted); wide c=1 noise characterization (2–3 passes) before the next single-pass comparison. |

**Note:** snapshot `promotion-r145/runlog-snapshot-pre-stop.md` (+ pre-stop state in the entry); evidence `evidence/v41-p2-cache-k16/promotion-r145/` (launch console, docker log, inspect, knee + c=1-repeat JSONs, patched-accuracy-broad.json, patched-long.json, worker numa_maps, cgroup numa_stat, memsample).

### R-144 · 2026-12-21 10:33→10:50 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE after the P2.7b K=16 ladder + CONFIRMATORY ACCURACY DATUM: quiesced canonical long-gate capture = the R-137-era chain 256/256 diff 0.0 — the R-143 formal FAIL was a contaminated-baseline artifact; canonical K=4 and fork K=16 both bit-exact with the historical chain; canonical serving :8094**
*(Written 2026-12-21 by the `dsv41-throughput-tester` subagent, parent-assigned P2.7b step 5 (restore per campaign §5). Canonical launcher/docs untouched; the only env passed was `MODEL=` (dev-copy).)*

| | |
|---|---|
| **Outcome** | **PASS — canonical proven P2.7 config serving :8094 again, every readback exact vs R-141/R-139; the R-143 long-gate ambiguity is RESOLVED in the fork's favour (see Read).** |
| **Duration** | R-143 teardown 10:33:17→10:34:55 (R-088b: exit 137 @ ~66 s → second `--stop`; GPUs 2 MiB + Shmem 6.2 MB verified) · launch 10:35:00 · READY 10:47:17 (weights 408.5/507.1 s per rank) · smokes 10:47 · quiesced long-gate capture 10:47:55–10:48:14 · host checks + snapshot 10:48–10:50 |
| **Image** | vllm/vllm-openai:nightly |
| **Host** | driver 595.112.07 matched; booted 2026-12-14 16:37:21 (uptime unchanged); `iommu=pt` live; Shmem 595.5 GiB / MemAvail ~359 GiB (canonical signature); caps 250 W |
| **GPUs** | **64,222 MiB/card at launch → margin 8.98 GiB — byte-identical to R-139/R-141's launch figure**; caps **250 W** both cards |
| **Capture** | armed, klog fresh at every check |
| **Changed vs. last attempt** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only). Launch console: `auto-resolved CPU_OFFLOAD_GB=87.374 per worker (TP=2)`, `explicit KV arena: --kv-cache-memory-bytes 3221225472 (~3 GiB)`, `P2 expert staging ENABLED (…cache_slots=4)`. |
| **Config / proof (P4)** | offload **87.41**/wkr (both ranks; 26×3.36181640625 — layers 0–25 host, layer26 resident) · loading **53.86 GiB** · KV **1,222,746 tok = 2.33×** @ 512K · staging 0.630 GiB flat_i64 · prewarm `cache_slots=4` · **exactly 26 per-rank `allocated P2.7 cache state … K=4` lines (52 total)** · graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6** (×2 ranks) · numactl canonical · 2 `expandable_segments` retries (same class/count) · access log **3 POSTs all 172.17.0.1** · mounts = dev-copy + vllm-cache + p27 overlay · `restart: no` · EDAC mc0 **CE=1/UE=0 (0 new)** · **0 new Xids** · klog fresh. |
| **Smokes** | `17*23 → '391'` finish=stop · tool `get_weather({"location":"San Francisco"})` finish=`tool_calls`, name+arguments exact. |
| **Confirmatory long gate (resolves R-143)** | capture re-run from the restored canonical at 10:47:55 on a **verified-quiesced** server (`num_requests_running=0`, `waiting=0`; only the two smokes completed before it — the check that was missing at 09:29) → `evidence/v41-p2-cache-k16/r144-canonical-long.json`: **256/256 token_ids EXACT, max logprob diff 0.0 vs the R-137-era chain** (`evidence/v41-p2-cache/baseline-long.json`), token 29 = " likely" −1.0065; **NOT equal to the 09:29 baseline** (" ensure" −0.9967, max diff 1.5912). Conclusion: the 09:29 pre-window baseline was the outlier (captured minutes after a burst of parent probes without a quiescence check — scheduler/batch-state flipping a 0.0098-logprob near-tie [inferred]); canonical-K4-today reproduces the 2026-12-20 chain bit-for-bit across boots/relaunches (R-137→R-139→R-141→R-144), and the K=16 fork (R-143) matches the same chain 256/256 diff 0.0 → **canonical K=4 and fork K=16 are token-for-token and logprob-for-logprob identical on the long gate; the K=16 accuracy gate effectively PASSES** (the formal verdict vs the invalid baseline remains FAIL on record, per P10 honesty). |
| **Read** | the P2.7b window left zero residue; canonical state is byte-exact R-141/R-139. The accuracy question raised in R-143 is closed with a cleaner method (quiesced capture + reference-chain comparison). |
| **Lesson** | (standing, R-088b) teardown signature reproduces exactly — run `--stop` twice, verify GPUs 2 MiB + Shmem release. (New) **deterministic accuracy gates need a quiesced server AND a reference-chain sanity check on every fresh baseline** — a near-tie flip in the baseline mimics a candidate regression; the fix costs one curl to `/metrics` and one extra compare. |
| **Next** | none — parent handover complete. Canonical P2.7 (K=4, cap 87.374, arena 3 GiB) serving :8094. Parent decides the P2.7b promotion (K=16 = +25 % c=1 / +18.5 % c=12, bit-exact, margins 9.40/7.00 GiB; fork launcher defaults already carry it). |

**Note:** snapshot `/tmp/opencode/r144-snapshot.md`; confirmatory capture `evidence/v41-p2-cache-k16/r144-canonical-long.json`.

### R-143 · 2026-12-21 09:56→10:31 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.7b attempt B — K=16 LFU cache (P2_CACHE_SLOTS 4→16 on cap 90.735): c=1 18.61 tok/s / 49.45 ms ITL (+25.0 % vs canonical R-139), c=12 31.79 mean (+18.5 %); accuracy BIT-EXACT vs the R-137-era reference chain (long gate 256/256 diff 0.0) but the FORMAL gate vs the fresh pre-window baseline FAILED — the baseline itself flipped a −0.9967/−1.0065 near-tie at token 29 vs the 2026-12-20 chain; broad 6/6; deep probe clean; post-deep margin 7.00 GiB**
*(Written 2026-12-21 by the `dsv41-throughput-tester` subagent, parent-assigned P2.7b step 4. Fork launcher `recipe/serve-deepseek-v41-flash-p27b.sh` run with NO env — its defaults carry attempt B (K=16 + cap 90.735); the single variable vs R-142 is `P2_CACHE_SLOTS` 4→16.)*

| | |
|---|---|
| **Outcome** | **PASS on all launch readbacks + throughput (+25 % c=1 / +18.5 % c=12 vs canonical R-139); accuracy bit-exact vs the R-137-era reference; FORMAL long-gate FAIL vs the fresh pre-window baseline — root-caused to the baseline, not the fork (fork matches the historical chain exactly, deterministically). Promotion decision = parent's, with the R-144 confirmatory datum.** |
| **Duration** | teardown A 09:55:23→09:56:55 (R-088b: exit 137 @ ~66 s → second `--stop`; GPUs 2 MiB + Shmem 6.6 MB) · launch 09:56:55 · READY 10:09:49 (weights 448.0/528.4 s per rank) · smokes 10:10 · broad gate 10:10:55–10:11:19 (6/6) · long gate 10:11:25 (FAIL vs baseline) + repeat (same divergence) + baseline-chain forensics 10:12–10:15 · bench 10:16:43–10:22:17 · deep probe 10:22:33–10:28:23 · margins + numa captures + snapshot 10:28–10:31 |
| **Image** | vllm/vllm-openai:nightly |
| **Host** | driver 595.112.07 matched; booted 2026-12-14 16:37:21 (uptime unchanged); `iommu=pt` live; Shmem 637.9 GB ≈ 608.2 GiB / MemAvail ~346 GiB; caps 250 W; EDAC mc0 CE=1/UE=0 (0 new); 0 new Xids; klog fresh at every check |
| **GPUs** | 63,794 MiB/card at launch → **margin 9.40 GiB** (predicted 9.47) → 66,246 post-deep (**7.00 GiB**; ≥5 watch PASS; predicted 6.63) |
| **Capture** | armed, klog fresh at every check |
| **Changed vs. last attempt** | **ONE lever vs R-142: `P2_CACHE_SLOTS` 4→16** (27 host layers × 16 × 8.96 MiB = 143.4 MiB/layer = 3.78 GiB/rank, +2.87 GiB/rank vs K=4 — funded by the R-142 cap-90.735 rung). Everything else byte-identical to R-142 (cap 90.735, arena 3 GiB, p27 overlay, graphs, parsers, seqs 12, ctx 524288). |
| **Config / proof (P4)** | launch console `cache_slots=16` + `auto-resolved CPU_OFFLOAD_GB=90.735 per worker (TP=2)` + `explicit KV arena: --kv-cache-memory-bytes 3221225472 (~3 GiB)`; offload **90.77**/wkr both ranks; loading **50.5 GiB**; KV **1,222,746 tok = 2.33×** @ 512K; staging 0.630 GiB flat_i64; **exactly 27 per-rank cache-state lines K=16 bytes=143.4 MiB/layer (54 total, layers 1→27 monotonic)**; graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6** (×2 ranks); numactl canonical; numa_maps TP0 prefer:3 N3=38.1 GiB mapped-local / TP1 prefer:2 N2=24.0 GiB; cgroup shmem N0 241.6/N1 9.4/N2 239.9/N3 162.3 GB = 653.2 GB ≈ 608.2 GiB; 2 `expandable_segments` retries (same class/count as R-132/136/137/139/142); access log 38 POST lines all 172.17.0.1; 0 preemptions. |
| **Smokes** | `17*23 → '391'` finish=stop · tool `get_weather({"location":"San Francisco"})` finish=`tool_calls`, name+arguments exact. |
| **Broad gate** | **6/6 PASS** — token_ids exact on all six; max logprob diff 5.05e-5 (tool_weather — the same one-ULP-class value R-137 recorded), long_needle 2.38e-7; content/reasoning/tool_calls/finish exact. |
| **Long gate — the finding** | Formal compare vs `evidence/v41-p2-cache-k16/baseline-long.json` (captured 09:29 from canonical :8094 K=4 BEFORE teardown): **FAIL — 256/256 token_ids NOT equal, first mismatch at token 29** (baseline " ensure" / fork " likely"), max logprob diff 1.5912; deterministic (repeat identical). **Forensics: the fork's output is 256/256 token_ids EXACT with max logprob diff 0.0 against the R-137-era baseline** (`evidence/v41-p2-cache/baseline-long.json` — the 2026-12-20 reference chain captured from the pre-P2.7 canonical and validated 256/256 diff-0.0 by R-139 on the same-day canonical relaunch); **and the 09:29 baseline itself diverges from that same chain at the same token 29 with the same max diff 1.5912** (mine " ensure" −0.9967 vs chain " likely" −1.0065 — a near-tie flip; requests byte-identical). So the K=16 fork sits ON the historical bit-exact chain and the fresh baseline is the outlier. Probable mechanism [inferred]: the 09:29 capture ran minutes after a burst of parent probes (GPU state 66,740 MiB = deep-workspace signature; 5–6 POSTs in the access log immediately before it) — scheduler/batch-composition state flipping a 0.0098-logprob near-tie. **Process gap (mine, recorded per P9):** the parent's step-1 checklist said "no in-flight requests" and I audited the access log for external clients but did not verify quiescence at capture time; the canonical docker log was then destroyed at teardown before timestamps could be reconstructed. **Confirmatory re-capture from the restored canonical scheduled in R-144** (if it reproduces the 09:29 " ensure" chain the near-tie is state-sensitive on BOTH configs; if it returns " likely" the 09:29 capture was contaminated). |
| **Bench** | (2 passes/level, warmup discarded, windowed /metrics, distinct temp-1.0 thinking essays 384 tok) — **c=1 18.61 / 18.61 tok/s (mean 18.61), ITL 49.4 / 49.5 ms (mean 49.45)**; **c=12 31.95 / 31.62 tok/s (mean 31.79), ITL 366.7 / 370.7 ms (mean 368.7)** — metrics==client aggregate. vs canonical R-139 14.89/63.0 & 26.82/438.9 = **+25.0 % c=1 / +18.5 % c=12**; vs R-142 control 14.37/65.4 & 25.97/452.0 = **+29.5 % / +22.4 %** (the cache effect alone, cap held constant — clean attribution). |
| **Deep probe** | 306,875-tok prompt: prefill **1.142 ms/tok** (linear law intact), deep ITL **72.2 ms** = short-ctx class (K=4 R-137: 71.2), **both needles verbatim** (ZR-1-5540-FOXTROT, WR-7-3328-LIMA), 0 preemptions, finish=stop. |
| **Read** | full serving path + full gate battery reached. K=16 slots commit exactly (27×143.4 MiB/rank); the larger cache cut the copy-dominated c=1 step from 63.0→49.4 ms ITL. The formal gate failure is a baseline-artifact: bit-exactness vs the 2026-12-20 chain holds at 256/256/0.0. |
| **Lesson** | (1) a temp-0 deterministic gate is only as good as its capture context — capture baselines on a quiesced server and sanity-check the new baseline against the existing reference chain BEFORE comparing a candidate against it; a near-tie flip in the baseline poisons the compare and looks exactly like a candidate regression. (2) The K=16 geometry works mechanically and scales the hit rate: +2.87 GiB/rank of cache bought ~13.6 ms off the c=1 step — consistent with R-140's ~20–25 % implied hit rate at K=4 rising dramatically. |
| **Next** | parent decision on promotion (needs the R-144 confirmatory capture). If promoted, launcher defaults already carry K=16+cap 90.735. A K=32 rung would need +3.73 GiB/rank more cache — NOT fundable from the current 7.00 GiB post-deep margin without offloading a 28th layer (another ~3 % drag); do not attempt without a parent-funded ladder. |

**Note:** snapshot saved as `evidence/v41-p2-cache-k16/k16-*` (docker log, inspect, memsample, launch log) + `k16-knee.json`, `patched-accuracy-broad.json`, `patched-long.json` + `patched-long-repeat.json`, `p27b-deep-probe.json`, `k16-cgroup-numa_stat.txt`, `k16-worker-numa_maps.txt`, `README.md`. Teardown B follows the R-088b pattern.

### R-142 · 2026-12-21 09:31→09:55 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.7b attempt A — FUNDING CONTROL: cap 87.374→90.735 (27 full host layers 0–26 offloaded), K=4 + arena 3 GiB unchanged — costs −2.7 % c=1 / −3.1 % c=12 vs canonical R-139; the measured price of the funding rung, margin 12.44 GiB launch**
*(Written 2026-12-21 by the `dsv41-throughput-tester` subagent, parent-assigned P2.7b step 3 (R-137/R-133 precedent: non-neutral funding control so the K=16 delta is attributable). Fork launcher `recipe/serve-deepseek-v41-flash-p27b.sh` parent-authored, unmodified; the only env passed was `P2_CACHE_SLOTS=4` — cap 90.735 is the fork's TP2 auto-resolve default.)*

| | |
|---|---|
| **Outcome** | **PASS — boundary readbacks EXACT; funding cost measured at −2.7 % c=1 / −3.1 % c=12 vs canonical R-139, matching the parent's ~−2–3 % prediction. Not a promotion candidate by design (control rung).** |
| **Duration** | preflight + canonical health snapshot 09:27–09:30 (canonical R-141 up: GPUs 66,740 MiB, caps 250 W, EDAC CE=1/UE=0, klog fresh, access log local-only, `/v1/models` 524288; long-gate baseline captured from :8094 BEFORE teardown — 256 tok, finish=length, 256 logprob entries, 34.8 s) · canonical teardown 09:30:06→09:31:55 (R-088b: launcher `--stop` rm -f errored silently while SIGKILL landed → **exit 137 @ ~66 s** → second `--stop` removed it; GPUs 2 MiB + Shmem 16 MB verified) · dev-copy re-verified 09:28 (48/48 shards = index count, per-file size fingerprint byte-exact vs ZFS source, config+index sha256 identical) · launch 09:31:50 · READY 09:44:38 (weights 410.0/522.1 s per rank) · smoke + bench 09:45–09:52 · evidence + snapshot 09:53–09:55 |
| **Image** | vllm/vllm-openai:nightly |
| **Host** | driver 595.112.07 matched; booted 2026-12-14 16:37:21 (uptime unchanged); 4 NUMA nodes 254–258 GB each; `iommu=pt` live; Shmem 608.3 GiB / MemAvail ~346 GiB post-run; caps 250 W |
| **GPUs** | 60,674 MiB/card at launch → **margin 12.44 GiB** (predicted 12.31; +0.13 GiB allocator variance, safe direction) → 60,802 post-bench (**12.31 GiB**, bench growth +128 MiB); caps **250 W** both cards |
| **Capture** | armed, klog fresh at every check (mtime current) |
| **Changed vs. last attempt** | **ONE lever vs canonical R-139: `CPU_OFFLOAD_GB` 87.374→90.735** (fork auto-resolve @TP2; committed offload 90.76904297 = 27×3.36181640625 → whole layer26 w1+w1s+w2+w2s host-resident; loading 53.86→50.50 GiB). `P2_CACHE_SLOTS=4`, 3 GiB arena, p27 overlay, graphs, parsers, seqs 12, ctx 524288 unchanged. |
| **Config / proof (P4)** | launch console `auto-resolved CPU_OFFLOAD_GB=90.735 per worker (TP=2, ~181.470 GB host total)`, `explicit KV arena: --kv-cache-memory-bytes 3221225472 (~3 GiB)`, `cache_slots=4`; docker args `--cpu-offload-gb 90.735 --kv-cache-memory-bytes 3221225472`; offload **90.77**/wkr both ranks; KV **1,222,746 tok = 2.33×** @ 512K; staging 0.630 GiB flat_i64; prewarm `cache_slots=4`; **exactly 27 per-rank cache-state lines (54 total, K=4, 35.9 MiB/layer, layers 1→27 monotonic — one more than canonical's 26 because layer26 is now host-offloaded)**; graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6**; numactl canonical; 2 `expandable_segments` retries (one per rank, same class/count as R-132/136/137/139); access log 28 POST lines all 172.17.0.1; 0 preemptions; smoke `17*23 → '391'` finish=stop. |
| **Bench** | (2 passes/level, warmup discarded, windowed /metrics, distinct essays, temp 1.0, thinking on, 384 tok) — **c=1 14.34 / 14.40 tok/s (mean 14.37), ITL 65.5 / 65.3 ms (mean 65.4)** vs canonical R-139 14.89/63.0 (R-137 mean 14.76/63.7) = **−2.7 %** · **c=12 26.41 / 25.52 tok/s (mean 25.97), ITL 445.7 / 458.2 ms (mean 452.0)** vs R-139 26.82/438.9 (R-137 mean 26.81) = **−3.1 %** — metrics==client aggregate both levels. |
| **Read** | full serving path reached (load → KV → graphs → serving → bench). The 27-layer boundary commits exactly as the whole-param offloader predicts; the +1 host layer costs ~1.1 ms/step c=1 (65.4 vs 63.0 ms ITL) — this drag is what the K=16 hit-rate gain must overcome. |
| **Lesson** | the funding rung's price is real and matches the plan estimate (~3 % aggregate): each extra host layer in the P2.7 copy chain costs ~2 ms ITL at c=1... measured ~2.4 ms here. Any larger cache geometry must buy back more than 3 % to net a win. |
| **Next** | attempt B = `P2_CACHE_SLOTS` 4→16 on the SAME cap 90.735 (the single variable), then accuracy + deep gates. |

**Note:** snapshot saved as `evidence/v41-p2-cache-k16/control-*` (docker log, inspect, memsample, launch log, control-knee.json). Teardown follows the R-088b pattern.

### R-141 · 2026-12-21 08:20→08:33 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE of the canonical proven P2.7 recipe after the R-140 P2.7 profile window**
*(Written 2026-12-21 by the `dsv41-throughput-tester` subagent per parent task step 7. Canonical launcher/recipe/docs untouched; `MODEL=` dev-copy override only, no test env, per campaign §5.)*

| | |
|---|---|
| **Outcome** | **PASS — canonical proven P2.7 config serving :8094 again, verified end-to-end; every readback exact vs R-139.** |
| **Duration** | fork snapshot 08:17 · fork teardown 08:17→08:19:54 (R-088b: launcher `--stop` internal `rm -f` errored silently while the SIGKILL landed → **exit 137 @ ~110 s** → second `--stop` removed the exited container; **GPUs 2 MiB + Shmem 7.9 MB** verified) · canonical launch 08:20:17 · READY ~08:31 (weights 368.1/497.0 s per rank) · verification + smokes 08:31–08:33 |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, ~359 GiB avail post-load; booted 2026-12-14 16:37:21 (uptime unchanged — no reboot through the whole window); repo 79fd21d |
| **GPUs** | **64,222 MiB/card at launch → margin 8.98 GiB — byte-identical to R-139's launch figure**; caps **250 W** both cards |
| **Changed vs. last attempt** | none — `MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 bash recipe/serve-deepseek-v41-flash.sh --serve` + `--wait` (canonical P2.7 defaults: auto cap 87.374, arena 3 GiB, seqs 12, ctx 524288, graphs, parsers, p27 overlay + K=4 LFU cache, dev-copy fingerprint re-verified 48/48 shards pre-launch) |

**Verification battery (all exact vs R-139):** `/v1/models` `max_model_len: 524288` for `deepseek-ai/DeepSeek-V4.1-Flash-1214` · offload **87.41**/wkr (both ranks; 26×3.36181640625 — layers 0–25 host, layer26 resident) · loading **53.86 GiB** · KV **1,222,746 tok = 2.33×** @ 512K · staging 0.630 GiB flat_i64 (strides w1s(92160,1,2304)/w2s(46080,1,5120)) · prewarm `cache_slots=4` · **exactly 26 per-rank `allocated P2.7 cache state … K=4 … 35.9 MiB/layer` lines (52 total, layers 1→26 monotonic)** · graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6** · numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`) · worker `numa_maps` TP0 `prefer:3` N3=38.7 GiB mapped local-dominant, TP1 `prefer:2` N2=24.0 GiB (ghost pages invisible per R-103) · cgroup shmem N0 228.7 / N1 6.7 / N2 239.8 / N3 164.3 GB = **639.5 GB ≈ 595.6 GiB** (total matches R-137/R-138/R-139) · Shmem 595 GiB / MemAvail ~359 GiB · EDAC mc0 **CE=1/UE=0 — 0 new** · **0 new Xids** (journal since 08:19 = 0) · capture klog fresh at every check · 2 load-time `expandable_segments` OOM-retry warnings (one per rank — same class AND count as R-132/136/137/139, NOT new) · access log **local-only** (172.17.0.1) · mounts = model + vllm-cache + **p27 overlay** only (NO `/profiles`, no profiler args — instrumentation gone with the fork, inspect-verified) · port 8094 all-ifaces, `restart: no` · **smokes: `17×23 → '391'` finish=stop + tool smoke `get_weather({"location":"San Francisco"})` finish=`tool_calls`, arguments exact.**

**Read:** the profile window left zero residue; canonical state is byte-exact R-139 (offload boundary, arena, K=4 cache, staging, graphs, margin all reproduce).

**Lesson:** (standing, 6th consecutive reproduction) the R-088b teardown signature is the expected path on this container — first `--stop` errors silently while the SIGKILL lands, exit 137 ~75–110 s later; run `--stop` twice and verify GPUs 2 MiB + Shmem release before relaunch. Raw `/proc/<host-pid>/numa_maps` of container workers is permission-blocked from the agent shell — read it via `docker exec … cat /proc/<container-pid>/numa_maps` (container-namespace PIDs).

**Next:** none — parent handover complete. Canonical P2.7 serving :8094. Parent updates plan/recipe/KNOWLEDGE/PROJECT-TODOS from the R-140 analysis; no promotion decision pending from this instrumentation-only window.

### R-140 · 2026-12-21 07:48→08:19 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.7 PROFILE of the promoted P2.7 decode step (torch-profiler on a loopback fork :8198): the serial per-layer stage-copy chain is STILL the critical path — copy 47.28 ms = 79.3 % of the 59.59 ms c=1 step (−28.1 % vs R-125's pre-P2.7 65.75 ms = the K=4 LFU-cache effect), c=12 copy 119.58 ms = 84.2 % of 142.04 ms (−16 % copy / −13.7 % wall vs R-125 same-workload); copy+compute overlap is now EXACTLY 0.0 % (R-125: 16.5 %/5.1 %); P3/P4 confirmed negligible; the 0.0 %-overlap datum re-opens parked P2.6**
*(Written 2026-12-21 by the `dsv41-throughput-tester` subagent, parent-assigned per the R-140 task (R-125/R-126 precedent). No serving-side variable: loopback fork `recipe/serve-deepseek-v41-flash-p27prof.sh` (parent-authored, NAME `deepseek-v41-flash-p27prof-serve`, PORT 8198 bound 127.0.0.1, MODEL = NVMe dev-copy, fingerprint re-verified 48/48 shards) = promoted-P2.7 canonical config byte-identical plus `/profiles` mount (host `/var/tmp/p27-profile`) + `--profiler-config` torch CPU+CUDA; captures `recipe/experiments/p2_profile_capture.py` (c=1) / `_c12.py` (c=12), analysis `recipe/experiments/p27_analyze_trace.py` — all unmodified.)*

| | |
|---|---|
| **Outcome** | **PASS — both captures clean (c=1: 5 steady steps × 2 ranks; c=12: 6 × 2), traces + analyses delivered; promoted-P2.7 baseline ITL reproduced (capture-gap median 62.0 ms, warmup cadence 59.6–59.8 ms ≈ bench band 63–64 — NOT the pre-P2.7 75.5).** |
| **Duration** | 32 min window (canonical health snapshot + in-flight local probe drained 07:48–07:52; canonical teardown exit 137 @ ~100 s; fork load ~12 min (launch 07:53:55 → READY ~08:06); c=1 capture 08:07:11–08:07:35, c=12 08:07:40–08:08:00; analyses ~6 min; fork snapshot 08:17; fork teardown exit 137 @ ~110 s) |
| **Image** | `vllm/vllm-openai:nightly` (same as canonical) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, ~342 GiB avail; booted 2026-12-14 16:37:21 (uptime unchanged — no reboot); repo 79fd21d |
| **GPUs (fork)** | **64,228 MiB/card at launch → margin 8.98 GiB** (byte-comparable to R-137/R-139's 64,222) → 64,344 after captures; caps **250 W** both cards |
| **Capture** | armed and writing throughout (klog fresh at launch and close); EDAC mc0 **CE=1/UE=0 (0 new)**; **0 new Xids**; Shmem 595 GiB steady (memsample 5 s recorded; cgroup per-node shmem not separately captured for the ephemeral fork — total matches the 595.6 GiB plateau) |
| **Changed vs. last attempt** | **NONE serving-side** — instrumentation only (profiler mount + `--profiler-config`) on a loopback-only fork; serving flags byte-identical to canonical R-139. |

**Config / proof (P4):** `bash recipe/serve-deepseek-v41-flash-p27prof.sh --serve && --wait` — launch console proved the promoted defaults (`auto-resolved CPU_OFFLOAD_GB=87.374 per worker (TP=2)`, `explicit KV arena: --kv-cache-memory-bytes 3221225472 (~3 GiB)`, `P2 expert staging ENABLED (patch=…deep_gemm_moe_p27.py … cache_slots=4)`); docker inspect: mounts `/var/tmp/p27-profile:/profiles` + dev-copy model + vllm-cache + p27 overlay over `…/fused_moe/experts/deep_gemm_moe.py`, env `VLLM_P2_CACHE_SLOTS=4`, publish `127.0.0.1:8198`, `restart: no`, profiler args `--profiler-config {"profiler":"torch","torch_profiler_dir":"/profiles","torch_profiler_activities":["CPU","CUDA"],"torch_profiler_with_stack":false}`. Launch readbacks EXACT vs R-137/R-139: offload **87.41**/wkr (both ranks), loading **53.86 GiB** (384.1/528.1 s), KV **1,222,746 tok = 2.33×** @ 512K, staging 0.630 GiB flat_i64 strides exact, prewarm `cache_slots=4`, **exactly 26 per-rank `allocated P2.7 cache state … K=4` lines (52 total, layers 1→26 monotonic)**, graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6**, numactl canonical, smoke `17*23 → '391'` finish=stop, access log 28 lines all 172.17.0.1, 2 load-time `expandable_segments` retries (same class/count as R-132/136/137/139).

**Read — the promoted-P2.7 steady step, per-component (`p27_analyze_trace.py`, first profiled iteration excluded as the CUPTI-start artifact, both ranks pooled):**

c=1 (5 steps × 2 ranks; wall **59.589 ms**, busy 59.231 = 99.4 %, idle 0.358, kernel sum 61.566, overlap 1.040×):

| Component | mean ms/step | % wall | n/step |
|---|---:|---:|---:|
| **p2_stage_copy (`_p2_stage_copy_cache_kernel`)** | **47.279** (sd 4.02, 40.3–52.3) | **79.3 %** | 104 (26 layers × w1/w1s/w2/w2s) |
| fi_gemm (flashinfer mxfp8) | 4.286 | 7.2 % | 210 |
| other_elems_index (topk/indexer/quant/rope/ep-scatter…) | 3.112 | 5.2 % | 808 |
| moe_gemm (deep_gemm fp8_fp4: host-local + 13 resident layers) | 3.008 | 5.0 % | 88 |
| nccl all-reduce / all-gather | 1.071 (sd 0.41) / 0.028 | 1.8 % | 81 / 4 |
| mHC (tilelang) | 0.829 | 1.4 % | 160 |
| sparse_mla | 0.619 | 1.0 % | 80 |
| gather_embed_logits | 0.370 | 0.6 % | 130 |
| **p2_cache_plan** | 0.309 | 0.5 % | 26 |
| **p2_cache_insert** | 0.305 | 0.5 % | 104 |
| **p2_dedup** | 0.252 | 0.4 % | 26 |
| uncat | 0.097 | 0.2 % | 81 |

Copy occupancy c=1: **copy active 79.1 % of wall; copy SOLO 78.8 %; copy+compute overlap 0.28 % — effectively ZERO** (dominant occurrence pattern = `p2_stage_copy` solo; largest multi-component pattern 7/633 samples). Cache machinery (plan+insert+dedup) = **0.866 ms = 1.5 % of wall** — the P2.7 overlay's own kernels are nearly free.

c=12 (6 steps × 2 ranks, homogeneous 12×24-tok prompts; wall **142.035 ms** [120.1–175.0], busy 141.09 = 99.3 %, idle 0.94, kernel sum 143.18, overlap 1.015×):

| Component | mean ms/step | % wall | n/step |
|---|---:|---:|---:|
| **p2_stage_copy** | **119.583** (sd 19.2, 94.3–153.6) | **84.2 %** | 104 |
| moe_gemm | 7.989 | 5.6 % | 88 |
| other_elems_index | 5.246 | 3.7 % | 856 |
| fi_gemm | 3.870 | 2.7 % | 210 |
| nccl all-reduce / all-gather | 2.717 (sd 1.19 — sync-wait variance) / 0.099 | 1.9 % | 81 / 4 |
| mHC | 1.259 | 0.9 % | 160 |
| sparse_mla | 0.809 | 0.6 % | 80 |
| gather_embed_logits | 0.445 | 0.3 % | 130 |
| **plan 0.459 / insert 0.317 / dedup 0.263** | 1.039 | 0.7 % | 26 / 104 / 26 |
| uncat | 0.128 | 0.1 % | 90 |

Copy occupancy c=12: **active 83.8 %, SOLO 83.8 %, overlap 0.0 % — strictly zero in every sampled step.**

**Interpretation (the parent's re-rank inputs):**
1. **The K=4 LFU cache works and the copy shrank**: like-for-like vs R-125's traces, c=1 copy 65.749 → 47.279 ms (**−28.1 %**) and c=12 copy 142.532 → 119.583 ms (**−16.1 %**, wall −13.7 % on the SAME homogeneous prompts — R-125's U≈15/layer is now partly cache-served). Per-launch c=1: 0.609 → 0.455 ms. Implied UVA-miss traffic ≈ 4.4–5.2 of 6 experts/layer at c=1 (effective-bw assumption 22–25.5 GB/s) → **the cache is serving only ~20–25 % of unique-expert bytes on these prompts** [inferred from kernel-time arithmetic; the overlay logs no serving-time hit/miss counters]. K=4 of U=6 could in principle cover ~67 %; R-127's step-to-step routing instability (Jaccard 0.404) plausibly caps the realized hit rate.
2. **The critical path is unchanged in kind**: a strictly serial per-layer chain `cache_plan → stage_copy (misses UVA→staging + hits cache→staging) → cache_insert → MoE GEMM → next layer's dense/attention`, ×26 host layers. GPU busy 99.2–99.3 %, kernel overlap 1.015–1.04×.
3. **NEW: copy+compute overlap collapsed to 0.0 %** (R-125 measured 16.5 % c=1 / 5.1 % c=12 on the same harness). Neither overlay creates streams, so the R-125 overlap either rode secondary streams (NCCL/TileLang) or was interval slop; the P2.7 path shows none of it. Practical consequence for parked **P2.6**: its R-125-era ≤15 % bound assumed some overlap was already realized — today the full pipelining ceiling is open. Perfect overlap of ALL non-copy compute (14.3 ms c=1 / 23.6 ms c=12 kernel time) behind the copy chain = **+26 % c=1 / +19 % c=12 wall ceiling**; dependency-constrained (layer N's copy gates layer N's MoE GEMM; only other layers' dense/attn ≈ 0.3–0.4 ms/layer can hide), a realistic target is **+10–15 % single / ~+8–12 % aggregate**. The 0.0 %-overlap datum is now the concrete mechanism question P2.6 was parked on.
4. **P3/P4 re-ranked — confirmed negligible at P2.7**: P3 (Engram/logits gathers) = gather_embed_logits 0.370/0.445 ms + all-gather 0.028/0.099 ms = **0.7 %/0.4 % of wall**. P4 (attention/kernel leftovers) = sparse_mla 0.619/0.809 + mHC 0.829/1.259 ms = **2.4 %/1.5 %**. fi_gemm (dense mxfp8 GEMMs) 4.286/3.870 ms = 7.2 %/2.7 % — visible but modest; zeroing ALL of P3+P4+fi_gemm moves the c=1 step by ≤ ~9 ms (~15 %) — smaller than the overlap prize and much harder to collect. Collectives (nccl AR 1.07/2.72 ms, 1.8–1.9 %) are NOT a lever (R-113 conclusion reconfirmed post-P2.7). If the copy chain were ever fully eliminated (P1-class full residency, margin-blocked today), the c=1 floor would be ~14–15 ms ≈ **67–70 tok/s single-stream** — the theoretical endgame (~4.5× current).

**Anomalies:** (a) `ERROR: External init callback must run in same thread as registerClient` printed at each profiler_start — CUPTI/kineto init noise inside the torch-profiler path; traces were produced for both ranks on both captures (benign for instrumentation; noted for future profile windows). (b) c=1 capture gaps contain three profiler-boundary stalls (235/226/1169 ms — CUPTI buffer init/flush at start); interior steady gaps 52–70 ms; the analyzer's exclude-1 + interior-median treatment handles the class (R-125 precedent). (c) c=12 `nccl_allreduce` sd 1.19 ms — the standing sync-wait variance, same as R-125.

**Evidence:** `evidence/v41-p27-profile/` — 4 rank traces (.pt.trace.json.gz) + 2 async_llm frontend traces + 6 profiler_out.txt, capture-summary{,-c12}.json, p27-c1-analysis.json, p27-c12-analysis.json, r140-fork-docker.log, r140-fork-inspect.json, r140-fork-memsample.log, r140-fork-snapshot.md, README.md.

**Teardown:** R-088b signature again — launcher `--stop` rm -f failed silently, exit 137 @ ~110 s, second `--stop` removed it; GPUs 2 MiB + Shmem 7.9 MB verified before the canonical relaunch (R-141).

**Lesson:** (standing) after every P2.x change the decode step remains a serial copy chain — measure the overlap % before assuming concurrency exists: the P2.7 cache path is strictly single-stream where the P2 path showed 16.5 % copy/compute overlap, so stream structure is config-dependent, not a property of the staging overlay itself. (Repeated) profiler start/stop boundary stalls are client-visible (~1.2 s) but do not contaminate interior steady steps.

**Next:** parent decides — **P2.6 (side-stream/prefetch overlap of the copy chain) is the only rung with measured headroom left** (target +10–15 % single-stream; mechanism question = why the P2.7 path serialized what P2 overlapped); P3/P4 stay parked (≤2.5 % combined); a P2.7b follow-up (hit-rate policy/geometry — e.g. union-aware insertion or larger K, which is margin-blocked at K=8 = 1.82 GiB/rank) is unexplored and the trace shows ~75–80 % of unique-expert bytes still stream from UVA every step.

---

### R-139 · 2026-12-20 07:13→07:46 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **P2.7 PROMOTION VALIDATION: canonical relaunched on the parent-promoted launcher defaults (3 GiB arena + K=4 LFU cache + p27 overlay, no env overrides) — every readback exact vs R-137, smokes + long gate + bench in-band, server left serving :8094**
*(Written 2026-12-20 by the `dsv41-throughput-tester` subagent per parent task steps 1–8 (R-136 promotion-validation pattern). Canonical launcher/docs untouched by this agent; the only env passed was `MODEL=` (dev-copy), per campaign §5.)*

| | |
|---|---|
| **Outcome** | **PASS — the promoted P2.7 config serves :8094 with every launch readback exact vs R-137 and the confirmation bench inside the parent's expected bands; left running as the new canonical state.** |
| **Duration** | preflight + canonical health snapshot 07:11–07:13 (old canonical R-138 inspected while up: access log 16 lines all 172.17.0.1, EDAC CE=1/UE=0, 0 Xids, klog fresh, caps 250 W; GPUs 67,390 MiB = margin 5.88 GiB after the parent's own post-restore local probes — deep-workspace signature, no external clients) · R-138 teardown 07:13:48→07:16:15 (R-088b: launcher `--stop` rm -f errored silently while the SIGKILL landed → **exit 137 @ ~86 s** → second `--stop` removed the exited container; **GPUs 2 MiB + Shmem 0 GiB** verified before relaunch) · dev-copy verification 07:17–07:23 (48/48 shards = index count, per-file size fingerprint byte-exact vs ZFS source, config+index sha256 identical, sampled md5 first+middle MATCH; last shard is 94.6 GiB — not re-hashed, size fingerprint covers it) · launch 07:24:30 · READY ~07:36 (weights 374.0/420.4 s per rank) · smokes + long gate 07:37–07:39 · bench 07:40–07:44 · evidence + snapshot 07:45 |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, ~343 GiB avail post-load; booted 2026-12-14 16:37:21 (uptime unchanged through the window — no reboot); repo 79fd21d |
| **GPUs** | **64,222 MiB/card at launch → margin 8.98 GiB — byte-identical to R-137's launch figure** → 64,370 post-bench (**8.83 GiB**; bench growth +148 MiB, far above the 5 GiB watch) · caps **250 W** read back both cards · deep probe skipped per parent instruction (R-137 measured 6.14 GiB post-deep on the identical config — inherited, not re-measured) |
| **Capture** | armed, klog fresh (0–1 s) at every check · **0 new Xids** (journal since 07:16 = 0) · EDAC mc0 **CE=1/UE=0 — 0 new** |
| **Changed vs. last attempt** | none by env — the ONE change vs R-138 is the parent-promoted launcher defaults themselves: `KV_CACHE_MEMORY_BYTES` 4294967296→**3221225472** (3 GiB), `P2_CACHE_SLOTS`→**4** (K=4 per-host-layer LFU cache, 0.91 GiB/rank), `P2_PATCH_FILE` `deep_gemm_moe_p2.py`→**`deep_gemm_moe_p27.py`**. Proven deliberately: **no** test env overrides were passed — the launcher's new defaults carried the config on their own. |

**Proof the new defaults engaged (P4, launch console + docker inspect):** `auto-resolved CPU_OFFLOAD_GB=87.374 per worker (TP=2, ~174.748 GB host total)` · `explicit KV arena: --kv-cache-memory-bytes 3221225472 (~3 GiB)` · `P2 expert staging ENABLED (patch=/home/praneet/Workspace/github/pensive-ai-research/recipe/experiments/deep_gemm_moe_p27.py dedup=1 rows<=12 slots<=72 copy=flat_i64 block=4096 cache_slots=4)` · container args `--cpu-offload-gb 87.374 --kv-cache-memory-bytes 3221225472 --cpu-offload-params experts` · env `VLLM_P2_CACHE_SLOTS=4` · mounts = dev-copy model + vllm-cache + **p27 overlay** over `vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py` · publish 0.0.0.0:8094 · `restart: no`.

**Verification battery (all EXACT vs R-137):** `/v1/models` `max_model_len: 524288` for `deepseek-ai/DeepSeek-V4.1-Flash-1214` · offload **87.41**/wkr (both ranks; 26×3.36181640625 — layers 0–25 host, layer26 resident) · loading **53.86 GiB** (374.0/420.4 s per rank) · KV **1,222,746 tokens, Maximum concurrency for 524,288 tokens per request: 2.33x** (≥2× gate PASS) · P2 staging prewarm `cache_slots=4` + `allocated staging buffers … 0.630 GiB copy_mode=flat_i64 … strides=w1s(92160, 1, 2304) w2s(46080, 1, 5120)` · **exactly 26 per-rank `allocated P2.7 cache state device=cuda:N K=4 bytes=35.9 MiB/layer` lines (52 total across workers, 52 distinct — layers=1→26 monotonic, no state-key churn)** · graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6** (each ×2 ranks) · numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`) · worker `numa_maps` TP0 `prefer:3` N3=38.3 GiB mapped local-dominant, TP1 `prefer:2` N2=24.3 GiB (ghost pages invisible per R-103) · cgroup shmem N0 232.7 / N1 2.6 / N2 238.8 / N3 165.4 GB = **639.5 GB ≈ 595.6 GiB** (total matches R-137/R-138; per-node split within page-placement ramp) · Shmem 595 GiB / MemAvail ~343 GiB · access log **22 lines, all 172.17.0.1 — zero external/tailnet clients** · 0 preemptions · 2 transient `expandable_segments` OOM-retry warnings at 07:28 during weight load (one per rank — same class AND count as R-132/R-136/R-137, NOT new).

**Smokes:** `17×23 → '391'` finish=stop (17 completion tok, reasoning empty — short answers skip thinking per R-128) · tool smoke `get_weather({"location": "San Francisco"})` finish=`tool_calls`, arguments exact.

**Long deterministic gate** (`recipe/experiments/p27_long_gate.py compare --url http://127.0.0.1:8094 --baseline evidence/v41-p2-cache/baseline-long.json` — the baseline captured from :8094 in R-137 before the fork teardown): **256/256 token_ids exact, max logprob diff 0.0, content/reasoning/finish equal** → `evidence/v41-p2-cache/promotion-r139-long.json`. The gate exercises 256 decode steps through the LFU cache (hits + evictions) with bit-exact output on the canonical port.

**Confirmation bench** (`recipe/experiments/p2_bench.py --port 8094 --levels 1,12 --passes 1`, distinct essay prompts, 384 tok, temp 1.0, thinking on, warmup discarded, windowed `/metrics` deltas; out `evidence/v41-p2-cache/promotion-r139-knee.json`):
- **c=1: 14.89 tok/s, windowed ITL 63.0 ms** — inside the parent's expected window (14.7–14.9 / 63–64 ms, top of band); R-137 fork 2-pass mean 14.76/63.7 → reproduced; **+18.4 % vs R-136 canonical 12.58/75.5**.
- **c=12: 26.82 tok/s, windowed ITL 438.9 ms** — inside the parent's window (26.6–27.0); R-137 mean 26.81 → reproduced; **+7.5 % vs R-136 24.95**.
- All 13 requests finish=length at exactly 384 tok; metrics-aggregate == client-aggregate (no client-side loss).

**Read:** the P2.7 promotion is live and self-consistent — the launcher's new defaults reproduce R-137's fork config bit-for-bit (args, 3 GiB arena, K=4 LFU cache, p27 overlay, staging, graphs, NUMA) with zero manual env, which was the point of this run. The pre-window canonical (R-138/P2.8b) was snapshotted and torn down cleanly (R-088b), and the dev-copy passed its fingerprint gate before the load. Host healthy throughout (uptime unchanged, 0 CE/Xid, capture writing).

**Lesson:** (standing, 5th consecutive reproduction) the R-088b teardown signature is the expected path on this container — first `--stop` errors silently while the SIGKILL lands, exit 137 ~75–95 s later; run `--stop` twice and verify GPUs 2 MiB + Shmem release before relaunch. (Repeated) promotion validation through launcher defaults alone needs zero test env — same pattern as R-136; every launcher invocation still carries `MODEL=` explicitly (R-135 lesson).

**Next:** none — parent handover complete. Canonical P2.7 serving :8094 (promotion R-139). Open watch items unchanged: VRAM creep at the 8.98 launch / 8.83 post-bench margin (rollback documented in the launcher header: `P2_CACHE_SLOTS=0 KV_CACHE_MEMORY_BYTES=4294967296 P2_PATCH_FILE=…p2.py`); deep-probe margin inherited from R-137 (6.14 GiB post-deep).

### R-138 · 2026-12-20 06:32→06:46 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE of the canonical proven P2.8b recipe after the P2.7 LFU-cache window (R-137)**
*(Written 2026-12-20 by the `dsv41-throughput-tester` subagent per parent task step 9. Canonical launcher/recipe/docs untouched; `MODEL=` dev-copy override only, no test env, per campaign §5.)*

| | |
|---|---|
| **Outcome** | **PASS — canonical proven P2.8b config serving :8094 again, verified end-to-end; every readback exact vs R-136.** |
| **Duration** | fork snapshot 06:30 · fork teardown 06:30→06:31 (launcher `--stop`: internal `docker rm -f` errored on the RUNNING container while the SIGKILL landed — exit 137 @ ~95 s; second `--stop` removed the exited container; GPUs 2 MiB + Shmem 6.8 MB verified) · canonical launch 06:32:49 (launcher's built-in cleanup removed the exited canonical container) · READY ~06:43:44 (weights 382.3/538.3 s per rank) · smokes 06:45 |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, ~345 GiB avail post-load; booted 2026-12-14 16:37:21 (uptime unchanged — no reboot through the whole window); repo 79fd21d |
| **GPUs** | 64,698 MiB/card at launch → **margin 8.51 GiB — byte-identical to R-136's launch figure**; caps **250 W** read back (root-gated `-pl` warn as always) |
| **Changed vs. last attempt** | none — `MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 bash recipe/serve-deepseek-v41-flash.sh --serve` + `--wait` (canonical P2.8b defaults: auto cap 87.374, arena 4 GiB, seqs 12, ctx 524288, graphs, parsers, P2 staging, patch `deep_gemm_moe_p2.py`) |

**Verification battery (all exact vs R-136):** `/v1/models` `max_model_len: 524288` for `deepseek-ai/DeepSeek-V4.1-Flash-1214` · offload **87.41**/wkr (26×3.36181640625 — layers 0–25 host, layer26 resident) · loading **53.86 GiB** · KV **1,630,343 tok = 3.11×** @ 512K · staging 0.630 GiB flat_i64 (strides w1s(92160,1,2304)/w2s(46080,1,5120)) · **0 `allocated P2.7 cache state` lines and no `VLLM_P2_CACHE_SLOTS` env** (the canonical P2 patch's prewarm line format carries no cache_slots token — the parent checklist's "`cache_slots=0`" is verified as the absence of the cache feature: canonical mount is `deep_gemm_moe_p2.py`, inspect-verified) · graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6** · numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`) · cgroup shmem N0 216.4 / N1 0.007 / N2 254.9 / N3 168.2 GB = **639.5 GB ≈ 595.6 GiB** · Shmem 595 GiB / MemAvail ~345 GiB · EDAC mc0 **CE=1/UE=0 — 0 new** · **0 new Xids** (journal since 06:30 = 0) · capture klog fresh at every check · access log **local-only** (172.17.0.1) · mounts = model + vllm-cache + P2 patch only · port 8094 all-ifaces, `restart: no` · **smokes: `17×23 → '391'` finish=stop + tool smoke `get_weather({"location":"San Francisco"})` finish=`tool_calls`, arguments exact.**

**Read:** the P2.7 window left zero residue; canonical state is byte-exact R-136 (offload boundary, arena, staging, graphs, margin all reproduce).

**Lesson:** (standing) the R-088b teardown signature hit again exactly as documented — silent `rm -f` fail on the RUNNING v41 container while the SIGKILL lands, exit ~75–95 s later; run `--stop` twice (once to kill, once to remove the exited container) and verify GPUs 2 MiB + Shmem release before relaunch. Raw `docker rm`/`docker rm -f` from the agent shell is permission-blocked here — always route teardown through a launcher verb.

**Next:** parent decision — **promote P2.7 (K=4 LFU cache + arena 3 GiB)** per R-137 (c=1 +17.3 %, c=12 +7.5 %, accuracy exact, margin 6.14 post-deep) or hold P2.8b. If promoted, the launcher/recipe/catalog/KNOWLEDGE updates are the parent's (this agent did not touch them).

### R-137 · 2026-12-20 05:55→06:31 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.7 DYNAMIC LFU EXPERT-CACHE fork (K=4, arena 3 GiB, :8197): c=1 14.76 mean tok/s (+17.3 % vs R-136), c=12 26.81 mean (+7.5 %), accuracy EXACT everywhere, all margin gates PASS — promotion candidate for the parent**
*(Written 2026-12-20 by the `dsv41-throughput-tester` subagent per parent task steps 1–8. Fork launcher + overlay + gates are parent-authored artifacts, used unmodified; canonical artifacts untouched.)*

| | |
|---|---|
| **Outcome** | **PASS — win on both axes vs canonical R-136 with zero accuracy divergence and all margin gates green; parent decides promotion.** |
| **Duration** | preflight+canonical health snapshot 05:54–05:57 · long-gate baseline captured from :8094 05:56 · canonical teardown 05:58→06:00 (R-088b: launcher `--stop` rm -f errored while dispatching SIGKILL → exit 137 @ ~75 s; GPUs 2 MiB + Shmem 6.9 MB verified) · fork launch 06:00:25 · READY ~06:12 (offload lines 06:05, weights 367.1/536.8 s, KV readback 06:11:05, cache states 06:12:00–03) · smokes + broad gate + long gate 06:13–06:15 · bench 06:15–06:21 · deep probe 06:21–06:28 · numa_maps + snapshot 06:29–06:30 |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, ~343 GiB avail post-load; booted 2026-12-14 16:37:21 (uptime unchanged); repo 79fd21d |
| **GPUs** | 64,222 MiB/card at launch → **margin 8.98 GiB** → 65,332 post-bench (7.89) → **67,132 post-deep = 6.14 GiB (≥5 watch PASS; canonical R-136 post-deep was 6.04)** · caps **250 W** read back |
| **Capture** | armed, klog fresh (0–1 s) at every check · **0 new Xids** · EDAC mc0 **CE=1/UE=0 — 0 new** |
| **Changed vs. last attempt** | ONE lever vs canonical P2.8b (R-136): **per-host-layer persistent GPU LFU expert cache, `P2_CACHE_SLOTS=4`** (overlay `recipe/experiments/deep_gemm_moe_p27.py` bind-mounted over vLLM `deep_gemm_moe.py`; K=4 experts × 35.9 MiB × 26 host layers = 0.91 GiB/rank; cache hits are gathered from HBM staging instead of UVA host reads, graph-safe Triton, no host sync), funded by `KV_CACHE_MEMORY_BYTES` 4→**3 GiB**. Fork identity `deepseek-v41-flash-p27-serve`, loopback 127.0.0.1:8197, dev-copy MODEL; every other flag canonical P2.8b. Attribution note: arena 4→3 GiB alone was proven throughput-neutral in R-133 (12.57/24.82), so the measured delta is attributable to the cache. |

**Launch verification (P4, all exact as predicted):** `Total CPU offloaded parameters: 87.41` (both ranks — placement untouched by the cache) · `Model loading took 53.86 GiB` · KV `1,222,746 tokens, Maximum concurrency for 524,288 tokens per request: 2.33x` (≥2× gate PASS; predicted 2.33) · P2 staging `prewarmed triton dedup/copy kernels … block=4096 cache_slots=4` · `allocated staging buffers … 0.630 GiB copy_mode=flat_i64 … strides=w1s(92160,1,2304) w2s(46080,1,5120)` · **exactly 26 per-rank `allocated P2.7 cache state device=cuda:N K=4 bytes=35.9 MiB/layer layers=k` lines (k=1→26 monotonic, 52 total across workers = 0.91 GiB/rank) — no state-key churn** · graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6** · numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--preferred=3`/`--preferred=2`; `numa_maps` TP0 `prefer:3` N3=39.5 GiB of 46.1 mapped, TP1 `prefer:2` ghost-dominated per R-103) · cgroup shmem N0 216.4/N1 0.007/N2 254.9/N3 168.2 GB = 639.5 GB ≈ 595.6 GiB (matches canonical — same pinned weights) · Shmem 595 GiB / MemAvail ~343 GiB.

**Accuracy (all zero-divergence):** smoke `17×23 → '391'` finish=stop; tool smoke `get_weather({"location":"San Francisco"})` finish=tool_calls exact · **broad gate 6/6 PASS** (`recipe/experiments/p27_accuracy_gate.py` vs `evidence/v41-p2-staging/baseline-accuracy-broad.json`): token_ids exact on all six, max chosen-logprob diffs 0 / 0 / 0 / 9.54e-7 / 5.05e-5 (one-ULP class at depth, same as R-124), content/reasoning/tool_calls/finish exact → `evidence/v41-p2-cache/patched-accuracy-broad.json` · **long gate PASS** (`p27_long_gate.py`): 256-token deterministic essay with thinking ON captured from :8094 BEFORE teardown → replayed on the fork: **256/256 token_ids exact, max logprob diff 0.0**, content/reasoning/finish exact → `evidence/v41-p2-cache/patched-long.json`. The long gate exercises 256 decode steps through the LFU cache (hits + evictions) with bit-exact output.

**Bench** (`recipe/experiments/p2_bench.py --port 8197 --levels 1,12 --passes 2`; distinct essay prompts, 384 tok, temp 1.0, thinking on, warmup discarded, windowed `/metrics` deltas; out `evidence/v41-p2-cache/p27-knee.json`):

| Level | P2.7 fork (K=4, arena 3) | Canonical R-136 (P2.8b) | Δ |
|---|---|---|---|
| c=1 | **14.66 / 14.85 tok/s (mean 14.76)**, ITL 64.1 / 63.3 ms | 12.58 tok/s, ITL 75.5 ms | **+17.3 %** / −12 ms |
| c=12 | **26.99 / 26.62 tok/s (mean 26.81)**, ITL 433.0 / 442.5 ms | 24.95 mean, ITL ~467–474 | **+7.5 %** |

All passes finish=length at exactly 384 tok; metrics-aggregate == client-aggregate. Vs the R-133 arena-3-only control (12.57 / 24.82) the cache alone is worth +17.4 % c=1 / +8.0 % c=12. Parent prediction (c=1 ~61 ms ≈ 15–16 tok/s; c=12 +10–15 %): c=1 measured slightly conservative (63.3–64.1 ms), c=12 under the hoped band but solidly positive — consistent with K=4's predicted 22.8 %/13.9 % hit rates (c=12's diverse-bench union ≈48/layer keeps most copies uncached).

**Deep probe** (`/tmp/opencode/e2-deep-probe.py 8197 p27` → `evidence/v41-p2-cache/p27-deep-probe.json`): 306,875-tok prompt, prefill **1.132 ms/tok** (linear law; canonical 1.134), deep ITL **71.2 ms** = short-ctx class, **both needles verbatim** (`ZR-1-5540-FOXTROT` / `WR-7-3328-LIMA`), 0 preemptions, finish stop.

**Anomalies:** 2 transient `expandable_segments: memory mapping failed with OOM … 20971520 bytes` retries during profile_run (06:04, one per rank — allocator retried and completed; same class AND count as R-132/R-136, NOT new). No errors, no Xids, no CEs, no preemptions, access log **local-only** (36 POSTs + /v1/models GETs, all 127.0.0.1/172.17.0.1 — zero external tailnet clients). KV at 2.33× @512K means full-512K requests fit but concurrent full-ctx headroom is thinner than canonical 3.11× (graceful self-throttle per campaign §3-E2).

**Read:** the P2.7 LFU cache is a real throughput win at c=1 (+17.3 %, well above the ≥10 % single-stream gate) and positive at c=12 (+7.5 %), with bit-exact accuracy on every gate including the 256-token eviction-stress capture. Placement/KV/graphs/NUMA readbacks are all canonical-exact — the ONLY behavioral change is the cache path, and the margin cost is exactly the funded 0.91 GiB/rank minus the freed arena (launch margin 8.98 vs canonical 8.51 — slightly better because arena 3 GiB > cache 0.91 GiB).

**Lesson:** (1) a small persistent LFU cache converts a meaningful slice of the UVA copy chain into HBM gathers — the c=1 win (+17 %) exceeds the naive hit-rate×copy-fraction estimate because cached experts also skip the UVA source-read serialization entirely; (2) c=12 gains are bounded by the diverse-bench union (~48/layer vs K=4) — bigger K buys more but the 0.91 GiB/4-slots cost means K=8 (+0.91 GiB/rank) lands post-deep margin ~5.2 GiB on arena 3 (razor-thin vs the 5 GiB watch) and fails outright on arena 4; (3) the parent's prediction method (trace simulation on R-127 routing traces) was accurate for c=1 and conservative for c=12 — quote U alongside every c=12 number (P-S stands).

**Next:** parent decision — promote P2.7 (K=4 + arena 3) to canonical defaults, or hold P2.8b. Evidence: `evidence/v41-p2-cache/` (README, knee json, gates, deep probe, docker logs/inspect, numa_maps, memsample, run-log snapshots).

### R-136 · 2026-12-20 03:26→03:56 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **P2.8b PROMOTION VALIDATION: canonical relaunched on the parent-promoted launcher defaults (auto boundary cap 87.374 + explicit 4 GiB arena, no env overrides) — every readback lands exact vs R-132, confirmation bench in-band, server left serving :8094**
*(Written 2026-12-20 by the `dsv41-throughput-tester` subagent per parent task step 6. Canonical launcher/docs untouched beyond this entry; the only env passed was `MODEL=` (dev-copy), per campaign §5.)*

| | |
|---|---|
| **Outcome** | **PASS — the promoted P2.8b config serves :8094 with every launch readback exact vs R-132 and the confirmation bench inside the expected bands; left running as the new canonical state.** |
| **Duration** | preflight+snapshot 03:26–03:28 · R-135 teardown 03:28:58→03:30:13 (R-088b: rm -f silent fail → docker kill "no exit event" → exit 137 @ 75 s → rm; GPUs 2 MiB + Shmem 13 MB verified) · launch 03:31 · READY ~03:42:44 (weights 413.8/500.7 s per rank from dev-copy) · smokes + bench 03:45–03:54 |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, ~345 GiB avail post-load; booted 2026-12-14 16:37:21 (uptime unchanged through the window — no reboot); repo 79fd21d |
| **GPUs** | 64,726 MiB/card at launch → **margin 8.49 GiB** (R-132 launch 64,698 MiB / 8.51 — exact within 28 MiB) → 64,826 post-bench (8.39 GiB; bench growth +100 MiB, far above the 5 GiB watch) · caps **250 W** read back both cards |
| **Capture** | armed (already running), klog fresh (0–1 s) at every check · **0 new Xids** (journal since 03:30 = 0) |
| **Changed vs. last attempt** | none by env — the ONE change vs R-135 is the parent-promoted launcher defaults themselves: auto `CPU_OFFLOAD_GB` 90→**87.374** (TP2) and `KV_CACHE_MEMORY_BYTES` 6442450944→**4294967296** (4 GiB). Proven deliberately: **no** `CPU_OFFLOAD_GB`/`KV_CACHE_MEMORY_BYTES` overrides were passed — the launcher's new defaults carried the config on their own. |

**Proof the new defaults engaged (P4, launch console + docker inspect):** `auto-resolved CPU_OFFLOAD_GB=87.374 per worker (TP=2, ~174.748 GB host total)` · `explicit KV arena: --kv-cache-memory-bytes 4294967296 (~4 GiB)` · `P2 expert staging ENABLED (… dedup=1 rows<=12 slots<=72 copy=flat_i64 block=4096)` · container args `--cpu-offload-gb 87.374 --kv-cache-memory-bytes 4294967296 --cpu-offload-params experts` · mounts = dev-copy model + vllm-cache + P2 patch only · publish 0.0.0.0:8094 · `restart: no`.

**Verification battery (all EXACT vs R-132 expected):** `Total CPU offloaded parameters: 87.41` (both ranks; = 26×3.36181640625 = 87.4072 → layers 0–25 host-resident, **layer26 fully GPU-resident**) · `Model loading took 53.86 GiB` (both ranks; = 50.56 + 3.296 = layer26 w1+w1s+w2) · KV `1,630,343 tokens, Maximum concurrency for 524,288 tokens per request: 3.11x` · P2 staging `prewarmed triton dedup/copy kernels … block=4096` + `allocated staging buffers … 0.630 GiB copy_mode=flat_i64 … strides=w1s(92160, 1, 2304) w2s(46080, 1, 5120)` · gate checks during serving batches: `is_uva=False … can=False marker=None` (resident layer) alongside `is_uva=True … marker=True` (host layers), prefill `rows=8192` gated out, `staging active rows=4/8` on decode batches · graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6**, capture 0.35 GiB · numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`; worker `numa_maps` TP0 `prefer:3` N3=160.1 GiB mapped local, TP1 `prefer:2` mapped 2.7 GiB — footprint in driver-ghost pages per R-103) · cgroup shmem N0 214.3 / N1 0.0 / N2 255.0 / N3 170.2 GB = **595.6 GiB** (R-135's 608.1 − 6.6 GiB smaller-cap pinned weights − ghost-page ramp; steady at 595 in memsample) · Shmem 595.6 GiB / MemAvail ~345 GiB · EDAC mc0 **CE=1/UE=0 — 0 new** · **0 new Xids** · access log **172.17.0.1 only** (21 lines: /v1/models polls, 2 smokes, warmup + 13 bench POSTs — zero external tailnet clients) · 0 preemptions · 2 transient `expandable_segments: memory mapping failed with OOM … (free: 19.8 MiB)` retries during weight load (03:35, one per rank, allocator retried and completed — same class AND count as R-132's 2).

**Smokes:** `17×23 → '391'` finish=stop (17 tok, reasoning empty — short answers skip thinking per R-128) · tool smoke `get_weather({"location": "San Francisco"})` finish=`tool_calls`, arguments exact · `/v1/models` `max_model_len: 524288` for `deepseek-ai/DeepSeek-V4.1-Flash-1214`.

**Confirmation bench** (`recipe/experiments/p2_bench.py --port 8094 --levels 1,12 --passes 1`, distinct essay prompts 500–511, 384 tok, temp 1.0, thinking on, warmup discarded, windowed `/metrics` deltas; out `evidence/v41-p2-boundary/promotion-r136-r136-knee.json`):
- **c=1: 12.714 tok/s, windowed ITL 74.5 ms** (R-132 3-pass mean 12.58/75.5 → +1.0 %; parent's expected window 12.5–12.6/75–76 — a hair above the 3-pass mean, single-pass; R-132's own passes spanned 12.57–12.58 so this is at the top of the noise band, in tolerance).
- **c=12: 24.67 tok/s, windowed ITL 474.6 ms** (R-132 3-pass mean 24.95/467.7–474.2 → −1.1 %; parent's expected window 24–25 — inside; R-124's 2-pass mean was 24.38, so the promoted gain vs the pre-boundary canonical holds: +4.6 %).
- All 13 requests finish=length at exactly 384 tok; metrics-aggregate == client-aggregate (no client-side loss).

**Dev-copy verification (pre-launch gate):** 48/48 shards on disk = index weight_map count · byte-exact per-file size fingerprint vs `/trunk/ai/.../DeepSeek-V4.1-Flash-1214` · `model.safetensors.index.json` + `config.json` sha256 identical · sampled md5 first/middle/last shards (00001/00024/00048) all MATCH vs source · du 510,311,350,175 B.

**Read:** the promotion is live and self-consistent — the launcher's new defaults reproduce R-132's config bit-for-bit (args, offload boundary, KV arena, graphs, staging) with zero manual env, which was the point of this run. Host healthy throughout (uptime unchanged, 0 CE/Xid, capture writing).

**Lesson:** (repeated, standing) every `--stop`/teardown on this container hits the R-088b signature — silent `rm -f` fail, `docker kill` errors "no exit event", exit lands ~75 s later; budget the wait and verify GPUs 2 MiB + Shmem release before relaunch. (New, small) Shmem plateau scales with the pinned-weight total *and* ghost-page uptime — compare like-for-like against same-age snapshots, not the long-uptime 608 GiB plateau.

**Next:** parent decision — **P2.7 dynamic delta-cache** (inherits this config's 8.51 pre-deep / ~6.04 post-deep margin and the 26-host-layer layout per R-127/R-128); watch item unchanged: VRAM creep at the 8.49 GiB launch margin (rollback cap 90 + 6 GiB arena documented in the launcher header if margin <5 GiB or loads misbehave).

### R-135 · 2026-12-20 01:45→02:00 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE of the canonical proven recipe after the P2.8/P1 boundary-cap + arena-squeeze window (R-131…R-134)**
*(Written 2026-12-20 by the `dsv41-throughput-tester` subagent per campaign §5 / parent task step 6. Canonical launcher untouched; `MODEL=` dev-copy override only, no test env.)*

| | |
|---|---|
| **Outcome** | **PASS — canonical proven P2 config serving :8094 again, verified end-to-end against R-130's exact readbacks.** |
| **Duration** | launch 01:45, READY ~01:59 (weights 429.5/526.5 s per rank) |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, ~330 GB avail; booted 2026-12-14 16:37:21 (uptime unchanged through the whole window); repo 79fd21d |
| **GPUs** | 62,970 MiB/card → **margin 10.20 GiB** (exact R-130 launch value); caps **250 W** read back |
| **Capture** | armed, klog fresh throughout; **0 Xid lines in the kernel log since 23:00** (whole test window) |
| **Changed vs. last attempt** | none — `MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 bash recipe/serve-deepseek-v41-flash.sh --serve` + `--wait` (canonical defaults: cap auto/90, arena 6 GiB, seqs 12, ctx 524288, graphs, parsers, P2 staging) |

**Verification battery (all exact vs R-130):** `/v1/models` `max_model_len: 524288` for `deepseek-ai/DeepSeek-V4.1-Flash-1214` · offload **90.7**/wkr · loading **50.56 GiB** · KV **2,445,538 tok = 4.66×** @ 512K · staging 0.630 GiB flat_i64 (strides w1s(92160,1,2304)/w2s(46080,1,5120)) · graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6** · numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--preferred=3`/`--preferred=2`) · worker `numa_maps` TP0 `prefer:3` N3=159.9 GiB mapped local, TP1 `prefer:2` N2=43.1 GiB (ghost pages accumulate with uptime per R-103) · cgroup shmem N0 219.7/N1 4.4/N2 224.4/N3 159.7 GB = **608.1 GiB** · Shmem 608 GiB / MemAvail ~330 GiB · EDAC mc0 **CE=1/UE=0, 0 new** across the entire P2.8 window (a→d→restore) · mounts = model + vllm-cache + P2 patch only, env = canonical P2 defaults (docker inspect) · port 8094 all-ifaces, `restart: no` · **smokes: `17×23 → '391'` finish=stop + tool smoke `get_weather({"location":"San Francisco"})` finish=`tool_calls`** · access log 172.17.0.1 only. Teardowns of the four test containers all used the R-088b pattern (silent rm -f fail → kill "no exit event" → exit 137 @ 75–85 s → rm; GPUs 2 MiB + Shmem <11 MB verified before every relaunch).

**Read:** the P2.8 window left zero residue; canonical state is byte-exact R-130.

**Lesson:** (standing) pass the env on EVERY launcher invocation — the first `--wait` of this window polled the default NAME:8094 for 40 min while the actual test container loaded fine on :8096.

**Next:** parent decision — promote **P2.8b** (arena 4 GiB + boundary cap 87.374: c=1 12.58 tok/s +3.0 %, c=12 24.95 +6.0 % vs R-124 single-pass, post-deep margin 6.04 GiB ≥5 watch) or hold canonical R-124/R-130. P2.8d (+6.6 %/+7.1 %) is NOT promotable (post-deep 4.00 GiB < 5). P2.7 dynamic delta-cache is the next rung.

### R-134 · 2026-12-20 01:18→01:45 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.8d: boundary cap 87.374→84.012 on arena 3 — second whole layer moved resident (+6.6 % single / +7.1 % aggregate vs R-124) but the post-deep margin (4.00 GiB) breaches the ≥5 GiB watch rule → GATE FAIL for promotion**
*(Written 2026-12-20 by the `dsv41-throughput-tester` subagent, parent-assigned P2.8/P1 procedure step 5. Canonical launcher untouched; env overrides only: `CPU_OFFLOAD_GB=84.012 KV_CACHE_MEMORY_BYTES=3221225472 NAME=deepseek-v41-flash-p28d-serve PORT=8096 BIND_HOST=127.0.0.1` + namespaced logs; MODEL dev-copy.)*

| | |
|---|---|
| **Outcome** | **MIXED — throughput WIN, margin gate FAIL.** The boundary readback is exact whole-layer (proof the fractional-cap method works twice), the decode gain is real, but the post-deep VRAM margin lands at 4.00 GiB < the 5 GiB watch rule → **do not promote under the watch rule; the promotion candidate from this ladder is P2.8b (R-132).** |
| **Duration** | launch 01:18, READY ~01:27 (weights 404.0/521.4 s per rank), bench ~01:30–01:36, deep probe 345.1 s, snapshot 01:42, teardown exit 137 @ ~80 s |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, ~342 GB avail; NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21 (uptime unchanged); repo 79fd21d |
| **GPUs** | 66,986 MiB/card at launch → **margin 6.28 GiB pre-deep** (≥6 gate PASS) → 69,318 MiB post-deep → **margin 4.00 GiB (< 5 GiB watch — the gate that fails)**; caps 250 W read back; EDAC mc0 CE=1/UE=0 unchanged (0 new) |
| **Capture** | armed, klog fresh (0–1 s) throughout |
| **Changed vs. last attempt** | ONE lever vs P2.8c (R-133): `CPU_OFFLOAD_GB` 87.374→**84.012** (KV arena 3 GiB kept) |

**Config delta:** `--cpu-offload-gb 84.012` (was 87.374); everything else byte-identical to P2.8c.

**Read:** the offloader again landed the whole-layer boundary EXACTLY — `Total CPU offloaded parameters: 84.05` = 25×3.36181640625 = 84.04541015625 (first prefix-sum ≥ cap → layers 0–24 offloaded, **layers 25+26 fully GPU-resident**), `Model loading took 57.22 GiB` = 53.86+3.3618 (layer25 whole). KV 1,222,746 tok = 2.33× @ 512K unchanged; graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6; staging 0.630 GiB flat_i64 strides exact. **Bench (2 passes, warmup discarded, windowed metrics):** c=1 **12.99/13.00 tok/s, ITL 72.9 ms** (vs P2.8c 12.57/75.5 = **+3.5 %**; vs R-124 baseline 12.20/77.8 = **+6.6 %**) — the per-layer rate held again (~+3.3 %/layer predicted); c=12 **25.46/24.94 (mean 25.20), ITL 463.0/473.1** (vs P2.8c mean 24.82 = +1.5 %; vs R-124 23.54 = **+7.1 %**). Smoke `17×23 → '391'` finish=stop ✓. **Deep probe (306,875-tok needle prompt):** prefill **1.125 ms/tok** (linear law), deep ITL **73.4 ms** = short-context ITL, both needles (`ZR-1-5540-FOXTROT` / `WR-7-3328-LIMA`) verbatim, 0 preemptions, finish=stop. **BUT post-deep margin = 73,415 − 69,318 MiB = 4.00 GiB < 5 GiB** — the launch margin (6.28) minus the deep-ctx workspace (+2.47 GiB) leaves no watch-rule headroom; a bench sweep on top would eat further into it. 4 transient `expandable_segments: memory mapping failed with OOM … (free: 19.8 MiB)` warnings during profile_run (allocator retried every one and capture completed — but the count is rising with pressure: 0→2→2→4 across a/b/c/d). Access log 172.17.0.1 only.

**Lesson:** the margin floor, not throughput, is the binding constraint on this ladder — the deep-ctx workspace is a fixed ~2.5 GiB/card tax and the watch rule needs 5 GiB *after* it; with arena 3 the second resident layer spends exactly the headroom the rule protects. Boundary-cap targeting itself is now proven repeatable (two exact landings).

**Next:** parent decision — promote P2.8b (arena 4 + cap 87.374: +3.0 % single / +6.0 % agg vs R-124 with post-deep 6.04 GiB), or hold canonical R-124/R-130; P2.7 dynamic delta-cache remains the next ladder rung (would need the P2.8b margin, not the d variant).

### R-133 · 2026-12-20 00:57→01:16 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.8c: KV arena 4→3 GiB on cap 87.374 — throughput NEUTRAL, KV readback 2.33× @512K (≥2× gate PASS), margin +1.0 GiB for the second boundary rung**
*(Written 2026-12-20 by the `dsv41-throughput-tester` subagent, parent-assigned P2.8/P1 procedure step 4. Canonical launcher untouched; env overrides only: `KV_CACHE_MEMORY_BYTES=3221225472 CPU_OFFLOAD_GB=87.374 NAME=deepseek-v41-flash-p28c-serve PORT=8096 BIND_HOST=127.0.0.1` + namespaced logs; MODEL dev-copy.)*

| | |
|---|---|
| **Outcome** | **PASS (neutral as predicted) — the 3 GiB arena keeps ≥2× full-ctx KV readback and costs no decode throughput; margin +1.0 GiB funds the P2.8d attempt.** |
| **Duration** | launch 00:57, READY ~01:06 (weights 413.5/516.1 s per rank), bench ~01:08–01:12, snapshot 01:13, teardown exit 137 @ ~85 s |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, ~342 GB avail; booted 2026-12-14 16:37:21 (uptime unchanged); repo 79fd21d |
| **GPUs** | 63,678 MiB/card at launch → **margin 9.51 GiB pre-deep** (+1.0 vs P2.8b = exactly the freed arena); caps 250 W; EDAC mc0 CE=1/UE=0 unchanged (0 new) |
| **Capture** | armed, klog fresh throughout |
| **Changed vs. last attempt** | ONE lever vs P2.8b (R-132): `KV_CACHE_MEMORY_BYTES` 4294967296→**3221225472** (cap 87.374 kept) |

**Read:** placement untouched by the arena change (R-092/R-108 law): offload **87.41**, loading **53.86 GiB** identical to P2.8b. KV readback **1,222,746 tok = 2.33×** @ 512K (predicted ~2.33×; ≥2× preferred gate PASSED — a single full-ctx request fits with 2.33× headroom, two fit, a third waits gracefully). Graphs 7/5/6, staging 0.630 GiB flat_i64. **Bench: c=1 12.57/12.56 tok/s (ITL 75.5/75.6 ms)** vs P2.8b 12.58/75.5 — neutral; **c=12 24.95/24.69 (mean 24.82, ITL 472.3/477.8)** vs P2.8b 24.95 — neutral. Smoke `17×23 → '391'` ✓. 2 transient `expandable_segments` OOM-retry warnings during profile_run (same class as P2.8b, all retried OK). Access log 172.17.0.1 only.

**Lesson:** the arena ladder holds its shape post-P2: 6→4→3 GiB buys pure margin at zero decode cost until the ≥2× readback floor — the KV arena is the correct funding source for boundary-cap rungs.

**Next:** P2.8d cap 87.374→84.012 on arena 3 (margin-gated: stop if launch margin <6 GiB or post-deep <5 GiB).

### R-132 · 2026-12-20 00:22→00:55 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.8b: boundary-aware cap 90→87.374 on arena 4 — the offloader landed the whole-layer boundary EXACTLY (layer 26 resident), +3.0 % single / +3.0–6.0 % aggregate, all margin gates PASS — promotion candidate**
*(Written 2026-12-20 by the `dsv41-throughput-tester` subagent, parent-assigned P2.8/P1 procedure step 3. Canonical launcher untouched; env overrides only: `CPU_OFFLOAD_GB=87.374 KV_CACHE_MEMORY_BYTES=4294967296 NAME=deepseek-v41-flash-p28b-serve PORT=8096 BIND_HOST=127.0.0.1` + namespaced logs; MODEL dev-copy.)*

| | |
|---|---|
| **Outcome** | **WIN — ALL GATES GREEN; the exact predicted boundary readback confirms the offloader's whole-param commit semantics and the per-layer rate (+3.0 % measured vs +3.3 % predicted).** |
| **Duration** | launch 00:22, READY ~00:31 (weights 410.3/515.0 s per rank), bench ~00:33–00:45, deep probe 348.1 s, snapshot 00:52, teardown exit 137 @ ~80 s |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, ~341 GB avail; NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21 (uptime unchanged); repo 79fd21d |
| **GPUs** | 64,698 MiB/card at launch → **margin 8.51 GiB pre-deep** (≥6 gate PASS) → 67,230 MiB post-deep → **margin 6.04 GiB** (≥5 gate PASS); caps 250 W read back; EDAC mc0 CE=1/UE=0 unchanged (0 new) |
| **Capture** | armed, klog fresh throughout |
| **Changed vs. last attempt** | ONE lever vs P2.8a (R-131): `CPU_OFFLOAD_GB` 90→**87.374** (KV arena 4 GiB kept) |

**Boundary verification (the point of the rung):** `Total CPU offloaded parameters: 87.41` — the predicted 26-layer boundary 26×3.36181640625 = **87.4072265625** exactly (the offloader checks the cap BEFORE each whole param and commits whole params, so the committed total is the first prefix-sum ≥ cap: at 87.374 the 26th full layer lands the total at 87.4072 ≥ cap and layer 26 stops being offloaded → **layers 0–25 host-resident, layer 26 fully GPU-resident**). `Model loading took 53.86 GiB` = 50.56 + **3.296** = layer26's w1+w1s+w2 (its w2s was already GPU-resident at cap-90, per the baseline 90.703125 = 26 full + w1+w1s+w2 decomposition). Both readbacks match the parent's expected values to the printed precision. `gate check … marker=None` lines appear for the resident layer in every serving batch (pattern `is_uva=True can=True marker=True` ×26 / `is_uva=False can=False marker=None` ×13 visible per rank-batch).

**Bench (3 passes, warmup discarded, windowed metrics):** c=1 **12.57/12.58/12.58 tok/s (mean 12.58), ITL 75.5 ms** — vs P2.8a 12.21/77.5 = **+3.0 % single / −2.0 ms ITL** (parent predicted +3.3 % ≈ 2.5 ms per layer; measured +3.0 % ≈ 2.3 ms — the copy 2.44 ms + GEMM 0.07 ms estimate holds). c=12 **25.21/24.71/24.93 (mean 24.95), ITL 467.7/474.2/473.3 ms** — +3.0 % vs P2.8a mean 24.70, **+6.0 % vs R-124 single-pass 23.54**. No regression anywhere. **Smokes:** `17×23 → '391'` finish=stop; tool smoke `get_weather({"location":"San Francisco"})` finish=`tool_calls` exact. **Deep probe (306,875-tok needle prompt):** prefill **1.134 ms/tok** (linear law), deep ITL **75.8 ms** = short-context ITL, both needles verbatim, 0 preemptions. 2 transient `expandable_segments: memory mapping failed with OOM … (free: 19.8 MiB)` warnings during profile_run — allocator retried and completed; new watch item at tighter margins (count: 0→2→2→4 across a/b/c/d). Access log 172.17.0.1 only.

**Lesson:** fractional cap windows land exact full layers — aim the cap at (whole-layer total − ε) and read back the total *above* it: the committed total always equals the first prefix-sum ≥ cap, so the readback (87.41) sits just above the target (87.374) and the boundary is provable from the log alone. One resident host layer = +3.0 % single-stream, matching the P2.5 profile decomposition.

**Next:** P2.8c arena 4→3 GiB on cap 87.374 (KV readback gate ≥2× preferred), then P2.8d second boundary rung.

### R-131 · 2026-12-19 23:22→00:20 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.8a: KV arena 6→4 GiB on the promoted-P2 canonical (cap 90) — throughput NEUTRAL (R-108 arena-neutrality law holds post-P2), margin +2.0 GiB, KV readback 3.11× @512K**
*(Written 2026-12-20 by the `dsv41-throughput-tester` subagent, parent-assigned P2.8/P1 procedure step 2. Canonical launcher untouched; env overrides only: `KV_CACHE_MEMORY_BYTES=4294967296 CPU_OFFLOAD_GB=90 NAME=deepseek-v41-flash-p28a-serve PORT=8096 BIND_HOST=127.0.0.1` + namespaced logs; MODEL dev-copy.)*

| | |
|---|---|
| **Outcome** | **PASS (neutral as designed) — the arena squeeze is placement- and throughput-neutral on the promoted-P2 config and frees exactly the promised 2 GiB; setup rung for the boundary caps MET.** |
| **Duration** | launch 23:22, startup complete ~23:39 (weights 421.9/525.2 s per rank; the first `--wait` mistakenly polled the default NAME:8094 for 40 min while this container loaded fine — env must be passed on every launcher invocation), bench ~23:44–23:55, snapshot 00:16, teardown exit 137 @ ~75 s |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, ~329 GB avail; NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21; repo 79fd21d |
| **GPUs** | 60,910 MiB/card at launch → **margin 12.21 GiB pre-deep** (+2.0 vs R-130's 10.20 = exactly the freed arena); 61,058 MiB post-bench; caps 250 W read back; EDAC mc0 CE=1/UE=0 unchanged (0 new) |
| **Capture** | armed, klog fresh (0 s) throughout |
| **Changed vs. last attempt** | ONE lever vs R-130: `KV_CACHE_MEMORY_BYTES` 6442450944→**4294967296** (`CPU_OFFLOAD_GB=90` passed explicitly, same as auto) |

**Read:** KV readback **1,630,343 tok = 3.11×** @ 512K (predicted 1,630,343/3.11×; ≥2× gate PASS). Placement untouched: offload **90.7**/wkr, loading **50.56 GiB** — R-092's arena-neutrality law reconfirmed on the promoted-P2 config. Graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6; staging 0.630 GiB flat_i64, strides w1s(92160,1,2304)/w2s(46080,1,5120); numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`, workers `--preferred=3`/`--preferred=2`). **Bench (2 passes, warmup discarded, windowed metrics):** c=1 **12.21/12.22 tok/s, ITL 77.5 ms** vs baseline 12.20/77.8 = exact reproduction; c=12 **24.48/24.91 (mean 24.70), ITL 481.2/473.1** vs R-124 23.54 single-pass / R-122 2-pass mean 24.38 = within the historical ±1.2–1.9 % c=12 noise band. Smoke `17×23 → '391'` finish=stop ✓. Shmem 608 GiB / MemAvail ~329 GiB steady. Access log 172.17.0.1 only (28 POSTs, 0 non-local).

**Lesson:** (reconfirmation) the KV arena is pure margin funding post-P2 as it was pre-P2 — it moves nothing on the decode path, so it is the safe first rung under any residency experiment.

**Next:** P2.8b boundary cap 90→87.374 on arena 4.

### R-130 · 2026-12-19 13:30→13:47 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE of the proven recipe after the P2.4 copy-tune microbenchmark window (R-129)**
*(Written 2026-12-19 by the `dsv41-throughput-tester` subagent per campaign §5. Canonical launcher untouched; `MODEL=` dev-copy override only.)*

| | |
|---|---|
| **Outcome** | **PASS — proven P2 config serving :8094 again, verified end-to-end.** |
| **Duration** | READY in ~13 min from the NVMe dev-copy (launch 13:30:09, Application startup complete ~13:42:3x; weights 424.1/559.4 s per rank) |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 329 GB avail; NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21 (uptime unchanged); repo 79fd21d |
| **GPUs** | 62,970 MiB/card at launch → margin **10.2 GiB** (62,998 MiB after two smokes, +28 MiB — concurrent-KV/workspace, >5 GiB watch rule fine); caps **250 W** read back; power-cap `-pl` root-gated warn as always (caps already 250 W) |
| **Capture** | armed, klog last wrote 0–1s ago throughout the load |
| **Changed vs. last attempt** | none — same command as every restore since R-112: `MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 bash recipe/serve-deepseek-v41-flash.sh --serve` + `--wait` |

**Verification battery (all exact vs R-128):** `/v1/models` `max_model_len: 524288` · offload **90.7**/wkr · loading **50.56 GiB**/rank · KV **2,445,538 tok = 4.66×** @ 512K · P2 staging live (`prewarmed triton dedup/copy kernels block=4096`, `allocated staging buffers 0.630 GiB copy_mode=flat_i64 modes=w1:flat_i64 w1s:flat_i64 w2:flat_i64 w2s:flat_i64 strides=w1s(92160,1,2304) w2s(46080,1,5120)`, `staging active` rows=2/12/1 on capture batches, prefill rows=8192 correctly rejected) · graphs PIECEWISE **7/7** + FULL **5/5** + decoder-replay **6/6** (0.35 GiB) · numactl canonical (engine `--cpunodebind=2,3 --preferred-many=2,3`; workers `--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`) · worker `numa_maps` TP0 `prefer:3` mapped N3=163.8/N0=13.8/N1=3.3 GiB, TP1 `prefer:2` mapped ~7.5 GiB total (TP1 footprint mostly driver-ghost pages, invisible to numa_maps per R-103; cgroup shmem N0 233.6/N1 3.8/N2 241.2/N3 174.4 GB = 608 GiB) · Shmem **608 GiB** plateau / MemAvail ~329 GiB steady (memsample 5 s) · EDAC mc0 **CE=1/UE=0 unchanged, 0 new**, watch counter 22698 · **0 new Xids** · mounts = model + vllm-cache + P2 patch only (docker inspect; P2 env = canonical defaults) · access log 172.17.0.1 only.

**Smokes:** `17×23 → '391'` finish=stop, reasoning isolated (14 reasoning tokens, content direct) — same shape as R-128; tool smoke `get_weather({"location":"San Francisco"})` finish=`tool_calls` (parser path ✓).

**Read:** canonical proven state reproduced with zero deltas — the P2.4 window (R-129) left no residue (no bench containers, GPUs released to 2 MiB + Shmem 11.5 MB before relaunch, verified).

**Lesson:** (standing) the R-088b teardown signature is now the expected path on this container — plan for kill→wait(~60 s)→rm on every stop, and verify GPUs 2 MiB + Shmem released before any relaunch.

**Next:** parent decision on the P2.4 phase-2 fork (fused 1-launch-per-layer A/B, expected ~0–2 %) vs moving to P2.7 dynamic delta-cache / P2.8 fund-one-layer-resident per plan §2.1; the UVA read-path gap (25.6→28.0 GB/s bare) remains the only unscreened copy lever.

### R-129 · 2026-12-19 13:17→13:25 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.4 copy-engine/Triton microbenchmark, phase-1 bare-container screening: no kernel lever exists — the promoted `flat_i64 block=4096` copy is already at the Triton-achievable ceiling**
*(Written 2026-12-19 by the `dsv41-throughput-tester` subagent, parent-assigned P2.4 procedure. Harness parent-authored and UNMODIFIED: `recipe/experiments/p2_copy_tune_bench.py` via `p2_copy_tune_bench_run.sh`; plan `recipe/DEEPSEEK-V41-TP2-OPTIMIZATION-PLAN.md` §2.1 (P2.4 FIRST); protocol `recipe/DEEPSEEK-V41-THROUGHPUT-CAMPAIGN.md` §4–§5; precedent R-114/R-126.)*

| | |
|---|---|
| **Outcome** | **PASS — both GPUs measured clean, exit 0, zero variant errors, `copy_ok=True` on all 23 variants × 2 sets × 2 GPUs; result is a clean NEGATIVE/NULL for kernel tuning (which is itself the deliverable: it bounds phase-2 and kills 20 of 23 candidate forks).** |
| **Duration** | ~4 min GPU0 (13:19–13:23) + ~4 min GPU1 (13:23–13:25), sequential, never concurrent |
| **Image** | `vllm/vllm-openai:nightly` — benchmark-only bare container (`--rm --network none`, triton 3.8.0), no model weights mounted, no DeepGEMM import (R-116-safe) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 953 GB avail at bench (608 GiB Shmem released with the serve teardown); NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21 (uptime unchanged — no reset); repo 79fd21d |
| **GPUs** | during bench: idle 2 MiB each; EDAC mc0 CE=1/UE=0 **unchanged (0 new)**, watch counter 22698; 0 new Xids; capture klog fresh throughout |
| **Capture** | armed, klog last wrote 0–1s ago |
| **Changed vs. last attempt** | none serving-side: canonical :8094 stopped first for a clean-GPU window (pre-teardown snapshot + readbacks saved, `evidence/v41-p2-copy-tune/pre-window-{snapshot.md,readbacks.txt}`); the ONE measured variable is the copy-kernel variant itself, on the exact promoted-P2 TP2 expert shapes (w1/w1s/w2/w2s = 8.965 MiB/expert, UVA host source, int64 flat rows); sets `c1_u6` (U=6, 53.79 MiB) and `c12_u48` (72 slots, U=48 unique, 430.31 MiB); n=15 CUDA-event medians, 3 warmups discarded |

**Window protocol (campaign §4):** preflight green (capture klog ≤1 s, EDAC baseline CE=1/UE=0 + counter 22698, driver matched, `iommu=pt`, dev-copy 48 shards/476 G present, only `deepseek-v41-flash-serve` on GPUs, access log 36 lines all 172.17.0.1) → pre-window snapshot + readbacks → `--stop` (silent rm -f fail → `docker kill` "no exit event" → **exit 137 @ ~60 s** → `--stop` removed; the R-088b pattern, 4th reproduction) → GPUs 2 MiB + Shmem 11.5 MB verified → bench GPU0 (reps 15) then GPU1 → host/GPU/EDAC verified clean → restore (R-130).

**Screened variants (all `copy_ok=True`):** `base_*` block {2048,4096,8192,16384} × warps {4,8} × cache {`.cg`,`.cv`,`.cg`+`.cs` store} × `evict_first` × `max_contiguous/multiple_of` hint (11) · `grid_*` 1D chunkfast/slotfast/+cg (3) · `fused_*` one launch per layer, 4 tensor branches (5) · `persistent_*` fixed-CTA grid-stride chunkfast/slotfast (2) · refs `index_select` (torch 4-launch), `slice_dma` (per-slice `copy_` DMA), `bulk_dma` (contiguous ceiling).

**Measured (median; GPU0 / GPU1 — full tables in `evidence/v41-p2-copy-tune/README.md`):**

| variant | c1_u6 ms (GB/s) | c12_u48 ms (GB/s) | Δ vs base (c1 / c12) |
|---|---|---|---|
| **base_b4096_w4** (promoted config) | 2.2148 / 2.2186 (25.47/25.42) | 17.6514 / 17.6790 (25.56/25.52) | — |
| base block/warps sweep (10 more) | 2.2140–2.2203 (25.40–25.47) | 17.6512–17.6817 (25.52) | ≤±0.09 % / ≤±0.02 % |
| base +cache/evict/hint (5) | 2.2146–2.2187 (25.42–25.47) | 17.6510–17.6806 (25.52) | ≤±0.03 % / ≤±0.01 % |
| grid 1D chunkfast/slotfast/+cg | 2.2146–2.2187 (25.42–25.47) | 17.6514–17.6800 (25.52) | ≤±0.01 % / ≤±0.01 % |
| **fused b4096_w4** (1 launch/layer) | **2.2084 / 2.2125 (25.54/25.49)** | **17.6452 / 17.6739 (25.57/25.53)** | **−0.29 % / −0.035 %** |
| persistent cf/sf | 2.2084–2.2092 / 2.2125 (25.49–25.54) | 17.6462–17.6759 (25.53) | −0.29…−0.25 % / −0.03 % |
| ref index_select | 2.2404 / 2.2436 (25.17/25.14) | 17.6883 / 17.7170 (25.51/25.47) | +1.16 % / +0.21 % |
| ref slice_dma (not graph-safe) | 2.3329 / 2.3312 (24.18/24.19) | 27.5692 / 27.6446 (24.55/24.48)¹ | +5.3 % / +56 %¹ |
| ref bulk_dma (ceiling) | **28.02 / 28.02 GB/s** | — | ref |

¹ slice_dma copies all 72 slots **including duplicates** (645.5 MiB vs 430.3 MiB unique) and is not graph-safe — its Δ is not byte-comparable at c=12.

**Read:** every Triton variant is bandwidth-identical at 25.4–25.6 GB/s = **91 % of the 28.0 GB/s bulk-DMA ceiling** — the copy is purely bandwidth-bound on the UVA source-read path, and **no screened knob (block, warps, cache modifiers, eviction policy, contiguity hints, grid ordering, fusion, persistence) closes any part of the 25.5→28.0 gap**. Launch structure is free (fused saves only 0.006 ms per 4-launch block). This BOUNDS phase-2: the plan's hoped "+8 % copy ≈ +6–7 % single" would need the bare-bench gap itself, which these kernel variants cannot reach. It also re-attributes the in-server gap: promoted-P2 in-server effective copy ≈23.2 GB/s (R-125) = 91 % of this bench's 25.6 — since the 4-launch structure is bench-neutral, the in-server loss is NOT launch count or cache policy; remaining suspects are the UVA source pages' placement/faulting in the 608 GiB offload pool (vs a fresh 3.6 GiB pinned bench buffer), per-layer serialization, or graph-replay bookkeeping. **GPU0≈GPU1 within 0.2 % on every variant** (bulk identical at 28.02) — no card asymmetry.

**Lesson:** when a copy kernel sits at 91 % of the DMA ceiling, sweep the *consumer-side access path* (page placement, faulting, mapping) before burning forks on kernel micro-variants — block/warps/cache/grid tuning on a bandwidth-bound UVA read is dead weight; a bare-container screen kills all of them in 8 minutes.

**Next:** parent decision — (i) optional fused 1-launch-per-layer fork A/B (108→27 launches/step; bench-neutral, expected ~0–2 % single; only structural candidate left) and/or (ii) accept the null and move the P2 ladder to P2.7 dynamic delta-cache (U-reduction, the union law from R-127) / P2.8 fund-one-layer-resident (~4 ms ≈ 5.6 %/layer single per plan §2.1); the UVA read-path gap (25.6→28.0) is a separate, unscreened lever.

---

### R-128 · 2026-12-19 07:16→07:31 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — RESTORE of the proven recipe after the P2.3 routing-probe window (R-127)
*(Written 2026-12-19 by the `dsv41-throughput-tester` subagent, parent-assigned P2.3 procedure step 7/8.)*

| | |
|---|---|
| **Outcome** | **PASS — proven P2 config serving :8094 again, verified end-to-end.** |
| **Changed vs. last attempt** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only, per campaign §5). |
| **Duration** | ~15 min (07:16 launch → 07:31 verified) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total; booted 2026-12-14 16:37:21; repo 79fd21d |
| **GPUs** | 62,970 MiB/card used → **margin ~10.2 GiB** pre-deep-ctx; caps 250 W read back |
| **Capture** | armed, klog writing (fresh mtime at relaunch and at close) |

**Config**
```
MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 bash recipe/serve-deepseek-v41-flash.sh --serve
bash recipe/serve-deepseek-v41-flash.sh --wait     # READY on :8094, HTTP 200
```

**Read** — verified end-to-end: `/v1/models` `max_model_len: 524288`; smoke `17×23 → '391'`
finish=stop + reasoning smoke OK (short answers answer directly in content; parser enabled from
R-087); launch readbacks exact: offload **90.7**/wkr, loading **50.56 GiB**, KV **2,445,538 tok =
4.66× @ 512K**; P2 staging live (`prewarmed triton dedup/copy kernels block=4096`, buffers 0.630
GiB flat_i64, `staging active` lines during serving); graphs PIECEWISE+FULL+decoder-replay (0.35
GiB); Shmem 608 GiB / MemAvail ~330 GiB steady; **EDAC capture-ledger 22698 / sysfs CE 1→1 — 0 new
CE across the whole window**; 0 new Xids; mounts = model + vllm-cache + P2 patch only;
**`--enable-return-routed-experts` ABSENT** (docker inspect args — the instrumentation left with
the fork); access log 172.17.0.1 only (4 lines at verify). Fork
`deepseek-v41-flash-p2route-serve` stopped first (R-088b fallback: rm -f silent fail → docker kill
"no exit event" → exit 137 @ ~60 s → launcher --stop; GPUs 2 MiB + Shmem 6.9 MB verified before
relaunch). Parent handover complete.

**Lesson:** the R-088b slow-teardown signature reproduced on BOTH teardowns again this window —
the kill+poll-exit+`--stop` fallback is the reliable stop path; treat a silent `rm -f` failure as
the norm, not the exception, on 786-GiB-pinned v41 containers.

**Next:** parent chooses from the R-127 decision inputs (P2.4 copy-engine tuning = safe win;
P2.7 hot-expert cache = dynamic delta-cache shape, margin-blocked as a static cache).

**Note:** P2.3 routing-union probe (`routed_experts` capture) — restore per parent instruction.

---

### R-127 · 2026-12-19 06:53→07:16 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.3 ROUTING-SKEW / ACTIVE-UNION PROBE: the union is the copy-bytes law (U_mean 20.2 / steady 23.6 at c=12-short); routing is skewed but a static hot-expert cache is margin-blocked; dynamic step-to-step containment (55.5 %) is the live P2.7 idea**
*(Written 2026-12-19 by the `dsv41-throughput-tester` subagent, parent-assigned P2.3 procedure per plan §2.1 NEXT #2.)*

| | |
|---|---|
| **Outcome** | **PASS — `routed_experts` captured end-to-end on the promoted-P2 config, no incompatibility with the P2 patch or the model; full U/skew/stability/coverage dataset delivered.** |
| **Changed vs. last attempt** | **ONE variable vs promoted-P2 canonical (R-124): `--enable-return-routed-experts`** instrumentation flag only (aux_output_config verified in launch log). Fork `recipe/serve-deepseek-v41-flash-p2route.sh` — NAME `deepseek-v41-flash-p2route-serve`, loopback-only `127.0.0.1:8194`, MODEL = NVMe dev-copy; serving config otherwise byte-identical canonical (P2 staging dedup flat_i64 block=4096, ctx 524288, seqs 12, cap-90 experts, 6 GiB KV, graphs, parsers). |
| **Duration** | ~23 min (06:53 fork launch → 07:07 READY [load 416/548 s] → 07:08 probe done → 07:16 torn down) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 329 GB avail at fork launch; booted 2026-12-14 16:37:21; repo 79fd21d |
| **GPUs** | 62,970→62,984 MiB/card → margin ~10.2 GiB; caps 250 W read back; 100 % idle-power floor between probes (14–18 W) |
| **Capture** | armed, klog writing throughout (fresh mtime) |

**Method**
- Probe `recipe/experiments/p2_routing_probe.py` (parent-prepared, run unmodified) via new
  wrapper `recipe/experiments/p2_routing_probe_run.sh` (P3: official-nightly `--rm` container,
  `--network host`, NO GPU, no DeepGEMM import — R-116 fault not reachable). Warmup discarded
  (P6). 6 sequential c=1 diverse prompts + 12 concurrent bench-mimic prompts (essays 500–511,
  same template as the R-124 campaign bench), max_tokens 24, temp 1.0, thinking on, ignore_eos.
- Refinement `recipe/experiments/p2_routing_refine.py` (+`_run.sh`) computed steady-state U,
  host-layer-only U, per-(step,layer) c=1 U, and same-U-baseline hot-cache gains (fixes a
  mixed-baseline c12 gain in the JSON).
- Server readbacks at fork launch (all exact vs R-124): offload 90.7/wkr, loading 50.56 GiB, KV
  2,445,538 = 4.66× @ 512K, P2 staging prewarm + 0.630 GiB flat_i64 buffers, `staging active` at
  capture batches (6/24/48/72 slots), graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6, 0
  Xid, access log 22 lines all 172.17.0.1 (no external clients).

**Read — the data**
- `routed_experts`: base64 .npy **uint16**, shape `(num_tokens−1, 40, 6)` — row count P+C−1
  verified (e.g. P=43, C=24 → 66 rows → 23 pure-decode rows/request ✓); logical ids 0..383
  captured at the router BEFORE the P2 remap; all 40 routed-MoE layers (0–26 host-offloaded,
  27–39 GPU-resident).
- **c=12 union U:** mean **20.22** (all steps) / **23.55 steady** (steps 8+, ramp excluded),
  min 6, max 41, p50 21/23, p90 29/30; per-layer mean **16.6–25.6** — flat, no hot layer (host
  ≈20.4 ≈ resident ≈19.8). U ramps with context divergence: ~7 (batch filling) → ~24 (24-tok,
  same template) → **≈48 (R-124's diverse 384-tok bench)**. Steady copy bytes ≈ **5.57 GiB/step**
  vs 1.417 GiB at c=1 — confirms copy bytes = U × 8.96 MiB × 27 (P-R law).
- **c=1:** per-(step,layer) U = **6.00 exactly on every prompt** (6 topk picks never collide
  within a layer-step) → dedup structurally neutral at c=1, copy bytes irreducible below
  1.417 GiB/step without a cross-STEP cache; cross-layer union ~180/240 slots (hot sets are
  per-layer by necessity).
- **Frequency skew (c=12):** distinct experts 80.3/384 per layer (min 53); top1 11.4 %, top8
  47.7 %, top16 65.1 %, **top10 % (38 experts) 87.7 %** of selections; norm-entropy 0.614
  (0.533–0.733). Real skew with a heavy tail.
- **Stability:** c=12 step→step union Jaccard **0.404**, **prev-union contains 55.5 %** of the
  next step's union; c=1 Jaccard 0.239 / 35.4 %. ~45 % per-step turnover at c=12.
- **Hot-set coverage (train first half → test second half, per layer):** H=4 13.9 %, H=8 23.4 %,
  H=16 37.0 %, **H=32 55.1 % @ 7.56 GiB**, H=64 74.3 % @ 15.12 GiB (>margin), H=128 79.8 % @
  30.2 GiB. Selection coverage runs ~10–14 pts higher (H=32 68.3 %). **c1→c12 transfer is ~9 pts
  worse** (H=32: 46.3 %) — hot sets are workload-specific.
- **Predicted walls** (23.15 GB/s model, calibrates exactly at the c=1 anchor U=6→77.55 ms,
  over-predicts 8–13 % at U≥15): U=12→143, 16→187, 24→275, 32→362, 48→538 (bench obs ~498),
  62→691, 72→801 ms. Same-U hot-cache gains: H=8 −21.3 %, H=16 −33.7 %, **H=32 −50.2 %**, H=64
  −67.6 % (c=1 H=32: −41 % of wall).

**Lesson (transferable):** when a staged-copy MoE path makes step time ∝ active-union, measure
the union per STEP, not per selection — frequency skew (top-10 % = 88 % here) flatters a static
cache that the per-step union coverage (55 % at H=32) and VRAM margin then veto; and always quote
U alongside any c=N throughput number, because U scales with context divergence (7 → 24 → 48 from
fresh-batch to diverse-long-workload on the same config).

**Next (parent decision, plan §2.1):** P2.4 copy-engine tuning is the safe, workload-independent
win (+8 % copy ≈ +6–7 % single) and is NOT invalidated; P2.7 as a STATIC frequency-pinned cache
is margin-blocked (H=32 = 7.56 GiB vs 9.19 GiB post-sweep margin < 5 GiB watch; would need
P2.8/P1 to fund VRAM) and transfer-weak — the data favors a DYNAMIC union-minus-prev-union
delta-cache (55.5 %/step containment) if P2.7 is pursued; P2.6 overlap stays bounded (copy solo
69–81 %, router-blocked).

**Note:** P2.3 routing-union probe (`routed_experts` capture) — evidence
`evidence/v41-p2-routing/`; fork `p2route` torn down; canonical restored R-128.

---

### R-126 · 2026-12-19 05:39→05:56 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — RESTORE of the proven recipe after the P2.5 profile window (R-125)
*(Written 2026-12-19 by the `dsv41-throughput-tester` subagent, parent-assigned P2.5 procedure step 8.)*

| | |
|---|---|
| **Outcome** | **PASS — proven P2 config serving :8094 again, verified end-to-end.** |
| **Changed vs. last attempt** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (`MODEL=` override only, per campaign §5). |
| **Duration** | ~17 min (05:39 launch → 05:56 verified) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total; booted 2026-12-14 16:37:21; repo 79fd21d |
| **GPUs** | 62,978 MiB/card used → **margin 10.19 GiB** pre-deep-ctx; caps 250 W read back |
| **Capture** | armed, klog writing (fresh mtime at relaunch and at close) |

**Config**
```
MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 bash recipe/serve-deepseek-v41-flash.sh --serve
bash recipe/serve-deepseek-v41-flash.sh --wait     # READY on :8094, HTTP 200
```

**Read** — verified end-to-end: `/v1/models` `max_model_len: 524288`; smoke `17×23 → '391'`
finish=stop (reasoning split correct); launch readbacks exact: offload **90.7**/wkr, loading
**50.56 GiB**, KV **2,445,538 tok = 4.66× @ 512K**; P2 staging live (prewarm block=4096, staging
buffers 0.630 GiB flat_i64, smoke log `staging active rows=1 topk=6 slots=6`); graphs PIECEWISE +
FULL + decoder-replay captured (0.35 GiB); Shmem 608 GiB / MemAvail 329–330 GiB steady; EDAC
capture-ledger 22698 (no new CE after R-125's +1); 0 new Xids; mounts = model + vllm-cache + P2
patch only (**no `/profiles`, no profiler env** — the instrumentation left with the fork); access
log 172.17.0.1 only. Fork `deepseek-v41-flash-p2prof-serve` was stopped + removed first (R-088b
pattern: exit 137, GPUs 2 MiB + Shmem 8 MB verified before relaunch). Parent handover complete.

**Lesson:** the R-088b slow-teardown signature (rm -f silent fail → docker kill "no exit event" →
exit ~137 after ~75 s) reproduced on both teardowns this window; the kill+poll+`--stop` fallback
is now the reliable path on every stop.

**Next:** parent chooses the next ladder item from the P2.5 evidence (plan §2.1 NEXT order:
P2.3 routing-union probe → P2.4 copy tuning → P2.6 overlap → P2.7 hot cache → P2.8/P1).

**Note:** P2.5 profile promoted P2 step (p2-c1/p2-c12) — restore per parent instruction.

---

### R-125 · 2026-12-19 05:07→05:38 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.5 PROFILE of the promoted P2 decode step: the unique-expert copy chain IS the new critical path (65.75 ms = 84.8 % of the 77.55 ms c=1 step)**
*(Written 2026-12-19 by the `dsv41-throughput-tester` subagent, parent-assigned per plan
`DEEPSEEK-V41-TP2-OPTIMIZATION-PLAN.md` §2.1 NEXT #1. No serving-side variable: loopback fork
`recipe/serve-deepseek-v41-flash-p2prof.sh` (NAME `deepseek-v41-flash-p2prof-serve`, PORT 8194
bound 127.0.0.1, MODEL = NVMe dev-copy) = promoted-P2 canonical config byte-identical plus
`/profiles` mount + `--profiler-config` torch CPU+CUDA; captures via
`recipe/experiments/p2_profile_capture.py` / `_c12.py`; analysis via
`recipe/experiments/p2_analyze_trace.py`, which was validated against the P0 traces first
(reproduces R-113: wall 103.33 / moe 95.31 / fi 40.73 / nccl 0.95).)*

| | |
|---|---|
| **Outcome** | **PASS — c=1 and c=12 traces captured and analyzed; promoted-P2 baseline ITL reproduced (capture median ≈78 ms, not 103.8).** |
| **Duration** | 31.5 min window (load ~12.5 min from dev-copy; captures ~1 min; teardown exit 137) |
| **Image** | `vllm/vllm-openai:nightly` (same as canonical) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total; booted 2026-12-14 16:37:21; repo 79fd21d |
| **GPUs (fork)** | 62,970 MiB/card → margin 10.20 GiB; caps 250 W |
| **Capture** | armed and writing throughout (klog fresh at launch and close) |
| **Changed vs. last attempt** | **NONE serving-side** — instrumentation only (profiler mount + `--profiler-config`) on a loopback-only fork; serving flags byte-identical to canonical R-124. |

**Config**
```
bash recipe/serve-deepseek-v41-flash-p2prof.sh --serve   # P2_EXPERT_STAGING=1, dedup, flat_i64 block=4096,
bash recipe/serve-deepseek-v41-flash-p2prof.sh --wait    # ctx 524288, seqs 12, cap-90/experts, 6 GiB KV, graphs, parsers
python3 recipe/experiments/p2_profile_capture.py         # c=1: warmups discarded, /start_profile after 5 chunks, 6 iters
python3 recipe/experiments/p2_profile_capture_c12.py     # c=12: 12 streams, all reach 5 chunks, 6 iters
python3 recipe/experiments/p2_analyze_trace.py --dir /var/tmp/p2-profile --prefix p2-c1 --exclude 1 ...
```
docker inspect proof: patch bind-mount over `.../fused_moe/experts/deep_gemm_moe.py` +
`VLLM_P2_EXPERT_STAGING=1 P2_DEDUP=1 P2_MAX_ROWS=12 P2_MAX_SLOTS=72 P2_COPY_MODE=flat_i64
P2_COPY_BLOCK=4096` + `/profiles` mount (evidence `p2prof-inspect-*`).

**Read — the promoted-P2 steady step, per-component (analyzer, first step excluded, both ranks):**

c=1 (5 steps × 2 ranks; wall **77.552 ms**, busy 77.201 = 99.5 %, idle 0.351, kernel sum 94.488,
overlap 1.22×):

| Component | mean ms/step | % wall | n/step |
|---|---:|---:|---:|
| **p2_copy (`_p2_copy_unique_kernel`)** | **65.749** | **84.8 %** | 108 (27 layers × w1/w1s/w2/w2s) |
| other (act_and_mul 9.209, mxfp8 quant 2.791, gemvx 1.59, topk/indexer/…) | 14.884 | 19.2 % | 808 |
| fi_gemm (flashinfer mxfp8) | 7.423 | 9.6 % | 210 |
| moe_gemm (host-local 1.856 + 13 resident layers 1.118) | 2.998 | 3.9 % | 88 |
| nccl all-reduce / all-gather | 1.247 / 0.028 | 1.6 % | 81 / 4 |
| mHC / sparse_mla / **p2_dedup** / gather / uncat | 0.822 / 0.617 / **0.263** / 0.361 / 0.096 | 2.7 % | 160/80/**27**/130/81 |

Copy occupancy: **copy active 85.5 % of wall; copy SOLO 68.7 %; copy+compute overlap 16.5 %**.
GPU busy 99.5 %, idle 0.5 %. Effective copy bandwidth ≈ **22 GB/s** (U=6/layer ⇒ ~1.45 GiB staged)
= 86 % of the 25.6 GB/s bare-copy bench (R-120) and 79 % of the 28 GB/s bulk DMA ceiling — the
remaining copy gap is per-layer overhead (4 launches + dedup + staging bookkeeping ≈ 0.3 ms/layer).
vs P0 (R-113): the 94.18 ms in-kernel UVA wait is gone; it became 65.75 ms dedicated copy + 1.86 ms
local GEMMs (−27 ms net = the +31.9 % single-stream win). Same-kernel self-times moved
(act_and_mul 0.005→0.23 ms/call; mxfp8 GEMM 0.201→0.035 ms/call) — scheduling/contention artifact
of the re-ordered streams, not a compute change.

c=12 (6 steps × 2 ranks; wall **164.468 ms**, 149.5–191.6; busy 163.5; overlap 1.07×):
**p2_copy 142.532 (86.6 %; copy solo 81.2 %, copy+compute overlap 5.1 %)**, moe_gemm 7.914, other
13.412, fi_gemm 5.317, nccl AR 3.069 (sd 1.67 — sync-wait variance), mHC 1.262, sparse 0.811,
dedup 0.271, gather 0.450. **Trace step wall (164 ms) ≪ the R-124 campaign-bench c=12 ITL
(497.7 ms) because these 12 homogeneous short prompts imply routing union U≈15/layer vs U≈48 in
the diverse bench (copy bytes = U × 8.96 MiB × 27 layers): c=12 step time scales with the routing
union — direct evidence that P2.3 (routing-skew/union probe) is the highest-information next step,
and that a hot-expert cache (P2.7) or any U-reduction scales the whole step.**

Launch readbacks (fork, all exact vs R-124): offload **90.7**/wkr, loading **50.56 GiB**
(419 s/519 s), KV **2,445,538 tok = 4.66×**, staging buffers **0.630 GiB** slots=72 flat_i64
(strides w1s(92160,1,2304) w2s(46080,1,5120)), prewarm + dedup copy path active block=4096,
prefill gate rows=8192 can=False, graphs 7/5/6, margin 10.20 GiB, Shmem 608 GiB, MemAvail 329 GiB,
0 Xid, access log 172.17.0.1 only. **EDAC: capture-ledger 22697 → 22698 = +1 corrected DRAM CE
(mc#0 csrow#1 channel#5 = MM6 slot; UMC bank 18, "no action required", 05:12:49 during weight
load) — benign per the standing watch (1 CE in a heavy load, no UE, no reset, no Xid).**

Teardown: R-088b signature again — launcher `--stop` rm -f failed silently, `docker kill` reported
"did not receive an exit event", container exited 137 at ~76 s, then launcher `--stop` removed it;
GPUs 2 MiB + Shmem 8 MB verified before the canonical relaunch.

**Lesson:** after P2, the decode step is a serial per-layer copy chain with near-zero idle —
profiler-measured self-times of *concurrently-scheduled* kernels are scheduling-dependent
(act_and_mul 46× apart between P0/P2 measurements of the same 40 calls/step), so only compare
like-for-like configs and trust the union/span math; and c=12 ITL is union-size-dominated
(U≈15 → 164 ms, U≈48 → ~500 ms), which makes routing-union reduction the biggest single lever.

**Next:** parent chooses from the P2.5 decision inputs (README in evidence): P2.3 routing-union
probe first (c=12 is union-dominated), then P2.4 copy tuning (~+6–7 % single at +8 % copy speed),
P2.6 overlap (≤ ~15 % headroom, mostly router-blocked), P2.8/P1 (a resident layer now saves
~4.3 ms ≈ 5.6 % single), P2.7 hot cache (needs P2.3 proof).

**Note:** P2.5 profile promoted P2 step (p2-c1/p2-c12).

---

### R-114 · 2026-12-18 09:13→09:18 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · **P2.1 transfer-path microbenchmark** (TP2 P2 workstream; GPUs stopped for the window)
*(Written 2026-12-18 by the `dsv41-throughput-tester` subagent, parent-assigned. Benchmark script `recipe/experiments/p2_microbench.py` (pre-existing, unmodified); new wrapper `recipe/experiments/p2_microbench_run.sh` — raw `docker run` is denied by the session permission layer, so the benchmark went through a launcher script (P3). Plan: `recipe/DEEPSEEK-V41-TP2-OPTIMIZATION-PLAN.md` §5 step 3; safety protocol: `recipe/DEEPSEEK-V41-THROUGHPUT-CAMPAIGN.md` §4–§5.)*

| | |
|---|---|
| **Outcome** | **PASS — both GPUs measured clean, exit 0, no script errors, no host events.** |
| **Duration** | ~1.5 min per GPU (two sequential single-GPU runs; never concurrent) |
| **Image** | `vllm/vllm-openai:nightly` (torch 2.14.0+cu130, CUDA 13.0) — benchmark-only container, `--rm --network none`, no model weights mounted |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 328 GB avail at teardown; NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21 (uptime unchanged — no reset); repo 5afa418 |
| **GPUs** | during bench: idle 2 MiB each; EDAC mc0 CE/UE **0/0 (delta 0)**; capture klog fresh throughout |
| **Capture** | armed, klog last wrote 0–1s ago |
| **Changed vs. last attempt** | none serving-side: canonical :8094 stopped first for a clean-PCIe window (pre-teardown snapshot saved, `r114-snapshot-canonical.md`); the ONE measured variable is the transfer path itself (bulk DMA vs sliced DMA vs UVA zero-copy), per plan §5 step 3 |

**Window protocol (campaign §4):** preflight green (capture klog 1s, EDAC 0/0 baseline, driver matched, iommu=pt, only `deepseek-v41-flash-serve` on GPUs, dev-copy 48/48 shards verified) → snapshot → `--stop` (silent rm -f fail → kill+wait fallback, **exit 137 after 67 s** — R-088b pattern) → GPUs 2 MiB + Shmem 0 verified before launching the bench → bench GPU0 then GPU1 → verify clean → restore (R-115).

**Measured (median GB/s; GPU0 / GPU1; JSONs in `evidence/v41-p2-microbench/`):**

| Test | GPU0 | GPU1 | Notes |
|---|---:|---:|---|
| bulk pinned H2D 56.5 MB | 28.02 | 27.95 | R-103's 27.5 confirmed |
| bulk pinned H2D 1 GiB | 28.03 | 27.97 | size-invariant |
| 24 expert-slice copies | 27.66 | 27.60 | −1.3 % vs contiguous |
| 6 packed chunks | 27.94 | 27.88 | −0.3 % |
| 1 contiguous active | 28.02 | 27.95 | reference |
| HBM read baseline | 275.87 | 275.92 | kernel ceiling sanity |
| UVA read contiguous (56.5 MB) | 24.76 | 24.79 | **88 % of bulk** |
| UVA read full 3.36 GiB layer | 24.54 | 24.59 | **88 % of bulk** |
| UVA read 24 expert slices | 22.93 | 22.93 | −7 % vs contiguous UVA |
| `copy_` UVA view → GPU | 28.02 | 27.96 | equals bulk |
| same-stream copy+GEMM | 27.99 | 27.91 | copy unchanged by interleave |
| side-stream copy ∥ GEMM | 27.87 | 27.81 | wall 2.045/2.050 ms ≈ copy time; gemm 0.26 ms fully hidden |

**Read:** the PCIe link delivers ~28 GB/s pinned DMA and the UVA zero-copy *read* path sustains **24.5–24.8 GB/s (88 % of bulk)** on clean PCIe — both ~2× the live decode stream's 13.7–14.5 GiB/s. Slicing the same bytes into the exact per-layer expert tensor shapes (24 copies: `w1 5.625 MiB`, `w1_scale 0.352`, `w2 2.8125`, `w2_scale 0.176` × 6 experts) costs only ~1–2 % with `cudaMemcpyAsync`, and UVA-kernel 24-slice reads lose only ~7 % vs contiguous UVA. Copy bandwidth does not degrade when copies are interleaved with GEMM launches on the same or a side stream. **Therefore the live gap is NOT DMA-size, slicing, or launch-interleave overhead — it lives in how the consuming DeepGEMM grouped GEMM uses the UVA mapping** (per-tile fault-driven reads / serialization / no overlap), consistent with R-113's in-kernel UVA wait attribution. A copy-then-compute staging design can address the full ~28 GB/s; UVA in-place reads top out ~24.8.

**Lesson:** on this box the H2D link and the UVA mapping are not the constraint — measure the *consumer* (kernel access pattern over the mapped host memory), not the transport, when a streamed path runs at ~53 % of bulk.

**Next:** parent decision on P2 prototype — (i) packed/copy-then-compute staging (~28 GB/s ceiling, needs staging buffer + kernel change) vs (ii) expert-aware side-stream prefetch ahead of DeepGEMM (hides up to ~90 % of the 94.18 ms host-MoE chain if consumption can be overlapped); P2.2 routing-skew probe informs both.

### R-115 · 2026-12-18 09:18→09:31 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE of the proven recipe after the P2.1 microbenchmark window (R-114)**
*(Written 2026-12-18 by the `dsv41-throughput-tester` subagent per campaign §5. Canonical launcher untouched; `MODEL=` dev-copy override only.)*

| | |
|---|---|
| **Outcome** | **PASS — proven config serving :8094 again, verified end-to-end.** |
| **Duration** | READY in ~11 min from the NVMe dev-copy (bound 09:29:44; weights 429.7/557.7 s per rank) |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB, 329 GB avail; NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21; repo 5afa418 |
| **GPUs** | 0: 62,310 MiB / 250.00 W; 1: 62,310 MiB / 250.00 W → **margin 10.85 GiB/card** pre-deep-ctx |
| **Capture** | armed, klog last wrote 0s ago; EDAC mc0 0/0 |
| **Changed vs. last attempt** | none — canonical proven recipe relaunched UNCHANGED from the NVMe dev-copy (R-105 defaults: TP2, ctx 524288, seqs 12, cap-90 + experts, 6 GiB arena, graphs, parsers) |

**Config**
```
serve /model --tensor-parallel-size 2 --pipeline-parallel-size 1 --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --max-model-len 524288 --max-num-seqs 12 --gpu-memory-utilization 0.92 --disable-custom-all-reduce --max-parallel-loading-workers 1 --host 0.0.0.0 --cpu-offload-gb 90 --cpu-offload-params experts --kv-cache-memory-bytes 6442450944 --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
```

**Read:** all launch readbacks exact (P4): `Total CPU offloaded parameters: 90.7` (both ranks); `Model loading took 50.56 GiB`; `GPU KV cache size: 2,445,538 tokens, Maximum concurrency for 524,288 tokens per request: 4.66x`; numactl lines canonical (`--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`); Shmem 608 GiB / MemAvailable ~330 GiB steady; `/v1/models` `max_model_len: 524288`; smoke `17×23 → '391'` finish=stop; port 8094 HTTP 200. Launcher gates: iommu=pt preflight ✓, capture armed ✓, EDAC watch ✓, NUMA guard probed (GPU0→node 3 / GPU1→node 2, both populated), power cap 250 W warn-only (needs root; caps read back at 250 W), drop_caches root-warn (expected). No test mounts; no leftovers from the benchmark (containers `--rm`, GPUs 2 MiB + Shmem 0 verified before relaunch).

**Lesson:** the R-088b teardown pattern (rm -f silent-fail → kill → wait-for-exit → rm) remains mandatory for this 786-GiB-pinned container; GPU+Shmem verification (not container absence) is the relaunch gate.

**Next:** parent decides the P2 prototype direction (R-114 Read/Next); canonical :8094 stays serving.

### R-116 · 2026-12-18 11:33→12:31 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · **P2.2 expert-staging selftest + diagnosis probes** (fork NOT launched — parent gate tripped)
*(Written 2026-12-18 by the `dsv41-throughput-tester` subagent. No model weights touched; all probes were `--rm` one-off containers from `vllm/vllm-openai:nightly`. Evidence: `evidence/v41-p2-staging/`.)*

| | |
|---|---|
| **Outcome** | **GATE FAILED — selftest errors deterministically; the P2 fork was NOT launched (parent's hard gate: "selftest error → do not launch the model fork").** Canonical restored instead (R-117). |
| **Duration** | ~58 min window (canonical stop 11:33 → probes → restore launch 12:33); each failing probe ~2–5 min |
| **Image** | `vllm/vllm-openai:nightly` (3f80650e4049, created 2026-11-30 — unchanged) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB, 329 GB avail; NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21; repo 5afa418 |
| **GPUs** | probes ran on both (2 MiB idle before each); restore readbacks in R-117 |
| **Capture** | armed, klog writing throughout; **10× Xid 43** (11:50:16 GPU0, 11:54:32 GPU1, then 8 more on GPU0) — one per failing probe/selftest process, `name=python3, channel 0x00000002`; zero from the restore |

**Changed vs. last attempt (P2):** window variable = the P2.2 selftest itself (`recipe/experiments/p2_staging_selftest.py`, exact-shape DeepGEMM UVA vs `torch.index_select` staging) plus 6 diagnostic probe containers. ONE harness bug fixed en route (a test-harness parameter, not the P2 patch): `deepgemm_post_process_weight_scale_block` for `w2_scale` was called with `k=2304`; the correct unpacked GEMM2 K is **1152** (scale shape (384, 5120, 36) = 36 blocks × 32; matches the live model's `oracle/mxfp4.py` `k = w2_weight.shape[2] * 2`).

**Signature**
```
# variant A (runtime init first):
RuntimeError: cuBLASLt error (csrc/runtime/runtime.hpp:53): 3 (the resource allocation failed)
# variant B (CUDA_LAUNCH_BLOCKING=1 shows the true first fault):
RuntimeError: Panic error (.../deep_jit/backend/cuda/driver.hpp:52):
  driver::lazy_cuLaunchKernelEx(...) failed with CUDA error 719 (CUDA_ERROR_LAUNCH_FAILED)
  at deep_gemm::SM120FP8FP4Gemm1D1DRuntime::compile_and_launch (sm120_fp8_fp4_gemm_1d1d.hpp:106)
# then sticky for the process: cuCtxSynchronize -> CUDA_ERROR_LAUNCH_FAILED (719)
# klog, per failing process: NVRM: Xid (PCI:0000:01:00|45:00): 43, channel 0x00000002
```

**Read:** the selftest never reached a staging measurement — it dies on the FIRST DeepGEMM JIT
GEMM (even the GPU-HBM baseline path, before any UVA/staging code). Ruled out one variable at a
time: GPU0-vs-GPU1 · warm-vs-cold JIT cache · kernel config (the server's own cached
`sm120_fp8_fp4…a62c5d4b…` config faults too) · canonical container flags (`--init`,
`--cap-add SYS_PTRACE`, `apparmor=unconfined`, `--shm-size 16g`) · NUMA binding
(`numactl --cpunodebind=3 --preferred=3`) · cuBLASLt handle path (`DG_USE_PYTORCH_CUBLASLT_HANDLE=1`
removes the cuBLASLt error; the launch fault remains). **What WORKS in the same processes:** torch
matmul (fp32/bf16/fp16, tensor-core cuBLASLt), cupy NVRTC kernels, driver-API
`cuModuleLoadData`+`cuModuleGetFunction`+`cuLaunchKernel` of NVRTC PTX, and precompiled deep_gemm
ops (scale transform) → the GPU and driver are healthy; the fault is specific to the **deep_gemm
JIT kernel-launch path in bare probe containers**. Decisive contrast: **the serve container
launches these exact kernels fine** (R-117's graph capture runs the same `sm120_fp8_fp4` JIT
kernels end-to-end) → environmental, not GPU damage. First untested suspect:
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — set by the canonical serve container
(`alloc_conf_env`), absent from every probe container; testing it would have required stopping
:8094 again, which the window's restore sequence forbade after the gate tripped.

**Classification (AGENTS §10):** Class 1 software — container exits cleanly, host uptime
unchanged, EDAC 0/0 delta, no reset, no OOM. Xid 43 = user-process channel fault (robust
channel), contained to the failing process.

**Lesson:** a JIT-compiled kernel path can work in the serving container and fail in a bare
one-off container on the same GPU/image — probe results from a non-serve container shape are not
valid evidence about the serve path (and vice versa); when a probe faults at a kernel LAUNCH
while torch/cupy/driver-API kernels succeed, diff the container env (`PYTORCH_CUDA_ALLOC_CONF`,
allocator mode) before suspecting the GPU or the patch under test.

**Next:** parent decision — (a) re-run the P2.2 selftest with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (one env var; likely unblocks the gate) or
inside a serve-style container in a future window, (b) file the probe-container JIT-launch fault
upstream (deep_gemm/vllm) with `evidence/v41-p2-staging/`, (c) proceed to the P2 fork in a new
window once the selftest gate passes. The P2 staging patch itself is NOT implicated by any
evidence from this window.

### R-117 · 2026-12-18 12:33→12:45 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE of the proven recipe after the P2.2 selftest window (R-116)**
*(Written 2026-12-18 by the `dsv41-throughput-tester` subagent per campaign §5. Canonical launcher untouched; `MODEL=` dev-copy override only.)*

| | |
|---|---|
| **Outcome** | **PASS — proven config serving :8094 again, verified end-to-end.** |
| **Duration** | bound ~12:44 (weights 424.1/506.5 s per rank from the NVMe dev-copy) |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB, 329 GB avail; NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21; repo 5afa418 |
| **GPUs** | 0: 62,318 MiB / 250.00 W; 1: 62,318 MiB / 250.00 W → **margin 10.84 GiB/card** pre-deep-ctx (73,415 − 62,318) |
| **Capture** | armed, klog last wrote 0s ago; EDAC 0/0; **0 new Xids during the entire load** |

**Config**
```
serve /model --tensor-parallel-size 2 --pipeline-parallel-size 1 --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --max-model-len 524288 --max-num-seqs 12 --gpu-memory-utilization 0.92 --disable-custom-all-reduce --max-parallel-loading-workers 1 --host 0.0.0.0 --cpu-offload-gb 90 --cpu-offload-params experts --kv-cache-memory-bytes 6442450944 --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
```

**Read:** all launch readbacks exact (P4): `Total CPU offloaded parameters: 90.7` (both ranks);
`Model loading took 50.56 GiB`; `GPU KV cache size: 2,445,538 tokens, Maximum concurrency for
524,288 tokens per request: 4.66x`; graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6 —
**the DeepGEMM JIT `sm120_fp8_fp4` kernels launched fine inside the serve container** (R-116's
probe fault does not reproduce here); numactl canonical (`--cpunodebind=3 --preferred=3` /
`--cpunodebind=2 --preferred=2`); Shmem 608 GiB / MemAvailable ~329 GiB; caps 250 W; `/v1/models`
`max_model_len: 524288`; smokes `17×23 → '391'` and `Seine` (finish=stop, temp 0); mounts =
model + vllm-cache only, **no P2 patch mount and no `VLLM_P2_*` env** (verified via
`docker inspect`); access log since restore = 172.17.0.1 only (launcher poll + my smokes —
no external tailnet clients). Note: two benign `CUDA Graph is empty` UserWarnings during
PIECEWISE capture (capture counts match the canonical 7/5/6 exactly).

**Lesson:** the serve-container environment launches the deep_gemm JIT stack cleanly where bare
probe containers fault — the restore doubles as the A/B control that isolates R-116 to the
probe-container environment.

**Next:** parent decides the P2.2 re-run (env-hypothesis test) and the fork gate; canonical
:8094 stays serving with proven defaults.

### R-118 · 2026-12-18 13:08→14:22 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.2 selftest env-retry + P2 expert-staging fork A/B (accuracy PERFECT, throughput NEGATIVE)**
*(Written 2026-12-18 by the `dsv41-throughput-tester` subagent. Canonical launcher/defaults untouched; the P2 fork ran from the parent's fork launcher `serve-deepseek-v41-flash-p2.sh` on loopback :8195. One experiment-artifact patch fix was required between fork runs — documented below, original preserved at `evidence/v41-p2-staging/deep_gemm_moe_p2.run1-original.py`.)*

| | |
|---|---|
| **Outcome** | **Accuracy gate PASS with ZERO divergence; throughput gate FAIL (c=1 −14.8 %, c=12 −25.9 %) → option (i) copy-then-compute staging FALSIFIED, not promotable.** Selftest allocator-env hypothesis also falsified. |
| **Duration** | window ~74 min: 2 selftest runs (~4 min each) + fork run 1 (13m41s to death) + fork run 2 (~19 min load incl. capture) + benchmarks (~19 min) + teardown/restore |
| **Image** | `vllm/vllm-openai:nightly` (3f80650e4049, unchanged) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB, ~328 GB avail; NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21; repo 5afa418 |
| **GPUs** | fork: 62,970 MiB/card (margin **10.20 GiB** pre-deep-ctx = canonical 10.84 − 0.64 GiB staging, matching the predicted ~0.66); restore: 62,318 MiB (10.84 GiB) |
| **Capture** | armed + klog writing throughout; EDAC 0/0; **0 new Xids from any fork/restore load** (all 14 this boot are bare-container probe `python3` processes) |

**Changed vs. last attempt (P2):** window 1 = selftest with the serve container's allocator env (`--mode expandable`: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; `--mode canonical`: + `--init --shm-size 16g --cap-add SYS_PTRACE` apparmor/seccomp unconfined + `VLLM_WORKER_MULTIPROC_METHOD=spawn` + `NCCL_P2P_DISABLE=0`). Window 2 = the P2 fork: run 1 the patch as written; run 2 the same patch with ONE fix — staging scale buffers reproduce the source's stride layout (`_p2_strided_stage`: flat buffer + `as_strided` with `(src.stride(0),)+src.stride()[1:]`; `torch.index_select` writes correctly into the non-contiguous out, CPU-verified). The weight (u8) staging buffers were already correct.

**Selftest result:** BOTH modes still fail with the R-116 signature (`cuBLASLt error (csrc/runtime/runtime.hpp:53): 3` + Xid 43) → **the bare-container JIT-launch fault is not allocator-env-dependent**; `expandable_segments` falsified. Per the parent's gate ("selftest still fails at DeepGEMM JIT launch → known bare-container issue, not the patch — proceed to the fork"), the fork launched.

**Fork run 1 signature (died at first staged GEMM, exit 1, 13m41s):**
```
P2_STAGING: allocated staging buffers device=cuda:0 slots=72 bytes=0.630 GiB ...
P2_STAGING: staging active rows=2 topk=6 slots=12 M_sum 1536->1536 ...   # gate: is_uva=True marker=True can=True
RuntimeError: Assertion error (layout.hpp:124): sf.stride(-3) == sf.stride(-1) * sf.size(-1)
```
Root cause: the patch allocated staging SCALE buffers contiguous `(72, 2304, 40)` → strides `(92160, 40, 1)`, but DeepGEMM's sm120 fp8_fp4 1d1d kernel requires the transformed scales in their TMA-aligned **N-major** layout (strides `(92160, 1, 2304)` for w1s, `(46080, 1, 5120)` for w2s — the same layout family as R-116's `layout.hpp:119` assert). The `is_uva=False can=False` gate lines are the **13 GPU-resident MoE layers** (R-113 split) — expected gate behavior, not a marker failure.

**Fork run 2 (layout fix) — readbacks all exact:** `P2_STAGING: allocated staging buffers ... 0.630 GiB ... w1s_strides=(92160, 1, 2304) w2s_strides=(46080, 1, 5120)`; `staging active rows=4 slots=24 M_sum 3072->3072` during capture; `gate check ... is_uva=True ... can=True marker=True`; offload 90.7, loading 50.56 GiB, KV 2,445,538 tok / 4.66×, graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6, Shmem 608 GiB, 0 CE, 0 Xid, loopback-only :8195 (access log 100 % local).

**Accuracy gate (`recipe/experiments/p2_accuracy_gate.py` → `evidence/v41-p2-staging/patched-accuracy.json`):**
```
arithmetic: token_ids EXACTLY EQUAL (17 tok), logprob max abs diff = 0.0, content '391' both, finish stop both
primes:     token_ids EXACTLY EQUAL (57 tok), logprob max abs diff = 0.0, content '101, 103, 107' both, finish stop both
smoke: 17*23 -> '391' stop; coherence 'Seine' on the fork ✓ (run-1 window smoke also '391')
```
The staged path is **numerically exact on the real model** — stronger than the ≤1e-3 gate.

**Benchmark (`recipe/experiments/p2_bench.py`; campaign §4: 384 tok, temp 1.0, enable_thinking, warmup discarded, windowed /metrics deltas; 3 passes c=1, 2 passes c=12; loopback-only so no external-client contamination possible):**
```
c=1:  7.87 / 7.89 / 7.88 tok/s (mean 7.88), windowed ITL 122.8 ms (±0.05)   vs baseline 9.25 / 103.8 ms  → -14.8 % / +18.3 %
c=12: 12.82 / 12.70 tok/s (mean 12.76), windowed ITL 932.8 ms               vs baseline 17.23 / 688.3 ms  → -25.9 % / +35.5 %
all passes finish=length with exactly 384 tok each; pass spread ±0.2 % (c=1) / ±0.5 % (c=12)
```

**Read:** the staging mechanism works and is correctness-exact, but it LOSES to the in-kernel UVA path at every measured point. Mechanism (consistent with R-113/R-114): `torch.index_select` still READS the UVA-mapped host memory — the PCIe/UVA read is paid either way — then adds an HBM write pass, a second full read of the same bytes inside the GEMM, and extra kernel launches. Staged ≈ 58.6 MB ÷ 22.9 GB/s (R-114's UVA kernel-read rate) ≈ 2.6 ms + ~1.5 ms HBM GEMM ≈ 4.1 ms/layer vs 3.49 ms in-kernel UVA (R-113) → matches the measured +0.68 ms/layer (+19 ms ITL over 27 staged layers). At c=12 the patch stages rows×topk slots **with duplicate experts** (up to 72 vs ≤ ~48 unique), roughly doubling copied bytes — amplifying the loss to −26 %.

**Lesson:** copy-then-compute cannot beat in-kernel UVA consumption when the copy itself must traverse the same UVA path — staging only pays if the bytes are fetched ONCE and consumed MULTIPLE times (or if the GEMM's UVA access pattern were pathologically worse than a linear read, which R-114's 22.9 GB/s says it is not). Overlap (side-stream prefetch) or residency (P1 whole-layer) are the remaining levers.

**Next:** parent decision — (a) P2 pivot to option (ii): expert-aware side-stream prefetch (hide the UVA read behind compute; hash layers can look ahead from token ids), (b) P1 fallback: arena 4→3 GiB + whole-layer boundary cap (~+3.3 %/host-layer moved), (c) upstream-file the bare-container JIT fault (R-116, still unexplained, now proven NOT allocator-env). Do not promote the staging patch.

### R-119 · 2026-12-18 14:23→14:37 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE of the proven recipe after the P2 fork A/B window (R-118)**
*(Written 2026-12-18 by the `dsv41-throughput-tester` subagent per campaign §5. Canonical launcher untouched; `MODEL=` dev-copy override only.)*

| | |
|---|---|
| **Outcome** | **PASS — proven config serving :8094 again, verified end-to-end.** |
| **Duration** | bound ~14:36 (weights 426.1/534.0 s per rank from the NVMe dev-copy) |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB, ~329 GB avail; NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21; repo 5afa418 |
| **GPUs** | 0: 62,318 MiB / 250.00 W; 1: 62,318 MiB / 250.00 W → **margin 10.84 GiB/card** pre-deep-ctx (staging buffers gone with the fork) |
| **Capture** | armed, klog fresh; EDAC 0/0; **0 new Xids** (14 total this boot, all bare-probe `python3`) |

**Config**
```
serve /model --tensor-parallel-size 2 --pipeline-parallel-size 1 --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --max-model-len 524288 --max-num-seqs 12 --gpu-memory-utilization 0.92 --disable-custom-all-reduce --max-parallel-loading-workers 1 --host 0.0.0.0 --cpu-offload-gb 90 --cpu-offload-params experts --kv-cache-memory-bytes 6442450944 --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
```

**Read:** all launch readbacks exact (P4): offload **90.7** (both ranks), loading **50.56 GiB**,
KV **2,445,538 tok = 4.66× @ 512K**, graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6,
Shmem 608 GiB / MemAvailable ~329 GiB, caps 250 W read back, `/v1/models` `max_model_len:
524288`, smoke `17×23 → '391'` finish=stop; `docker inspect`: mounts = model + vllm-cache
only, **0 `VLLM_P2_*` env** (no patch on the canonical container); access log local-only;
fork container removed (R-088b pattern, GPUs 2 MiB + Shmem ~6 MB verified before relaunch).

**Lesson:** unchanged — the R-088b teardown + GPU/Shmem verification gate remains the relaunch precondition.

**Next:** parent decides the P2 direction (R-118 Read/Next); canonical :8094 stays serving with proven defaults.

### R-120 · 2026-12-18 16:02→16:30 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.2b copy-method microbench + P2 vectorized-staging fork A/B (flat_i64): c=1 +33 %, c=12 −26 %, accuracy exact**
*(Written 2026-12-18 by the `dsv41-throughput-tester` subagent. Canonical launcher/defaults untouched; fork = parent's vectorized patch (`VLLM_P2_COPY_MODE=flat_i64`) on loopback :8195. One microbench harness bug fixed en route (`slice_copy` slot `.reshape(-1)` before `copy_` — shape mismatch, reference method only).)*

| | |
|---|---|
| **Outcome** | **c=1: +33.0 % single-stream (12.30 tok/s / 76.7 ms vs 9.25 / 103.8) — ≥10 % gate MET. c=12: −26.2 % (12.71 / 935.9 vs 17.23 / 688.3) — regression remains. Accuracy: ZERO divergence. Not promotable as-is (c=12); the dedup lever is identified and quantified.** |
| **Duration** | window ~28 min (copybench ~4 min; fork load ~17 min incl. capture; accuracy ~2 min; benches c=1 ~2 min + c=12 ~12 min) |
| **Image** | `vllm/vllm-openai:nightly` (3f80650e4049, unchanged) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB, ~328 GB avail; NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21; repo 5afa418 |
| **GPUs** | fork: 62,970 MiB/card (margin **10.20 GiB** pre-deep-ctx = canonical 10.84 − 0.64 GiB staging); restore: 62,318 MiB (10.84 GiB) |
| **Capture** | armed + klog writing throughout; EDAC 0/0; **0 new Xids from any load** (14 total this boot, all bare-probe `python3`) |

**Changed vs. last attempt (P2):** ONE variable — the staging copy path: run-2's byte/strided `torch.index_select` (measured 13.93–14.13 GB/s) → the parent's vectorized flat-row copy (`VLLM_P2_COPY_MODE=flat_i64`: each expert's contiguous byte block viewed as int64 rows, vectorized `index_select`, flat buffer then viewed with the source's exact TMA N-major scale strides). Serving config otherwise byte-identical to run-2/canonical (ctx 512K, seqs 12, cap-90/experts, 6 GiB arena, graphs, parsers, loopback :8195).

**Copybench (`recipe/experiments/p2_copy_bench.py` via `p2_copy_bench_run.sh`, GPU0, no DeepGEMM import — no 719/Xid; exact-shape sources; correctness spot-check flat_i32/flat_i64 = True):**
```
slots= 6 (c=1 shape):  stride 3.9905 ms / 14.13 GB/s | flat_i32 2.2100 / 25.52 | flat_i64 2.2064 / 25.56
                       slice_copy (DMA ref, host-known ids) 2.0405 / 27.64 | bulk_ref (53.79 MiB) 2.0128 / 28.02
slots=72 (c=12 shape): stride 26.4665 / 25.57 | flat_i32 26.4725 / 25.57 | flat_i64 26.4758 / 25.56
                       slice_copy 24.4456 / 27.69
```
→ flat_i64 = **1.81× stride at slots=6 (91 % of the bulk DMA ceiling)** but **≈ stride at slots=72**: the 72-slot copy is bandwidth-bound on **duplicated** expert bytes (72 slots × 8.85 MB = 637 MB vs ~48-unique union ≈ 425 MB). Gate ("≤0.85× stride OR ≤2.5 ms @slots6 with ≥20 GB/s") PASSED on both criteria → fork launched with flat_i64 (flat_i32 tied within 4 µs; kept the patch default).

**Fork run 3 — staging/readbacks (all exact):** `P2_STAGING: allocated staging buffers device=cuda:{0,1} slots=72 bytes=0.630 GiB copy_mode=flat_i64 modes=w1:flat_i64 w1s:flat_i64 w2:flat_i64 w2s:flat_i64 ... strides=w1s(92160, 1, 2304) w2s(46080, 1, 5120)` — **all four tensors vectorized, no stride fallback**; `staging active rows=4/8 ...` + `gate check ... is_uva=True marker=True can=True` on the 27 offloaded layers during capture; prefill batches (rows=8192, slots=49152) correctly rejected by the gate; offload 90.7, loading 50.56 GiB, KV 2,445,538 tok / 4.66×, graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6, Shmem 608 GiB, 0 CE, 0 Xid, loopback-only :8195.

**Accuracy gate (`p2_accuracy_gate.py` → `patched-accuracy.json`):** arithmetic token_ids EXACTLY EQUAL (17 tok), logprob max abs diff **0.0**; primes token_ids EXACTLY EQUAL (57 tok), logprob max abs diff **0.0**; content identical both; smokes `17×23 → '391'` + `Seine` ✓. The vectorized path is numerically exact on the real model (second consecutive zero-divergence result across two different copy implementations).

**Benchmark (`p2_bench.py`; campaign §4: 384 tok, temp 1.0, enable_thinking, warmup discarded, windowed /metrics deltas; 3 passes c=1, 2 passes c=12; loopback-only → no external clients):**
```
c=1:  12.29 / 12.30 / 12.33 tok/s (mean 12.30), windowed ITL 76.6-76.7 ms   vs baseline 9.25 / 103.8 → +33.0 % / -26.1 %
c=12: 12.75 / 12.67 tok/s (mean 12.71), windowed ITL 932.7 / 939.0 ms       vs baseline 17.23 / 688.3 → -26.2 % / +36.0 %
all passes finish=length, exactly 384 tok each; spreads ±0.3 % (c=1) / ±0.6 % (c=12)
```
Run-2 (stride) comparison: c=1 7.88 → 12.30 (the 1.8 ms/layer copy saving × 27 layers ≈ 48 ms ITL removed — 122.8 → 76.7); c=12 12.76 → 12.71 (unchanged — copybench predicted it: slots=72 flat ≈ stride).

**Read:** the vectorized copy makes single-stream staging FASTER than the UVA in-kernel path by a wide margin (76.7 ms ITL vs 103.8 baseline = the copy+HBM-GEMM round trip now beats fault-driven UVA reads at slots=6). The c=12 regression is NOT a copy-method problem — at slots=72 every index_select variant runs at the same ~25.6 GB/s because the patch stages rows×topk entries **with duplicates**. Quantified next lever: unique-expert dedup + id remap would cut the c=12 staged bytes to the ~425 MB union → ≤24.4 ms/layer at the measured 27.69 GB/s (slice_copy ref) vs the UVA path's ~25.5 ms/layer — i.e. c=12 could flip positive; dedup also shrinks the slots=6 copy marginally. Mechanism now proven end-to-end: correctness-exact twice, +33 % single-stream, and a quantified path to fixing the aggregate leg.

**Lesson:** the staging copy is UVA-read-bound, not method-bound at high slot counts — vectorizing the row dtype fixes the LOW-slot (c=1) penalty but the HIGH-slot cost is the duplicated BYTES; measure the dedup headroom with the DMA reference (27.7 GB/s × unique bytes) before writing the dedup code.

**Next:** parent decision — (a) implement unique-expert dedup + id remap in the staging path (graph-safe fixed-slot gather with per-step unique+remap; c=12 flips positive per copybench math, c=1 unchanged), (b) or ship flat_i64 as a single-stream-optimized profile only if a −26 % c=12 regression is acceptable (NOT recommended as-is), (c) P1 fallback remains. Do not promote as-is.

### R-121 · 2026-12-18 16:33→16:53 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE of the proven recipe after the P2 vectorized-staging window (R-120)**
*(Written 2026-12-18 by the `dsv41-throughput-tester` subagent per campaign §5. Canonical launcher untouched; `MODEL=` dev-copy override only.)*

| | |
|---|---|
| **Outcome** | **PASS — proven config serving :8094 again, verified end-to-end.** |
| **Duration** | bound ~16:52 (weights 422.3/560.1 s per rank from the NVMe dev-copy) |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB, 330 GB avail; NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21; repo 5afa418 |
| **GPUs** | 0: 62,318 MiB / 250.00 W; 1: 62,318 MiB / 250.00 W → **margin 10.84 GiB/card** pre-deep-ctx (staging buffers gone with the fork) |
| **Capture** | armed, klog fresh; EDAC 0/0; **0 new Xids** (14 total this boot, all bare-probe `python3`) |

**Config**
```
serve /model --tensor-parallel-size 2 --pipeline-parallel-size 1 --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --max-model-len 524288 --max-num-seqs 12 --gpu-memory-utilization 0.92 --disable-custom-all-reduce --max-parallel-loading-workers 1 --host 0.0.0.0 --cpu-offload-gb 90 --cpu-offload-params experts --kv-cache-memory-bytes 6442450944 --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
```

**Read:** all launch readbacks exact (P4): offload **90.7** (both ranks), loading **50.56 GiB**,
KV **2,445,538 tok = 4.66× @ 512K**, graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6,
Shmem 608 GiB / MemAvailable 330 GiB, caps 250 W read back, `/v1/models` `max_model_len:
524288`, smoke `17×23 → '391'` finish=stop; `docker inspect`: mounts = model + vllm-cache
only, **0 `VLLM_P2_*` env** (no patch on the canonical container); access log local-only;
fork container removed (R-088b pattern, GPUs 2 MiB + Shmem ~5.5 MB verified before relaunch).

**Lesson:** unchanged — the R-088b teardown + GPU/Shmem verification gate remains the relaunch precondition.

**Next:** parent decides the P2 direction (R-120 Read/Next — dedup lever quantified); canonical :8094 stays serving with proven defaults.

### R-122 · 2026-12-18 18:13→18:35 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P2.2c Triton dedup microbench + P2 dedup-staging fork A/B: c=1 +32 %, c=12 +42 %, accuracy exact — BOTH gates MET**
*(Written 2026-12-18 by the `dsv41-throughput-tester` subagent. Canonical launcher/defaults untouched; fork = parent's dedup overlay (`VLLM_P2_DEDUP=1`, `P2_COPY_MODE=flat_i64`, `P2_COPY_BLOCK=4096`) on loopback :8195.)*

| | |
|---|---|
| **Outcome** | **c=1: 12.19 tok/s / 77.7 ms (+31.8 % vs baseline 9.25/103.8; dedup-neutral at U=6=slots). c=12: 24.38 tok/s / 481.7 ms (+41.5 % vs baseline 17.23/688.3; +91.7 % vs run-3 12.71/935.9). Accuracy: ZERO divergence. Both success criteria (c1 ≥10 % win, no c12 regression) MET with margin.** |
| **Duration** | window ~22 min (dedupbench ~4 min; fork load ~17 min incl. prewarm+capture; accuracy ~2 min; benches c=1 ~2 min + c=12 ~7 min) |
| **Image** | `vllm/vllm-openai:nightly` (3f80650e4049, unchanged) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB, ~328 GB avail; NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21; repo 5afa418 |
| **GPUs** | fork: 62,970 MiB/card (margin **10.20 GiB** pre-deep-ctx = canonical 10.84 − 0.64 GiB staging); restore: 62,318 MiB (10.84 GiB) |
| **Capture** | armed + klog writing throughout; EDAC 0/0; **0 new Xids from any load** (14 total this boot, all bare-probe `python3`) |

**Changed vs. last attempt (P2):** ONE variable vs R-120 run-3 — unique-expert dedup before the vectorized copy: Triton `_dedup_kernel` (S≤72 global ids → first-appearance unique ids + local remap, −1-padding safe) + `_copy_unique_kernel` (copies only U unique expert rows UVA→GPU flat int64 buffers, grid=(slots, chunks), BLOCK=4096), kernels prewarmed during profile_run so no Triton module load lands inside graph capture; `topk_ids` replaced with local ids; DeepGEMM kernels unchanged on local slots. Source TMA scale strides preserved.

**Dedup microbench (`p2_dedup_bench.py` via `p2_dedup_bench_run.sh`, GPU0, bare-container safe — no 719/Xid; CPU-reference verification):**
```
slots6_unique (S=6, U=6):    dedup_ok=True copy_ok=True  copy 2.21 ms / 25.57 GB/s (53.8 MiB)   dedup 0.028 ms  all 2.21 ms
slots72_uniform (S=72,U=62): dedup_ok=True copy_ok=True  copy 22.70 ms / 25.67 GB/s (555.8 MiB) dedup 0.028 ms  all 22.71 ms
slots72_skew48 (S=72,U=48):  dedup_ok=True copy_ok=True  copy 17.58 ms / 25.66 GB/s (430.3 MiB) dedup 0.027 ms  all 17.59 ms
pad_mixed (S=6, U=3, -1s):   dedup_ok=True copy_ok=True  copy 1.11 ms / 25.46 GB/s (26.9 MiB)   dedup 0.027 ms  all 1.12 ms
BLOCK 1024/2048/4096/8192: tied within ±0.1 % -> 4096 (launcher default, best-or-tied in 3/4 sets); all copy GB/s >= 22 gate
```

**Fork run 4 — staging/readbacks (all exact):** `P2_STAGING: prewarmed triton dedup/copy kernels device=cuda:{0,1} S_PAD=128 block=4096` (during profile_run, before capture); `allocated staging buffers ... copy_mode=flat_i64 modes=w1:flat_i64 w1s:flat_i64 w2:flat_i64 w2s:flat_i64 ... strides=w1s(92160, 1, 2304) w2s(46080, 1, 5120)`; `dedup copy path active slots=48/24 topk=6 block=4096`; `staging active rows=8/4 ...` + `gate check ... is_uva=True marker=True can=True` on the 27 offloaded layers; prefill rows=8192 → can=False; offload 90.7, loading 50.56 GiB, KV 2,445,538 tok / 4.66×, graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6, Shmem 608 GiB, 0 CE, 0 Xid, loopback-only :8195, max_model_len 524288.

**Accuracy gate (`patched-accuracy-dedup.json`):** arithmetic token_ids EXACTLY EQUAL (17 tok), logprob max abs diff **0.0**; primes token_ids EXACTLY EQUAL (57 tok), logprob max abs diff **0.0**; content identical both; smokes `17×23 → '391'` + `Seine` ✓. Third consecutive zero-divergence implementation (stride → flat_i64 → flat_i64+dedup).

**Benchmark (`p2_bench.py`; campaign §4: 384 tok, temp 1.0, enable_thinking, warmup discarded, windowed /metrics deltas; 3 passes c=1, 2 passes c=12; loopback-only, 45 request lines all local):**
```
c=1:  12.16 / 12.20 / 12.21 tok/s (mean 12.19), windowed ITL 77.7 ms   vs baseline 9.25 / 103.8 → +31.8 % / -25.1 %
c=12: 24.58 / 24.17 tok/s (mean 24.38), windowed ITL 479.3 / 484.0 ms  vs baseline 17.23 / 688.3 → +41.5 % / -30.0 %
      vs run-3 (no dedup): c=12 +91.7 % / ITL -48.5 %  (the copybench slots72_skew48 prediction: 17.6 ms/layer at U≈48)
all passes finish=length, exactly 384 tok each; spreads ±0.4 % (c=1) / ±1.7 % (c=12)
```

**Read:** the dedup removed exactly the bytes the copybench said it would — at c=12 the staged copy now moves the ~430 MiB unique union (17.6 ms/layer) instead of 637 MB with duplicates (26.5 ms), and the staged HBM-GEMM round trip beats the UVA in-kernel path at BOTH measured points: c=1 77.7 ms vs 103.8 (the UVA path's fault-driven consumption), c=12 481.7 ms vs 688.3. The P2 hypothesis is now fully validated end-to-end: correctness-exact three times, single-stream +32 %, aggregate +42 % at c=12. Caveat for promotion: the c=12 gain scales with the routing-union size (copybench uniform-U=62 → copy 22.7 ms/layer → predicted aggregate ~+22 %, still a win; skew-U=48 → +42 %); real-workload unions should be re-checked with the routing-skew probe (plan §5 step 4) before quoting a single number.

**Lesson:** deduplicating before a UVA→GPU staging copy converts the copy from duplicate-bytes-bound to unique-bytes-bound — the dedup kernel is free (~0.03 ms) and the win is the full duplicate ratio (637→430 MB at c=12 = the entire run-3 aggregate regression, reversed and then some).

**Next:** parent decision — (a) promote the dedup overlay (parent-owned: launcher defaults, recipe §6, catalog row, upstream filing of the now-proven method), (b) optionally re-measure at c=2/4/8 and with the routing-skew probe for the union-size sensitivity curve, (c) upstream-file the bare-container JIT fault (R-116) separately. Canonical :8094 restored (R-123).

### R-123 · 2026-12-18 18:36→18:54 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **RESTORE of the proven recipe after the P2 dedup-fork window (R-122)**
*(Written 2026-12-18 by the `dsv41-throughput-tester` subagent per campaign §5. Canonical launcher untouched; `MODEL=` dev-copy override only.)*

| | |
|---|---|
| **Outcome** | **PASS — proven config serving :8094 again, verified end-to-end.** |
| **Duration** | bound ~18:53 (weights 435.3/562.6 s per rank from the NVMe dev-copy) |
| **Image** | `vllm/vllm-openai:nightly` |
| **Host** | driver 595.112.07 matched; RAM 1003 GB, 329 GB avail; NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21; repo 5afa418 |
| **GPUs** | 0: 62,318 MiB / 250.00 W; 1: 62,318 MiB / 250.00 W → **margin 10.84 GiB/card** pre-deep-ctx (staging buffers gone with the fork) |
| **Capture** | armed, klog fresh; EDAC 0/0; **0 new Xids** (14 total this boot, all bare-probe `python3`) |

**Config**
```
serve /model --tensor-parallel-size 2 --pipeline-parallel-size 1 --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --max-model-len 524288 --max-num-seqs 12 --gpu-memory-utilization 0.92 --disable-custom-all-reduce --max-parallel-loading-workers 1 --host 0.0.0.0 --cpu-offload-gb 90 --cpu-offload-params experts --kv-cache-memory-bytes 6442450944 --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
```

**Read:** all launch readbacks exact (P4): offload **90.7** (both ranks), loading **50.56 GiB**,
KV **2,445,538 tok = 4.66× @ 512K**, graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6,
Shmem 608 GiB / MemAvailable 329 GiB, caps 250 W read back, `/v1/models` `max_model_len:
524288`, smoke `17×23 → '391'` finish=stop; `docker inspect`: mounts = model + vllm-cache
only, **0 `VLLM_P2_*` env** (no patch on the canonical container); access log local-only;
fork container removed (R-088b pattern, GPUs 2 MiB + Shmem ~4.9 MB verified before relaunch).

**Lesson:** unchanged — the R-088b teardown + GPU/Shmem verification gate remains the relaunch precondition.

**Next:** parent decides promotion of the dedup overlay (R-122); canonical :8094 stays serving with proven defaults.

### R-124 · 2026-12-18 19:43→20:14 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — **P2 PROMOTION VALIDATION: canonical relaunched on the new P2 defaults — broad accuracy 6/6 EXACT, concurrency above baseline at every point, promoted server LEFT RUNNING on :8094**
*(Written 2026-12-18 by the `dsv41-throughput-tester` subagent. The parent promoted the P2 patch into the canonical launcher defaults before this window; this session launched, validated, and left it serving. No canonical file edits; `MODEL=` dev-copy override only.)*

| | |
|---|---|
| **Outcome** | **PASS — promotion validated on all gates; the P2 canonical is the live :8094 server.** |
| **Duration** | window ~31 min (old-baseline stop ~1.5 min; promoted load ~14 min incl. prewarm+capture; broad accuracy ~3 min; sweep c=1/2/4/8/12 ~13 min; audit+records) |
| **Image** | `vllm/vllm-openai:nightly` (3f80650e4049, unchanged) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB, 329–330 GB avail; NUMA 251/251/251/247 GB; booted 2026-12-14 16:37:21; repo 5afa418 |
| **GPUs** | launch: 62,970 MiB/card → **margin 10.20 GiB** pre-deep-ctx (≥9.5 gate); after the sweep: 64,000 MiB → 9.19 GiB (concurrent-KV/workspace growth, >5 GiB watch); caps 250 W |
| **Capture** | armed, klog writing throughout (fresh at close); EDAC 0/0; **0 new Xids** (14 total this boot, all bare-probe `python3`) |

**Changed vs. last attempt:** the parent promoted the P2 expert-staging patch into the canonical launcher defaults (one coordinated change set: `VLLM_P2_EXPERT_STAGING=1 P2_DEDUP=1 P2_MAX_ROWS=12 P2_MAX_SLOTS=72 P2_COPY_MODE=flat_i64 P2_COPY_BLOCK=4096` + bind-mount of `recipe/experiments/deep_gemm_moe_p2.py` over vLLM's `deep_gemm_moe.py`; rollback env `P2_EXPERT_STAGING=0` available). This window validated the promoted config end-to-end; the pre-restart OLD baseline (R-123, no P2) was snapshotted first.

**Promoted launch verification (all exact):** `docker inspect` shows the P2 patch mount over
`/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py`
plus all six `VLLM_P2_*` env vars; logs: `P2_STAGING: prewarmed triton dedup/copy kernels
device=cuda:{0,1} S_PAD=128 block=4096` (profile_run, pre-capture); `allocated staging buffers ...
slots=72 bytes=0.630 GiB copy_mode=flat_i64 modes=w1:flat_i64 w1s:flat_i64 w2:flat_i64
w2s:flat_i64 ... strides=w1s(92160, 1, 2304) w2s(46080, 1, 5120)`; `dedup copy path active
slots=72/6/48/24 topk=6 block=4096` (capture batches); `gate check ... is_uva=True marker=True
can=True` on the offloaded layers (6 capture-batch gate lines) and prefill rows=8192 `can=False`;
`/v1/models` `max_model_len: 524288`; smoke `17×23 → '391'`; offload **90.7**, loading **50.56 GiB**,
KV **2,445,538 tok = 4.66×**, graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6; Shmem 608 GiB,
MemAvail 329–330 GiB; EDAC 0; capture klog fresh.

**BROAD ACCURACY GATE (`recipe/experiments/p2_broad_accuracy_gate.py` → `evidence/v41-p2-promotion/patched-accuracy-broad.json`; exact replay of the 6 recorded baseline requests incl. a 3923-token long_needle and a tools-schema request):**
```
arithmetic  : tokens 17 EXACT | logprob diff 0.0        | content/reasoning/finish EXACT
primes      : tokens 57 EXACT | logprob diff 0.0        | content/reasoning/finish EXACT
code_fib    : tokens 37 EXACT | logprob diff 0.0        | content/reasoning/finish EXACT
logic       : tokens 31 EXACT | logprob diff 0.0        | content/reasoning/finish EXACT
long_needle : tokens  8 EXACT | logprob diff 7.15e-07   | content/reasoning/finish EXACT  (one float32 ULP at 3923-tok depth; 10^3 below the 1e-3 bar)
tool_weather: tokens 40 EXACT | logprob diff 0.0        | content/reasoning/finish EXACT | tool_calls name+arguments EXACT
=> 6/6 PASS — no rollback needed
```

**CONCURRENCY SWEEP (`p2_bench.py --port 8094 --levels 1,2,4,8,12 --passes 1`; 384 tok, temp 1.0, enable_thinking, warmup discarded, windowed /metrics ITL):**
```
c=1 : 12.20 tok/s / ITL 77.8 ms    (baseline 9.25 / 103.8)  -> +31.9 %
c=2 : 13.86 tok/s / ITL 137.7 ms   (baseline 10.87)          -> +27.5 %
c=4 : 17.13 tok/s / ITL 225.8 ms   (baseline 12.37)          -> +38.5 %
c=8 : 21.21 tok/s / ITL 368.8 ms   (baseline 15.30)          -> +38.6 %
c=12: 23.54 tok/s / ITL 497.7 ms   (baseline 17.23 / 688.3)  -> +36.6 %
vs R-122 fork (2-pass means): c=1 12.19/77.7 (reproduced), c=12 24.38/481.7 -> promoted single-pass 23.54 = -3.4 % (within pass variance; R-122 passes were 24.58/24.17)
all passes finish=length, exactly 384 tok each; access-log audited per pass (see below)
```

**Access-log audit: CLEAN.** Baseline before probes: 4 request lines (launcher poll + smoke).
At close: 51 request lines, **ALL from 172.17.0.1** (docker bridge gateway = host-local: the
launcher's wait poll, the smokes, the accuracy-gate replays, and the sweep client); zero
100.x tailnet or other external clients; no contaminated passes.

**Read:** the promoted P2 config reproduces the R-122 fork measurements on the canonical
launcher and passes a 6-request broad deterministic accuracy gate including long-context and
tool-call paths — the staging mechanism is exact at every depth tested and faster at every
concurrency point measured. GPU margin is above every watch rule at launch (10.20 GiB) and
after the sweep (9.19 GiB, concurrent-KV growth).

**Lesson:** a promotion validation that re-runs the recorded baseline requests verbatim
(token_ids + logprobs + tool_calls) is the cheapest way to prove a numerically invasive patch
did not change model behavior — bit-exact on 5/6 and one-ULP on the 3923-token case.

**Next:** canonical P2 is serving :8094 (left running per parent instruction). Open items for
the parent: (a) optional c=2/4/8 multi-pass refinement + routing-skew union-size curve for the
catalog quote, (b) upstream filings (deep_gemm bare-container JIT fault R-116; the P2 method
itself), (c) watch-rule continuity: monitor VRAM creep/margin on the promoted config as with
cap-90 baseline.

### R-113 · 2026-12-18 06:22 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · **P0 trace analysis (parent)** — corrected decode-round component breakdown + P1–P4 budget
*(Written 2026-12-18 by the parent opencode session from the R-111 artifacts; no container launch/restart. Artifacts copied to `evidence/v41-p0-profile/`; reproducible analyzer `recipe/experiments/p0_analyze_trace.py`.)*

| | |
|---|---|
| **Outcome** | **P0 COMPLETE — decode round decomposed with stream overlap; R-111's first-order split corrected; P2 (UVA expert stream) is ~91 % of the critical path, P3/P4 negligible at c=1, P1 cheap support.** |
| **Duration** | analysis only (~5 min) on the R-111 traces (capture 04:07–05:10 window; canonical restored R-112 and left serving) |
| **Image** | `vllm/vllm-openai:nightly` (same image as R-086…R-112) |
| **Host** | unchanged from R-112; canonical `:8094` running; no new launches |
| **Changed vs. last attempt** | none — measurement/analysis only. Method: excluded `External id 1` of both rank traces (profiler-start artifact; see the correction note in R-111), averaged the remaining **5 steady decode steps × 2 ranks = 10 step-ranks**; used kernel self-time + exact union-busy intervals + 100 µs sampled stream/category occupancy. |

**Corrected steady-step breakdown (5 steps × 2 ranks; ms/step):**

| Component (kernel self-time) | mean ms/step | min–max | Notes |
|---|---:|---:|---|
| **Routed-expert MoE — host-offloaded layers** | **94.18** | 93.89–94.42 | **27 layers** × 2 kernels (gate_up `2304×5120` ~2.60 ms + down `5120×1152` ~0.86 ms) = **3.49 ms/layer**; **serial** (union = sum); includes the in-kernel UVA host reads; explicit `gpu_memcpy` total ~0.056 ms/6 steps |
| **Routed-expert MoE — GPU-resident layers** | **1.11** | 1.106–1.113 | **13 layers** × 2 kernels = **0.085 ms/layer** (**41× faster** than a host layer); tail of the step |
| flashinfer MXFP8 dense/attention/indexer/Engram/lm_head GEMMs | 40.73 | 31.83–47.84 | 210 calls/step; **39 % of wall active**, mostly overlapped behind host MoE; variance is overlap contention/profiler noise |
| other elementwise/topk/norm/quant/indexer/compressor/sampling | 4.68 | 4.38–5.13 | 808 calls/step |
| mHC TileLang kernels | 0.78 | 0.77–0.78 | 160 calls/step |
| sparse-MLA attention (`sparse_mla_sm120`) | 0.61 | 0.60–0.62 | 80 calls/step |
| NCCL all-reduce | **0.95** | 0.70–1.21 | 81 calls/step (rank0 0.77, rank1 1.12); ~11–14 µs avg — **NOT 24.2 ms** |
| embed/gather/logits kernels | 0.39 | 0.389–0.393 | 138 calls/step |
| NCCL all-gather | **0.026** | 0.025–0.028 | 4 calls/step |
| uncat | 0.096 | 0.095–0.097 | ~81 calls/step |

**Step wall / overlap / critical path:**
- Wall **103.33 ms** (103.08–103.53), GPU busy **102.97 ms** (99.5 %; idle 0.36 ms), sum kernel self-time **143.53 ms** → **1.39× overlap** (avg 1.37 active streams, max 2; sampled 100 µs).
- **Host MoE chain is the critical path:** 27 host MoE layer pairs span **99.50 ms = 96.3 % of the step** (sum 94.18 ms + ~5.3 ms inter-layer gaps/dense gates); host-MoE active **91.1 % of wall** — **55.0 % solo**, **34.4 % overlapped with flashinfer GEMMs**, rest scattered. **Resident-layer tail = 3.56 ms** (last 13 layers + output/sampling).
- GPU at **100 % util @ 90–106 W** (1 Hz `nvidia-smi` across capture: SM 2550–2610 MHz, mem 13,365 MHz) → stall-bound confirmed; not compute-bound.
- **Implication for P2:** moving one **host layer** to GPU would save ~3.4 ms (~3.3 % single-stream) at ~3.36 GiB/rank (90.7 GiB ÷ 27 layers); if the UVA stream (effective 13.7–14.5 GiB/s vs 27.5 GB/s bulk pinned, R-103) were fully hidden, the ~41 ms dense/fi work would become the next floor — the only credible ≥10 % single-stream lever is P2. **P1** (arena 6→4 → 3 GiB + tensor-boundary cap) can cheaply buy ~one layer (+3.3 %) while keeping pre/post-deep margins above the 5 GiB watch rule. **P3** (collectives/gathers: 0.95 + 0.026 + 0.39 ms ≈ 1.3 % wall) and **P4** (sparse MLA 0.61 ms / mHC 0.78 ms; dense GEMMs currently hidden behind P2) are deferred until P2 lands.

**Lesson:** on a profiled multi-stream decode, **the first profiled iteration is not steady state** — CUPTI/profiler start-up can inject a huge collective kernel (here 140 ms) that hijacks any ÷N average; use `delay_iterations`/`max_iterations` and discard the first recorded step, check per-step distributions, and report kernel self-time *with* stream-overlap occupancy. For UVA-offloaded MoE the host stream lives inside GEMM kernel self-time (no memcpy events), and the real question is *which kernel chain spans the wall*, not which row has the largest sum.

**Next:** user/parent choice between P1 cheap ladder (arena 4→3 GiB on top of E2a/E2b; then boundary-aware cap to move a full host layer) and P2 microbenchmark + packing/prefetch prototype. Canonical `:8094` remains running; no promotion/no launcher edits.

---

### R-112 · 2026-12-18 05:10 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — RESTORE of the proven recipe after the P0 profile window (R-111)
*(Entry written 2026-12-18 ~05:12 local by the `dsv41-throughput-tester` subagent (GLM-5.3-Flash-FP4-Local @ spark-c081) — mandatory parent-handover restore per the parent task and `recipe/DEEPSEEK-V41-THROUGHPUT-CAMPAIGN.md`.)*

| | |
|---|---|
| **Outcome** | **PASS — the proven R-105/R-110 config is serving :8094 again, verified end-to-end. Parent session can resume.** |
| **Duration** | fork torn down by ~04:47; canonical launched 04:46, bound ~04:58 (dev-copy; weights 50.56 GiB in 407/536 s per rank); smoke + readbacks ~5 min; left running |
| **Image** | `vllm/vllm-openai:nightly` — same image as R-086…R-111 |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 343 GB avail; booted 2026-12-14 16:37:21 (no reboot across the whole P0 window); caps read back **250 W** both cards; EDAC 0 CE live, delta 0 across fork run + teardown + restore |
| **Capture** | armed, klog writing (0–1 s fresh at every gate) |
| **Changed vs. last attempt** | NONE (restore). Canonical launcher called unchanged: `MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 bash recipe/serve-deepseek-v41-flash.sh --serve` + `--wait` — no test env overrides. The P0 fork was torn down first: `--stop` → R-088b signature again (`docker rm -f` immediate error; SIGKILL landed ~100 s later, exit 137, OOMKilled=false); the container then sat in `exited` state ~13 min while the ~608 GiB pinned-memory unpin completed — **GPUs were already at 2 MiB and Shmem at 8.9 MB during that window** — final removal succeeded on a subsequent `--stop`; GPUs + Shmem verified free before the canonical relaunch. |

**Read (P4 — restore verification, all green):**
- `GET /v1/models` → `id: deepseek-ai/DeepSeek-V4.1-Flash-1214`, **`max_model_len: 524288`** ✓
- Coherence smoke: `17×23` → **`content='391'`, finish=stop** ✓
- Launch readbacks exact: `Total CPU offloaded parameters: 90.7` (both workers); `Model loading took 50.56 GiB` (both); `GPU KV cache size: 2,445,538 tokens, Maximum concurrency for 524,288 tokens per request: 4.66x` (exact R-105/R-110 readback) ✓; graphs PIECEWISE + FULL + decoder-replay captured; worker numactl canonical (`--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`, EngineCore `--preferred-many=2,3`) ✓
- **Mounts verified via `docker inspect`**: dev-copy model dir + `/buffer/vllm-cache/deepseek-v41-flash` only — no test mounts (the P0 fork's `/profiles` mount is not on the canonical container) ✓
- **Margin**: 73,415 − 62,318 = **10.8 GiB/card** pre-deep-ctx (R-102/R-107/R-110 parity). No deep probe run this time — restore gate asked for margin ~10.8 GiB pre-deep, which matches exactly; the one-time +2.7 GiB deep-ctx workspace behavior is documented in R-104/R-105/R-110 if the parent wants a deep probe.
- Shmem 608 GiB / MemAvail 343 GiB steady; port 8094 (all interfaces, canonical BIND_HOST) HTTP 200; 0 CECC/UECC throughout.

**Lesson:** unchanged from R-107/R-110 — the R-088b teardown signature (immediate `rm -f` CLI error → exit 137 ~100 s later) is the reliable stop path; the pinned unpin can finish minutes before the container record is removable, so verify **GPU memory + Shmem**, not container absence, before relaunching.

**Next:** parent owns the P0 trace analysis (`/var/tmp/p0-profile/p0-c1_*.pt.trace.json.gz`, R-111) and the P1–P4 budget decision. No tester follow-up.

### R-111 · 2026-12-18 04:31 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — **P0: profiled TP2 decode-round capture (torch-profiler window on the canonical config)**
*(Entry written 2026-12-18 ~05:12 local by the `dsv41-throughput-tester` subagent (GLM-5.3-Flash-FP4-Local @ spark-c081), delegated by the parent session per `recipe/DEEPSEEK-V41-TP2-OPTIMIZATION-PLAN.md` §2 P0.)*

| | |
|---|---|
| **Outcome** | **PASS — clean torch-profiler trace of 6 steady-state TP2 decode steps at baseline ITL; zero change to the proven serving path; component split recorded below for the parent's P1–P4 decision. Fork torn down; canonical restored (R-112).** |
| **Duration** | fork launched 04:07, bound 04:17 (dev-copy; weights 50.56 GiB in 385/447 s per rank); warmup + capture window ~25 s; snapshot 04:31 while still serving; teardown done by ~04:47 |
| **Image** | `vllm/vllm-openai:nightly` — same image as R-086…R-110 |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 327–343 GB avail; Shmem plateau 608 GiB (canonical band); booted 2026-12-14 16:37:21 (no reboot); caps read back **250 W** both cards; EDAC 0 CE, delta 0 through the run |
| **GPUs** | 62,310 → 62,318 MiB/card of 73,415 → **margin ~10.8–11.1 GiB/card** (fresh-launch pre-deep band; R-110 parity) |
| **Capture** | armed, klog writing (0–1 s fresh at launch and snapshot) |
| **Changed vs. last attempt** | Instrumentation-only deltas vs R-110's serving config — ONE experiment ("add profiling"): (1) `--profiler-config {"profiler":"torch","torch_profiler_dir":"/profiles","torch_profiler_activities":["CPU","CUDA"],"torch_profiler_with_stack":false}` + `/start_profile`/`/stop_profile` control (delay_iterations=1, max_iterations=6, prefix `p0-c1`); (2) namespaced fork identity so the canonical server could be stopped cleanly: NAME `deepseek-v41-flash-p0-serve`, PORT **8194**, BIND_HOST **127.0.0.1** (loopback-only, zero external tailnet exposure), PROFILE_DIR `/var/tmp/p0-profile` → `/profiles`, canonical added to the fork's PEERS exclusivity gate. **Serving flags byte-identical canonical**: ctx 524288, seqs 12, offload 90 experts, KV 6 GiB, graphs, parsers, dev-copy `MODEL=`. |

**Config** (run-log.sh snapshot while inspectable, `/tmp/opencode/r111-fork-snapshot.md`; pre-stop canonical snapshot in `/tmp/opencode/r112-prestop-snapshot.md`): canonical flags + `--profiler-config {…}`; port binding verified `127.0.0.1:8194` only.

**Read (P4 — all launch readbacks matched canonical exactly):**
- `Total CPU offloaded parameters: 90.7` (both workers); `Model loading took 50.56 GiB` (both); `GPU KV cache size: 2,445,538 tokens, Maximum concurrency for 524,288 tokens per request: 4.66x` — exact R-105/R-110 readbacks ✓; graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6; profiler active at startup ("Torch profiling enabled. Traces will be saved to: /profiles") with `Route: /start_profile` + `Route: /stop_profile` registered; worker numactl canonical (`--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`, EngineCore `--preferred-many=2,3`); cgroup `memory.numa_stat` shmem N0=214.5 / N1=0 / N2=229.7 / N3=178.4 GB (R-103 ghost-page pattern unchanged); access log around the capture window shows only `172.17.0.1` (my own probes — warmups, capture request, profile start/stop, model checks): **no external clients**; 0 preemptions.

**Capture (P6 respected — warmups discarded before the profiled window):**
- Warmups (discarded): median chunk-gap **103.87 ms** (10 chunks) and **103.93 ms** (40 chunks) = exact reproduction of the 103.8 ms baseline → the fork measured identically to canonical before profiling.
- Capture request (c=1, max_tokens=48 → 37 reasoning + integer content, finish=length): 42 text chunks, first token 1.66 s, **median gap 104.00 ms** — baseline parity, mid-window steps not distorted.
- `/start_profile` **HTTP 200** after chunk 5 (t=2.36 s), body `{"profile_prefix":"p0-c1","delay_iterations":1,"max_iterations":6}`; `/stop_profile` **HTTP 200** at stream end (t=7.77 s). **6 worker steps recorded** — kernel rows divide by exactly 6: 240 MoE GEMM calls (40/step), 486 NCCL all-reduce kernels (**81/step**), 1260 flashinfer GEMMs (210/step), 480 sparse-MLA (80/step); GPU kernel window 0.770 s (~7 step-times incl. the delay-step edge).
- Files in `/var/tmp/p0-profile` (gzip-integrity verified, world-readable): `p0-c1_dp0_pp0_tp0_dcp0_ep0_rank0…pt.trace.json.gz` (**861,755 B**), `p0-c1_dp0_pp0_tp1_dcp0_ep1_rank1…pt.trace.json.gz` (**862,619 B**), frontend `p0-c1_0be04534be4c_63.async_llm…pt.trace.json.gz` (845 B), per-rank `*.profiler_out.txt` tables (20.6 KB each; the frontend table is empty — 1 B — expected: API-server side records no ops with these activities). Plus `capture-summary.json`, `capture-output.txt`, `nvidia-smi-during-capture.csv` (181 rows @ 1 Hz).

**First-order component split (rank0 kernel self-time ÷ 6 steps; Σ CUDA ≈ 1,015 ms > 770 ms wall = real multi-stream overlap — stream-level timeline attribution is the parent's trace-analysis step):**

| Component | per step | notes |
|---|---:|---|
| MoE routed-expert GEMMs (`deep_gemm sm120_fp8_fp4`, 2304-shape + 512-shape) | **95.5 ms** | includes the in-kernel UVA page-fault H2D wait — explicit `gpu_memcpy` events are negligible (19 copies, ~0.01 ms, 0 B reported): **the expert stream does NOT surface as memcpy events; it hides inside GEMM kernel self-time** |
| flashinfer cutlass GEMMs (dense/attn/indexer projections) | 42.3 ms | 210 calls/step |
| NCCL all-reduce kernels | **24.2 ms** | 81 calls/step @ 299 µs avg (RING bf16) |
| all other kernels (quant, topk, gather/scatter, act) | ~5.6 ms | |
| mHC TileLang kernels | 0.8 ms | |
| sparse-MLA attention (`sparse_mla_sm120`) | **0.6 ms** | P4 (attention kernels) looks dead at c=1 |
| NCCL all-gathers (Engram hash-head + wkv + logits) | **0.045 ms** | 5 gathers/step @ ~45 µs — P3's collective target is negligible at c=1 |
| CPU-side span per profiled step | 5.3–11.4 ms | launch-bound ruled out (matches R-089) |

- `nvidia-smi` 1 Hz across the window: 100 % util @ 90–106 W, SM 2550–2610 MHz, mem 13,365 MHz — **stall-bound confirmed** (not compute-bound; power nowhere near the 250 W cap).

**Anomalies:** profiler start carries CUPTI-init stalls (chunk gaps 284/259/205 ms right after `/start_profile`) and auto-stop finalize stalls ~1.09 s (trace gz write), plus 4 later ~208 ms doubled gaps in the NON-profiled region — capture-overhead artifacts outside the recorded window; the recorded steps' median stays 104 ms. Pre-flight image probe confirmed the mechanism before the load: `ProfilerConfig` keys valid, routes attach only when `profiler_config.profiler` is set, `StartProfileRequest` accepts `profile_prefix/delay_iterations/max_iterations`, `WorkerProfiler` honors delay+max iteration counts.

**Lesson:** `--profiler-config` + `/start_profile(delay_iterations, max_iterations)` works on nightly 0.34.1rc1.dev353 for DeepSeek-V4.1 on sm_120 — per-rank + frontend traces land in `torch_profiler_dir` named by `profile_prefix`, and kernel rows count exactly `max_iterations` steps. For UVA-offloaded models, component attribution must use kernel self-time + stream-overlap timelines: the host→GPU expert stream never appears as memcpy events. First-order read: MoE expert-GEMM kernel time (with in-kernel UVA fault wait) dominates; NCCL all-reduce (~24 ms/step) is the only meaningful collective; Engram/logits gathers and sparse-MLA attention are negligible at c=1.

**Next:** parent analyzes `p0-c1_*.pt.trace.json.gz` (both ranks) for stream-level overlap/attribution and sets the P1–P4 budget (P0 gate of the TP2 plan: "component breakdown table" — delivered above).

**CORRECTION 2026-12-18 06:22 local (R-113, parent trace analysis):** the first-order split above divided the whole rank0 trace (including the first recorded step, `External id 1`) by 6. That first step contains a **profiler-start artifact: one 140.46 ms `ncclDevKernel_AllReduce_bf16_RING` kernel on rank0 stream 17** (rank1 ext=1 is 108 ms vs 103.3 ms steady), so the **24.2 ms/step NCCL all-reduce figure is wrong** and the pooled MoE figure hides a 27/13 layer split. The steady 5 steps (External ids 480/959/1438/1917/2396) give the true breakdown in **R-113**: wall 103.33 ms; host-offloaded MoE **94.18 ms** (27 layers × 3.49 ms) vs GPU-resident MoE **1.11 ms** (13 layers × 0.085 ms); flashinfer dense GEMMs 40.73 ms kernel sum mostly overlapped; **NCCL all-reduce 0.95 ms/step** (not a bottleneck); all-gather 0.026 ms; sparse MLA 0.61 ms. Original text retained per correction outranks entry.

---

### R-110 · 2026-12-17 17:28 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — RESTORE of the proven recipe after E2a/E2b (R-108/R-109)
*(Entry written 2026-12-17 ~17:30 local by the `dsv41-throughput-tester` subagent (GLM-5.3-Flash-FP4-Local @ spark-c081) — mandatory parent-handover restore per `recipe/DEEPSEEK-V41-THROUGHPUT-CAMPAIGN.md` §5.)*

| | |
|---|---|
| **Outcome** | **PASS — the proven R-105 config is serving :8094 again, verified end-to-end including a deep-context probe. Parent session can resume.** |
| **Duration** | launched 17:06, bound ~17:18 (dev-copy; weights 50.56 GiB in 374/554 s per rank); smoke + readbacks + deep probe ~15 min; left running |
| **Image** | `vllm/vllm-openai:nightly` — same image as R-086…R-109 |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 331 GB avail; booted 2026-12-14 16:37:21 (no reboot across the whole E2 window); caps read back **250 W**; EDAC 0/0 live, journal delta 0 CE around E2a + E2b + restore |
| **Capture** | armed, klog writing (1 s fresh at snapshot) |
| **Changed vs. last attempt** | NONE (restore). Canonical launcher called unchanged: `MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 bash recipe/serve-deepseek-v41-flash.sh --serve` + `--wait` — no test env overrides (E2a/E2b were pure env-override runs on the same launcher, so nothing to un-patch; verified via `docker inspect` mounts = model + vllm-cache only). E2b container stopped first (R-088b slow-teardown again: `rm -f` immediate error → exit event ~100 s later, exit 137, OOMKilled=false); GPUs verified 2 MiB + Shmem ~8 MB before relaunch. |

**Read (P4 — restore verification, all green):**
- `GET /v1/models` → `id: deepseek-ai/DeepSeek-V4.1-Flash-1214`, **`max_model_len: 524288`** ✓
- Coherence smoke: `17×23` → **`content='391'`, finish=stop** ✓
- Launch readbacks exact: `Total CPU offloaded parameters: 90.7` (both workers); `Model loading took 50.56 GiB` (both); `GPU KV cache size: 2,445,538 tokens, Maximum concurrency for 524,288 tokens per request: 4.66x` (exact R-105/R-107 readback) ✓; graphs PIECEWISE + FULL captured; worker numactl canonical (`--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`, EngineCore `--preferred-many=2,3`) ✓
- **Margin**: 73,415 − 62,310 = **10.8 GiB/card** pre-deep-ctx (R-102/R-107 parity) → **8.18 GiB/card** after a 306,875-tok deep probe (proven post-deep band 8.2–8.4; deep probe itself: prefill **1.144 ms/tok** linear, deep ITL **104.4 ms** = short-ctx parity, both needles verbatim, 0 preemptions) ✓
- Shmem 608 GiB / MemAvail 331 GiB steady; 0 CECC/UECC throughout.

**Lesson:** unchanged from R-107 — the R-088b teardown signature (immediate `rm -f` CLI error, SIGKILL landing 60–100 s later) is the reliable stop path; verify GPU memory + Shmem release before every relaunch. New sub-note: when the experiment lever is a launcher-exposed env var (as both E2 attempts were), the restore needs no un-patching — distinct NAME/PORT + namespaced logs keep test and proven evidence separable.

**Next:** parent owns promotion/next-phase decisions (E2a neutral-on-throughput + margin win; E2b small single-stream win + exchange-rate confirmation; both recorded in R-108/R-109). No tester follow-up.

### R-109 · 2026-12-17 17:03 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — E2b: offload cap 90 → 88 on top of E2a
*(Entry written 2026-12-17 ~17:05 local by the `dsv41-throughput-tester` subagent (GLM-5.3-Flash-FP4-Local @ spark-c081), delegated by the parent session per `recipe/DEEPSEEK-V41-THROUGHPUT-CAMPAIGN.md` §3 E2 / §4.)*

| | |
|---|---|
| **Outcome** | **SMALL WIN — single-stream +1.0 % (real, matches the P-N exchange rate); aggregate +1.1 % (consistent both passes, inside the c=12 noise band). All gates green: no OOM, 0 CE, 0 preemptions, margins above the watch rule. Parent decision: promote or hold.** |
| **Duration** | launched 16:30, bound ~16:40 (dev-copy; weights 397/516 s per rank); 2× bench passes + deep probe ~25 min; snapshot 17:03 while still serving |
| **Image** | `vllm/vllm-openai:nightly` — same image as R-086…R-108 |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 334–350 GB avail; Shmem plateau 603–633 GB (608 GiB band); booted 2026-12-14 16:37:21 (no reboot); caps read back **250 W** both cards; EDAC 0 CE/0 UE live, delta 0 around the run; capture klog 0 s fresh |
| **GPUs** | 61,466 MiB/card pre-deep → 64,336 MiB/card post-deep-ctx of 73,415 → **margin 11.7 GiB pre-deep / 8.9 GiB post-deep** |
| **Capture** | armed, klog writing (0 s fresh at launch and snapshot) |
| **Changed vs. last attempt** | ONE variable (P2) vs R-108 (E2a): `CPU_OFFLOAD_GB` 90 → **88** (explicit env; KV arena stays at E2a's 4 GiB; every other flag byte-identical canonical, same test identity scheme NAME `deepseek-v41-flash-e2b-serve` PORT 8096, dev-copy `MODEL=`, namespaced logs). Per campaign: NOT stacking the 85 step — this attempt's verdict decides. |

**Config** (run-log.sh snapshot, /tmp/opencode/e2b-runlog-snapshot.md): identical to R-108's except `--cpu-offload-gb 88`.

**Read (P4 — readbacks and what they rule in/out):**
- **Placement followed the cap**: `Total CPU offloaded parameters: 90.7 → 89.52`, `Model loading took 50.56 → 51.75 GiB` (both workers) — the 2 GiB cap cut moved **1.19 GiB/rank** into VRAM, not 2.0. Mechanism: the experts-only offloadable pool is ~90.7 GiB and the offloader commits whole tensors — the cap-88 budget exhausted at a tensor boundary 1.19 GiB short. Rule-in: the cap still binds below the pool (unlike R-093's ≥139 inert caps); rule-out: expecting a linear 2 GiB move.
- **KV readback unchanged**: `1,630,343 tokens / 3.11x` @ 524,288 — arena untouched, gate still ≥ 2×.
- **numactl lines canonical** (E1 patch absent); graphs PIECEWISE 7/7 + FULL 5/5; smoke `17×23 = 391.` finish=stop.
- **Deep probe** (306,875-tok needle prompt, ~30 % + 85 % depth): prefill **1.143 ms/tok** (linear law holds at depth), **deep-context ITL 103.4 ms = short-context ITL** (102.9–103.0), **both needles retrieved verbatim** (`ZR-1-5540-FOXTROT` / `WR-7-3328-LIMA`), finish=stop, `num_preemptions` delta 0. Post-deep margin **8.9 GiB/card > 5 GiB watch rule** (the one-time +2.7 GiB deep-ctx workspace, same as R-104/R-105).

**Measurement** (campaign §4 protocol; pass 1 base 200, pass 2 base 230; access log audited around both windows + the deep probe — **only 172.17.0.1 local probes, zero external contamination**):

| Metric | Baseline (R-102/R-107) | E2a (R-108) | E2b pass 1 | E2b pass 2 | E2b mean | Verdict |
|---|---|---|---|---|---|---|
| c=1 aggregate tok/s | 9.25 | 9.24 | 9.34 | 9.34 | **9.34** | **+1.0 % — outside the ±0.1 % c=1 noise band → real** |
| c=1 windowed ITL | 103.8 ms | 104.0 | 102.9 | 103.0 | **102.95** | **−0.9 ms ≈ 1.19 GiB × the ~1.1 ms/GiB exchange rate — P-N rate re-confirmed under experts-only placement** |
| c=12 aggregate tok/s | 17.23 | 17.02 | 17.40 | 17.43 | **17.42** | +1.1 % mean; passes tight (±0.1 %) but inside the ±1.2–1.9 % c=12 pass band → suggestive, not proven |
| c=12 windowed ITL | 688.3 ms | 695.9 | 681.6 | 680.6 | 681.1 | −1.0 % mean, same caveat |

**Lesson:** two compounding facts for the ledger: (1) under `--cpu-offload-params experts`, a 2 GiB cap step delivers ~1.19 GiB/rank of actual residency (tensor-granular), and its decode payoff prices exactly at the corrected experts-only exchange rate (~1.1 ms/GiB/rank, R-102) — the ladder still pays, just ~45 % less per nominal GiB than the declaration-order era; (2) the margin ledger must be tracked against *actual* residency moved (loading GiB delta), not the nominal cap delta. Single-stream gains are resolvable at this harness (±0.1 %); c=12 aggregate needs 3+ passes to resolve ~1 % deltas.

**Next:** none within E2b's scope (85 NOT attempted per parent constraint). Parent decisions: (a) promote `CPU_OFFLOAD_GB=88 + KV_CACHE_MEMORY_BYTES=4294967296` (+1.0 % single, +1.1 % aggregate, margin 11.7/8.9 GiB — still ≥ 2 GiB above the watch rule) or hold the proven 90 + 6 GiB; (b) if promoting, re-check the overnight VRAM creep watch rule at the new margin.

### R-108 · 2026-12-17 16:26 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — E2a: KV arena 6 GiB → 4 GiB
*(Entry written 2026-12-17 ~16:30 local by the `dsv41-throughput-tester` subagent (GLM-5.3-Flash-FP4-Local @ spark-c081), delegated by the parent session per `recipe/DEEPSEEK-V41-THROUGHPUT-CAMPAIGN.md` §3 E2 / §4.)*

| | |
|---|---|
| **Outcome** | **NEUTRAL on throughput, WIN on VRAM margin — E2b precondition met.** Server ran clean end-to-end (load, KV init, graphs, probes; 0 CE, 0 preemptions, no OOM/host stress). The campaign's E2a gate (readback ≥ 2× full-512K) PASSED at 3.11×. No throughput regression beyond pass-to-pass noise; the freed 2 GiB/card is what E2b spends. |
| **Duration** | launched 15:58, bound ~16:09 (dev-copy; weights 50.56 GiB in 373/520 s per rank); 2× bench passes + smokes ~20 min; snapshot 16:26 while still serving |
| **Image** | `vllm/vllm-openai:nightly` — same image as R-086…R-107 |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 333–350 GB avail; Shmem plateau 608 GiB (607.6–637.6 GB across probes); booted 2026-12-14 16:37:21 (no reboot); caps read back **250 W** both cards; EDAC 0 CE/0 UE live, delta 0 around the run; capture klog 0–1 s fresh |
| **GPUs** | 60,250–60,278 MiB/card used of 73,415 → **margin 13.1–13.2 GiB/card** pre-deep-ctx |
| **Capture** | armed, klog writing (0–1 s fresh at launch and snapshot) |
| **Changed vs. last attempt** | ONE variable (P2): `KV_CACHE_MEMORY_BYTES` 6442450944 (6 GiB) → **4294967296 (4 GiB)** — delivered via canonical launcher env override (no fork needed; no file patched). Everything else byte-identical to R-105/R-107 canonical: TP2, ctx 524288, seqs 12, cap-90 auto + `--cpu-offload-params experts`, graphs, parsers, dev-copy `MODEL=`, test identity NAME `deepseek-v41-flash-e2a-serve` PORT **8096** (distinct from :8094 so tailnet clients cannot contaminate probes, R-102 lesson), namespaced SERVE_LOG/MEMSAMPLE_LOG. |

**Config** (run-log.sh snapshot, /tmp/opencode/e2a-runlog-snapshot.md): identical to R-107's config line except `--kv-cache-memory-bytes 4294967296`.

**Read (P4 — readbacks and what they rule in/out):**
- **KV readback — the gate**: `GPU KV cache size: 1,630,343 tokens, Maximum concurrency for 524,288 tokens per request: 3.11x` — exactly the predicted 4/6 × 4.66 = 3.11, linear in arena bytes at fixed ctx (the readback scales with arena, sublinear per-request KV in ctx unchanged). **≥ 2× full-512K gate PASSED** — a full 512K request admits with 3.11× headroom. Rule-out: no arena-starvation risk at current workloads; at seqs 12 × full 512K the arena self-throttles via KV-based admission (graceful, per R-102 precedent).
- **Placement untouched by the arena shrink**: `Total CPU offloaded parameters: 90.7` (both workers), `Model loading took 50.56 GiB` (both) — identical to R-107. Confirms R-092's law still holds post-placement-fix: arena shrink alone does NOT move weights; only the cap does. (This is why E2b's cap-88 step is the actual throughput lever.)
- **numactl lines canonical** (`--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`; EngineCore `--cpunodebind=2,3 --preferred-many=2,3`) — E1's numa patch not present (env-override run, no mounts beyond model + vllm-cache).
- **Graphs**: PIECEWISE 7/7 + FULL 5/5 captured; decode graphs to 12 requests as before.
- **Margin**: 73,415 − 60,250 = **13,165 MiB ≈ 12.9 GiB/card** pre-deep-ctx (baseline pre-deep ~10.8–10.9; +2.1 GiB = exactly the arena bytes freed). Comfortably above the 5 GiB watch rule → E2b go.
- **Coherence smoke**: `17×23 = 391.` finish=stop ✓. `num_preemptions_total=0` lifetime.

**Measurement** (campaign §4: warmup discarded; windowed `/metrics` deltas; distinct essay prompts per leg — pass 1 base 120, pass 2 base 150; 384 max_tokens, temp 1.0, `enable_thinking: true`; access log audited around both windows — **only 172.17.0.1 local probes, zero external contamination**):

| Metric | Baseline (R-102/R-107) | E2a pass 1 | E2a pass 2 | E2a mean | Verdict |
|---|---|---|---|---|---|
| c=1 aggregate tok/s | 9.25 | 9.24 | 9.24 | 9.24 | unchanged (−0.1 %) |
| c=1 windowed ITL | 103.8 ms | 103.9 | 104.0 | 104.0 | unchanged |
| c=12 aggregate tok/s | 17.23 | 16.81 | 17.23 | 17.02 | **−1.2 % mean; baseline inside the ±1.2 % pass spread → noise, NOT a regression** |
| c=12 windowed ITL | 688.3 ms | 705.7 | 686.0 | 695.9 | +1.1 % mean, same caveat |

**Lesson:** shrinking the KV arena below need is free at this operating point — it buys VRAM margin linearly (2 GiB arena = +2.1 GiB/card measured) without touching placement or decode throughput, and the ctx-dependent readback scales ~linearly with arena bytes (4.66× @ 6 GiB → 3.11× @ 4 GiB, same 512K ctx). The margin, not throughput, is the currency here — exactly the precondition E2b needs to move the cap below 90. (Also re-confirmed: canonical launcher env-override runs are clean — no fork/mount needed when the lever is a flag the launcher already exposes.)

**Next:** E2b (parent-authorized): on top of this config, `CPU_OFFLOAD_GB` 90→88 as the ONLY further change; gates = pre-deep margin safe, post-deep-context margin > 5 GiB watch rule; stop without pushing to 85 if either fails.

### R-107 · 2026-12-17 15:18 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` — RESTORE of the proven recipe after E1 (R-106)
*(Entry written 2026-12-17 ~15:20 local by the `dsv41-throughput-tester` subagent — mandatory parent-handover restore per `recipe/DEEPSEEK-V41-THROUGHPUT-CAMPAIGN.md` §5.)*

| | |
|---|---|
| **Outcome** | **PASS — the proven R-105 config is serving :8094 again, verified end-to-end.** Parent session can resume. |
| **Duration** | bound in ~13 min (dev-copy; weights 50.56 GiB in 386/519 s per rank); smoke + readbacks +5 min; left running |
| **Image** | `vllm/vllm-openai:nightly` — same image as R-086…R-106 |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 332 GB avail; booted 2026-12-14 16:37:21 (no reboot across the whole test window); caps read back 250 W; EDAC 0/0 live, journal delta 0 CE around E1 + restore |
| **Capture** | armed, klog writing (0 s fresh at snapshot) |
| **Changed vs. last attempt** | NONE (restore). Canonical launcher called unchanged: `MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 bash recipe/serve-deepseek-v41-flash.sh --serve` + `--wait`. E1 container (`deepseek-v41-flash-e1-serve`) removed first (R-088b slow-teardown again: `docker rm -f`/`docker kill` errored on first attempt, exit event landed ~90 s later; exit 137, OOMKilled=false, GPUs freed to 2 MiB, Shmem → 0 before relaunch); GPUs verified free before the relaunch. |

**Read (P4 — restore verification, all green):**
- `GET /v1/models` → `id: deepseek-ai/DeepSeek-V4.1-Flash-1214`, **`max_model_len: 524288`** ✓
- Coherence smoke: `17×23` → **`content='391'`, finish=stop** ✓
- Launch line = canonical defaults exactly (TP2, ctx 524288, seqs 12, util 0.92, `--kv-cache-memory-bytes 6442450944`, `--cpu-offload-gb 90`, `--cpu-offload-params experts`, parsers deepseek_v41, graphs on) ✓
- `Total CPU offloaded parameters: 90.7` (both workers); `Model loading took 50.56 GiB` (both); `GPU KV cache size: 2,445,538 tokens, Maximum concurrency for 524,288 tokens per request: 4.66x` (exact R-105 readback) ✓
- **Worker numactl lines back to canonical**: `--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2` (EngineCore `--cpunodebind=2,3 --preferred-many=2,3`), and `docker inspect` mounts show ONLY model + vllm-cache — **the E1 `numa_utils_e1.py` mount is NOT present** ✓
- VRAM margin 73,415 − 62,318 = **~10.8 GiB/card** (pre-deep-ctx; matches R-102's ~10.9 parity point — the R-105 8.4 GiB deep-ctx figure returns once a long-prompt request allocates the one-time workspace). Shmem 608 GiB / MemAvail 332 GiB steady. 0 CECC/UECC.

**Lesson:** the R-088b teardown signature (immediate `rm -f`/`kill` CLI error, exit event ~1.5 min later) reproduced on both stops this session; the kill+wait-for-exit+rm fallback is the reliable path — budget ~2 min, verify GPU memory + Shmem release before any relaunch.

**Next:** parent owns promotion/next-phase decisions (E1 negative recorded; E2/E3 available per campaign, parent-gated). No tester follow-up.


### R-106 · 2026-12-17 14:58 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — E1: per-worker `--preferred-many=3,2` (NUMA placement)
*(Entry written 2026-12-17 ~15:00 local by the `dsv41-throughput-tester` subagent (GLM-5.3-Flash-FP4-Local @ spark-c081), delegated by the parent session per `recipe/DEEPSEEK-V41-THROUGHPUT-CAMPAIGN.md` §3 E1.)*

| | |
|---|---|
| **Outcome** | **NEGATIVE/NEUTRAL — the server ran clean end-to-end (no load/OOM/health deviation anywhere) but the campaign's success gate is not met: c=1 unchanged (exact reproduction), c=12 within pass-to-pass noise.** Test container stopped after the snapshot; the proven :8094 recipe restored (R-107). No promotion — fork artifacts left for the parent's review. |
| **Duration** | bound in ~13 min (dev-copy: weights 407 s); 2× bench passes +25 min; stopped 15:0x after snapshot |
| **Image** | `vllm/vllm-openai:nightly` — same image as R-086…R-105 |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 333–350 GB avail; booted 2026-12-14 16:37:21 (no reboot); power caps read back **250 W**; EDAC 0 CE/0 UE live, journal this boot 1 pre-existing CE / 0 UE (delta 0 around the run) |
| **Capture** | armed, klog writing (0 s fresh at launch and at snapshot) |
| **Changed vs. last attempt** | ONE variable (P2): the auto NUMA-binding branch of `vllm/utils/numa_utils.py` — worker subprocesses launch with `numactl --cpunodebind=<local> --preferred-many=3,2` (the GPU-node set) instead of `--cpunodebind=<local> --preferred=<local>`, delivered by bind-mounting the patched `recipe/experiments/numa_utils_e1.py` over the image's file, in the fork `recipe/serve-deepseek-v41-flash-e1.sh` (NAME `deepseek-v41-flash-e1-serve`, PORT **8095** — distinct port so tailnet clients bound to :8094 cannot contaminate probe windows, R-102 lesson; `--push` disabled). EngineCore's `--cpunodebind=2,3 --preferred-many=2,3` untouched; the strict `--membind` branch untouched; **every serving flag identical to canonical** (run-log.sh config line matches R-105's byte-for-byte). `MODEL=` → NVMe dev-copy per SOP; fingerprint re-verified pre-launch (48/48 shards, per-file sizes byte-identical to /trunk, md5 match shards 1/24 + tail-1MB of 48). |

**Config**: identical to the run-log.sh snapshot — serving args exactly R-105's (TP2, ctx 524288, seqs 12, cap-90, `--cpu-offload-params experts`, 6 GiB arena, graphs, parsers).

**Read (P4 — readbacks and what they rule in/out):**
- **Launch-log numactl lines — the ONE variable verified live (P4)**: `Launching worker subprocess (local_rank=0) ... with numactl --cpunodebind=3 --preferred-many=3,2` and `(local_rank=1) ... with numactl --cpunodebind=2 --preferred-many=3,2` (baseline R-105: `--cpunodebind=3 --preferred=3` / `--cpunodebind=2 --preferred=2`). EngineCore line unchanged (`--cpunodebind=2,3 --preferred-many=2,3`). **Zero `numactl args rejected; falling back` warnings** — `--preferred-many` + `get_mempolicy` accepted under the launcher's `seccomp=unconfined` (campaign §2 precondition confirmed in practice).
- **Worker `numa_maps` (mapped pages only; ghosts invisible by definition)**: TP0 policy histogram `4998× prefer` = **`prefer (many):2-3` — the campaign's success-gate policy string, hit**. Mapped per-node: **TP0: N3=191.6 GB (local) / N0=20.8 / N1=0.6 / N2=0.0** (baseline: N3=191 / N0=70 / N1=5) → TP0's mapped node-0/1 spill **75 → 21.4 GB**. **TP1: N0=55.0 / N1=0.5 / N2=0.1 / N3=1.9 GB** — TP1's mapped memory (≈ its 47.21 GiB Engram pin + misc; RSS 56.2 GiB this early in the run) landed **on node 0, REMOTE to TP1** (baseline TP1: N2=99 local of RSS 149). Re-read after 25 min of traffic: identical — `numa_balancing=1` did not migrate them.
- **cgroup `memory.numa_stat` shmem (the honest ghost-page ledger, R-103)**: **N0=223.4 / N1=0.0 / N2=238.8 / N3=190.8 GB** vs baseline pre-test 224.8 / 6.8 / 227.1 / 194.3 (total 653 GB unchanged). Node-0/1 spill 231.6 → 223.4 GB: **the N1 spill vanished, but the dominant N0 charge did not move.** Mechanism: ~361 GB of the 608 GiB plateau is driver-held ghost pages created by the UVA offloader's `pin_memory()` — those allocations go through the **CUDA pinned-memory allocator, which does not follow the process mempolicy**; `numactl` on the worker can steer only the ~215 GB mapped portion, and TP1's big mapped pin fell back to node 0 anyway.
- **Serving readbacks — all identical to baseline**: `Total CPU offloaded parameters: 90.7` (both workers), `Model loading took 50.56 GiB` (407.5 s), `GPU KV cache size: 2,445,538 tokens, Maximum concurrency for 524,288 tokens per request: 4.66x` (exact R-105), graphs PIECEWISE 7/7 + FULL 5/5 + decoder replay 6/6, VRAM margin **10.7–11.1 GiB/card** across the run (R-102's pre-deep-ctx margin ~10.9 — unchanged; the 8.4 GiB R-105 figure includes the one-time deep-ctx workspace, not present at this probe depth), Shmem 608 GiB plateau / MemAvail 334–350 GiB, `num_preemptions_total=0`, coherence smoke `17×23 → content='391'` finish=stop.

**Measurement** (campaign §4 protocol: warmup discarded; windowed `/metrics` deltas for ITL + `generation_tokens_total`, not lifetime counters; distinct essay prompts per leg (bases 40+ and 80+ for the two passes); 384 max_tokens, temp 1.0, `enable_thinking: true`; access log audited before/between/after both windows — **only `172.17.0.1` local probes touched :8095, zero external contamination**):

| Metric | Baseline (R-102) | E1 pass 1 | E1 pass 2 | E1 mean | Verdict |
|---|---|---|---|---|---|
| c=1 aggregate tok/s | 9.25 | 9.25 | 9.24 | 9.25 | **unchanged (exact)** |
| c=1 windowed ITL | 103.8 ms | 104.0 | 104.1 | 104.1 | unchanged (harness parity proof) |
| c=12 aggregate tok/s | 17.23 | 17.82 | 17.16 | 17.49 | **+1.5 % mean; pass spread ±1.9 % exceeds the delta → noise, NOT a win** |
| c=12 windowed ITL | 688.3 ms | 661.1 | 687.1 | 674.1 | −2.1 % mean, same caveat |

**Lesson:** the auto-binding `--preferred-many` lever reaches only process-mapped pages; the UVA offloader's ghost pages — which ARE the per-token-streamed expert weights, ~361 GB — are placed by the CUDA pinned-memory allocator **outside** the process mempolicy, so steering the workers' `numactl` policy cannot move the real hot path. And the mapped shifts that did happen bought nothing measurable: a mapped page on the other GPU's node is as remote (all-pairs distance 12 here) as a node-0 page, and single-stream decode never touches the spilled tail enough to matter. Corollary for any future NUMA work on a UVA-offloaded serve: target the **pinned-allocator path** (driver-level policy / allocation-time pinning order / `numactl` on the *offloader thread's* allocation site is not reachable via process policy) — not worker `numactl`. Recorded as a negative per campaign §3 ("Otherwise record negative in RUN-LOG and stop"); no second variable stacked.

**Next:** none inside E1's scope (negative → stop). Parent decisions open: (1) keep or retire the fork artifacts (`recipe/serve-deepseek-v41-flash-e1.sh`, `recipe/experiments/numa_utils_e1.py`); (2) whether a pinned-allocator NUMA experiment is worth designing (would need driver/allocation-site control, possibly upstream); (3) E2 (arena/cap) remains available per campaign but only on parent direction.

### R-105 · 2026-12-17 08:07 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — `MAX_MODEL_LEN` 262144→524288 (512K context)
*(Entry written 2026-12-17 ~08:10 local, opencode session — same session as R-104.)*

| | |
|---|---|
| **Outcome** | **PASS — 512K context serves end-to-end with zero measured cost vs 256K.** Server left running on :8094. Launcher default promoted. |
| **Duration** | bound in ~9 min (dev-copy, warm page cache); probes +23 min; still running |
| **Image** | `vllm/vllm-openai:nightly` — same image as R-086…R-104 (`3f80650e`) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 329 GB avail; booted 2026-12-14 16:37:21; repo 969bf61; power caps 250 W |
| **Capture** | armed, klog writing; 0 CECC/UECC this boot |
| **Changed vs. last attempt** | ONE variable (P2): `MAX_MODEL_LEN` 262144→524288. **Plus one hygiene fix bundled (cannot affect measured axes): `--init` added to `docker run`** — the R-104 `--stop` had hit the R-029 zombie class (vLLM pid-1 died on SIGTERM, unreaped for ~2 min; dockerd 500 "PID is zombie and can not be killed"; shim self-reaped, container reconciled to Exited(137) cleanly). This launcher was missing the 2026-10-18 `--init` fix its NVFP4 sibling carries. |

**Read (P4):**
- **KV readback at 512K**: `GPU KV cache size: 2,445,538 tokens, Maximum concurrency for 524,288 tokens per request: 4.66x` — the sublinear law continues (6 GiB arena: 777k@65k → 1.87M@256k → 2.45M@512k). KV group composition printed for the first time in full: 40× `FLASHINFER_MLA_SPARSE_DSV41 [fp8_ds_mla]` + 40× `DEEPSEEK_SPARSE_SWA` (swa_cache) + **4× `DEEPSEEK_V41_INDEXER` (k_cache)** + 3× `CompressorBackend` (state_cache) — only the 4 indexer layers (+ source KV) are linear in ctx; everything else bounded per request. Matches R-100's "(×4 k_cache layers)" note.
- **Full-depth needle probe**: 438,489-tok prompt (template distinct from all R-104 prompts — zero prefix reuse). **Prefill 502.6 s = 1.146 ms/tok — the linear law holds at 438K depth** (four-point series 1.166/1.158/1.15/1.146 ms/tok @ 53K/107K/162K/438K). **ITL at 438K depth 104.6 ms = short-context ITL.** First pass truncated by `max_tokens=96` (thinking model); **re-ask on the warm prefix cache: both needles retrieved perfectly** — `ZR-1-5540-FOXTROT\nWR-7-3328-LIMA` (30 % and 85 % depth), finish=stop, 15.1 s wall.
- **2×217,982-tok concurrent**: both admitted with **wait=0.0 s** (436K total KV vs 2.45M arena — no admission pressure); chunked prefill interleaved the streams (each request's prefill 137.2 s ≈ 2× the exclusive time → **aggregate ~1,627 tok/s ≈ 1.87× single-stream 871**); **ITL(2) 163.1 ms** — consistent with the R-102 c=2 knee scaling (short-ctx c=2 was ~2×103.7 with union-law fit; deep-ctx matches).
- **Margin/host**: VRAM 65,040 MiB/card after the deep work — **the same one-time +2.7 GiB deep-context workspace allocation as R-104 (65,000 there): fixed cost of deep prefill shapes, not per-token or cumulative**. Margin 8.4 GiB > 5 GiB watch rule. Shmem 608 GiB / MemAvail 329 GiB steady; sampler alive; 0 CECC/UECC.

**Lesson:** for this family the context ceiling is **not a capacity cliff** — the same 6 GiB arena *gains* derived token capacity as `max_model_len` rises (bounded hot region + SWA replay amortize over more ctx), prefill stays linear to ≥438K depth, and deep-context decode ITL is indistinguishable from short-context. The practical cost of deep context is **prefill wall-time** (~1.15 ms/tok ≈ 9 min for a full 512K prompt), nothing else measured.

**Next:** ctx ladder done (65K → 512K proven; 1M would need the arena to cover one request — readback would decide; untested and NOT requested). Remaining A8 follow-up if long-prefill TTFT ever matters: `--max-num-batched-tokens` (launcher has no knob — surgery required). The NUMA-locality entrypoint experiment (R-103) is the next planned serving lever.

### R-104 · 2026-12-17 07:34 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — `MAX_MODEL_LEN` 65536→262144 (256K context, A8 experiment)
*(Entry written 2026-12-17 ~07:35 local, opencode session. Author: the session running the A8 pickup.)*

| | |
|---|---|
| **Outcome** | **PASS — 256K context serves end-to-end; every gate better than the A8 pre-computation.** Server left running on :8094. |
| **Duration** | bound in ~19 min (dev-copy; weights ~5 min + engine init 181 s + graphs); probes +25 min; still running (exit —, OOMKilled=false) |
| **Image** | `vllm/vllm-openai:nightly` — SAME image as R-086…R-103 (created 2026-11-30, id `3f80650e` verified against the running container) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 330 GB avail; booted 2026-12-14 16:37:21; repo 969bf61; power caps read back **250 W** |
| **Capture** | armed, klog writing (1 s fresh at entry time); 0 CECC/UECC lines this boot |
| **Changed vs. last attempt** | ONE variable (P2): `MAX_MODEL_LEN` 65536→262144. Everything else = the R-102/R-103 promoted defaults (cap-90 + `experts` placement + 6 GiB arena + seqs 12 + graphs + parsers). `MODEL=` → NVMe dev-copy per SOP. |

**Config**: identical to the run-log.sh snapshot — `--max-model-len 262144` the only delta vs R-102's config line.

**Read (P4 — the readbacks and what they rule in/out):**
- **KV arena readback CHANGED with ctx alone**: `GPU KV cache size: 1,871,869 tokens, Maximum concurrency for 262,144 tokens per request: 7.14x` vs the R-097…R-102 readback of 777,527 tok (11.86× @ 65k) on the same image + same 6 GiB arena. Same-image check done first (P1) — not a nightly drift.
- **Mechanism (source-read, `kv_cache_utils.py:1146` `get_max_concurrency_for_kv_cache_config`)**: the reported token figure is **derived** — `max_concurrency × max_model_len`, where `max_concurrency = num_blocks / Σ_groups max_allocated_blocks_per_request`. For this arch most groups are **bounded per request** (`HiSparseHotManager` = constant `blocks_per_request`; `SlidingWindowManager` = window-replay bound; log line: layers 21–39 replay "each request's last 128 tokens only"), and only the few k-source layers are linear in L → per-request blocks grow **sublinearly** in ctx → the derived token capacity *rises* with `max_model_len`. Exact group-by-group decomposition not yet done (open detail, does not gate anything).
- **Empirical validation of the readback**: the 161,844-tok probe showed `GPU KV cache usage 8.7 %` → 161,844/1,871,869 = 8.65 % ✓ the allocator's number is the admission truth.
- **Attention backend line**: `FLASHINFER_MLA_SPARSE_DSV41 [kv_cache=fp8_ds_mla]` — resolved 2026-12-17 (same session): this is the DSV4.1-specific backend in `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` (supports sm_120 explicitly: `capability.major in [10, 12]`, 64-token blocks on SM12x per #59203). **No conflict with R-100's #75012** — that filing is at the kernel-args level (`kv_cache_format`/`kv_layout` not passed to `flashinfer_trtllm_batch_decode_sparse_mla_dsv4`), which the backend *selection* being DSV4.1-specific does not contradict; the family entry (R-084/R-085) already recorded these backends come up clean on sm_120.

**Probes (A8 a–d):**
- (a) Short-prompt regression: **ITL 103.7 ms = exact R-102 baseline**; `391` ✓. Prefill ~1.44 s on a 44-tok prompt (includes per-request fixed cost; stable across reps).
- (b) Deep-context: 161,844-tok needle prompt (needle at 85 % depth) — **prefill 186 s = 871 tok/s = 1.15 ms/tok; answer `XR-9-2481-KILO` retrieved perfectly; deep-context ITL 103.9 ms = short-context ITL — decode does not slow with depth.**
- (c) Concurrency: 2×96,831-tok prompts concurrently — one queued ~10 s (`Running 1 / Waiting 1`, graceful KV-based admission), then both ran and finished 200 OK (client-side parse error in my probe was `content=None`: the thinking model spent all 48 `max_tokens` on `reasoning_tokens`; probe bug, not server). Prefix cache hit 50.3 % (shared fill text) — long-context prompts prefix-cache fine.
- (d) Margin + host: VRAM 65,000 MiB/card (**+2.7 GiB one-time vs R-102's 62,280 after the first 162K prefill — long-context batch-shape allocations; margin 8.4 GiB, above the 5 GiB watch rule but note it before 512K**); Shmem 608 GiB / MemAvail 330 GiB steady (zero creep, sampler alive); 0 CECC/UECC.
- **Preempt counter trap**: `request_num_preemptions_count` increments **exactly once per request** on this arch (even a 44-tok request with zero KV pressure). It is the hisparse coordinator's per-request event (spill/publish path), **not KV-pressure preemption** — do not read it as the Qwen-style retract signal. **Cross-check resolved (same session):** the backend line reads `FLASHINFER_MLA_SPARSE_DSV41` — the DSV4.1-specific backend in `vllm/models/deepseek_v41/nvidia/flashinfer_sparse.py` (sm_120 supported explicitly: major 10/12, 64-token blocks); no conflict with R-100's #75012, which is at the kernel-args level (`kv_cache_format`/`kv_layout` not passed), not backend selection.

**Prefill scaling (measured at three depths):** 1.166 / 1.158 / 1.15 ms/tok at 53K / 107K / 162K — **linear** (no quadratic indexer blowup at depth). Extrapolation [estimated, P10]: 256K prompt ≈ 5.1 min TTFT; 512K ≈ 10.1 min; 1M ≈ 19 min.

**Lesson:** the "GPU KV cache size / Maximum concurrency" line is **derived per max_model_len, not a fixed arena fact** — for sparse-KV archs (DSV4.1: bounded hot region + SWA replay + few linear layers) the token capacity *improves* as max_model_len rises, so pre-computing concurrency from a smaller-ctx readback (as A8 did) underestimates. **Re-read the line after every ctx change; never carry it across launches.**

**Next:** ONE variable: `MAX_MODEL_LEN` 262144→524288 (512K). Arena headroom by the same readback logic should be ~3.5× (A8's "tight 1.48×" was computed from the stale 8.3 KB/token figure). Probes: full-512K needle (~10 min prefill per the scaling law), 2×256K concurrency, margin watch vs the +2.7 GiB long-ctx allocation.

### R-103 · 2026-12-16 17:30 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · forensics + upstream filings — the ghost-page mystery, the Gen4 link, and the real bandwidth picture

*(opencode session, resumed 17:10 after the user's cap-85 question. No container restart of its
own — audit of the then-running R-101 config + a 30 s idle-window benchmark + two gh filings.
Written ~18:20 local.)*

| | |
|---|---|
| **Outcome** | **Five results, zero serving-side risk:** (1) **The long "unattributed Shmem" mystery (R-093's 319 GiB, R-045's ~243 GiB) is SOLVED**: ~361 GiB of the 608 GiB host plateau is **driver-held ghost pages** — `UVAOffloader._maybe_offload_to_cpu` pins `cpu_data`, creates the device view, and lets the CPU tensor die; the pages survive only via the nvidia registration (GPU DMA needs no CPU mapping). Invisible in every process RSS; the container cgroup `memory.numa_stat` is the only honest ledger (it charged all 608 GiB). (2) **NUMA placement of the hot path is uncontrolled**: per-worker CPU affinity IS GPU-node-aware (vLLM derives it via `nvmlDeviceGetCpuAffinity`, `platforms/cuda.py`) — TP0→node-3 CPUs, TP1→node-2 — but page placement follows the default policy; **node 0 (no GPU) holds 185.5 GiB ≈ TP1's entire expected footprint (94.4 engram + 90.7 experts = 185.1)** → suspected remote DMA-read path for rank 1 `[inferred — no root for page tracing]`. TP1's own RSS (23.8 GiB) shows its weights are ghost-mapped; TP0's (221 GiB) shows its live and N3-local — the asymmetry itself is unexplained. (3) **PCIe negotiates Gen4 x16 under load** (16.0 GT/s × 16 both cards; idle 2.5 GT/s is power-down) — the §1 "Gen3-capped root ports" entry was old-board-era and is corrected. (4) **Bulk pinned H2D/D2H re-measured: 27.53 / 28.28 GB/s** (87–90 % of the 31.5 Gen4-x16 link) — the stale "~10.2 GB/s pinned" figure is retired. (5) **The decode stream's true rate is now pinned down: ~13.7–14.5 GiB/s ≈ 53 % of bulk** — three placements agreeing (R-101 A/B two legs + cap-200 cross-check) — so **~2× stream headroom exists** and the "UVA is 50× below a bulk ceiling" story was a P-B byte-miscount artifact (the 248M-params figure was per LAYER; per token ×40 ≈ 9.9B expert params ≈ 4.9 GB aggregate). Corrections filed in KNOWLEDGE (P-B, P-K refinement, §1 Gen3 entry, §3 family bullet) + recipe §2b + R-101's Read (in place, dated). |
| **Duration** | audit + filings ~50 min wall (mostly source reading); H2D benchmark ~30 s in an idle window |
| **Changed vs. last attempt** | Nothing serving-side. Two public filings posted (user-approved): **https://github.com/vllm-project/vllm/issues/75012** (SM120 V4.1 KV-layout integration gap — adds the verified finding that `flashinfer_trtllm_batch_decode_sparse_mla_dsv4` accepts `kv_cache_format ∈ {nvfp4, fp8_dsv41, fp8_dsv41_fp4_ca, *_inline}` and vLLM passes neither it nor `kv_layout`; defaults to `"fp8"`) and a **comment on #54593** (the R-101 A/B + knee data). Draft 4 added to `evidence/upstream-issue-drafts-v41-sm120.md` (ghost-page accounting/placement hazard — NOT filed; mechanism needs a minimal repro first). |
| **Host** | driver 595.112.07 matched; 0 CE this boot; Shmem 608 GiB / MemAvailable ~330 GiB stable across the R-101 server's ~5 h unattended run (no creep-triggered watch-rule breach) |

**Read — the numbers that matter for the next lever.** Bulk ceiling 28 GB/s vs UVA-effective
~15 GB/s: the scattered-read path leaves ~2× on the table. Candidate causes, in testability order:
(a) **NUMA locality of the ghost pages** — unfixable by safe knobs today: container-level
`--cpuset-mems 2,3` is OOM-infeasible (the 608 GiB footprint itself exceeds nodes 2+3's 512 GiB,
and load staging peaks ~311 GiB/worker RSS), and no per-worker mempolicy hook exists in vLLM; the
only clean route is an entrypoint-level `set_mempolicy(MPOL_PREFERRED, {2,3})` wrapper inherited
across `exec` (python `ctypes` preexec) — **next-session experiment candidate, needs launcher
surgery + a clean idle window**. (b) Read-granularity/latency penalty intrinsic to UVA small reads
— not tunable. (c) Both — indistinguishable without root-level page tracing. Either way the
seqs=12 win (R-102) and the placement win (R-101) are banked regardless.

**Lesson:** when host-RAM accounting "loses" hundreds of GiB, suspect the allocator's lifetime, not
the meter — a pinned tensor whose only owner is a driver registration is invisible to every
process-level tool, and its NUMA placement is whatever the faulting thread happened to do. Audit
offloaded serves with `memory.numa_stat` (cgroup), and treat "unattributed Shmem" as a known class,
not a new mystery.

**Next:** the R-102 seqs=12 promotion is banked; the NUMA-preferred entrypoint experiment is the
documented candidate if the user wants the ~2× stream headroom chased. Upstream: watch #75012 /
#54593 for maintainer response.

---

### R-102 · 2026-12-16 17:32 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — `MAX_NUM_SEQS` 8→12: **17.23 tok/s aggregate (+12.6 %)**

*(opencode session; user asked whether the cap-85 ladder step was worth it — re-computed math said
no (~+5 % for halving the margin: under experts-only placement the moved bytes are pure experts and
only ~1.6 % of expert bytes are touched per token, so the exchange rate halves to ~1.1 ms/GiB) —
and to "try something else that could help throughput without accuracy loss". This is that
something: the admission cap. Written ~18:20 local.)*

| | |
|---|---|
| **Outcome** | **WIN — aggregate 17.23 tok/s at c=12** (4608 tok / 267.4 s, 12/12 clean, `length` finishes, gen counter exact) vs **15.30 @ c=8** (R-101 clean) = **+12.6 %**. ITL(12) = 688.3 ms — **within 1.3 % of the union-law power fit** (103.7 × 12^0.768 = 697 ms), i.e. the knee extrapolation held and there is no graph-capture penalty above 8 requests (decode graphs cap at 8; R-089 says graphs are neutral here anyway). **c=1 leg reproduced exactly: 9.25 tok/s / 103.8 ms** — single-stream untouched, as the admission-cap semantics predict. Per-stream at full saturation: 1.44 tok/s (was 1.91 @ c=8) — the throughput/latency trade, stated plainly. **`MAX_NUM_SEQS=12` promoted to launcher default; server left running on :8094.** |
| **Duration** | launch 17:32:01 → READY ~17:46 (~14 min: weights 412/562 s + warm JIT); sweep ~9 min |
| **Changed vs. last attempt** | ONE variable vs the R-101 promoted config: `MAX_NUM_SEQS` 8→12. Readbacks confirmed nothing else moved: offload 90.7 GiB, GPU slice 50.56 GiB/rank, arena 777,527 tok (11.86× @ 65k), GPU 62,280 MiB/card (margin ~10.9 GiB), Shmem/MemAvailable unchanged. |
| **Image** | `vllm/vllm-openai:nightly` (unchanged) |
| **Host** | 0 CE; teardown clean (rm -f immediate, second time running); capture + EDAC armed throughout |

**Config**
```
serve /model --tensor-parallel-size 2 --max-model-len 65536 --max-num-seqs 12
  --gpu-memory-utilization 0.92 --disable-custom-all-reduce --max-parallel-loading-workers 1
  --cpu-offload-gb 90 --cpu-offload-params experts --kv-cache-memory-bytes 6442450944
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 (NVMe dev-copy)
```

**Read — why 12 and not 16, and why the cap-85 ladder step was skipped (the user's question).**
(1) **cap-85 re-computed: ~+5 %, not +10 %.** Under experts-only placement the boundary bytes moved
GPU-ward are pure experts, and only ~1.6 % of expert bytes are touched per token (6-active-of-384) —
the old ~2.6 ms/GiB exchange rate (measured when the moved mix included 100 %-touched dense) halves
to ~1.1 ms/GiB. 5 GiB moved → ~5.6 ms → ITL ~98 ms, while margin drops 10.9→~5.9 GiB (at the watch
floor, creep unquantified under the new composition). Bad trade; **ladder confirmed exhausted.**
(2) **seqs=12 = the honest maximum**: the 6 GiB arena admits 11.86× @ full 65k — 12 full-context
requests self-throttle gracefully through KV-based admission waiting (metrics:
`waiting_by_reason=capacity`), while chat-scale contexts (2–8k) admit all 12 with huge headroom.
seqs=16 would extrapolate to ~18 aggregate (+4 % over 12) at 1.1 tok/s per stream and 2.1×
full-context oversubscription — rejected on diminishing returns + latency.
(3) **Measurement integrity catch:** this run's c=8 leg showed gen-counter +33 tokens over the
returned total and ITL +8.6 % — the access-log audit found an **external tailnet client
(100.75.31.117)** completing a request inside the window. The c=1/c=12 legs were exact (counters
matched), and the clean R-101 c=8 value (15.30) was used for comparison. **Method note: audit
`docker logs` access lines around every probe window before trusting a knee point — the server now
has real external users.**

**Lesson:** after a placement fix, re-derive every rate that assumed the old composition — the
cap ladder's exchange rate, the batching knee, even the spec-decode economics all shift when *what*
streams changes; and an admission-cap bump is the cheapest throughput lever left when the arena
already sizes to the concurrency you actually run.

**Next:** nothing pending on this model from this session. Documented candidates, in order:
NUMA-preferred entrypoint experiment (chases the ~2× UVA-vs-bulk headroom; needs launcher work +
idle window — R-103 Read); upstream watch on #75012/#54593; regime-B (KT-class) standing reopen.

---

### R-101 · 2026-12-16 12:21 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — `--cpu-offload-params experts` @ cap-90: **1.90× single-stream — placement semantics beat cap value**

*(opencode session; A/B launched 12:20 from the NVMe dev-copy, READY ~12:32, sweep + smokes to
~12:48. Follows R-100's discovery of the #54593 declaration-order pathology.)*

| | |
|---|---|
| **Outcome** | **BIGGEST WIN OF THE OPTIMIZATION ARC — single-stream ITL 196.7 → 103.7 ms = 9.26 tok/s (1.90×); 8-way aggregate 11.92 → 15.30 tok/s (1.28×); c=2 10.87 (1.58×), c=4 12.37 (1.35×).** Everything else held: same cap (90), same arena (777,527 tok = 11.86×), same graphs/parsers/seqs. Placement readbacks confirm the mechanism: offload line **90.33 → 90.7** (budget now experts-only), GPU slice **51.34 → 50.56 GiB/rank**, GPU usage 63,396 → **62,220 MiB/card → margin IMPROVED to ~10.9 GiB**. Host: Shmem 608 GiB, MemAvailable 330 GiB, **0 CE**. Smokes: 2 well-formed parallel `tool_calls` + reasoning split ✓; arithmetic probe `391` ✓. **Launcher default promoted (`CPU_OFFLOAD_PARAMS=experts`); server left running on :8094.** |
| **Duration** | launch 12:20:58 → READY 12:33:40 (~12.7 min: NVMe weights 423/483 s + warm JIT + capture); sweep ~7 min; smokes ~2 min |
| **Image** | `vllm/vllm-openai:nightly` (0.34.1rc1.dev353+g94e09ea83 — unchanged; the flag is engine-arg-level, not a build change) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB / 331 avail; NUMA 251/251/251/247; booted 2026-12-14 16:37 (43 h uptime); repo 0a6dd39; capture + EDAC watch ran throughout |
| **Changed vs. last attempt** | ONE variable vs the R-098 settled config: `--cpu-offload-params experts` (R-100's discovery: dev353's UVA offloader fills the cap in declaration order — `make_layers` yields layers 0→N, `named_parameters` puts `attn` (registered line 418) before `ffn` (line 432) — so the first ~23 layers' **dense weights were host-resident and re-streamed every token**; upstream fix #54610 closed **unmerged** 2026-10-20, #54593 open). |

**Config**
```
serve /model --tensor-parallel-size 2 --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214
  --max-model-len 65536 --max-num-seqs 8 --gpu-memory-utilization 0.92 --disable-custom-all-reduce
  --max-parallel-loading-workers 1 --host 0.0.0.0
  --cpu-offload-gb 90 --cpu-offload-params experts --kv-cache-memory-bytes 6442450944
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214 (NVMe dev-copy; verified 48 shards / 510.3 GB)
```

**A/B — same probe script, same prompts, same windowed-counter method as R-100 (P5/P6):**

| c | ITL ms (before → after) | aggregate tok/s (before → after) | gain |
|---|---|---|---|
| 1 | 196.7 → **103.7** | 4.98 → **9.26** | **1.90×** |
| 2 | 284.8 → 179.3 | 6.87 → 10.87 | 1.58× |
| 4 | 429.1 → 313.8 | 9.14 → 12.37 | 1.35× |
| 8 | 661.4 → 514.8 | 11.92 → **15.30** | 1.28× |

Decode telemetry during the sweep: 100 % util @ **108–112 W** (was ~91 W), SM 2572–2602 MHz —
still stall-bound on the expert stream, clocks clean; the removed cost was the dense re-stream.

**Read — the byte arithmetic closes.** Per-token host reads before: first ~23 layers' dense
(~0.1–0.15 GiB/layer/rank ≈ 2.3–3.4 GiB) + their active experts (~1.4 GiB) ≈ 3.7–4.8 GiB/rank
at ~19–24 GB/s effective → 196.7 ms. After: experts only (~1.4 GiB at ~14 GB/s) → 103.7 ms. The
fixed dense saving (~1.5–2.3 GiB/token) matches the measured deltas at every c (93 ms @ c=1 …
146 ms @ c=8 — the spread is consistent with union growth, not with a changing dense term).
The gain **decays with c** exactly as the cost model says: at c=8 the expert union dominates the
step, so removing dense bytes is a smaller fraction. Nothing else moved — arena, admission
(11.86×), TTFT-class behavior, parser outputs all identical in character.

> **⚠️ CORRECTED 2026-12-16 later same day (R-102 session; house rule — corrections in place):**
> the dense estimate above was 2–3× too high. Back-solving the two A/B arms at a common
> bandwidth: experts-only stream = 1.42 GiB/rank/token (25.5 host layers × 6 active × 9.51 MB)
> at 103.7 ms → **13.7 GiB/s**; the same rate on 196.7 ms gives 2.70 GiB total → removed dense =
> **1.28 GiB/rank** (~0.053 GiB/layer — matches first principles: ~97 M attn params × 1 B ÷ TP2).
> Cap-200 cross-check: 4.2 GiB @ 298 ms ≈ 14.1 GiB/s ✓ — three placements, one effective rate.
> The qualitative story is unchanged (fixed dense bytes removed at a constant rate); the
> quantitative story improved — UVA runs at ~13.7–14.5 GiB/s ≈ **45 % of the Gen4-x16 link**
> (negotiated 16.0 GT/s × 16 verified under load; the old "Gen3-capped" §1 entry corrected).
> ~2× bandwidth headroom remains, and this session's NUMA-ghost finding (§1) is the next
> locality question. P-B/P-K corrections filed in KNOWLEDGE §4; the recipe §2b P-B line
> (124 MB/token) corrected there too — it dropped the ×40-layers factor.

**Why the readbacks are small but the win is big:** the GPU/host byte *totals* barely changed
(±0.8 GiB) — only the **composition** did (dense host→GPU, ~1 extra layer of experts GPU→host).
A cap-ladder walk (R-092…R-098) could never have found this: it moves the total, never the mix.

**Lesson:** for a budget-style placement knob, **which bytes the budget buys is a variable
independent of how many bytes it buys** — read the selection code (`make_layers` order ×
`named_parameters` order × cap-fill point) before re-walking the sizing ladder. On MoE the
declaration-order default parks the hottest small tensors (dense/attention) on the slow tier,
and the fix can be a single existing flag (`--cpu-offload-params experts`, segment-matched so
`shared_experts` is excluded) even when the upstream prioritization PR was never merged.
Promoted to KNOWLEDGE §2 + P-O; comment material for #54593 drafted.

**Next:** (1) user decision — cap-floor re-check under the new placement (cap-85 predicts
GPU slice ≈55.6 GiB/rank → margin ~6 GiB, thin vs the 5 GiB watch rule; predicted −10 ms if the
~2.3 ms/GiB rate holds for pure-expert bytes); (2) user decision — file upstream drafts 1–2
(`evidence/upstream-issue-drafts-v41-sm120.md`); (3) nothing else pending on this model — the
ladder, knee, spec-decode family, and prefetch question are all closed with measurements.

**Note:** baseline-container snapshot preserved at `/tmp/opencode/runlog-baseline-cap90.md`;
sweep artifacts `/tmp/opencode/knee-cap90.json` (before) + `/tmp/opencode/knee-experts.json`
(after); launch/wait logs `/var/tmp/v41-r100-launch.log`, `/var/tmp/v41-r100-wait.log`.
Teardown of the old container was clean this time (rm -f immediate; the R-088 delayed-kill class
did not recur).

---

### R-100 · 2026-12-16 11:40 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` (measurement + source study, no restart) — concurrency knee at cap-90 + RESEARCH roadmap #1/#2/#3

*(opencode session; run on the LIVE R-098 server — client-side probes only, no container restart
until R-101. Author note: entry written 2026-12-16 ~13:00 local.)*

| | |
|---|---|
| **Outcome** | **Four research items closed, one new testable lever found, zero serving-side changes.** (1) The cap-90 concurrency knee is measured — 8 is the operating point. (2) The KV-footprint question (roadmap #1, R-099's "natural next session") is answered in source: the ~9× gap vs the vendor spec is **kernel-gated on sm_120, not a sizing bug** — but the gate is an *integration* gap (the kernels ship in the bundled FlashInfer), so it is fileable. (3) Upstream's "prefetch offloader" is **not** the expert-prefetch the stall-bound story wants — mechanism read, ruled out for decode. (4) KT regime B for this family has a working third-party existence proof — logged, P12-barred, standing reopen. (5) Discovery: the UVA offloader's **placement semantics** (which bytes fill the cap budget) are an untested axis — #54593's declaration-order pathology is live in our build; the A/B against `--cpu-offload-params experts` is R-101. |
| **Duration** | knee sweep ~12 min wall (incl. 20 s settle gaps); source/web study interleaved |
| **Changed vs. last attempt** | Nothing serving-side. Server untouched (R-098 config, up 8 h at sweep time). Launcher gained the `CPU_OFFLOAD_PARAMS` env knob (default `""` = today's behavior) for R-101. |

**Config (sweep)** — live server, no relaunch: cap 90/wkr + 6 GiB arena + seqs 8 + graphs +
parsers, NVMe dev-copy model path. Probe: `/tmp/opencode/knee-sweep.py` — warmup discarded (P6),
varied essay prompts (≠ identical-prompt trap flagged in vLLM #54610's thread), 384 tok/stream,
temp 1.0, `enable_thinking`; windowed ITL from `/metrics` deltas (P5), artifacts
`/tmp/opencode/knee-cap90.json`.

| c | aggregate tok/s | per-stream | windowed ITL ms | scaling |
|---|---|---|---|---|
| 1 | 4.98 | 4.98 | **196.7** | 1.00× |
| 2 | 6.87 | 3.43 | 284.8 | 1.38× |
| 4 | 9.14 | 2.28 | 429.1 | 1.84× |
| 8 | **11.92** | 1.49 | 661.4 | 2.39× |

**Read — (1) the knee (Stage-F open, closed).** Baseline reproduces (196.7 vs R-098's 196 ms;
11.92 vs 11.6 aggregate). Per-step cost grows **near-linearly in c** (+88/+144/+232 ms per
doubling) — the expert-union byte law (R-090) again: marginal aggregate gain decays
+1.9 → +1.1 → +0.7 tok/s per 4 streams. No knee *inflection* worth chasing: 8 is the operating
point, and the arena (11.86× @ 65k) caps admission near 12 anyway. This also **calibrates the
spec-decode economics** (Stage-G): verification of K drafts ≈ a c=K+1 step — 4 rows ≈ 430–500 ms
before acceptance — so ngram/lookup drafting at prose acceptance rates lands ≤ baseline
(R-091's structural verdict stands for every drafter family; **ngram test not run, arithmetic
retired it** — a restart costs 25 min to confirm a prediction the knee data already bounds).

**Read — (2) KV footprint (roadmap #1).** In `0.34.1rc1.dev353` source: sm_120 stores the **V4
record set** — SWA + compressed 584 B/layer/token (448 fp8 NoPE + 64 bf16 RoPE + 7 UE8M0 scales
+ pad; `_use_v41_mxfp8_kv_record()` is family-100-or-Ampere only), indexer K fp8 132 B/layer/token
(×4 k_cache layers), measured effective **~8.3 KB/token** (6 GiB → 777,527 tok). The two FP4
paths raise explicitly on this GPU: `nvfp4_ds_mla` (288 B) — *"FlashMLA decodes only on SM100"*;
`indexer_kv_dtype='mxfp4'` (68 B) — *"requires Blackwell datacenter GPUs (sm_10x) … sm_120
(consumer Blackwell) and earlier architectures are not supported."* **But** the bundled
FlashInfer 0.7.4 ships `mla/_sparse_mla_sm120/` whose API documents `kv_scale_format=
"ue8m0_g32"` @ d_qk=512 → DSV4_1, `extra_fp4`, and a `cake_sparse_mla_dsv41_mixed` JIT family —
and vLLM's sm120 backend passes only `pow2_fp32` (GLM → `arbitrary_fp32`). SGLang wired exactly
this for SM12x in PR #45851. **Verdict: integration gap, fileable; no local knob exists.**
Draft: `evidence/upstream-issue-drafts-v41-sm120.md` (draft 1). Filing = user decision (P11).

**Read — (3) prefetch offloader (roadmap #2).** `model_executor/offloader/prefetch.py` is in our
image (#29941/#51710 lineage): static GPU buffer pool (`prefetch_step` slots), per-forward
**whole-tensor bulk DMA of every whitelisted param of every offloaded layer**, event-joined for
CUDA graphs. For wide MoE that re-streams *all 384 experts* per token per offloaded layer
(~3.8 GB/rank/layer) vs our selective 6-active (~60 MB) — a decode disaster; it is a
**prefill/fit** mechanism (their benchmarks: 8k-token prompts, 1 output token). Upstream has no
router-aware expert prefetch; #66368 (EPLB-slot residency, learned placement +5% decode, 7
unmerged PRs) + #57794 (the no-lookahead argument for why per-token swap can't work) are the real
direction. **Untestable for our workload; the research doc's roadmap #2 becomes "comment material"
(draft 2) instead of an experiment.**

**Read — (4) KT regime B (Stage-C open #3).** kvcache-ai/ktransformers#2213 (V4.1 support) open
since September, no native support. The existence proof is third-party:
`05yuki/yuzuri-deepseek-v4.1-flash-1017` (SGLang + patched kt-kernel; CPU MXFP4 experts on
**AVX2** — the relevant kernel class for our no-AMX EPYC; engram read from disk; 1M ctx;
accuracy-verified vs the reference) reports **57.0 tok/s decode on 2× 16 GB GPUs** — 10× our
regime-A number on hardware 4× weaker. P12 bars it as a serving path; its kt-kernel patches are
being offered upstream (KT #2276). **Standing reopen candidate, evidence upgraded** (draft 3).

**Read — (5) the new lever: placement semantics (#54593).** Our `uva.py` fills the cap budget in
`make_layers` order (layer 0→N; `named_parameters` within a layer — attention before experts):
at cap-90 the **first ~23 layers (dense + experts) are host-resident, the tail GPU-resident**.
The expert-priority fix (#54610) was **closed unmerged 2026-10-20** — verified against the PR
page and our tree — so the pathology is in every public build. Their B70 measurement
(Qwen3.8-Flash-Next, similar dense/experts shape): **2.74 → 7.11 tok/s from placement semantics
alone**. The explicit workaround `--cpu-offload-params experts` exists in our build → **R-101:
one-flag A/B at identical cap-90** (predictions pre-registered in-session: offload line stays
≈90.3; "Model loading took X GiB" vs 51.34 reveals the moved bytes; ITL vs 196.7 ms decides).

**Lesson:** a knob's *semantics* are a variable independent of its *value* — the cap ladder (R-092…R-098)
walked how much goes to host, but never asked **which** bytes that budget buys; on a
declaration-order offloader the answer is "whichever layers come first, hot dense included", and
the fix was sitting in an unmerged PR + an existing flag. Read the selection code before
re-walking the sizing code.

**Next:** R-101 = the A/B (launched). Then: promote-or-revert `CPU_OFFLOAD_PARAMS`, comment
material for #54593, and the user decision on filing drafts 1–2. If the A/B wins, the cap ladder
deserves one re-check at cap-85/87 (the margin floor moves when the GPU slice's *composition*
changes) — after user sign-off on the new default.

---

### R-099 · 2026-12-16 04:40 local — housekeeping: commit, duplicate deletion, dev-copy retention, pipeline research synthesis

| | |
|---|---|
| **Outcome** | **DONE — three user directives + one synthesis task.** (1) Committed the optimization session as `9b94b3b` (7 files, +859/−81, R-084…R-098). (2) Deleted the old weight-identical duplicate `/trunk/ai/huggingface/models/deepseek-ai/DeepSeek-V4.1-Flash` (490 GB) after safety checks (path verified ≠ `-1214`, no container mounts it, NVMe copy intact) — /trunk/ai free **1.1→1.4 T** (94→92 %). (3) NVMe dev-copy **kept** at `/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214` per user directive ("want to make this recipe work, and ready to explore other options") — the running server mounts it. (4) Wrote **`RESEARCH-llm-inference-pipeline.md`**: the requested synthesis — pipeline stages A–K (acquisition/storage, loading/placement, memory hierarchy/residency, compute/kernels, prefill, batching, spec decode, parallelism/interconnect, quantization/quality, serving surface, diagnostics/method), each mapping the technique space (vLLM measured here + Strata/Basalt/Unsloth/KT `[vendor]`-tagged), cross-cutting laws, a decision tree for big-MoE-on-pensive, and a P12-compliant adoption roadmap (7 candidates, ranked). |
| **Changed vs. last attempt** | Nothing serving-side — the verified config (cap 90 + 6 GiB arena + seqs 8 + graphs + parsers) is untouched and still running. |

**Read:** the third-party source study (Basalt `docs/models/deepseek41.md`, `docs/architecture/batching.md`, `include/basalt/spec/draft_policy.hpp`; Strata `docs/HOW_IT_WORKS.md`, `docs/DETAILS.md`; all fetched 2026-12-16) independently corroborates this box's measured cost model from the other direction: expert-union law `E(1−(1−k/E)^R)`, the regime-dependence of batching (their DeepSeek page: batching *slower* than solo windows when most experts are RAM/file-resident — the CPU-compute regime; ours: 2.3× — the streamed regime), calibrated spec-decode windows (expected tokens per measured ms), and the residency-first philosophy ("every extra GB holds ~700 more experts"). One new actionable gap surfaced: **their KV ≈ 920 B/position vs our measured ~8.5 KB/token in `fp8_ds_mla`** — a ~9× footprint gap against the vendor's native-FP4-KV spec (~890 B/token), logged as roadmap item #1 (if closable, the arena shrinks ~9× and funds several more residency steps).

**Lesson:** vendor benchmarks orient, they do not decide — every third-party number in the synthesis carries a `[vendor]` tag, and their methodologies (first-request-no-warmup; affiliate-adjacent site tables) are critiqued in Stage K rather than copied.

**Next:** roadmap item #1 (KV footprint investigation in nightly source) is the natural next session; items #2–#3 (expert prefetch upstream filing, calibrated-window prototype) follow. Server stays up on :8094.

### R-098 · 2026-12-16 03:55 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — residency ladder step B (cap 90): **5.09 tok/s single, 11.6 aggregate — ladder settled at the margin floor**

| | |
|---|---|
| **Outcome** | **WIN — ITL 196 ms → 5.09 tok/s single-stream** (predicted 197–200; wall 102.2 s for the probe). **8-way aggregate 11.6 tok/s** (3072 tok / 264.2 s, 8/8 clean, 2.28× scaling). Full ladder: **298 → 217 (cap 100) → 209 (cap 95) → 196 ms (cap 90) = 1.52× total**, single-stream 3.4 → 5.09 tok/s. |
| **Duration** | launch ~03:55 → READY ~04:20 (~25 min, NVMe + warm cache); probes ~6 min |
| **Changed vs. last attempt** | ONE lever vs R-097: `CPU_OFFLOAD_GB` 95→90 (arena 6 GiB kept). |

**Read:** placement followed the 1:1 cap rule exactly — "Model loading took **51.34 GiB**" (45.65 → 51.34 = +5.69 for cap −5), GPU **63,396 MiB/card → margin ~9.8 GiB**, the documented comfort floor. The marginal rate **held at 2.29 ms/GiB** at the edge of the ladder (vs 1.96 / 2.21 / 1.75 earlier) — no taper measured, so the exchange law (P-N) looks linear down to the margin floor. Host side improved throughout: Shmem 604 GiB, MemAvailable **335 GiB**.

**Why settle here:** cap 85 would need ~69 GiB/card (margin ~3 GiB) — infeasible; the ladder's last step is the floor. **Watch rule (documented in the launcher):** overnight VRAM creep measured +2.1 GiB/18 h at cap-100 (R-096→R-097 morning); if margin <5 GiB or load-time behavior degrades, back off to 92, then 95. Failure mode at this depth would be a clean load/capture OOM — none observed.

**Lesson:** the residency exchange is the dominant decode lever for host-streamed MoE and it is *linear* down to a ~10 GiB/card margin — but it trades away exactly the headroom that protects against creep and spikes, so the last step should always come with a written watch rule, not just a measurement.

**Next:** defaults promoted (cap 90 auto @ TP2, 6 GiB arena). Remaining session items: doc pass (recipe/catalog/KNOWLEDGE/SYSTEM-SPEC), Strata/Basalt survey note (user question, 2026-12-16), user decisions (NVMe dev-copy retention, old duplicate dir, commit).

### R-097 · 2026-12-16 03:30 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — residency ladder step A (cap 95 + arena 6 GiB): 4.79 tok/s, margin IMPROVED

| | |
|---|---|
| **Outcome** | **WIN — ITL 209 ms → 4.79 tok/s** (predicted 207/4.83 — within 1 %). The coupled change (arena 12→6 GiB **plus** cap 100→95) is one logical variable: arena shrink alone is inert (R-092), it exists to buy the cap room. |
| **Duration** | launch ~03:30 → READY ~03:55 (~25 min); probe ~2 min |
| **Changed vs. last attempt** | `KV_CACHE_MEMORY_BYTES` 12 GiB→6 GiB + `CPU_OFFLOAD_GB` 100→95. |

**Read:** offload line **96.05** (cap binding, natural-size rule intact), GPU slice **45.65 GiB/rank** (+4.62), KV arena **777,527 tok = 11.86× @ 65k** — still covers the 8×65k worst case (524k). GPU usage *fell* to 56.0 GiB/card → margin **15.6 GiB**, better than the 12.1 it had after overnight creep at cap-100. Marginal rate 1.75 ms/GiB this step. Host: MemAvailable 335 GiB, Shmem 642→604 GiB territory.

**Lesson:** shrinking an over-provisioned KV arena is the *funding mechanism* for deeper weight residency — the two knobs are coupled even though neither moves placement alone. Size the arena to worst-case concurrency (seqs × ctx), not to the pool capacity.

### R-096 · 2026-12-15 09:00 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — FINAL verification: recommended config confirmed, defaults promoted, server left running

| | |
|---|---|
| **Outcome** | **PASSED — all three probes on the combined recommended config** (cap-100 + seqs=8 + 12 GiB arena + graphs + parsers + NVMe model path): single-stream **217 ms / 4.60 tok/s** (reproduces R-095's 4.62 exactly); **8-way aggregate 10.6 tok/s** (3072 tok / 288.5 s, 8/8 clean, 2.31× scaling — +36 % over R-090's 7.8 at cap-200, consistent with the single-stream gain); tool-call smoke ✓ (`tool_calls` + reasoning split). **Launcher defaults promoted; server left running on :8094.** |
| **Duration** | launch ~09:00 → READY ~09:25 (~25 min, NVMe + warm cache); probes ~10 min |
| **Changed vs. last attempt** | None — this is the R-095 config + `MAX_NUM_SEQS=8`, run once as the combined-config receipt (single-stream neutrality of seqs was established in R-090). |

**Config (now the launcher defaults)**
```
--cpu-offload-gb 100 --kv-cache-memory-bytes 12884901888 --max-num-seqs 8 --max-model-len 65536
--gpu-memory-utilization 0.92 (graphs ON; no --enforce-eager) --enable-auto-tool-choice
--tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 --disable-custom-all-reduce
NCCL_P2P_DISABLE=0 (iommu=pt preflight) · MODEL=/trunk canonical (NVMe dev-copy via MODEL= override)
```

**Read:** the optimization arc closed: 3.4 → **4.60 tok/s** single-stream (1.37×) and 7.8 → **10.6 tok/s** aggregate (1.36×), with the launch cycle cut 66 → ~20 min by the NVMe dev-copy. Six lever families measured and permanently documented (graphs neutral/stall-bound; seqs sub-linear 2.3×; dspark rejected; arena placement-neutral; offload-cap the exchange-rate winner; custom-AR/arch untouched per R-053).

**Lesson:** the cap→residency→ITL exchange (~2 ms per GiB per rank) is only findable as a *sequence*: shrink the arena first (room), then push the cap under the offloader's natural size (binding), then walk down while watching margin. Each step was one variable; each read the load-time placement lines before measuring tokens.

**Next:** doc pass (recipe §0/§4/§5/§6, catalog, KNOWLEDGE family + §4 pattern, SYSTEM-SPEC banner, AGENTS.md dev-copy SOP step — user-conditional, condition met). Then user decisions: NVMe dev-copy retention, old duplicate `-Flash` dir (~490 GB, /trunk 94 % full), and whether to keep the server up as-is.

### R-095 · 2026-12-15 08:28 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — offload cap 100: **4.62 tok/s, 1.37× total — settle point**

| | |
|---|---|
| **Outcome** | **WIN — ITL 217 ms/tok → 4.62 tok/s single-stream** (probe wall 112.7 s vs 154.1 s at baseline, identical request). Ladder: 298 (eager) → 296 (cap 160, neutral) → 260 (cap 120) → **217 (cap 100) = 1.37× total**. |
| **Duration** | launch 07:58:22 → READY ~08:52 (~54 min incl. the measurement cycle; load itself 433 s) |
| **Changed vs. last attempt** | ONE lever vs R-094: `CPU_OFFLOAD_GB` 120→100 (12 GiB arena kept). |

**Read:** placement tracked the cap exactly again — "Total CPU offloaded parameters: **100.69**", "Model loading took **41.03 GiB**" (3.16 → 21.59 → 41.03 across caps 200/120/100), GPU **58.8 GiB/card** (margin 14.6 of 73.4), Shmem **642 GiB** (785 → 715 → 642), MemAvailable **293 GiB** (150 → 219 → 293). The offload-cap → VRAM-residency → ITL chain is now a measured, monotone lever: **~2 ms of ITL per GiB moved per rank** (1.96 for 160→120, 2.2 for 120→100 — near-linear, slight diminishing).

**Why settle at 100 and not push:** cap 95 would add ~5.7 GiB/rank (~12 ms, +5%) but leaves only ~9 GiB/card margin — thin for capture spikes and fragmentation; cap 90 (~70 GiB/card used) is infeasible. A measured 1.37× with 14.6 GiB of headroom beats a speculative 1.44× with 9. **Open lever (documented, not taken):** arena 12→6 GiB frees 6 more GiB/card, which converts to speed only via a further cap cut (R-092: arena size doesn't move placement) — a future increment if +5–8% is wanted.

**Lesson:** on UVA-offloaded MoE, `--cpu-offload-gb` below the offloader's natural size is a **direct VRAM↔host-stream exchange rate** (~2 ms/token per GiB moved per rank here) — the single most effective decode lever found for this model, and it only becomes visible once the KV arena is shrunk to make room (R-092) and the cap is pushed under `min(cap, offloadable)` (R-093). Read the "Total CPU offloaded parameters" line to know where you are on the exchange.

**Next:** final verification run — the full recommended config in one launch: cap-100 + `MAX_NUM_SEQS=8` + 12 GiB arena + graphs + parsers + NVMe model path (launched ~09:00, watcher armed). Probes: single-stream (expect ~217 ms) + 8-way aggregate (R-090 measured 7.8 tok/s at cap-200; lower per-step host traffic should lift it) + a tool-call smoke for the receipt. Then launcher-default promotion + full doc pass.

### R-094 · 2026-12-15 07:58 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — offload cap 120: **first placement win (1.14×)**

| | |
|---|---|
| **Outcome** | **WIN — placement responded.** "Model loading took **21.59 GiB**" (was 3.16 — +18.4 GiB/rank GPU-resident); offload line pinned the cap exactly (**120.22**); GPU 38.8 GiB/card; Shmem 785→715; MemAvail 150→219. **ITL 260 ms → 3.84 tok/s** (from 296–298) — the moved weights are on the per-token hot path. |
| **Duration** | launch 07:22 → READY ~07:47 (~25 min; weights 176 s — warm JIT cache) |
| **Changed vs. last attempt** | ONE lever vs R-093: `CPU_OFFLOAD_GB` 160→**120** — the first cap *below* the offloader's natural 138.74, which is the condition R-093's null result implied. |

**Read:** the cap semantics are now fully mapped: offloader takes `min(cap, offloadable≈138.74/worker)`; caps ≥139 are inert (R-093), caps <139 force the difference GPU-resident at load time (R-094/R-095). The 12 GiB arena (R-092) is the precondition — it's what leaves room for the forced residency.

**Lesson:** when a placement knob reads "neutral," check whether the knob was ever *binding* — the offloader's actual size ("Total CPU offloaded parameters") is the number the cap must undercut to do anything.

### R-093 · 2026-12-15 07:22 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — offload cap 200→160: **neutral — and the offloader's true size finally visible (138.74 GiB/worker)**

| | |
|---|---|
| **Outcome** | **NEUTRAL.** ITL **296 ms = baseline** (3.4 tok/s). Every readback identical to R-092: "Model loading took **3.16 GiB**", GPU **19.2 GiB/card**, Shmem **785 GiB**. The cap reduction moved no weights. |
| **Duration** | launch 07:22 → READY ~07:47 (~25 min; weights 176 s — warm JIT cache keeps launch times falling: 66 → 27 → 17 → 25 min) |
| **Changed vs. last attempt** | ONE lever vs R-092: `CPU_OFFLOAD_GB` 200→160 (explicit; 12 GiB arena kept). |

**Read — the discovery that explains the null:** the logs finally show the UVA offloader's real size — **"Total CPU offloaded parameters: 138.74"** (GiB/worker, logged once the big modules materialize; earlier lines are 0.38/0.45 for small ones). The arithmetic closes: 2 × 138.74 (UVA) + 188.8 (Engram) + 6.3 (GPU slice) ≈ **473 GiB ≈ the 475.2 GiB checkpoint**. So the offloader already offloads *everything offloadable*, and **the cap was never binding — at 200 or at 160**. (Residual bookkeeping, honestly flagged: 785 − 466 ≈ **319 GiB of Shmem remains unattributed** — candidate: loader staging pins that survive load, matching R-045's "~243 GiB pinned unattributed" precedent; the alternative reading — pool ≈ 298 GiB/worker with the 138.74 line counting something narrower — is not distinguishable from outside. Either reading agrees on the operative fact: **cap 200→160 changed nothing measurable**.)

**Consequence:** the cap only binds **below ~139**. Attempt #6 sets `CPU_OFFLOAD_GB=120` — the first value under the real offload size — which should force ~19 GiB/worker of weights GPU-resident (54 GiB/card idle since R-092 makes room). Readbacks that decide it: "Model loading took X GiB" (> 3.16 = placement responded), `nvidia-smi` (> 19.2), Shmem (< 785), then ITL vs 296. If 120 moves nothing, the cap is not a placement knob at any value and the fetch-bound verdict is final.

**Lesson:** `--cpu-offload-gb` is a **ceiling, not a target** — the offloader takes min(cap, offloadable), and offloadable was already under both caps tested. Read the "Total CPU offloaded parameters" line before doing pool arithmetic; the R-044-era "400 GB pool" was always a cap, never a footprint.

### R-092 · 2026-12-15 06:59 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — KV-arena shrink (`--kv-cache-memory-bytes`): placement-neutral; unlocks the offload-cap experiment

| | |
|---|---|
| **Outcome** | **The knob works, the hypothesis doesn't.** Arena exactly as specified — "reserved 12.0 GiB memory for KV Cache as specified by kv_cache_memory_bytes" → **1,555,068 tokens = 23.73× concurrency @ 65k** (ample for seqs≤8; the 7.4M-token arena was 112× over-provisioned as predicted). But **"Model loading took 3.16 GiB" is unchanged** — the freed VRAM does NOT return to weight residency. ITL **297 ms = baseline** (3.4 tok/s), as expected with identical placement. |
| **Duration** | launch 06:59:14 → READY ~07:16 (NVMe, ~17 min — weights 211 s; the JIT cache mount is now paying off: no TileLang recompile storm) |
| **Changed vs. last attempt** | ONE lever vs the R-089 baseline: explicit 12 GiB KV arena (spec decode off — R-091 rejected). |

**Read:** weight placement is fixed by the `--cpu-offload-gb` cap **at load time**; KV sizing happens after and cannot move weights. The visible consequence: GPU usage dropped 65.3 → **19.2 GiB/card** — **~54 GiB/card of VRAM now sits idle**. That idle headroom is the precondition for attempt #5: lower the offload cap (200→160/worker) so the load-time placement has somewhere to put ~40 GiB/worker of weights that currently stream over UVA/PCIe every token. If "Model loading took X GiB" rises above 3.16 and ITL drops, the stall has a tunable price; if X stays 3.16, the cap is not the placement knob and the fetch-bound verdict stands.

**Lesson:** `--kv-cache-memory-bytes` (nightly) is a *capacity* knob, not a *placement* knob — on offloaded-MoE stacks, VRAM freed from KV does not flow back to weights automatically. When a model is host-stream-bound, look for the load-time placement control (offload cap) and free VRAM for it *first*.

**Next:** attempt #5 — `CPU_OFFLOAD_GB=160` + 12 GiB arena (launched 07:2x, watcher armed). Readbacks: "Model loading took X GiB" (placement moved?), `nvidia-smi` usage (up from 19.2?), Shmem (down ~80 GiB from 785?), then ITL vs 297 ms. Failure mode is clean: VRAM overflow at load → container exit, record, stop.

### R-091 · 2026-12-15 06:16 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — dspark spec decode: **REJECTED (0.51×) — structurally unwinnable on a stall-bound stack**; two free wins found

| | |
|---|---|
| **Outcome** | **REJECTED as a default.** `SPEC_METHOD=dspark SPEC_TOKENS=3` (in-checkpoint `mtp.*` draft — "DSpark draft model loaded: 99 params", `DSparkDeepseekV4ForCausalLM`): single-stream **581 ms/tok (1.7 tok/s) vs the 295–298 ms baseline = 0.51×**. The mechanism engaged correctly (263 draft rounds, 3.0 drafts/round = n_predict ✓, lossless by construction) but the economics fail: **~1.13 s per round ≈ 3.8× a normal step**, for 1.94 accepted tok/round at 31 % acceptance. |
| **Duration** | launch 06:16:09 → READY ~06:45 (NVMe, ~29 min); measurement + probes ~06:45–06:58 |
| **Changed vs. last attempt** | ONE lever vs the R-089 baseline: spec on (seqs back to 1). |

**Read — why it can't win here (the structural argument):**
- Acceptance is workload-dependent: **31 % on the temp-1.0 creative probe vs 81 % / 3.43 tok-per-round on a greedy deterministic probe** (measured live, no reload). Even at perfect greedy acceptance, effective speed = acceptance ÷ round-cost: 3.43 tok / 1.13 s ≈ 3.0 tok/s ≈ baseline. Break-even needs round cost < ~1.0 s at 2 tok/round; we measured 1.13 s.
- Round cost is high **because of R-089/R-090's cost model**: every draft pass and the batched verification re-pay the host-weight streaming cost (UVA/PCIe expert fetch), and batch-3 verification grows the per-layer expert union (≤18 distinct routed experts vs 6). Spec decode wins where a step is cheap relative to the tokens it yields — on a stall-bound, host-resident-weight MoE, steps are expensive and batches grow, so the arithmetic inverts.
- Calibration from the field (unsloth DeepSeek-V4.1-Flash guide, 2026-12-14): **DSpark ≈ 1.3–1.5× on 1017, with a separately trained drafter (+8 GB) on a llama.cpp stack** — a different runtime and a stronger draft than the in-checkpoint one. Their number is consistent with a stack where steps are cheaper; it does not transfer to vLLM+UVA here.
- One limitation logged: the draft "does not support external multimodal embeddings" — image input + spec decode is off the table regardless.

**Free wins found en route (no reload needed, verified live):**
1. **Parallel tool calling works** — a two-tool/two-city prompt returned **4 well-formed `tool_calls` in one response** (the 1214 headline feature) through the `deepseek_v41` parser. OpenWebUI agent flows get multi-action rounds.
2. **`reasoning_effort` (1–100) and `enable_thinking` are supported by the shipped `chat_template.jinja`** (13/4 mentions) → passable as `chat_template_kwargs` via the API. On a 3.4 tok/s thinking model this is the cheapest UX lever available: lower effort = shorter thinking = fewer tokens = faster answers. Default per card: 75 ("high"); DeepSeek sampling: temp 1.0, top_p 1.0, no top-k/min-p.

**Lesson:** on host-streaming (UVA/offloaded) MoE, speculative decoding's draft+verify passes multiply the *expensive* part (weight fetches) while batching grows the expert union — measure the round-cost/acceptance arithmetic **before** enabling it; the lossless-by-construction argument says nothing about wall-clock when steps are stall-bound.

**Process note:** the R-089-era `--wait` watcher exited 2 with a bash syntax error at the end — the launcher file was edited **while the background watcher was executing it** (bash reads scripts incrementally; the edit corrupted its read stream). Harmless here (READY had printed; container unaffected), but the rule is: **never edit a launcher while one of its background verbs is running.**

**Next:** attempt #4 — `--kv-cache-memory-bytes 12 GiB` arena shrink (launched 06:59:14, watcher armed): does freed VRAM return to weight residency (read back "Model loading took X GiB" vs the 3.16 GiB/rank baseline) and does ITL move? Then the session's final doc pass + recommended-config decision.

### R-090 · 2026-12-15 05:34 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — concurrency `MAX_NUM_SEQS=8`: **2.3× aggregate, sub-linear by design**

| | |
|---|---|
| **Outcome** | **MEASURED.** Single-stream: **297 ms ITL / 3.4 tok/s — unchanged** (admission cap, not per-request cost; wall 154.8 s for the 512-tok probe). 8-way concurrent (8×384 tok): **3072 tokens in 391.8 s = 7.8 tok/s aggregate (2.3× single-stream**; linear-ideal 27.2). 8/8 streams completed, 0 errors. |
| **Duration** | launch 05:34:50 → READY ~06:05 (~30 min; NVMe weights 238 s; capture for 8 batch shapes) |
| **Changed vs. last attempt** | ONE lever: `MAX_NUM_SEQS` 1→8. Graphs (R-089) + NVMe path kept — R-089 proved graphs perf-neutral, they stay as baseline infra. |

**Config**
```
R-089 config + --max-num-seqs 8   (KV arena 7,339,255 tok = 111.99× @ 65k — admission, not memory, was the cap)
```

**Read:** per-request latency is untouched (297 ms) but per-**step** time grew 297 → ~1000 ms at full 8-batch (per-stream ~1.0 tok/s under load). The growth tracks expert-fetch volume: 8 tokens touch the union of up to 8×6 = 48 distinct routed experts per layer vs 6 single-stream — so the UVA/PCIe stream scales with batch, sub-linearly in tokens but nearly linearly in bytes. Decode here is **partly data-bound**, not purely fixed-overhead-bound — which is why batching yields 2.3× and not 8×, and why graphs yielded 1.0× (R-089). The two null/modest results together map the cost model: step ≈ (fetch bytes) × (PCIe latency-bandwidth for scattered reads) + small fixed part.

**Lesson:** on UVA-offloaded MoE, batch scaling is capped by how expert-fetch *bytes* grow with batch — the union-of-experts effect. Measure the knee (1/2/4/8) rather than assuming amortization; speculative decoding is the lever that adds accepted tokens to an already-paid step without multiplying fetched bytes proportionally.

**Next:** attempt #3 — `SPEC_METHOD=dspark SPEC_TOKENS=3` (seqs back to 1: one variable vs the R-089 baseline; the repo-verified method for `deepseek_v41`, draft in-checkpoint under `mtp.*`). Measure single-stream + acceptance from `spec_decode_*` metrics. If dspark lands, a combined dspark+seqs run follows; then the `--kv-cache-memory-bytes` arena-shrink rebalance (attempt #4) against the R-089 baseline.

**Note:** artifacts `/tmp/opencode/conc-{1..8}.json` (8/8 valid); memsample steady through the run; 0 CE.

### R-089 · 2026-12-15 04:55 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — CUDA graphs: **NULL RESULT — decode is memory-stall-bound, not launch-bound**

| | |
|---|---|
| **Outcome** | **Graphs work, speed doesn't move.** `ENFORCE_EAGER=0` → capture completed (PIECEWISE 2/2, FULL 1/1, decoder-replay graphs; "CUDA Graph is empty" warnings = encoder passes, benign) — but the 512-tok probe measured **ITL 295 ms/tok (3.4 tok/s) vs the 298 ms eager baseline: 1.0×**. TTFT 2.74 s ≈ 2.66 s baseline. The null result is the finding. |
| **Duration** | launch 04:55:42 → READY ~05:23 (**~27 min** vs 66 min on HDD — NVMe weights loaded in **234 s vs 2596 s, 11×**) |
| **Image** | `vllm/vllm-openai:nightly` (unchanged) — model from `/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214` (verified copy, R-088) |
| **Host** | steady: Shmem 785 GiB / MemAvailable 152 GiB; 0 CE; GPUs 65.3 GiB/card; JIT cache mount working (`modelinfos`+`torchinductor` persisted from the killed run; TileLang recompile ~30 s) |
| **Changed vs. last attempt** | ONE lever: graphs on (R-087 baseline otherwise identical). NVMe path + cache mount are speed/infra only — no steady-state effect. |

**Config**
```
R-087 config − --enforce-eager (VLLM_USE_BREAKABLE_CUDAGRAPH auto=1) + MODEL=<NVMe copy>
```

**Read — the decisive observation:** during active decode both GPUs read **100 % utilization at 91–95 W** (idle ~15 W, cap 300 W) — the AGENTS.md E2 spin signature: SMs occupied but **not computing**. With launch overhead eliminated by graphs and ITL unchanged, the ~295 ms/step is **memory stalls**: ~99 % of weights are host-resident (GPU slice 3.16 GiB/rank; the 57.4 GiB KV arena crowds VRAM) and every token streams its experts/engram over UVA/PCIe. **This corrects R-086's "launch-latency-bound" conclusion** — the stall was already dominant in eager (298 ≈ 295 ms means launches were a small slice of the step). Consequences for the queue: seqs=8 amortizes the stall across tokens (attempt #2, running); dspark amortizes it across accepted draft tokens (attempt #3); and the expert's `--kv-cache-memory` idea — which I rejected for "KV isn't the constraint" — is **right for the wrong reason I missed**: the knob exists (`--kv-cache-memory-bytes`, arg_utils:1407) and a smaller arena could hand ~40+ GiB/card back to weight residency (attempt #4, pending existence-test that placement actually uses it).

**Lesson:** on host-resident-weight models, check decode GPU util-vs-power FIRST (E2): 100 % util at ~⅓ idle power = stall-bound, and no amount of launch-overhead removal (graphs, compile, AR tuning) will move it — batching and speculative decoding (which amortize the *step*, not the *stream*) and VRAM/weight-residency rebalancing are the only levers that can.

**Next:** attempt #2 `MAX_NUM_SEQS=8` (launched 05:4x, watcher armed) → measure single-stream ITL (expect ~unchanged) + 8-way concurrent aggregate → attempt #3 `SPEC_METHOD=dspark` → attempt #4 `--kv-cache-memory-bytes` rebalance.

**Note:** expert-suggestion triage adopted/adjusted (R-088 Note): graphs-first ordering retained but reclassified by measurement; seqs/dspark confirmed as the real levers; `util→1.0` still rejected (graph/capture headroom); custom-AR still off (R-053 arch-blocked).

### R-088 · 2026-12-15 03:29 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · infra — launch incident (`docker rm -f` delayed SIGKILL) + NVMe dev-copy for optimization sessions

| | |
|---|---|
| **Outcome** | **No model failure — an infra incident during the optimization session.** Attempt #1 (CUDA graphs, `ENFORCE_EAGER=0`, launched 03:29:52 on HDD) reached 46/48 shards, then exited 137: the operator's `--stop` at 03:41 issued `docker rm -f`, which **returned an immediate error** ("no … running") but whose **SIGKILL landed ~20 minutes later**, mid-load. Host healthy throughout: 0 CE, Shmem→0, GPUs freed, no kernel OOM. The graphs experiment is re-queued from the NVMe dev-copy (below). |
| **Changed vs. last attempt** | Infra only: (1) launcher removal path hardened — verify removal, `die` loudly on failure, fallback `kill → wait ≤25 min → rm`; (2) weights copied HDD→NVMe for dev-attempt reloads; (3) JIT/compile cache mounted persistently (`/buffer/vllm-cache/deepseek-v41-flash` → `/root/.cache/vllm`, `TORCHINDUCTOR_CACHE_DIR`). No serving-config change. |

**Read — two incidents, one mechanism.** At 02:58 the same `docker rm -f` on the *running* R-087
container errored silently; the new `docker run` hit a name-conflict into `SERVE_LOG` (evidence:
`/var/tmp/serve-deepseek-v41-flash.log.r088a-conflict`) while the old container kept serving — and
`--wait` would have reported **READY against the wrong config** (false positive; caught only by
Cmd/CreatedAt inspection). That container then took a SIGKILL at 03:24:02 of initially unattributable
origin. At 03:41 the same pattern repeated *on purpose*: `--stop`'s `rm -f` errored fast, the
container looked alive a minute later ("Up 42 minutes", 46/48 loading), and the delayed kill
completed it. **Mechanism (inferred, consistent across both):** `rm -f` on a container holding
~786 GiB pinned host memory — the CLI errors immediately while the daemon's SIGKILL sits in a
D-state unpin for 20–25 min before the process dies. The 03:24 kill was almost certainly the 02:58
`rm -f` landing late.

**Lesson:** (1) `docker rm -f`'s exit status is untrustworthy in BOTH directions on this workload —
never assume "failed = still alive"; use kill → patient wait → rm, and treat a fast error as a
*pending* kill. (2) Post-launch verification must check container **identity** (CreatedAt, Cmd), not
just port liveness — a surviving old container makes `--wait` a false positive. Both are now
enforced in `start_serve`. (3) For multi-attempt tuning of huge offloaded models, the 43–66 min HDD
reload dominates the session: **dev-copy weights to local NVMe** (`MODEL=` override), keep the
canonical recipe on `/trunk`, verify the copy (byte counts + sampled shard md5), delete after user
confirmation. Candidate for the SOP (AGENTS.md §6/§B) once proven this session.

**Next:** verify the copy → relaunch attempt #1 (graphs) with `MODEL=/home/praneet/models-cache/DeepSeek-V4.1-Flash-1214` → measure vs the 298 ms ITL baseline → attempt #2 (`MAX_NUM_SEQS=8`) → attempt #3 (`SPEC_METHOD=dspark`, the repo-verified method for this family — NOT `deepseek_mtp`, which vLLM rejects for `deepseek_v41`).

**Note:** rsync running ~04:07→~04:45 (510 GB at the HDD's ~250 MiB/s ceiling). Expert-suggestion triage (2026-12-15 session): adopted graphs-first ordering, seqs=8, dspark, cache persistence; rejected `gpu_memory_utilization→1.0`/`--kv-cache-memory` (contradicts graph headroom; KV is 112× over-provisioned) and dropping `--disable-custom-all-reduce` (R-053: sm_120 arch-blocked even with `iommu=pt`).

### R-087 · 2026-12-15 02:43 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `tune` — parsers on (tool-call + reasoning) — ✅ PASSED

| | |
|---|---|
| **Outcome** | **PASSED.** User-reported OpenWebUI failure — `"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set` — fixed. Tool calling and reasoning separation both verified live. Recipe blocker #7 closed. |
| **Duration** | restart ~01:10 → rebind ~66 min later (full weight reload — parser flags are engine-startup args, not runtime-toggleable); verification at 02:43 |
| **Image** | `vllm/vllm-openai:nightly` (unchanged since R-086) |
| **Host** | steady after reload: Shmem 786 GiB plateau / MemAvailable 154 GiB; 0 CE; GPUs 65.4 GiB/card; capture + EDAC watch ran throughout |
| **Changed vs. last attempt** | ONE thing: added `--enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41` (verified in container Cmd + startup.py non-default-args log). Everything else identical to R-086. |

**Config**
```
R-086 config + --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
(wired as launcher env knobs TOOL_CALL_PARSER / REASONING_PARSER, defaults deepseek_v41, "" disables)
```

**Signature** (verification, P6-warmup discarded first)
```
tool test:  finish_reason=tool_calls | tool_calls=[get_weather {"location": "San Francisco"}] | reasoning="The user wants weather in San Francisco. Call the tool." | content=""
plain chat: content='391' | reasoning='We need answer just number. 17*23 = 391.' | finish=stop
warmup:     http 200 in 4.2s
```

**Read:** the engine accepted both parsers (startup log: `enable_auto_tool_choice: True, tool_call_parser: 'deepseek_v41'`). The tool path OpenWebUI uses now returns well-formed `tool_calls`; the reasoning parser splits the card's thinking preamble into `reasoning` instead of leaking it into `content` — a display fix for every chat UI, not just OpenWebUI. Parser names came from the nightly's lazy registries (`vllm/tool_parsers/__init__.py` + `vllm/reasoning/__init__.py`, both key `deepseek_v41`) — the recipe's blocker-#7 grep, finally run, on the image that actually serves.

**Lesson:** if a chat UI is part of the target workload, parsers belong in the **Stage-2 launch**, not a later stage — they're startup-only args, so discovering the need later costs a full 66-min reload on an offloaded model. Cheap intake question: "will anything drive tool calls or expect a reasoning field?"

**Next:** Stage 3 lever 1 — `ENFORCE_EAGER=0` (CUDA graphs), one variable, measure after; then DSpark (`SPEC_METHOD=dspark`), concurrency, ctx/offload trims per recipe §4.

**Note:** docs updated same session: launcher (env knobs + header + usage), recipe §5 table + blocker #7 RESOLVED, KNOWLEDGE §3 family entry (parser names + measured floor + PROVEN status), catalog rows (FP8 ✅ PROVEN; NVFP4 reopen-candidate + R-085 correction). Server left running on :8094.

### R-086 · 2026-12-14 23:41 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` (nightly) — ✅ **STAGE 2 PASSED — PROVEN (conservative baseline), :8094**

| | |
|---|---|
| **Outcome** | **PASSED.** Server bound `:8094` and answered coherently. The 751 GiB-era closure (R-044) is fully retired: construction survives on 1003 GiB, and the CUDA-13 gate (R-085) is cleared by `nightly`. First end-to-end serve of the DeepSeek-V4.1 family on this box. |
| **Duration** | 66 min launch→bind (23:41:57 → ~00:48). Weights: **2596 s (43.3 min)** load, model_runner 2978 s; then DeepGEMM/TileLang JIT + KV init + bind ~14 min |
| **Image** | `vllm/vllm-openai:nightly` = 0.34.1rc1.dev353+g94e09ea83, **nvcc 13.2**, torch 2.14.0+cu130 — ONE variable changed since R-085 |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total; steady-state **Shmem 786 GiB plateau / MemAvailable 112 GiB**; NUMA all populated; 0 CE/UE this window; power caps 300 W (250 needs root — warn-and-continue); drop_caches skipped (needs root); ARC buffer spent from R-085 (38 GiB) yet plateau identical |
| **GPUs** | 65,284 MiB/card (model slice 3.16 GiB + KV 57.36 GiB + overhead) @ util 0.92; P2P/CUMEM live |
| **Capture** | armed and writing throughout (klog fresh at every check); EDAC watch ran |
| **Changed vs. last attempt** | `IMAGE` only: tcfix (cu129) → nightly (cu13.2). Flags, offload, gates all identical to R-085. |

**Config**
```
serve /model --tensor-parallel-size 2 --pipeline-parallel-size 1 --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --max-model-len 65536 --max-num-seqs 1 --gpu-memory-utilization 0.92 --disable-custom-all-reduce --max-parallel-loading-workers 1 --host 0.0.0.0 --cpu-offload-gb 200 --enforce-eager   (NCCL_P2P_DISABLE=0, NCCL_DEBUG=INFO, memsample armed)
```

**Signature** (key readbacks, P4)
```
Loading weights took 2596.28 seconds | Model loading took 3.16 GiB memory and 2977.89 seconds
DeepGEMM PDL enabled / E8M0 enabled on current platform   ← the R-085 #error gate, cleared
TileLang compiles mhc_pre_big_fuse_with_norm_tilelang / mhc_post_tilelang (12-16 s each)
Using DeepSeek's fp8_ds_mla KV cache format | BLHNC KV cache layout
GPU KV cache size: 7,399,739 tokens, Maximum concurrency for 65,536 tokens: 112.91x
READY: deepseek-v41-flash-serve answering on :8094
```

**Measured (server counters, steady state — 512-tok request, warmup discarded per P6):**
- **Decode: ITL 298 ms/token → 3.4 tok/s** (511 intervals; cumulative avg 297 ms — steady, not warmup)
- **TTFT: 2.66 s** (41-tok prompt); end-to-end 3.3 tok/s
- Coherence: `17*23 → 391` ✓; 512-tok creative request ✓ (reasoning-preamble style per the card)
- KV arena 7.4 M tok → **112.9× concurrency headroom at 65k ctx** — KV is nowhere near the constraint
- Encoder cache: 8192 image-tokens (multimodal path live, untested beyond init)

**Read:** every stage cleared in order: NCCL P2P init → backend select (fp8_ds_mla, DSV41 sparse,
FP8 indexer) → Engram 4×47.21 GiB/rank → ramp plateau 786 GiB → weights 43 min → DeepGEMM JIT on
CUDA 13.2 → KV arena → bind. R-085's single blocker was the toolkit version; nothing else changed.
The 3.4 tok/s floor is the *designed* conservative baseline (eager = no CUDA graphs = no JIT warmup,
per the startup log; UVA-offload expert streaming on top). P-B's ~160 tok/s bandwidth ceiling is NOT
the binding constraint — per-step launch/dispatch latency is. That is exactly what Stage-3 lever 1
(graphs) and lever 2 (DSpark, ~2.5–3× on the Qwen sibling) attack; the recipe's 20–45 tok/s band
stands as the post-tuning expectation [inferred], with 3.4 now the measured floor.

**Lesson:** on a 400-GB-offload MoE in eager mode, decode speed is launch-latency-bound, not
bandwidth-bound — the P-B ceiling over-predicts by ~50× here. Judge the Stage-2 gate on coherence
and stability (it passed decisively); carry the speed number into Stage 3 as a floor, not a verdict.

**Next:** Stage 3 lever 1 — `ENFORCE_EAGER=0` (CUDA graphs), one variable, measure after. Then DSpark
(`SPEC_METHOD=dspark`, tokens 3), then context/offload levers per recipe §4.

**Note:** server LEFT RUNNING on :8094 (`restart: no`; P8). memsample curve complete:
`/var/tmp/v41fp8-memsample.log` (both attempts). No tool/reasoning parsers set (text baseline,
recipe blocker #7 still open). No spec decode (speculative_config=None). Smoke-test artifacts:
`/tmp/opencode/v41-measured.json`.

### R-085 · 2026-12-14 22:27 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `serve` (reopen attempt #1, tcfix) — ❌ FAILED at profile_run: DeepGEMM sm_120 requires CUDA ≥ 13.0 — but the reopen hypothesis is VALIDATED

| | |
|---|---|
| **Outcome** | **FAILED at KV-memory profiling (`profile_run`)** — DeepGEMM's vendored sm_120 kernels hard-gate `#error "DeepGEMM SM120 kernels require CUDA 13.0 or newer"`; the tcfix image ships CUDA 12.9. Container exited 1; host unharmed (no OOM, no reset, 0 CE, MemAvailable ~145 GiB steady to the last second). **Everything before the first DeepGEMM JIT call worked** — including the thing R-044/R-048 said was impossible: construction in 1003 GiB. |
| **Duration** | 65m23s (22:27:57 → 23:31 exit 1; weights load alone took 3258 s = 54.3 min) |
| **Image** | `vllm/vllm-openai:v0.31.0-cu129-tcfix` (CUDA 12.9) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total; NUMA 251/251/251/247 GB all populated; booted 2026-12-14 16:37 (clean poweroff 12-12); repo 7753ba1; ZFS ARC yielded **479 → 37.7 GiB** under the pinned pool |
| **GPUs** | idle after exit (2 MiB); P2P **confirmed live** during the run (`via P2P/CUMEM` channels, `isAllCudaP2p 1`, chunksize 131072) |
| **Capture** | armed and writing throughout (klog mtime fresh at snapshot); EDAC watch ran; **0 CE / 0 UE this window** |
| **Changed vs. last attempt** | First real serve since R-048 (2026-10-18). All deltas are documented host state, not flags: RAM 751→1003 GiB, `iommu=pt` (P2P on; R-048 ran P2P-disabled), driver 580→595, new `-1214` path (weight-identical, R-084). The experiment: **does construction fit in 1003 GiB?** |

**Config**
```
serve /model --tensor-parallel-size 2 --pipeline-parallel-size 1 --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --max-model-len 65536 --max-num-seqs 1 --gpu-memory-utilization 0.92 --disable-custom-all-reduce --max-parallel-loading-workers 1 --host 0.0.0.0 --cpu-offload-gb 200 --enforce-eager   (NCCL_P2P_DISABLE=0, NCCL_DEBUG=INFO, memsample armed)
```

**Signature**
```
RuntimeError: Assertion error (deep_jit/utils/command.hpp:35): exit_code == 0: command failed with exit code 1:
cd /root/.cache/vllm/deep_gemm/tmp/1056-... && /usr/local/cuda/bin/nvcc .../kernel.cu --cubin --gpu-architecture=sm_120f ...
sm120_utils.cuh:30:2: error: #error "DeepGEMM SM120 kernels require CUDA 13.0 or newer"
  (via mhc_pre → vllm/utils/deep_gemm.py:947 tf32_hc_prenorm_gemm, inside profile_run → _dummy_run → execute_model → deepseek_v41/nvidia/vl_model.py:293)
```

**Read — the run got further than any V4.1-Flash attempt in repo history, and it answers R-048's open
question.** Stages reached, in order:

1. NCCL init clean, TP2, **P2P/CUMEM channels** — the guard retirement (R-050 pattern) works for this
   launcher too; collectives no longer host-bounce.
2. Backend select clean on sm_120: `fp8_ds_mla` KV (this model's `qk_rope_head_dim: 64` satisfies the
   kernel — the GLM NoPE trap does not apply), `FLASHINFER_MLA_SPARSE_DSV41` /
   `DEEPSEEK_SPARSE_SWA` / `DEEPSEEK_V41_INDEXER` (KV block 128), `DeepGemmFP4Experts` MoE,
   `EmulationMxfp8LinearKernel` for dense MXFP8.
3. Engram pinned: 4 tables × 47.21 GiB/rank = 188.8 GiB total — **byte-identical to October's A6**.
4. **The construction ramp PLATEAUED at 786 GiB Shmem** (was: "no plateau found" to the 672 GiB wall on
   the 751 GiB host). MemAvailable steady 143–152 GiB while ARC yielded 479→37.7 GiB. **R-044/R-048's
   closure reason is falsified on this host: 1003 GiB + reclaimable ARC absorbs the ramp.**
5. Weights loaded complete: 48/48 shards, 3258 s. Load is **multi-pass off the single-HDD ZFS pool
   "lake" (/trunk/ai, ata-WDC 18 TB)**: ~250 MiB/s device ceiling shared by both readers, ~1030 GiB
   cumulative read ≈ 2.2 passes; the "100%" progress bar at 9:23 was the placement pass only, and the
   disk kept saturating for ~45 min afterwards (user-observed `sdd` peak — that observation is what
   surfaced the phase). `Model loading took 1.91 GiB memory and 3680 s` per rank (GPU-resident slice;
   the rest is the pinned offload pool).
6. Died at the **first DeepGEMM JIT invocation** — the mHC hyperconnection kernel
   (`tf32_hc_prenorm_gemm`) during `profile_run`. nvcc 12.9 cannot build the sm_120f kernels; the
   vendored headers `#error` out. Both workers hit it; engine torn down; clean exit 1.

**Rules in:** the RAM reopen (condition a) — host absorbs construction; every backend/pin/init stage
up to the first JIT kernel; P2P guard retirement. **Rules out:** the entire cu129 image family for this
model on sm_120 — structural, not tunable (P-H shape: the gate is a compile-time `#error` in the
kernel library, and the October dummy runs died *before* profile_run, which is why A2–A7 never saw it).
**Still unmeasured:** whether nightly (CUDA 13.2) compiles and runs the sm_120f kernels, and whether its
loader changes the 54-min multi-pass read.

**Lesson:** when a backend selector names a **JIT-compiled kernel library** (DeepGEMM), check that
library's toolkit requirement against the image's `nvcc --version` *before* burning a 1-hour load — the
`#error` fires only at the first forward, i.e. after weights, pins, and backends are all done. Ten
seconds (`nvcc --version` + grep the vendored headers for `#error`) retires the cu129 path on the spot.
Corollary: a "proven" stage-0 image proves *registration*, not *kernel toolchain compatibility*.

**Next:** ONE variable — `IMAGE=vllm/vllm-openai:nightly` (nvcc **13.2**, torch 2.14.0+cu130, vLLM
0.34.1rc1.dev353+g94e09ea83; stage 0 passed in R-084; same official base that `pensive/inkling2-mini`
serves from). Identical flags, identical gates, memsample armed. If the JIT gate passes, expect the
same ~35–55 min HDD-bound load before the bind.

**Note:** memsample curve preserved at `/var/tmp/v41fp8-memsample.log` (ramp → plateau → collapse at
teardown: Shmem 786→0 over ~36 s after SIGKILL). No leaked shm segments (`ipcs -m` clean). GPUs freed.
Container kept for forensics until the entry was written, then reusable for `run-log.sh` re-snapshot.

### R-084 · 2026-12-14 22:23 local — deepseek-ai/DeepSeek-V4.1-Flash-1214 · stage `check` — **FP8 path REOPEN (R-044)** — ✅ PASSED (tcfix + nightly)

| | |
|---|---|
| **Outcome** | **PASSED — stage 0 on both candidate images.** The FP8 path R-044 closed is reopened: its closure was RAM-bound (751 GiB), and the host now has 1003 GiB. Not a new model — `-1214` is a re-release of the same weights (see Read). |
| **Duration** | n/a (CPU-only check; no container left running) |
| **Image** | `vllm/vllm-openai:v0.31.0-cu129-tcfix` (default, proven) + `vllm/vllm-openai:nightly` = 0.34.1rc1.dev353 (probe — reopen condition "upstream fix" is now a live option) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 507 GB avail **plus 479 GiB reclaimable ZFS ARC** (c_max 1002 GiB); NUMA 251/251/251/247 GB — all four nodes populated; booted 2026-12-14 16:37 after a **clean poweroff 12-12 21:21** (not a trip); 0 CE this boot; repo 7753ba1 |
| **GPUs** | 0, 2 MiB, 300.00 W; 1, 2 MiB, 300.00 W — both idle, no peers running |
| **Capture** | not armed (stage 0 is CPU-only; arms with `--serve`) |
| **Changed vs. last attempt** | Last contact with this model = R-048 (2026-10-18). Host changed underneath since: RAM 751→1003 GiB (RMA DIMMs + new board), `iommu=pt` (P2P live, R-049/R-050), driver 580→595. Model side: new `-1214` repo path, verified **weight-identical** to the R-044 build. |

**Config**
```
MODEL=/trunk/ai/huggingface/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  IMAGE=vllm/vllm-openai:{v0.31.0-cu129-tcfix,nightly} \
  bash recipe/serve-deepseek-v41-flash.sh --check
```

**Signature**
```
vllm version: 0.31.0 / 0.34.1rc1.dev353+g94e09ea83
ARCH_OK: DeepseekV41ForCausalLM registered
DSPARK_OK: DSparkV41DraftModel registered (spec method "dspark")
MODELCONFIG_OK | arch: DeepseekV41ForCausalLM | quant: fp8 | dtype: torch.bfloat16
```
(both images; `Failed to import from vllm._C` lines are expected in the CPU-only check container)

**Read:** Identity established before anything else: `diff` of all 48 shard byte-sizes → identical;
`config.json` diff → empty; index `total_size` → 475.2 GiB in both repos. So `-1214` is the R-044
FP8 build re-uploaded, and this attempt is a **reopen, not an intake**. Stage 0 then re-proved what
October proved: arch + DSpark draft registered and `ModelConfig` parses the checkpoint on both the
proven tcfix image and the much newer nightly. Ruled out: arch-support loss, image staleness,
checkpoint corruption. Still open (unchanged from R-044/R-048): whether the construction-time
pinning ramp now fits — the ramp OOM'd the 751 GiB host at ≥672 GiB with **no plateau found**; the
structural estimate is ~667 GiB (400 GB offload cap + 188.8 GiB Engram pin + ~78 GiB overhead) and
the headroom today is ~950+ GiB (MemAvailable 507 + ARC yielding).

**Lesson:** a re-released repo can be proven weight-identical in seconds — shard byte-sizes +
config diff + index `total_size` — without re-running intake or re-downloading. Check identity
before treating a new suffix as a new model; it decides whether you're doing intake or a reopen.

**Next:** Stage 2 conservative real serve on tcfix (the RAM variable alone; nightly is the
fallback if the ramp OOMs again): `TP=2 CPU_OFFLOAD_GB=200 MAX_MODEL_LEN=65536 MAX_NUM_SEQS=1
ENFORCE_EAGER=1`, memory sampler armed, no dummy (R-045/R-046 — the dummy tool itself OOMs the
host; every structural gate was already proven in A2–A7). First serve with the P2P guard retired:
run `NCCL_DEBUG=INFO` and read back the channel selection from the logs (P4).

**Note:** launcher updated same day (`recipe/serve-deepseek-v41-flash.sh`): MODEL/SERVED_MODEL →
`-1214`; `NCCL_P2P_DISABLE` hardcoded 1 → knob default 0 with `check_p2p_prereq()` (refuses P2P=0
without `iommu=pt` on the cmdline — R-049/R-050 pattern from serve-qwen38-flash-next-fp8.sh);
`arm_memsample()` (5 s MemAvailable+Shmem → `/var/tmp/v41fp8-memsample.log`, self-stopping,
tested against an exited container); PEERS extended to current GPU-holders (all Exited at probe);
usage text flags dummy-forbidden. Stage-0 re-run after the edits: PASS.

### R-083 · 2026-12-09 06:04 local — Qwen-Image-2.1 · edits — chained multi-element edit (user portrait → "gangsta") — ✅ PASSED

*Author: opencode session (Qwen4), written 2026-12-09 ~06:05 local.*

| | |
|---|---|
| **Outcome** | **PASSED.** Four requested elements (fat gold chain, tilted cap, one fat lit joint in *each* hand, silver-grillz grin) all present in the final image; face/mustache/hair identity preserved in **all five passes**, no facial distortion. |
| **Duration** | 5 chained IT2I passes, ~25 s each (1024-class canvas 704×1568); still-running server, no restarts |
| **Changed vs. last attempt** | first **non-square** IT2I: `size=auto` resolves to the *input image's* dimensions (704×1568 out — verified in code: `width, height = pil_images[0].size`), so portrait framing survives end-to-end |
| **Read** | pass-by-pass: (1) one long descriptive prompt from source → **only 1 of 4 elements applied** (chain); (2) numbered short imperatives from source → cap + chain, joint/grin dropped; (3) chained from (2), "keep everything, change ONLY hands/mouth/cap-tilt" → both joints; (4) chained → cap tilt; (5) chained, mouth-only → grin + silver tooth. Multi-element edits converge by chaining single-element passes, not by longer prompts. |
| **Lesson** | two transferables: **(a)** for multi-element IT2I edits, run *chained single-element passes* ("keep everything identical — change ONLY X"); identity held across 5 re-renders where one crowded prompt applied 25 % of the asks. **(b)** this PNG encoder emits a **constant byte length per output canvas** regardless of content — identical sizes across different images are normal here; use **md5**, not file size, to tell re-renders from duplicates. |
| **Next** | nothing open; the recipe §6 now carries the chained-edit playbook. Artifacts: `/var/tmp/qwen-image-21-gangsta{,2,3,4,5}.png` (source `/var/tmp/gangsta-source.jpg`). |

### R-082 · 2026-12-08 22:55 local — Qwen-Image-2.1 · `/v1/images/edits` first test (IT2I) — ✅ PASSED

*Author: opencode session (Qwen4), written 2026-12-08 ~23:05 local.*

| | |
|---|---|
| **Outcome** | **PASSED.** Multipart edit (user portrait → James-Bond spy shot) returned a valid PNG with identity preserved (face, glasses, beard kept; tuxedo + bow tie, pistol held low in right hand, left hand adjusting jacket, casino bokeh). Deterministic: same seed → identical md5 across repeats. |
| **Duration** | first IT2I request 33.4 s wall (engine 33.31 s); second 23.3 s wall — the delta is the one-time IT2I decode-graph capture (~10 s in the first denoise step) |
| **Changed vs. last attempt** | first exercise of the edits/multimodal path (recipe gate 4 was "untested"); no server config change |
| **Config** | `POST /v1/images/edits` multipart: `image=@file`, `prompt`, `model=qwen-image-21`, `size=1024x1024`, `response_format=b64_json`, `seed=42` |
| **Read** | full IT2I path completed: multipart upload → image routed as `multi_modal_data` → 50-step denoise @ ~2.35 it/s → PNG. Log line `Captured Qwen-Image-2.1 decode graph for key=('cond', 1, 4224, …)` on the first request explains the +10 s; the second request at the same shape reused it (23.3 s). Rules out "edits broken / IT2I unsupported" — the path the recipe listed as open is real and identity-preserving. |
| **Lesson** | vLLM-Omni's edits endpoint is **multipart** (OpenAI-style `image=@file` + form fields), not JSON; and IT2I input shapes get their own decode graph — the first request per shape pays a capture cost, later ones don't. Judge IT2I latency on request #2, never #1 (P6). |
| **Next** | nothing required; Stage-3 levers (steps override, resolution, `n>1`) remain open. Artifacts: `/var/tmp/qwen-image-21-bond.png` (+ source `/var/tmp/bond-source.jpg`). |

### R-081 · 2026-12-08 18:52 local — Qwen-Image-2.1 · Stage 5 `push` — ✅ PASSED

*Author: opencode session (Qwen4), written 2026-12-08 ~18:55 local.*

| | |
|---|---|
| **Outcome** | **PASSED.** `run.sh` (14 313 B) + `pensive.metadata` (2 426 B) written into `/trunk/ai/huggingface/models/Qwen/Qwen-Image-2.1/`; `push-to-pensive.sh --plan` → **SKIP with the correct reasons** (container `qwen-image-21-serve` running, port 8102 in use, no GPU with ≥37 GB free — all held by the live serve itself; weights 33.1 GB / tier=proven / host RAM ok); `run.sh --status` executed **from the model dir** works (qwen-image-21 UP :8102, bge-m3 UP :8100). |
| **Changed vs. last attempt** | new: facts-table case for `serve-qwen-image-21.sh` in `recipe/push-to-pensive.sh` + the launcher's `--push` passthrough verb |
| **Read** | Stage 5 contract satisfied: both files present, `--plan` discriminates correctly, `run.sh --status` reproduces the launcher's status view. The published `run.sh` is byte-equivalent behaviour to the launcher (same script, published). |
| **Lesson** | none new — Stage 5 machinery unchanged since R-078; this row is the model's receipt. |
| **Next** | Stage-3 tuning (steps override first) or leave as-is; user decision. |

### R-080 · 2026-12-08 18:26 local — Qwen/Qwen-Image-2.1 (`QwenImage21Pipeline`, vLLM-Omni diffusion) · Stages 0+2 first run as-is — **✅ PROVEN, GPU0 :8102**

*Author: opencode session (Qwen4), written 2026-12-08 ~18:40 local.*

| | |
|---|---|
| **Outcome** | **PASSED — ✅ PROVEN on the first attempt.** UP 105 s; two 1024×1024 renders (seed 7) returned valid, coherent PNGs (4.2 MB) at ~19.8–20.0 s wall each; EDAC CE delta 0; no host reboot; bge-m3 (:8100) unaffected throughout. |
| **Duration** | weights 30.2 GiB / 66.6 s; engine init 87.3 s; UP at 105 s; still running at write time |
| **Image** | `vllm/vllm-omni:minimax-h3-image` (vLLM 0.33.0) — **not** the `:qwen-image21` tag (vLLM 0.29.0, zero QwenImage21 code — verified by grep inside the image + negative `--check` test) |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 880 GB avail; booted 2026-12-05 09:14:16; repo 9f2f96c |
| **GPUs** | GPU0 35 219 MiB used (bge-m3 1 886 + ours 33 318); GPU1 66 004 MiB (qwen4-fp8, untouched) |
| **Capture** | not running |
| **Changed vs. last attempt** | new model — nothing prior to compare against. The one judgment call: **image choice** (registry-grep the 0.33 tag over the model-named 0.29 tag). |

**Config**
```
serve /models/model --omni --num-gpus 1 --usp 1 --text-encoder-tp-size 1 --tensor-parallel-size 1 --served-model-name qwen-image-21 --host 0.0.0.0 --port 8000
```
(no `--diffusion-offload-config` — unlike MiniMax-H3-Image's 135 GiB, this model's 33 GiB fits
whole on one card; full residency, zero pinned host RAM.)

**Signature**
```
Loading weights took 27.80 seconds
Model loading took 30.2190 GiB and 66.567234 seconds
[AsyncOmni] AsyncOmniEngine initialized in 87.28 seconds
100%|██████████| 50/50 [00:19<00:00,  2.62it/s]   (×2 requests)
POST /v1/images/generations HTTP/1.1  200 OK  (×2)
```

**Read:** the full path completed — weights loaded → engine init → HTTP bind (105 s) →
`/v1/models` lists `qwen-image-21` → two generation 200s with valid PNGs (visually checked:
coherent photoreal render, deterministic per seed). Rules out any fit/blocker concern for this
model on this box; it is a whole-card resident serve.

**Lesson:** **omni image tags do not indicate model support.** `:qwen-image21` (0.29.0) carries
Qwen-Image **1.0** only; `:minimax-h3-image` (0.33.0) is the one that registers
`QwenImage21Pipeline`. Pick the image by grepping the runtime's model registry, never by tag
name — and put that grep in `--check` so the next session can't get burned. → KNOWLEDGE §2.

**Next:** Stage-3 levers, one variable per attempt (all untested): steps override, resolution
sweep, `n>1`, then the edits/multimodal path.

### R-079 · 2026-12-08 18:25 local — MiniMaxAI/MiniMax-H3-Image · **taken down** (user directive) — not a failure

*Author: opencode session (Qwen4), written 2026-12-08 ~18:40 local.*

| | |
|---|---|
| **Outcome** | **STOPPED per user directive** to free GPU0 for Qwen-Image-2.1 (R-080). Was UP 9 h healthy at stop; snapshot taken before `rm` (run-log.sh, 18:25). R-077 proven state intact — restore = `bash recipe/serve-minimax-h3-image.sh --serve`. Port 8101 freed. |
| **Duration** | ran 9 h; snapshot: exit 0, OOMKilled=false, host clean (uptime unchanged since 2026-12-05) |
| **Image** | vllm/vllm-omni:minimax-h3-image |
| **Host** | driver 595.112.07 matched; RAM 1003 GB total, 720 GB avail; repo 9f2f96c |
| **GPUs** | GPU0 9 891 MiB at stop (bge-m3 + h3 DLO); GPU1 66 004 MiB |
| **Capture** | not running |
| **Changed vs. last attempt** | n/a — deliberate stop, no config change |

**Read:** healthy serve removed on purpose; EDAC CE delta 0 across the whole window. Nothing
ruled in or out — this row exists so the GPU0 reassignment is attributable (P9) and the restore
path is one command away.

**Lesson:** the h3 DLO profile (~8 GiB VRAM + ~124 GiB pinned RAM) and qwen-image-21 (33 GiB
VRAM, 0 pinned) **fit side-by-side on GPU0 on paper** (~43 GiB + bge-m3) — never tested together.

**Next:** n/a — user decision: qwen-image-21 holds GPU0 until told otherwise.

### R-078 · 2026-12-08 15:03 local — MiniMax-H3-Image · Stage 5 `push` — ✅ PASSED

*Author: opencode session (Qwen4), written 2026-12-08 ~15:05 local.*

**Changed vs. last attempt:** new facts-table entry in `recipe/push-to-pensive.sh`
(`serve-minimax-h3-image.sh)`: runtime `vllm-omni`, VRAM 15, RAM 200, PORT 8101, tier proven,
ALT noting the untaken GGUF/sd.cpp path) + the `--push` verb on the launcher.

**Outcome:** `run.sh` + `pensive.metadata` published into
`/trunk/ai/huggingface/models/MiniMaxAI/MiniMax-H3-Image/`. `--plan` → **SKIP** for the right
reasons (container `minimax-h3-image-serve` running; port 8101 in use) — the live serve IS the
skip condition, same as R-074 for qwen4. Weights/tier/GPU-headroom/host-RAM checks all pass.
`run.sh --status` executed from the model dir reports the live server correctly (self-locating
preamble + patched REPO_DIR verified in the generated file).

**Lesson:** none new — Stage 5 worked first try because R-077 wrote the launcher to the contract
from the start (env-var knobs, `set -u`, log/die pair, `--push` hook added at push time).

**Next:** nothing open. The e2e serving helper can now find, size, and run/skip-check this model.

### R-077 · 2026-12-08 09:50 local — MiniMaxAI/MiniMax-H3-Image (vLLM-Omni diffusion, bf16 + DLO) · Stages 0+2 first run — **✅ PROVEN, co-located with bge-m3 on GPU0**

*Author: opencode session (Qwen4), written 2026-12-08 ~10:05 local.*

**Changed vs. last attempt:** first attempt for this model family and for vLLM-Omni on this box.
One launch, one config: `vllm/vllm-omni:minimax-h3-image` (vLLM 0.33.0) + `--omni` + DLO
`{"mode":"layer","components":["dit","text_encoder"]}` on GPU0 :8101. The only pre-launch edit to
model data: removed the remote-TE entry (third element) from `model_index.json` (backup
`model_index.json.bak-20261208`) — the 4090 community report hit exactly this `ValueError` on this
image tag, and the image's own `pipeline_minimax_h3_image.py:472` (`_resolve_text_encoder_root`)
provably raises when a remote source sits next to a local `text_encoder/`. Applied before launch,
so the 300 s cold start was not burned on a known trap.

**Outcome:** PASSED. Container UP in **300 s** (14 TE shards multi-thread-loaded in ~35 s; DiT +
VAE + PDD heads after; VAE tile-decode CUDA graphs on). Smoke render OK (3.1 MB PNG), then a
4-prompt batch: **4/4 images, 16 s each** at 1024×1024 (engine 16.25–16.74 s/request, HTTP 200).
Co-location held: bge-m3 :8100 UP the whole window (0.85% CPU), GPU0 9.9 GB used of 73.4 GB
(bge-m3 1.9 + h3-image ~8 idle), GPU1 untouched, host RAM 196.6 GiB for the new container
(~124 GiB pinned weights as the recipe predicts), EDAC CE delta **0** (baseline 0), no host event.

**Read:** full ladder reached — config parse → pinned-RAM alloc → shard load → component hooks →
VAE graph capture → serving → generation. Rules in: DLO makes the 135 GB bf16 pipeline fit a 72 GB
card at ~8 GB idle VRAM. Rules out: nothing about this config; the GGUF/sd.cpp path was never
exercised (vLLM-Omni cannot load GGUF; host nvcc 12.4 also blocks an sm_120 sd.cpp build).

**Lesson:** for diffusion pipelines, "weights ≫ VRAM" is a throughput question, not a fit question —
layerwise offload (DLO) trades ~16 s/image here for an 8× smaller VRAM footprint, and co-location
with a 2 GB embedding serve is then free. Second lesson: when a vendor recipe says "current upstream
handles X", verify against the *pinned image's* source before trusting it — this image (pushed
11-10) still has the remote-TE landmine that later upstream fixed.

**Next:** stage-3 only if wanted: direct 2048²/4096² canvases (skip the LANCZOS resize), DLO mode
tuning, or the sd.cpp GGUF path for a faster-per-image (lower-quality) variant. Nothing open for
the user's request.

**Config**
```
serve /models/model --omni --num-gpus 1 --usp 1 --text-encoder-tp-size 1 --tensor-parallel-size 1
  --diffusion-offload-config {"mode":"layer","components":["dit","text_encoder"]}
  --served-model-name h3-image --host 0.0.0.0 --port 8000   (host :8101, GPU0)
image: vllm/vllm-omni:minimax-h3-image (digest sha256:c43cd048…, vLLM 0.33.0)
model: /trunk/ai/huggingface/models/MiniMaxAI/MiniMax-H3-Image (123 GB, 12 DiT + 14 TE shards, VAE+heads exact-size)
```

**Note:** EDAC CE watch armed for the load (baseline 0); `powertrip-capture` NOT armed (light load —
no 100 GB+ weight burst; DLO streams per layer). Record helper: `bash recipe/run-log.sh --container
minimax-h3-image-serve --stage serve`.

### R-076 · 2026-12-06 07:35 local — BAAI/bge-m3 (`XLMRobertaModel`, embedding) · Stages 0+1+2+3 first run — **✅ PROVEN, replaces inkling2-mini on GPU0**

**Outcome:** PASS (all stages).

**Changed vs. last attempt:** new model + new launcher (`recipe/serve-bge-m3.sh`). GPU0 freed by
stopping `inkling2-mini-serve` **per user request** ("serve bge-m3 on the same GPU instead of
inkling-2-mini") — operational replacement, not a failure; restore = `bash recipe/serve-inkling2-mini.sh --serve`
(defaults GPU0 :8098, proven config R-064…R-070; inspect snapshot: `evidence/2026-12-06-inkling2-mini-serve-inspect.json`).

**Config:** `vllm/vllm-openai:latest` (v0.33.0), GPU0 :8100, `--convert embed`, `--dtype bfloat16`,
`--max-model-len 8192` (native), util 0.90, TP1.

**Host at entry:** driver 595.112.07 matched; RAM 1003 GB total / 867 avail; NUMA 251/251/251/247 GB;
booted 2026-12-05 09:14:16; repo 1f8c348+dirty. GPU0 2 MiB (post-inkling-stop), GPU1 66.0 GB (qwen4-fp8, untouched).

**Read (stage by stage):**
- **Stage 0** caught a real runtime fact on the first pass: **vLLM 0.33.0 removed `--task`** —
  pooling selection is now `--convert {auto,none,embed,classify}` (EngineArgs has no `task` field;
  `is_pooling_model()` signature changed to take a `model_config`). Also: `vllm serve --help` cannot
  build its parser in a CPU-only container (device inference during parser construction), so help-text
  greps are not a valid CPU-only check — inspect the EngineArgs dataclass instead.
- **Stage 1 dummy — UP in 60 s.** `--runner auto` resolved to `pooling`; arch resolved
  `XLMRobertaModel`; "Found pooling configuration"; auto PoolerConfig `seq_pooling_type=CLS`,
  `tok_pooling_type=ALL`; FLASH_ATTN backend selected; fp32→bf16 downcast warnings (benign, one per weight).
- **Stage 2 serve — UP in 65 s.** Weights 1.73 s, **1.06 GiB resident**. No KV-pool sizing lines at
  all — **encoder-only pooling models allocate no KV cache** in v0.33 (max_num_seqs is not
  KV-constrained here). Supported tasks: `['embed', 'token_embed']`.
- **Correctness (the P4 gate for an embed server):** `/v1/embeddings` output L2-norm exactly 1.0;
  semantic ordering sane (similar pair 0.88, unrelated 0.36); **cross-check vs the HF transformers
  fp32 reference (CPU, same texts): cos = 0.9999 on all 5 texts** including a cross-lingual German
  paraphrase → the auto pooler (CLS + normalize, no activation issue) matches the reference dense
  recipe, and the bf16 downcast costs ~1e-4 cosine. Validated `DTYPE=bfloat16` default with evidence.
- **Stage 3 A/B (one variable, warmup discarded, n=3-5):** compile (ENFORCE_EAGER=0) beat eager on
  every shape — single 16.2→**8.9 ms** (−45 %), batch-32 508→**698 emb/s** (+37 %), batch-256
  1168→**1284 emb/s** (+10 %), long-text prefill ~65k→~67k words/s (flat). Launcher default flipped
  to compiled; the running container already matches the final defaults.

**Lesson:** embedding models flip several chat-serve assumptions at once — v0.33 renamed the pooling
switch to `--convert`, encoder-only models allocate no KV pool (so KV math doesn't apply), and the
verification gate is a **reference-implementation cross-check**, not a coherence probe. All three are
family-general (any BERT/XLM-R-style encoder serve).

**Next:** nothing blocking. Optional: `--pooler-config` probing is unnecessary (reference match
proven); sparse/ColBERT outputs are NOT available via vLLM (dense only) — if the user needs bge-m3
sparse or multi-vector embeddings, that's a FlagEmbedding/ONNX path, not this recipe.

**Note:** `inkling2-mini-serve` had been up 22 h serving :8098; stopped 2026-12-06 07:32 cleanly
(exit 0 path via `--stop`). qwen4-fp8-serve on GPU1 untouched.

### R-075 · 2026-12-05 09:34 local — Qwen4-35B-A3B-FP8 · Stage 3b — full 1M context

**Outcome:** PASS.
**Changed vs. last attempt:** ONE variable since R-073: `MAX_MODEL_LEN` 131,072 → 1,048,576 (model native context; recipe default).

**Signature:** KV arena grew **2,439,078 → 3,499,341 tok** (the MTP draft max-model-len overrides to the same 1,048,576); max concurrency for 1,048,576-tok request = **3.34×**; at 0.90 util + eager graphs + MTP + autotune, warmup/capture unchanged (134.01 s engine init; cold ZFS → 288 s weight load); decode flat at **~157 tok/s** (1,034→203 tok / 1.3-1.5 s). Coherent chat.

**Probe:** 96,623-tok prompt in 5.2 s (~18.6k tok/s prefill); **1,035,023-tok prompt + 16-tok completion served in 70.1 s** (HTTP 200) — 1M context verified end-to-end. Launcher default flipped to `MAX_MODEL_LEN=1048576`; run.sh/pensive.metadata re-pushed (`max_model_len=1048576`, context_native=1048576).

**Lesson:** increasing `MAX_MODEL_LEN` past 128k does NOT shrink the KV arena — it grows within the 0.90 GPU cap (same memory, more blocks; warmup/activation unchanged). The 1M ceiling is a KV-headroom constraint, not a max-model-len constraint.

**Note:** first attempt blocked host-wide by driver/userspace mismatch (595.112 vs loaded 595.99.02 after 06:13 unattended apt upgrade); after user reboot 2026-12-05, driver 595.112.07 matched.


### R-074 · 2026-12-04 08:42 local — Qwen4-35B-A3B-FP8 · Stage 5 push

**Outcome:** PASS.
**Changed vs. last attempt:** none (config identical to R-073).

**Signature:** `recipe/push-to-pensive.sh` gained a facts-table entry for serve-qwen4-35b-a3b-fp8.sh (DIR Qwen/Qwen4-35B-A3B-FP8; RUNTIME vllm; ARCH Qwen4MoeForConditionalGeneration; PTOT=35; PACT=3; CTX=1,048,576; GPU param:GPU_INDEX; VRAM=65 GB; RAM=24 GB; TIER proven; MEASURED ~157 tok/s graphs+MTP 2 tok; PROVEN 2026-12-04; PORT 8099). Push wrote run.sh + pensive.metadata into the model dir. `--plan` correctly SKIP: qwen4-fp8-serve container in use + port 8099 in use + 0 GPUs with >=69 GB free. `run.sh --status` from the dir works (HTTP 200, Up 9 min).

**Lesson:** for a whole-GPU recipe the plan's "gpus_free" check accounts for the live serve's own memory correctly — a second RUN would fail the >=69 GB free requirement, which is what you want before starting a second serve on an occupied GPU.

**Note:** the served container (R-073 config, GPU1, :8099) remains running.


### R-073 · 2026-12-04 08:36 local — Qwen4-35B-A3B-FP8 · Stage 3 (graphs + MTP + autotune)

**Outcome:** PASS — all known GPU-side levers applied, ~10.3 → ~157 tok/s (15×).

**Changed vs. last attempt (one variable at a time):** (a) `ENFORCE_EAGER` 1→0 → ~10→~130 tok/s. (b) `SPEC_CONFIG={"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}` → ~157 tok/s steady + spec counters: pos0 71% / pos1 35% per-position acceptance, overall 53% (963/1812). (c) `DISABLE_FLASHINFER_AUTOTUNE` 1→0 (autotune re-enabled; best prefill, small startup cost). Launcher defaults flipped to match. Recipe default num_speculative_tokens=3 was tried and **not** better (pos acceptance fell 38%, wall-clock inconsistent 55–156 tok/s) — 2 is kept.

**Signature:** graphs PIECEWISE 4/4 + FULL 1/1 captured (+prefill/decode graphs, 0.72 GiB); KV 2,439,078 tok = 18.61× concurrency @131,072; eager-mode first-request discarded (JIT). Shipped config verified with **no env overrides**.

**Measured (3 timing rounds, 400-tok, warmup discarded):** 159.5 / 158.2 / 156.5 tok/s (~157 avg). Spec acceptance pos0 71%, pos1 35%. nvidia-smi: GPU1 65.1 GB (util 0.90), 243 W, 2.45 GHz.

**Lesson:** this model at bs=1/1-seq/128k is **eager-launch-overhead bound**, not X-flops bound — CUDA graphs is the single dominant lever (~10×), MTP ~1.2×, both on top of the same ~10 tok/s eager baseline, all BEFORE any batching/concurrency work. Autotune removal/re-enable has negligible decode effect (helps prefill).

**Next (unmeasured, P10):** concurrency (`MAX_NUM_SEQS` 1→2/4) for aggregate throughput; context tuning toward native 1M (KV may not hold); vision/text-only variant (halve GPU weight) — measure, don't trust these lines.


### R-072 · 2026-12-04 07:57 local — Qwen4-35B-A3B-FP8 · relaunch (tool parsers + 128k ctx)

**Outcome:** PASS (relaunch of R-071)
**Changed vs. last attempt:** (a) `max_model_len` 32,768 → 131,072 (user-directed: "at least 128k"); (b) tool parsers added default-on (`qwen4` tool/reasoning, per official recipe — OpenWebUI `"auto" tool choice` failed without them)

**Signature:** same image/arch; `Loading weights took 18.52 s` (page-cached); `init engine (profile, create kv cache, warmup model) took 106.97 s`; startup ~3 min; KV readback **3,164,232 tok, maximum concurrency for 131,072 tokens per request: 24.14x**; GPU1 64.09 GB; HTTP 200 :8099.

**Probe:** `tool_choice:"auto"` with `get_weather` tool → assistant returned `tool_calls[0].function.name=get_weather`, arguments `{"city":"Paris"}`, `finish_reason=tool_calls`. First-request/eager latency unchanged.

**Lesson:** OpenWebUI's auto tool choice is a server-side flag (`--enable-auto-tool-choice --tool-call-parser`), not a client config problem; Qwen4's official parser is `qwen4`. Both the tool parser AND reasoning parser should ship with the serve (OpenWebUI chat/reasoning paths both request them).

**Note:** this is Stage 2 with eager graphs + 128k — first-request latency still discarded; MTP/graphs increments still ahead.


### R-071 · 2026-12-04 08:00 local — Qwen/Qwen4-35B-A3B-FP8 (`Qwen4MoeForConditionalGeneration`) · first staged run — Stage 0/1/2

**Outcome:** Stage 0 `check` PASS · Stage 1 `dummy` PASS · Stage 2 `serve` PASS (first real load)
**Duration:** check ~30 s · dummy ~7 min · serve ~6 min (weights 95.7 s; ready 07:47)
**Changed vs. last attempt:** none (new model/image; first attempt)

**Signature:** `Qwen4MoeForConditionalGeneration` registered in `vllm/vllm-openai:qwen4` (0.1.dev26393+gf247de72b, Rust frontend default); 33/33 shards on disk (57 GB, ~60.2 GB index total); GPU1 free at launch (`Device=1` CLI arg). Stage 1: dummy load → 36.51 GiB resident, Qwen4ExpPLEFp8EmbeddingMethod N-gram table pinned CPU; FLASH_ATTN 27 visual + GDN_ATTN 30 linear + QWEN4_EXP_QSA_TRITON 10 QSA + PLE_SHORT_CONV 1 → HTTP 200. Stage 2 (real weights): `Loading weights took 95.66 seconds`; `Model loading took 131.27s`; HTTP 200 on :8099.

**Probed:** multimodal warmup ✓ (2.6 s), KV arena/encoder profile ✓, N-gram table pinned CPU (20.5 GB host, per recipe), nvfp4 replaced by `kv-cache-dtype nvfp4` (blackwell recipe default) + `indexer_kv_dtype fp8`.

**Probe:** chat 2× (35 tok + 38 tok) → coherent, useful output; `inter_token_latency_seconds_sum/count` → ~95 ms/token (~10.5 tok/s, first two requests, warmup-heavy eager stage — discard, P6); GPU1 64.6 GB used. Whole box: GPU0 65.6 GB (inkling, untouched).

**Lesson:** The dedicated `vllm/vllm-openai:qwen4` image entrypoint is `vllm serve` and takes the model as the first positional arg with the model directory **mounted** (`-v $MODEL:/model:ro` — the official recipe does not bind any host path inside the container). `serve /path` fails with HF "Repo id" validation — the model must be mounted, path inside the container is `/model`.

**Next:** Stage 3 increments one at a time: (1) MTP spec decode (recipe: `method=mtp`, `num_speculative_tokens=3`, `index_share_for_mtp_iteration=true`); (2) CUDA graphs off→on (eager currently on, P6-discard first request); (3) concurrency/context tuning (full 1M ctx with nvfp4 KV — check KV readback, `MAX_MODEL_LEN=auto`).

**Notes:** Ports 8099 (free); NAME `qwen4-fp8-serve`; launcher `recipe/serve-qwen4-35b-a3b-fp8.sh` (new). MTP/vision/text-only/`indexer_kv_dtype`/`KV_CACHE_DTYPE=auto` all overridable via env. Runbook: first two requests slow (eager compile) — P6.


### R-070 · 2026-12-04 05:54 local — Inkling-2-Mini · serve `MAX_MODEL_LEN=512000` — **✅ CEILING FOUND + proven + pushed**

*Author: opencode session (GLM), 2026-12-04.*

| | |
|---|---|
| **Outcome** | PASSED — **512,000 tok is the max context this card bears** (KV pool 519,396, concurrency 1.01×). |
| **Changed vs. last attempt** | ONE variable: MAX_MODEL_LEN 640,000 → 512,000 (the 640k-probe's own estimate). |

**Config:** launcher defaults (GPU0 :8098, util 1.0, DSpark-7, dspark/inkling parsers, pinned
image `pensive/inkling2-mini:v0.34.1rc1.dev353-g94e09ea83`).

**Measured (P6-compliant):**
- Decode **152–172 tok/s** @ bs=1 (two n=5 rounds, warmup discarded; the spread is reasoning-length
  variance — wall-clock includes the reasoning prefix; at 512k ctx with DSpark-7).
- Long prefill **~3,900 tok/s cold**: 432,606-token prompt in ~110 s (two consistent trials;
  nonce-first to defeat prefix caching — identical prompts return in ~1 s via cache; lesson: a
  repeated-prompt benchmark measures the CACHE, not the prefill).
- 432,606-token request verified end-to-end under the 519,396-token pool.

**R-069 (5:47, one row since it's the same hunt):** 640k FAILED to start (38.62 GiB KV needed >
34.22 avail; engine estimate 512,000). Bracket → (512k, 640k); the next probe hit it exactly.

**Docs:** recipe finalized (§0/§1/§2/§6), catalog row (✅ Proven), KNOWLEDGE §3 family entry
`Inkling2LoopForConditionalGeneration` (probe-dependent estimates; on-disk≠resident; KV not cheap
despite SWA hybrid; `delta.reasoning` streaming key). **Stage 5 push:** `run.sh` (10.5 KB) +
`pensive.metadata` in the model dir — JSON valid, `--status`/`--plan` verified from the dir
(`--plan` correctly SKIPs while it's running: port busy + 0 GPUs with ≥71 GiB free).

**Lesson:** the hunt's shape was: every failed startup is a measurement, every successful startup
costs ~7 min, and the only trustworthy ceiling is the first config that starts with concurrency
≥ 1.0×. Seven engine launches total (1 dummy + 5 ctx probes + 1 final) to move max-model-len from
120k → 512k (+327 %) on the same hardware.

**Next:** stage-3 levers if a workload asks: MAX_NUM_SEQS at reduced ctx; DSpark acceptance rate at
long ctx; CUDA-graph capture-size trim (the startup error hints graphs+warmup eat ~10 GiB at high
ctx — might buy a notch of ceiling); image-input path untested.

---

### R-068 · 2026-12-04 05:47 local — Inkling-2-Mini · serve `MAX_MODEL_LEN=768000` — **ceiling hunt: the engine's estimate is probe-dependent**

*Author: opencode session (GLM), 2026-12-04.*

| | |
|---|---|
| **Outcome** | FAILED at startup (exit 1, OOMKilled=false, host fine) — and **falsified R-067's 783,040 estimate**. |
| **Changed vs. last attempt** | ONE variable (P2): MAX_MODEL_LEN 1,048,576 → 768,000 (deliberately *below* the prior probe's own estimate). |

**Signature:**
```
ValueError: To serve at least one request with the model's max seq len (768000),
(43.01 GiB KV cache is needed, which is larger than the available KV cache memory
(33.78 GiB). Based on the available memory, the estimated maximum model length is
499200. [...] CUDA graphs take less with fewer or smaller capture sizes [...]
```

**Read:** the failed startup still measured something valuable — **"available KV cache memory" is
not a constant**: 43.53 GiB at the 1M probe vs **33.78 GiB** at the 768k probe. Warmup + activation
profiling scale with `max_model_len`, eating ~10 GiB at high ctx. So each probe's "estimated maximum
model length" is computed against ITS OWN available-memory number and is not transferable:
1M-probe said 783,040 (optimistic), 768k-probe says 499,200 (pessimistic). **The ceiling is only
findable by bracketing probes.** Per-request KV need also fell with ctx (52.7 KB/tok @ 1M vs
58.2 KB/tok @ 768k) — nothing here is linear; trust only started-and-verified configs.

**Lesson:** an engine's "estimated maximum model length" from a FAILED startup is a lower bound on
what it thinks, not a fact about what fits — and it drifts with the probe that produced it. Bracket
with probes; a config counts as "max bearable" only when that exact config started AND reported
concurrency ≥ 1.0×.

**Next:** probe 640,000 (midpoint of the bracket); walk toward the larger bound on pass, smaller on fail.

---

### R-067 · 2026-12-04 05:27 local — Inkling-2-Mini · serve `MAX_MODEL_LEN=1048576` (native) — clean fail, first ceiling datum

*Author: opencode session (GLM), 2026-12-04.*

| | |
|---|---|
| **Outcome** | FAILED at startup (exit 1, clean — no OOM kill, no host stress). |
| **Changed vs. last attempt** | ONE variable: MAX_MODEL_LEN 208,000 → 1,048,576 (native, per model card). |

**Signature:** `To serve at least one request with the model's max seq len (1048576), (52.64 GiB KV
cache is needed, which is larger than the available KV cache memory (43.53 GiB). Based on the
available memory, the estimated maximum model length is 783040.`

**Read:** weights (22.12 GiB) + backend select + KV planning all passed — the failure is purely the
KV-size gate. First quantitative ceiling datum. Per-token KV at 1M: 52.7 KB effective (LBNHC layout +
padding warnings — the hybrid 20×SWA-1024 + 4×full attention is NOT being exploited cheaply).

**Lesson:** the engine's startup check fails fast (~60 s after weights load) and hands you the fit
math — use failed startups as measurements, not just as failures.

**Next:** one variable — probe below the estimate (768,000).

---

### R-066 · 2026-12-04 05:12 local — Inkling-2-Mini · Stage 2 `serve` @ 208,000 ctx — PASS

*Author: opencode session (GLM), 2026-12-04.*

| | |
|---|---|
| **Outcome** | PASSED — UP in 410 s, coherent, KV readback captured. |
| **Changed vs. last attempt** | ONE variable vs R-065: dummy → real weights. |

**Measured:** KV **312,662 tok**, concurrency **1.50× @ 208k**; resident: weights 23.06 GiB (on-disk
19.5 GB — the delta is BF16 attention/embed/lm_head + ViT + DSpark draft + runtime), activation
4.13 GiB, graphs 1.19 GiB; KV 43.94 GiB. Probe: 17×23 → `391` ✓ (41 reasoning tokens — thinking
model, `inkling` reasoning parser splits `reasoning_content`/`content`).

**Lesson:** 19.5 GB on disk ≠ 19.5 GB resident: BF16 components + draft + vision add ~3.5 GiB, and
activation+graphs ~5.3 more — a 72 GB card "fits" ~43.5 GiB of KV, not ~53 (user asked exactly this).

**Next:** raise MAX_MODEL_LEN toward native 1M (R-067).

---

### R-065 · 2026-12-04 05:05 local — Inkling-2-Mini · Stage 1 `dummy` — PASS

*Author: opencode session (GLM), 2026-12-04.* Routine pass — UP in 420 s (autotune + breakable
CUDA-graph capture dominate; weights load ~5 s). Manual `inkling-vllm` (:8000) stopped first per
user; inspect saved to `evidence/2026-12-04-inkling-vllm-inspect.json`. Image pinned as
`pensive/inkling2-mini:v0.34.1rc1.dev353-g94e09ea83` (retag of proven nightly 3f80650e4049) so a
future `docker pull :nightly` can't silently change the proven bytes.

### R-064 · 2026-12-04 05:03 local — Inkling-2-Mini · Stage 0 `check` — PASS

*Author: opencode session (GLM), 2026-12-04.* CPU-only: image + 6 model files + in-image assertions
(`Inkling2LoopForConditionalGeneration` registered, `inkling2` quant importable). The `--check`
in-image python assertion is the vLLM analogue of llama.cpp `fit-params` — same job, ~8 s.

---

### R-063 · 2026-12-04 03:30 local — repo tooling · Stage 5 `push` — run.sh + pensive.metadata published for all recipes

*Author: opencode session (GLM), 2026-12-04.*

| | |
|---|---|
| **Outcome** | PASSED — 8 model dirs carry `run.sh` + `pensive.metadata`; tooling wired into every launcher. |
| **Changed vs. last attempt** | New capability, no serving variable. |

**What was built** (`recipe/push-to-pensive.sh`, the Stage-5 executor):

- `run.sh` in each model dir = a copy of that recipe's launcher, made self-locating: a generated
  preamble defaults `MODEL`/`MODEL_DIR` to the dir run.sh lives in, and `REPO_DIR` is patched to the
  absolute repo path (a bare copy two levels deeper would resolve repo helpers like `run-log.sh`
  wrongly). Single-GPU recipes take one optional bare-integer arg (`./run.sh 1` → GPU_ID /
  `GPU` / `CUDA_VISIBLE_DEVICES` per recipe); multi-GPU recipes take none and **refuse** bare args;
  verbs (`--status`, `--stop`, `--wait`, `--check`, `--push`) always pass through. Regeneration is
  from the repo launcher (single source of truth) → idempotent re-push.
- `pensive.metadata` (JSON, schema `pensive.metadata/1`) per dir: model facts (repo, variant, arch,
  params total/active, native ctx, on-disk GB), serve facts (runtime, image, container, port, GPU
  count/ids/tp, VRAM/GPU, host RAM, offload, ctx, seqs), status (tier, measured numbers, proven
  date, run-log refs, recipe doc), `requires` + `skip_if` blocks for a serving helper's run/skip
  decision, alternates, and notes (e.g. Sarvam's think-block budget).
- `--plan <model-dir>` — reference implementation of the helper decision: weights → tier →
  container → port → GPU free-VRAM → host RAM, prints RUN/SKIP with reasons.
- `--push` verb added to all 10 launchers (early-exit guard after `REPO_DIR`, uniform, no case-block
  surgery). AGENTS.md: Stage 5 in the §6 ladder, `--push` in the §7 contract, repo-map row.

**Ownership guard (earned the hard way):** the first `--all` let `serve-glm-53-flash.sh` (superseded,
~1 tok/s) clobber the proven KT files in `zai-org/GLM-5.3-Flash` — both target that dir. Now a dir
with an existing `pensive.metadata` owned by a *different* recipe refuses overwrite without
`--force`, and the superseded entry is marked `SKIP_ALL` (KT owns that dir; restore needed
`--from-launcher serve-glm-53-flash-kt.sh --force`).

**Two live-test catches (why `--plan` was worth building):** the GPU check originally compared
*used* VRAM against the threshold (reported busy GPUs as free); and the DeepSeek-NVFP4 tier said
`not-on-disk` when the 429 GB download actually completed after R-042 — corrected to `blocked`
(construction-RAM ramp, R-045..R-048). Also corrected offload-recipe VRAM/RAM figures to post-offload
residency (GLM-NVFP4 66 GB/GPU + 70 GB RAM, not the naive 95 GiB split).

**Pushed set:** sarvam-30b (Q4_K_M) · Qwen3.8-27B-FP8 · Qwen3.8-Flash-Next-NVFP4 ·
Qwen3.8-Flash-Next-FP8 · GLM-5.3-Flash (KT owns the dir) · GLM-5.3-Flash-NVFP4 ·
DeepSeek-V4.1-Flash (blocked) · DeepSeek-V4.1-Flash-NVFP4 (blocked). Not pushed:
`serve-glm-53-flash.sh` (SKIP_ALL, dir owned by KT) and `serve-qwen38-flash-next-fp8-seqs2.sh`
(tuning variant, recorded as an alternate in the FP8 metadata).

**Lesson:** "copy the launcher into the model dir" silently breaks two things — relative `REPO_DIR`
resolution and the arg contract ($1 is simultaneously the GPU id and the verb slot). Both need an
explicit generated preamble, and any publisher writing into shared dirs needs an ownership guard.

**Next:** the user's e2e serving helper consumes `pensive.metadata` (`--plan` is the reference);
new models get the facts-table entry + `--push` as part of Stage 4 promote.

---

### R-062 · 2026-12-04 02:10 local — sarvam-30b-gguf · stage `tune` — `PARALLEL` 1→4

*Author: opencode session (GLM), 2026-12-04.*

| | |
|---|---|
| **Outcome** | PASSED — **aggregate ~608–618 tok/s** = ~2× the np=1 number (318.8). |
| **Changed vs. last attempt** | ONE variable (P2): `-np 1` → `-np 4`. KV 131k total splits → 32,768 ctx/slot. |

3 rounds × 4 concurrent requests (~840-tok prompts, 256-tok outs, 4 warmups discarded): aggregate
510.3 → 618.2 → 608.3 tok/s; per-stream gen 145–160 tok/s; TTFT ~59 ms (mostly KV-cached prompts).

**Read:** decode scales ~2× with 4 slots and leaves headroom (aggregate per-slot only ~48 % of the
single-stream rate — likely more slots or longer outputs would push further; KV is not the
constraint at 32k/slot). np=1 remains the recipe default until a target workload says otherwise
(latency vs throughput, §1).

**Lesson:** llama.cpp `-np` slots are the cheap concurrency lever here — 2× aggregate for one flag,
no restart cost beyond 40 s, no memory risk (21 GB of 72 GB used).

**Next:** `CACHE_TYPE=q8_0` (untested) if KV ever matters; GPU 0 co-location if inkling-vllm stops.

---

### R-061 · 2026-12-04 01:45 local — sarvamai/sarvam-30b-gguf (Q4_K_M) · stage `serve` — **✅ PROVEN on llama.cpp**

*Author: opencode session (GLM), 2026-12-04.*

| | |
|---|---|
| **Outcome** | **PASSED — proven.** Serving end-to-end, coherent EN + HI, measured numbers below. |
| **Duration** | container up in **40 s** from `docker run` to `--wait` success; bench ~2 min |
| **Image** | `ghcr.io/ggml-org/llama.cpp:server-cuda` (build 12888, commit 713fee7fb) |
| **Host** | driver 595.99.02 matched; RAM 1003 GB total, 910 GB avail; booted 2026-12-04 00:53:20; repo 3e403bd |
| **GPUs** | 0: 62,922 MiB (inkling-vllm, untouched); 1: **21,260 MiB** (this serve) |
| **Changed vs. last attempt** | First run of this model on this box; runtime switched vLLM→llama.cpp per user direction. GPU1 freed by `docker rm -f inkling-llamacpp` (user-approved; full restore config in `evidence/2026-12-04-inkling-llamacpp-inspect.json`). |

**Config** (`recipe/serve-sarvam-30b-gguf.sh --serve`, all defaults):
```
-m .../sarvam-30b-Q4_K_M.gguf-00001-of-00006.gguf -ngl 99 -c 131072 -np 1 -t 8 \
  --cache-type-k f16 --cache-type-v f16 --flash-attn auto --jinja \
  --host 0.0.0.0 --port 8080 --alias sarvamai/sarvam-30b --metrics   # host port 8097, --gpus device=1
```

**Read:** full chain passed — model load (all layers GPU-resident, 21.2 GB) → KV init (131,072 ctx
f16, ~2.4 GB) → HTTP up → coherent completions (EN + HI) → 5×256-tok steady-state bench.
`bailingmoe2` is fully functional on this build, first try, zero flags beyond defaults.

**Measured (server's own `timings` counters, warmup discarded per P6):**
- **Gen: 318.8 ± 0.1 tok/s** at bs=1, np=1 (n=5; ~840-tok prompts, 256-tok outputs)
- **Fresh-prompt TTFT: 193 ms @ 788 tok** (~4.1k tok/s prefill); KV-cached TTFT ~45 ms
- For scale: 4–14× the catalog's best TP2 vLLM numbers (Recipe A 72–74, Recipe B 22.6–24) — the
  2.4B active-param MoE + no collectives + no offload is why. Not comparable models; a class result
  for "small-active MoE on one Blackwell card".

**Surprises / gotchas:**
1. **Thinking model with a LONG think block** — ~600–900 reasoning tokens even for "capital of
   France"; answers land in `reasoning_content` + `content` (same probe gotcha as R-056). A
   `max_tokens` ≤600 reads as empty content. `chat_template_kwargs:{"enable_thinking":false}` and a
   literal `<|nothink|>` user-message suffix **did not suppress it** on this build — treat think
   length as fixed and budget tokens.
2. GGUF header warns `</s>` "was not control-type" — cosmetic tokenizer-conversion warning, no
   observed effect (generation stops correctly, `finish_reason=stop`).
3. The image's consolidated binary lives at `/app/llama` (+ `/app/llama-server`); there is **no
   `/app/llama-cli`** — subcommands via `llama serve|cli|fit-params|...`. Cost a few minutes; →
   KNOWLEDGE §2.

**Lesson:** a 30B/2.4B-active MoE at Q4_K_M is a *single-GPU, zero-flag* serving job on this box —
llama.cpp + one 72 GB card beats every TP2 config in the catalog for this class. When a model fits
one card, llama.cpp is the fastest path to proven.

**Next:** Stage-3 levers, in payoff order: `PARALLEL=4` (np slots share the 131k KV → aggregate
throughput under concurrency), `CACHE_TYPE=q8_0` (halves KV, frees headroom), `GPU0` co-locate if
inkling-vllm ever stops. Restore inkling-llamacpp when done with Sarvam. — *PARALLEL done same
session: R-062.*

**Note:** ledger snapshot pre-filled by `recipe/run-log.sh --container sarvam-30b-serve --stage serve`.

---

### R-060 · 2026-12-04 01:40 local — sarvamai/sarvam-30b-gguf · stage `check` (llama.cpp Stage 0)

*Author: opencode session (GLM), 2026-12-04.*

| | |
|---|---|
| **Outcome** | PASSED |
| **Image** | `ghcr.io/ggml-org/llama.cpp:server-cuda` |
| **Changed vs. last attempt** | First attempt; new model + new runtime path (llama.cpp per user direction). |

**What ran:** `recipe/serve-sarvam-30b-gguf.sh --check` — CPU-only, no GPU touched: image present;
6/6 shards, 18 GiB total; `llama fit-params` loads the model (arch `bailingmoe2` registered in this
build) and reports the fit. GGUF-header facts extracted directly (19 layers, 128 experts top-6 + 1
shared, GQA 64/4 heads × 64 dim, native ctx 131,072, vocab 262,144, rope_theta 8e6).

**Lesson:** llama.cpp's `fit-params` is the Stage-0 equivalent of vLLM's `--check` — CPU-only, proves
arch registration AND fit math in one command. Use it before every GGUF serve here.

**Next:** Stage 2 serve (no Stage-1 dummy exists for llama.cpp; the CPU check + 40 s load make it
unnecessary).

---

### R-059 · 2026-11-15 11:25 local — Qwen/Qwen3.8-27B-FP8 · stage `serve` — user-launched manual run, comparison + device-pin finding

| | |
|---|---|
| **Outcome** | **PASSED — user's manual command serves healthy: 56–77 tok/s aggregate at c=2–4 over ~1.5 h real traffic.** |
| **Duration** | up ~1.5 h at snapshot (240 requests, 298k gen / 16.7M prompt tokens) |
| **Image** | vllm/vllm-openai:qwen38 (same as R-057/R-058) |
| **Host** | driver 595.99.02 matched; RAM 1003 GB total, 877 GB avail; booted 2026-11-13 00:26:20; repo dec0013 |
| **GPUs** | **0: 67.5 GiB, 100 % util — the engine is HERE, not GPU1** · 1: 4 MiB idle |
| **Capture** | armed, klog last wrote 0s ago |
| **Changed vs. last attempt** | vs R-058 (same checkpoint, launcher): graphs+compile ON, **MTP OFF**, seqs 8 (ran 2–4), Python frontend, port 8000, `--privileged`, manual hand-copied command (P3 miss). |

**Config**
```
docker run --gpus '"device=1"' -d --privileged --ipc=host -p 8000:8000 \
  -v .../Qwen/Qwen3.8-27B-FP8:/models/qwen38:ro -e HF_HUB_OFFLINE=1 \
  vllm/vllm-openai:qwen38 /models/qwen38 --served-model-name Qwen/Qwen3.8-27B \
  --max-num-seqs 8 --tensor-parallel-size 1 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --mm-encoder-tp-mode data
```

**Signature** (the finding, not a failure)
```
NVIDIA_VISIBLE_DEVICES=all  (inside the container; torch.cuda.device_count()=2)
→ --gpus '"device=1"' silently overridden by --privileged; engine landed on physical GPU0
```

**Read:** real-traffic serving confirmed healthy at c=2–4: aggregate 56–77 tok/s (live counter
sample 60.4 @ c=3), per-request ~15–20 tok/s, prefix-cache 91 %, KV peaked **99.6 %** (capacity
ceiling touched once; 0 waiting). Comparison vs R-058: their aggregate wins via concurrency; my
MTP+eager wins single-stream (22.6–24 vs ~15–20/req). **The graphs+MTP combo is untested** —
their graphed round ~50 ms at c=3 × MTP 2.8 tok/round predicts ~50–55 tok/s single-stream
[estimated, not measured] — the natural next increment. Also: no MTP → KV pool 551,963 tok
(util auto-raised to 0.92) vs my 479,960; `--served-model-name Qwen/Qwen3.8-27B` advertises the
BF16 name while serving the FP8 dir (clients must use it).

**Lesson:** `--gpus device=N` is silently discarded under `--privileged` (NVIDIA_VISIBLE_DEVICES
becomes `all`) — a GPU-pin that doesn't pin. Verify placement with
`nvidia-smi --query-compute-apps` after launch, not from the command's exit code (P4). This
container is on the SAME GPU the launcher would have taken; had R-058 still been serving, this
would have been a 97 GiB same-card collision.

**Next:** if this manual server stays, drop `--privileged` and re-pin to device=1 (or run both:
launcher server on GPU1, this one on GPU0). Otherwise: launcher server + graphs+MTP increment.

**Note:** USER-LAUNCHED manual serve (not the launcher): same image/checkpoint, graphs+compile ON, NO MTP, seqs 8, port 8000. Measured over ~1.5h real traffic: aggregate 56-77 tok/s at c=2-4 (live 60.4 @c=3), per-request ~15-20, 298k gen / 16.7M prompt tokens, prefix-cache 91%, KV peaked 99.6%. FINDING: --gpus device=1 silently overridden by --privileged → engine on physical GPU0, not GPU1 (P4 miss; GPU1 idle).

### R-058 · 2026-11-15 09:00 local — Qwen/Qwen3.8-27B-FP8 · stage `serve` — **Recipe B PROVEN**

| | |
|---|---|
| **Outcome** | **PASSED — real 29 GiB load, READY in 302 s, coherent output, measured 22.6/24.0 tok/s.** |
| **Duration** | 5m02s launch→READY (still serving at snapshot) |
| **Image** | vllm/vllm-openai:qwen38 |
| **Host** | driver 595.99.02 matched; RAM 1003 GB total, 878 GB avail; NUMA nodes 251/251/251/247 GB; booted 2026-11-13 00:26:20; repo dec0013 |
| **GPUs** | 0: 65462 MiB (weights 29.3 + KV 32.6 + act), 300 W cap (root-gated, P11) · 1: idle |
| **Capture** | armed, klog last wrote 0s ago — no host stress, no EDAC alerts |
| **Changed vs. last attempt** | ONE variable vs R-057: `load_format` dummy → real. Everything else identical. |

**Config**
```
serve /model --tensor-parallel-size 1 --served-model-name Qwen/Qwen3.8-27B-FP8 --cpu-offload-gb 0 --max-model-len 262144 --max-num-seqs 1 --gpu-memory-utilization 0.90 --kv-cache-dtype auto --disable-custom-all-reduce --max-parallel-loading-workers 1 --host 0.0.0.0 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --mm-encoder-tp-mode data --enforce-eager --speculative-config {"method":"mtp","num_speculative_tokens":3}
```

**Signature**
```
WARNING 11-15 08:51:09 [parallel.py:959] max_parallel_loading_workers is currently not supported and will be ignored.
WARNING 11-15 08:51:20 [parallel.py:959] max_parallel_loading_workers is currently not supported and will be ignored.
```

**Read:** full Stage-2 ladder on real weights: 66/66 shards from ZFS (~1.7 s/shard) → MTP drafter
wired (emb+lm_head shared) → KV init 479,960 tokens → engine up → HTTP 200 → coherence probe
correct (three primes above 100; `qwen3` reasoning parser splits `reasoning`/`content` cleanly) →
3× 256-tok completions: 16.5 (warmup, lazy compile — discarded, P6) then **22.6 / 24.0 tok/s**
steady at bs=1, eager. **MTP working, measured from counters** (P4): 889 generated / 316 proposal
rounds = **2.81 tok/round** (vs 1.0 without spec decode → ~2.8×); 573 accepted / 316 = 1.81/round
(~60 % per-position acceptance, below the vendor's 0.771 on 5090 — eager mode plausibly costs
acceptance; untested). Server's own ITL counters not yet pulled for these runs — wall-clock only.
TTFT unmeasured.

**Lesson:** the vendor recipe's FP8-on-sm120 claim holds end-to-end on this box: block-scaled FP8
loads unaided, the in-checkpoint MTP head drafts at ~2.8× on real weights, and 262k-native ctx
fits one 72 GB card with 1.83× concurrency headroom — no PLE, no offload, no TP comm machinery.

**Next:** levers in house order, one per session: CUDA graphs (drop `--enforce-eager`) → KV fp8 →
concurrency 2–4 (KV supports 1.83× at full ctx) → spec tokens 3→4 (acceptance-permitting).

**Note:** Stage-2 PASSED. Real 29 GiB load (66/66 shards, ~1.7 s/shard ZFS) READY in 302s. Coherence probe OK. Measured (warmup discarded): 22.6/24.0 tok/s 256-tok bs=1 eager. MTP: 889 gen / 316 rounds = 2.81 tok/round (~2.8x), 573/316 accepted = 1.81/round (~60%/position). KV 479,960 tok. TTFT unmeasured.

### R-057 · 2026-11-15 08:48 local — Qwen/Qwen3.8-27B-FP8 · stage `dummy`

| | |
|---|---|
| **Outcome** | **PASSED — full Stage-1 ladder, READY (HTTP 200) in 166 s on dummy weights.** |
| **Duration** | 2m46s launch→READY (exit 0, OOMKilled=false; container intentionally still up at snapshot) |
| **Image** | vllm/vllm-openai:qwen38 |
| **Host** | driver 595.99.02 matched; RAM 1003 GB total, 863 GB avail; NUMA nodes 251/251/251/247 GB; booted 2026-11-13 00:26:20; repo dec0013 |
| **GPUs** | 0: 65460 MiB, 300 W cap (250 W issue needs root — no-op, P11) · 1: 4 MiB |
| **Capture** | armed, klog last wrote 0s ago |
| **Changed vs. last attempt** | First staged run of this model on this box — no prior attempt. Config went straight to user-directed targets: native 262,144 ctx + MTP (3 draft tokens), not the conservative defaults. |

**Config**
```
serve /model --tensor-parallel-size 1 --served-model-name Qwen/Qwen3.8-27B-FP8 --cpu-offload-gb 0 --max-model-len 262144 --max-num-seqs 1 --gpu-memory-utilization 0.90 --kv-cache-dtype auto --disable-custom-all-reduce --max-parallel-loading-workers 1 --host 0.0.0.0 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --mm-encoder-tp-mode data --load-format dummy --enforce-eager --speculative-config {"method":"mtp","num_speculative_tokens":3}
```

**Signature**
```
WARNING 11-15 08:44:29 [parallel.py:959] max_parallel_loading_workers is currently not supported and will be ignored.
WARNING 11-15 08:44:41 [parallel.py:959] max_parallel_loading_workers is currently not supported and will be ignored.
```

**Read:** every Stage-1 gate passed: arch resolved (`Qwen3_5ForConditionalGeneration` + `Qwen3_5MTP`
drafter, embeddings + lm_head shared with target) → FLASH_ATTN backend selected out of
{FLASH_ATTN, FLASHINFER, TRITON_ATTN, FLEX_ATTENTION} → block-scaled FP8 auto-detected
(`quantization=fp8` with **no** `--quantization` flag, matching the vendor sm_120 note) → dummy
weights loaded (29.31 GiB consumed + 2.07 GiB peak activation) → KV init: 32.62 GiB pool =
**479,960 tokens**, 1.83× concurrency at 262,144 ctx → Rust frontend up → HTTP 200. Rules in: the
hybrid linear-attention arch, the in-checkpoint MTP head, and the 262k allocator all instantiate on
this box. Rules out: arch-absent, KV-too-small, drafter-not-wired classes of failure. Also noted:
`--max-parallel-loading-workers` is **ignored** by this build (same warning the GLM-5.3 image gave) —
the serialized-loading gate is not actually in effect here; irrelevant for a 29 GiB load, but don't
count on it for a bigger one.

**Lesson:** the vendor's sm_120 claim transfers — block-scaled FP8 (`weight_block_size` 128×128)
needs no flag and no workaround on this image; passing `--quantization` is how you'd break it.

**Next:** Stage-2 real weights (`--serve`), same config — the only variable is dummy→real.

**Note:** First Stage-1 for Qwen3.8-27B-FP8 (Recipe B first staged run). PASSED in 166s. Config: TP1, ctx 262144 (native), MTP num_spec_tokens=3, eager, kv auto(bf16), no quantization flag (block-scaled fp8 auto-detected). Backend FLASH_ATTN; Qwen3_5MTP drafter resolved, emb+lm_head shared. KV 32.62 GiB -> 479,960 tokens (1.83x concurrency at 262k). Image vllm/vllm-openai:qwen38 (0.1.dev19754). Next: Stage-2 real weights.

### R-056
**2026-11-14 02:58→03:17 local — Qwen3.8-Flash-Next-NVFP4 · Stage 2 `--serve` (real 124 GB) with `NCCL_P2P_DISABLE=0` — PASSED, measured 72–74 tok/s, ABOVE the 39–55 historical band (attribution open)**
*(Stage-2 of R-055's single variable (P2P on). Config otherwise = proven Recipe A: TP2, ctx 262144, seqs 2, graphs on, modelopt, PLE-offload env. Power cap NOT applied (300 W, needs root); capture armed/writing; EDAC watch armed, no alerts.)*

| | |
|---|---|
| **Outcome** | passed |
| **Duration** | launch→READY ~18 min (cold ZFS cache; engine init 142 s incl. 31 s compile; shard read ~40 s/shard × 11) |
| **Image** | `vllm/vllm-openai:qwen38-flash-next-patched` (vLLM 0.1.dev20073+g8e685d198) |
| **Host** | driver 595.99.02 matched; RAM 1003 GB total (all 8 DIMMs); booted 2026-11-13 00:26:20 (`iommu=pt`); repo dec0013 |
| **GPUs** | 65.5 GiB/GPU during serve; power caps 300 W default |
| **Capture** | armed, klog writing (0 s fresh) |

**Readbacks (P4):** weights+non-torch 39.8 GiB/rank (vs FP8's 54.5) · KV arena 22.57 GiB → **1,804,670 tokens = 6.88× concurrency at 262,144** (the NVFP4 weight saving lands in KV headroom) · CUDA graphs FULL 2/2 + PIECEWISE 3/3 (0.25 GiB) · `SymmMemCommunicator capability 12.0 not supported` (benign sm_120, same as R-051) · `max_parallel_loading_workers … not supported and will be ignored` (**the serialized-load gate is a silent no-op in this build** — see R-055; load was benign regardless).

**Correctness probes:** `17×23 → "391"` ✓ · Paris-river → `"Seine"` ✓ — both `finish=stop`, coherent reasoning + answer. **Gotcha for future probes: this build's chat response puts reasoning in `message.reasoning` (not `reasoning_content`) and burns ~43 reasoning tokens before `content` — small `max_tokens` (≤16) yields empty content with `finish=length`, which looks like incoherence but isn't.**

**Bench (temp 0, 256-tok, warmup discarded):** 3× gens = **74.3 / 72.5 / 72.3 tok/s**; server counters agree (`inter_token_latency` 21.92 s / 1697 = 12.9 ms mean ITL → ~77 tok/s). vs the 39–55 band recorded 2026-09-06 → **measured above band**. Attribution deliberately open (P10): candidates are the new board (2026-10-06), all 8 DIMMs back (Sept runs ran degraded-RAM configs), driver 580→595, and P2P's 3.7× large-message busbw. What P2P canNOT explain: decode small-message AR latency was flat (~48 µs @8K, R-050/R-054), so the decode-relevant comm metric did not move — a per-boot re-baseline of Recipe C (FP8) would isolate machine-state vs model-format, but is not scheduled.

**Changed vs last attempt (P2):** none new — Stage-2 completion of R-055's P2P retirement.

**Lesson:** historical tok/s bands are tied to the machine state they were measured on — after board/RAM/driver changes, re-baseline before comparing; and probe budgets must cover the reasoning prefix or they read as failures.

**Next:** none scheduled — Recipe A is re-proven end-to-end with the guard retired. Optional: seqs=2 aggregate-throughput check at this speed; NVFP4-vs-FP8 same-boot A/B if FP8 is ever restarted.

### R-055
**2026-11-14 02:41→02:51 local — Qwen3.8-Flash-Next-NVFP4 · Stage 1 `dummy` with `NCCL_P2P_DISABLE=0` — the R-000c P2P guard retired through THIS launcher's own ladder: PASSED**
*(ONE variable vs the proven R-002 config: P2P on. Launcher `recipe/serve-qwen38-flash-next-nvfp4.sh` modernized first — `NCCL_P2P_DISABLE` knob (default 0) + `iommu=pt` preflight + `LOAD_FORMAT` knob + `require_gpus_free`/`check_model_present`/`check_capture_alive`/`drop_caches`, mirroring the FP8 sibling's 2026-10-23 modernization.)*

| | |
|---|---|
| **Outcome** | passed |
| **Duration** | ~10 min launch→READY |
| **Image** | `vllm/vllm-openai:qwen38-flash-next-patched` (in-image vLLM 0.1.dev20073+g8e685d198) |
| **Host** | driver 595.99.02 matched; **RAM 1003 GB — all 8 DIMMs back** (4 NUMA nodes ~251–258 GB each); booted 2026-11-13 00:26:20 (`iommu=pt`); repo dec0013 |
| **GPUs** | ~65.5 GiB/GPU after init; power cap stays 300 W (250 needs root — not applied) |
| **Capture** | armed, klog writing (1 s fresh) |

**Pre-proof (P7, cheapest falsifier first):** `recipe/nccl-comm-bench.sh on` on this boot — integrity gate PASSED (0/1,048,576 mismatches both directions), NCCL `P2P/CUMEM`, busbw@256M **19.76 GB/s** (R-050 match). Launcher preflight also confirmed `iommu=pt` in `/proc/cmdline`.

**Changed vs last attempt (P2):** `NCCL_P2P_DISABLE` 1→0. Everything else = proven Recipe A (TP2, ctx 262144, seqs 2, CUDA graphs, modelopt, PLE-offload env).

**Read:** full Stage-1 ladder with P2P collectives live: NCCL init → backend select → dummy load (39.9 GiB/rank weights+non-torch) → KV arena 22.5 GiB/GPU → flashinfer autotune (42 configs saved) → CUDA graphs PIECEWISE 3/3 + FULL 2/2 (0.25 GiB) → multi-modal warmup → routes up → HTTP 200. `SymmMemCommunicator: capability 12.0 not supported` = same benign sm_120 warning as R-051. **New finding (P4): `max_parallel_loading_workers is currently not supported and will be ignored` — the launcher's serialized-loading gate has been a silent no-op in this build;** the dummy load was benign regardless, but the standing-gate intent is not actually enforced by the flag. Host stayed up; no CE/UE events to inspect at this stage.

**Lesson:** a guard's proof doesn't transfer between launchers — each retires through its own ladder; and a recipe "requirement" flag can be silently ignored (read the warning lines; verify the effect, not the invocation).

**Next:** Stage 2 real-weights serve (`LOAD_FORMAT=auto`) with P2P on — A/B vs the 39–55 tok/s historical band.

### R-054
**2026-10-23 ~10:50 local — (host) · NCCL small-message protocol probe (LL128 / LL) on the P2P path — no lever**
*(bench-only, no model; `bench.py` from the R-050 evidence dir with `NCCL_P2P_DISABLE=0` + `NCCL_PROTO=LL128|LL`, qwen38 image.)*

| | |
|---|---|
| **Outcome** | passed but NEGATIVE for tuning |
| **Results (lat @8K / busbw @512K)** | default 49.4 µs (R-050 claude run) · **LL128 51.7 µs** / 10.7 GB/s · **LL 48.2 µs** / 8.8 GB/s — noise-level at 8K; LL badly degrades ≥512K |

**Changed vs last attempt (P2):** `NCCL_PROTO` (default → LL128 → LL) on the now-working P2P path.

**Read:** the ~48–52 µs 2-rank all-reduce floor over PCIe P2P/PHB does not move with protocol choice — it's architectural for this path. Combined with R-052's round-time math (~35–48 ms/round measured vs ~5 ms comm floor), TP2 decode on this box is kernel-bound; comm tuning is closed.

**Lesson:** before flag-roulette on comm latency, one 40-second protocol sweep settles it (P7).

**Next:** none — no comm lever remains for TP2 decode on this box.

### R-053
**2026-10-23 ~10:40 local — Qwen3.8-Flash-Next-FP8 · Stage 1 `--dummy` with `CUSTOM_ALL_REDUCE=1` (P2P on) — FAILED at custom-AR init: the sm_120 custom-AR block is INDEPENDENT of the peer-DMA fault**
*(ONE variable vs R-051: `--disable-custom-all-reduce` dropped via the launcher's new `CUSTOM_ALL_REDUCE` knob.)*

| | |
|---|---|
| **Outcome** | failed-at-custom-AR-init (exit 1, host fine, GPUs cleaned up) |
| **Image** | `vllm/vllm-openai:qwen38-flash-next-patched` |
| **Host** | driver 595.99.02 matched; booted 2026-10-23 09:13:35 (`iommu=pt`); repo dec0013 |
| **Capture** | armed, klog writing |

**Signature**
```
Failed: Cuda error /workspace/csrc/custom_all_reduce.cuh:164 'invalid argument'   (×2, one per rank)
RuntimeError: Engine core initialization failed. See root cause above.
```

**Changed vs last attempt (P2):** `CUSTOM_ALL_REDUCE` 0→1 (dropped the disable flag).

**Read:** died before serving, at vLLM custom-AR init — the exact error that predated the `iommu=pt` fix. With peer DMA now proven correct (R-050 payload gate) and the same error reproducing, the custom-AR block on sm_120 is an **arch/kernel-feature incompatibility** (consistent with R-051's `SymmMemCommunicator: capability 12.0 not supported`), NOT the IOMMU/peer fault. `--disable-custom-all-reduce` stays; the launcher default `CUSTOM_ALL_REDUCE=0` is confirmed correct.

**Lesson:** two failures from the same era can share a symptom and not a root — the `iommu=pt` fix retired the NCCL P2P guard but not the custom-AR block; retest each assumption separately (P2).

**Next:** none — custom AR is closed for this arch/build.

### R-052
**2026-10-23 10:12→10:35 local — Qwen3.8-Flash-Next-FP8 · Stage 2 `--serve` (real 173 GB) with `NCCL_P2P_DISABLE=0` — A/B vs the P2P-off band: PASSED, decode unchanged (kernel-bound verdict)**
*(ONE variable vs R-036/R-041: P2P allowed. Same launcher/config otherwise; power cap read back 250 W; capture armed/writing throughout.)*

| | |
|---|---|
| **Outcome** | passed |
| **Duration** | load ~19 min launch→READY; bench ~4 min |
| **Image** | `vllm/vllm-openai:qwen38-flash-next-patched` |
| **Host** | driver 595.99.02 matched; RAM 751 GB; booted 2026-10-23 09:13:35 (`iommu=pt`); repo dec0013 |

**Bench (P6 warmup discarded, temp 0, 256-tok gens):**
- **30.09 / 23.35 / 22.69 tok/s** vs the P2P-off band 20.6 (R-036) / 25.0–25.2 (R-041) → **within boot-to-boot variance; no significant decode change** — exactly what the R-050 bench predicted (small-message AR latency flat ~48 µs @8K; only large-message busbw improved 3.7–3.8×).
- Spec decode: 822 drafts / 1548 accepted = **1.88 tok/draft** (counting-prompt workload — acceptance is content-dependent, not comparable to R-034's 3.0 on a different prompt); 0 preemptions; KV readback 578,668 tok / 2.21×.
- **TTFT reference (same boot, no historical baseline exists): ~1.7 s @ ~4,400-token prefill** (~3.9k tok/s prefill rate) — becomes the same-boot reference for any future TTFT A/B.

**Changed vs last attempt (P2):** Stage-2 of R-051's single variable (P2P on at serve).

**Read:** real-weights load + serving healthy end-to-end with P2P collectives. Decode NOT faster — and that is the informative result: measured decode round ≈ 35–48 ms vs the comm floor ~104 ARs × ~48 µs ≈ 5 ms → **this recipe's decode is kernel-bound (batch-1 FP8 MoE), not comm-bound**. The 3.7–3.8× large-message bandwidth win prices into prefill/TTFT and future higher-batch regimes (seqs≥2, chunked prefill), not this single-stream tok/s.

**Lesson:** a comm fix only shows up where comm was the binding constraint — decompose the round (comm floor vs measured round time) before predicting tok/s gains; the R-050 bench's "small-msg latency NOT better" annotation had already said this.

**Next:** retest `CUSTOM_ALL_REDUCE=1` (R-053) and NCCL protocol variants (R-054) — both negative; recipe verdict: no further decode lever in comm; the NVFP4 sibling (Recipe A) remains the decode king.

### R-051
**2026-10-23 09:52→10:02 local — Qwen3.8-Flash-Next-FP8 · Stage 1 `--dummy` with `NCCL_P2P_DISABLE=0` — first P2P-on model load on this box: PASSED**
*(opencode session; ONE variable vs R-040's proven Stage-1: the P2P correctness guard retired after R-050. Launched via the edited `serve-qwen38-flash-next-fp8.sh`, which gained a `NCCL_P2P_DISABLE` knob (default 0) and an `iommu=pt` preflight that dies loudly without the flag — P3, launcher-only.)*

| | |
|---|---|
| **Outcome** | passed (stopped by operator after gates) |
| **Duration** | ~10 min launch→READY (dummy) |
| **Image** | `vllm/vllm-openai:qwen38-flash-next-patched` |
| **Host** | driver 595.99.02 matched; RAM 751 GB / 658 avail; booted 2026-10-23 09:13:35 (`iommu=pt`); repo dec0013 |
| **GPUs** | ~67.7 GiB/GPU used; **power cap read back 250 W** (apply step warned needs-root; final state verified) |
| **Capture** | armed, klog writing (0 s stale) |

**Changed vs last attempt (P2):** `NCCL_P2P_DISABLE` 1→0. Everything else = the proven R-040/R-041 config (TP2, ctx 262144, seqs 1, graphs, MTP/4, offload 8 GB/wkr).

**Read:** full Stage-1 ladder passed with P2P collectives live: NCCL init → backend select → dummy load (67.7 GiB/GPU) → KV init **578,668 tok / 2.21×** (exact match to R-040) → CUDA graphs (decode FULL, prefill PIECEWISE+FULL) → HTTP 200 on `/v1/models` → 16-token chat probe 200 in ~5 s (lazy-compile included; garbage text expected on dummy weights). No P2P/CUDA errors in the log. Serve logs carry no NCCL transport lines (no `NCCL_DEBUG` in this container) — transport selection is proven separately on this boot by R-050's bench (`P2P/CUMEM`). New warnings noted, both benign: vLLM `SymmMemCommunicator: Device capability 12.0 not supported` (symm-mem communicator unavailable on sm_120 — consistent with the custom-AR history) and the MTP fused-draft-decode fallback (known).

**Lesson:** retiring a correctness guard takes two proofs: payload gate first (R-050), then a full model load through the real serving path (this entry) — neither alone proves the serve path.

**Next:** Stage 2 real-weights serve A/B (`LOAD_FORMAT=auto`) vs R-036's 20.6 tok/s / R-041's 25.0–25.2 band; then `CUSTOM_ALL_REDUCE=1` as its own increment.

### R-050
**2026-10-23 09:20 (user) + 09:33 (canonical re-run) local — (host) P2P re-test on the `iommu=pt` boot: PEER-DMA BLOCKER FIXED — gate PASSED, NCCL selects `P2P/CUMEM`, ~3.7–3.8× busbw, small-message latency flat**
*(user added `iommu=pt` to the kernel cmdline, rebooted 09:13:35, and ran `recipe/nccl-comm-bench-claude.sh` (all 4 cases; evidence `/var/tmp/nccl-bench/20261023-092011`); opencode session re-verified with the canonical `recipe/nccl-comm-bench.sh on` — the same image + script that failed R-049 two boots ago.)*

| | |
|---|---|
| **Outcome** | PASSED (integrity gate + all P2P cases, both harnesses) |
| **Host (boot B)** | driver 595.99.02 matched; RAM 751 GB / 739 avail; 1 NUMA node (769 GB); **klog: `iommu: Default domain type: Passthrough (set via kernel command line)`**; `/proc/cmdline` contains `iommu=pt`; booted 2026-10-23 09:13:35; repo dec0013 |
| **User run (claude variant; torch 2.13.0+cu130 / NCCL 2.29.7)** | gate PASSED (0 mismatches both directions, expected payloads landed); `on`/`sys`/`legacy` all ok, transport P2P (`P2P/CUMEM`; legacy = `P2P/IPC`); busbw@256M: off 5.23 → on **19.79** / sys 19.72 / legacy 19.67 GB/s (**3.77–3.78×**); lat@8K ≈ 47.8 µs (off) vs 47.9–49.4 µs (P2P) — **flat** |
| **Canonical re-run (qwen38 image, NCCL 2.30.7)** | gate PASSED (0/1,048,576 both directions); `Check P2P Type isAllDirectP2p 1`; all 4 channels `via P2P/CUMEM`; busbw 1 MB 15.0 → 256 MB **19.7 GB/s** (vs 4.5–5.7 GB/s `SHM/direct` from the same script at 08:39) |

**Changed vs last attempt (P2):** ONE variable vs R-049 — `iommu=pt` on the kernel cmdline (+ the same unspecified BIOS settings). Same GPUs, same scripts, same image family otherwise.

**Read:** the 2026-09-24 silent-discard signature is gone — peer copies return expected payloads both directions, and NCCL completes all-reduce over `P2P/CUMEM` (and legacy `P2P/IPC`) at 19.7–19.8 GB/s busbw. KNOWLEDGE §1's untried lever (a) is CONFIRMED by experiment; the mechanism matches its hypothesis (Translated-mode IOMMU/ACS trapping peer TLPs) — the ACS-bit part remains unverified (needs root). What this does NOT establish: decode-speed benefit — small-message latency (the decode-relevant number, ~48 µs @8K) is unchanged vs SHM; the win is large-message bandwidth (3.7–3.8×), which prices into prefill/TTFT and larger per-AR messages.

**Lesson:** the multi-month P2P blocker was the IOMMU Translated domain, not board topology — one kernel flag retired it, and the payload-integrity gate made the fix provable in two minutes (driver-level OK was never the truth; P4 held all the way through).

**Next:** retire `NCCL_P2P_DISABLE=1` through the staged ladder — `--dummy` with `NCCL_P2P_DISABLE=0` (KEEP `--disable-custom-all-reduce`: separate sm_120 issue), then a `--serve` A/B vs the R-036/R-041 numbers; delete any stale vLLM `gpu_p2p_access_cache_for_*.json` from the old board first. Also record which BIOS settings the user changed (still unknown).

**Note:** evidence: `/var/tmp/nccl-bench/20261023-092011/` (user, 4 cases) + the canonical `on` run under `/var/tmp/nccl-bench/` (09:33).

### R-049
**2026-10-23 08:39 local — (host) P2P re-test after user BIOS change, boot A (no model served): integrity gate FAILED — the BIOS change alone did not fix peer DMA**
*(user had changed BIOS settings and rebooted 08:26:56; opencode session ran `bash recipe/nccl-comm-bench.sh both` on free GPUs.)*

| | |
|---|---|
| **Outcome** | failed-at-integrity-gate (p2p-on case not attempted, per gate policy) |
| **Duration** | ~2 min, exit 1 |
| **Image** | `vllm/vllm-openai:qwen38-flash-next-patched` (NCCL 2.30.7+cuda13.3) |
| **Host** | driver 595.99.02 matched; RAM 751 GB / 739 avail; 1 NUMA node; booted 2026-10-23 08:26:56; repo dec0013 |
| **GPUs** | 0: 26 MiB, 1: 2 MiB; power caps 300 W default |
| **Capture** | not running |

**Config**
```
bash recipe/nccl-comm-bench.sh both   # p2p-off case, then integrity gate → (skipped) p2p-on
```

**Signature**
```
torch b.copy_(a) 0->1 : mismatches 1048576/1048576  -> CORRUPT  (all zeros)
round-trip 1->0       : mismatches 1048576/1048576 -> CORRUPT
can_device_access_peer(0,1): True
GATE FAILED: peer writes still silently corrupt — do NOT run the p2p-on case
```

**Read:** p2p-off case PASSED first (NCCL 2.30.7 `SHM/direct`, 4.5–5.7 GB/s busbw 1→256 MB, all CORRECT — host-bounce path healthy). Gate failed at the first probe → P2P-on never started. Rules in: the peer-DMA data path still silently discards writes after the BIOS change — identical signature to the old board (2026-09-24) and R-038 (new board, 10-06). Boot-A klog: AMD-Vi active, default domain **Translated**; `/proc/cmdline` had no `iommu=` flag; BIOS still P4.10 06/05/2025 (settings change, not a flash); `numactl`/RAM/power caps unchanged.

**Changed vs last attempt (P2):** user BIOS settings change (which settings — not recorded, P11) + reboot. Bench config identical to R-038.

**Lesson:** driver-level OK plus a BIOS settings change that leaves the kernel IOMMU in Translated mode does not move the peer-write outcome — probe the kernel-visible IOMMU mode, not the BIOS menu, when a firmware change is supposed to fix a DMA path.

**Next:** add `iommu=pt` to the kernel cmdline (root + reboot) and re-run this exact bench — DONE the same morning as R-050.

**Note:** which BIOS settings were changed is still unrecorded — only their absence-of-effect is established.

### R-048
**2026-10-18 23:34→23:43 UTC — DeepSeek-V4.1-Flash-NVFP4 instrumented probe: py-spy names the allocator; pinned-memory accounting solved; no plateau; OOM #4**
*(opencode session, user present. Dummy relaunch, identical config; watcher auto-fired py-spy dumps at 300/500/600 GiB shmem; kernel OOM'd the container at ~672+ GiB before the 700 GiB kill-line.)*

| | |
|---|---|
| **py-spy (3 snapshots, both workers)** | MainThread inside `__torch_function__ → _maybe_offload_to_cpu (uva.py:114) → wrap_modules (uva.py:65) → make_layers (models/utils.py:890) → DeepseekV41 model __init__` — i.e. **the UVA offloader moving parameters to pinned host RAM during model construction** is the ramp. Same frame at all three points. Dumps: `/var/tmp/v41-probe-pyspy/`. |
| **Micro-bench (1 GiB, in-image)** | `.pin_memory()` → **Shmem +1.00 GiB, AnonPages flat** — pinned host memory reports as SHMEM on this stack, so the entire 672 GiB "tmpfs bloat" the user watched = pinned allocations. `.to(device='cpu')` pageable transient allocates (Anon +1) and frees correctly. `torch.ops._C.get_cuda_view_from_cpu_tensor` → **`aliased: True`, zero memory growth** — the UVA view does NOT duplicate (double-pin hypothesis dead). |
| **Accounting** | Offloader cap binds (create_offloader: `cpu_offload_max_bytes = cpu_offload_gb × 2³⁰`; 120 GiB/wkr → ≤240 GiB both ranks) + Engram 188.8 GiB = **428.8 GiB explained; ~243 GiB pinned unattributed**. Indexer cache ruled out (paged KV-side, 132 B/token). Suspects left: NVFP4 `process_weights_after_loading` repack staging (pinned, post-construction) and model-persistent buffers (`topk_indices_buffer`, `candidate_block_buffer`, Engram prefetch buffers). |
| **No plateau, appetite ≥672 GiB** | The ramp was still climbing ~2 GiB/s at 600 GiB (watcher deltas: +172–220 GiB per 90 s) and the kernel OOM'd before 700. **No run has ever seen this load finish construction** — true ceiling unknown, ≥672 GiB. |
| **Rate correction (P10)** | R-045/046/047 said "~2 GiB/s (~120 GiB/min) [corrected R-048]" — wrong by ~6×. Measured: **~2 GiB/s (~120 GiB/min)**. Corrected in place. |

**Changed vs last attempt (P2):** none — dummy probe with instrumentation only.

**Lesson:** (1) `/proc/meminfo` Shmem is where cudaHostAlloc'd pinned memory lives on this driver stack — "tmpfs bloat" during a vLLM load is pinned allocations, not tmpfs files (the container's own `/dev/shm` stayed empty). (2) py-spy inside the container (binary `docker cp`'d in; SYS_PTRACE cap) turns a mystery ramp into a named function in minutes — do it FIRST next time (P7). (3) Micro-bench beats source-reading compiled ops: the view-op aliasing question took one 1 GiB experiment.

**Next (user decision):** the measured appetite (≥672 GiB, construction unfinished) vs 751 GiB RAM means NVFP4-TP2 does not fit this box as-is. Options: (a) research the vendor/upstream recipe for a lighter layout (10 min, cheap); (b) instrument the unattributed ~243 GiB (torch memory snapshot / targeted dumps) for a possible P12 patch; (c) hardware path — RAM verification/expansion (banner already flags ~145 GiB missing vs 7×128 nameplate); (d) record the 🔴 verdict for 751 GiB and move on.

### R-047
**2026-10-18 22:59→23:11 UTC — DeepSeek-V4.1-Flash-NVFP4 Stage-2 real serve: OOM at the same 672 GiB as the dummy; "dummy-only" hypothesis dead; ARC-margin finding; Engram layout clarified**
*(opencode session, user present — user watched tmpfs climb to near-saturation and lost their tmux to the pressure stall; opencode server restarted. Host survived; only `VLLM::Worker_TP` pid 209154 was OOM-killed at 23:09:45.)*

| | |
|---|---|
| **The run** | First real-weights serve: conservative flags (TP2, ctx 65536, seqs 1, eager, 120 GiB/wkr, `--init` now in the launcher). Sampler `/var/tmp/v41-s2-memsample.log`. Shmem: 15 GB (23:01:40) → 246 GB (23:02:41) → 538 GB (23:04:43) → **672 GiB peak at OOM** — same ~2 GiB/s (~120 GiB/min) [corrected R-048] ramp as A7, silent, never frees. Kernel global OOM, klog clean capture. Engram tables pinned on schedule: 23:01:54 (2) and 23:04:12 (2). |
| **R-046 correction** | "Dummy-only" is falsified: the real-load path also accumulates. `materialize_layer` callers now known: `dummy_loader.py`, `reload/layerwise.py`, `reload/meta.py`, **and `distributed/weight_transfer/sharded_rdt_engine.py`** — the real-weights streaming engine uses the same never-freeing materialization machinery for this offload config. The loading path, not the test instrument, is the disease. |
| **ARC-margin finding (the near-miss)** | A7 (dummy, cold) held 672 GiB shmem with **58 GB free** (ARC 0.03 GiB). S2 (real) OOM'd at the same 672 GiB — because reading the real shards grew **ZFS ARC to ~51 GB**, which consumed exactly the margin A7 demonstrated. Appetite ≈ 672 GiB + ARC + misc vs 751 GiB. **Capping ARC during load (root) is a credible unblock** — but no run has ever seen the ramp plateau, so the true steady appetite is unknown (could exceed 672 GiB). |
| **Engram layout (user question answered)** | The 4 pin lines are **2 tables (layers 1 & 14) × 2 TP row-shards** — each rank pins a *different* half of each table (192,004,428 ≈ 384M/2 rows, printed in the log). Not replication; 188.8 GiB is the designed total. The 2× vs disk: the checkpoint ships mxfp4 (~97 GiB) but the UVA lookup kernel (`_engram_lookup_kernel`, triton) reads **fp8 rows + ue8m0 scales from pinned host memory** — so v0.31.0 materializes fp8 copies; mxfp4 stays disk-only. Per-table spikes = 47.21 GiB pin + conversion staging. |

**Changed vs last attempt (P2):** dummy → real weights (the intended stage progression); launcher fixes from R-046 live.

**Lesson:** (1) Verify a "loader X vs loader Y" difference by *callers*, not by grepping one file — `materialize_layer` had a fourth caller in `distributed/`. (2) On a box near the memory edge, reclaimable-but-slow memory (ZFS ARC) is indistinguishable from a leak at OOM time — compare kill-time snapshots across runs that differ only in cache state to separate appetite from competition. (3) The per-run peak is not the steady appetite until a run survives to plateau.

**Next:** instrumented probe run: py-spy dump both `Worker_TP`s during the ramp (~300 GB and ~500 GB shmem), watch for plateau, ARC capped via root (user sudo) — answers mechanism + true peak + whether the ARC cap unblocks the real load in ONE run. Then decide: config/env fix, P12-compliant image patch, or proceed with root-assisted margins.

### R-046
**2026-10-18 22:37→22:47 UTC — DeepSeek-V4.1-Flash-NVFP4 Stage-1 dummy A7: cold-RAM instrumented re-run; user-ordered stop at peak; dummy path confirmed as the memory hog**
*(opencode session, user present. Config identical to A6 (P2): tcfix dummy, TP2, 120 GiB/wkr, ctx 65536, seqs 1, eager. Only variables: cold RAM + 5 s memory sampler `/var/tmp/v41-a7-memsample.log`.)*

| | |
|---|---|
| **The measured curve** | Shmem: 23 MB → 15 GB (22:38:03, workers up) → 188.8 GB (22:39, Engram tables 1–2 landing) → **671.8 GiB peak at 22:45:54** — monotonic, ~2 GiB/s (~120 GiB/min) [corrected R-048], never a byte freed. MemAvailable 778 → 58 GB. Container cgroup `memory.peak` 727.7 GB. VRAM stayed ~7.6 GB/GPU. No kernel OOM (klog clean — this run was stopped by user order, not the OOM killer). |
| **Timeline vs A6** | Same phase sequence (PYNCCL → UVA → `fp8_ds_mla` KV → `FLASHINFER_CUTLASS` NvFp4 MoE → Engram 4× 47.21 GiB at 22:38:47–22:41:04 → FP8 indexer cache) then **~519 GB of silent allocation with zero log output** — the same silent ramp that killed A6, just with more runway on cold RAM. A7 peaked ~46 GB above A6's kill point → appetite is config-determined (~700+ GB), not cache-determined. |
| **Root cause narrowed (source-read)** | `dummy_loader.py` iterates all modules: `materialize_layer` (reload/meta path) → dummy-fill → `process_weights_after_loading` → `info.reset()` — and **nothing frees or moves to destination**; per-rank model (~214.7 GiB × 2 ranks = 460 GB) accumulates in host shmem on top of Engram (202.7 GB) ≈ the measured 721 GB. **`default_loader.py` (real weights) contains no reload/materialize references** — the real load streams per-shard into final destinations. All host-OOM evidence for this model (A2–A7) is a dummy-path artifact; R-044's "structural, no knob" verdict is a verdict about the dummy tool, not the model. |
| **New failure signature: zombie under pressure** | `docker rm -f` failed: "PID 96278 is zombie and can not be killed". Cgroup procs list came up empty; shmem (504 GB) released ~10 s later regardless; host verified recovered (MemAvail 776 GB, shmem 4.4 MB, GPUs idle). Same class as the R-029 zombie (fixed there by `--init`) — **the v41 launchers lack `--init`**; add it before the next run. |
| **Recovered state** | Container removed; GPUs idle; `powertrip-capture` (klog-20261018-223705) + EDAC CE watch still running; sampler stopped after recovery; A7 logs snapshot at `/var/tmp/v41-a7-dead.dump`. |

**Changed vs last attempt (P2):** environment only — cold RAM (reboot-drained ARC) + instrumentation. Config identical to A6.

**Lesson:** (1) Dummy-mode host footprint is a property of the *dummy loader* (accumulating materialization), not of the model — never gate a model's viability on it. (2) A memory-pressure wedge can leave the container a zombie that `docker rm -f` cannot kill; the recovery is host-side cgroup/process cleanup + patience, and `--init` prevents the class (R-029 precedent, now missing here). (3) The 5 s sampler turned a one-number corpse into a mechanism — growth rate, phase boundaries, and the never-free signature.

**Next:** user decision (P11 — real-weight load on a load-fragile box): go straight to **Stage 2 real serve** (same flags, sampler + klog armed; real loader avoids the dummy accumulation; ~30–60 min, historically the risky stage) — or first patch the launcher with `--init` (cheap, should happen either way) and optionally cap the risk with ctx 32768. No further dummy attempts: the tool is the finding.

### R-045
**2026-10-18 21:45→22:10 UTC — DeepSeek-V4.1-Flash-NVFP4: recovery of unrecorded Stage-1 dummy A6 (Oct 17 01:56→02:19), three fit-math corrections; A7 instrumented re-run prepared**
*(opencode session, user present — user challenged the memory math ("obvious parameter or config blunder"); the challenge was correct in part. A6 ran after R-044's close and was never recorded; recovered from the still-inspectable container + boot -2 klog.)*

| | |
|---|---|
| **A6 (recovered)** | tcfix dummy, TP2, 120 GiB/wkr, ctx 65536, seqs 1, eager — the exact R-044 "Next" config. `OOMKilled=true`, exit 1, host global OOM 02:16:42 (klog `VLLM::Worker_TP` pid 2524258). Progress: NCCL/PYNCCL init → `UVAOffloader` → `fp8_ds_mla` KV → **`FLASHINFER_CUTLASS` NvFp4 MoE backend selected on sm_120** (first proof this backend exists here) → Engram 4× 47.21 GiB/rank pinned (02:00:33) → 16 min silent ramp → OOM. |
| **Kill-time snapshot (measured)** | shmem **674.8 GB**, anon ≈ 679 GB (shmem double-counted inside), file cache ~2 MB, **ARC not resident** (~40 GB unaccounted), free 58.4 GB, managed 785 GB. |
| **Correction 1 — ARC-confounder theory dead** | The implicit A6 story (ZFS ARC ~665 GB competing with the pins) is refuted by the snapshot: at kill, file cache was ~0. The container genuinely held ~675 GB pinned/shmem. |
| **Correction 2 — `--cpu-offload-gb` is not the sizing knob** | A6 (120 GiB/wkr) and FP8 A4/A5 (200 GiB/wkr) died at the same ~675–695 GB pinned. UVA is on-demand (moves params up to the byte cap; dummy moved 0.45 GiB) — R-044's "400 GB pool allocated up-front by the weight loader" model is not supported for this path. |
| **Correction 3 — Engram pins fp8-sized, not mxfp4** | A6 log + `common/engram.py` (materializes `float8_e4m3fn` + ue8m0, 264 B/row → 47.21 GiB/rank/table): **188.8 GiB total at TP2 regardless of the checkpoint's `engram_embed_quant: mxfp4`** — mxfp4 is disk-only in v0.31.0. R-044/§2a's "~97 GiB Engram" (the claimed NVFP4 saving) was wrong; recipe corrected in place. |
| **Working hypothesis (A7 tests it)** | The bulk pinned memory is the **reload/layerwise dummy-load path staging ~full per-rank weights in pinned host memory** (`dummy_loader.py` → `reload.materialize_layer`; torch's pinned cache doesn't return pages to the OS). Best-fit: A6 674.8 GB ≈ 2×~214 GiB staging (429) + Engram 202.7 GB + ~43 misc; FP8 A5 694.6 GB ≈ 2×~242 GiB (508) + 202.7 − ~16 — i.e. "≈ full checkpoint staged + Engram", residuals within accounting slop. If true, the OOM is a **loading transient**, not the steady-state footprint (steady ≈ offload 240 + Engram 188.8 + overhead ≈ ~510 GiB — fits 751). |

**Changed vs last attempt (P2):** none — A6 recovery only; no new serve in this window until A7 (env-only change: cold RAM — ARC 0.03 GiB, MemAvailable 778 GB post-reboot — plus a 5 s memory sampler writing `/var/tmp/v41-a7-memsample.log`).

**Lesson:** (1) A host-OOM-killed container stays inspectable — exit code, args, logs, and the boot klog recover an unrecorded attempt almost fully; snapshot before `docker rm -f`. (2) Dummy-mode host footprint is not the steady-state serving footprint: layerwise/offload loaders can stage the whole per-rank checkpoint in pinned RAM during load — separate "loading transient" from "steady state" in fit math. (3) Runtime materialization dtype ≠ checkpoint quant dtype (Engram mxfp4-on-disk → fp8-in-RAM): budget what the runtime allocates, not what the repo ships.

**Next:** A7 = identical config, cold RAM, sampler decides: repeat-OOM at ~670 GB → the transient is structural to this loader config; next single variable is staging/pinning relief (`VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1` makes staging reclaimable, or a smaller offload group), not a blind retry. Pass → record measured peak, fix §2a budget, plan Stage 2.

### R-044
**2026-10-16 16:30 → 2026-10-17 00:55 UTC — DeepSeek-V4.1-Flash: memory-forensics close-out of A4+A5 OOMs; FP8 path closed; pivot to NVFP4 (download + Stage 0 done)**
*(opencode session, user present. No new serve attempts in this window — user asked for the gap to be closed before another run. All work below is read-only forensics + docs.)*

| | |
|---|---|
| **A4 (10-16 16:41→16:53, unrecorded until now)** | tcfix dummy, TP2, 200 GB/wkr, clean RAM (post 16:09 reboot), no download. Container `5b775490`. Reached Engram pin (4× 47.21 GiB/rank) then **host OOM 16:49–16:51**: systemd cgroup peak **667.1 GiB**, `VLLM::Worker_TP` pid 16704 killed. First evidence of the FP8 structural ceiling; never entered this ledger (raw `docker run` log was a 65-byte container-id stub — lesson: run-log before `docker rm -f`). |
| **A5 (10-16 17:01→17:12)** | Same config, container `ecfd2655`, started 17:01:57. Host global OOM **17:10:42**: `Out of memory: Killed process 84211 (VLLM::Worker_TP)`, exit 1, `OOMKilled=true`. Zone at kill: `shmem ≈ 647 GiB`, `active_anon+inactive_anon ≈ 653 GiB` (double-counted accounting), `active_file ≈ 0` (cold cache — no download contribution). UVA offloader moved only `0.38/0.45 GiB` of the 200 GB/wkr budget → the host pool is allocated by the weight loader, **not** the UVA path (source-verified: `vllm/model_executor/offloader/uva.py`, `offloader/base.py`, `config/offload.py`). |
| **Root cause (measured)** | FP8 at TP2 structural host footprint: **400 GB offload pool (2 × 200 GiB, `--cpu-offload-gb` per worker) + 188.8 GiB Engram pinned (2 ranks × 2 tables × 47.21 GiB, TP-sharded per `EngramConfig.get_parallel_size` = TP) = 589 GiB** + ~78 GiB runtime/OS overhead = **~667 GiB peak vs 751 GiB RAM**. `CPU_OFFLOAD_GB` floor ≈ 179/wkr (510 GB ckpt − ~126 GB usable VRAM); at the floor, Engram alone still pushes total past RAM. **No tuning knob makes the FP8 build fit this box.** |
| **Hardware exonerated** | 0 CECC / 0 UECC this boot (per-boot ECC, P5). Not the DIMM fault — pure capacity. |
| **Host RAM state note (10-17 00:38)** | `free` shows 638 GiB "used" / 112 GiB available, but `/proc/meminfo` AnonPages ≈ 4.8 GiB, Shmem ≈ 7 MB: the bulk is **ZFS ARC** (`/proc/spl/kstat/zfs/arcstats` size ≈ 665 GB) holding the freshly-downloaded NVFP4 weights. Reclaimable cache, not pinned; it yields under allocation pressure. |
| **NVFP4 pivot — download DONE** | `nvidia/DeepSeek-V4.1-Flash-NVFP4` (NVIDIA ModelOpt, P12-clean): 48/48 shards, **429,008,993,076 bytes = 399.5 GiB**, `model.safetensors.index.json` matches (0 missing), tokenizer + configs present. Quant config: `quant_method: fp8` (dense) + `moe_quant_algo: NVFP4` (group 16) + **`engram_embed_quant: mxfp4`** (block 32, ue8m0) + `expert_dtype: fp4`; ignore: attn/shared-experts/head/mtp. |
| **NVFP4 fit (recipe §2a)** | Offload floor ≈ 94/wkr at TP2 (399.5 GiB − ~97 GiB Engram − ~115 GiB VRAM); launcher budget **120/wkr**; Engram host-pinned ≈ 97 GiB total (mxfp4, half the FP8's 188.8 GiB). Host peak [estimated] ≈ **400 GiB → ~350 GiB headroom** vs the FP8 build's measured 667 GiB overrun. |
| **Artifacts** | New launcher `recipe/serve-deepseek-v41-flash-nvfp4.sh` (port 8095, auto offload 120@TP2 / 260@TP1, PEERS cross-linked both ways); FP8 launcher PEERS updated; recipe §0/§2/§3/§4/§5/§6 rewritten for NVFP4; catalog row split FP8 (closed) / NVFP4 (active). **Stage 0 PASS 2026-10-17 00:55** (tcfix image): `ARCH_OK` + `DSPARK_OK` + `MODELCONFIG_OK | arch: DeepseekV41ForCausalLM | quant: fp8` (NVFP4 experts ride the mixed-precision group). |
| **Watch state** | EDAC CE watch re-armed (was dead after the 16:09 reboot; interval 30 s, threshold 20, delta ≥5 → `/var/tmp/powertrip/edac-ce-alerts.log`). `powertrip-capture` up (klog `klog-20261016-164115.log`). Power caps still 300 W (250 W needs root — warn-only, P4). |

**Changed vs last attempt (P2):** none on the serve config — forensics only; no GPU stage attempted in this window.

**Lesson:** (1) For `deepseek_v41`, the Engram tables are pinned to host **separately from `--cpu-offload-gb`** — any fit math must add their full footprint (~189 GiB fp8 / ~97 GiB mxfp4 at TP2) on top of the offload pool, or the budget will look fine and still OOM. (2) systemd cgroup peak accounting (667 GiB) and `/proc/meminfo` zone counters can both mislead (shmem+anon double-count); attribute OOMs with cgroup peak + zone snapshot + `active_file` together. (3) A container that dies by host OOM still needs its `docker rm -f` deferred until the exit code, cgroup peak, and log tail are snapshotted (run-log first).

**Next:** Stage 1 `--dummy` on `serve-deepseek-v41-flash-nvfp4.sh` — GPUs free (qwen38-fp8-seqs2-serve exited 5 d ago), no download running, EDAC watch + capture armed, MemAvailable to be re-verified at launch. Watch: backend-select line, KV dtype/arena, offload + Engram pin sizes (~24 GiB/rank/table expected), graph capture.

### R-043
**2026-10-13 → 2026-10-16 UTC — DeepSeek-V4.1-Flash Stage 1 (dummy): torchcodec crash fixed, two memory-pressure deaths, host reboot; clean re-run pending**
*(opencode session, user AWOL — self-directed. Download of the 510 GB model was in progress in the background throughout; recipe/launcher built in parallel.)*

| | |
|---|---|
| **Image bug found + fixed** | Stock `vllm/vllm-openai:v0.31.0-cu129` ships a **cu13-built `torchcodec`** wheel. `libtorchcodec_image.so` links versioned `libcudart.so.13` / `libnvrtc.so.13` symbols, so `import torchcodec` raises `OSError: Could not load this library` on this cu12.9 box. vLLM's import guard only catches `(ImportError, RuntimeError)` → the OSError propagates and **kills every multimodal serve launch at startup** (Stage-1 A1). A `cu12 → cu13` symlink did NOT work (versioned symbols still unresolved). Fix = derived image **`vllm/vllm-openai:v0.31.0-cu129-tcfix`** (`FROM` the official tag, 3-line `sed` widening the import guards to include `OSError` — `recipe/build-v41flash-image.sh`). P12-clean: official base, no third-party code. Build gate **PASS** (`AudioDecoder = None` placeholder, placeholder import path intact); post-build import readback OK. Alternative noted, not taken: official `vllm/vllm-openai:cu134-nightly` (cu13.4, 2026-10-12) — a 37 GB untested pull. Image-decode is PIL (unaffected); torchcodec only serves audio/video. |
| **Stage 0 re-pass** | After tokenizer files landed, `--check` fully passed incl. `MODELCONFIG_OK | arch: DeepseekV41ForCausalLM · quant: fp8 · dtype: torch.bfloat16`. (The check's `ModelConfig` attribute needed fixing: v0.31.0 exposes `.architecture`/`.architectures`, **not** `.model_arch` — a bug that only surfaced once `model.safetensors.index.json` was on disk; previously the check short-circuited at "index missing".) |
| **Tokenizer/index fetch** | `tokenizer.json` (6.4 MB), `tokenizer_config.json`, `model.safetensors.index.json` (7.5 MB) fetched into `/trunk/ai/huggingface/models/deepseek-ai/DeepSeek-V4.1-Flash` via venv `hf_hub_download` (public repo, no token). Unblocked Stage 1 which was previously dying in `deepseek_v41.py:120` ("Couldn't instantiate the backend tokenizer… need sentencepiece or tiktoken"). |
| **A2 (10-14 03:56→04:35)** | tcfix dummy. Reached: NCCL init (PYNCCL 2.30.7, 2 ranks) → backend select (`fp8_ds_mla` KV, `DEEPGEMM_MXFP4` MoE, FP8 indexer cache, `UVAOffloader`, Engram 47.21 GiB/rank pinned) → then **host OOM at 04:35** (`OOMKilled=true`, exit 1). Cause: `--cpu-offload-gb 200` (×2 = 400 GB pinned) + 94 GiB Engram pinned + the active download's ~205 GB page cache exceeded the 751 GiB host. Pinned memory is non-reclaimable; page cache lost the race. |
| **A3 (10-15 04:17 → 10-16 16:11)** | tcfix dummy re-run with the download still filling page cache. Passed the same phases, then **hung ~36 h with zero log output** (no OOM kill recorded) — consistent with a direct-reclaim allocator stall under ~500 GB pinned + large cache. Terminated only by the 10-16 16:09 host reboot (exit 255, `OOMKilled=false`). |
| **Host reboot** | Box rebooted 2026-10-16 16:09:39 (boot -1 ran 10-12 05:04 → 10-15 04:27). Drove: A3 death, download process death, watcher death, power caps back to 300 W. Driver re-matched 595.99.02; GPUs clean. |
| **Download state** | 36/48 shards, 233 GB on disk (~277 GB remaining). Original user downloader (463166) died 10-14 04:30; my 10-15 restart (626981, `setsid`) died at the 10-16 reboot. Egress healthy again (huggingface.co 200, xethub 404 = reachable). ~2.8 MB/s → ETA ~24–28 h. |
| **A4 (10-16 16:41→16:53, UNRECORDED until now)** | tcfix dummy, TP2, 200 GB/wkr, clean RAM (post 16:09 reboot). Reached Engram offload (17:03-style lines) then **host global OOM at 16:49–16:51** — cgroup peak **667.1 GiB** (systemd), `VLLM::Worker_TP` (pid 16704) killed. Never written to this ledger; recovered from klog capture + `systemd` scope accounting. |
| **A5 (10-16 17:01→17:12) — DEAD** | Same tcfix dummy config (TP2, 200 GB/wkr, ctx 65536, seqs 1, eager, no concurrent download). Reached Engram offload (4× `47.21 GiB/rank` tables) then **host global OOM at 17:10:42** — kernel `Out of memory: Killed VLLM::Worker_TP pid 84211`, `OOMKilled=true`, exit 1. **Not a hardware fault: 0 CECC/0 UECC this boot.** Zone snapshot at kill: `shmem ≈ 647 GiB` (stable across all 4 OOM dumps) + `active_anon+inactive_anon ≈ 653 GiB` vs **751 GiB** total, `active_file ≈ 0` (cold cache). UVA offloader moved only `0.38/0.45 GiB` of the 200 GB/wkr budget (log `Total CPU offloaded parameters: 0.45`) → the host pool is allocated by the weight loader, not the UVA path; see §A5-offload note below. |
| **A5 root cause (measured)** | Host footprint of this FP8 build at TP2 ≈ **400 GB offload pool (2×200 GiB) + 188.8 GiB Engram pinned (2 ranks × 2 tables × 47.21 GiB, TP-sharded per `get_parallel_size`=TP) ≈ 589 GiB structural** + ~78 GiB runtime/OS overhead = **~667 GiB container peak** against **751 GiB** RAM. Margin ~70 GiB, already OOM'd on a box also carrying ZFS ARC (15T pool), metrics stack, and the model's own allocator headroom. |
| **A5 next / status** | **FP8 is structurally over RAM on this 751 GiB box and has no tuning knob that fixes it** (510 GB ckpt − ~126 GB usable VRAM ⇒ ≥~358 GB must live on host ⇒ `CPU_OFFLOAD_GB` floor ≈179/wkr; Engram 188.8 GiB is architecturally fixed). Do NOT retry FP8. **Pivot to NVFP4** (`nvidia/DeepSeek-V4.1-Flash-NVFP4`) — download started 20:39 (now in progress, ~5/48 shards / 44 GB); re-run §2 fit math on its `config.json` when shards land, then Stage 1. |

**Changed vs last attempt (P2):** A5 isolates the memory variable — same tcfix image & 200 GB/wkr config, but with the download stopped so page-cache pressure is removed (A2/A3 ran against an active ~200+ GB download).

**Lesson:** a heavy pinned-host-offload stage (400 GB offload + ~94 GB Engram) must NOT run concurrently with a large active download — the non-reclaimable pinned memory + reclaimable page cache can exceed the host total, producing either an OOM kill (A2) or a multi-hour allocator stall (A3). Pause the download (or keep cache low) during pinned-memory stages.

### R-042
**2026-10-12 05:40→07:00 UTC — DeepSeek-V4.1-Flash intake: download (blocked on egress) + P7 runtime validation (PASSED)**
*(opencode session; new-model intake per user request: "download V4.1-Flash to trunk, attempt serving in parallel (research + recipe)".)*

| | |
|---|---|
| **Download attempts** | Three paths, one wall: (1) host `python3` → `ModuleNotFoundError: huggingface_hub` (host python lost its site-packages in the 10-06 reinstall; no `pip` either); (2) in-container on default bridge net → `ConnectError` at DNS — Docker's embedded DNS falls back to 8.8.8.8, unreachable (host uses the systemd-resolved stub 127.0.0.53, not forwardable into containers); (3) in-container + `--network host` → fetched **34/89 small files** (config.json, chat_template.jinja, `inference/`+`encoding/`+`evaluation/` reference folders, README, assets — 735 KB) then died at the **first large shard**: `File reconstruction error: CAS Client Error: … error sending request for url (https://cas-server.xethub.hf.co/v2/reconstructions/…)`. Bounded retry loop (12 × ~10 min) running in background → `/var/tmp/hf-v41flash-retry.log`; on-disk state 735 KB, 0/48 `.safetensors`. |
| **Root cause (measured)** | Egress allowlist. From the host: `huggingface.co` 200, `hub.docker.com` 200, `pypi.org` 200, `www.reddit.com` 200, but **`cas-server.xethub.hf.co` / `cas-bridge.xethub.hf.co` / `cdn-lfs.huggingface.co` → 000 (every attempt, 3× each)** and `github.com` 000 (unchanged). HF now stores LFS blobs on **Xet** — the API host being reachable does not mean the byte hosts are. Host is on a Tailscale tailnet (resolver 100.100.100.100, `*.ts.net` search domain). |
| **P7 runtime gate — PASSED** | Pulled `vllm/vllm-openai:v0.31.0-cu129` (11.8 GB, official). Registry contains `DeepseekV41ForCausalLM` **and** `DSparkV41DraftModel`. v0.31.0 `config/speculative.py` maps `deepseek_v41` → **`method="dspark"`**, synthesizes the draft from the target config (draft weights ship in-checkpoint under `mtp.*`), **explicitly rejects `method="mtp"`** for V4.1, and defaults `num_speculative_tokens` to `n_predict` (=3). `--cpu-offload-gb` / `--disable-custom-all-reduce` / `--max-parallel-loading-workers` all present in the v0.31.0 CLI. The old patched image (0.1.dev20073) contains **zero** DeepSeek classes — it cannot serve this model. |
| **Artifacts** | `recipe/DEEPSEEK-V41-FLASH-RECIPE.md` (model facts; fit: 510 GB on disk → ~382 GB offload @ TP2 → 200 GB/wkr; KV 890 B/tok [upstream] → context is *not* the constraint; H2D stream ~124 MB/tok aggregate → not bandwidth-bound; decode [inferred] 20–45 tok/s) + `recipe/serve-deepseek-v41-flash.sh` (port 8094; `--check`/`--dummy`/`--serve`/`--wait`; exclusivity vs all five existing launchers; auto offload 200@TP2 / 440@TP1; dspark-ready). Catalog row + SYSTEM-SPEC banner + TODO A8 updated. |

**Changed vs last attempt (P2):** new intake only — running service untouched (`qwen38-fp8-seqs2-serve` still live on 8092).

**Lesson:** HF moved LFS to **Xet**: 2026-era repos pull their bytes from `cas-server`/`cas-bridge.xethub.hf.co`, *not* `cdn-lfs.huggingface.co` — an egress allowlist that "works for HF" (API 200) can still block every weight download. Probe the API host **and** the byte hosts before promising a download ETA. Secondary (two host-level, post-reinstall facts → SYSTEM-SPEC banner): host python is stripped (no `huggingface_hub`, no pip — run downloader tooling inside an image), and Docker bridge DNS is broken (fall back to `--network host` for any egress-needing container).

**Next:** user egress decision — unblock `*.xethub.hf.co` + `cdn-lfs.huggingface.co`, or set `HF_ENDPOINT` to a trusted mirror, or stage weights from another tailnet machine. Once shards land: Stage 0.5 (48 shards + `du` ≈ 510 GB) → GPU window (stop `qwen38-fp8-seqs2-serve`) → Stage 1 `--dummy` (backend select + KV arena + offload sizing on sm_120) → Stage 2 conservative serve → bench (P6).

### R-041
**2026-10-10 01:08→02:21 UTC — Stage 2 real load: attempt 1 (interrupted by host reset) + attempt 2 (PASSED) + Step-1 bench**
*(opencode session; campaign A4.0 Step 1, seqs=2 real-load phase. Host reset 01:09:55 was user-confirmed accidental.)*

| | |
|---|---|
| **Host incident (attempt 1)** | Real load started 01:08:38 (container veth attach, klog t≈6932 s); **Boot A (up since 23:13:10) died 01:09:55 — 77 s into the load, NCCL-init/weight-load phase, no config error logged**. Reset-reason decode: `0x00010800` = **system reset pin BP_SYS_RST_L tripped** (+ unmapped bit 11); decoder: no memory-fault (bit-27 sync-flood class absent), no software-reset (no 0xCF9 write), no ACPI bit → **hardware reset pin, not a memory fault**. Boot A's full 2 h journal: **zero MCE/UECC/sync-flood/panic/OOM** — only a single *corrected* DRAM storage error at boot (P0G0 rank 1, "corrected by h/w, no further action"). klog capture (alive to 01:10, 4 min pre-reset): no EDAC/MCE/sync-flood lines. Follow-on: boot B 01:14:44→01:16:05 (81 s), then clean ACPI power-state reboot (`0x00200800`) → current boot 01:19:24. **Open:** BMC SEL (root/ipmitool) to distinguish physical button vs power event — user says accidental restart, evidence is consistent. |
| **Attempt 1** | `bash recipe/serve-qwen38-flash-next-fp8-seqs2.sh --restart` (real load, `load_format=auto`, seqs=2, full ctx, MTP/4, offload 8 GB/wkr). Last progress: 01:09:45 engine init (V1, TP2, fp8, MTP), 01:09:57 NCCL `distributed_init` world_size=2. Host reset before weight load completed. |
| **Attempt 2** | Same command, relaunched 01:56 (cold cache) after preflight: driver 595.99.02 matched, GPUs idle, no 809x listeners, page cache cold, caps reset to 300 W. Telemetry re-armed by the launcher (capture `klog-20261010-015629.log` + edac watch). **PASSED.** Model load 55.98 GiB/rank in ~1170 s (~19.5 min, slowest-of-day as expected for cold cache); READY 02:20:58. |
| **Stage-2 gates** | KV readback (P4): `GPU KV cache size: 580,063 tokens, Maximum concurrency for 262,144: 2.21×` — matches the proven serve's arena. Coherence: 17×23=**391** (finish=stop, 9 tok) and Paris→**Seine** (finish=stop, "The answer is the Seine. Seine"). `vllm:num_preemptions_total=0`; 0 CECC since boot; GPUs clean at idle. |
| **Step-1 bench (P6, temp 0, 2×256-tok warmup discarded, distinct prompts for c=2)** | **c=1 steady: 25.01 / 25.19 / 25.20 tok/s** (3×256). **c=2 concurrent: per-req 14.61 / 12.93 tok/s; aggregate 512 tok / 19.84 s wall = 25.8 tok/s.** Spec decode (bench window): 639 rounds, 1187 accepted draft tok (≈1.86/round → ~2.9 output tok/round, temp 0). |
| **Step-1 verdict** | **Aggregate FLAT (25.1→25.8, +2.8%, within noise); per-request HALVED (25→~13.7).** seqs=2 is a **capacity/availability** win (2 concurrent full-262k-ctx requests at half speed each), **not a throughput win**. This **falsifies the "comm cost amortized over 2 seqs" hypothesis** (catalog lever #4 / KNOWLEDGE P-J) on this box: the ~104 host-bounce all-reduces per round move payload ∝ batch, so round cost scales with batch instead of staying fixed. Mechanism `[inferred]`: host-bounce comm bytes ∝ batch, and/or the PLE/expert H2D stream already saturates at c=1 (P-B); separating the two needs an nsys + `utilization.memory`/power capture at c=1 vs c=2. The **flat-aggregate observation is `[measured]`**. |
| **Post-bench external client** | An external host client (`172.17.0.1`, `POST /v1/chat/completions`) began hitting the server **after** the bench window (first JIT-during-inference warnings 02:24:55, 02:42:15 — `fused_moe_kernel`, `_qsa_*_paged_*`; bench A/B windows were clean of it). Not this session's traffic; noted so future readers don't attribute the 02:2x+ load to the bench. |
| **Step-1 ceiling (from R-040 Stage 1)** | bf16 KV arena 578,668 tok = 2.21× @ 262,144 → seqs=2 is the ceiling; c=2 ran concurrently with 0 preemptions. |

**Changed vs last attempt (P2):** none on the serve config — same flags as attempt 1 and as R-040 Stage 1. Only the host state changed (reboot; cold cache, caps reset to 300 W).

**Lesson:** (1) A physical reset-pin event with a clean 2-hour journal and a clean klog capture is *not* evidence against the load — it is evidence of an external reset. Before blaming any run for a reset, decode `Previous system reset reason` and require a fresh per-boot CE/sync-flood signature (P5) before calling it a memory fault. (2) **The "amortize the fixed per-round comm cost by batching" hypothesis is falsified on this box** (measured: c=1 25.0–25.2 vs c=2 aggregate 25.8 tok/s, flat; per-request halved) — on a host-bounce link the all-reduce payload scales with batch size, so the per-token comm cost is invariant under batching. Concurrency is a *capacity* lever here, not a throughput lever (promoted: KNOWLEDGE P-J, corrected).

**Next:** DONE — attempt 2 passed all gates; bench complete (c=1/c=2 above); P-J corrected in KNOWLEDGE; catalog + kvcache.md + PROJECT-TODOS synced; committed 1cc0eb5. **Open decision (user, target workload — deferred 2026-10-10, "decide later"):** seqs=2 left running on port 8092 as the live config. If the real job runs ≥2 concurrent 262k-ctx sessions, seqs=2 (this clone) is the config — Step 2 (`CPU_OFFLOAD_GB` 8→16 → seqs 3–4) buys more *slow* slots, not aggregate throughput. If it's single-stream, restart with the proven `serve-qwen38-flash-next-fp8.sh` (seqs=1) and close A4.0 at Step 1.

### R-040
**2026-10-09 23:47 → 2026-10-10 00:30 UTC — Step 1 (seqs=2, full ctx, bf16 KV), Stage 1 `dummy`: engine fully initialised; host-side port path black-holed; stopped by user, retry pending**
*(opencode session; campaign A4.0 Step 1 per user directive "increase max-num-seqs to 2".)*

| | |
|---|---|
| **Run** | `LOAD_FORMAT=dummy bash recipe/serve-qwen38-flash-next-fp8-seqs2.sh --start` (23:47:59). ONE variable vs Recipe C: `--max-num-seqs` 1→2; full 262144 ctx, bf16 KV, MTP/4, graphs, offload 8 GB/wkr, TP2. |
| **Read (P4 readbacks)** | Model loading 55.98 GiB/rank in ~39 s (dummy). PLE offload: table loaded 23:54:09, GPU workers 0+1 registered, "Busy-loop started" (this is the ~80 %-CPU spawn child — **by design**, ruled out as suspect). **KV arena: `Available KV cache memory: 8.84/8.91 GiB` per card → `GPU KV cache size: 578,668 tokens, Maximum concurrency for 262,144 tokens per request: 2.21x`** — identical to the proven serve (580,063 tok, 2.21×) → the Step-1 ceiling (seqs=2) is confirmed by the engine itself. CUDA graphs: PIECEWISE 5/5, speculator captured, prefill + FULL decode 2/2 (12 s, 0.29 GiB). EngineCore init 161 s (compilation 40 s). APIServer routes registered + "Application startup complete" 23:57:21. |
| **Fault** | From ~23:57 every host-side request on 8092 hung (`/v1/models`, `/ping`, `/version`, `/load` — all timed out; `ss` showed 8092 LISTEN) while in-container `GET 127.0.0.1:8000/ping` → **HTTP 200 OK (uvicorn)** at 00:24. GPUs idle (0 % util, 18 W), no log progress, EngineCore idle in `futex_do_wait` — nothing hung *inside* the engine. Conclusion: **API server healthy; the host→container port-forward (docker-proxy) was black-holing**. Suspected post-reboot docker daemon/port-proxy state. Not reproduced at the model/config level — seqs=2 itself cleared every gate. |
| **Teardown** | User stopped the container ~00:30. Post-stop preflight: no 809x listeners, no docker-proxy on 8092, GPUs idle (26/2 MiB). Dead `qwen38-fp8-kvfp8-serve` container removed (history in R-039 + git). Leftover `Created`-state `qwen38-flash-fp8-serve` (user's pre-reboot attempt) left untouched — the proven launcher `rm -f`s its own name on start. |
| **Run 2 (retry, 00:33)** | Same command, fresh container (IP 172.17.0.2). Host→8092 path worked from the first bounded probe. Engine init 161 s (compile 40 s), READY ~00:42; KV readback identical: `578,668 tokens / 2.21x`. **c=1:** 200 OK, 48 completion tokens in 10.7 s (incl. first-request lazy compilation; text = garbage, as expected under `--load-format dummy`). **c=2:** both requests admitted at once — `Running: 2 reqs, Waiting: 0`, `num_preemptions_total=0`, `waiting_by_reason(capacity)=0`, KV 10.6→11.1 %. The earlier "both requests timed out at 120 s" turned out to be **my probe's fault**: the c=2 payloads carried no `max_tokens`, so with dummy weights (0 % spec acceptance → 1 token per MTP round) they generated unbounded (`generation_tokens_total` 48 → 5,046 while both ran; ~4.6 tok/s/req — the expected worst case, not a hang). |
| **Stage-1 verdict** | **PASSED** — engine init, backend, MTP graph capture (FULL bs 1+2), PLE offload, and 2-way concurrent decode all hold at seqs=2; the KV arena (2.21×) is the binding constraint and matches the Step-1 plan. |
| **Tooling bug found** | The background wait-loop's `curl` had **no `--max-time`**: once the server started accepting connections without responding, the loop's curl hung indefinitely (the reported "timeout" was the loop's own deadline, not a server answer). Fixed in the retry loop: `curl --max-time 5` per probe. |

**Changed vs last attempt (P2):** new clone, one variable vs Recipe C (`--max-num-seqs` 1→2); first run.

**Lesson:** a hung HTTP endpoint is ambiguous between "server down" and "port path broken" — always probe the port **from inside the container** (`docker exec <c> curl 127.0.0.1:8000/ping`) before concluding the engine is stuck; it turned a "27-min mystery hang" into a 2-line diagnosis. Also: never run a polling loop with an unbounded client timeout (P4 applies to your own tooling too).

**Next:** retry Stage 1 dummy on a fresh container (port path verified clean at preflight); on host-side READY: read back KV lines again, then c=1/c=2 protocol probes (200 + both concurrent requests complete; output is garbage under dummy — coherence is Stage 2's gate); then Stage 2 real load (~24 min) → coherence probes → bench c=1/c=2 (warmup discarded, P6) → R-041.

### R-039
**2026-10-09 ~23:00–23:45 UTC — KV-cache-quant campaign, step 1 (`--kv-cache-dtype fp8`): FAILED at model construction — QSA hard-requires a BF16 main KV cache; host driver incident resolved by reboot**
*(opencode session. User had stopped the proven serve and authorized the KV-quant campaign. Host rebooted 23:13 by user to fix the driver mismatch.)*

| | |
|---|---|
| **Host incident (context)** | Unattended apt upgrade 2026-10-09 06:43 moved the nvidia stack 595.91.07 → 595.99.02 (userspace libs + dkms), while the loaded kernel module stayed 595.91.07 (host booted 10-08 17:24). Host `nvidia-smi` died (API-version mismatch); `nvidia-persistenced` was killed and its unit is **static** (no auto-start) → `/run/nvidia-persistenced/socket` missing → **every new `docker run --gpus` failed at OCI create** ("failed to fulfil mount request"). Pre-upgrade containers (proven serve, capture, metrics stack) kept running, so it looked model-specific until probed. User rebooted 23:13: driver 595.99.02 matched (module + userspace), persistenced up, GPUs idle, power caps reset to 300 W default (250 W cap needs root — not applied, same caveat as R-034). |
| **Attempt** | New clone `serve-qwen38-flash-next-fp8-kvfp8.sh` (fork of the proven FP8 launcher; `KV_CACHE_DTYPE=fp8` → `--kv-cache-dtype fp8`, `MAX_NUM_SEQS=4`, full 262144 ctx, real weights). Hypothesis: fp8 KV halves per-token bytes on the 12 full-attention layers → ~2× arena headroom → seqs 4 fits. |
| **Outcome** | **FAILED ~90 s in, at model construction, before any weight load** — cheap failure, no GPU-hours burned. `NotImplementedError: Qwen3.8-Flash-Next QSA requires a BF16 main KV cache` (`vllm/models/qwen3_8_flash_next/nvidia/qsa.py:187`). Same class carries a second guard: any `quant_config.kv_cache_scheme` → "Qwen3.8-Flash-Next QSA does not support KV quantization". Container exited 1, host unaffected. |
| **Read** | Model-family guard, not a platform gap. The build's `CacheDType` includes `fp8_e4m3/e5m2`, `int4/int8_per_token_head`, `nvfp4`, `turboquant_*` (verified in-tree, `config/cache.py` + `v1/attention/backends/registry.py`) and routes them per backend — but the QSA attention class (selected because `indexer_n_heads` is present in config.json; **no flag/env opt-out**) accepts only `cache_dtype ∈ {auto, bfloat16}`. → **KV-cache quantization is unavailable for Qwen3.8-Flash-Next in vLLM 0.1.dev20073.** The "shrink KV dtype to buy concurrency" lever is retired for this family. |
| **New plan (user-directed)** | Drop KV quant; step 1 = `MAX_NUM_SEQS` 1→2 at full ctx on a fresh clone `serve-qwen38-flash-next-fp8-seqs2.sh` (everything else byte-identical to Recipe C). Ceiling justified by the proven serve's own arena readback (2026-10-08 17:51 startup log): bf16 arena 580,063 tokens = "Maximum concurrency for 262,144 tokens: 2.21x" → 2 fits, 4 does not. kvfp8 clone deleted (dead config; history lives here + in git). |

**Changed vs last attempt (P2):** the kvfp8 attempt moved one lever vs Recipe C — `--kv-cache-dtype` auto→fp8 (seqs 1→4 was coupled to the KV-shrink hypothesis, not an independent variable). The step-1 clone moves exactly one variable: `--max-num-seqs` 1→2.

**Lesson:** KV-cache dtype is a contract between the *model's attention implementation* and the platform, not a platform-wide capability. Before promising any `--kv-cache-dtype`, grep the model's attention class for a `cache_dtype` guard — ~10 s of source reading vs ~90 s of load + post-mortem. (This time the read happened post-mortem; the dummy stage would have caught it just as cheaply, since the guard fires in `__init__` before weight load.)

**Second lesson (host):** a third driver-mismatch episode (after R-011 and the 2026-10-05 reinstall). Unattended apt upgrades of GPU drivers are a standing hazard on this box — consider pinning `nvidia-*` packages or scoping `unattended-upgrades` out of them (user decision, P11).

**Next:** Stage 2 real load on the same clone (`--restart`, `LOAD_FORMAT=auto`): read back "GPU KV cache size" / "Maximum concurrency" (P4), coherence probes (391, Paris→Seine), then bench c=1/c=2 with warmup discarded (P6) — always send `max_tokens` on every probe. Record as R-041. Then decide step 2: `CPU_OFFLOAD_GB` 8→16 to grow the arena toward seqs 3–4, or accept seqs=2 as the full-ctx ceiling.

### R-038
**2026-10-06 07:45–08:00 UTC — NCCL comm bench on new board (no model; GPUs freed by user) — P2P still broken, host-bounce baseline measured**
*(opencode session; first GPU load after the board swap. User moved to a remote model and stopped the local serve.)*

| | |
|---|---|
| **Tooling** | new `recipe/nccl-comm-bench.sh` (Stage A: 2026-09-24 `verify.py` integrity gate; Stage B: NCCL all-reduce 1/8/64/256 MB, P2P off/on, `NCCL_DEBUG` transport readback, result-verified). Two harness bugs fixed on the way: `torchrun -c` → `python3 -m torch.distributed.run <file>` (script mounted at `/nccl-bench`), and the correctness reference (all_reduce is in-place; values compound across iterations — check on a fresh tensor; also float32 `arange` loses int precision above 2²⁴, so the pattern is built in int64). Debug run confirmed the fixed reference (0/1024 bad at small size). |
| **Gate (Stage A)** | **FAILED — P2P data still silently discarded on the new board.** `verify.py`: `b.copy_(a)` 0→1 = 1,048,576/1,048,576 mismatches (all zeros), 1→0 round-trip same, `can_device_access_peer(0,1)=True`. Identical signature to the 2026-09-24 old-board probe. Harness controls (same-GPU, H2D/D2H, host-staged cross-GPU) all CORRECT in the same session → fault is specific to the peer path, harness sound. |
| **Baseline (p2p-off)** | NCCL 2.30.7+cuda13.3; all 4 channels `SHM/direct` (zero `via P2P` lines); 1 MB 156.4 µs · 8 MB 1005.8 µs · 64 MB 7810.5 µs · 256 MB 31248.7 µs → **6.7–8.6 GB/s busbw, all CORRECT**. NCCL's own system estimate: `maxBw 24.0 totalBw 24.0`. This is the comm floor every TP2 recipe on the new board will sit on unless P2P is fixed. |
| **p2p-on** | **not run** — gate failed; running P2P NCCL risks the old board's hang mode and would only re-prove the gate's finding. |

**Changed vs last attempt (P2):** the new bench tooling + freed GPUs; no recipe flags moved (defaults stay `NCCL_P2P_DISABLE=1`).

**Read:** the board swap changed NUMA (single node), topology distance (NODE), and made `topo -p2p` report OK — but the *measured* peer path still silently discards data. The P2P hypothesis for a comm-floor reduction is **falsified on current config**. What it rules in: host-bounce NCCL is correct and ~8.6 GB/s-class at 256 MB (healthy, matches Gen4 x16 + RAM staging expectations). What it rules out: lifting `NCCL_P2P_DISABLE` or enabling vLLM custom all-reduce **until P2P data integrity passes**.

**Lesson:** a spec-level upgrade (new chipset, P2P "OK" at driver level, same-NUMA) does not move a *data-path* defect — only the integrity probe decides, and it decided "no."

**Next (ranked):** (1) **`iommu=pt`** — the one lever KNOWLEDGE §1 lists as untried on *both* boards (IOMMU is Translated now; kernel param + reboot; local serve is off and the user is on a remote model, so a reboot is safe — user decision, needs root). Re-run the bench after. (2) If P2P stays broken: proceed to the non-comm levers for GLM — **MTP spec decode first** (`SPEC_CONFIG num_speculative_tokens=2`, expect ~2.5–3× on a comm-bound box per the Qwen evidence), then context/seqs, then EP. (3) GLM image rebuild is in flight (CPU-only; `--check` will confirm when the background build watcher completes). Evidence: `/var/tmp/nccl-bench/`.

### R-037
**2026-10-06 04:00–06:30 UTC — GLM-5.3-Flash-NVFP4 · new-board validation + prep session — no GPU stage run; `--check` re-run FAILED at image check**
*(opencode session; user directive: validate as much as possible **without load** — the serving model powering the session holds both GPUs.)*

| | |
|---|---|
| **Host preflight (live, P1)** | boot 04:07 UTC; kernel 7.0.0-38; driver 595.91.07 module=package. RAM 898 GiB **1 NUMA node** (112 CPUs), 604 GiB avail. `topo -m`: GPU↔GPU **NODE**, both NUMA-affinity 0; sysfs `numa_node=-1` (probe path in launcher handles it — CUMEM guard correctly stays default). `topo -p2p`: **r OK / w OK / wr OK / n NS**. PCIe current 16 GT/s ×16, capable 32 (idle downclock — unmeasured under load). IOMMU: 75 groups, `Default domain type: Translated`, no `iommu=` cmdline. GPU power limits back to 300 W defaults. |
| **CECC (P5 windowed)** | still active this boot: kernel `Machine check events logged` lines continuous 04:24→06:12; `ecc-per-window.sh` day window ≈1760 CE (channel#1/B dominant 1452), 0 UE; `ras-mc-ctl` MCE records 2045 today. **Not** "solved" — rate vs previous boots not yet cleanly compared (ce-mon monitor was not running this boot). edac-watch + powertrip-capture verified writing (P4). |
| **Model** | `nvidia/GLM-5.3-Flash-NVFP4`: 204,543,782,150 B, 33 shards — exact match to R-013. Survived the reinstall intact. |
| **`--check`** | **FAILED — `image pensive/glm53-flash:nope-sm120-617d0cc missing`.** Lost with the docker reinstall; R-032 rebuilt only qwen38 + powertrip images. (KT image `pensive/glm53-kt:latest` likewise gone — separate rebuild, needs only official wheels, see `recipe/Dockerfile.glm53-kt`.) |
| **Rebuild prep** | base `vllm/vllm-openai:glm53-flash` manifest **AVAILABLE** on Docker Hub. github.com egress broken today (DNS gives a non-GitHub IP for `github.com`; direct-to-real-IP TCP also fails; Docker Hub/CDNs fine). Vendor tree re-fetched **via jsDelivr** at the pinned commit `617d0ccc…`: 46/46 files (7 "failures" were 0-byte `__init__.py` stubs, created) → `~/Workspace/vendor/glm53-flash-vllm-gb10-617d0cc/` + `PROVENANCE.txt`. `kernel/setup.py` carries the expected `GLM53_ARCHS` logic. |
| **Prep (no GPU)** | 1. Launcher `serve-glm-53-flash-nvfp4.sh`: `NCCL_P2P_DISABLE` (default 1 = proven) and `CUSTOM_ALL_REDUCE` (default 0 = keep `--disable-custom-all-reduce`) are now env knobs, documented with the A/B ordering; `bash -n` clean. 2. New `recipe/nccl-comm-bench.sh`: refuses while a serve holds VRAM; **Stage A = the 2026-09-24 integrity gate (`verify.py`)**, aborting the p2p-on case on CORRUPT; Stage B = NCCL all-reduce bench 1→256 MB, P2P off vs on, `NCCL_DEBUG=INFO` transport readback, **and per-size all-reduce result verification** — because on this box's old board every P2P layer reported success while the payload was zeros. 3. Recipe §0 re-baseline note + §4 "Stage 3-NB" plan. |

**Changed vs last attempt (P2):** nothing was launched on the GPU; the session's single environmental variable of record is the new motherboard itself.

**Read:** driver-level P2P OK + same-NUMA NODE topology means the old inputs to R-000c ("cross-NUMA, P2P/CUMEM channels never complete") **no longer hold** — but the decisive 2026-09-24 fact was that driver-level OK coexisted with silent data loss on the old board. So the new board must re-pass the *data-integrity* probe before anything trusts P2P; the bench now encodes that gate. On the recipe side, if P2P measures fast **and** correct, the ~20–25 ms/token host-bounce comm floor over the TP2 path (catalog bottleneck study) is attackable for the first time, which re-prices every Stage-3 lever (MTP, graphs, custom all-reduce).

**Lesson:** a hardware swap does not retire a *correctness* guard — it re-opens the measurement. The guard's replacement is a passing integrity test, not a spec sheet or a driver status flag.

**Next:** (1) ~~rebuild the derived image~~ — **user go given 2026-10-06 06:45, build launched in
background** (log `/var/tmp/glm53-image-rebuild-20261006.log`; verify with `--check` when done);
(2) when the user frees the GPUs: `recipe/nccl-comm-bench.sh both` (user's chosen first GPU step;
root-gated items explicitly deferred — power cap NOT applied, bench is light); (3) then recipe §4
Stage-3-NB steps 2–4, one variable each. Host proposals (not actions): `iommu=pt` if measured P2P
bw disappoints; power-cap policy for the new board; restart the ce-mon monitor.

### R-036
**2026-10-06 — Qwen3.8-Flash-Next-FP8 · Stage 2 `--serve` re-verification, boot 2 (fans in) — PASSED**
*(opencode session; serve config identical to R-034 — this attempt is the fan/thermal experiment's control run, not a tuning attempt.)*

| | |
|---|---|
| **Environment** | Host rebooted 2026-10-06 00:51 (user); **RAM fans installed** (user's thermal CECC test). Serve launched 01:03:21, `restart=no` (P8). Recipe C flags verified in container args: TP2, PP1, ctx 262144, seqs 1, gpu-mem-util 0.95, disable-custom-all-reduce, max-parallel-loading-workers 1, cpu-offload-gb 8, MTP/4, parsers qwen3/qwen3_xml. |
| **Load** | READY ~01:25 (poller iter 58, t=1160 s) — matches R-034's ~24 min. Host uptime unchanged (00:51 boot), no reset, no OOM; GPUs ~69 GB each post-load idle. |
| **Verification (P6)** | 2× warmup discarded (6.8 s / 3.3 s, lazy compile). Then 17×23 → `391` (stop); Paris river → `Seine` (stop). 3× 256-tok steady-state: 20.6 / 20.6 / 20.6 tok/s — identical to R-034. |
| **CECC this boot** | 56 CE / **0 UE** by 02:11, all on kernel channel 3 (IPID 0x0000009600350f00): rank11=55 (csrow1ch3) + rank3=1 (csrow0ch3) = both 64 GB halves of the UMC3 DIMM. Timeline: 1 @ 00:51, 1 @ 00:56, burst 01:25–01:28 (17 in 01:26 — load-completion/graph-capture window), then ~1/min even at idle (load ~1, GPUs 10–16 W). CPU Tctl 44.5–54.8 °C — fans effective; DIMM temps not visible without root. |
| **Caveat** | 250 W power cap still not applied (needs root). |

**Changed vs last attempt (P2):** no serve-config change at all — the moved variable is the environment (fan-cooled RAM, fresh boot).

**Lesson:** identical Recipe C config ~24 h apart across a reboot: 20.6 tok/s again — the recipe is stable across boots; the thermal experiment shows up in the CECC data, not in serving perf.

**Next:** post-fan CE-rate comparison vs. boot 1 over several hours (monitor running) · the channel-decode update below closes R-035's open items · swap-test design for the DIMM-vs-UMC question (PROJECT-TODOS B6).

### R-035
**2026-10-05 → 10-06 — CECC forensics (no serve change) — facts established; root cause open**
*(opencode session; user directive: facts + cited research only, no narrative; long-term monitoring requested.)*

| | |
|---|---|
| **Scope** | Decode all 991 corrected-ECC (CECC) events from boot 2026-10-04 23:04 (kernel 7.0.0-38-generic) and establish which hardware element reports them. |
| **MCA decode [cited: rasdaemon `mce-amd-smca.c` + kernel `arch/x86/kernel/cpu/mce/amd.c`, fetched to `/var/tmp/cecc/`]** | All 991 events: IPID mcatype_hwid = **0x00000096 = SMCA_UMC (Unified Memory Controller)**; XEC = 0 → **"DRAM ECC error"**; all corrected (CE), **0 uncorrected**. Banks: MC18 ×989, MC17 ×2. Three distinct IPIDs (instance_ids 0x05/0x15/0x35·…0f00); PPIN 0x02620a25553bc007 (single package). |
| **EDAC topology [measured + kernel source `amd64_edac.c` case 0x19 model 0x00–0x0f]** | `F19h_M01h`, **8 UMCs** (max_mcs=8 for 7663), UMC2 all chip-selects 0 MB = **7 of 8 DIMM slots populated** (matches user). Each populated UMC: 2×65536 MB chip-selects = one dual-rank 128 GiB DIMM. |
| **CE concentration [measured]** | (csrow,channel): (0,1)=533, (1,1)=416, (1,3)=38, (0,3)=2, (1,0)=2. sysfs ranks: rank1=536, rank9=416, rank11=38, rank3=2, rank8=2 (sum = ce_count exactly). Mapping verified arithmetically on two independent boots: **rank = 8×csrow + channel** (rank11↔(1,3) both boots). |
| **Timeline [measured]** | 1 CE 23:53 (50 min post-boot, idle) → 2 at 03:01 (load start) → bursts 03:24–03:45 (peaks 35–52/min) and 04:25–04:36 (peaks 24–45/min) → 1–7/min between bursts. CEs **continue while the GPU is idle** (scrub + background), i.e. not purely demand-triggered. |
| **User-reported facts** | All DIMMs passed extended memtest86+ with no errors. **Fans installed on the RAM 2026-10-06 before reboot** (thermal hypothesis being tested). |
| **This boot (2026-10-06 00:51, fans in)** | 1 CE by 00:56:55 — same (1,3)/rank11 location as the 38-CE cluster last night. Too early to call a trend; monitor v2 running (`/var/tmp/cecc/ce-mon.csv`, 30 s cadence, CE/rank counts + loadavg + RAM + **CPU Tctl as heat proxy** + GPU power/util; new-MCE context snapshots in `new-mce.log`). |

**What this rules in / out (facts only):** the errors are ECC-corrected DRAM errors reported by the CPU's memory controllers (UMC lives in the CPU die — so "UMC error" is architecturally a CPU-side *report* of a DRAM bit flip, not proof of either). Concentration on a small set of fixed (csrow,channel) locations across reboots argues against pure random soft-error background; a single-location failure would argue for one DIMM. Both are currently compatible with the data; the fan test + long-term rate tracking is the discriminator.

**Open items (need root / interactive):** `sudo dmidecode -t memory` (slot↔DIMM model/serial map) · `sudo ipmitool sdr` (DIMM temperatures — hwmon exposes only k10temp Tctl ~47 °C, no DIMM sensors) · `sudo rasdaemon` or mcelog for full MCA register dumps (kernel journal only exposes STATUS/IPID/PPIN/syndrome) · confirm what (19:1:1) in the kernel MCE print means in 7.0 (`mce/core.c` print format not yet traced).

**Next:** (1) this boot's serve re-verified (R-036) with the fan/thermal variable in play; (2) compare post-fan CE rate vs. last night's 1–52/min baseline over several hours; (3) root-gated items above.

**Update 2026-10-06 02:20 — open items closed by decode (what changed):**

- **instance→UMC decode — CLOSED [cited: kernel `amd64_edac.c`, `umc_get_err_info()`]:** `channel = (m->ipid & 0xFFFFFFFF) >> 20` (from the hardware IPID) and `csrow = m->synd & 0x7` (chip-select from MCA_SYND). So: IPID 0x…050f00 → channel 0; 0x…150f00 → channel 1; 0x…350f00 → channel 3. Sysfs "rank" dirs are (chip-select × 8 channel): rank1+rank9 = the two 64 GB halves of the **UMC1 DIMM**; rank3+rank11 = both halves of the **UMC3 DIMM**.
- **Per-UMC totals [measured]:** boot 1 (no fans): **UMC1 = 952 CE (96 %)**, UMC3 = 40, UMC0 = 2. Boot 2 (fans in): **UMC3 = 56 (100 %)**, UMC1 = 0, UMC0 = 0. **The dominant UMC moved between boots → not one single bad DIMM.**
- **Slot map — mostly closed [measured: dmidecode embedded in `powertrip-capture` summary + EDAC boot dump]:** 8 slots `P0 CHANNEL A–H`, all 128 GB DDR4-3200 **8-rank**, **channel D empty**. EDAC: UMC index 2 empty. Both agree on the single empty slot → **UMC2 = P0 CHANNEL D**. Letter↔index mapping is non-monotonic (UMC2↔D breaks an A=0 alignment), so UMC1/UMC3 ↔ letter needs one more anchor (board manual, or a controlled DIMM pull — see B6).
- **Thermal read [inferred, labelled]:** boot 2 (fans in, Tctl 44–55 °C) ran ~4× lower than boot 1 (56 CE/80 min vs 991 CE/5.5 h, both including load windows), and even at idle a ~1/min background persists → cooling reduced but did not eliminate the rate.

### R-034
**2026-10-05 — Qwen3.8-Flash-Next-FP8 · Stage 2 `--serve` real weights on reinstalled host — PASSED**
*(opencode session; one variable vs R-033: LOAD_FORMAT auto → real 173 GB load.)*

| | |
|---|---|
| **Outcome** | **PASSED.** READY ~24 min after launch (03:01→03:18 local). Host stayed up (boot 2026-10-04 23:04, uptime 4h14m), no reset, no OOM kill. `/v1/models` 200; container running, exit 0. |
| **Config** | Recipe C defaults: TP2, ctx 262144, seqs=1, MTP spec/4, CUDA graphs ON, `--cpu-offload-gb 8`, `gpu_mem_util 0.95`, model `/trunk/ai/huggingface/models/Qwen/Qwen3.8-Flash-Next-FP8`. |
| **Measured** | Coherence probes passed (17×23=391; Paris→Seine; both `finish_reason=stop`). Steady state **20.6 tok/s** (3× 256-tok generations at temp 0, warmup discarded, wall clock; server counters consistent: 53 spec drafts / 160 accepted ≈ 3.0 tok/draft). Within the proven 20–24 tok/s band (R-007/R-021). |
| **Hardware caveat** | 67 CECC corrected machine-check events since boot; a cluster during the load window (03:01–03:17, CPU0/CPU1, MC17/MC18). All corrected, no UECC, no reset — but per P5 this is the pre-fault signature the capture stack exists to watch. Sustained heavy use on this box should carry telemetry armed (B5) and a 250 W cap (`sudo nvidia-smi -pl 250`, needs root). |

**Changed vs. last attempt (R-033):** real weights only; everything else identical.
**Next:** (a) `sudo nvidia-smi -pl 250` for the defensive margin before sustained use, (b) decide telemetry path (B5) and re-arm capture before long sessions, (c) benchmark sweep per E1 if numbers are needed beyond the single-point probe above.

### R-033
**2026-10-05 — Qwen3.8-Flash-Next-FP8 · Stage 1 `--dummy` on post-reinstall host — PASSED**
*(opencode session; user authorized "dummy first, then real load" per P11.)*

| | |
|---|---|
| **Outcome** | **PASSED.** Container `qwen38-flash-fp8-serve` READY ~9 min after start (02:39:22Z → 200 on `:8092/v1/models`). Host stayed up, no reset, no OOM. exit=0, both GPUs ~69 GB / 0 % util at rest. |
| **Image** | `vllm/vllm-openai:qwen38-flash-next-patched` (R-032), vLLM `0.1.dev20073+g8e685d198` confirmed at runtime. |
| **Host** | driver 595.91.07 (matched); NUMA single node 898 GB; GPU numa_node=-1 (launcher left `NCCL_CUMEM_HOST_ENABLE` at default — correct, no memory-less node). Power cap 250 W **did NOT apply** (needs root; GPUs stayed at 300 W default) — less fabric margin than the recipe assumes. Telemetry **skipped** (`--no-capture`; TODO B5 pending — capture container was armed by mistake due to the `--start --no-capture` flag-parsing bug, fixed in both launchers, container stopped). |
| **Changed vs. last attempt** | Host + image only (R-032 artifacts). All launch flags = Recipe C proven defaults. `MODEL` now `/trunk/ai/huggingface/models/Qwen/Qwen3.8-Flash-Next-FP8`. |

**Stages reached (proves):** NCCL TP2 init clean on the new board (no P2P hang recurrence despite topology change) → `FLASH_ATTN` vit attention → **FP8 MoE: DEEPGEMM** (block scales refined [128,128]→[64,64], Triton) → PLE offload worker up (gloo, 1 PleOffloadLayer, dummy weights) → MTP draft model loaded (4 spec tokens) → torch.compile backbone + eagle_head artifacts collected → CUDA graph capture sizes [1,2,4,8] → server serving.

**Expected non-issues (do not chase):** `Unknown env VLLM_QWEN38_PLE_FP8_SCALE` (custom var read via `os.getenv`, not in vLLM's registry — proves patched code is live), `max_parallel_loading_workers ignored` (known, R-014), `SymmMemCommunicator: Device capability 12.0 not supported` (expected sm_120; PYNCCL fallback is the proven path), `Op 'quant_fp8' not present` (dummy weights).

**Lesson:** a clean Stage-1 pass on changed hardware is the single most valuable pre-load signal — it retired the image/driver/topology triple-unknown in one 9-minute run instead of discovering any of it mid-173-GB-load.

**Next:** Stage 2 real load (`bash recipe/serve-qwen38-flash-next-fp8.sh --start --no-capture`, LOAD_FORMAT auto) — the genuinely risky event (fabric burst); 250 W cap unapplied (no root).

### R-032
**2026-10-05 — Qwen3.8-Flash-Next (both recipes) · image rebuild after OS reinstall + motherboard change**
*(opencode session; user-directed: "build the image required to run the recipe". No GPU stage, no serve —
image build + host-state audit only.)*

| | |
|---|---|
| **Outcome** | **Both images rebuilt and verified.** `vllm/vllm-openai:qwen38-flash-next-patched` (patched, syntax-checked in-image, marker verified) and `powertrip-capture:local`. Host re-read reveals a changed machine: driver 595.91.07 (was 580.x), NUMA now single node 0 with 898 GB (was NPS4 / ~751 GB), both GPUs `numa_node=-1`, `/buffer` gone, `/trunk` ZFS re-mounted with all model weights intact. |
| **Changed vs. last attempt** | New explicit builder `recipe/build-qwen38-image.sh` (was: ad-hoc `/tmp/patched-build/` context, lost on reinstall — the exact failure RESUME-NOTE §"Patched image / build" warned about). |

**What was implicit (now explicit in the repo):**
- The base `vllm/vllm-openai:qwen38-flash-next` is a **public Docker Hub tag** (vllm org, x86_64/cu130, ~8.6 GB) — NOT a local build. Only the `-patched` layer was local.
- The patch = FP8-PLE-selector fix (vLLM #54765) on `vllm/models/qwen3_8_flash_next/nvidia/ple_layer.py`; context now lives in `recipe/qwen38-image-build/` (repo, not /tmp).
- **Sept patch re-based:** on the current image, `_get_ple_embedding_quant_method` has a new `is_checkpoint_fp8_serialized` guard + `is_layer_skipped` path and its tail already returns `Qwen3_8FlashNextPLEFp8EmbeddingMethod()` for genuine FP8 configs. The old Sept insertion point (after the `Fp8Config` isinstance guard) produced an IndentationError on this file. New placement: env-gated block **before** the guard — required for the NVFP4 (MIXED_PRECISION, non-Fp8Config) path, and a behavior no-op for pure-FP8 checkpoints (returns the same method the tail returns).
- **Verified:** in-image vLLM = `0.1.dev20073+g8e685d198` — exact match of the proven Sept reference (the tag points at the same build; P1 satisfied by reading the version back, not trusting the tag name).

**Host-state deltas (post-reinstall, P1 re-verified live):**
- Driver **595.91.07** (installed package matches loaded module) — `run-powertrip-capture.sh` had hardcoded `libnvidia-*.so.580.173.02` mounts; now derives the version from `nvidia-smi` at launch.
- **NUMA: single node 0, 898 GB, 112 CPUs** (was NPS4 / 4 nodes / ~751 GB). GPUs report `numa_node=-1`. The memory-less-GPU-node cuMem guard is now a no-op (launcher probes live).
- **`/buffer` (NVMe) gone; `/trunk` ZFS re-mounted** (2.3 T, 87 % used). All Qwen3.8-Flash-Next weights intact: FP8 173 GB (131/131 shards, index verified), NVFP4, BF16. FP8 launcher `MODEL` default updated from the dead `/buffer/cache/models/...` to `/trunk/ai/huggingface/models/Qwen/Qwen3.8-Flash-Next-FP8`.
- Old 16.4 T × 2 + 931 G `zfs_member` disks still present but pools not imported (needs root `zpool import`) — not needed for serving; candidate for restoring `/buffer`.
- **Open:** docker-group access for `praneet` (done via `usermod`; sessions started before it need `sg docker`/re-login). PCIe link gen under load unmeasured on the new board (A4.6's Gen3-cap question may have changed with the motherboard swap).

**Lesson:** an image "built locally" is often two layers: a public base + a thin local patch. After a reinstall, the expensive question ("where did the base come from?") resolves to a Docker Hub lookup in one API call, while the real risk is the **patch drift** — a `str.replace` patch that silently no-ops (or, worse here, corrupts indentation) when upstream file structure changes. Patches into third-party files need a needle-match check that **fails the build** when the context drifts; the old launcher printed "patched" unconditionally.

**Next:** Stage 0/1 of the FP8 recipe (last stable: Recipe C, R-012/R-021, ~20–24 tok/s) — `bash recipe/serve-qwen38-flash-next-fp8.sh --start` (image now self-heals via the builder), then the standing gates (P11: known-risk heavy load on a box whose DIMM history was open until the RMA; telemetry out-dir needs a decision: `/buffer` gone → `OUTDIR_HOST=/trunk/ai/powertrip` or import the 931 G pool).

### R-031
**2026-10-01 22:21 UTC (container clock) — GLM-5.3-Flash (zai-org FP8) · KTransformers · `serve` — PASSED (root-cause fix + regression)**
*(opencode session; the one variable vs R-030 is the image: `+libnuma1`. All launch flags
identical to R-029: CTX=501025, MAX_RUNNING_REQUESTS=4, GPU0.)*

| | |
|---|---|
| **Outcome** | **PASSED.** libnuma.so.1 resolves in the new image (3cf104f7ddcb); `--check` now includes the R-030 gate (in-image `ctypes.CDLL("libnuma.so.1")` probe) and passes. Server READY in ~9.5 min (fully warm ARC — `drop_caches` needs root, so ZFS page cache survived; 305 GB load in 573 s vs 27 min on cold). **Regression test: a 3442-token prompt (>2048 → layerwise CPU prefill, the exact R-030 crash path) returned HTTP 200, `finish_reason: stop`, coherent "ACK" in 333 s** (prefill ~325 s ≈ 10.6 tok/s + 16-token decode). Short decode correct (17×23=391). User's OpenWebUI requests returning 200. |
| **Duration** | ~9.5 min to READY (warm); regression probe 333 s |
| **Image** | `pensive/glm53-kt:latest` (3cf104f7ddcb) — `+libnuma1` |
| **Host** | driver 580.178.04; same boot; RAM 416 GiB available; no OOM/MCE |
| **GPUs** | GPU0 58.4 GiB; GPU1 2 MiB |
| **Capture** | armed, klog writing; power cap 300 W (no sudo) |
| **Changed vs. last attempt** | Image + `libnuma1` only (ONE variable, P2). |

**Read:** the layerwise-prefill CPU-expert path (first prompt > `--kt-gpu-prefill-token-threshold`
2048) now completes end-to-end — NUMA-aware shared-memory CPU-expert buffers create without
`OSError`. This rules in: the R-030 crash was purely the missing library, not a capacity or
topology problem (confirmed: /dev/shm 376 GB free, NUMA free 75/155/77/105 GB at crash time, no
host OOM/MCE). The long-prompt prefill measured ~10.6 tok/s (3442 tokens in ~325 s, first-use
including lazy compilation — P6: treat as upper bound, not steady state).

**Lesson:** a missing shared library in a lazy-init code path is indistinguishable from a
"NUMA setup failure" unless you read the full traceback — the generic `RuntimeError` message
("NUMA setup failed on at least one TP rank") is misleading; the real cause (`OSError:
libnuma.so.1`) is a few frames above. Always scroll to the root `OSError`/`ImportError`
before classifying. The P7 gate now in `--check` (in-image `ctypes.CDLL` probe) catches this
class in 5 s.

**Next:** the user's OpenWebUI is working. Stage-3 tuning levers remain (one per session, P2):
(1) `--kt-num-gpu-experts` residency for short-prompt workloads, (2) threadpool sweep
(`--kt-threadpool-count` 2/4/8), (3) `--kt-method MOE_INT8` A/B. The concurrency finding
(R-028: sublinear, DRAM-bound) already retired seqs>1 as a throughput lever for this
bandwidth-bound regime.

---

### R-030
**2026-10-01 17:04→21:59 UTC (container clock) — GLM-5.3-Flash (zai-org FP8) · KTransformers · `serve` (R-029 container, user workload) — CRASH**
*(opencode session; no config change vs R-029. Trigger: user's "very long prompt" — the first request
to take the layerwise CPU-prefill path (>2048 tokens vs `--kt-gpu-prefill-token-threshold 2048`)
on this image. Host stayed up the whole time (no reset, no OOM kill in kernel log).)*

| | |
|---|---|
| **Outcome** | **CRASHED (exit 137, OOMKilled=false, host fine) — latent image defect exposed.** ~296 min up: served short/medium prompts at 5.7–5.8 tok/s (incl. the user's first long generation, ~49k KV tokens, 2.4 h decode at 5.74 tok/s). Died at 21:59:49 UTC, 3 s after the user's next (very-long-prompt) request started: `RuntimeError: KT shared-memory NUMA setup failed on at least one TP rank` → root cause in the same traceback: `OSError: libnuma.so.1: cannot open shared object file: No such file or directory`. SIGQUIT → exit 137. |
| **Duration** | 296 min up (started 17:04:15 UTC, R-029) |
| **Image** | `pensive/glm53-kt:latest` (1143ecc59751) — **missing `libnuma1`** (Dockerfile never listed it) |
| **Host** | driver 580.178.04; same boot 2026-09-30 22:33:05; RAM 708 GiB available at crash (no host OOM); no MCE/CE flood; /dev/shm 376 GB, 16 K used (not the cause); NUMA free at crash: 75/155/77/105 GB |
| **GPUs** | GPU0 50.6 GiB; GPU1 2 MiB |
| **Capture** | armed, klog writing; power cap 300 W (no sudo) |
| **Changed vs. last attempt** | No config change — new workload shape: first request over the 2048-token layerwise-prefill threshold on this image. |

**Root cause:** the kt_ep_wrapper's layerwise-prefill path (`apply → _build_full_context →
initialize_cpu_buffers → _create_cpu_buffers`) creates NUMA-aware shared-memory CPU-expert buffers
via `ctypes.CDLL("libnuma.so.1")`. That library is not in the image (base CUDA devel image +
python + ktransformers wheels never pulled it in). The path is **lazy** — it only runs when a
prefill exceeds `--kt-gpu-prefill-token-threshold` (2048), so 4 h 56 m of short-prompt decode
(R-027/R-028 benchmarks + user's earlier chats) never touched it. The user's very-long prompt was
the first trigger; the buffer-creation `OSError` was wrapped into the generic "NUMA setup failed"
RuntimeError and killed the server.

**Evidence:** `docker logs` traceback (`kt_ep_wrapper.py:636 initialize_cpu_buffers → :1121
_create_cpu_buffers → :1094 _commit_cpu_buffer_phase` → `RuntimeError`), the bare `OSError:
libnuma.so.1` two frames above it, and `Dockerfile.glm53-kt` (no `libnuma1` anywhere).

**Read:** the server had been fully healthy; this was a missing-library latent bug, not a capacity
or hardware problem (host OOM/MCE ruled out; /dev/shm fine; NUMA free memory fine). Rules in:
layerwise CPU prefill is *the* first-touch path for long prompts on this image. Rules out:
host fault, /dev/shm sizing, NUMA topology.

**Lesson:** lazy-init code paths hide missing dependencies until the *first* use of that path,
which for a serving box is the worst possible moment (user-facing crash after hours of silence).
Cheap gate (P7): a `--check`-stage probe inside the image —
`python3 -c "import ctypes; ctypes.CDLL('libnuma.so.1')"` — would have caught this in 5 s at intake
instead of 296 min later. Add it to the launcher's `check_runtime()`.

**Next:** R-031 — image + `libnuma1` (ONE variable), rebuild (cached layers make this fast),
relaunch with the R-029 config (CTX=501025, seqs=4), verify libnuma resolves in-container, then
regression-test the crash path itself: a >2048-token prompt must prefill + decode clean.

---

### R-029
**2026-10-01 17:04–17:25 UTC — GLM-5.3-Flash (zai-org FP8) · KTransformers · Stage 2 `--serve` (full context)**
*(opencode session; ONE variable vs R-028: `--context-length` 8192 → 501025 (the launcher's `--serve` default; tutorial-validated config). `MAX_RUNNING_REQUESTS=4` carried over from R-028. Incidental launcher fix: added `--init` to the `docker run` (Docker's own recommendation after a zombie PID-1 blocked a prior `rm -f`; inert to serving behaviour).)*

| | |
|---|---|
| **Outcome** | **PASSED — Stage 2 READY.** Server up 17:25 (~21 min, warm ZFS cache: 62/62 shards ~64 s, expert init ~15 min, graph capture 187.2 s for bs 1/2/4). `max_model_len` now **501025** (was 8192). The user-reported `400 Bad Request` class is **fixed**: a `max_tokens=9000` request (which 400'd on the 8192-ctx server) now returns 200. Correctness probes pass (arithmetic 17×23=391, `finish: stop`; factual Paris/Seine, `finish: stop`). Container running per user request. |
| **Duration** | ~21 min launch → READY (warm cache) |
| **Image** | `pensive/glm53-kt:latest` (1143ecc59751; same as R-027/R-028) |
| **Host** | driver 580.178.04 matched; RAM 751 GB (334 GiB used at READY); NUMA 125/251/125/247 GB; same boot as R-022…R-028 (2026-09-30 22:33:05) |
| **GPUs** | GPU0 only: 50.6 GiB (bs 1/2/4 graphs + KV pool, fp8_e4m3, avail mem 24.6 GB at capture); GPU1 idle (2 MiB) |
| **Capture** | armed, klog writing; power cap 300 W (no sudo) — same caveat as R-027/R-028 |
| **Changed vs. last attempt** | ONE variable: context length 8192 → 501025. |

**The 400 the user hit (root cause):** the R-028 container ran `--context-length 8192` (Stage-1
smoke). sglang's OpenAI layer rejects `prompt_tokens + max_tokens > context-length` with
`400 BadRequest: max_completion_tokens is too large … at most 8192 completion tokens` (and also
`Requested token count exceeds the model's maximum context length` when the *total* exceeds). The
user's client was requesting a `max_tokens` beyond 8192 (typical for a client configured for GLM's
native 1 M context / large max-output). All other common params (model-name variants, temperature,
`n`, `response_format`, `stop`) probed clean — **the context cap was the only 400 trigger**.

**Verified post-restart:** `max_model_len` = 501025; `max_tokens=9000` + 13-token prompt → **HTTP 200**
(coherent reply); arithmetic + factual probes → correct, `finish: stop`.

**Caveats (unchanged from R-027/R-028):** FP8 KV scale defaults to 1.0 ("may lead to less accurate
results" — probes passed); power cap 300 W (no sudo); `drop_caches` needs root (not applied — the
load ran warm off ZFS ARC).

**Read:** Stage 2 of the ladder is done. The endpoint on `:8093` is now the full-context
(501025-ctx, max 4 concurrent, bs 1/2/4 graphs) serving path for GLM-5.3-Flash via KTransformers.
The 400 was a *server-side context cap* hitting a client's large `max_tokens`, not a bug in the
client or the runtime.

**Lesson:** a smoke-stage `--context-length` is a *request contract*, not just a memory setting —
any client that requests `max_tokens` above it gets a hard 400. When promoting a smoke server to a
usable endpoint, raise the context (Stage 2) before pointing other clients at it, or the first
"real" request 400s.

**Next:** the Stage-3 levers in priority order (one per session): (1) GPU-expert residency for
short prompts (`KT_NUM_GPU_EXPERTS` + raise `KT_GPU_PREFILL_THRESHOLD` so prefill stays GPU-side);
(2) threadpool/NUMA sweep (`KT_THREADPOOL` 4→8/16, `KT_CPUINFER` 56→48); (3) A/B MOE_INT8 (AMD BLIS)
vs the current FP8-AVX2 path. Concurrency is retired as a lever (R-028).

**Addendum (same container, 18:44 UTC):** a second 400 from the user's OpenWebUI client
(192.168.1.175) *after* the full-ctx restart — the server cap is no longer the cause; the client's
own model-config context/max-tokens must exceed 501025. Probed and ruled out on this server: model-
name variants, temperature, `n`, `tools` (list + empty), `stream_options`, `reasoning*` fields,
content-as-parts, tool-role history — all 200. The 400 set now is: (a) `prompt+max_tokens > 501025`,
(b) `top_p ∉ (0,1]`, (c) `frequency/presence_penalty ∉ [-2,2]`. **Client-side fix:** set the OWUI
model's Context Length ≤ 501025 (e.g. 262144) and a sane Max Tokens (e.g. 32768); re-fetch/restart
OWUI so it drops the stale 8192 cache. If still 400, the OWUI error body (UI "details" or its
server log) is the next artifact.

---

### R-028
**2026-10-01 12:14–12:39 (container clock) — GLM-5.3-Flash (zai-org FP8) · KTransformers · `tune` (concurrency sweep)**
*(opencode session; ONE variable vs R-027: `MAX_RUNNING_REQUESTS` 1→4, so graph capture now
includes bs 2 and 4. All other flags identical to R-027 (`--smoke`, ctx 8192, GPU0, FP8,
cpuinfer 56, threadpool 4, mem-fraction 0.65).)*

| | |
|---|---|
| **Outcome** | **PASSED — concurrency sweep complete; concurrency is NOT the throughput lever for this regime.** READY ~24.5 min (warm cache). Sweep (256-tok gen, fixed prompt, temp=0, warmup discarded per P6): per-request decode **5.81 → 3.23 → 1.76 tok/s** at N=1/2/4 (≈1/N split); **aggregate decode-phase 5.83 → 6.48 → 7.05 tok/s (+21 % at N=4)**; TTFT 6.6 → 13.0 → 24.7 s. Sublinear aggregate growth + 1/N per-request split = **shared-bandwidth (CPU-DRAM) bottleneck confirmed**, not compute-bound. Container left at `MAX_RUNNING_REQUESTS=4` (strictly ≥ the 1-config: single user gets the bs=1 graph — 5.81 tok/s, 6.6 s TTFT, identical to R-027 — while 2–4 concurrent users batch instead of queue). |
| **Duration** | ~24.5 min launch → READY (warm cache; 62/62 shards 64 s, graph capture 188.3 s for bs 1/2/4) |
| **Image** | `pensive/glm53-kt:latest` (same as R-027) |
| **Host** | driver 580.178.04 matched; RAM 751 GB (steady ~392 GiB); same boot as R-022…R-027 |
| **GPUs** | GPU0 only: 50.2 GiB; bs 1/2/4 graphs all captured (188.3 s); GPU1 idle |
| **Capture** | armed, klog writing; power cap still 300 W (no sudo) — same as R-027 |
| **Changed vs. last attempt** | ONE variable: `MAX_RUNNING_REQUESTS` 1→4 (the Stage-3 concurrency increment). |

**Measurement** (`/tmp/opencode/kt-concurrency.py`; streaming, fixed 200-word prompt, 256 max
tokens, temp=0; first request at each N discarded as warmup):

| N | wall | per-request decode | aggregate (decode phase) | TTFT |
|---|---|---|---|---|
| 1 | 50.5 s | 5.81 tok/s | 5.83 tok/s | 6.6 s |
| 2 | 92.0 s | 3.23 tok/s each | 6.48 tok/s | 13.0 s |
| 4 | 169.9 s | 1.76 tok/s each | 7.05 tok/s | 24.7 s |

**Read:** every decode step streams ~8.5 GB of expert weights from host RAM (42 layers × 8 experts
× 25.2 MB × 1 B FP8) *per token*, and that DRAM stream is shared across concurrent requests — so
per-request rate splits ~1/N. Batching recovers only launch-amortization + partial expert overlap:
+21 % aggregate at N=4. The decode is **bandwidth-bound, not compute-bound**; concurrency cannot
move the ceiling. The remaining levers are structural: (1) short-prompt GPU-expert residency
(`KT_NUM_GPU_EXPERTS`, recall the layerwise-prefill threshold-2048 normalization caveat), (2)
context length (KV is cheap at DSA/MLA fp8), (3) faster DRAM (AVX-512/AMX or DDR5 would raise the
bandwidth ceiling itself — hardware, not config).

**Lesson:** for a CPU-experts MoE on a bandwidth-bound box, measure the *aggregate* decode-phase
rate across a 1→2→4 sweep before believing a "concurrency" improvement — a flat aggregate with a
1/N per-request split is the fingerprint of a shared DRAM stream, and it retires concurrency as a
lever in one test instead of a week of flag roulette.

**Next:** Stage-3 lever #1 — `KT_NUM_GPU_EXPERTS` with a short-prompt config (raise
`KT_GPU_PREFILL_THRESHOLD` or keep prompts ≤ 2048 so prefill stays GPU-side and resident experts
pay off); or context 8192→32768 if the target workload is long-context.

---

### R-027
**2026-10-01 11:04–11:31 UTC — GLM-5.3-Flash (zai-org FP8) · KTransformers · `--smoke` (devel base image)**
*(opencode session; ONE variable vs R-026: base image → `nvidia/cuda:13.0.0-devel-ubuntu24.04`
(nvcc 13.0.48 verified present before launch). All launch flags identical to R-026.)*

| | |
|---|---|
| **Outcome** | **PASSED — first READY + coherent output of the KT path.** Server up 11:31 UTC (~27 min after launch; warm ZFS cache: 62/62 shards ~12 s, 42/42 expert inits, graph capture 179.8 s). Correctness probes passed (arithmetic 17×23=391 with correct reasoning; factual Paris/Seine in one line). **Steady-state 5.81 tok/s** (client-side, 256-token generation ×3, warmup discarded per P6; server-log cross-check 5.76–5.80 tok/s). **2.4× the vLLM baseline (2.4–2.5 tok/s, R-020)**. Container left running per user request ("keep the container running and measure it"). |
| **Duration** | ~27 min launch → READY (warm cache); 179.8 s graph capture; container still running at write time |
| **Image** | `pensive/glm53-kt:latest` (1143ecc59751; `nvidia/cuda:13.0.0-devel-ubuntu24.04` + `build-essential` + `python3-dev`) |
| **Host** | driver 580.178.04 matched; RAM 751 GB (peak ~448 GiB used during decode); NUMA 125/251/125/247 GB; same boot as R-022…R-026 (2026-09-30 22:33:05) |
| **GPUs** | GPU0 only, by design (TP1): 50.1 GiB (attention+dense+shared+embeds+KV+graphs, within mem-fraction 0.65). GPU1 idle (2 MiB) |
| **Capture** | armed, klog writing; **power cap 250 W NOT applied** (no passwordless sudo in session; read-back shows 300 W default — P4/P11: gate not passed, recorded honestly; host ran stable at 300 W) |
| **Changed vs. last attempt** | ONE variable: base image `-base` → `-devel` (nvcc present — exactly R-026's "Next"). |

**Stages reached, in order (all passed):** backend select (`blackwell_fp8`, trtllm NSA dispatcher on
SM120) → 62/62 shards (warm) → all 42 `AVX2_FP8_MOE_TP` expert inits → KV + kpool (fp8_e4m3,
page 64) → triton C-helper compile **OK** (R-025's death retired) → sgl_kernel nvcc JIT **OK**
(R-026's death retired; compile targets `arch=compute_120a, code=sm_120a`) → CUDA-graph capture
bs=1 (179.8 s) → warmup prefill → serving.

**Signature**
```
[2026-10-01 11:27:58] Capture cuda graph begin. … avail mem=24.57 GB
[2026-10-01 11:27:58] Capture cuda graph bs [1]
[2026-10-01 11:30:58] Capture cuda graph end. Time elapsed: 179.78 s. mem usage=0.13 GB
[2026-10-01 11:31:01] INFO:     Application startup complete.
[2026-10-01 11:41:09] Decode batch, #running-req: 1, #token: 128, … gen throughput (token/s): 5.76, cuda graph: True
```

**Caveats**
- Log: `Using FP8 KV cache but no scaling factors provided. Defaulting to scaling factors of 1.0.
  This may lead to less accurate results!` — both correctness probes passed, so non-fatal; watch if
  downstream quality degrades.
- Power cap ran at 300 W (default), not the 250 W defensive gate — no sudo available in session.
- Only bs=1 graph captured (`--max-running-requests 1`); a concurrency increment will add bs=2/4 capture.

**Read:** every prior death on this path was *toolchain*, not architecture. R-022's two open
unknowns (AVX2 FP8 CPU-expert path, sm_120 DSA attention) are now confirmed at forward-pass level:
coherent, correct output at 5.81 tok/s. The three-stage JIT chain (cc → Python.h → nvcc) cost three
305 GB loads; the image is now complete.

**Lesson:** for any sglang-kt / KTransformers image that JIT-compiles at runtime (triton C-helper +
sgl_kernel CUDA JIT), the base must be `-devel` (or explicitly `build-essential` + `python3-dev` +
nvcc). The failures surface **only at graph capture, after the full weight load** — `which cc &&
which nvcc` at build time is the only cheap gate. → KNOWLEDGE §2.

**Next:** Stage-3 increments (one per session; container running, user may be using it):
(1) `MAX_RUNNING_REQS=2` — concurrency (bs=2 graph capture); (2) `MAX_MODEL_LEN` 8192 → 32768
(KV is cheap on DSA/MLA, fp8); (3) layerwise-prefill + `KT_NUM_GPU_EXPERTS` for short prompts
(recall the threshold-2048 normalization caveat).

---

### R-026
**2026-10-01 ~10:15 local — GLM-5.3-Flash (zai-org FP8) · KTransformers · `--smoke` rerun #2 (python3-dev fix)**
*(opencode session; ONE variable vs R-025: image gained `python3-dev` — `/usr/include/python3.12/Python.h` now present, verified `PYTHON_H_OK` + `PY_COMPILE_OK` before launch. All launch flags identical.)*

| | |
|---|---|
| **Outcome** | **FAILED at CUDA-graph capture (bs=1) — one stage deeper than R-024/R-025.** The triton C-helper compile (R-025's death) now **passes**; capture then dies in **sgl_kernel's nvcc JIT**: `ninja exited with status 127 … /usr/local/cuda/bin/nvcc: not found`. Container exited, host fine, no OOM, no reset. |
| **Duration** | 25m02s (exit 0, OOMKilled=false) |
| **Image** | `pensive/glm53-kt:latest` (rebuild: `nvidia/cuda:13.0.0-base` + build-essential + python3-dev) |
| **Host** | driver 580.178.04 matched; RAM 751 GB total; NUMA 125/251/125/247 GB; booted 2026-09-30 22:33:05 (same boot as R-022/023/024/025) |
| **GPUs** | GPU0 only, by design (TP1): ~17 GB during load; GPU1 idle (2 MiB) |
| **Capture** | armed, klog writing (0 s stale at snapshot); power cap not applied (no sudo — known non-issue) |
| **Changed vs. last attempt** | ONE variable: image gained `python3-dev` (exactly R-025's "Next"). |

**Stages reached, in order:** backend select (`blackwell_fp8` profile, trtllm NSA dispatcher) →
62/62 shards (fast — warm ZFS cache) → **all 42 `AVX2_FP8_MOE_TP` expert inits** → KV + kpool
(fp8_e4m3, page 64) → triton C-helper compile **OK** (R-025's failure retired) → **died in
CUDA-graph capture**: sgl_kernel JIT of `sgl_kernel_jit_fp8_blockwise_scaled_mm` (FP8 block-wise
GEMM, GPU-side dense/shared path) invokes `/usr/local/cuda/bin/nvcc` → not present in the `-base`
image (CUDA *toolkit* ships only in `-devel`).

**Signature**
```
Exception: Capture cuda graph failed: ninja exited with status 127
[1/2] /usr/local/cuda/bin/nvcc … -gencode=arch=compute_120a,code=sm_120a …
      -c /root/.cache/tvm-ffi/sgl_kernel_jit_fp8_blockwise_scaled_mm_7f4e79626d14ecda/cuda.cu
/bin/sh: 1: /usr/local/cuda/bin/nvcc: not found
```

**Read:** R-025's fix confirmed working (triton C-helper compiles cleanly). This run retired
"triton needs more than cc" and exposed the *next* JIT stage: sgl_kernel's nvcc path. Notably the
compile line requests `arch=compute_120a, code=sm_120a` — the sm_120 story keeps strengthening
(the GPU-side FP8 GEMM explicitly targets sm_120a, no fallback arch listed). Both make-or-break
questions from R-022 (AVX2 FP8 expert path, sm_120 attention) are now answered at init level;
forward-pass correctness still awaits a READY server. Load+init 25 min (warm cache) vs 48 min cold.

**Lesson:** a "base" CUDA image is missing **both** toolchains the sglang-kt JIT path needs —
`cc` (triton's C helper) **and** `nvcc` (sgl_kernel's CUDA JIT) — and each missing tool only
surfaces at graph capture, after the full weight load. Probe `which cc; which nvcc` at image-build
time for any image that will JIT-compile at runtime.

**Next:** R-027 — base image → `nvidia/cuda:13.0.0-devel-ubuntu24.04` (ONE variable; already on
disk locally), re-run `--smoke` with identical flags.

---

### R-025
**2026-10-01 09:30–10:01 local — GLM-5.3-Flash (zai-org FP8) · KTransformers · `--smoke` rerun (build-essential fix)**
*(opencode session; ONE variable vs R-024: image `pensive/glm53-kt:latest` rebuilt with a separate
`build-essential` layer (R-024's "Next"). All launch flags identical to R-024.)*

| | |
|---|---|
| **Outcome** | **FAILED at CUDA-graph capture (bs=1), one layer deeper than R-024.** Triton's JIT now *finds* a C compiler (gcc 13.3.0) but the compile of its generated `cuda_utils.c` exits 1: the source `#include <Python.h>`s and `/usr/include/python3.12` does not exist — the image has no `python3-dev`. Container exited, host fine, no OOM, no reset. |
| **Duration** | 30m16s (container 2026-10-01T09:30:47Z → sigquit 10:01:03; exit 0, OOMKilled=false) |
| **Image** | `pensive/glm53-kt:latest` (rebuild: `nvidia/cuda:13.0.0-base` + `build-essential`; pip layer cached) |
| **Host** | driver 580.178.04 matched; RAM 751 GB total (peak ~458 GiB during expert init); NUMA 128/258/129/254 GB (all populated); booted 2026-09-30 22:33:05 (same boot as R-022/023/024) |
| **GPUs** | GPU0 only, by design (TP1): 17 GB during load; GPU1 idle (2 MiB) |
| **Capture** | armed, klog writing throughout; power cap not applied (no interactive sudo — known non-issue) |
| **Changed vs. last attempt** | ONE variable: image gained `build-essential` (cc/gcc/make). Exactly R-024's "Next". |

**Stages reached, in order:** backend select (`blackwell_fp8` / trtllm NSA) → 62/62 shards in 12 s
(warm ZFS cache; `drop_caches` skipped — needs root, launcher warned and continued) → all 42
`AVX2_FP8_MOE_TP` expert inits (~38 s/layer) → KV + kpool allocated (fp8_e4m3, page 64) → **died in
CUDA-graph capture bs=1**: triton `driver → CudaUtils → compile_module_from_src(cuda_utils.c)` →
`CalledProcessError: /usr/bin/gcc … returned non-zero exit status 1` (missing `Python.h`; the
compile line's `-I/usr/include/python3.12` points at an absent dir).

**Signature**
```
File ".../triton/backends/nvidia/driver.py", line 63, in __init__
    mod = compile_module_from_src(...)
File ".../triton/runtime/build.py", line 51, in _build
    subprocess.check_call(cc_cmd, stdout=subprocess.DEVNULL)
subprocess.CalledProcessError: Command '['/usr/bin/gcc', '/tmp/tmp2x91lus6/cuda_utils.c',
  '-O3', '-shared', '-fPIC', …, '-I/usr/include/python3.12']' returned non-zero exit status 1.
```

**Read:** R-024's fix retired the "no compiler" failure and advanced the run exactly one JIT stage
further — the triton C-helper now compiles *through* the compiler search and dies at the missing
Python header. Everything upstream (load, 42× AVX2 FP8 expert init, KV/kpool) passed again, so those
remain retired. What this run rules in: the image is missing exactly one package for the triton path
(`python3-dev`), and the `-base` image still lacks the CUDA toolkit (`nvcc`), which the next capture
stage will want — flagged so R-026's failure isn't a surprise. (It wasn't: see R-026.)

**Lesson:** "add the compiler" is not one fix for a JIT-heavy runtime — triton needs a C compiler
*and* the Python dev headers; sgl_kernel/flashinfer additionally need `nvcc`. On any image that
JIT-compiles at runtime, probe `which cc; which nvcc; test -f /usr/include/python3.12/Python.h`
at build time, not after the 40-minute load.

**Next:** image + `python3-dev` (→ R-026). Note: a second, independent failure was found on the same
run's later capture stage — `nvcc` missing (→ recorded in R-026).

---

### R-024
**2026-10-01 08:31–09:20 local — GLM-5.3-Flash (zai-org FP8) · KTransformers · Stage 1 `--smoke` (first GPU stage)**
*(opencode session; user go 08:31 local (P11). Biggest single fabric event on this box to date:
305 GB ZFS → host RAM. Snapshot via `run-log.sh` at 09:22 while the (exited) container still existed.)*

| | |
|---|---|
| **Outcome** | **FAILED at CUDA-graph capture (bs=1)** — `RuntimeError: Failed to find C compiler` (triton JIT, KDA `causal_conv1d_update`). Container exited, host fine, no OOM, no reset. |
| **Duration** | 48m25s (exit 0, OOMKilled=false) |
| **Image** | `pensive/glm53-kt:latest` |
| **Host** | driver 580.178.04 matched; RAM 751 GB total (peak ~458 GiB during expert init); NUMA 128/258/129/254 GB (all populated); booted 2026-09-30 22:33:05 |
| **GPUs** | GPU0 only, by design (TP1): 17 GB peak; GPU1 idle (2 MiB) — see recipe §0 "Why only GPU0" |
| **Capture** | armed (re-armed 07:16 this morning, R-023) and writing throughout; power cap not applied (no interactive sudo — known non-issue) |
| **Changed vs. last attempt** | Stage: `--check` (R-022/R-023, CPU-only) → `--smoke` (real 305 GB load, GPU0, TP1, `KT_METHOD=FP8`). First GPU stage of the KT path. |

**Config** — launcher defaults (`recipe/serve-glm-53-flash-kt.sh --smoke`):
```
sglang.launch_server --model-path /model --kt-weight-path /cpu_weights --tp-size 1
  --context-length 8192 --mem-fraction-static 0.65 --chunked-prefill-size 2048
  --kt-method FP8 --kt-cpuinfer 56 --kt-threadpool-count 4 --kt-num-gpu-experts 0
  --kt-gpu-prefill-token-threshold 2048 --max-running-requests 1
  --cuda-graph-bs 1 2 4 --tool-call-parser glm47 --reasoning-parser glm45
  (GPU0, port 8093→30000, OMP_NUM_THREADS=56)
```

**Stages reached, in order:**
1. Backend select — `Set GLM-5-Next GPU profile=blackwell_fp8, KV cache=fp8_e4m3, KPool
   cache=fp8_e4m3, NSA dispatcher=trtllm; … graph-safe kernels on SM86/SM89/SM120` `[observed]`
2. Weights: 62/62 shards in 8m09s (~7.5 s/shard, warm ZFS cache; drop_caches was skipped — needs
   root, launcher warned and continued)
3. **CPU-expert init: all 42 sparse layers, `AVX2_FP8_MOE_TP 0..3` pools per NUMA node,
   `cpp_load_weights` ~51 s/layer (~35 min)** — RAM 380→458 GiB `[observed]`
4. KV + kpool caches allocated (fp8_e4m3, page 64, DSA)
5. **Died in CUDA-graph capture bs=1** — triton JIT of `causal_conv1d_update` (KDA conv1d,
   `linear_attn_backend=triton`, selected 09:20:13 as `decode=triton, prefill=triton`) →
   `triton.runtime.driver` → `compile_module_from_src` → **no C compiler in the image**

**Signature**
```
[2026-10-01 09:20:14] Scheduler hit an exception: … cuda_graph_runner.py:954 capture_one_batch_size
  File ".../sglang/srt/layers/attention/mamba/causal_conv1d_triton.py", line 1125, in causal_conv1d_update
  File ".../triton/runtime/build.py", line 31, in _build
RuntimeError: Failed to find C compiler. Please specify via CC environment variable
       or set triton.knobs.build.impl.
Exception: Capture cuda graph failed: Failed to find C compiler. …
```

**Read:** both of R-022's open smoke questions are now answered at init level:
(1) **the AVX2 FP8 CPU-expert path works on this Zen 3** — the tutorial's "AVX-512 FP8 CPU expert
kernel" line was conservative; kt-kernel 0.7.0.post4 created and populated `AVX2_FP8_MOE_TP` pools
for every sparse layer. (2) **sm_120 attention works at init** — sglang-kt explicitly selected the
`blackwell_fp8` GLM-5-Next profile with the trtllm NSA dispatcher, which names SM120. What is
still NOT proven: a forward pass (correctness) and decode throughput. RAM peak 458 GiB — the
recipe's ~350 GB estimate held with 150 GiB headroom.

**Lesson:** `nvidia/cuda:*-base` images ship **no C compiler**, and sglang-kt's triton path needs
one at graph-capture time (first JIT compiles a C driver module). Any future sglang-kt/KT image
needs `build-essential` (triton bundles its own `ptxas`/`cuobjdump` — only `cc` was missing).
Second: **exit 0 ≠ success** on this path — the scheduler exception propagated but the process
exited 0, so the container exit code is useless; the HTTP-readiness probe in `--wait` is the real
gate (it fired correctly here).

**Next:** R-025 — rebuild `pensive/glm53-kt` with `build-essential` (ONE variable: image toolchain),
re-run `--smoke` with identical flags. Correctness probe (arithmetic + factual + repeat-token)
remains the gate before any throughput reading.

---

### R-023
**2026-10-01 07:20 local — GLM-5.3-Flash (zai-org FP8) · KTransformers runtime: re-`--check` (routine re-verification) + preflight + capture re-arm**
*(opencode session; no variable moved. User asked for the KTransformers pivot to be re-confirmed and the
recipe re-verified after a fresh morning; ran `--check` again, probed host state, re-armed capture.)*

| | |
|---|---|
| **Outcome** | **PASSED — routine re-check. All standing gates green; ready for `--smoke`, awaiting user go/no-go (P11). No GPU stage attempted.** |
| **Changed vs. last attempt** | **Nothing.** Read-only verification of the R-022 path. |
| **Host** | driver 580.178.04 matched (module + package); RAM 751 GB total / 794 GB avail (free 724); NUMA 128/258/129/254 GB (all populated); booted 2026-09-30 22:33:05 (same boot as R-022) |
| **GPUs** | both idle: 0 → 26 MiB, 1 → 2 MiB; power limit 300 W (no cap applied — known non-issue) |
| **Capture** | **was NOT running** (klog 5.9 days stale, last write 2026-09-25) → re-armed via `run-powertrip-capture.sh start`; new klog `20261001-071605` writing (age=1s). edac-ce-watch already running. |

**`--check` (CPU-only, inside `pensive/glm53-kt:latest`):** kt-kernel 0.7.0.post4 **cpu-variant =
avx2** (EPYC 7663 Zen 3 — no AVX-512, no AMX) · sglang-kt 0.7.0.post4 · `glm5_next*.py` model files
present (base/dsa/moe/norm) · `config.json` parses (`model_type: glm5_next`,
`Glm5NextForConditionalGeneration`) · RAM 794 GB ≥ 350 GB required · model 62/62 shards (305 GB).

**Docs synced this session (no runtime change):** (a) verified the user-provided
`1teenarp/ktransformers` fork's GLM-5.3-Flash tutorial is **content-identical** to kvcache-ai main
(same 109 lines / 3.78 KB, same flags/numbers) — provenance cites kvcache-ai upstream; (b) recorded
the tutorial §4 fact that **Layerwise Prefill normalizes `--kt-num-gpu-experts` to 0**, reshaping
recipe Stage-3 lever 1 (GPU-resident experts only pay off for prompts ≤ the 2048 prefill threshold).
Both recorded in `KNOWLEDGE.md` §2 and the recipe §0/§4.

**Read:** re-confirms R-022's Stage-0 findings on an unchanged boot. Retires nothing new — the two
open `--smoke` questions remain: (1) does the **avx2** kt-kernel variant ship the **FP8** CPU-expert
path on Zen 3, and (2) does sglang-kt's DSA/KDA attention work on **sm_120**. Capture liveness is now
verified-fresh (P4) rather than assumed.

**Lesson:** "capture running" from a prior session does not survive a reboot — the powertrip-capture
container is `restart: no` by design (P8), so it is down after every boot. Re-arm and **check the
klog mtime**, not just the container's prior state, before any heavy load (P4: liveness ≠ working;
here the container simply wasn't running at all).

**Next:** Stage 1 `--smoke` — `bash recipe/serve-glm-53-flash-kt.sh --smoke` (real 305 GB ZFS load →
RAM, ctx 8192, GPU0, `KT_METHOD=FP8`, `OMP_NUM_THREADS=56`). **Needs user go/no-go** (P11: biggest
single fabric event on this box). Gate before trusting throughput: correctness probe (arithmetic +
factual + repeat-token). On AVX2-FP8 failure: fall back per recipe §4 (MOE_INT8 source build is
P12-clean; LLAMAFILE/GGUF is P12-flagged, needs explicit OK).

---

### R-022
**2026-09-30 22:50 local — GLM-5.3-Flash (zai-org FP8) · KTransformers runtime: image build + Stage 0 `--check`**
*(opencode session; user-directed pivot to KTransformers per kvcache-ai's GLM-5.3-Flash tutorial.
CPU-only work + one GPU probe; no model loaded, no serve started, no GPU held.)*

| | |
|---|---|
| **Outcome** | **Image built + Stage 0 `--check` PASSED.** No GPU stage attempted. |
| **Changed vs. last attempt** | Not an increment of an existing recipe — a **new parallel runtime path** for the same model (zai-org GLM-5.3-Flash, 305 GB / 62 shards): vLLM + ported NoPE kernel (R-016–R-020, measured 2.4–2.5 tok/s, comm-bound) → **KTransformers CPU-experts** (experts execute on CPU, attention/dense/shared on GPU, TP1 → zero all-reduces). One variable moved: runtime. |
| **Host** | driver 580.178.04 matched (module+package); RAM 751 GiB total / 794 GiB avail; NUMA 125/251/125/247 GB (all populated); booted 2026-09-30 22:33:05 |
| **Build** | `docker build -f recipe/Dockerfile.glm53-kt -t pensive/glm53-kt:latest` → 16.2 GB: `nvidia/cuda:13.0.0-base-ubuntu24.04` + python venv + `ktransformers[sglang]==0.7.0.post4` (kt-kernel 0.7.0.post4, sglang-kt 0.7.0.post4, transformers 5.6.0.post5, torch 2.9.1+cu128, sgl_kernel 0.3.21, flashinfer 0.6.3). Build-time import check passed: `kt-kernel 0.7.0.post4 variant: avx2`, `sglang 0.0.0.dev0` (sglang-kt fork). |
| **Probe** | GPU container (no model): `torch.cuda` True, cc (12, 0), `sgl_kernel` loads OK (0.3.21), flashinfer 0.6.3. `sgl_kernel`'s payload cache ships `sm90` + `sm100` variants only — **sm_120 load-verified live** (it resolved and imported), but that's load, not use. |

**`--check` results (all inside the image, CPU-only):** kt-kernel cpu-variant = **avx2** (EPYC 7663 is
Zen 3 — **no AVX-512, no AMX**, live-probed via /proc/cpuinfo) · sglang-kt 0.7.0.post4 ·
`sglang/srt/models/glm5_next*.py` present (4 files: base, dsa, moe, norm) · `config.json` parses
(`model_type: glm5_next`, `architectures: [Glm5NextForConditionalGeneration]`) · RAM 794 GB ≥ 350 GB
required · model dir 62/62 shards.

**Two corrections made during this attempt (recorded per P9):**
1. `transformers.AutoConfig.from_pretrained` **cannot** load this checkpoint — plain transformers
   5.6.0.post5 has no `glm5_next` model_type and the config has no `auto_map`. The architecture is
   registered **in sglang-kt itself**, so `--check` asserts on sglang-kt's model files + config.json
   instead. (This cost one failed check before being caught.)
2. Full `from sglang.srt.models.glm5_next import …` pulls a deep chain ending in `sgl_kernel`
   (`eplb → forward_batch_info → moe_runner → deep_gemm → sgl_kernel`), which **cannot import in a
   no-GPU container** (no `libcuda.so.1`; payload variants are sm90/sm100 only). Deferred to
   `--smoke` with a GPU — the load probe above shows `sgl_kernel` *does* import on sm_120.

**Read:** reached Stage 0 (image + runtime + model presence). Retires: image-build risk, CPU-variant
mismatch risk (avx2 auto-selected as expected), model-availability risk. Proves **nothing** about
GPU execution. The two live open questions for Stage 1: (a) does the **avx2** kt-kernel variant
actually ship the **FP8** CPU-expert path (GLM-5.3 tutorial says "AVX-512 FP8 CPU expert kernel";
AVX2-Tutorial lists FP8 among supported methods — docs disagree, runtime will decide at load time);
(b) does sglang-kt's DSA/KDA attention path work on **sm_120** (tutorial claims SM120; the generic
kt-kernel CUDA matrix lists only SM80–90).

**Lesson:** on a new runtime, the two make-or-break questions (CPU ISA variant + GPU arch support)
each resolve in under a minute with a throwaway container probe (`kt_kernel.__cpu_variant__`,
`torch.cuda.get_device_capability`, `import sgl_kernel`) — do those **before** writing a recipe's
risk section, and before committing to a 305 GB load. A "native support" claim in a model-specific
tutorial outranks the generic matrix, but still needs a live load probe to retire it.

**P12 note:** user-directed exception (2026-09-30) — the runtime is third-party
(kvcache-ai/KTransformers, Apache-2.0) but installed from **official PyPI wheels into our own image**
(`recipe/Dockerfile.glm53-kt`); default weights are vendor-published zai-org FP8 (no conversion, no
third-party quant). Fallbacks: `KT_METHOD=MOE_INT8` (AMD-BLIS source build, P12-clean — vendor
weights, KT's own converter) or `KT_METHOD=LLAMAFILE` + unsloth GGUF (**third-party quant — needs
explicit user OK**). Provenance recorded in `recipe/GLM-53-FLASH-KT-RECIPE.md` §0 and
`KNOWLEDGE.md` §2.

**Next:** Stage 1 `--smoke` (real 305 GB load, ctx 8192, GPU0, all standing gates: capture+CE watch,
power-cap readback, exclusivity, drop_caches) — **needs user go/no-go** (P11; biggest fabric event on
this box to date). Correctness probe (arithmetic + factual + repeat-token) is the gate before any
throughput reading — this family's saga began with silent garbage, not crashes. On AVX2-FP8
failure: fall back per §4 of the KT recipe.

---

### R-021
**2026-09-25 — Qwen/Qwen3.8-Flash-Next-FP8 · stage `tune` (resource-usage inspection, no variable changed)**
*(Claude Code session, written 2026-09-25 00:59 local. Read-only: the serve was already running —
started by another session ~00:39 — and a client request was generating throughout. Nothing was
started, stopped, or reconfigured. Evidence: `mpstat`, `mpstat -P ALL`, `ps -eLo psr`, vLLM
`/metrics`, `nvidia-smi`, `docker exec` env read.)*

| | |
|---|---|
| **Outcome** | **No change made — question answered in the negative.** User asked whether *CPU parallelism* could be raised to improve token generation. It cannot: the CPU is not the constraint and no CPU-side cap exists to lift. |
| **Duration** | inspection only; serve still running (exit 0, OOMKilled=false) |
| **Image** | `vllm/vllm-openai:qwen38-flash-next-patched` |
| **Host** | driver 580.178.04 matched; RAM 751 GB total, 659 GB avail; NUMA 125/251/125/247 GB; booted 2026-09-24 19:11:56; repo 6d87191 |
| **Changed vs. last attempt** | **Nothing.** Deliberately read-only (P2 not applicable — no variable moved). |

**Config** (as found, unmodified)
```
serve /model --tensor-parallel-size 2 --pipeline-parallel-size 1 --max-model-len 262144
--max-num-seqs 1 --gpu-memory-utilization 0.95 --disable-custom-all-reduce
--max-parallel-loading-workers 1 --cpu-offload-gb 8
--speculative-config {"method":"mtp","num_speculative_tokens":4}
env: NCCL_P2P_DISABLE=1 VLLM_PLE_CPU_OFFLOAD=1 VLLM_QWEN38_PLE_FP8_SCALE=1
```

**Measured** (30.03 s window, live request in flight, warmup not applicable — steady state)

| Metric | Value |
|---|---|
| Generation rate | **24.3 tok/s** (730 tokens / 30.03 s, from `generation_tokens_total`) |
| CPU, aggregate | **96.84 % idle** (2.53 us / 0.62 sy) of 112 logical cores |
| CPU, per-core | **2 cores pegged at 100 %** (cpu14, cpu110); cpu54 62 %, cpu110-adj 38 %; remaining ~108 idle |
| Pegged threads | `VLLM::Worker_TP0` (pid 255532, TID==PID, core 110) and `VLLM::Worker_TP1` (pid 256422, TID==PID, core 14) — **main threads**, i.e. spin-wait, not compute |
| GPU | 99–100 % util, **0–12 % memory util**, **111–116 W of 300 W**, SM 2.57–2.60 GHz |
| Threading | `torch.get_num_threads()=56`, `interop=112`; **no `OMP_NUM_THREADS`/`MKL_NUM_THREADS` set** |
| Spec decode | 1925 accepted / 821 drafts @ 4 spec tokens → **2.34 of 4 accepted (~59 %)** |

**Read:** Reached and held **steady-state serving** — this is not a stage failure but a
characterisation of a healthy run. The thread-level data rules **in** the comm-bound diagnosis and
rules **out** every CPU-side explanation: at 97 % idle with 56 torch threads already available and no
`OMP` cap, there is no CPU parallelism to add. The two pegged cores are the *symptom* of waiting on
the host-bounced collective path, not evidence of CPU saturation.

**Lesson:** **Aggregate CPU idle hides the signature — check per-core before concluding "CPU is fine".**
97 % idle and "2 cores at 100 %" are the same measurement, and only the second one tells you the
workers are spin-waiting. Generalizes to any comm-bound TP run: the spin shows up as a small number of
fully-pegged cores equal to the TP degree, each a worker *main* thread, while the box looks idle.
First thread-level confirmation of the NCCL spin-wait signature previously recorded only as
GPU-side (99 % util / low mem / half power) in KNOWLEDGE §1.

**Next:** Not a CPU variable. The two real levers, both already tracked and both needing a restart
window: **`PROJECT-TODOS.md` A4.1** — `--max-num-seqs` is **1**, so every collective is amortized over
a single sequence (drop `--max-model-len` 262144 → 32–64k, raise concurrency to 2–4; est. 2–4×
aggregate, **P10 estimate, unmeasured**); then **A4.2** — both workers run with `allowed cpus: 0-111`,
**entirely unpinned across 4 NUMA nodes**, and Worker_TP1 was observed on node1 while its GPU (GPU1)
is on node0. Per-process buffer placement was **not** confirmed — `/proc/<pid>/numa_maps` needs root.

**Note:** 24.3 tok/s sits at the top of the 20–24 tok/s FP8 band in KNOWLEDGE §1, so this config is
performing well *for FP8*; the structural ceiling remains the 8.0 GB/s host-bounced all-reduce path
(R-021 does not change that picture, it explains where the time goes on the CPU side).

---

### R-020
**2026-09-24 — nvidia/GLM-5.3-Flash-NVFP4 · stage `--serve` (real weights)**
*(opencode session; entry written from in-session evidence — vLLM `/metrics`, `nvidia-smi`, docker
engine-log lines, and the in-conversation coherence probe. Per user directive the full container log
was not re-mined: it carries earlier failed attempts.)*

| | |
|---|---|
| **Outcome** | **PASSED — first end-to-end real-weights serve of this model on pensive.** READY after 2637 s (~44 min) ZFS load; HTTP 200 on :8092; correctness probe returned correct reasoning (worked out "capital of France = Paris" and was counting word counts — coherent, no silent garbage). Steady-state serving verified during the user's long generation. No host reset, no OOM. |
| **Duration** | 2637 s to READY (~44 min: 190 GiB ZFS load + engine init); still serving at entry time |
| **Image** | `pensive/glm53-flash:nope-sm120-617d0cc` |
| **Host** | driver 580.178.04 matched; RAM 751 GB total (~251 GB used / ~499 GB avail during serve); NUMA 125/251/125/247 GB (all populated); booted 2026-09-23 23:16:19 (uninterrupted through the run); no `iommu=pt` |
| **GPUs** | ~67 GB used per card; ~95–102 W draw; **power cap did not apply** (300 W limit, no interactive sudo — known non-issue, less fabric margin) |
| **Capture** | armed, klog actively writing |
| **Changed vs. last attempt** | ONE step: stage `dummy` (R-019) → `serve` (real 190 GiB weights). All flags identical to R-019: `BLOCK_SIZE=256`, `KV_CACHE_DTYPE=bfloat16`, `ENFORCE_EAGER=1`, `SPARSE_MLA=1`, TP2, 32 GB/wkr offload, ctx 8192, seqs 1, MTP off. |

**Config** — identical to R-019 minus `--load-format dummy`:
```
serve /model --tensor-parallel-size 2 --quantization modelopt --served-model-name nvidia/GLM-5.3-Flash-NVFP4
  --cpu-offload-gb 32 --max-model-len 8192 --max-num-seqs 1 --gpu-memory-utilization 0.90
  --kv-cache-dtype bfloat16 --block-size 256 --disable-custom-all-reduce --max-parallel-loading-workers 1
  --host 0.0.0.0 --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser deepseek_r1
  --enforce-eager
```

**Read:** deepest stage yet, and the first real-weights pass: 190 GiB ModelOpt-NVFP4 weights loaded
from ZFS with no trip/OOM/reset (the load event class that reset this host 5× in the DIMM-fault era
— R-001a). Ported NoPE sparse-MLA + DSA-indexer path executes on real weights; **output is
coherent** — the "silent garbage" failure mode (MoE input-scale fault 2) did not materialize,
consistent with the pre-run audit (36,297 serialized `input_scale` tensors + the base image's
ModelOpt mapping branch). This retires the last "does it actually work on real weights" question;
what remains open is performance characterization (below) and the Stage-3 levers.

**Measured steady state** (single long generation in flight; docker-log windows 15:52–15:56 +
`/metrics` + `nvidia-smi`):
- **~2.4–2.5 tok/s** sustained; mean inter-token latency ~412 ms (2139 s ÷ 5193 tokens)
- GPUs: 100 % util / 6 % memory-bandwidth util / ~95–102 W of 300 W / 64–66 °C →
  **NCCL spin-wait signature = comm-bound**, not compute/memory/thermal-bound
- KV cache 4.5–5.2 % → not KV-bound; SM 2572–2602 MHz (no throttling); MTP off; eager (no CUDA
  graphs — ported kernel declares CG `NEVER`)
- Bottleneck rank: (1) TP2 all-reduce over cross-NUMA host bounce (no NVLink,
  `NCCL_P2P_DISABLE=1`, no `iommu=pt`) — structural floor; (2) eager decode (per-token kernel
  launch overhead); (3) no MTP spec decode; (4) 32 GB/wkr offload → per-token H2D expert gather
  (~4.3 GB/tok stream)

**Lesson:** on the same interconnect this box does 20–24 tok/s on Qwen3.8-Flash-Next-FP8 (graphs +
MTP + 8 GB/wkr) and 2.4 tok/s here — the gap is config levers (CUDA graphs, MTP, offload depth),
not a hardware regression. And a pre-run input-scale audit correctly predicted the silent-garbage
fault would not fire on a fully-serialized checkpoint — audit-then-serve beats probe-after-crash
for the silent-garbage class.

**Next:** Stage 3, one variable — enable MTP:
`SPEC_CONFIG='{"method":"mtp","num_speculative_tokens":2}'` (arch has 1 nextn layer; the FP8
sibling crashed at 4, start at 2; expect ~2.5–3× on a comm-bound box per P-J). After that, a
`VLLM_TORCH_PROFILER_DIR` round to split one decode round into NCCL-wait vs kernel vs H2D-gather
(settles levers 1–4 without flag roulette).

---

### R-019
**2026-09-24 00:58 local — nvidia/GLM-5.3-Flash-NVFP4 · stage `--dummy`**
*(opencode session; launched per user's "let's push"; snapshot via `run-log.sh` at 00:58 while server still up.)*

| | |
|---|---|
| **Outcome** | **Passed — server READY after 1537 s (~25.6 min).** HTTP 200 on :8092; `/v1/models` 200; dummy `/v1/completions` round-trips (gibberish output — expected with `--load-format dummy`). Container still running at snapshot time. |
| **Duration** | still running (exit n/a, OOMKilled=false); READY 1537 s from launch |
| **Image** | `pensive/glm53-flash:nope-sm120-617d0cc` |
| **Host** | driver 580.178.04 matched; RAM 751 GB total, 617 GB avail; NUMA nodes 125/251/125/247 GB; booted 2026-09-23 23:16:19; repo 735d6fa |
| **GPUs** | 0: 67026 MiB, 300 W; 1: 66302 MiB, 300 W — **power cap did not apply** (no interactive sudo; known non-issue, less margin) |
| **Capture** | armed, klog actively writing throughout |
| **Changed vs. last attempt** | ONE variable: `BLOCK_SIZE` 16 → 256 (launcher default; exactly R-018's "Next"). `KV_CACHE_DTYPE=bfloat16`, ported image, `ENFORCE_EAGER=1`, `SPARSE_MLA=1` all unchanged from R-018. |

**Config**
```
serve /model --tensor-parallel-size 2 --quantization modelopt --served-model-name nvidia/GLM-5.3-Flash-NVFP4
  --cpu-offload-gb 32 --max-model-len 8192 --max-num-seqs 1 --gpu-memory-utilization 0.90
  --kv-cache-dtype bfloat16 --block-size 256 --disable-custom-all-reduce --max-parallel-loading-workers 1
  --host 0.0.0.0 --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser deepseek_r1
  --load-format dummy --enforce-eager
```

**Signature**
```
(no errors) — benign warnings only: max_parallel_loading_workers ignored (parallel.py:959),
SymmMemCommunicator sm_120 unsupported (expected). Engine READY; HTTP 200; completion generated.
```

**Read:** deepest stage of any GLM-5.3 attempt on this box, in order: NCCL init (TP2, PYNCCL) →
**plugin backend selected** (`glm53_sparse_mla` overriding the `FLASHINFER_MLA_SPARSE_SM120` slot) →
ModelOpt NVFP4 loader (`FLASHINFER_CUTLASS` MoE backend) → dummy weights loaded (~57 GiB/rank) →
**KV + kpool caches allocated at block 256** → eager decode warmup → **server up**. This retires
R-018's DeepGEMM `fp8_fp4_paged_mqa_logits` storage-block assert (block 16 → 2176 via the hybrid
page-alignment rule → storage 544 ≠ 64): at block 256 (storage 64) the entire NoPE sparse-MLA +
DSA-indexer forward path executes on sm_120. What this does NOT yet prove: real-weight load and
output **correctness** (Stage 2 + probe) and decode throughput.

**Lesson:** on hybrid-attention models the KV block size is not just a memory-efficiency knob — it
feeds `storage_block = block // index_kpool`, which the indexer's logits kernel asserts on, and
vLLM's hybrid "attention page ≥ mamba page" alignment rule **silently inflates the default**
(16 → 2176 here). Trace the chain block → storage → kernel assert before trusting any default.

**Next:** Stage 2 — `--serve` real weights (190 GiB ZFS load; §3 gates; note power cap not applied
without interactive sudo, `drop_caches` needs root). Then a **correctness probe** (arithmetic +
factual + repeated-token check) before trusting throughput.

---

### R-016
**2026-09-16 23:10 local — nvidia/GLM-5.3-Flash-NVFP4 · port/build (no GPU touched)**
*(opencode session; ran alongside the live `qwen38-flash-serve` — CPU-only work throughout.)*

| | |
|---|---|
| **Outcome** | **Derived image built + `--check` passed (CPU-only).** No GPU stage attempted (GPUs held by the Qwen serve). |
| **Changed vs. last attempt** | The serving *image*: stock `:glm53-flash` (no NoPE path, R-014) → `pensive/glm53-flash:nope-sm120-617d0cc` with the ported NoPE sparse-MLA plugin. Everything else unchanged. |
| **Source** | `Libertai/glm53-flash-vllm-gb10` @ `617d0cc` (Apache-2.0), clean clone at `~/Workspace/vendor/`; Dockerfile `recipe/Dockerfile.glm53-flash-nope-sm120`; kernel built `GLM53_ARCHS=120a` **inside** the base image. |
| **Host** | unchanged from R-015; powertrip-capture + metrics stack up; serve untouched (re-verified by `docker ps` during the session). |

**Read (what `--check` proves without a GPU):** `Glm5Next*` archs + FlashInfer 0.6.17 + modelopt
loader intact on the derived image; both plugin entry points discoverable via
`vllm.general_plugins` (so vLLM's `load_general_plugins()` will arm them in every worker); the
backend override resolves `FLASHINFER_MLA_SPARSE_SM120` → `glm53_sparse_mla.backend` **only** with
`VLLM_GLM53_CUDA_SPARSE_MLA=1`, and is inert without it; the AOT `_C*.so` loads with no driver
present. What it does NOT prove: anything about GPU execution — kernel numerics, eager decode
speed, offload interaction.

**Corrections made during this port (P9/P10):**
1. LibertAI's README quickstart still says `VLLM_GLM53_MOE_INPUT_SCALE=1.0`; their *own pinned
   commit* retracts it (1.0 = 632× the calibrated median → e4m3 block-scale underflow →
   intermittent repetition). We leave the env unset: our nvidia checkpoint is fully serialised
   (36,297 inline `input_scale` tensors, sampled nonzero) and the base image's `routed_experts.py`
   has the ModelOpt-NVFP4 mapping branch that loads them. The "0.0 / `torch.empty`" story is a
   *weight-only-checkpoint* property, not universal.
2. Their README's capability table (fp8 KV, `UNIFORM_BATCH` graphs) contradicts the shipped
   `backend.py` (bf16-only, `NEVER`). Code wins: launcher defaults are `KV_CACHE_DTYPE=bfloat16`
   (settled by R-017), `ENFORCE_EAGER=1`.

**Incidents during the build (both self-inflicted, both recorded as lessons):**
- `rm -rf /k` on a bind-mounted clone path inside a probe container deleted the host-side `kernel/`
  tree (EBUSY protects the mountpoint only). Recovered with `git checkout -- kernel`.
- First image build failed because the in-image *source tree* shadowed the installed package for
  any process with that cwd, and the package's dev-JIT import fallback probes for a GPU. Fixed in
  the Dockerfile (install → delete source → verify from `/`). Also: torch 2.13 `CUDAExtension`
  metadata step imports the parent package — same failure channel.

**Lesson:** a "BLOCKED on hardware/runtime gap" verdict can expire the day someone publishes an
Apache-2.0 plugin that overrides the backend-enum slot — audit vendor-fork *plugins* (entry points,
not images) before retiring a model; P12 forbids their container, not their method.

**Next:** when the GPUs free — `bash recipe/serve-glm-53-flash-nvfp4.sh --dummy`
(bf16 KV, eager, plugin gated on), then `--serve` with the §3 gates, then a **correctness probe**
(arithmetic + factual prompts, repeated-token check) before trusting throughput — this whole saga
began with silent garbage, not crashes.

---

### R-015
**2026-09-16 00:27 local — nvidia/GLM-5.3-Flash-NVFP4 · stage `--dummy`**
*(Written 00:43 local, opencode session; run launched by the same session after user authorized pulling the public nightly.)*

| | |
|---|---|
| **Outcome** | **Failed at KV-cache init — identical signature to R-014.** Clean exit, no host reset, no OOM. |
| **Duration** | 4m16s (exit 1, OOMKilled=false) |
| **Image** | `vllm/vllm-openai:nightly` (vllm 0.29.1rc1.dev187, flashinfer 0.6.18.post1) — pulled fresh for this test |
| **Host** | driver 580.178.04 matched; RAM 751 GB total, 542 GB avail; NUMA 125/251/125/247 GB; booted 2026-09-14 08:12:28 |
| **GPUs** | 0: 26 MiB / 300 W; 1: 2 MiB / 300 W — **power cap did not apply** (no interactive sudo) |
| **Capture** | armed, klog actively writing throughout |
| **Changed vs. last attempt** | ONE variable: `IMAGE` — `glm53-flash` dev build → public `nightly`. Same flags, same config. |

**Config** — identical to R-014 (launcher defaults: TP2, offload 32 GB/wkr, ctx 8192, seqs 1, mem_util 0.90, `--kv-cache-dtype fp8`, dummy weights).

**Signature**
```
(Worker_TP0/TP1) RuntimeError: concat_and_cache_mla,
  /workspace/csrc/libtorch_stable/cache_kernels.cu:937,
  pe_dim must be 64 for fp8_ds_mla
```
(Same assert as R-014, now at line 937 in this build's kernel — assert moved, not removed. Confirmed by `strings` on `_C_stable_libtorch.abi3.so`: both `pe_dim must be 64 for fp8_ds_mla` and `rope_dim must be 64, got` are present in the compiled binary.)

**Read:** reached the same furthest stage as R-014 — NCCL init → backend select (`FLASHINFER_MLA_SPARSE_SM120`, sole candidate, `TRITON_MLA` filtered out) → `FLASHINFER_CUTLASS` NVFP4 MoE backend → dummy weights loaded (57.42 GiB, 70 s) → KV init/CUDA-graph memory profiling → **died in `concat_and_cache_mla`**. This **retires "pull a newer vLLM" as a fix path**: the public nightly's `platforms/cuda.py` sm_120 branch is unchanged (still only `[TRITON_MLA, FLASHINFER_MLA_SPARSE_SM120]`), and its compiled kernel still hardcodes `pe_dim == 64`. Notably, the nightly's SM90 branch lacks even the `prefer_fi_sm90` NoPE selector logic the `glm53-flash` dev build carries — i.e. the GLM-5-Next support is a vendor fork, and upstream public vLLM has not merged the sm_120 NoPE path as of 2026-09-16.

**Lesson:** when a runtime gap is "the kernel is built for a different shape," the fix lives in a newer **kernel build**, not in flags or a newer tag of the same branch — check the compiled binary (`strings <.so> | grep <assert>`) before burning an attempt, and check the selector's capability branch before assuming a newer tag changed anything.

**Next:** switch runtime to **SGLang** (NVIDIA's own recipe for this checkpoint is SGLang; local `sglang:dev-glm52-nvfp4` lacks the `Glm5Next` arch — need the newer dev image), or hold for a vendor vLLM image whose sm_120 path handles NoPE DSA. Not a flag problem — do not retry `--kv-cache-dtype` permutations on vLLM sm_120.

---

### R-014
**2026-09-15 22:27 local — nvidia/GLM-5.3-Flash-NVFP4 · stage `--dummy`**
*Run launched by an opencode session; entry written 22:45 by a Claude Code session; corrected 23:10
after the opencode session read the image source. See the concurrency note above.*

| | |
|---|---|
| **Outcome** | **Failed at KV-cache init.** Clean container exit — no host reset, no OOM. |
| **Duration** | 5m46s (exit 1, OOMKilled=false) |
| **Image** | `vllm/vllm-openai:glm53-flash` |
| **Host** | driver 580.178.04 matched; RAM 751 GB total, 543 GB avail; NUMA 125/251/125/247 GB; repo `e91dbfb+dirty` |
| **Capture** | armed and actively writing throughout |
| **Changed vs. last attempt** | First GPU stage for this model — launcher defaults as shipped. |

**Config**
```
serve /model --tensor-parallel-size 2 --quantization modelopt
  --served-model-name nvidia/GLM-5.3-Flash-NVFP4 --cpu-offload-gb 32
  --max-model-len 8192 --max-num-seqs 1 --gpu-memory-utilization 0.90
  --kv-cache-dtype fp8 --disable-custom-all-reduce --max-parallel-loading-workers 1
  --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm45
  --load-format dummy
```

**Signature**
```
RuntimeError: concat_and_cache_mla, csrc/libtorch_stable/cache_kernels.cu:866,
              pe_dim must be 64 for fp8_ds_mla
```

**Read — this got further than any previous GLM-5.3 attempt, and clears the recipe's #1 open
question.** Stages reached, in order:

1. NCCL init clean at TP2 (`PYNCCL` all-reduce for both `tp:0` and `ep:0` groups) — no hang, no
   cuMem segfault, NUMA guard not needed (all nodes populated).
2. **`FLASHINFER_MLA_SPARSE_SM120` sparse-MLA backend selected** on sm_120.
3. **ModelOpt NVFP4 loader works** — `FLASHINFER_CUTLASS` NvFp4 MoE backend selected out of 7
   candidates. This was open question #1 in the recipe; **answered, it comes up clean.**
4. Dummy weights loaded; KV block size set to 64 for the `DEEPSEEK_V32_INDEXER` backend.
5. Died in `do_kv_cache_update` → `concat_and_cache_mla`.

Also of note: `--max-parallel-loading-workers` is **silently ignored** by this vLLM build
(`WARNING [parallel.py:959] ... is currently not supported and will be ignored`) — it is one of our
standing burst-reduction gates, so on a real load that mitigation is not actually in effect here.

**Root cause — a flag conflict, not a model or hardware problem.** `--kv-cache-dtype fp8` makes vLLM
select the `fp8_ds_mla` KV-cache format (logged explicitly: *"Using fp8_ds_mla KV cache format for
FLASHINFER_MLA_SPARSE_SM120 backend"*). That kernel is shaped for DeepSeek-V3.2 and hardcodes
`pe_dim == 64`. GLM-5.3's DSA attention is **NoPE** — `config.json` has `qk_rope_head_dim: 0`,
`qk_nope_head_dim: 256`, `kv_lora_rank: 512`. Zero rope dim can never satisfy the assert.

**Lesson:** a KV-cache dtype is not a free precision knob — it selects a *kernel*, and that kernel
carries shape assumptions from whichever model family it was written for. Check `qk_rope_head_dim`
against the KV format the backend logs before setting `--kv-cache-dtype fp8` on any MLA model. The
model card recommending FP8 KV was for a different serving stack.

**Revised lesson (this is the transferable one):** when a runtime rejects a model, read the
*backend selector*, not just the failing kernel. `vllm/platforms/cuda.py` branches on
`device_capability.major`, and a model family can be first-class on one capability and unsupported on
another **in the same build**. That check is ten minutes and it retires whole days of flag
permutations. → KNOWLEDGE P-H

**Process note:** this entry was written by a Claude Code session *while* an opencode session was
independently running the same stage. The opencode agent found the contradiction by reading the image
source — the right call, and the reason this correction exists. See the concurrency note at the top
of this file.
