# P2.3 — Routing-skew / active-union probe (DeepSeek-V4.1-Flash TP2, promoted-P2 config)

Date: 2026-12-19. Author: dsv41-throughput-tester subagent (parent task P2.3, plan §2.1 NEXT #2).
RUN-LOG: R-127 (probe) · R-128 (canonical restore). One variable vs promoted-P2 canonical:
**`--enable-return-routed-experts` instrumentation flag only** — serving config otherwise
byte-identical (P2 staging dedup flat_i64 block=4096, ctx 524288, seqs 12, cap-90 experts,
6 GiB KV, graphs, parsers, dev-copy MODEL), loopback-only fork `:8194`
(`recipe/serve-deepseek-v41-flash-p2route.sh`, container `deepseek-v41-flash-p2route-serve`).

## Method

- Fork served with `--enable-return-routed-experts` (aux_output_config confirmed in launch log).
  OpenAI chat responses carry per-choice `routed_experts`: base64 .npy, **uint16**,
  shape `(num_tokens-1, 40, 6)` = logical expert ids (0..383) captured at the router BEFORE the
  P2 patch remaps topk_ids (all 40 routed-MoE layers; layers 0–26 host-offloaded, 27–39
  GPU-resident). Verified row count = P + C − 1 (e.g. P=43, C=24 → 66 rows, 23 pure-decode).
- Probe: `recipe/experiments/p2_routing_probe.py` via new wrapper
  `recipe/experiments/p2_routing_probe_run.sh` (P3: probe runs in a `--rm` official-nightly
  container, `--network host`, NO GPU, no DeepGEMM import). Warmup discarded (P6); 6 sequential
  c=1 diverse prompts (max_tokens 24, temp 1.0, thinking on, ignore_eos) + 12 concurrent
  bench-mimic prompts (essays 500–511, same template as the R-124 campaign bench), 23 decode
  steps each. Access log: 22 request lines, **all 172.17.0.1** (no external/tailnet clients).
- Server-side readbacks at launch: offload 90.7/wkr, loading 50.56 GiB, KV 2,445,538 tok =
  4.66× @ 512K, P2 staging live (prewarm + 0.630 GiB flat_i64 buffers + `staging active` lines
  at capture batches 6/24/48/72 slots), graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6
  (0.35 GiB), GPUs 62,974–62,984 MiB/card → margin ~10.2 GiB, 0 Xid, caps read back 250 W.
  (`p2route-launch.log`, `p2route-inspect.json` — mounts = model + vllm-cache + P2 patch only;
  all 6 `VLLM_P2_*` env present.)

## Results (all measured; details in `routing-summary.json`)

### c=12 per-step union U (12 seqs × 6 topk = 72 slots → dedup to U)
- **U_mean 20.22, U_min 6, U_max 41, U_p50 21, U_p90 29** (23 steps × 40 layers); **steady-state
  (steps 8+, ramp excluded) U_mean 23.55, min 13, max 41, p90 30** — the early steps (U≈7) are the
  batch still filling, so steady U is the operative figure for copy bytes.
- Steady host-layer (0–26) U mean **23.60 → copy bytes ≈ 5.57 GiB/step** at c=12-short vs
  1.417 GiB at c=1 (U=6) — the U-scaling law in action (3.9× bytes).
- **Caveat (P-R):** these are 24-tok outputs with an identical prompt template → contexts diverge
  far less than the real 384-tok campaign bench. U ramps with divergence: ~7 (batch filling) →
  ~24 steady (24-tok, same template) → **≈48 (R-124 diverse 384-tok bench)**. Quote U alongside
  every c12 number; short-probe coverage figures are upper bounds for real-workload coverage.
- Per-layer U mean range **16.6–25.6 across all 40 layers** — flat, no hot layer; host layers
  (0–26) mean ≈20.4 ≈ resident layers (27–39) ≈19.8. No layer-specific caching target.
- U_hist: bimodal — a low cluster (U=6–10, 122 cells: the ramp/partial-batch steps) and the
  steady cluster U=13–36 (peak 19: 66 cells, 24: 64 cells).

### c=1 per-step union (refinement, `p2_routing_refine.py`)
- **Per-(step, layer) U = 6.00 exactly on every c=1 prompt (max 6)** — the 6 topk picks never
  collide within a layer-step at c=1 → **dedup is structurally neutral at c=1** (matches R-122's
  measurement) and copy bytes at c=1 are irreducible below 27 × 6 × 8.96 MiB = 1.417 GiB/step
  without a cross-STEP cache.
- Cross-layer union within a step ≈ **179–182 of 240 slots** — an expert hot at one layer is
  rarely hot at another layer in the same step; hot sets are per-layer by necessity.

### Frequency skew (c=12; per-layer over all 276 selected ids/step)
- distinct experts/layer mean **80.3 of 384** (min 53) → routing touches ~21 % of the space.
- **top1 11.4 % · top8 47.7 % · top16 65.1 % · top10 % (38 experts) 87.7 %** of selections;
  normalized entropy mean 0.614 (0.533–0.733). Real skew, but heavy tail: even 128 pinned
  experts cover only ~80 % of union members (below).

### Stability (consecutive decode steps)
- c=12: step→step union **Jaccard 0.404; prev-union contains 55.5 %** of the next step's union.
- c=1: Jaccard 0.239; prev-contains 0.354. Reuse is moderate, not high — a cache must tolerate
  ~45 % per-step turnover at c=12.

### Hot-set coverage (train first half of steps → test second half, per layer)
| H (experts/layer) | union coverage (c12 test) | selection coverage | VRAM (27 host layers × 8.96 MiB) |
|---|---|---|---|
| 4 | 13.9 % | 27.0 % | 0.94 GiB |
| 8 | 23.4 % | 39.0 % | 1.89 GiB |
| 16 | 37.0 % | 52.9 % | 3.78 GiB |
| 32 | **55.1 %** | 68.3 % | **7.56 GiB** |
| 64 | 74.3 % | 82.6 % | 15.12 GiB (> margin) |
| 128 | 79.8 % | 86.3 % | 30.24 GiB (impossible) |

- Cross-workload transfer (c=1-trained hot set → c=12 test): H=8 20.6 %, H=16 31.7 %, H=32 46.3 %
  — ~9 points WORSE than same-workload-trained → hot sets are workload-specific.
- c=1 same-workload split-half: H=16 33.7 %, H=32 48.1 % union coverage.

### Predicted wall-time (first-order model: wall ≈ resid + 27·U·8.96 MiB / 23.15 GB/s)
Calibrates exactly at the c=1 anchor (U=6 → 77.55 ms = measured R-125 wall) but **over-predicts
~8–13 % at larger U** (U=15 → 186 ms vs 164.5 observed; U=48 → 538 ms vs ~498 ms bench ITL) —
effective copy bandwidth improves with larger contiguous U; treat as conservative.

| U | pred c1-residual wall ms | | U | pred ms |
|---|---|---|---|---|
| 6 | 77.6 (= measured) | | 32 | 362 |
| 12 | 143 | | 48 | 538 (bench ≈498 obs) |
| 16 | 187 | | 62 | 691 |
| 24 | 275 | | 72 | 801 |

Hot-cache prediction (same-U baseline, c12 short-probe coverage, refined
`p2_routing_refine.py`): H=8 → step −21.3 %, H=16 → −33.7 %, H=32 → −50.2 %, H=64 → −67.6 %
(pred wall 192/162/121/79 ms vs same-U baseline 244 ms; c=1: H=32 → −41 % of wall). **Note:**
the JSON's `c12_pred_gain_pct` compares against the observed homogeneous-trace wall (164.5 ms,
U≈15), not the same-U baseline — use the percentages above (gain vs same-U predicted wall) for
decisions.

## Interpretation for P2.4 / P2.7 (parent decision)

1. **Copy bytes = U × 8.96 MiB × 27 confirmed as the step-time law** — U-reduction scales the
   whole step, but no cheap fixed hot set wins big: within the ~9.2 GiB post-sweep VRAM margin
   (5 GiB watch rule), only H≤32 fits (7.56 GiB) and it covers 55 % of the (short-probe) union
   — less on the real diverse workload, and it breaks the margin watch rule (leaves ~1.6 GiB).
   H=64 (74 %) does not fit. **P2.7 as a static frequency-pinned cache is margin-blocked unless
   P2.8/P1 first funds VRAM.**
2. The strongest cache signal is **dynamic, not static**: 55.5 % of each step's union was in the
   previous step's union (c=12). An adaptive "keep last step's staging + copy only the delta"
   design (union-minus-prev-union) captures that containment without a frequency table — but
   needs graph-safe eviction/remap bookkeeping and still misses ~45 %/step.
3. **P2.4 (copy-engine tuning) remains the workload-independent win** and is NOT invalidated:
   skew does not change the copy-rate ceiling (23.1 GB/s in-server vs 25.6 bare / 28.0 bulk);
   +8 % copy ≈ +6–7 % single regardless of U.
4. Routing is NOT uniform (top-10 % = 87.7 % of selections) but is NOT concentrated enough for a
   small static cache either — the union, not the frequency, is the operative quantity for copy
   bytes.

## Files

- `routing-summary.json` — full machine-readable results (probe stdout tail in `probe-run.log`).
- `decode-rows/c1-*.npy` (6 files) + `c12-*.npy` (12 files) — per-request decode-row expert ids,
  int32, shape (23, 40, 6).
- `p2route-launch.log` — full fork container log; `p2route-inspect.json` — docker inspect proof.
- `nvidia-smi-fork.txt` — GPU state during the fork window (62,984 MiB, 250 W caps).
- Probe runner: `recipe/experiments/p2_routing_probe_run.sh` (+ `p2_routing_probe.py`);
  refinement: `recipe/experiments/p2_routing_refine_run.sh` (+ `p2_routing_refine.py`).
