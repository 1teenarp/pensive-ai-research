# P2.4 copy-engine / Triton microbenchmark — phase 1 bare-container screening (R-129)

Date: 2026-12-19 13:19–13:25 UTC · GPUs stopped for the window (canonical :8094 torn down first,
R-088b fallback pattern). Harness (parent-authored, unmodified): `recipe/experiments/p2_copy_tune_bench.py`
via `p2_copy_tune_bench_run.sh`, official `vllm/vllm-openai:nightly`, `--rm` bare container,
`--network none`, one GPU at a time. Outputs: `copytune-gpu{0,1}.json` + `.log` (this dir).
Pre-window state: `pre-window-snapshot.md`, `pre-window-readbacks.txt`.

**Screened shapes = the exact promoted-P2 live TP2 expert tensors** (UVA host source, int64 flat rows):
w1 [384,2304,2560]u8 (737,280 i64/expert) · w1s [384,2304,40]i32 (46,080) · w2 [384,5120,576]u8
(368,640) · w2s [384,5120,9]i32 (23,040) → **8.965 MiB/expert**. Sets: `c1_u6` (6 slots, U=6,
53.79 MiB) and `c12_u48` (72 slots, U=48 unique, 430.31 MiB). reps n=15, 3 warmups, CUDA-event
medians; per-variant try/except + `torch.equal` correctness vs `index_select` reference.

## Verdict (one line)

**NEGATIVE/NULL for kernel tuning: every screened variant is bandwidth-identical at
25.4–25.6 GB/s = 91 % of the 28.0 GB/s bulk-DMA ceiling; block/warps/cache/eviction/hint/grid
orderings move nothing (±0.1 %), fused/persistent shave ≤0.29 % (c=1) / ≤0.04 % (c=12).
The promoted `flat_i64 block=4096` base config is already at the Triton-achievable ceiling.**

## Results — GPU0 (`copytune-gpu0.json`, exit 0, 0 errors, all `copy_ok=True`)

Δ vs `base_b4096_w4` (the promoted kernel config). slice_dma's Δ is not byte-comparable at c=12
(it copies all 72 slots incl. duplicates = 645.47 MiB; GB/s quoted on its own bytes).

| variant | c1_u6 median ms (GB/s) | Δ vs base | c12_u48 median ms (GB/s) | Δ vs base |
|---|---|---|---|---|
| **base_b4096_w4** (promoted config) | 2.2148 (25.47) | — | 17.6514 (25.56) | — |
| base b2048/b8192/b16384, w8 | 2.2140–2.2168 (25.44–25.47) | −0.03…+0.09 % | 17.6512–17.6544 (25.56) | ±0.02 % |
| base +cache .cg / .cv / .cg+.cs / evict_first / hint | 2.2146–2.2155 (25.46–25.47) | −0.01…+0.03 % | 17.6510–17.6530 (25.56) | ±0.01 % |
| grid_1d chunkfast / slotfast / +cg | 2.2146 (25.47) | −0.01 % | 17.6514–17.6515 (25.56) | ±0.001 % |
| **fused** b4096_w4 (1 launch/layer) | **2.2084 (25.54)** | **−0.286 %** | **17.6452 (25.57)** | **−0.035 %** |
| fused b8192_w8 / +cg / +cg+cs | 2.2084 (25.54) | −0.286 % | 17.6452–17.6462 (25.57) | −0.035…−0.030 % |
| **persistent** chunkfast / slotfast | 2.2084–2.2092 (25.53–25.54) | −0.286…−0.249 % | 17.6462–17.6473 (25.57) | −0.029…−0.023 % |
| ref index_select (torch, 4 launches) | 2.2404 (25.17) | +1.16 % | 17.6883 (25.51) | +0.21 % |
| ref slice_dma (copy_ per slice) | 2.3329 (24.18) | +5.34 % | 27.5692 (24.55) | +56 % (645 MiB copied) |
| ref bulk_dma (contiguous ceiling) | 2.0132 (**28.02 GB/s**) | ref | — (same call) | ref |

## Results — GPU1 (`copytune-gpu1.json`, exit 0, 0 errors, all `copy_ok=True`)

Same table shape; **GPU0 ≈ GPU1 within 0.2 %** on every variant.

| variant | c1_u6 median ms (GB/s) | Δ vs base | c12_u48 median ms (GB/s) | Δ vs base |
|---|---|---|---|---|
| **base_b4096_w4** | 2.2186 (25.42) | — | 17.6790 (25.52) | — |
| fused b4096_w4 (all cg/cg_cs identical) | 2.2125 (25.49) | −0.275 % | 17.6728–17.6749 (25.53) | −0.035…−0.029 % |
| persistent cf/sf | 2.2125 (25.49) | −0.275 % | 17.6739–17.6759 (25.53) | −0.029…−0.018 % |
| grid 1d (3 orderings) | 2.2187 (25.42) | +0.001 % | 17.6791–17.6800 (25.52) | ±0.006 % |
| ref index_select | 2.2436 (25.14) | +1.12 % | 17.7170 (25.47) | +0.22 % |
| ref slice_dma | 2.3312 (24.19) | +5.07 % | 27.6446 (24.48) | +56 % (645 MiB copied) |
| ref bulk_dma | 2.0129 (**28.02 GB/s**) | ref | — | ref |

## Findings

1. **The copy is purely bandwidth-bound on the UVA source-read path.** No screened knob (block
   2048→16384, warps 4/8, `.cg`/`.cv`/`.cs` cache modifiers, `evict_first`, `max_contiguous`
   hints, 1D grid ordering, fusion, persistence) moved bandwidth by more than ±0.1 % except the
   launch-count reducers (fused/persistent) at ≤0.29 %. Correctness `copy_ok=True` on all 23
   variants × 2 sets × 2 GPUs.
2. **The 25.5→28.0 GB/s gap to bulk DMA was NOT closed by any variant** — it lives in the UVA
   read path itself (source-page mapping/faulting), not in launch structure or cache policy.
   This bounds the P2.4 phase-2 upside: the hoped "+8 % copy ≈ +6–7 % single" (plan §2.1) would
   require closing this bare-bench gap, which screening shows is not reachable by these kernel
   variants.
3. **In-server gap attribution:** promoted-P2 in-server effective copy ≈23.2 GB/s (R-125) =
   91 % of this bench's 25.6 GB/s. Since launch structure is bench-neutral, the in-server gap is
   NOT the 4-launch structure either — remaining suspects: UVA source-page placement/fault
   behavior of the 608 GiB offload pool (vs a fresh 3.6 GiB pinned bench buffer), per-layer
   serialization/graph-replay bookkeeping, or source-buffer NUMA locality.
4. **Phase-2 in-server candidates (ranked, for fork A/B — parent decides):**
   - **fused 1-launch-per-layer** (108→27 launches/step): bench-neutral bandwidth, but the only
     structural change that removes per-launch graph-replay bookkeeping in-server; cheap to A/B.
     Expected ≈0–2 % single — bounded by the −0.29 % bench delta.
   - **persistent grid-stride**: equivalent effect, same expectation.
   - **No block/warps/cache/grid lever exists** — do not spend a fork on those (all ±0.1 %).
   - The real remaining lever is the UVA read path (25.6→28.0), outside this screening's scope.
5. refs reproduce prior evidence: bulk 28.02 GB/s = R-114's 28.0; index_select ≈ base (the
   promoted Triton kernel matches torch's optimized path); slice_dma per-slice `copy_` is slower
   per-byte here at these shapes and is not graph-safe (and at c=12 copies duplicated bytes).

## Quirks / deviations

- **Wrapper arg-drop bug (P4 catch, harness NOT modified):** `p2_copy_tune_bench_run.sh` collects
  `EXTRA_ARGS` but never forwards it (line 33 passes `"$@"`, empty after the parse loop). Parent
  commands `-- --reps 15` (GPU0) and `-- --reps 10` (GPU1) were therefore silently dropped; both
  runs used the harness default **reps=15**. GPU0's spec was matched exactly by the default;
  GPU1 ran full-screening at n=15 instead of n=10 (protocol-equivalent, more samples, same
  variant set as GPU0 — arguably a cleaner A/B). Also note the parent's fallback only-list
  `--only base,fused,grid,persistent,ref` would have been dropped too (and would additionally
  have skipped `ref_bulk_dma`, whose outer gate string `bulk_dma` contains none of those
  substrings). Flagged for the parent to fix (`"$@"` → `"${EXTRA_ARGS[@]}"`).
- Canonical teardown reproduced the R-088b signature: `--stop` rm -f silent-fail → `docker kill`
  "no exit event" → exit 137 @ ~60 s → `--stop` removed; GPUs 2 MiB + Shmem 11.5 MB verified
  before the bench (pre-window readbacks file).
- Host during window: 0 new CE (sysfs mc0 CE=1/UE=0 unchanged, watch counter 22698), 0 new Xids,
  capture klog writing throughout, no reboot (uptime 2026-12-14 16:37:21 unchanged).
- No bench container left behind (`--rm`; verified), GPUs idle at 2 MiB before restore.

## Parent addendum (post-run, 2026-12-19)

- Wrapper bug fixed in `recipe/experiments/p2_copy_tune_bench_run.sh`: it now forwards
  `"${EXTRA_ARGS[@]}"` instead of `"$@"`, so `--reps` / `--only` work as documented. (The R-129 run
  above used the pre-fix wrapper and therefore ran default n=15 on both GPUs — recorded as-is.)
- Documentation synced: plan §2.1 P2.4 marked DONE/negative with the P2.8/P1 fractional-cap
  windows added (87.374 GiB → layer26 resident; 84.012 GiB → layer25+26 resident); recipe §0/§6,
  KNOWLEDGE P-T + DeepSeek family bullet, PROJECT-TODOS A8, SYSTEM-SPEC banner, RESUME-NOTE updated.
- **Session decision (user, 2026-12-19):** stop here for this session. Queue for subsequent
  sessions: **P2.8/P1 boundary cap + arena squeeze FIRST, then P2.7 dynamic delta-cache.**
  Canonical `:8094` remains the proven P2 server; no further GPU window was opened.
