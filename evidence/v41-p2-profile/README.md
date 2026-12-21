# P2.5 — Profile of the promoted P2 decode step (2026-12-19, R-125)

**Method:** torch-profiler capture of the PROMOTED P2 config on a loopback fork
(`recipe/serve-deepseek-v41-flash-p2prof.sh`, NAME `deepseek-v41-flash-p2prof-serve`, PORT 8194
bound 127.0.0.1 only, MODEL = NVMe dev-copy). Fork = canonical + profiler mount (`/profiles`) +
`--profiler-config` torch CPU+CUDA; serving flags byte-identical to canonical R-124
(P2_EXPERT_STAGING=1, dedup, flat_i64 block=4096, ctx 524288, seqs 12, cap-90/experts, 6 GiB KV,
graphs, parsers). **No serving-side variable changed vs canonical** — instrumentation only.
Warmups discarded (P6); first profiled iteration excluded (profiler-start artifact, P-P), steady
= 5 steps × 2 ranks (c=1) / 6 steps × 2 ranks (c=12). Analyzer:
`recipe/experiments/p2_analyze_trace.py` (validated against P0 traces → reproduces R-113 exactly).

**Launch readbacks (fork):** offload **90.7**/wkr, loading **50.56 GiB**/rank (419 s/519 s),
KV **2,445,538 tok = 4.66×** @ 512K, graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay 6/6,
VRAM **62,970 MiB/card → margin 10.20 GiB**, staging buffers **0.630 GiB** slots=72
flat_i64 w1/w1s/w2/w2s strides w1s(92160,1,2304) w2s(46080,1,5120), prewarm + dedup copy path
active (block=4096), prefill gate rows=8192 can=False. 0 Xid. Host: Shmem 608 GiB, MemAvail 329 GiB.
EDAC: capture-ledger 22697 → **22698 (+1 CE, corrected DRAM ECC, mc#0 csrow#1 channel#5 = MM6,
05:12:49 during weight load)** — benign, no UE, no reset. Access log: 172.17.0.1 (local) only.

## c=1 steady step (mean of 10 step-ranks; capture ITL median ≈ 78 ms = promoted-P2 baseline reproduced)

| Component (kernel self-time) | mean ms/step | % of wall | counts/step |
|---|---:|---:|---:|
| **p2_copy (`_p2_copy_unique_kernel`)** | **65.749** | **84.8 %** | 108 = 27 layers × 4 tensors |
| other (act_and_mul/silu 9.209, MXFP8 quantize 2.791, gemvx 1.59, topk/indexer/etc.) | 14.884 | 19.2 % | 808 |
| fi_gemm (flashinfer mxfp8 GEMM) | 7.423 | 9.6 % | 210 |
| moe_gemm (local DeepGEMM on staged data 1.856 + 13 resident layers 1.118) | 2.998 | 3.9 % | 88 |
| nccl_allreduce / allgather | 1.247 / 0.028 | 1.6 % | 81 / 4 |
| mHC TileLang | 0.822 | 1.1 % | 160 |
| sparse_mla | 0.617 | 0.8 % | 80 |
| p2_dedup (`_p2_dedup_kernel`) | 0.263 | 0.3 % | 27 |
| gather_embed_logits / uncat | 0.361 / 0.096 | 0.6 % | 130 / 81 |
| **wall / busy / idle / kernel_sum** | **77.552 / 77.201 / 0.351 / 94.488** | overlap **1.22×** | |

- GPU busy 99.5 % (sampled); idle 0.5 % — the step is fully occupied; **the serial per-layer copy
  chain IS the critical path** (27 × ~2.44 ms).
- Copy occupancy: **copy active 85.5 % of wall; copy SOLO 68.7 %; copy overlapped with compute
  only 16.5 %** → ~12–15 ms of compute (fi+other+moe+mhc+sparse) runs mostly OUTSIDE copy windows.
- Effective copy bandwidth: U=6/layer ⇒ 6 × 8.96 MiB × 27 ≈ 1.45 GiB staged → **~22 GB/s in-server
  vs 25.6 GB/s bare-copy bench (86 %) and 28 GB/s bulk DMA (79 %)**.
- vs P0 (R-113): host-MoE in-kernel UVA wait (94.18 ms) is gone; it became 65.75 ms dedicated copy
  + 1.86 ms local GEMMs (−27 ms net = the +31.9 % single-stream win). Measured self-times of
  concurrently-scheduled kernels changed (act_and_mul 0.005→0.23 ms/call; mxfp8 GEMM 0.201→0.035
  ms/call) — scheduling/contention artifact of the re-ordered streams, not a compute change.

## c=12 steady step (mean of 12 step-ranks; short 24-tok homogeneous prompts)

| Component | mean ms/step | % of wall | notes |
|---|---:|---:|---|
| **p2_copy** | **142.532** | **86.6 %** | copy solo **81.2 %**, copy+compute overlap **5.1 %** |
| moe_gemm | 7.914 | 4.8 % | |
| other | 13.412 | 8.2 % | |
| fi_gemm | 5.317 | 3.2 % | |
| nccl_allreduce | 3.069 (sd 1.67) | 1.9 % | variable — sync-wait variance |
| mHC 1.262 / sparse 0.811 / dedup 0.271 / gather 0.450 / nccl_ag 0.098 / uncat 0.128 | | | |
| **wall / busy / idle / kernel_sum** | **164.468 / 163.547 / 0.921 / 175.264** | overlap 1.07× | steps 149.5–191.6 |

- **Trace step wall (164 ms) ≪ the R-124 campaign-bench c=12 ITL (497.7 ms).** Implied routing
  union from copy bytes ≈ **U≈15/layer here vs U≈48** in the campaign bench (12 diverse 384-tok
  prompts) — step time scales with the per-layer expert union (copy bytes = U × 8.96 MiB × 27).
  Confirms **P2.3 (routing-union skew probe) is the right next diagnostic** and that c=12 ITL is
  union-size-dominated, not fixed-overhead-dominated.
- Copy solo 81.2 % at c=12 → even less overlap headroom than c=1.

## Decision inputs for the parent (per plan §2.1 NEXT)

1. **P2.4 copy-engine tuning** (+8 % copy = 27.69 slice_copy DMA vs 25.6 Triton bench): ≈ −5 ms
   c=1 step (~+6–7 % single) — real but second-order vs bytes.
2. **P2.6 side-stream overlap**: headroom ≈ wall − copy ≈ 11.8 ms c=1 (15 %) / 21.9 ms c=12 (13 %),
   but copy solo 68.7 %/81.2 % shows compute and copy are already mostly serialized by the
   layer dependency (copy of layer i+1 needs layer i+1's routing) — only the ~16 %/5 % currently
   overlapped is "free"; larger gains need cross-layer prefetch, which is router-blocked.
3. **P2.3 routing-union probe first**: c=12 time tracks U directly (U≈15 → 164 ms, U≈48 → ~500 ms);
   any U-reduction (hot-expert cache P2.7, adaptive fallback) scales the whole step.
4. **P2.8/P1 (cap/arena)**: unchanged value (~1–2 layers at ~2.4 ms/layer copy + 1.9 ms GEMM saved
   per host layer moved ≈ ~4 ms/layer ≈ 5 %/layer single-stream) — now cheaper-looking than pre-P2
   because a resident layer skips BOTH the copy and its local GEMM.
5. Copy bandwidth is already at 86 % of the bare-copy bench and 79 % of bulk DMA — the remaining
   copy gap is per-layer overhead (4 launches + dedup + staging bookkeeping ≈ 0.3 ms/layer).

## Files

- `p2-c1_*.pt.trace.json.gz` (rank0/rank1 + frontend), `p2-c12_*` — raw torch profiler traces
- `capture-summary.json` / `capture-summary-c12.json` — request-level capture evidence
  (c=1 warmups 77.95/78.07 ms median; c=12 12/12 streams OK)
- `analysis-c1.json` / `analysis-c12.json` (+ `-stdout.txt`) — analyzer output
- `p2prof-launch.log` — full fork docker logs (launch → ready)
- `p2prof-inspect-args.json` / `p2prof-inspect-mounts.json` / `p2prof-inspect-p2env.txt` — config proof
- `nvidia-smi-during-c1.csv` / `-c12.csv` — 1 Hz GPU sampler (mostly idle rows; captures were ~8 s —
  use trace `gpu_busy_pct_sampled` 99.3–99.5 % for utilization truth)
