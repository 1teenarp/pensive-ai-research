# R-136 — promotion relaunch of the P2.8b canonical config (parent-promoted 2026-12-20)

Relaunched `deepseek-v41-flash-serve` :8094 on the updated canonical launcher defaults
(auto CPU_OFFLOAD_GB=87.374 @ TP2 + KV_CACHE_MEMORY_BYTES=4294967296 = 4 GiB; NO env overrides,
MODEL= dev-copy override only) and validated end-to-end vs R-132 expected readbacks. Left serving.

## Files
- preflight-r135-snapshot.txt — R-135 container state (cap-90/6GiB), GPUs, EDAC/Xid/capture/access-log baselines before teardown
- devcopy-fingerprint.json + devcopy-lastshard-md5.txt — dev-copy verification (48/48 shards, size fingerprint MATCH, index+config sha256, 3/3 sampled md5 vs ZFS source)
- launch-console.txt — launcher stdout (auto-resolve line, KV arena line, P2 staging line)
- launch-args-verify.txt — docker inspect args/env/mounts/ports + power-cap readback
- launch-readbacks.txt — offload 87.41 / loading 53.86 GiB / KV 1,630,343 tok 3.11x / graphs 7-5-6 / staging 0.630 / gate checks / numactl / VRAM / host / EDAC / Xid
- final-readbacks.txt — /v1/models max_model_len, post-bench VRAM, Shmem/MemAvail, EDAC/Xid/klog, bench JSON summary
- smoke-arith.json.txt / smoke-tool.json.txt — 17x23 -> '391' finish=stop; get_weather finish=tool_calls
- bench-knee.json (+ ../promotion-r136-r136-knee.json) — confirmation bench c=1 12.714 tok/s / ITL 74.5 ms; c=12 24.67 tok/s / ITL 474.6 ms
- numa_maps-tp0.txt / numa_maps-tp1.txt — worker NUMA evidence (TP0 prefer:3 N3=160.1 GiB; TP1 prefer:2 mapped 2.7 GiB, rest ghost pages)
- memsample-r136.log — 5 s host-RAM curve across the load
- docker-inspect-r136.json — full container inspect

## Result
ALL R-132 expected readbacks land EXACT: offload 87.41/wkr (26 full layers 0-25, layer26 resident),
loading 53.86 GiB, KV 1,630,343 tok = 3.11x @ 524288, graphs PIECEWISE 7/7 + FULL 5/5 + decoder-replay
6/6 (0.35 GiB), staging 0.630 GiB flat_i64 + is_uva=False can=False marker=None resident-layer gate lines,
margin 8.49 GiB/card at launch (64,726 MiB) -> 8.39 post-bench (64,826), caps 250 W, EDAC 0 new, 0 Xid,
klog fresh, access log 172.17.0.1-only, 0 preemptions, 2 transient allocator OOM-retries (same class as R-132).
Bench: c=1 12.71 tok/s / 74.5 ms (vs R-132 mean 12.58 / 75.5 = +1.0%, in band); c=12 24.67 tok/s / 474.6 ms
(vs R-132 mean 24.95 = -1.1%, within the c=12 noise band).
