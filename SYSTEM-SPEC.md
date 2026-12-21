# System Specifications — build "pensive"

> **STATUS BANNER (updated 2026-12-21, P2.7b).**
> - **2026-12-21 (R-142/R-143; R-144 confirmatory; validation R-145): DeepSeek-V4.1-Flash-1214 —
>   P2.7b funded cache geometry PROMOTED; canonical :8094 serving it.** Funding rung cap
>   87.374→**90.735** → 27 full host layers 0–26 offloaded = **90.77 GiB/wkr**, loading
>   **50.50 GiB**, frees layer26's 3.3618 GiB/rank (alone costs −2.7 % c=1 / −3.1 % c=12, control
>   R-142); ONE variable `P2_CACHE_SLOTS` 4→**16** on that cap (27 × 16 × 8.96 MiB = **3.78
>   GiB/rank**; net margin +0.49 GiB) → **c=1 18.61 tok/s / 49.45 ms (+25.0 % vs R-139;
>   +29.5 % vs control), c=12 31.79 / 368.7 ms (+18.5 %; +22.4 % vs control), margin 9.40 GiB
>   launch / 7.00 post-deep** (≥5 watch PASS), KV 1,222,746 = 2.33× @512K, 54 cache-state lines
>   K=16 143.4 MiB/layer; broad 6/6 exact, long gate 256/256 token_ids + logprob 0.0 vs valid
>   R-137-era chain (R-144 showed the 09:29 baseline was a busy-server outlier), deep 306,875-tok
>   needles verbatim; 0 new CE/Xid. Rollback to P2.7 K=4: `P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374`
>   (margin 8.98/6.14); P2.8b: `P2_CACHE_SLOTS=0` + 4 GiB arena + `deep_gemm_moe_p2.py`.
>   **Next: K=32 needs another funding layer (+3.73 GiB/rank, ~−3 % drag); P2.6 closed by
>   dependency analysis (≤~2–3 %; fresh profile R-140/R-141: copy 79.3 %/84.2 % of wall, overlap
>   0.3 %/0.0 %); P3/P4 ≤2.5 %.**
> - **2026-12-20 (R-131…R-134; relaunch R-136): DeepSeek-V4.1-Flash-1214 — P2.8/P1 boundary cap
>   + arena squeeze DONE — P2.8b PROMOTED; P2.8d rejected on margin.** The UVA offloader commits
>   whole params (cap checked before each param), so fractional caps land exact layers: arena
>   6→4 GiB neutral (**1,630,343 tok = 3.11× @512K**) + cap 90→**87.374** → offload **87.41** =
>   26 full layers (0–25), layer26 resident (loading 50.56→**53.86 GiB**) = **c=1 12.58 tok/s
>   / 75.5 ms (+3.0 % over P2 12.20/77.8), c=12 24.95 tok/s 3-pass mean, margin 8.51 GiB pre-deep
>   / 6.04 post-deep**; smokes + 306,875-tok needles exact, 0 preemptions/CE/Xid → all gates pass,
>   launcher defaults now cap 87.374 + 4 GiB arena (rollback cap 90 + 6 GiB arena). Arena 4→3 GiB
>   neutral (2.33×); cap **84.012** (two resident layers, c=1 13.00/72.9 ms = +6.6 %, c=12 25.20)
>   measured but **post-deep 4.00 GiB < 5 GiB watch → NOT promoted** (deep workspace fixed
>   ~2.3–2.5 GiB; transient allocator OOM retries 0→2→2→4). Evidence `evidence/v41-p2-boundary/`.
>   **Next: P2.7 dynamic delta-cache** — **DONE + PROMOTED 2026-12-20 (R-137/R-138; validation
>   R-139, top bullet)**: K=4 LFU cache + arena 3 GiB → 14.76 tok/s single / 26.81 c12.
> - **2026-12-19 (R-129/R-130): DeepSeek-V4.1-Flash-1214 — P2.4 copy-engine/Triton tuning is a
>   clean NEGATIVE/NULL.** Bare-container screening on the exact TP2 expert shapes (both GPUs,
>   23 variants × 2 sets, all `copy_ok=True`) put EVERY Triton variant at **25.4–25.6 GB/s = 91 %
>   of the 28.0 GB/s bulk-DMA ceiling**: block 2048–16384, warps 4/8, `.cg`/`.cv`/`.cs`,
>   `evict_first`, contiguity hints, 1D grid ordering all ±0.1 %; fused 1-launch-per-layer and
>   persistent grid-stride only −0.29 % c=1 / −0.04 % c=12. The promoted `flat_i64 block=4096`
>   kernel is already at the Triton-achievable ceiling; the 25.5→28.0 gap is the UVA source-read
>   path itself, and the in-server 23.2-vs-25.6 gap (R-125) is therefore NOT launch structure.
>   No fork A/B is justified (fused upper bound ~0–2 %); canonical `:8094` restored unchanged
>   (R-130, all readbacks exact). Evidence `evidence/v41-p2-copy-tune/`. (Superseded 2026-12-20:
>   P2.8/P1 boundary cap + arena squeeze done — P2.8b promoted, see top bullet; next is P2.7.)
> - **2026-12-18 (R-111…R-124): DeepSeek-V4.1-Flash-1214 — P0 profile → P2 expert-staging overlay
>   PROVEN + PROMOTED; canonical :8094 now at 12.20 tok/s single (ITL 77.8 ms, +31.9 %) and
>   23.54 tok/s aggregate @ c=12 (R-124 single-pass; fork 24.38/481.7; baseline 17.23/688.3,
>   +36.6 %); c=1/2/4/8/12 = 12.20/13.86/17.13/21.21/23.54; broad deterministic accuracy 6/6 exact
>   (max 7.15e-7 one-ULP logprob at 3923-tok depth; tool_calls exact).** P0 (R-111/R-113) proved
>   the 103.3 ms round was 91 % a serial 27-layer UVA-offloaded MoE chain (94.18 ms). P2 overlay
>   (`recipe/experiments/deep_gemm_moe_p2.py`, bind-mounted over vLLM deep_gemm_moe.py; canonical
>   launcher default `P2_EXPERT_STAGING=1`, rollback `0`): graph-safe Triton unique-expert dedup
>   (0.028 ms) + int64 vectorized copy of only unique active experts from UVA host into 0.63 GiB
>   GPU staging at 25.6 GB/s (91 % bulk DMA; 1.81× stride/byte index_select), preserving TMA scale
>   strides, same DeepGEMM kernels; prefill (>12 rows) and GPU-resident layers bypass untouched.
>   Dedup was essential: staging duplicates lost −26 % at c=12 (R-120); unique union (U≈48 at
>   c=12) flipped it to +42 % in the fork (R-122). VRAM margin 10.20 GiB/card pre-deep at launch,
>   9.19 GiB post-sweep (>5 GiB watch; monitor creep). Pushed model-dir `run.sh` bundles the
>   overlay under `.pensive-patches/` + pinned GitHub URL fallback. Remaining ladder (routing-skew
>   probe, copy-engine/TMA tuning, promoted-P2 profile, overlap/hot-set cache): plan §2.1.
> - **2026-12-16 (R-100…R-103): DeepSeek-V4.1-Flash-1214 — placement fix + seqs=12 = new best:
>   9.25 tok/s single (ITL 103.8 ms), 17.23 tok/s aggregate @ c=12.** (R-101) The UVA offloader's
>   default fills `--cpu-offload-gb` in declaration order (vLLM #54593; fix #54610 closed unmerged),
>   keeping the first ~23 layers' **dense weights host-resident and re-streamed every token**;
>   `--cpu-offload-params experts` (launcher default now; cap-90 unchanged) put all dense
>   GPU-resident: **1.90× single-stream**, margin improved (~10.9 GiB/card). (R-102) `MAX_NUM_SEQS`
>   8→12: **+12.6 % aggregate**; cap-85 ladder step skipped on re-computed math (~+5 % for a
>   ~5.9 GiB margin — exchange rate halves under experts-only placement). (R-103) Forensics:
>   **"unattributed Shmem" solved — ~361 GiB of the 608 GiB plateau is driver-held ghost pages**
>   (UVA offloader frees the pinned CPU tensor after the device view; audit with cgroup
>   `memory.numa_stat`); **node 0 holds ~185 GiB ≈ TP1's footprint → suspected remote hot path
>   [inferred]**; **PCIe = Gen4 x16 under load** (old "Gen3-capped" entry corrected); bulk pinned
>   H2D re-measured **27.5/28.3 GB/s** vs UVA decode stream ~14.7 GB/s ≈ **53 % → ~2× headroom**,
>   NUMA-preferred-entrypoint experiment is the documented next candidate. **Filed upstream
>   (user-approved): vllm#75012 (SM120 V4.1 KV-layout integration gap) + #54593 comment (A/B
>   data).** 0 CE throughout; tool-call/parallel-call/reasoning smokes ✓. Server left running
>   :8094 with external tailnet clients active — audit access logs around probe windows.
> - **2026-12-14/15 (R-084→R-098): DeepSeek-V4.1-Flash-1214 FP8 REOPENED, PROVEN, AND OPTIMIZED —
>   serving :8094 on `vllm/vllm-openai:nightly`.** The `-1214` repo is weight-identical to the R-044
>   build; its 751 GiB-era closure was the host wall, not structure — on 1003 GiB the construction
>   ramp **plateaus at 786 GiB Shmem** (ARC yields 479→38 GiB). tcfix/cu129 is **structurally dead**
>   for this model on sm_120: DeepGEMM sm_120f kernels hard-require **CUDA ≥ 13** (KNOWLEDGE §3).
>   **Measured (optimized config — offload cap 90/wkr + 6 GiB arena + seqs 8 + graphs + parsers,
>   the launcher defaults after the R-097/R-098 residency ladder): 5.09 tok/s single-stream
>   (ITL 196 ms), 11.6 tok/s 8-way aggregate**, TTFT ~2.8 s; parallel tool calls +
>   `reasoning_effort` template knob verified live. Ladder 200→90 = 1.52× (P-N exchange,
>   ~2 ms ITL per GiB moved per rank, linear to the ~9.8 GiB/card margin floor + watch rule). Decode is
>   **host-weight-stall-bound** (100 % util @ ~91 W — R-089 corrected the earlier "launch-bound"
>   read); the winning lever is the offload-cap↔VRAM-residency exchange (~2 ms ITL per GiB moved,
>   KNOWLEDGE P-N); dspark spec rejected (0.51×). Launch cycle: 66 min from HDD → **~20 min from the
>   NVMe dev-copy** (SOP step added to AGENTS.md §6; dev copy at `/home/praneet/models-cache/` —
>   **kept per user directive 2026-12-16** for future recipe work; the old weight-identical
>   `deepseek-ai/DeepSeek-V4.1-Flash` dir was **deleted** on user confirmation, /trunk/ai free
>   1.1→1.4 T). Host facts re-verified this boot: driver
>   **595.112.07** matched; **GPU0→NUMA node 3, GPU1→node 2** (GPU1 was node 0 pre-board-replacement
>   — re-probe, don't trust old docs); `iommu=pt` live, NCCL P2P/CUMEM confirmed under load;
>   /trunk/ai = single-HDD ZFS pool "lake" (~250 MiB/s ceiling); clean poweroff 12-12 21:21 (not a
>   trip); 0 CE/UE. Power caps still 300 W (250 needs root); drop_caches needs root — both
>   warn-and-continue in launchers.
> - **2026-12-08 (R-079/R-080): GPU0 re-assigned — `minimax-h3-image-serve` (:8101) STOPPED per
>   user, replaced by `qwen-image-21-serve` (:8102)** — Qwen-Image-2.1 (`QwenImage21Pipeline`:
>   DiT ~7.1B + Qwen3-VL ~8.8B TE, bf16) served **whole-card resident** (32.5 GiB, NO offload) via
>   vLLM-Omni 0.33 — image `vllm/vllm-omni:minimax-h3-image` (**the `:qwen-image21` tag is vLLM
>   0.29 and cannot serve it** — pick omni images by registry grep, KNOWLEDGE §2). **~20 s per
>   1024² image** (50 steps @ ~2.7 it/s), UP 105 s, EDAC CE delta 0, bge-m3 unaffected. MiniMax
>   restore = `bash recipe/serve-minimax-h3-image.sh --serve`. Current GPU map: GPU0 = bge-m3
>   (:8100) + qwen-image-21 (:8102); GPU1 = qwen4-fp8 (:8099).
> - **2026-12-08 (R-077): GPU0 now ALSO serves `minimax-h3-image-serve` (:8101)** — MiniMax-H3-Image
>   bf16 (DiT 33.1B + Qwen3-VL-32B TE) via vLLM-Omni `--omni` with layerwise DLO offload: ~8 GiB VRAM,
>   ~197 GiB host RAM (pinned), **16 s per 1024² image**; co-located with bge-m3 per user directive
>   (bge-m3 unaffected). GPU map: GPU0 = bge-m3 (:8100) + h3-image (:8101); GPU1 = qwen4-fp8 (:8099).
> - **2026-12-06 (R-076): GPU0 reassigned — `inkling2-mini-serve` (:8098) STOPPED per user and
>   replaced by `bge-m3-serve` (:8100)** — BAAI/bge-m3 embedding serve (`/v1/embeddings`, dense
>   vectors only), proven end-to-end, 1.06 GiB resident. Inkling restore = `bash
>   recipe/serve-inkling2-mini.sh --serve`. **GPU1 stays `qwen4-fp8-serve` (:8099, ~66 GB).**
>   Current GPU map: GPU0 = bge-m3 (:8100) + ~71 GB free; GPU1 = qwen4-fp8 (~7 GB free).
> - **2026-12-03 (live-verified reconciliation snapshot): full 1.0 TiB RAM is back** — RMA
>   replacement DIMMs + a new board are installed; all 4 NUMA nodes populated at ~254–258 GiB
>   (~222 GiB available at probe; `free -h` / `numactl -H` to re-verify). Driver 595.99.02 matched
>   (`/proc/driver/nvidia/version` = `modinfo nvidia`); `iommu=pt` on the cmdline, peer access
>   live since R-050. **No pensive serve running** — GPUs held by non-pensive containers
>   (`inkling-vllm` :8000, `inkling-llamacpp` :8001, ~64 GB each); exclusivity gates will refuse a
>   start until they stop. Current one-command server: **Recipe B** (`serve-qwen38-27b-fp8.sh`,
>   port 8096 — R-057/R-058 2026-11-15: 22.6–24 tok/s eager, MTP ~2.8×, native 262k ctx).
> - **2026-11-14: Recipe A (Qwen3.8-Flash-Next-NVFP4) re-proven with the P2P guard retired —
>   72–74 tok/s, serving now on port 8090** (R-055/R-056; the Sept 39–55 band was measured on the
>   pre-repair box — new board, all 8 DIMMs, driver 595, P2P large-msg 3.7× are candidates for the
>   delta; decode small-msg latency flat, so P2P alone doesn't explain it). The NVFP4 launcher was
>   modernized to the FP8 sibling's standard: `NCCL_P2P_DISABLE` knob (default 0) + `iommu=pt`
>   preflight + dummy stage + exclusivity/presence/capture gates. `--max-parallel-loading-workers`
>   confirmed a silent no-op on this image too (KNOWLEDGE §2). Power cap 300 W (250 needs root).
> - **2026-10-23: P2P BLOCKER FIXED — `iommu=pt` (R-049/R-050).** A same-day BIOS settings change
>   alone did nothing (boot 08:26: integrity gate still FAILED, identical silent-zeros signature).
>   Adding `iommu=pt` to the kernel cmdline + reboot 09:13: peer writes CORRECT both directions
>   (first time recorded here), NCCL selects `P2P/CUMEM` (legacy `P2P/IPC` also works), busbw@256M
>   **19.7–19.8 GB/s ≈ 3.7–3.8×** the SHM host-bounce path — but **small-message latency is flat
>   (~48 µs @8K)**, so decode benefit is unproven until a serve A/B. `NCCL_P2P_DISABLE=1` is now
>   obsolete as a correctness guard — launchers still carry it; retire via `--dummy` → `--serve`
>   A/B. `--disable-custom-all-reduce` stays (separate sm_120 issue). klog confirms
>   `Default domain type: Passthrough (set via kernel command line)`. Which BIOS settings changed:
>   unrecorded. Evidence: `/var/tmp/nccl-bench/20261023-092011/` + the canonical re-run. Follow-ups
>   same morning: Stage-1 dummy + Stage-2 serve A/B PASSED with P2P on (R-051/R-052) — **decode
>   unchanged** (22.7–30.1 vs the 20.6–25.2 band → FP8 decode is kernel-bound, not comm-bound);
>   TTFT ref ~1.7 s @ 4.4k tok. `CUSTOM_ALL_REDUCE=1` still fails on sm_120 (R-053 — NOT the IOMMU
>   fault); NCCL LL128/LL probes moved nothing (R-054). Launcher now defaults `NCCL_P2P_DISABLE=0`
>   with an `iommu=pt` preflight.
> - **2026-10-18: DeepSeek-V4.1-Flash-NVFP4 — the dummy-OOM mystery is solved: the DUMMY loader
>   accumulates ~700 GB of staged weights (measured live, R-045/R-046); the real-weights loader
>   has no such path. Stage 2 REAL serve launched 22:55 local (port 8095), sampler
>   `/var/tmp/v41-s2-memsample.log`. Host fine; this morning's two reboots benign (`0x00200800`
>   ACPI power transition / `0xCF9` software — not the fabric). Power caps at 300 W default
>   (250 W needs root). GLM-5.3 on hold per user.**
> - **2026-10-16: host has NO IPv4 — cabled port is the IPv6-only one (root cause of "can't ping 8.8.8.8").**
>   `ping 8.8.8.8` → "Network is unreachable": no IPv4 address, no IPv4 default route in any table.
>   The LAN cable is in `enp66s0f0np0` (port 3 of the USW-Flex-2.5G-8, 192.168.1.x / Comcast
>   2600:1700::/32 LAN), which the netplan config gives **IPv6-only** (DHCPv6 + SLAAC
>   `2600:1700:38d0:5b00::30`; the running networkd has *never* acquired a DHCPv4 lease on it —
>   only the dracut boot-time network did). The other 10G port `enp66s0f1np1` is the one with the
>   DHCPv4 config (it held 192.168.1.249) but its link went **down 17:19** (cable moved/lost) and
>   IPv4 disappeared with it. **IPv6 works end-to-end** (DNS via `2600:1700:38d0:5b00::1`,
>   `curl -6 https://google.com` → 200) and Tailscale is up (100.72.1.84, direct over IPv6).
>   **Fix (user/root, no passwordless sudo here):** add `dhcp4: true` to the f0np0 stanza in
>   `/etc/netplan/00-installer-config.yaml` (0600 — unreadable as `praneet`) + `sudo netplan apply`;
>   or move the cable to port 1; or a tailnet exit node as stopgap. Restoring IPv4 also revives
>   the docker-bridge DNS (embedded 8.8.8.8) noted 10-12.
> - **2026-10-12: egress map (measured) + container DNS broken.** Box is on a Tailscale tailnet
>   (resolver 100.100.100.100). Reachable: `huggingface.co` (API/small files), `hub.docker.com`,
>   `pypi.org`, `www.reddit.com`. **Blocked (000): `cas-server.xethub.hf.co` + `cas-bridge.xethub.hf.co`
>   (Xet — where HF's LFS bytes live for 2026-era repos) + `cdn-lfs.huggingface.co` (legacy LFS) +
>   `github.com`** (blocks HF weight downloads and `git push`). Consequence: new-repo downloads stall
>   after the small files (R-042, DeepSeek-V4.1-Flash 0/48 shards); retry loop armed. **Docker bridge
>   DNS is broken post-reinstall** (embedded DNS → 8.8.8.8, unreachable; host stub 127.0.0.53 is not
>   forwardable): any egress-needing container must run `--network host`; permanent fix =
>   `/etc/docker/daemon.json` `{"dns":["100.100.100.100"]}` + daemon restart (user/root — bounces
>   containers).
> - **2026-10-12: DeepSeek-V4.1-Flash intake started (R-042).** 510 GB, MIT, 763B params (552B +
>   196B Engram), 1M ctx. vLLM **v0.31.0-cu129** (official, pulled) registers
>   `DeepseekV41ForCausalLM` + `DSparkV41DraftModel` natively. Download blocked on egress above;
>   launcher/recipe ready (`recipe/serve-deepseek-v41-flash.sh`, port 8094). Live re-verify also:
>   RAM = **751 GiB total / 738 GiB available, single node 0, 112 CPUs** (`free`/`numactl`) — ~145 GiB
>   below the 7×128 nameplate; DIMM detection unverified (root `dmidecode -t memory` open).
> - **PCIe load-measured 2026-10-11 (R-041 window): both GPUs hold Gen4 x16 under live load** —
>   the idle-Gen1 reading was downclocking, not a cap; the old-board Gen3 question is superseded on
>   the new board. P2P integrity re-baseline (A4.4/A7, `nccl-comm-bench.sh`) remains open.
> - **2026-10-10 02:20: serving `qwen38-fp8-seqs2-serve` (Recipe C + `MAX_NUM_SEQS 2`, port 8092)** —
>   A4.0 Step 1 proven (R-041): seqs=2 admits 2 concurrent full-ctx requests but aggregate
>   throughput is flat (capacity-only; P-J corrected). Single-stream workloads: restart with the
>   proven `serve-qwen38-flash-next-fp8.sh`. Host also survived an accidental reset at 01:09
>   (reset-pin 0x00010800, clean 2 h journal + klog, no memory-fault evidence — R-041).
> - **2026-10-09: driver is now 595.99.02 (was 595.91.07).** An unattended apt upgrade at 06:43 moved
>   the nvidia userspace + dkms while the loaded kernel module stayed 595.91.07 → host `nvidia-smi`
>   dead and `nvidia-persistenced` (static unit, no auto-start) down → every new `--gpus` container
>   failed at OCI create (RUN-LOG R-039). Fixed by user reboot 23:13: driver 595.99.02 matched
>   (module + userspace), persistenced up, GPUs idle, power caps back at 300 W default. **Open: pin
>   nvidia packages / scope unattended-upgrades (user decision — this is the third driver-mismatch
>   episode, after R-011 and the 10-05 reinstall).**
> - **Reboot 2026-10-06 00:51, fans now on the RAM (user).** CE counter reset at boot; first CE on
>   this boot hit the *same* (csrow1,channel3)/rank11 location as last night — see R-035. Long-term
>   CE monitor: `/var/tmp/cecc/ce-mon.csv` (30 s cadence, ranks + loadavg + CPU Tctl + GPU power).
> - **Hardware changed:** new motherboard; RAM now **~898 GiB on a SINGLE NUMA node** (was NPS4 /
>   ~751 GiB / 4 nodes). Both GPUs report `numa_node=-1` (no PCIe NUMA affinity on the new board).
>   **DIMM population confirmed 2026-10-05/06: 7 of 8 slots × 128 GiB dual-rank** (user + EDAC boot
>   log: 8 UMCs, UMC2 empty). All DIMMs pass extended memtest86+ [user-reported], yet the CPU's UMC
>   reports sustained corrected-ECC (CECC) DRAM errors concentrated on a few (csrow,channel)
>   locations — facts + decode in RUN-LOG R-035; root cause OPEN (thermal test running).
> - **Driver: see top bullet (595.99.02 as of 2026-10-09; was 595.91.07).** All 580.x references below
>   are stale.
> - **Storage:** `/trunk` ZFS re-mounted (2.3 T, 87 % used) with all model weights intact.
>   `/buffer` (NVMe) is **gone**. Three `zfs_member` disks (16.4 T × 2, 931 G) are present but their
>   pools are not imported (needs root `zpool import`) — see PROJECT-TODOS B5.
> - **Docker:** reinstalled; `praneet` added to the `docker` group 2026-10-05.
> - **Images rebuilt 2026-10-05 (R-032/R-033):** `vllm/vllm-openai:qwen38-flash-next-patched`
>   (public base + re-based PLE patch, builder: `recipe/build-qwen38-image.sh`) and
>   `powertrip-capture:local` (driver mounts now version-agnostic).
> - **Known deltas to re-baseline:** PCIe link gen/width on the new board unmeasured (idle reading
>   showed Gen1 x16 — idle downclock, needs a load test); A4.6's Gen3-cap question is open again;
>   power caps reset to 300 W defaults (apply `sudo nvidia-smi -pl 250` before heavy loads).
> - **2026-10-06 re-verify + P2P finding (R-037):** PCIe reads **Gen4 x16 at idle** (cap Gen5) — *since
>   confirmed under load 2026-10-11: Gen4 x16 holds during live generation, idle Gen1 was downclock* —
>   still load-unmeasured. **Both GPUs on one NUMA node, `topo -m` distance NODE, `nvidia-smi
>   topo -p2p r/w/wr` = OK** — first time P2P is even nominally available here; NOT yet trusted
>   (old board showed driver-OK + silent zeros, KNOWLEDGE §1). Acceptance test prepared:
>   `recipe/nccl-comm-bench.sh` (integrity gate first). IOMMU on, domain **Translated**, no
>   `iommu=` flag — `iommu=pt` is the fallback proposal if measured P2P bw is weak. CECC still
>   active this boot (~1760 CE day-window, 0 UE, one channel concentrated; ce-mon not re-armed —
>   restart `/var/tmp/cecc` monitor). GLM NVFP4 + KT docker images were lost in the reinstall;
>   rebuild path fully prepared (PROJECT-TODOS A7).
>
Date: 2026-09-10; RAM/NUMA and driver state re-verified against live hardware **2026-09-15**, and
**again 2026-12-03** (RAM: full 1.0 TiB, 8 DIMMs, all 4 nodes ~254–258 GiB — RMA replacements and
the new board are in). Re-verify with `numactl -H` / `free -h` before
relying on any figure in §3 — the RAM config has changed three times already.
Scope: machine hardware/inference-capability assessment that informs what models can run locally on
this build. The system's actual, live spec snapshot lives in `power-debug-collect.sh` output; this file
is the curated reference for planning.

> **Hardware status (2026-09-10): root cause found, 2 bad DIMMs physically removed, 6 of 8 reinstalled.**
> The isolation testing (see `power-trip-diagnosis.md`, `power-trip-instances.md`) identified **two**
> faulty sticks, not one: the original channel-G/MM4 suspect (was throwing memtest86+ errors) **and** a
> second stick found to have physically damaged PCB pads (chipped/missing small components) — silently
> bad, wouldn't have shown up as a clean memtest failure. Both were pulled for RMA; the other 6
> known-good sticks went back in. **All 4 NUMA nodes had memory again** (uneven population — see §3),
> so the memory-less-GPU-local-node NCCL workaround (§2) no longer triggered on either GPU, though the
> auto-detecting scripts still carry it harmlessly for whenever DIMMs move again. Live RAM was
> ~751 GiB (6×128 GB) through the interim. **UPDATE 2026-12-03: both RMA replacements are in and the
> board was replaced — full 1 TiB / 8-DIMM config live again, all 4 nodes ~254–258 GiB.**
>
> **RESOLVED 2026-09-15 — NVIDIA driver/library version mismatch (found 2026-09-10).** Both sides now
> read **580.178.04** (`/proc/driver/nvidia/version` and `modinfo nvidia`), so GPU containers launch
> normally again. Kept here because the failure mode is worth recognising instantly:
> an apt upgrade (`nvidia-driver-580-open` 580.173.02 → 580.178.04, `Start-Date: 2026-09-10 09:59:20`,
> 19 min after that morning's post-DIMM-work reboot at 09:40:58) updated the userspace libraries while
> the **kernel module in memory stayed at the old 580.173.02** — nothing reloaded it. That broke
> `nvidia-smi` host-wide (`Failed to initialize NVML: Driver/library version mismatch`) and every GPU
> container (`nvidia-container-cli: initialization error: nvml error: driver/library version mismatch`,
> container stuck in `Created`, exit code 128) — **not specific to any one recipe**, though it reads
> like a model problem. Fixes, needing root: reboot (cleanest — loads the matching module),
> `rmmod`+`modprobe` with no GPU processes active, or pin the package back to the loaded version.
> **Always check this pair first when a container dies at init:**
> ```bash
> cat /proc/driver/nvidia/version        # loaded kernel module
> modinfo nvidia | grep '^version:'      # installed package  -> MUST MATCH
> ```
>
> **Access model (2026-09-16): serve ports are used by remote clients on the Tailscale tailnet, not
> only localhost.** `pensive` = `100.70.5.43` (`pensive.tail48d18a.ts.net`); own clients hit the 809x
> engine ports over the tailnet. Until 2026-09-16 every engine published its port on **all host
> interfaces with no auth** (LAN included) — this is now an explicit choice, not an accident: the four
> `recipe/serve-*.sh` launchers gained `BIND_HOST` (host-side publish restriction — set
> `BIND_HOST=100.70.5.43` for tailscale0-only) and `API_KEY` (vLLM `--api-key` / Bearer). Both default
> to legacy behavior, so nothing changed for currently-running servers. Verify live with:
> `docker inspect <name> --format '{{json .NetworkSettings.Ports}}'`.

---

## 1. GPU (primary LLM compute)

| Property | GPU 0 | GPU 1 |
|---|---|---|
| Model | NVIDIA RTX PRO 5000 72GB Blackwell | NVIDIA RTX PRO 5000 72GB Blackwell |
| VRAM total | 73,415 MiB (72 GB) | 73,415 MiB (72 GB) |
| Compute capability | 12.0 (Blackwell) | 12.0 (Blackwell) |
| Driver | 580.178.04, module and package matched (re-verified 2026-09-15; the 2026-09-10 mismatch is resolved — see banner) | same |
| CUDA supported | 13.0 | 13.0 |
| Peak power cap | 300 W (tuned down to ~250 W for stability) | 300 W (tuned down to ~250 W for stability) |

**Key numbers**
- **Total combined VRAM: ~146.8 GB** (2 × 72 GB, plus the ~1.4 GB stub per card not exposed in the 72 GB query).
- Blackwell (`sm_120`) → full support for **FP8 and NVFP4 (NVIDIA 4-bit float)** native formats. These are
  the formats vLLM/NVIDIA optimized for Blackwell and give the best performance/VRAM tradeoff here.
  Also supports FP16/BF16/FP8/INT8.
- **GPU power caps are lowered to ~250 W** (`nvidia-smi -pl 250`) as a defensive measure to reduce
  peak draw/heat; note this is *not* the root-cause fix for the memory fault (see the diagnosis docs),
  it's a secondary margin.

## 2. CPU

| Property | Value |
|---|---|
| Model | AMD EPYC 7663 56-Core |
| Cores / threads | 56 cores / 112 threads |
| Sockets | 1 |
| Base/max clock | ~1.5 / 3.54 GHz |
| NUMA nodes | 4 (0-3) — **NPS4 mode** (each node has its own ~256 GB) |

CPU matters mainly for: prompt prefill on CPU-only paths, system/tokenizer overhead; the GPUs dominate.
vLLM CPU offload (`--cpu-offload-gb`) can extend VRAM for very large models as a fallback.

> **NUMA / topology note:** the two GPUs are wired to **different root complexes / NUMA nodes**
> (GPU0 on node 3, GPU1 on node 0), with **no NVLink**. This means no GPU↔GPU P2P → NCCL must run
> with `NCCL_P2P_DISABLE=1` (or `NCCL_P2P_LEVEL`). NPS1 would collapse the socket to 1 NUMA node but
> **does not fix P2P** and would interleave the failing channel G into all traffic. See
> `why-databric-syncflood-not-interceptable.md` and the topology discussion in the research docs.
>
> **Live status (2026-09-10):** both GPU-local NUMA nodes have memory again (GPU0→node 3: 254 GiB,
> GPU1→node 0: 129 GiB — originally confirmed via `/sys/bus/pci/devices/<addr>/numa_node` while
> `nvidia-smi` was broken by the driver mismatch; still current as of 2026-09-15). The memory-less-node NCCL
> segfault (`ncclCuMemHostEnable`→`cuMemCreate` crashing at `ncclCommInitRank` when a GPU's local node
> has 0 MB) hit during the 4-DIMM isolation-testing low point and doesn't apply right now. The launcher
> scripts (`recipe/serve-qwen38-flash-next-nvfp4.sh`, `-fp8.sh`, `serve-glm-53-flash.sh`) all auto-detect
> this per-launch and only force `NCCL_CUMEM_HOST_ENABLE=0` when actually needed, so no flag/doc update
> is required as DIMMs move again — this note documents the mechanism, not a currently-active workaround.
>
> **Reusable check-topology command** (works without `nvidia-smi`, useful right now since it's broken):
> ```bash
> numactl -H   # per-node size/NUMA population
> for f in /sys/bus/pci/devices/*/; do
>   grep -q 0x10de "${f}vendor" 2>/dev/null && echo "$f -> numa_node=$(cat "${f}numa_node")"
> done
> ```
> (`0x10de` = NVIDIA's PCI vendor ID; each GPU shows up as 2 devices — the GPU function and its audio
> function — both report the same NUMA node.)

## 3. Memory (host RAM)

**Re-verify live before relying on any number here** (`numactl -H` for per-node size/NUMA-node
population, `free -h` for total/available) — the config has changed three times: 8 → 4 → 6 → 8
DIMMs. **UPDATE 2026-12-03: full config restored** — both RMA replacement DIMMs are in and the
board was replaced; all 8 slots populated, all 4 NUMA nodes at ~254–258 GiB.

| Property | Nameplate (original, 8 DIMMs) | 2026-09-08 isolation-testing low point | **Live 2026-12-03 (full config restored)** |
|---|---|---|---|
| Total | 1.0 TiB (8 × 128 GB Micron DDR4-3200 8-rank RDIMM) | ~499 GiB (4 DIMMs) | **1.0 TiB (8 DIMMs — RMA replacements + new board installed)** |
| NUMA nodes with memory | 4 (0–3) | 2 (nodes 0, 1) | **4 (0–3) — all populated, ~even** |
| Per-node size | ~256 GiB each | nodes 0/1 ~250 GiB, nodes 2/3 = 0 | **node0 257.5 GiB, node1 258.0 GiB, node2 258.0 GiB, node3 253.9 GiB** |
| Available | ~925 GiB | ~490 GiB | **~222 GiB at the 2026-12-03 probe (heavy page cache in use; see live `free -h`)** |

Plenty of RAM either way — not the capacity constraint for the model sizes this box targets; can
RAM-offload or use huge KV caches. **Root cause of the recurring fault is now identified as two bad
DIMMs**, not one: the original channel-G/MM4 suspect (memtest86+ errors) and a second stick found to
have physically damaged PCB pads (chipped/missing small components) — a silent failure mode memtest
wouldn't have caught on its own. Both went out for RMA and are back; the board was replaced too
(2026-12-03 probe: full 8-DIMM config live, ~even per-node population). See the hardware-status
banner at the top of this file and `power-trip-diagnosis.md` for the full story.

## 4. Storage

| Mount | Type | Size | Used | Avail |
|---|---|---|---|---|
| `/trunk/ai` | ZFS | 17 T | 14 T (82%) | 3.1 T |
| `/buffer` | LVM (NVMe 990 EVO) | 1 T | 250 G | 706 G |
| `/` (root, NVMe 980 Pro LVM) | ext4 | 512 G | 172 G | 310 G |
| `/trunk` (ZFS root) | ZFS | 3.1 T | ~0 | 3.1 T |

**Constraint to watch:** `/trunk/ai` is ~82% full with ~3.1 TB free. Very large model dumps (e.g.
multi-TB) will not fit. The NVMe-backed paths `/buffer` and root have more room but are much smaller.
Models are staged there (`data-root: /buffer/docker` also hosts container images). Note `/tmp` is
volatile across reboot; use `/buffer/powertrip/` or `/var/tmp` for persistent capture/logs.

## 5. Inference provider software available

| Tool | Status |
|---|---|
| vLLM (patched) | `vllm/vllm-openai:qwen38-flash-next-patched` — required for Qwen3.8-Flash-Next (issue #54765 fix) |
| vLLM images | `vllm/vllm-openai:latest`, `:qwen38`, `:minimax-m3`, `:v0.23.0` |
| llama.cpp images | `llamacpp:main`, `llamacpp-minimax:latest/uns` |
| CUDA base/devel | `nvidia/cuda:13.0.0-base/devel-ubuntu24.04` |
| NVIDIA Container Toolkit | 1.20.0 (nvidia runtime configured in `/etc/docker/daemon.json`) |
| Native `vllm` | not installed on host (only via Docker) |
| Ollama | not present |
| SGLang | `lmsysorg/sglang:dev-glm52-nvfp4` (dev; GLM-5.2 experiments) |

## 6. VRAM budget analysis

Rule of thumb for vLLM/llama.cpp (weights ≈ params × bytes/param; add ~1.25–1.3× for KV cache +
activations + CUDA context):

| Weight precision | Bytes/param | Usable model size on ONE 72 GB card | On 2×72 GB (tensor- / pipeline-parallel) |
|---|---|---|---|
| BF16/FP16 | 2 | ~25–28 B | ~55–60 B |
| FP8 | 1 | ~50–62 B | ~110–125 B |
| NVFP4 / Q4 | 0.5 | ~100–140 B | ~220–290 B |
| Q8/Q8_K_M | 1 | ~50-60 B | ~110-120 B |

Practical usable **combined VRAM ≈ 128–135 GB** after context/activation/CUDA overhead, assuming a
single serving process.

**Context vs. concurrency:** KV scales linearly. The box holds ~24 GiB of KV with PLE offloaded
(`gpu-memory-utilization 0.90`), so native 262k context requires low concurrency
(`--max-num-seqs 2`); higher concurrency only fits ~32k context. See `recipe/MODEL-CATALOG.md`.

## 7. Candidates / fit — see `recipe/MODEL-CATALOG.md`

The full per-model (size + fit verdict) table lives in `recipe/MODEL-CATALOG.md` (Recipe A & B with the
two actually-running models; all ~46 models present on `/trunk/ai`). The summary here: **28-70 B dense
at FP8/NVFP4 (one GPU), ~70 B-class / large MoE across both GPUs** is the sweet spot.
