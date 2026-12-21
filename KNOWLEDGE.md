# KNOWLEDGE — decision-shaping facts

**Read this before designing a recipe.** It is the accumulated set of facts that change a decision:
what this hardware can and can't do, what each runtime image actually supports, what a whole *model
family* implies before you've run it once, and the patterns general enough to apply to a model
nobody here has touched.

It exists to cut iterations. Every entry is here because not knowing it cost someone a run.

> **Last validated: 2026-10-01** (KT tutorial provenance check: the `1teenarp/ktransformers` fork's
> GLM-5.3-Flash tutorial is content-identical to kvcache-ai main — cite upstream; plus the
> layerwise-prefill/`kt-num-gpu-experts` interaction noted in §2. Prior: **2026-09-30** (live CPU ISA
> probe: EPYC 7663 is **AVX2-only — no AVX-512, no AMX**; KTransformers runtime entry added to §2).
> Prior: **2026-09-24** (live P2P/topology probe: GPU root
> complexes, IOMMU groups, AMD-Vi mode — see the two 2026-09-24 §1 entries; then a **direct P2P
> data-integrity probe** the same day, which corrected them — peer access is advertised and silently
> discards data, and the PCIe root ports are Gen3-capped. Raw traces: `evidence/p2p-probe-2026-09-24/`).
> Full re-check **2026-09-16**:
> §1 topology, NUMA mapping, compute capability, `iommu`, power-cap state; §2 every image's vLLM /
> FlashInfer version and `Glm5Next` registration, plus the sm_120 selector branch and the
> `ENGINE_READY_TIMEOUT_S` default; §3 the GLM-5.3 attention geometry on both checkpoints.
> **Not re-measured** (would need benchmark runs, unchanged hardware assumed): the H2D bandwidth and
> storage read rates in §1, and the Qwen-family throughput numbers in §3.
> Image contents and host state drift. When an entry disagrees with what you observe, **trust the
> observation and correct the entry** (AGENTS.md §9.2), then move this date.

### What belongs here

A fact earns a place if it is **durable** (outlives the attempt that produced it), **decision-shaping**
(it changes a flag, a strategy, or whether you attempt something at all), and **not free to look up**
(you can't get it from `config.json` in ten seconds).

**What does not belong:** per-attempt narrative (that's [`RUN-LOG.md`](RUN-LOG.md)), current machine
state (that's [`SYSTEM-SPEC.md`](SYSTEM-SPEC.md)), a specific model's staged plan (that's its recipe),
or anything plainly readable from the model config.

### Confidence tags

`[measured]` observed directly here, with numbers · `[observed]` seen once, mechanism understood ·
`[upstream]` from vendor docs or source, not verified here · `[inferred]` reasoned, untested — say so.

---

## 1. This system

**Blackwell `sm_120` gives NVFP4 *and* FP8 natively; NVFP4 is the fast path.** `[measured]`
Same architecture at NVFP4 vs FP8 measured 39–55 vs 20–24 tok/s. CUDA graphs bought ~4× on NVFP4 but
only ~1.4× on FP8.
**Use:** default to a vendor NVFP4 build when one exists; reach for FP8 only when precision is the
requirement.

**sm_120 loses two all-reduce paths.** `[measured]` `SymmMemCommunicator: Device capability 12.0 not
supported` (harmless, expected) and the CUSTOM all-reduce raises a CUDA error.
**Use:** always pass `--disable-custom-all-reduce`; vLLM lands on PYNCCL.

**The two GPUs have no NVLink and sit on different root complexes / NUMA nodes** (GPU0→node 3,
GPU1→node 0; `SYS` in `topo -m`). `[measured]` Default NCCL P2P/CUMEM channels complete
`init_process_group` and then hang forever in `all_reduce` — on **both** vLLM and SGLang.
**Use:** `NCCL_P2P_DISABLE=1` on every multi-GPU launch, no exceptions.

**Every TP collective therefore bounces through host RAM, putting a ~20–25 ms/token floor under
TP2.** `[measured]` One decode round is ~104 blocking all-reduces. The signature is GPUs at 99 %
"utilization" drawing ~100 W of 300 W with ~9 % memory throughput — that is **NCCL spin-wait, not
work**, and it persists with no request in flight.
Measured on the fallback path (`NCCL_P2P_DISABLE=1`, 2-rank all-reduce): **6.74 GB/s** busbw at
1 MB, **7.98** at 8 MB, **8.06** at 64 MB, **8.00** at 256 MB `[measured 2026-09-24]` — flat from
8 MB up, i.e. the floor is the link, not the message size. `[corrected 2026-10-10, R-041]` "Flat
with message size" does **not** mean "flat with batch": each all-reduce's payload grows with the
tokens in the batch, so the per-token cost of the floor is invariant under batching — c=2 decode
runs at the same aggregate as c=1 (see P-J, corrected).
**The spin also has a CPU-side signature, and aggregate CPU usage hides it.** `[measured 2026-09-25,
R-021]` During steady serving at 24.3 tok/s the host read **96.84 % idle** across 112 logical cores —
while **exactly 2 cores sat pegged at 100 %**, and both were the TP workers' *main* threads
(`VLLM::Worker_TP0/1`, TID==PID). That is `TP`-many fully-pegged cores, one per worker, each blocked
on a collective rather than computing. torch was already at 56 threads / 112 interop with **no
`OMP_NUM_THREADS` set**, so there was no CPU parallelism left to add.
**Use:** when a TP run looks slow, `mpstat -P ALL` before concluding "CPU is fine" — 97 % idle and
"two cores at 100 %" are the same measurement, and only the second one tells you the workers are
spin-waiting. Never answer "can we give it more CPU?" from the aggregate figure: on a comm-bound run
the answer is no, and the per-core view is what proves it.
**Use:** for a model that fits on one card, TP1 can beat TP2. Before blaming a kernel for slow
decode, check power draw and memory throughput; low-and-low means you're comm-bound.

**Host→GPU is ~8.6 GB/s pageable, ~10.2 GB/s pinned.** `[measured]`
**Use:** this is the divisor in every offload estimate (§4, bandwidth law).

**Both GPU root ports are capped at PCIe Gen3 — on Gen5 cards and a Gen4-capable CPU.**
`[measured 2026-09-24]` `00:01.1` and `c0:03.1` each advertise `max_link_speed` **8.0 GT/s** while
the GPUs advertise 32.0 GT/s; `nvidia-smi` reports `pcie.link.gen.max=3`. EPYC Milan does Gen4, so
this is a platform/BIOS setting rather than silicon. Resizable BAR is fully enabled (BAR1 = **64 GB**
on both cards), so the large-BAR prerequisite is already satisfied and is not what limits anything.
**Use:** this throttles the host-bounced collective path *and* H2D offload — the two things every
TP2 decode round depends on — so it is worth a BIOS trip on its own merits, independently of whether
P2P is ever revived. It is also the cheaper of the two, since it pays off even if P2P stays dead.
→ `PROJECT-TODOS.md` A4.6
**⚠️ CORRECTION 2026-12-16 (R-102, current board): the Gen3 cap is GONE — links negotiate
Gen4 x16 under load.** Both GPUs (now `0000:01:00.0` / `0000:45:00.0`) show `max_link_speed`
32.0 GT/s and `current_link_speed` **16.0 GT/s × 16** while the weight load was streaming (idle
shows 2.5 GT/s — power-down, not the negotiated rate; always read under load). The 2026-09-24
measurement was the OLD board (replaced 2026-12-03, RMA). Effective UVA decode streaming measures
~13.7–14.5 GiB/s (R-101 A/B, three placements agreeing) ≈ **45 % of the Gen4-x16 link** — the
~10.2 GB/s pinned-H2D figure above predates both the board swap and `iommu=pt`; treat it as stale
until re-measured. **Use:** the ~2× link headroom is what makes NUMA locality of the offloaded
pages a live question (see the ghost-pages entry at the end of §1), not a solved bandwidth wall.

**`iommu=pt` is NOT set on this host** — AMD-Vi runs in `Translated` mode (kern.log
`Default domain type: Translated`; no `iommu=` flag in `/proc/cmdline`). `[measured 2026-09-24]`
Originally the leading suspect for the P2P hangs; the 2026-09-24 probe (next entry) demoted it to a
secondary factor — the topology, not the IOMMU, is why P2P is dead.
**Use:** still worth proposing as a host change (it removes IOMMU traversal overhead from the
host-bounced collectives every TP2 round uses), but set expectations: an optimisation, **not** a P2P
revival. Don't apply mid-investigation; if tried, re-test with `nccl-tests` afterwards.
**⚠️ CORRECTION 2026-09-24 (data-integrity probe):** the demotion above was reasoning from
topology, not a test — `iommu=pt` was **never actually tried** here. `Translated` mode remains a live
candidate for the dropped peer writes documented two entries down, so treat it as **untested lever
(a)**, not as ruled out.

**GPU↔GPU P2P is structurally absent on this box — not just IOMMU-blocked.** `[measured 2026-09-24]`
Probes: `nvidia-smi topo -m` → GPU0 (BDF 0000:01, root complex 0000:00, NUMA node 3) ↔ GPU1 (BDF
0000:c5, root complex 0000:c0, NUMA node 0) = **SYS**; each GPU hangs off its own PCIe host bridge,
each in a separate IOMMU group (4 AMD-Vi IVHDs); no NVLink, no PCIe switch, no shared root. Any
cross-GPU DMA must traverse the EPYC data fabric (NPS4, cross-node) **via DRAM** — there is no direct
path for P2P to use even in `iommu=pt` mode.
**Use:** don't plan any recipe on P2P coming back or NCCL P2P channels being viable; the comm floor
stays. Realistic levers remain "TP1 if the model fits one card, else accept the floor and buy back
speed with spec decode / concurrency" (or a host change that adds a real interconnect, which none
exists on this board).

  **⚠️ CORRECTION 2026-09-24 (direct P2P data-integrity probe): the conclusion holds, the stated
  mechanism was never measured — and the real one is worse.** "No direct path exists" was inferred
  from topology. What is now measured is that **the P2P path is advertised, accepted, and silently
  discards the data.** `cudaDeviceCanAccessPeer(0,1)` returns **True** both directions and
  `nvidia-smi topo -p2p r/w/p` reports **OK**; every peer write then lands nowhere, **with no error
  returned at any layer**: `cudaMemcpyPeer` (copy engine) → 1048576/1048576 mismatches, all zeros;
  SM-initiated peer store → all zeros; SM peer `atomicAdd` → counter 0, expected 16384
  (`topo -p2p a` = NS); torch cross-device `.copy_()` → all zeros both directions. Same-GPU copies,
  H2D/D2H on both cards and host-staged cross-GPU all return CORRECT in the same harness, so the
  probe is sound. NCCL hangs on **all four** peer transports (`P2P/CUMEM`, `P2P/IPC` via
  `NCCL_CUMEM_ENABLE=0`, `NCCL_PROTO=Simple`, `NCCL_PROTO=LL`) because the flag it spins on is one
  of those discarded writes.
  **Use:** treat `NCCL_P2P_DISABLE=1` as a **correctness** guard, not a throughput tunable — never
  "try removing it to see if it's faster." NCCL is the lucky case: it hangs loudly. Anything that
  trusts `canAccessPeer` and writes peer memory directly gets **zeros and no error**. vLLM's
  `gpu_p2p_access_check` does a real data transfer and correctly returns False both ways, which is
  why `--disable-custom-all-reduce` has held — that guard is load-bearing, not belt-and-braces.
  **⚠️ UPDATE 2026-10-23 (R-049/R-050): the guard's justification is GONE — `iommu=pt` fixed the
  peer path; the 2026-09-24 gate now PASSES and NCCL selects `P2P/CUMEM` (✅ RESOLVED note in the
  R-038 entry below). Retire the guard from launchers via the staged ladder.
  `--disable-custom-all-reduce` is a SEPARATE sm_120 issue and still holds (confirmed R-053).**
  → `evidence/p2p-probe-2026-09-24/`

**`iommu=pt` is a HARD REQUIREMENT for GPU peer access on this box.** `[measured 2026-10-23,
R-049/R-050]` Boot A (BIOS settings changed, cmdline **without** `iommu=pt`): the 2026-09-24 gate
FAILED with the identical silent-zeros signature. Boot B (same machine, ONLY `iommu=pt` added):
gate PASSED, NCCL `P2P/CUMEM`, 19.7–19.8 GB/s busbw@256M. Before/after proof: R-049 (zeros — the
08:39 run under `/var/tmp/nccl-bench/`) vs R-050 (`/var/tmp/nccl-bench/20261023-092011/` + the
canonical `nccl-comm-bench.sh on` re-run). The flag lives in the GRUB config, so a new kernel
install, an `update-grub`, or a hand-edited cmdline can **silently** remove it and bring the
silent zeros back — driver-level OK gives no warning (P4).
**Use:** treat `grep -o 'iommu=pt' /proc/cmdline` as a serving preflight whenever peer access
matters (launchers refuse `NCCL_P2P_DISABLE=0` without it); if it's missing, re-run the integrity
gate (`evidence/p2p-probe-2026-09-24/scripts/verify.py`) before trusting peer access — and expect
it to fail. Trade-off, accepted for a dedicated inference box: default-domain passthrough removes
IOMMU DMA isolation for host devices.
  **⚠️ SCOPE CHANGE 2026-10-06 (new motherboard): this entry describes the OLD board and must be
  re-measured before its `Use:` line is trusted again.** Every input it cited — cross-NUMA GPU
  placement, SYS topology distance, Gen3-capped root ports — is gone: the new board reports both
  GPUs on one NUMA node, distance **NODE**, and `topo -p2p r/w/wr` OK. That does **not** re-enable
  P2P either: this entry's own core finding was that driver-level OK coexisted with silent zeros,
  so only a re-run of the integrity probe (`evidence/p2p-probe-2026-09-24/scripts/verify.py`,
  automated as the Stage-A gate of `recipe/nccl-comm-bench.sh`) can retire or reinstate the guard.
  Until that runs, recipe defaults stay at `NCCL_P2P_DISABLE=1`.
  **RE-MEASURED 2026-10-06 (R-038): still broken on the new board.** `verify.py` on the new board:
  0→1 and 1→0 both 1,048,576/1,048,576 mismatches (all zeros), `can_device_access_peer=True`,
  controls CORRECT — identical signature. The board swap did not change the peer-DMA outcome even
  though it changed NUMA placement and made the driver report P2P OK. The guard stands. Top
  untried lever, now doubly motivated: `iommu=pt` (AMD-Vi is in Translated mode on both boards).
  Host-bounce baseline on the new board: NCCL 2.30.7 all 4 channels `SHM/direct`, 6.7–8.6 GB/s
  busbw (1→256 MB), CORRECT — evidence `/var/tmp/nccl-bench/`.
  **✅ RESOLVED 2026-10-23 (R-049/R-050): `iommu=pt` FIXED it.** The user added `iommu=pt` to the
  kernel cmdline (+ a BIOS settings change, which alone did nothing — R-049's gate FAILED on the
  08:26 boot with the identical silent-zeros signature). On the 09:13 boot (klog: `Default domain
  type: Passthrough (set via kernel command line)`), the 2026-09-24 gate PASSED for the first time
  (0 mismatches both directions, expected payloads), NCCL selects `P2P/CUMEM` (legacy `P2P/IPC`
  also works), busbw@256M **19.7–19.8 GB/s ≈ 3.7–3.8×** the SHM host-bounce path.
  Small-message latency (~48 µs @8K) is FLAT vs SHM — a bandwidth-only win; decode benefit is
  unproven until a serve A/B. **Use:** `NCCL_P2P_DISABLE=1` is no longer a correctness guard —
  retire it from launchers via the staged ladder (`--dummy` P2P-on, then `--serve` A/B);
  `--disable-custom-all-reduce` is a SEPARATE sm_120 issue and stays — **confirmed by experiment
  (R-053): the custom-AR `invalid argument` reproduces identically with `iommu=pt`**, so it is an
  arch/kernel-feature incompatibility, not the peer-DMA fault. Evidence:
  `/var/tmp/nccl-bench/20261023-092011/` + the canonical re-run.

**"P2P is structurally impossible here" is not established — two levers are untried.** `[inferred
2026-09-24]` **→ RESOLVED 2026-10-23 (R-050): lever (a) `iommu=pt` TRIED and it WORKS — peer writes
correct both directions, NCCL selects `P2P/CUMEM`, 19.7–19.8 GB/s busbw@256M (3.7–3.8× SHM). Lever
(b) is moot — the board swap superseded it. See the ✅ RESOLVED note in the R-038 entry above.**
The probe proved peer access was unusable *then*; it does not reach a root cause, and
reading the ACS / AtomicOp control bits needs root (a non-root process gets only the first 64 bytes
of PCI config space). Untested, in cost order: **(a) `iommu=pt`** — AMD-Vi is in `Translated` mode,
and if ACS `RequestRedirect`/`UpstreamForwarding` is set on the root ports, peer TLPs are forced up
to a root complex holding no valid peer mapping and are dropped, which is exactly the observed
signature; one reboot settles it. **(b) Putting both GPUs under one root complex**, which would
remove the fabric crossing entirely — but see the caveat below before costing this one.
**⚠️ Correction 2026-09-25:** root ports are **not** free slots. All five of `0000:c0`'s are populated
by onboard devices (`c1`/`c2` = I226-V NICs, `c3`/`c4` = NVMe, `c5` = GPU1), and `0000:00` exposes
only `00:01.1` (GPU0). Whether *any* two x16 slots on the H12D-8D share a root complex is a
board-layout question that the manual answers for free — settle that before planning a card move.
**Use:** in a plan, cite "confirmed broken, one lever untried and one unverified," not "no
interconnect exists, physics." If either is tried, re-run `evidence/p2p-probe-2026-09-24/` and gate
on **payload**, not bandwidth.
→ `PROJECT-TODOS.md` A4.4 (lever a) · A4.5 (lever b)

**A P2P bandwidth number can look perfect while moving zero bytes.** `[measured 2026-09-24]`
Dropped peer writes still consume wire time, so torch cross-device `.copy_()` benchmarked at
**13.89 GB/s** — a clean, plausible Gen3 x16 figure, ~2× the 7.06 GB/s host-staged path, exactly the
shape of a healthy result — while delivering all zeros. Timing alone endorsed a dead path, and that
number is what made P2P look partly alive here for as long as it did.
**Use:** never qualify an interconnect on throughput. Every transport probe asserts on a known
payload first; a bandwidth figure carrying no correctness assertion is not evidence of transport.

**`nvidia-smi -pl` needs interactive sudo, so the 250 W power cap usually does NOT apply in agent
sessions.** `[measured]` The launcher warns and continues — correctly, since the cap is a defensive
margin, not the stabiliser.
**Use:** don't treat the warning as a blocker; don't claim the gate passed either.

**A driver upgrade can leave the old kernel module loaded**, breaking `nvidia-smi` and every GPU
container host-wide with an error that reads as model-specific. `[measured]` 2026-09-10.
**Use:** `cat /proc/driver/nvidia/version` vs `modinfo nvidia | grep ^version:` is the first check
when a container dies at init.

**Storage tiers differ by ~20×**: `/trunk/ai` ZFS ~175 MB/s, `/buffer` NVMe ~3–5 GB/s. `[measured]`
**Use:** ZFS-direct is the *safer* first load on a fabric-fragile box (slow, flat, predictable);
NVMe staging is a cold-start optimization only — it does not reduce the engine's tensor-RAM need.

**Usable VRAM is ~128–135 GB** across both cards for a single process, after KV, activations and
CUDA context. `[measured]`

**Serve ports are consumed remotely over Tailscale, not just localhost.** `[observed 2026-09-16]`
Own clients on the tailnet (`pensive` = 100.70.5.43) hit the 809x ports; treat the tailnet as a LAN,
not as authz — any tailnet node can reach an engine as if plugged in. All four launchers now expose
`BIND_HOST` (restricts the host-side `-p` publish address; engine must still bind 0.0.0.0 *inside*
the container for docker-proxy NAT) and `API_KEY` (vLLM `--api-key`, Bearer). Both default to the
legacy behavior (all-ifaces, no auth), so auth is opt-in per launch.
**Use:** before exposing a new engine, decide bind+auth explicitly; remember `--api-key` does NOT
cover `/health` and `/metrics`, and a stale dev image (e.g. the sglang build carrying the
multimodal-RCE CVE-2026-3059) is a different risk once anything beyond localhost can reach it.

**`docker save` silently produces a corrupt tar for images whose compressed layer blobs the daemon
can't re-read** (seen on `lmsysorg/sglang:dev-glm52-nvfp4`: exit 0, 31 KB file; same blob error
Trivy hits in daemon mode). `[observed 2026-09-16]` Running containers and `docker export` are
unaffected. **Use:** to audit such an image, `docker export` + `trivy rootfs`; to move it, re-pull
from the registry instead of `docker save`.

**~60 % of the "Shmem" on a UVA-offloaded serve is driver-held GHOST PAGES — invisible in every
process's RSS, and the resolution of the long "unattributed Shmem" mystery.** `[measured
2026-12-16, R-102; accounting mechanism [inferred], numbers [measured]]` DeepSeek-V4.1-Flash
cap-90 + experts-only run: host Shmem 608 GiB, but all living container processes sum to ~247 GiB
RSS; the container's cgroup `memory.numa_stat` charges the full 608 GiB as **shmem** spread
**N0=185.5 / N2=237.4 / N3=182.5 GiB** (N1≈0). Mechanism: `UVAOffloader._maybe_offload_to_cpu`
does `cpu_data = p.data.to("cpu").pin_memory()` then `p.data = get_accelerator_view_from_cpu_tensor(cpu_data)` —
the pinned CPU tensor is a **local variable, freed immediately** after the device view is created.
The pages survive only because the nvidia driver holds the registration (GPU DMA needs no CPU-side
mapping), so they stay charged to the cgroup and to host Shmem while appearing in no `numa_maps`.
This is R-093's "319 GiB unattributed" (same order, same mechanism) and R-045's "~243 GiB pinned
unattributed" ancestor. Two consequences: **(1) accounting** — audit host RAM on offloaded runs
with the cgroup `memory.numa_stat`, never process RSS; expect ~600 GiB plateau ≈ ~250 live + ~360
ghost. **(2) NUMA placement is only partly controlled** — **corrected 2026-12-17 (source + live
logs): vLLM nightly DOES have per-worker NUMA binding and it is active on the running server**
(`vllm/utils/numa_utils.py` auto mode): EngineCore `--cpunodebind=2,3 --preferred-many=2,3`,
Worker_TP0 `--cpunodebind=3 --preferred=3`, Worker_TP1 `--cpunodebind=2 --preferred=2`; worker
`numa_maps` shows `prefer:3`/`prefer:2`. The earlier "pages land wherever the faulting thread
chose, not per vLLM affinity" line was wrong. Still, soft `--preferred` spills when the local
node is low on free/cache and the 608 GiB footprint exceeds nodes 2+3 (~500 GiB): live cgroup
shmem is **N0=224.8 / N1=6.8 / N2=227.1 / N3=194.3 GB**, mapped worker pages TP0 = 191 GB local
N3 + 70 GB N0 + 5 GB N1; TP1 = 99 GB local N2 + 46 GB N0 + 2.7 GB N1 (rest ghost/invisible). The
old N0≈TP1-footprint inference is therefore weakened — N0 holds a mix. A container-level
`--cpuset-mems 2,3` fix is NOT safe (608 GiB > ~500 GiB on nodes 2+3). The R-103 TODO candidate
"entrypoint `set_mempolicy(MPOL_PREFERRED,{2,3})`" was doubly wrong: `MPOL_PREFERRED` with a
2-node mask uses only the first node (multi-node is `MPOL_PREFERRED_MANY` / `numactl
--preferred-many=2,3`, and `get_mempolicy` needs seccomp=unconfined), and a non-default entry
mempolicy makes vLLM skip auto binding (losing per-worker CPU bind). Next testable candidate =
per-worker `--preferred-many=<GPU nodes>` while preserving `--cpunodebind`; plan in
`recipe/DEEPSEEK-V41-THROUGHPUT-CAMPAIGN.md` (E1).
**Use:** (a) when ITL looks bandwidth-limited, check the per-node shmem split before blaming the
model — a hot-path charge on a GPU-less node is a free A/B candidate; (b) treat the ghost pages as
live data, not reclaimable garbage — they hold the weights the GPU streams; (c) upstream-worthy
(placement + accounting), draft noted in `evidence/upstream-issue-drafts-v41-sm120.md`.

---

## 2. Runtimes and images

**vLLM-Omni image tags do not indicate model support** `[measured 2026-12-08]` — the two local
`vllm/vllm-omni` tags are inverted relative to their names: `:qwen-image21` is vLLM **0.29.0** and
carries Qwen-Image **1.0** code only (`vllm_omni/diffusion/models/qwen_image/`; zero QwenImage21
references anywhere in vllm or vllm_omni), while `:minimax-h3-image` is vLLM **0.33.0** and
registers `QwenImage21Pipeline` in `diffusion/registry.py` + `model_extras/registry.py` +
`diffusion/model_metadata.py` (multimodal inputs). Evidence: in-image greps of both tags +
negative `--check` test (R-080).
**Use:** before serving any omni/diffusion model, grep the pipeline class in the image's registry
(`grep -q "<PipelineClass>" <vllm_omni>/diffusion/registry.py`) and put that assertion in the
launcher's `--check` — never choose an image by tag name.

**Which local images register `Glm5Next*`** `[measured 2026-09-16]` — re-verify after any pull;
this table went stale within a day the first time.

| Image | vLLM / FlashInfer | `Glm5Next` | Notes |
|---|---|---|---|
| `:glm53-flash` | `0.1.dev20051+g487ecf187` / 0.6.17 | **yes** | **Vendor fork.** Carries the SM90 GLM-5-Next NoPE selector logic that is **absent from the public tree**. |
| `:nightly` | `0.29.1rc1.dev187+gaf1c01499` / 0.6.18.post1 | **yes** | Public. Registers the arch but **cannot serve it on sm_120** — see below. |
| `:latest` | 0.27.1 | no | |
| `:v0.23.0` | 0.23.0 | no | |

**Registering an architecture is not the same as being able to run it.** `[measured]` The public
nightly registers `Glm5Next` and still fails identically to the vendor fork on sm_120 (R-015): its
`device_capability.major == 12` branch is byte-identical (`TRITON_MLA`,
`FLASHINFER_MLA_SPARSE_SM120`), its SM120 backend still raises without `fp8_ds_mla`, and its compiled
kernel still carries the `pe_dim == 64` assert (line moved 866→937). Decisively, **`prefer_fi_sm90`
and the `GLM-5-Next` comment do not exist in the public nightly at all** (grep count 0) — that
handling is vendor-fork code.
**Use:** `--check` passing proves registration only. "Pull a newer public vLLM" is **retired** as a
fix path for GLM-5.3 on sm_120; a fix must come from the vendor fork or another runtime.

**`vllm/vllm-openai:glm53-flash-cu129` is NOT a newer fix — same 2026-09-09 code, CUDA-12.9 base.**
`[measured 2026-09-16, Docker Hub API]` All `glm53*` tags were pushed 2026-09-09 13:31–13:32Z in one
batch; the multi-arch `:glm53-flash` R-014 ran is the same code. The `pe_dim==64` assert lives in
vLLM's own `cache_kernels.cu` and the SM90-only NoPE selector is Python — a CUDA-base rebuild changes
neither (the assert also reproduced on a completely different `:nightly` build).
**Use:** don't pull cu129/cu130 variants expecting a fix.

**`vllm/vllm-openai:latest` is v0.33.0 and the pooling CLI changed: `--task` is GONE, `--convert` is the switch.**
`[measured 2026-12-06]` `EngineArgs` has no `task` field; pooling selection is
`--convert {auto,none,embed,classify}` + `--pooler-config`. Two more 0.33 traps hit at first pass:
`vllm serve --help` **cannot build its parser in a CPU-only container** (device inference during
parser construction — help-text greps are not a valid CPU-only check; introspect the EngineArgs
dataclass instead), and `ModelRegistry.is_pooling_model()` now takes a `model_config`, not an arch
string. Encoder-only pooling models (XLM-R/BERT-family) allocate **no KV cache pool at all** in this
build — no KV log lines, no max_num_seqs KV constraint. **Use:** for any embed/pooling serve on this
image, use `--convert`; verify arch support via registry introspection; don't do KV math for encoders.

**SGLang's real DSA-backend flags are `--dsa-prefill-backend` / `--dsa-decode-backend`** with
`choices = ['flashmla_sparse','flashmla_kv','flashmla_auto','fa3','tilelang','aiter','trtllm']`
(`[measured 2026-09-16]` in `lmsysorg/sglang:dev-glm52-nvfp4`; `--dsa-attention-backend` /
`--dsa-moe-backend` do not exist). A `tilelang` DSA path is real and JIT-compiles rather than
requiring prebuilt Hopper kernels — the SGLang hope for NoPE on sm_120 survives — but this image
lacks `Glm5Next` and its NVFP4 MoE loader already failed on GLM-5.2 (R-000b). Existence ≠ sm_120
support ≠ speed; needs a staged test on a free GPU pair.

**The sm_120 NoPE block is solvable without patching vLLM: `Libertai/glm53-flash-vllm-gb10` (Apache-2.0)
ships the fix as a pip-installable `vllm.general_plugins` package.** `[upstream 2026-09-16, repo read]`
Two env-gated entry points (`VLLM_GLM53_CUDA_SPARSE_MLA=1` overrides the `FLASHINFER_MLA_SPARSE_SM120`
enum slot with a hand-written NoPE CUDA kernel, head_size 512 native so the `pe_dim==64` path is never
reached; `VLLM_GLM53_MOE_INPUT_SCALE` for fault 2, below). No vLLM file is edited; the `.so` is built
**inside** the target container (`GLM53_ARCHS=120a`); its `backend.py` explicitly targets the same
`glm53-flash` vendor-fork image we run and feature-detects upstream drift. Kernel is fixed to **32
heads/rank = TP2 on 64 heads** — exactly pensive's config. Measured by them: sm_120 on 4x RTX PRO 6000
TP4 (README claims; `backend.py` enforces 32/rank — verify at port), graphs per README `UNIFORM_BATCH`
(per code `NEVER` — verify), **bf16 KV only per code** (fp8 claim in README unconfirmed).
**Use:** P12-clean path = build a derived image `FROM vllm/vllm-openai:glm53-flash` +
`pip install` their `kernel/`; do not run their image.

**Fault 2 (ModelOpt NVFP4 `w13_input_scale` uninitialised → MoE outputs ×0 → "locklock" garbage)
does NOT fire on `nvidia/GLM-5.3-Flash-NVFP4`.** `[measured 2026-09-16/17]` — 36,297 `input_scale`
tensors present (full 42×288×3 coverage), sampled values nonzero (7.5e-4 … 3.7e-2), and the
`:glm53-flash` base image's `routed_experts.py` contains the ModelOpt-NVFP4 branch that maps the
per-expert `*_proj.input_scale` checkpoint tensors into `w13/w2_input_scale` (init sentinel there
is 1.0, and 1.0 is itself bad per their correction — but ours are loaded). It is a checkpoint
property, not a GPU property; theirs had `"input_activations": null` + zero `input_scale` tensors.
**Use:** leave `VLLM_GLM53_MOE_INPUT_SCALE` unset for the nvidia checkpoint; but since the fault is
silent-garbage, the first serve must include a correctness probe (arithmetic/factual prompts), not
just liveness. → also a standing check for any future third-party NVFP4 quant.

**Build-time facts for kernel-in-image ports on `vllm/vllm-openai` (torch 2.13.0+cu130, nvcc 13.0,
ninja present, no git)** `[measured 2026-09-17]` — (a) `pip install` of a CUDAExtension whose name
is `pkg._C` imports the parent package at metadata time (`find_spec` semantics); if that `__init__`
has a GPU-probing JIT fallback, the build dies unless the source tree is gone or cwd isn't it.
(b) An installed AOT `_C*.so` **loads fine with no driver present** — CPU-only `--check` stages can
assert its presence and even `torch.ops` registration; only real kernel launches need the GPU.
**Use:** in Dockerfiles, `pip install`, delete the source tree, then verify from `cd /`.

**Never `rm -rf` a bind-mount path from inside a container to "clean up"** — it deletes the HOST
directory's contents and fails only at the mount point itself (`Device or resource busy` is not
protection). Cost: the vendor clone's `kernel/` tree, recovered with `git checkout --`.
**Use:** unmount-aware cleanup only; inside probes should treat mounted data as read-only by habit.

**`VLLM_ENGINE_READY_TIMEOUT_S` defaults to 600 s** `[measured 2026-09-16, nightly]` — too tight for
a large cold load from ZFS (190 GiB at ~175 MB/s is well past it).
**Use:** raise it for any big first load; the GLM NVFP4 launcher exposes it as
`ENGINE_READY_TIMEOUT_S`. A load killed at exactly ~10 min with no kernel error is this, not the model.

**`--max-parallel-loading-workers` is silently ignored** — `WARNING [parallel.py:9xx] ... is currently
not supported and will be ignored`. Seen on **two** images now: `:glm53-flash` (measured 2026-09-16)
and `:qwen38-flash-next-patched`, vLLM 0.1.dev20073 (re-measured 2026-11-14, R-055/R-056). `[measured]`
**Use:** serialized loading is one of the standing burst-reduction gates; on these images it is **not
in effect**. Rely on `spawn` and the slow load path instead, and don't report the gate as armed.

**`vllm/vllm-openai:qwen38-flash-next-patched`** carries the FP8-PLE-selector patch (vLLM #54765) and
serves **both** the NVFP4 and FP8 Qwen3.8-Flash-Next checkpoints — their PLE tables share the
single-global-`weight_scale` layout the patch targets. `[measured]`
**Use:** no new patch needed for a sibling checkpoint in this family; verify the layout in
`index.json` first.

**vLLM's PLE CPU-offload has an explicit guard against `PP>1`.** `[measured]`
**Use:** pipeline parallelism is a hard dead end for any model requiring PLE offload. Not tunable.
(And even without the guard it wouldn't pay at batch-1 decode — see P-I.)

**`--kv-offloading-size` is cross-request prefix reuse, not live-context extension**, and it is
incompatible with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (pydantic ValidationError).
`[measured]`
**Use:** to buy context headroom, offload **weights** (`--cpu-offload-gb`).

**SGLang `lmsysorg/sglang:dev-glm52-nvfp4` loads GLM-5.2-NVFP4 weights to host RAM (656 GiB
observed) then fails in `fused_moe_triton._load_w13` on an expert-shape mismatch.** `[measured]`
**Use:** SGLang is a real fallback when vLLM lacks a backend, but its NVFP4 fused-MoE loader is not
a safe assumption for frontier checkpoints.

**KTransformers / kt-kernel is the CPU-experts alternative to vLLM's `--cpu-offload-gb` for MoE
decode.** `[upstream 2026-09-30, kvcache-ai/KTransformers v0.7.0.post4 docs]`
Architecture: routed MoE experts **live in host RAM and execute on the CPU** (AMX / AVX512 / AVX2 /
AMD-BLIS kernels); attention, dense, shared experts, embeds run on GPU via the `sglang-kt` fork
(kvcache-ai's SGLang — *not* vanilla `sglang`; the `ktransformers[sglang]` extra pins the fork).
Install is one command: `pip install "ktransformers[sglang]"` (Py≥3.11; prebuilt wheels carry a
static CUDA runtime and auto-select the CPU variant at import — `kt_kernel.__cpu_variant__`).
GLM-5.3-Flash has native support since 2026-08-26: reads the **official FP8 checkpoint directly,
no conversion**, claims SM89+SM120 GPUs, wants ≥350 GB system RAM, launches via
`sglang.launch_server --kt-method FP8 --kt-cpuinfer <phys-cores> --kt-weight-path <model>`.
**Why it matters on pensive:** the vLLM offload path streams expert weights to the GPU every token
(~8.5 GB/token → ~10 GB/s H2D ceiling → 2.4–2.5 tok/s measured, R-020). KT keeps experts on the CPU,
so the bottleneck becomes host-DRAM bandwidth + CPU GEMM (P10 estimate here: 3–12 tok/s), and a
TP1 single-GPU launch eliminates the TP2 comm floor entirely (no ~104 all-reduces/round).
**Status on pensive (R-024→R-027, 2026-10-01):** (a) the AVX2-only risk did not materialize — the
FP8 CPU-expert path is live **and forward-verified**: `AVX2_FP8_MOE_TP 0..3` pools (one per NUMA
node) for all 42 sparse layers, coherent correct output at decode. The tutorial's "AVX-512" line was
conservative. (b) sm_120 **forward-verified** — startup selects `GPU profile=blackwell_fp8`,
`NSA dispatcher=trtllm … on SM86/SM89/SM120`, graph capture 179.8 s; the model-tutorial's SM89+SM120
claim held (the generic kt-kernel CUDA matrix lists only SM 80–90 — trust the model doc, verify at
Stage 1). (c) **With Layerwise Prefill enabled (the default config for GLM-5.3-Flash), the resident
GPU-expert count is normalized to zero** — `--kt-num-gpu-experts N` only pays off when prefill stays
on the GPU path (prompt ≤ `--kt-gpu-prefill-token-threshold`, default 2048); longer prompts take the
layerwise path and drop GPU experts to 0 regardless of the flag. Decide the prefill threshold
*before* planning expert residency. `[upstream 2026-10-01, tutorial §4]` (d) **Image toolchain —
the real cost of this path (R-024/R-025/R-026):** sglang-kt JIT-compiles **at graph capture, after
the full 305 GB weight load** — a triton C-helper (needs `cc` + `Python.h`) *and* an sgl_kernel CUDA
kernel (needs `nvcc`; compiles for `arch=compute_120a`). Each missing tool was a separate ~30-min
failed load, one JIT stage deeper than the last. Build from a `-devel` CUDA base (or add
`build-essential` + `python3-dev` + nvcc) and gate with `which cc && which nvcc` at build time.
`[measured]`
(e) **`libnuma1` is also a runtime dependency — but lazy, not at startup (R-030/R-031).** The
layerwise-prefill CPU-expert path (first prompt > `--kt-gpu-prefill-token-threshold`, default 2048)
calls `ctypes.CDLL("libnuma.so.1")` for NUMA-aware shared-memory buffers. Without it the server
dies on the first long prompt with the *misleading*
`RuntimeError: KT shared-memory NUMA setup failed on at least one TP rank` — the real
`OSError: libnuma.so.1` sits a few frames up the traceback. Short-prompt decode never touches the
path (R-030 ran ~5 h clean before a user's long prompt crashed it). The launcher's `--check` now
carries the 5-s in-image gate: `python3 -c "import ctypes; ctypes.CDLL('libnuma.so.1')"`.
`[measured]`
Fallbacks if the default path ever breaks: `--kt-method MOE_INT8` + AMD-BLIS source build
(`CPUINFER_ENABLE_BLIS=ON`) + `convert_cpu_weights.py --quant-method moe_int8` (P12-clean, vendor
weights); `--kt-method LLAMAFILE` + GGUF (AVX2, prebuilt wheel — P12-flagged third-party quant, user
OK required).
Provenance note: the `1teenarp/ktransformers` fork's GLM-5.3-Flash tutorial is
content-identical to kvcache-ai main (verified 2026-10-01) — cite kvcache-ai upstream.
**Measured on pensive (R-027, 2026-10-01):** steady-state **5.81 tok/s** (bs=1, ctx 8192,
GPU0/TP1, FP8-AVX2 experts, CUDA-graph bs=1; correctness probes pass) — **2.4× the vLLM NVFP4
baseline (2.4–2.5, R-020)**, low end of the 3–12 P10 band: decode is CPU-DRAM/AVX2-GEMM bound
(GPU0 50 GiB / ~92 W, lightly used; RAM peak ~448 GiB). Live log caveat: FP8 KV scale defaults to
1.0 ("may lead to less accurate results") — probes passed, watch downstream quality.
**Use:** the single-GPU FP8 config is the default GLM-5.3-Flash path here (P12-clean: vendor
weights, our own image from official wheels). Stage-3 levers in order: concurrency
(`--max-running-requests`), short-prompt GPU-expert residency (lever (c)), context.
→ `recipe/GLM-53-FLASH-KT-RECIPE.md`

**llama.cpp `ghcr.io/ggml-org/llama.cpp:server-cuda` — the GGUF serving image, proven 2026-12-04
(R-060/R-061, build 12888 / commit 713fee7fb).** `[measured]` Facts that cost time to learn:

- **Consolidated binary:** there is **no `/app/llama-cli`**. One multi-call binary at `/app/llama`
  (`serve|cli|fit-params|bench|quantize|...` subcommands) plus the classic `/app/llama-server`
  entrypoint. The official vendor `docker run` snippets in model cards still say `build/bin/llama-server`.
- **`llama fit-params` is the Stage-0 equivalent of vLLM's `--check`** — CPU-only, no GPU/driver
  needed: proves the arch is registered in the build AND prints a fitted CLI (e.g. `-ngl 99`) in
  one command. Run it before every GGUF serve. Needs `--gpus all` to fit against real devices;
  without it it plans CPU-only.
- **Load-detail logging is terse** (default verbosity logs little between "loading" and "model
  loaded" — no n_gpu_layers/KV lines like classic builds). Verify residency via `nvidia-smi`, not logs.
- Chat responses carry a **`timings` block** (prompt/predicted tok/s, ms/token) — use it as the
  server's own counter for benchmarks instead of wall clock.
- MoE GGUFs load from **shard 1 of N only** (`-m ...00001-of-00006.gguf`); it pulls the rest.
- Serving a 30B/2.4B-active MoE (`sarvam-30b` Q4_K_M): **40 s cold load, zero non-default flags,
  318.8 tok/s @ bs=1** on one RTX PRO 5000. First llama.cpp serve proven on pensive.

**Use:** for any GGUF model or any model that fits one card, this image is the fastest path to
proven on this box. Stage ladder: `fit-params` (CPU) → `--serve` → `--wait`; no dummy stage exists
and none is needed at 40 s loads.

**`--cpu-offload-gb` fills its budget in DECLARATION ORDER — on MoE that puts the hottest dense
weights on the host first. `--cpu-offload-params experts` is the workaround, and it is worth ~2×.**
`[measured 2026-12-16, R-100/R-101, vllm 0.34.1rc1.dev353]` In `model_executor/offloader/uva.py`,
`make_layers` feeds whole decoder layers 0→N and `_maybe_offload_to_cpu` walks
`named_parameters()` (attention registers before `ffn`) until the cap is full — **no sparse-expert
prioritization exists anywhere in the tree**. Upstream knows: issue #54593 (open) + fix PR #54610
(**closed unmerged 2026-10-20**; their B70/Qwen3.8-Flash-Next measurement: 2.74→7.11 tok/s from
placement semantics alone). The explicit filter uses dot-delimited segment matching:
`experts` matches `ffn.experts.*` but NOT `ffn.shared_experts.*` (underscore ≠ dot boundary).
Measured on DeepSeek-V4.1-Flash-1214 TP2 @ cap-90, one flag, everything else identical:
**ITL 196.7 → 103.7 ms single-stream (1.90×)**; GPU slice 51.34→50.56 GiB/rank, offload line
90.33→90.7 — same cap, same budget, **composition** changed: all dense/attention GPU-resident,
host holds experts only. The byte arithmetic closes: per-token host reads fall from ~3.5–4.5 GiB
early-layer dense + experts to ~1.4 GiB experts-only.
**Use:** on ANY offloaded MoE, A/B `--cpu-offload-params experts` before (or alongside) walking
the cap ladder — placement semantics are a variable independent of cap value (→ P-O). Read the
load-time lines ("Total CPU offloaded parameters", "Model loading took X GiB") to see what moved.

**vLLM's prefetch offloader (`--offload-group-size/--offload-prefetch-step`, #29941/#51710
lineage) is layer-granular bulk DMA per forward — a prefill/fit mechanism, NOT expert prefetch
for decode.** `[source-verified 2026-12-16, dev353]` `model_executor/offloader/prefetch.py`: a
static GPU buffer pool (`prefetch_step` slots, round-robin per layer) + whole-tensor H2D copies of
every whitelisted param of every offloaded layer, event-joined into CUDA graphs. On wide MoE that
re-streams ALL experts per token per offloaded layer (~3.8 GB/rank/layer for V4.1-Flash) vs the
selective UVA path's ~60 MB (6-active) — a decode disaster; their own benchmarks are 8k-token
prefills with 1 output token. No router-aware expert prefetch exists upstream; the real direction
is #66368 (EPLB-slot residency, learned placement, +5% decode on their box, 7 unmerged PRs) +
#57794 (the no-lookahead argument for why per-token swap-on-demand cannot work).
**Use:** never reach for `--offload-*` to fix stall-bound decode; for decode the levers are
residency (cap ladder, P-N), placement (`--cpu-offload-params`, above), and batching (P-J/R-090).

---

## 3. Model families

### Qwen Flash-Next — `Qwen4ExpForConditionalGeneration`
*(nvidia/Qwen3.8-Flash-Next-NVFP4 124 GB · Qwen/Qwen3.8-Flash-Next-FP8 173 GB · BF16 336 GB)*

48 layers · 512 experts / 10 per token · native **262,144** ctx · a **51B-param n-gram/PLE table** ·
MTP head. `[measured]`

- **The PLE table must live in host RAM** (`VLLM_PLE_CPU_OFFLOAD=1`) — ~52 GB that would otherwise
  eat the VRAM budget. It brings three requirements with it: the patched image +
  `VLLM_QWEN38_PLE_FP8_SCALE=1`, `--cap-add SYS_PTRACE` with unconfined seccomp/apparmor (the
  `pidfd_getfd` handshake), and **no pipeline parallelism**.
- **MTP speculative decoding pays even on a comm-bound box** — ~65–70 % per-token acceptance, ~2.5–3×
  end to end. `num_speculative_tokens=4` is the **tested ceiling**; 5 crashes with
  `QSA ring capacity 12 must divide the attention block size 1616`. That block size is computed
  dynamically from page-size alignment, so there is **no formula** — retest when anything changes.
- KV at full 262k: `--max-num-seqs 1` is the throughput-optimal setting; **seqs=2 validated 2026-10-10
  (R-041)** — arena 580,063 tok = 2.21×, 2 concurrent full-ctx requests admitted with 0 preemptions,
  but c=2 aggregate throughput is flat (25.1 → 25.8 tok/s) and per-request halves (host-bounce
  all-reduce payload ∝ batch; P-J corrected) → **seqs=2 is a capacity lever, not a speed lever**. A
  small weight offload (8 GB/worker) frees the headroom.
- **KV cache must stay bf16** `[measured 2026-10-09, R-039]` — the QSA attention class rejects any
  `--kv-cache-dtype` other than auto/bfloat16 and any `kv_cache_scheme`
  (`NotImplementedError: QSA requires a BF16 main KV cache`, `qsa.py:187` in vLLM 0.1.dev20073). The
  build has fp8/int4/nvfp4/turboquant KV paths; this model refuses them. QSA is selected by
  `indexer_n_heads` in config.json — no opt-out. **Use:** don't promise KV dtypes for this arch;
  concurrency at full ctx is bounded by the bf16 arena (580,063 tok ≈ 2.21× 262k → seqs=2 ceiling),
  or trade context / grow the arena via `--cpu-offload-gb`.

### Qwen3.8-27B dense — `Qwen3_5ForConditionalGeneration`
*(Qwen/Qwen3.8-27B-FP8 29 GiB · unsloth NVFP4 22 GiB · Qwen BF16 52 GiB — same arch string, different
quant. First served here 2026-11-15, R-057/R-058, image `vllm/vllm-openai:qwen38`.)*

27B **dense hybrid-attention**: 64 layers, 48 linear-attention + 16 full-attention
(`full_attention_interval: 4`), GQA 4 KV heads × head_dim 256, native 262,144 ctx, vision tower,
**in-checkpoint MTP head** (`mtp.safetensors`, `Qwen3_5MTP`).

- **Block-scaled FP8 (`weight_block_size` 128×128) loads unaided on sm_120 — pass NO
  `--quantization` flag.** vLLM auto-disables DeepGEMM for `model_type=qwen3_5_text` on Blackwell
  and falls back to CUTLASS. `[measured here + vendor-verified on 2×5090]` Passing
  `--quantization modelopt` (as the old catalog note suggested) is wrong for this checkpoint and is
  how you'd break it. **Use:** serve these checkpoints with the quant config auto-detected.
- **KV is cheap — the hybrid family rule confirmed by measurement.** 16 full-attn layers only:
  32.62 GiB pool = **479,960 tokens** beside 29.3 GiB weights on one 72 GB card = **1.83×
  concurrency at full 262k ctx**. Do not size with the dense formula. `[measured]`
- **The in-checkpoint MTP head works and pays: ~2.8× decode** (889 gen / 316 rounds = 2.81
  tok/round at `num_speculative_tokens=3`; 573/316 accepted ≈ 60 %/position in eager mode; vendor
  measured 0.771 with graphs on 5090). Drafter resolved automatically, emb+lm_head shared with
  target. `[measured]` **Use:** leave MTP on; the draft head ships in the checkpoint — no draft
  model to download.
- Backend selected on sm_120: **FLASH_ATTN v2** out of {FLASH_ATTN, FLASHINFER, TRITON_ATTN,
  FLEX_ATTENTION}; FlashInfer used for top-p/top-k sampling. `[measured]`
- 262k-native ctx + MTP fit one 72 GB card at 0.90 util with room to spare — **TP1, no offload, no
  PLE** — unlike the Flash-Next MoE sibling. Eager decode measured **22.6–24.0 tok/s** at bs=1;
  CUDA graphs are the untested next lever (~4× elsewhere on this box). `[measured]`

### GLM-5.3-Flash — `Glm5NextForConditionalGeneration`

*(zai-org FP8 305 GB · nvidia NVFP4 190.5 GiB — natively multimodal)*

320B total / 18B active · 45 layers (3 dense + 42 sparse) · 288 routed experts / 8 per token + 1
shared · hybrid attention: **34 KDA linear-attention + 11 NoPE sparse-MLA (DSA)** · MTP 1 layer ·
native **1,048,576** ctx · parsers `--tool-call-parser glm47 --reasoning-parser glm45`. `[measured]`

- **The family is NoPE MLA, and both checkpoints are byte-identical on attention geometry:**
  `qk_rope_head_dim: 0`, `qk_nope_head_dim: 256`, `v_head_dim: 256`, `kv_lora_rank: 512`,
  `mla_use_nope: true`, `head_dim: 0`. Verified on **both** the FP8 and NVFP4 configs. `[measured]`
- **⛔ This family is NOT servable on sm_120 on any vLLM available to us.**
  `[measured]` for `--kv-cache-dtype fp8`: reproduced at KV init **twice, on two different images** —
  R-014 (`:glm53-flash`) and R-015 (public `:nightly` 0.29.1rc1.dev187) — identical assert, kernel
  line moved 866→937 but the check stands.
  `[upstream]` for the stronger claim that **no** flag combination works: `auto` has never actually
  been run. It is predicted to fail *earlier* (at backend construction, not in the kernel) because
  the SM120 backend raises without `fp8_ds_mla` and is the only candidate left. One `--dummy` with
  `KV_CACHE_DTYPE=auto` would close this — expect a backend-selection error, **not** a `pe_dim`
  assert. If it instead produces a `pe_dim` assert, this entry is wrong and needs rewriting.
  On sm_120 the MLA selector offers exactly two candidates (`TRITON_MLA`,
  `FLASHINFER_MLA_SPARSE_SM120`); Triton is filtered out for a sparse/indexer model, leaving one.
  That backend **requires** `fp8_ds_mla` (`raise NotImplementedError` otherwise), and its kernel
  **hardcodes `pe_dim == 64`** — the DeepSeek rope shape. So `fp8` dies in the kernel and `auto` dies
  at backend construction. Decisively: **in the vendor fork `:glm53-flash`**, the same selector's
  `else` branch has explicit NoPE handling for this family —
  `prefer_fi_sm90 = qk_rope_head_dim == 0 and hasattr(hf, "index_topk")`, commented *"GLM-5-Next
  shape … prefer FlashInfer's SM90 FA3 path for every KV dtype"* — implemented for **SM90 (Hopper)
  only**. That code **does not exist in the public nightly at all** `[measured 2026-09-16, grep
  count 0]`, so the arch is registered publicly but has no NoPE path on any capability there.
  **Use:** don't burn attempts on flags, and don't pull a newer *public* vLLM — that path is retired
  (R-015). What's left: a newer **vendor-fork** image, SGLang, or Hopper/`sm_100` hardware.
  → RUN-LOG R-014 + its correction, R-015
  **⚠️ CORRECTION 2026-09-24 (R-019/R-020): this claim is now scoped to *stock* vLLM images.** Our
  own derived image `pensive/glm53-flash:nope-sm120-617d0cc` (P12-clean port of the Apache-2.0
  `glm53_sparse_mla` NoPE kernel) **serves the nvidia NVFP4 checkpoint end-to-end on sm_120** —
  real weights, coherent output, ~2.4–2.5 tok/s steady (eager, no MTP, comm-bound; bf16 KV,
  block 256, TP2, 32 GB/wkr offload). The ⛔ still holds for stock images and for the zai-org FP8
  checkpoint on any vLLM we have.
- **KV is cheap, weights are the constraint.** 34 of 45 layers hold fixed-size conv/recurrent state;
  only the 11 DSA layers keep compressed MLA KV. Long context costs little — spend the budget on
  weights, and don't size this family with the dense KV formula.
- Requires **FlashInfer ≥ 0.6.17**; selects `FLASHINFER_MLA_SPARSE_SM120` on Blackwell. `[measured]`
- Expert stream: 42 sparse layers × 8 experts × 3×4096×2048 → **~8.5 GB/token at FP8, ~4.3 GB/token
  at NVFP4**. Against ~10 GB/s H2D that is the whole performance story (§4).
- **Why the official GB200 recipe works and ours can't** `[measured, source-read]` — the published
  vLLM recipe runs this model with `--kv-cache-dtype fp8` on **GB200 = sm_100**, where the selector
  takes the `major == 10` branch and picks `FLASHINFER_MLA_SPARSE` with **plain fp8** KV, never
  `fp8_ds_mla` — so the `pe_dim == 64` assert is never reached. sm_120 is a *different branch* with a
  different, stricter backend. TP4 isn't reproducible here either (2 GPUs).
  **Use:** a vendor recipe "working" is scoped to its compute capability. Read the selector branch for
  *your* capability before assuming a published config transfers. → P-H
- **A working sm_12x NoPE path exists in a community fork** — proof the gap is buildable, not a law
  of the hardware. **Reference only, never a serving path** (AGENTS.md **P12**: official images and
  vendor-published weights only). Read it for method; don't serve from it. → recipe §0
- **Alternate serving path: KTransformers (kt-kernel), CPU-resident experts.** `[upstream 2026-09-30]`
  Native GLM-5.3-Flash support since 2026-08-26: reads the official zai-org FP8 weights directly
  (no conversion), single-GPU config validated upstream (tp1, `--mem-fraction-static 0.65`, chunked
  prefill 2048, decode CUDA graphs `--cuda-graph-bs 1 2 4`, 501025-ctx). Structurally dodges the TP2
  all-reduce floor that capped R-020 at 2.4–2.5 tok/s: experts execute on CPU, GPU does
  attention/dense/shared, TP1 → no TP collectives. **Measured on pensive 2026-10-01 (R-027):
  5.81 tok/s steady (bs=1, ctx 8192) — 2.4× the vLLM baseline, low end of the 3–12 P10 band,
  CPU-DRAM/AVX2-GEMM bound.** Needs ≥350 GB RAM (have 751 GiB). → `recipe/GLM-53-FLASH-KT-RECIPE.md`

### Inkling-2-Mini — `Inkling2LoopForConditionalGeneration`
*(thinkingmachines/Inkling-2-Mini, NVFP4 modelopt, 19.5 GB on disk)*

24-layer "loop" MoE: 128 experts / 8 per tok, core layers 6–18 run **3 passes** · GQA 24q/8kv ×
128 · **hybrid attention: 20 sliding-window-1024 layers + 4 full** · 23-layer ViT (VLM) · 3-layer
MTP draft served as **DSpark** (7 tok, probabilistic) · native ctx 1,048,576 · vocab 201,024.
`[measured 2026-12-04]`

- **The engine's "estimated maximum model length" (from a failed startup) is probe-dependent —
  bracket, don't trust one number.** Available KV shrank 43.53 → 33.78 GiB as max-model-len went
  1M → 768k (warmup/activation scale with ctx); the 1M-probe estimated 783,040, the 640k-probe
  512,000 — and **512,000 was the accurate one** (verified serving, 1.01×). `[measured]` **Use:**
  to find max ctx on a fixed card, probe downward from the failed estimate and stop at the first
  config that starts AND reports concurrency ≥ 1.0×.
- **On-disk ≠ resident:** 19.5 GB → 23.06 GiB (BF16 attention/embed/lm_head + ViT + DSpark draft +
  runtime). Plus activation 4.13 + graphs 1.19 → ~28.4 GiB non-KV on a 71.12 GiB card → ~43.5 GiB
  KV, not the ~53 a naive "72 − 19" suggests. `[measured]`
- **KV is NOT cheap here despite the SWA hybrid** — ~52–66 KB/token effective at long ctx (LBNHC
  layout + padding warnings). Long-prefill **~3,900 tok/s cold** (432,606-tok prompt ≈ 110 s);
  identical prompts ~1 s via prefix caching. `[measured]`
- **Streaming reasoning deltas arrive as `delta.reasoning`** in this nightly (not
  `reasoning_content`) — matters for TTFT instrumentation and stream consumers. `[measured]`
- **Use:** serve via `recipe/serve-inkling2-mini.sh` (pinned image
  `pensive/inkling2-mini:v0.34.1rc1.dev353-g94e09ea83`); ctx 512k default; drop ctx for
  concurrency. → R-064…R-070

### Sarvam-30B — `bailingmoe2`
*(sarvamai/sarvam-30b-gguf Q4_K_M 18 GB; BF16 originals ~60 GB)*

19 layers · 128 experts / **top-6** + 1 shared · `moe_intermediate_size` 1024 · 1 leading dense
block · GQA 64q/4kv heads × 64 dim · native **131,072** ctx · vocab 262,144 · rope_theta 8e6 ·
**2.4B active**. Apache-2.0, Indian-languages focus (22 languages). `[measured 2026-12-04]`

- **A thinking model with a LONG think block** — ~600–900 reasoning tokens even for trivial
  factual questions (vendor benchmarks budget 65k `max_new_tokens`). With `--jinja` the reasoning
  lands in `reasoning_content` and the answer in `content`; a short `max_tokens` probe reads as
  **empty content, not a failure** — same probe gotcha as Qwen3.8-Flash-Next (R-056).
  `[measured]`
- **Thinking cannot be disabled on build 12888** — `chat_template_kwargs:{"enable_thinking":false}`
  and a literal `<|nothink|>` suffix on the user message both left the think block intact (the
  template only *emits* `<|nothink|>`; suppressing it appears to need model-side training or a
  different build). Treat think length as fixed; budget tokens. `[measured]`
- **Serving class result:** 318.8 ± 0.1 tok/s @ bs=1 on one RTX PRO 5000 (Q4_K_M, full 131k ctx,
  zero non-default flags, 40 s load) — fastest per-active-param serve in the catalog. No TP, no
  offload, no collectives. `[measured]` → `recipe/SARVAM-30B-RECIPE.md`, R-060/R-061
- **Use:** next Sarvam quant/size inherits this family entry: single-GPU llama.cpp, budget
  `max_tokens` ≥1k for probes, ignore the cosmetic `</s>` "not control-type" GGUF warning
  (generation terminates correctly).

### BGE-M3 — `XLMRobertaModel` (encoder-only embedding)
*(BAAI/bge-m3, 568M, fp32 checkpoint 2.27 GB pytorch_model.bin — no safetensors; serves bf16 fine)*

XLM-R encoder, 24L × 1024, native ctx 8192. Dense recipe = **CLS token of last hidden state,
L2-normalized** — and vLLM 0.33's *auto* pooler matches the reference exactly: cross-check vs HF
transformers fp32 gave **cos 0.9999 on 5 texts** (incl. cross-lingual), despite the auto
PoolerConfig logging `use_activation=True` (looks wrong, isn't). `[measured 2026-12-06]`

- **The HF repo is multi-function (dense + sparse lexical + ColBERT multi-vector) but vLLM serves
  DENSE ONLY** — `colbert_linear.pt` / `sparse_linear.pt` are ignored. Not a reranker either (that's
  `bge-reranker-v2-m3`, a different checkpoint). **Use:** if a workload needs sparse/ColBERT vectors,
  that's a FlagEmbedding/ONNX path, not a vLLM serve.
- **Embedding-serve verification is a reference cross-check, not a coherence probe** — fetch
  `/v1/embeddings` and compare against HF transformers (same image, CPU, fp32) on a handful of texts;
  ordering tests (similar > unrelated) pass even on a subtly-wrong pooler. `[measured]`
- **fp32→bf16 costs ~1e-4 cosine here** — validated, don't serve fp32.
- **Use:** `recipe/serve-bge-m3.sh` (`--convert embed`, compile ON — beat eager on every shape:
  single 16→9 ms, batch-256 1168→1284 emb/s). Trivial fit on any card. → R-076

### DeepSeek-V4.1-Flash — `DeepseekV41ForCausalLM`
*(deepseek-ai/DeepSeek-V4.1-Flash + `-1214` re-release — weight-identical, R-084 · FP8-dense + FP4-expert hybrid, 475 GiB on disk · nvidia NVFP4 sibling 380 GB also on disk)*

763 B total = 552 B backbone + **196 B Engram lookup tables** (layers 1 & 14) · 40-layer CED · CSA2
sparse attention + Lightning Indexer · 1 M native ctx · **DSpark** spec head (method `dspark`;
`mtp` is rejected) · multimodal (ViT 32 L). `[measured intake 2026-10-12, re-verified R-084]`

- **On sm_120 this model needs a CUDA ≥ 13 image — hard compile-time gate, not a flag.** DeepGEMM's
  sm_120f JIT kernels (mHC `tf32_hc_prenorm_gemm` + FP4 experts) `#error` out on nvcc 12.9:
  *"DeepGEMM SM120 kernels require CUDA 13.0 or newer"*. It fires at the **first forward**
  (`profile_run`) — i.e. after the full weight load, ~1 h in. The whole cu129 image family
  (v0.31.0-cu129, -tcfix) is structurally dead for it here. `vllm/vllm-openai:nightly`
  (0.34.1rc1.dev353, **nvcc 13.2**, torch 2.14+cu130) — **Stage-2 proven end-to-end** (R-086).
  **Use:** for any DeepGEMM-JIT model, check `nvcc --version` in the image + grep the vendored
  headers for `#error` *before* a real load — 10 s retires the whole image family. `[measured R-085]`
- **Host construction footprint plateaus at ~786 GiB Shmem** (TP2, `--cpu-offload-gb 200`/worker) —
  it FITS in 1003 GiB when ZFS ARC yields (479→38 GiB observed); the 751 GiB-era closures
  (R-044/R-048, "no plateau") were the host wall, not a structural limit. **Use:** on any
  pinned-offload run here, budget Shmem ≈ 790 GiB + MemAvailable floor ~120 GiB; the memsample
  curve is the evidence, not the progress bar. `[measured R-085]`
- **Engram pins 188.8 GiB of host RAM outside `--cpu-offload-gb`** (4 tables × 47.21 GiB/rank at
  TP2; fp8+ue8m0 at runtime even when the checkpoint is mxfp4) — a fixed extra term in every
  host-RAM budget. `[measured 2026-10 A6, re-measured R-085]`
- **Weight load off /trunk/ai is multi-pass and HDD-bound** — single-HDD ZFS pool "lake"
  (~250 MiB/s device ceiling shared by both TP readers); the "48/48 100%" bar is the placement
  pass only, reads continue ~45 min after it (tcfix total: 54 min, ~2.2 passes, ~1 TB read).
  **Use:** budget ≥ 1 h per real load; `sdd` at peak is normal, not a stuck run. `[measured R-085]`
- KV/attention on sm_120 comes up clean: `fp8_ds_mla` (this family's `qk_rope_head_dim: 64`
  satisfies the kernel — the GLM NoPE `pe_dim==64` trap does NOT apply),
  `FLASHINFER_MLA_SPARSE_DSV41`/`DEEPSEEK_SPARSE_SWA`/`DEEPSEEK_V41_INDEXER` backends, FP8
  indexer cache, KV block 128. → R-084/R-085, `DEEPSEEK-V41-FLASH-RECIPE.md`
- **Measured Stage-2 floor (eager, c=1, 65k ctx): 3.4 tok/s decode (ITL 298 ms), TTFT 2.66 s, KV
  arena 7.4M tok = 112.9× concurrency.** Decode is **host-weight-stall-bound, NOT launch-bound**
  (corrected by R-089): CUDA graphs captured cleanly and changed ITL 298→295 ms (1.0×) because
  during decode the GPUs sit at 100 % util @ ~91 W — spin/stall, not compute. ~99 % of weights are
  host-resident (GPU slice 3.16 GiB/rank vs a 57.4 GiB KV arena) and stream per token over UVA/PCIe.
  **Correction 2026-12-16 (R-101/R-102):** the stream is priced at **~13.7–14.5 GiB/s effective**
  (three placements agreeing — the earlier "~0.2 GB/s effective, P-B over-predicts 50×" was an
  artifact of P-B's per-layer/per-token byte miscount; true host bytes ≈ 2.2 GiB/rank experts +
  ~2 GiB dense at cap-200, ≈ 4.2 GiB ÷ 298 ms). The link is Gen4 x16 (§1) → ~45 % utilization, so
  the remaining bandwidth headroom is a placement/locality question, not a wall. **Use:** the
  levers that amortize the *step* (batching, spec decode) or move weights into VRAM
  (`--kv-cache-memory-bytes` shrink, offload-cap ladder, `--cpu-offload-params`) — not
  graphs/compile/AR micro-tuning. `[measured R-086/R-089, corrected R-101/R-102]`
- **Parsers (nightly registry keys): `--tool-call-parser deepseek_v41` and
  `--reasoning-parser deepseek_v41`.** OpenWebUI's `tool_choice="auto"` requires
  `--enable-auto-tool-choice` + a tool parser or the request 400s; the reasoning parser splits the
  card's thinking preamble out of `content`. `[observed R-087]`
- **KV footprint on sm_120 is kernel-gated to the V4 record set — an integration gap, not a knob
  gap.** `[source-verified 2026-12-16, R-100]` Both FP4 paths raise on this GPU: `nvfp4_ds_mla`
  (288 B compressed record) — *"FlashMLA decodes only on SM100"*; `indexer_kv_dtype='mxfp4'`
  (68 B indexer rows) — *"requires Blackwell datacenter GPUs (sm_10x) … sm_120 … not supported."*
  So sm_120 stores V4 records (584 B SWA + compressed per layer-token; 132 B fp8 indexer × 4
  k_cache layers) → measured **~8.3 KB/token effective (6 GiB arena → 777,527 tok) — CORRECTED
  2026-12-17 (R-104): that figure is the 65k-ctx readback only; the readback is ctx-DEPENDENT** (see
  the context-ladder bullet below — 3.44 KB/token derived at 256k, 2.63 at 512k, same arena) vs the
  vendor's ~890 B/token native FP4-KV spec. **But** the bundled FlashInfer 0.7.4 ships
  `mla/_sparse_mla_sm120/` with DSV4_1 support (`kv_scale_format="ue8m0_g32"` @ d_qk=512,
  `extra_fp4`, `cake_sparse_mla_dsv41_mixed` JIT) and vLLM's sm120 backend passes only
  `pow2_fp32`; SGLang wired exactly this for SM12x in PR #45851. Issue drafted
  (`evidence/upstream-issue-drafts-v41-sm120.md`), filing = user decision. **Use:** don't spend a
  session hunting a KV-shrink flag on consumer Blackwell; the arena is sized by record format the
  kernels don't have here.
- **Placement semantics beat cap value: `--cpu-offload-params experts` @ cap-90 = 1.90×.**
  `[measured 2026-12-16, R-101]` Default (declaration-order) placement kept the first ~23
  layers' **dense/attention weights host-resident** — re-streamed every token (~1.28 GiB/rank,
  R-103-corrected arithmetic). Experts-only filter: all dense GPU-resident, host = experts only.
  Single-stream **ITL 196.7→103.7 ms (9.26 tok/s)**; placement readbacks 51.34→50.56 GiB GPU
  slice, 90.33→90.7 offload; margin IMPROVED (~10.9 GiB/card). See §2 for the mechanism and
  #54593/#54610 provenance; filed upstream as a #54593 comment 2026-12-16. Knee (R-100,
  declaration-order): 4.98/6.87/9.14/11.92 tok/s @ c=1/2/4/8; post-fix knee: 9.25/10.87/12.37/
  15.30 @ c=1/2/4/8 and **17.23 @ c=12 after `MAX_NUM_SEQS` 8→12 (R-102)** — 12 = the 6 GiB
  arena's full-context capacity (11.86× @ 65k). Also retires ngram/lookup spec-decode
  (verification of K drafts prices at a c=K+1 step before acceptance).
- **The decode stream runs at ~53 % of the bulk pinned ceiling — ~2× headroom, NUMA-locality
  suspect.** `[measured 2026-12-16, R-103; live audit corrected 2026-12-17]` Bulk pinned H2D/D2H
  = 27.5/28.3 GB/s (Gen4-x16 negotiated under load; old "Gen3-capped" + "10.2 GB/s pinned"
  entries retired); the UVA expert stream during decode prices at 13.7–14.5 GiB/s across three
  placements (pre-P2; P2 staging now moves unique active experts at 25.6 GB/s — see family bullet
  and P-Q below). ~221–240 GiB of the 608 GiB host plateau is driver-held **ghost pages** (UVA
  offloader frees the pinned CPU tensor after the device view). **Correction:** vLLM nightly
  already runs per-worker NUMA binding (`--cpunodebind=3 --preferred=3` / `--cpunodebind=2
  --preferred=2`, EngineCore `--preferred-many=2,3`) and live cgroup shmem is
  N0=224.8/N1=6.8/N2=227.1/N3=194.3 GB — soft preference still spills to GPU-less nodes and the
  608 GiB footprint exceeds nodes 2+3 (~500 GiB). Entry-level `MPOL_PREFERRED {2,3}` was the
  wrong primitive (use `MPOL_PREFERRED_MANY`) and would disable auto binding; **next candidate
  = per-worker `preferred-many=<GPU nodes>` with CPU bind preserved** — **tested 2026-12-17:
  NEGATIVE/NEUTRAL (R-106)**; mapped spill shrank (TP0 75→21 GB) but the ~361 GB pinned-allocator
  ghost pages (the actual streamed-weight hot path) ignored mempolicy and N0 shmem stayed ~223 GB;
  c=1 exact / c=12 within noise → worker `numactl` NUMA retired. E1/E2 campaign closed by user;
  E2b (arena 4 GiB + cap 88) small win held unpromoted (R-108/R-109). See
  `recipe/DEEPSEEK-V41-THROUGHPUT-CAMPAIGN.md`. See §1 ghost-pages entry.
- **P0 decode profile: the step is a serial 27-layer host-MoE chain; dense compute is hidden
  behind it.** `[measured 2026-12-18, R-111/R-113; torch profiler on canonical TP2 config]`
  Steady decode round = **103.33 ms** (GPU busy 102.97 ms = 99.5 %; kernel self-time sum 143.53 ms
  → 1.39× overlap, avg 1.37 streams active, max 2). **27 host-offloaded routed-expert MoE layers**
  (0–26) take **94.18 ms** = **3.49 ms/layer** (gate_up 2.60 + down 0.86 ms, serial; span 99.50 ms =
  **96.3 % of wall**; the UVA host read is inside the DeepGEMM kernel — explicit `gpu_memcpy` ≈ 0).
  **13 GPU-resident MoE layers** (27–39) take **1.11 ms total = 0.085 ms/layer** (**41× faster**;
  last 13 layers + output finish in a 3.56 ms tail). flashinfer dense/attention/indexer/Engram/
  lm_head GEMMs = 40.73 ms kernel sum (39 % of wall active, mostly overlapped behind host MoE:
  34.4 % wall fi+host_moe, 55.0 % solo host_moe). Everything else is small: elementwise/indexer
  4.68, mHC 0.78, sparse MLA 0.61, embed/gather 0.39, **NCCL all-reduce 0.95** (81/step),
  all-gather 0.026 ms. `nvidia-smi` 100 % util @ 90–106 W = stall-bound. **Use:** the UVA expert
  stream is ~91 % of the critical path and the only credible ≥10 % single-stream lever (P2:
  packing/prefetch; ~14 vs 27.5 GB/s bulk); each host layer moved to VRAM is ~3.4 ms (~3.3 %) at
  ~3.36 GiB/rank (P1 cheap), while NCCL/Engram/attention tuning (P3/P4) is negligible at c=1.
  **Profiler caveat:** discard the first recorded step — CUPTI start-up injected a 140 ms NCCL
  kernel that corrupted a naive ÷N average (R-111 corrected by R-113). **P2.5 promoted-step profile
  (R-125, 2026-12-19):** the new critical chain is the **serial per-layer copy** — **`p2_copy`
  (`_p2_copy_unique_kernel`) 65.75 ms = 84.8 % of the 77.55 ms c=1 wall** (108 launches = 27 layers
  × 4 tensors; copy active 85.5 %, **solo 68.7 %**, compute overlap 16.5 %; GPU busy 99.5 %,
  overlap 1.22×). Dedup 0.263 ms (0.3 %), moe_gemm 2.998 ms (staged local 1.856 + 13 resident
  1.118), fi_gemm 7.423 ms, other 14.884, nccl AR 1.247, mHC 0.822, sparse_mla 0.617. Effective
  in-server copy **~23.2 GB/s** = ~90 % of the 25.6 GB/s bare-copy bench / ~83 % of 28.0 GB/s bulk.
  c=12 trace on 12 homogeneous short prompts: wall 164.5 ms, copy 142.5 ms (86.6 %, solo 81.2 %),
  U≈15/layer vs U≈48 in the diverse R-124 bench ⇒ **step time scales with routing union**.
  P2.4 copy +8 % ⇒ ~+6–7 % single (but **P2.4 screened NEGATIVE R-129**: copy already at UVA-path
  ceiling 25.5 GB/s); P2.6 overlap headroom ≤15 % (router-blocked); a resident host layer now
  saves ~2.5 ms ≈ 3.3 %/layer single (copy 2.44 ms + local GEMM 0.07; corrected from earlier
  ~4 ms/5.6 % estimate); P3/P4 still ≤1.5 ms combined. Evidence `evidence/v41-p2-profile/`.
- **P2 promoted: unique-expert dedup + vectorized UVA→GPU staging beats the in-kernel UVA read
  path at every concurrency point, with exact accuracy.** `[measured 2026-12-18, R-114…R-124,
  DeepSeek-V4.1-Flash TP2]` Overlay `recipe/experiments/deep_gemm_moe_p2.py` (bind-mount over
  vLLM's `deep_gemm_moe.py`) gates on decode rows≤12 on UVA-offloaded parameters (prefill rows=8192
  and 13 GPU-resident layers bypass untouched). A graph-safe Triton dedup kernel maps S≤72 routed
  ids to first-appearance unique ids + local remap (0.028 ms, −1-safe, no host sync), then a
  vectorized int64 Triton copy moves only the U unique experts' w1/w1s/w2/w2s from UVA host into a
  0.63 GiB GPU staging buffer at **25.6 GB/s** (91 % of the 28.0 GB/s bulk ceiling; 1.81× PyTorch
  stride/byte `index_select` at slots=6), preserving DeepGEMM's TMA N-major scale strides
  (`w1s (92160,1,2304)`, `w2s (46080,1,5120)`); the same DeepGEMM kernels run on local slot ids.
  Measured: baseline c=1 9.25 tok/s/103.8 ms and c=12 17.23/688.3 ms → **c=1 12.20/77.8 ms
  (+31.9 %), c=12 23.54/497.7 ms (+36.6 %)** on promoted canonical (R-124; R-122 fork c=12 24.38).
  Concurrency c=1/2/4/8/12 = 12.20/13.86/17.13/21.21/23.54 tok/s (+27.5…38.6 % over baseline).
  **Accuracy: token_ids bit-identical and logprob max diff 0.0 in R-118/R-120/R-122; broad 6/6
  exact in R-124** (one 7.15e-7 float32 ULP at 3923-token depth; tool_calls exact). **Use:** the
  ROLLBACK is `P2_EXPERT_STAGING=0`; staging costs 0.63 GiB/GPU (launch margin 10.20 GiB pre-deep,
  9.19 GiB after sweep). Do not stage without dedup — at c=12 duplicates inflated bytes 637→430 MB
  and turned +33 % c=1 into −26 % aggregate. **Remaining ladder (plan §2.1):** routing-union skew
  probe (`--enable-return-routed-experts`; **DONE R-127/R-128 — see P2.3 bullet below**), copy-engine/
  TMA last ~8 % headroom (**DONE R-129/R-130 — clean NEGATIVE/NULL, see P-T: promoted kernel
  already at 25.5 GB/s UVA-path ceiling, no fork justified**), overlap/hot-expert cache.
  **P2.8/P1 boundary-aware cap + arena squeeze DONE + PROMOTED b (R-131…R-134; R-136 — see bullet
  below).** P2.5 profile done (R-125).
- **P2.8b promoted: whole-param offloader + fractional cap lands exact host layers; one layer =
  ~3.0–3.5 % single; deep-ctx workspace is a fixed ~2.3–2.5 GiB/card tax that sets the residency
  ceiling.** `[measured 2026-12-20, R-131…R-134, DeepSeek-V4.1-Flash TP2]` `UVAOffloader._maybe_offload_to_cpu`
  checks `cpu_offload_bytes >= max_bytes` BEFORE each whole parameter, so committed total = first
  prefix-sum ≥ cap. Per-rank host MoE layer = w1 2.109375 + w1s 0.1318359375 + w2 1.0546875 + w2s
  0.06591796875 = 3.36181640625 GiB. Baseline cap-90 = 90.703125 (26 full layers + layer26
  w1+w1s+w2). Promoted: arena 4 GiB (1,630,343 tok = 3.11× @512K; neutral) + cap **87.374** →
  offload 87.4072265625 (26 full layers 0–25, layer26 resident; loading 53.86 GiB), c=1
  12.21→12.58 tok/s (ITL 77.5→75.5 ms, +3.0 %), c=12 24.70→24.95 mean, margin 8.51 pre-deep →
  6.04 post-deep. Arena 3 + cap **84.012** → offload 84.04541015625 (25 layers; layers25+26
  resident), c=1 13.00/72.9 ms (+6.6 % vs R-124) but launch 6.28 → post-deep **4.00 GiB < 5 watch
  → rejected** (transient `expandable_segments` retries 0→2→2→4). **Use:** for any whole-param
  offloader, compute the exact prefix-sum windows instead of round cap steps — a boundary-aligned
  fractional cap converts nominal GiB into predictable whole tensors; price each resident host
  layer at ~3.3 % single here and budget **launch margin ≥7.6 GiB** for a 5 GiB post-deep gate
  (the 2.5 GiB deep-ctx workspace is fixed, not cumulative).
- **P2.7 promoted: a small per-host-layer persistent GPU LFU cache (K=4, 0.91 GiB/rank) bypasses
  the UVA copy for cache hits and beats kernel/capacity levers (+17.3 % single, +7.5 % c=12).**
  `[measured 2026-12-20, R-137/R-138; validation R-139, DeepSeek-V4.1-Flash TP2]` After P2.8b
  (26 host layers, copy still ~85 % wall), trace simulation on R-127 routing data showed a K-slot
  LFU cache (hits gathered from HBM instead of UVA) captured ~22.8 % c1 / ~13.9 % c12-short of
  active-union copies at K=4. Implemented in graph-safe Triton kernels (overlay
  `recipe/experiments/deep_gemm_moe_p27.py`): per-layer cache state keyed by
  `(w1.data_ptr(), shape, dtype)`, `_p2_cache_plan_kernel` (global expert frequency, empty-first
  LFU eviction, stage mode/src + cache_copy_src), `_p2_stage_copy_cache_kernel` (hit from HBM
  cache slot, miss from UVA, into shared 0.63 GiB staging), `_p2_cache_insert_kernel` (staging →
  evicted cache slot); prefill/resident layers bypass. Funded by neutral arena 4→3 GiB (R-133):
  KV 1,222,746 = 2.33× @512K; margin 8.98 pre-deep → 6.14 post-deep. Measured c=1 12.58→**14.76
  tok/s / 63.7 ms (+17.3 %)**, c=12 24.95→**26.81 (+7.5 %)**; broad 6/6 exact, 256-token
  deterministic 256/256 token_ids exact + logprob 0.0, deep 306,875-tok needles verbatim; exactly
  26 per-rank state allocations (52 total, no churn); 0 new CE/Xid. **Use:** for a copy-bound
  UVA-offloaded MoE, a small per-layer GPU cache can beat copy-kernel micro-tuning and single-layer
  residency; budget K × 35.9 MiB × host_layers and fund from a proven-neutral arena shrink. K=8
  (~1.8 GiB) leaves ~5.2 GiB post-deep — too thin under the 5 GiB watch; static hot-set H≤32
  stays margin-blocked. Rollback: `P2_CACHE_SLOTS=0` + 4 GiB arena + p2 overlay.
  **Refinement 2026-12-21 (R-140/R-141 profile; R-142/R-143; R-144; R-145):** fresh profile of
  promoted P2.7 shows p2_stage_copy **47.28 ms = 79.3 % of the 59.59 ms c=1 wall** (c=12 119.58 =
  84.2 %) with **copy+compute overlap 0.3 % c=1 / 0.0 % c=12** — the per-layer chain is strictly
  serial (`copy → cache_insert → FC1 → act → FC2 → reduce → next dense/attn → gate → next copy`);
  R-125's 16.5 % overlap does not reproduce. One more host layer in the copy chain costs ~1.6 ms
  (−2.7 % c=1 measured control R-142) and frees 3.3618 GiB/rank; putting a **K=16** cache on 27
  host layers (3.78 GiB/rank, funded by cap 90.735) gives **c=1 18.61 tok/s / 49.45 ms (+25.0 %
  vs R-139; +29.5 % vs control), c=12 31.79 / 368.7 ms (+18.5 % / +22.4 %), margin 9.40/7.00,
  broad 6/6 + long-gate 256/256 logprob 0.0 vs valid chain, deep needles** → promoted defaults
  cap 90.735 + `P2_CACHE_SLOTS=16` (rollback K=4: `P2_CACHE_SLOTS=4 CPU_OFFLOAD_GB=87.374`).
- **P2.3 routing-union probe: copy bytes = U × 8.96 MiB × 27; routing is skewed but no small static
  hot set fits; prev-step union containment is 55.5 %/step.** `[measured 2026-12-19, R-127/R-128,
  DeepSeek-V4.1-Flash TP2]` Loopback fork + `--enable-return-routed-experts` (uint16 .npy
  `(num_tokens-1, 40, 6)`, logical ids before P2 remap); 6 sequential c=1 diverse prompts + 12
  concurrent 24-tok bench-mimic prompts; evidence `evidence/v41-p2-routing/`. **c=1:** per-step/
  layer union U=**6.00 exactly** (dedup structurally neutral). **c=12:** U_mean **20.22**, steady
  steps 8+ **23.55** (min 6/max 41, p50 21, p90 29), per-layer mean 16.6–25.6 flat (host≈resident);
  steady copy ≈**5.57 GiB/step** vs 1.417 at c=1. **Skew:** distinct 80.3/384; top1 11.4 %, top8
  47.7 %, top16 65.1 %, top10 % (38) **87.7 %**, norm-entropy 0.614 (c1 top10 % 69.9 %).
  **Stability:** c12 Jaccard 0.404, **prev-union contains 55.5 %**; c1 0.239/35.4 %. **Hot-set
  coverage** (train→test, 27 host layers): H=4 13.9 % @0.94 GiB, H=8 23.4 % @1.89, H=16 37.0 %
  @3.78, **H=32 55.1 % @7.56 GiB**, H=64 74.3 % @15.1 (not fit); c1→c12 transfer −9 pts (H=32
  46.3 %). **U caveat:** 24-tok same-template probe diverges less than 384-tok bench — U ramps
  ~7 fill → ~24 probe → ≈48 diverse bench, so coverage is an upper bound. **Use:** don't build a
  static frequency cache on ~9 GiB margin (H=32 breaks the ≥5 GiB post-sweep watch; H=16 covers
  only 37 %); the dynamic union-minus-prev-union delta cache (55.5 % containment, ~45 % miss,
  graph-safe eviction/remap cost) is the viable cache shape; copy-engine tuning (P2.4) was the
  hoped workload-independent win but screened NEGATIVE (R-129); P2.8/P1 boundary cap funding
  resident layers is now done + promoted b (26 host layers, 6.04 GiB post-deep margin).
- **The context ladder is nearly free: 65K→256K→512K proven with zero measured decode cost, and
  the KV readback IMPROVES with ctx.** `[measured 2026-12-17, R-104/R-105]` The
  "GPU KV cache size / Maximum concurrency" line is **derived** (`max_concurrency ×
  max_model_len`, `kv_cache_utils.py:1146`), and per-request KV for this arch is **sublinear in
  ctx**: most KV groups are bounded per request (`HiSparseHotManager` constant hot region, SWA
  replay on layers 21–39, 3 compressor layers) and only the 4 `DEEPSEEK_V41_INDEXER` k_cache
  layers (+ source KV) are linear in L. Same 6 GiB arena reads back 777k @ 65k → 1.87M @ 256k
  (7.14×) → 2.45M @ 512k (4.66×) tokens. Measured at depth: **prefill linear ~1.15 ms/tok**
  (1.166/1.158/1.15/1.146 @ 53K/107K/162K/438K — no quadratic indexer blowup; full-512K prompt ≈
  10 min), **deep-context ITL = short-context ITL** (103.7–104.6 ms from 44 tok to 438K depth),
  needle retrieval perfect at 30 %+85 % of 438K, 2×218K concurrent admitted wait=0 (chunked
  prefill interleaves: aggregate ~1.87× single-stream). One-time deep-ctx workspace cost
  +2.7 GiB/card (fixed, not cumulative; margin stays ~8.4 GiB). **Use:** raise `max_model_len`
  freely inside the YaRN envelope — the only real cost is prefill wall-time (~1.15 ms/tok);
  **re-read the concurrency line after EVERY ctx change** (a readback carried across a ctx change
  underestimates by up to 2.4×, as the A8 pre-computation did); `num_preemptions` increments
  exactly 1/request on this arch (hisparse spill path) — it is NOT a KV-pressure signal.

### Any offloaded MoE
Decode is bandwidth-bound long before it is compute-bound — see the law in §4. The observable: GPU
at 100 % SM with **~0 % HBM utilization** means starved on weight delivery, not busy.

---

## 4. Patterns — the generalized rules

These are the entries that should transfer to a model nobody here has run. Promote a §1–3 fact here
once the *mechanism* explains why it must generalize, or once it's been seen in a second family.

**P-A · A KV-cache dtype selects a kernel, not just a precision.** That kernel carries shape
assumptions inherited from whichever model family it was written for.
**Use:** before setting `--kv-cache-dtype fp8` on any MLA model, read `qk_rope_head_dim` and the
head geometry, and check them against the KV format the backend logs at startup.
*Generalized from the GLM-5.3 NoPE/`fp8_ds_mla` collision (R-014).*

**P-B · The offload bandwidth law.** `tok/s ceiling ≈ H2D GB/s ÷ active weight bytes per token`,
before compute enters the picture.
**Use:** compute it during intake. It predicted 1.0 tok/s for the 397B NVFP4 model and the run
measured 1.0. Halving the bytes (NVFP4 over FP8) roughly doubles the ceiling.
**⚠️ Correction 2026-12-16 (R-102) — the bytes term must be ALL host-resident bytes per token,
summed over every layer.** The DeepSeek-V4.1-Flash application of this law originally wrote
"248M params/token ≈ 124 MB" — that product (7 active experts × 3 × 2304 × 5120) is **per layer**;
per token it is ×40 layers ≈ 9.9B expert params ≈ 4.9 GB aggregate ≈ 2.2 GiB/rank, plus ~2 GiB/rank
of host-resident dense when the offloader parks it there. With the corrected bytes, the law holds
*tightly*: cap-200 measured 3.4 tok/s vs the 4.2 GiB/rank ÷ ~14.5 GiB/s ≈ 3.4 tok/s prediction —
there was never a "50× over-prediction" (see the P-K refinement correction). **Use:** when a
run "beats" or "misses" P-B by a large factor, re-audit the byte count (layers! dense! scales!)
before concluding the bandwidth law is loose.

**P-C · "Backend selected" in a log is not "kernel works".** Selection happens at model load;
the kernel's shape assertions fire later, at first forward — memory profiling or graph capture.
**Use:** never record a backend as proven from a load-time log line. Three GLM attempts reported
`FLASHINFER_MLA_SPARSE_SM120` "initializing" before any of them had reached a forward pass; the
fourth got there and the kernel rejected the model immediately.

**P-H · When a runtime rejects a model, read the backend *selector*, not just the failing kernel.**
`vllm/platforms/cuda.py` branches on `device_capability.major`, so **a model family can be
first-class on one compute capability and unsupported on another in the same build** — and the
selector's comments often name the family explicitly.
**Use:** on any "unsupported / assert / no valid backend" failure, spend ten minutes reading the
selector for your capability before permuting flags. It tells you whether a fix exists at all, which
no amount of flag search will.
*Generalized from GLM-5.3 on sm_120 (R-014 correction): the NoPE shape is implemented for SM90 and
not SM120, so every flag combination was always going to fail.*

**Corollary (R-015) · "try a newer version" is a hypothesis, and the selector tests it in minutes.**
Before pulling a 30 GB image, grep the *installed* one's selector branch for your capability and
compare. The public nightly registered the architecture, looked like progress, and reproduced the
identical failure — because the special-case we needed was **vendor-fork code that was never in the
public tree**. Registration (`--check` passing) proves the arch loads, nothing about the kernels.
**Use:** when a vendor image and a public image disagree, diff their selectors before you diff their
behaviour; and record *which* tree a fix would have to come from, so the next session doesn't re-pull.

**P-I · Pipeline parallelism never helps batch-1 decode, even where it's allowed.** The bubble
consumes exactly what the collectives would have cost: with < #stages in-flight microbatches, stage B
idles while stage A works, so the saved interconnect time reappears as dead time. PP pays only at
concurrency ≥ #stages.
**Use:** treat "switch TP→PP to dodge the all-reduce" as dead twice over on a batch-1 agentic box —
first the bubble (this pattern), then any runtime guard (e.g. §2's PLE `PP>1` block). Revisit only
after raising `--max-num-seqs` above the stage count.
*Mechanized from the Qwen3.8-Flash-Next FP8 optimization review (2026-09-16); the guard alone already
retired the attempt here — see PROJECT-TODOS A4.*

**P-J · On a bandwidth-bound, host-bounce TP link, all-reduce cost scales with payload (∝ batch),
so `--max-num-seqs > 1` does NOT amortize decode throughput. [Corrected 2026-10-10 by R-041 —
supersedes the original "fixed cost per round, batch to amortize" prediction.]** The 2026-09-16
spin-wait forensics (§1) counted ~104 all-reduces per decode round and modelled them as a *fixed*
per-round cost, predicting aggregate throughput scaling with concurrency. R-041 tested that
prediction on this box at full 262k ctx: c=1 25.0–25.2 tok/s vs c=2 aggregate 25.8 (+2.8 %, flat),
per-request halved (25 → ~13.7). The *count* of collectives is fixed per round, but the *bytes* in
each all-reduce are ∝ tokens-in-batch, and with no NVLink/P2P every byte crosses the host-RAM path
(~8 GB/s flat, §1): round cost scales with the batch, so per-token latency doubles while aggregate
stays put. The truly fixed per-round overhead (launch, scheduler) is too small to amortize.
**Use:** on this box (and any NVLink-less, host-bounce TP setup) treat `--max-num-seqs > 1` as a
*concurrency/capacity* lever, never a throughput lever: it admits N full-ctx requests at ~1/N
per-request speed. Run the concurrency sweep (1/2/4) reporting aggregate and per-client latency
separately; if aggregate is flat, stop — the binding constraint is per-token (comm bytes and/or the
H2D offload stream, P-B), and the only real levers are the interconnect or TP1 where the model fits.
On a latency-bound NVLink host the old amortization heuristic may still hold; this correction is
scoped to bandwidth-bound links.
*Measured on Qwen3.8-Flash-Next-FP8 TP2 at the Recipe C arena, seqs=2 (R-041: c=1 vs c=2 A/B,
temp 0, 256-tok gens, warmup discarded); replaces the P-J prediction that anchored catalog lever #4.*

**P-D · Sibling checkpoints share arch-level constraints.** A quantized re-export changes bytes, not
attention geometry.
**Use:** `diff` the two `config.json` files before assuming a variant will behave differently — it
costs seconds and can retire a whole planned attempt. GLM-5.3 FP8 and NVFP4 are identical on every
attention field.

**P-E · Quantization format changes speed structurally, not just footprint.** The FP8 batch-1
grouped-MoE kernel path ran ~3.4× slower than NVFP4 at identical comm settings.
**Use:** don't model a format change as "same speed, less memory".

**P-F · Vendor recipes target vendor hardware.** Model-card flags assume the reference platform
(TP4 GB200, NVLink, 8×GPU EP).
**Use:** treat them as a starting point and re-derive parallelism from the local topology.

**P-G · For a failed run, the metric is how far it got, not pass/fail.** A failure that reaches a
later stage than the last one has retired everything upstream of it.
**Use:** name the last stage reached in every RUN-LOG entry (NCCL init → backend select → weight
load → KV init → graph capture → serving). That sequence is what makes a string of failures add up
to knowledge instead of noise.

**P-K · For offloaded MoE decode, "CPU offload" has two regimes with different bottlenecks.**
Regime A (vLLM `--cpu-offload-gb`): weights live in RAM and are **streamed to the GPU every token**
→ PCIe/H2D-bandwidth bound (P-B law: `tok/s ≈ H2D GB/s ÷ active weight bytes per token`).
**Refinement 2026-12-15 (R-089/R-090/R-096, DeepSeek-V4.1-Flash, measured):** decode GPUs sit at
**100 % util @ ~91 W (spin/stall signature)** while host-resident weights stream per token.
Consequences: launch-side tuning measures 1.0× (CUDA graphs: 295 vs 298 ms), batch scaling is
sublinear (2.31× aggregate at 8-way — the per-step expert union grows with batch), and the lever
that works is **weight residency, not bandwidth tricks** — see P-N. `[measured]`
**⚠️ Correction 2026-12-16 (R-101/R-102): the "effective ~0.2 GB/s scattered, P-B over-predicts
~50×" claim was an artifact of P-B's byte miscount, not a UVA penalty.** The R-101 A/B
(`--cpu-offload-params experts`, identical cap) prices the stream exactly: removing ~1.28 GiB/rank
of dense reads moved ITL 196.7→103.7 ms — both arms land at **13.7 GiB/s effective UVA** (and
cap-200's 4.2 GiB @ 298 ms ≈ 14.5 GiB/s — three placements, one rate). UVA scattered reads run at
~45 % of the Gen4-x16 link (§1), not 2 % of a bulk ceiling. The stall-bound *qualitative* verdict
stands (low power + 100 % util = DMA-wait; graphs/launch tuning dead); the quantitative story is
"link-rate-bound with ~2× headroom," which makes placement/locality — not magic — the next lever.
Regime B (KTransformers/kt-kernel): routed experts **execute on the CPU**, so the cost moves to
host-DRAM read bandwidth + CPU int8/fp8 GEMM; the GPU only runs attention/dense/shared. On a box
with large RAM and a weak GPU↔GPU / GPU↔host interconnect (this box: no NVLink, P2P silently
discards data, Gen3-capped root ports), regime B is often structurally faster than regime A —
and TP1 removes the all-reduce floor entirely.
**Use:** at intake for any MoE that doesn't fit in VRAM, compute *both* ceilings (P-B H2D ceiling
vs DRAM-bandwidth ceiling) and prefer the regime with the higher ceiling when the runtime supports
it. Measured on pensive 2026-10-01: GLM-5.3-Flash FP8 — regime A (vLLM TP2+offload) 2.4–2.5 tok/s
(R-020) vs regime B (KT CPU-experts) **5.81 tok/s** (R-027): ~2.4× faster, landing at the low end
of the 3–12 P10 band because AVX2-only GEMM runs ~50 % of the DRAM bandwidth ceiling.
*Generalized from the KTransformers pivot (2026-09-30); both regimes now measured (R-020, R-027).*

**P-L · For bandwidth-bound CPU-expert MoE decode, concurrency is not a throughput lever.**
When every decode step streams the expert weights from one shared DRAM stream (~8.5 GB/token here),
adding concurrent requests splits that stream: per-request rate ≈ 1/N, and aggregate grows only as
fast as batching amortizes launches + partial expert overlap. **Measured on pensive 2026-10-01
(R-028):** GLM-5.3-Flash KT, N=1/2/4 — per-request 5.81→3.23→1.76 tok/s, aggregate decode-phase
5.83→6.48→7.05 tok/s (**+21 % at 4× concurrency**), TTFT 6.6→13.0→24.7 s. A *linear* aggregate
gain would have meant compute-bound; the sublinear +21 % is the shared-bandwidth fingerprint.
**Use:** at Stage 3 of any regime-B serve, run the 1→2→4 sweep **once** (it is cheap: one
`--max-running-requests` change + one sweep) and then stop tuning concurrency — invest the session
in structural levers instead (GPU-expert residency for short prompts, context length, DRAM
speed/width, a faster ISA). Leave the server at the highest `--max-running-requests` you swept:
bs=1 users are unaffected (their graph is unchanged) and multi-user traffic batches instead of
queues.
*Generalized from the GLM-5.3-Flash KT concurrency sweep (R-028).*
*Scope note 2026-12-15: regime-B finding. Regime A (vLLM UVA offload) DOES show real aggregate
scaling — DeepSeek-V4.1-Flash seqs=8 → 2.31× (R-090/R-096) — because its per-step cost grows with
the expert union, not one shared DRAM stream. Regime A's structural lever is weight residency: P-N.*

**P-M · A `--gpus device=N` pin under `--privileged` doesn't pin.** Privileged mode exposes ALL
host devices and the NVIDIA runtime injects `NVIDIA_VISIBLE_DEVICES=all`, silently overriding the
DeviceRequests the `--gpus` flag created — the engine lands on CUDA's first device (usually the
card the operator meant to keep free). `[measured 2026-11-15, R-059: user command with
device=1 + --privileged; inside the container 2 devices were visible and the engine took
physical GPU0, leaving the requested GPU1 idle]`
**Use:** never combine `--privileged` with a device pin — and privileged is not needed for serving
(`SYS_PTRACE` + unconfined seccomp/apparmor covers the PLE handshake). After ANY launch, verify
placement with `nvidia-smi --query-compute-apps` (P4: verify the effect, not the invocation);
a placement mistake on this box means two servers can silently share one 72 GB card and OOM
mid-load.

**P-N · On UVA-offloaded MoE, `--cpu-offload-gb` is a VRAM↔host-stream exchange rate — but only below the offloader's natural size.**
The offloader takes `min(cap, offloadable)` (natural size ~138.74 GiB/worker on DeepSeek-V4.1-Flash
TP2 — read the "Total CPU offloaded parameters" log line). Caps **above** it are inert (200 and 160
both measured neutral, R-093), and shrinking the KV arena does **not** move weights — placement is
fixed at load time (R-092). Push the cap **below** the natural size and the difference becomes
GPU-resident at load, buying decode ITL near-linearly: **~2 ms per GiB moved per rank**
(298→260→217→209→196 ms for caps 200→120→100→95→90; **1.52× total**, 3.4→5.09 tok/s
single-stream; aggregate lifted 7.8→11.6 tok/s at 8-way). Read `Model loading took X GiB` to
track residency (3.16→21.59→41.03→45.65→51.34).
**Use:** the sequence is (1) shrink `--kv-cache-memory-bytes` to real need (7.4M-token arena →
777k tokens still 11.86× concurrency @ 65k, covering the seqs×ctx worst case), (2) walk the cap
down below `min(cap, offloadable)` one step per session, (3) stop when VRAM margin < ~10–15
GiB/card (capture spikes + fragmentation + creep), (4) re-measure aggregate — residency lifts
batching too. The ladder ran linear to the floor here (marginal rate 1.75–2.29 ms/GiB, no taper
at the edge), but the last step trades away the headroom that protects against overnight VRAM
creep (+2.1 GiB/18 h observed) — settle with a written watch rule, not just a measurement. The
exchange rate is model/stack-specific: verify it on the first two steps, don't assume 2 ms/GiB.
*Generalized from DeepSeek-V4.1-Flash R-092→R-098; mechanism (load-time placement fixed by cap;
stream cost ∝ host-resident active bytes) should hold for any regime-A serve.*
`[measured R-092…R-098]`

**P-O · For a budget-style placement knob, *which* bytes the budget buys is a variable independent
of *how many* it buys — read the selection code before walking the sizing ladder.** On MoE +
host-offload stacks the default fill order can park the hottest small tensors (dense/attention) on
the slow tier; a cap ladder moves the total, never the mix. `[measured 2026-12-16, R-100/R-101]`
vLLM dev353's UVA offloader fills `--cpu-offload-gb` in declaration order (`make_layers` yields
layers 0→N; `named_parameters` registers `attn` before `ffn`; upstream #54593 open, fix #54610
**closed unmerged** 2026-10-20) → at cap-90 on DeepSeek-V4.1-Flash-1214 the first ~23 layers'
dense weights (~2.3–3.4 GiB/rank) were host-resident and re-streamed **every token**. The explicit
filter `--cpu-offload-params experts` (dot-segment match — excludes `shared_experts`) put all
dense GPU-resident at the identical cap: **ITL 196.7→103.7 ms (1.90×), 8-way aggregate
11.92→15.30, margin improved** (GPU slice 51.34→50.56 GiB/rank — totals barely moved; the
composition did). Upstream's own reference point: 2.6× on B70/Qwen3.8-Flash-Next.
**Use:** for any offloaded-MoE budget knob: (1) read *which* module/param order fills the budget
before re-walking its size; (2) A/B an explicit param filter as the one variable; (3) read back
"Total CPU offloaded parameters" + "Model loading took X GiB" — near-identical totals with a moved
ITL means composition, not quantity; (4) only then re-walk the size ladder — its floor may have
shifted.
*Generalized from DeepSeek-V4.1-Flash R-101 + the #54593 thread's B70 measurements; the mechanism
(generator order × registration order × cap-fill point) is runtime-generic.*

**P-P · On a profiled multi-stream decode, attribute by the *critical chain*, not by the largest
kernel-sum row — and discard the first profiled iteration.** `[measured 2026-12-18, R-111/R-113,
DeepSeek-V4.1-Flash TP2]` A torch-profiler capture on otherwise identical serving config: the first
recorded step carried a CUPTI/profiler-start artifact (one 140.46 ms NCCL kernel on rank0) that
inflated the ÷N NCCL average from **0.95 ms to 24.2 ms** and would have sent the next session after
the wrong lever. Across steady multi-stream steps the kernel-sum total (143.5 ms) exceeded the
103.3 ms wall by 1.39× because 1–2 streams overlap; the decision-relevant number was the serial
host-MoE chain (94.2 ms, span 99.5 ms = 96 % of the wall) while the largest-looking dense GEMM row
(40.7 ms) was mostly hidden underneath it. **Use:** always profile with `delay_iterations`/
`max_iterations`, discard the first recorded step, inspect per-step distributions before averaging,
and report overlap (union-busy/wall, active-stream count) alongside kernel self-time. For UVA
offload, host reads hide inside GEMM self-time (no memcpy events), so the stream is found by
wall-span attribution, not by searching for H2D rows. A correct trace retires whole ladders (here:
NCCL/Engram/attention P3/P4 were negligible; P2 was ~91 % of the wall).

**P-Q · For sparse active-set UVA weights, stage only the deduplicated active set to HBM with a vectorized copy — but only after dedup and flat-dtype vectorization.** `[measured 2026-12-18, R-114/R-118/R-120/R-122/R-124, DeepSeek-V4.1-Flash TP2]` The in-kernel UVA read in DeepGEMM ran at 13.7–14.5 GiB/s at c=1 while a zero-copy PyTorch read reached 24.5–24.8 GB/s and bulk DMA 28.0 GB/s; copy-then-compute with PyTorch `index_select` on uint8 weights + strided scales lost (7.88 vs 9.25 tok/s) because it ran at 14.1 GB/s. Viewing each expert row as contiguous int64/flat rows fixed the copy (25.6 GB/s, 91 % DMA, 1.81×) and made c=1 +33 %, but c=12 regressed −26 % because staging S=72 slots copied duplicated experts (637 MB vs ~430 MB unique at U≈48). Adding a 0.028 ms GPU-side Triton dedup (first-appearance unique ids + local remap, graph-safe) cut the copy to unique bytes and flipped c=12 to +42 % while keeping the exact same DeepGEMM arithmetic. **Use:** for UVA-offloaded MoE decode, (1) measure the real active-expert union U before promising a number; (2) dedup on-device to avoid host sync; (3) stage only U unique rows in a vectorized flat dtype into a preallocated HBM buffer, then reconstruct the kernel's required TMA/stride layout with views; (4) gate out prefill/large batches where bytes explode; (5) prove accuracy with deterministic token_ids + logprobs, not a smoke prompt. The gain ceiling is the lower of the kernel's UVA read rate and copy rate, minus the extra HBM write/read and any duplicate ratio. **Generalizes** to other host-offloaded MoE stacks with sparse top-k routing and insufficient UVA read bandwidth; mechanism is runtime-specific (DeepGEMM TMA stride assert `layout.hpp:124` forced the strided stage view).

**P-R · Staged-copy optimization stops at the copy bandwidth × active-union product — profile the new critical chain before tuning any flag.** `[measured 2026-12-19, R-125/R-126, DeepSeek-V4.1-Flash TP2]` After P2 promoted dedup+staging (c=1 77.55 ms), a torch-profiler profile of the promoted step showed the serial per-layer copy is 65.75 ms = **84.8 % of wall** (27 layers × 4 tensors; copy solo 68.7 %, only 16.5 % overlapped with compute; effective ~23.2 GB/s = ~90 % of the 25.6 GB/s bare-copy bench), while dedup is 0.3 %, local DeepGEMMs 2.998 ms, dense flashinfer 7.4 ms and NCCL/attention ≤2.7 ms. A c=12 trace on homogeneous prompts (164 ms wall, U≈15/layer) vs the diverse bench (497.7 ms, U≈48) showed step time scales directly with the routing union (copy bytes = U × 8.96 MiB × 27). **Use:** after a staged-copy win, re-profile the promoted config before assuming compute is next — (1) page in the new critical chain (copy vs compute overlap), (2) remember the c=12 number is union-size-dependent so quote U alongside it (P2.3 routing probe), (3) prioritize active-set reduction (hot-expert cache) over kernel micro-opt when copy is >80 % of wall, and (4) bound overlap work by the copy-solo fraction (here 69–81 %, router-blocked cross-layer prefetch).

**P-S · For host-offloaded sparse MoE, copy bytes scale with the active expert *union*, not routing frequency — size caches against the union and the VRAM watch rule.** `[measured 2026-12-19, R-127/R-128, DeepSeek-V4.1-Flash TP2]` A routing probe (`--enable-return-routed-experts`, logical ids before remap) on the promoted-P2 config: c=1 U=6.00 exactly per step/layer; c=12 U_mean 20.22 (steady 23.55, max 41) on 24-tok bench-mimic prompts and ≈48 per the diverse 384-tok bench; per-layer U flat (16.6–25.6). Routing is skewed (distinct 80.3/384; top10 % of experts = 87.7 % of selections; norm-entropy 0.614) yet not concentrated enough for a small static cache: train→test union coverage H=8 23.4 % @1.89 GiB, H=16 37.0 % @3.78 GiB, H=32 55.1 % @7.56 GiB (leaves ~1.6 GiB margin — breaches the ≥5 GiB post-sweep watch), H=64 74.3 % @15.1 GiB (doesn't fit); cross-workload c1→c12 transfer loses ~9 points. Consecutive-step stability is moderate (Jaccard 0.404, prev-step union contains 55.5 % of next step at c=12; 35.4 % at c=1). **Use:** (1) predict staged bytes as `Σ_layers U_layer × bytes_per_expert`, not top-k slots or average selection rate; (2) quote U alongside every c-sweep time because contexts of different length/divergence change U (short homogeneous probes understate the real workload); (3) check static-cache coverage against the *union* and the VRAM margin watch before building one — if it fails, a prev-step delta cache is the only cache shape that captures the stability signal, and it requires graph-safe eviction/remap; (4) when the union cannot be cheaply reduced, optimize the copy rate itself (P2.4).

**P-T · A SM-initiated UVA copy is capped by the UVA read path (~25.5 GB/s here vs 28.0 DMA) — kernel micro-tuning cannot close the gap; screen in a bare container before any fork.** `[measured 2026-12-19, R-129/R-130, DeepSeek-V4.1-Flash TP2]` Bare-container screen on the exact promoted-P2 expert shapes (23 variants × 2 sets × both GPUs, all `copy_ok=True`): block 2048–16384, warps 4/8, `.cg`/`.cv`/`.cs` cache modifiers, `evict_first`, contiguity hints, 1D grid orderings (chunk-fast/slot-fast) all sit at **25.4–25.6 GB/s = 91 % of the 28.0 GB/s bulk-DMA ceiling** with ±0.1 % spread; fused 1-launch-per-layer (108→27 launches/step) and persistent grid-stride improve only −0.29 % (c=1) / −0.04 % (c=12). The promoted `flat_i64 block=4096` kernel is already at the Triton-achievable ceiling; the 25.5→28.0 gap is the SM UVA read path itself (copy engine `copy_` of a UVA view reaches 28.0 but needs host-known ids and is not graph-safe), and the in-server 23.2-vs-25.6 gap (R-125) is therefore NOT launch structure — remaining suspects are offload-pool page placement/faulting and graph-replay bookkeeping. **Use:** (1) when a copy kernel is already >90 % of the DMA ceiling, stop tuning blocks/warps/caches — run an 8-minute bare-container screen to kill the whole family before burning a 15–20 min model-load fork; (2) a device-kernel copy from UVA is bounded by the zero-copy read rate; only a DMA-engine path (host-known descriptors) reaches bulk ceiling; (3) in-server gaps need a page-placement/graph-replay probe, not kernel variants.
**P-U · For a whole-parameter offloader, compute fractional cap windows from the tensor prefix sums — and treat the deep-ctx workspace as a fixed margin tax when sizing residency.** `[measured 2026-12-20, R-131…R-134, DeepSeek-V4.1-Flash TP2]` `UVAOffloader._maybe_offload_to_cpu` checks the cap before each parameter and never splits one, so the committed total is the first prefix-sum ≥ cap. Per-rank MoE layer tensors (3.36181640625 GiB total) give exact windows: cap 87.374 → 87.4072265625 = 26 full layers offloaded / layer26 resident (readbacks matched: offload 87.41, loading 53.86 GiB), +3.0 % single (12.21→12.58 tok/s) for one layer; cap 84.012 → 84.04541015625 = 25 layers / layers25+26 resident, +6.6 % single (13.00 tok/s) but post-deep margin 4.00 GiB < 5 GiB watch → rejected. Deep-context workspace is a fixed **~2.3–2.5 GiB/card** (8.51→6.04 on b; 6.28→4.00 on d), not ~1 GiB. **Use:** (1) tabulate per-parameter sizes and pick cap = midpoint of the prefix window (verify the offload line lands exactly on a whole-tensor prefix — a partial layer still pays staging); (2) pair arena shrink with the residency move (arena 4→3 GiB is neutral but buys only 1 GiB; validate KV readback stays ≥2× @ target ctx); (3) require launch margin ≥ (5 GiB watch + deep workspace) ≈ 7.6 GiB before believing a two-layer promotion; (4) rising `expandable_segments` OOM-retry warnings during profile_run are a pressure signal even when retries succeed.

**P-V · When decode is copy-bound on host→GPU stale-weight staging, a small per-layer persistent GPU cache (LFU) that gathers hits from HBM instead of UVA is a cheap ≥10 % lever — size it to the post-deep margin and keep all cache state/eviction in fixed-shape GPU kernels.** `[measured 2026-12-20, R-137/R-138, DeepSeek-V4.1-Flash TP2]` After P2 dedup+staging, the serial unique-expert copy was 84.8 % of the 77.55 ms c=1 step (R-125) and copy-kernel tuning was NULL (P-T: UVA read path ~25.5 GB/s cap). A K=4 per-host-layer LFU cache (4 × 35.9 MiB × 26 host layers = 0.91 GiB/rank), funded by the proven-neutral arena 4→3 GiB, gave **c=1 12.58→14.76 tok/s / 63.7 ms (+17.3 %)** and **c=12 24.95→26.81 (+7.5 %)** with bit-exact accuracy (broad 6/6, 256-token 256/256 logprob 0.0, deep needles) and margin 8.98/6.14 GiB. Mechanism: hits are copied HBM→HBM into the shared staging buffer (fast) instead of re-read over UVA; misses copy from UVA and update the per-layer LFU cache (global expert frequency, empty-first eviction) via graph-safe Triton plan/gather/insert kernels with no host sync; per-layer state keyed by tensor data_ptr+shape+dtype; prefill/resident layers bypass. **Use:** (1) when a host-offloaded path is >80 % copy, test a small per-layer cache before more kernel/capacity work — cache hits bypass the bandwidth wall entirely; (2) size cache slots to the *post-deep* margin, not launch margin (K=8 on this config would leave ~5.2 GiB post-deep — too thin under the 5 GiB watch; K=4 chosen); (3) keep cache lookup/eviction/insert graph-safe (fixed shapes, GPU state, no host sync) and key state per layer, verifying one allocation per host layer in logs; (4) quote the KV-concurrency trade when shrinking the arena to fund the cache (2.33× vs 3.11× @512K here, still ≥2×); (5) validate with a long deterministic token_ids+logprob gate, not just smokes, because cache hits/evictions span dozens of decode steps.

**P-W · A per-layer copy chain is dependency-serialized — profile overlap % before assuming concurrency, and scale cache geometry by funding residency.** `[measured 2026-12-21, R-140…R-145, DeepSeek-V4.1-Flash TP2]` Fresh torch-profile of promoted P2.7 (K=4 cache): c=1 wall 59.59 ms, `p2_stage_copy` 47.28 ms = **79.3 %** (c=12 119.58 = 84.2 %), copy solo 78.8 %/83.8 %, **copy+compute overlap 0.28 %/0.0 %** (R-125's 16.5 % did not reproduce) — per-layer timeline is strictly `copy_i → cache_insert_i → FC1_i → act → FC2_i → reduce_i → dense/attn_{i+1} → gate_{i+1} → copy_{i+1}` because gate_{i+1} depends on MoE_i output. Shared experts on the aux stream finish during dedup/plan (~11 µs/layer); only FC1+act (~43 µs/layer ≈ 1.9 % c=1) could hide behind a split w2 copy — P2.6 structurally ≤~2–3 %, P3/P4 ≤2.5 % combined. K=4 implied only ~20–25 % hit rate of unique-expert bytes; **funding rung** cap 87.374→90.735 adds one host layer (27 full layers = 90.769 GiB/wkr, loading 50.50 GiB; costs −2.7 % single / −3.1 % c=12; frees 3.3618 GiB/rank) and then **K=4→16** cache (3.78 GiB/rank) is +29.5 %/+22.4 % over that control = **18.61 tok/s / 49.45 ms c=1 (+25.0 % vs R-139), 31.79 / 368.7 ms c=12 (+18.5 %)**, margin 9.40/7.00 GiB, accuracy bit-exact. **Use:** (1) never infer overlap headroom from wall−copy without inspecting the GPU timeline per stream — per-layer data dependencies can lock nearly all compute; (2) for a copy-bound stack, trade cheap host residency (~−3 %/layer) for cache geometry when each added layer frees more VRAM than the enlarged cache costs (net margin +0.49 GiB here) and verify exact prefix-sum boundaries + per-rank cache allocation lines; (3) each doubling K costs ~3.7–3.8 GiB/rank at 27–28 layers, so K=32 needs another funding layer (~−3 % drag) while keeping post-deep ≥5 GiB; (4) when capturing a deterministic temp-0 long-gate baseline, verify `num_requests_running=0` first — a busy-server baseline can flip a near-tie token (R-144: pre-window baseline diverged at token 29 while canonical K=4 and K=16 both matched the valid historical chain bit-for-bit).

---

## 5. Known non-issues

Things that look alarming and are not. Each of these has cost someone time.

| Signal | Reality |
|---|---|
| Zero-byte `*.incomplete` files under `.cache/huggingface/download/` | Normal residue. The completion signal is `✅ Successfully downloaded` in the log, plus shard count and total bytes. |
| `Triton is installed but 0 active driver(s) found` during `--check` | Expected — `--check` runs CPU-only with no GPU in the container. |
| `SymmMemCommunicator: Device capability 12.0 not supported` | Expected on sm_120. vLLM falls back to PYNCCL. |
| `WARNING: gpu N power limit is 300 W, NOT 250 W — cap did not apply` | Known: `nvidia-smi -pl` needs interactive sudo. Non-fatal, less margin. |
| `max_parallel_loading_workers is currently not supported and will be ignored` | Non-fatal, **but** a real gate is silently off (§2). |
| `ras-mc-ctl --summary` showing thousands of CEs | Lifetime cumulative since 2026-08-21; 96 % landed in one historic burst. Use per-boot windows for attribution. |
| Client `400 Bad Request` on `/v1/chat/completions` (esp. after a context-length change) | Server-side request-contract validation, not a server bug: sglang rejects when `prompt_tokens + max_tokens > --context-length` (`max_completion_tokens is too large … at most N` / `Requested token count exceeds … maximum context length`), when `top_p` is outside (0,1], when `frequency/presence_penalty` is outside [-2,2], **or when `reasoning_effort` is not one of `low`/`medium`/`high`** (OpenWebUI's "Max" setting sends `max` → `Unsupported reasoning_effort='max' … Expected one of: low, medium, high`; set it to High or off — R-031-era diagnosis, all other params — model-name variants, temperature, `n`, `tools`, `stream_options`, content-parts — probed accepted). First instance: a client sized for GLM's native 1 M context hit the 8192 smoke cap (R-029, fixed by the 501025 serve). **Diagnose by reading `/v1/models` `max_model_len` and matching the client's context/max-tokens/reasoning-effort settings to it.** |
| `RuntimeError: KT shared-memory NUMA setup failed on at least one TP rank` (server exit 137 on a long prompt, host fine) | Not a NUMA-topology or capacity problem — it wraps a bare `OSError: libnuma.so.1: cannot open shared object file`: the layerwise-prefill CPU-expert path lazily dlopen's libnuma, and the image was missing `libnuma1`. Read the root `OSError` a few frames up before classifying as hardware/NUMA. Fix: `+libnuma1` in the image (R-030→R-031); gate: in-image `ctypes.CDLL("libnuma.so.1")` probe in `--check`. |
| `No MLA prefill backend supports this model; sparse MLA will use the top-k MQA path only` | Informational on GLM-5.3; not the failure. |
