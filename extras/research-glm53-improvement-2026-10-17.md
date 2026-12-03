# GLM-5.3-Flash Improvement Research — 2026-10-17

> Collated from two subagent deep-dives + live hardware probe.
> Purpose: identify concrete, P12-compliant ways to improve GLM-5.3-Flash throughput on pensive.
> Sources: `samuelcardillo/glm-5.3-flash-2x-rtx-pro-6000-blackwell`, `eugr/spark-vllm-docker#409`,
> NVIDIA model card (`nvidia/GLM-5.3-Flash-FP4-Local`), KTransformers docs/issues, live `lspci`/IOMMU probe.

---

## 1. P2P Root-Cause Diagnosis (this box, 2026-10-17)

### Topology (live, `lspci -tv`)

```
Root Complex 0000:00 (IOMMU ivhd3 at 00:00.2, IOMMU group 57)
├── 00:01.1 → [01] → GPU0 (00:01.0, RTX PRO 5000 72GB, dev 0x2bb3)
├── 00:02.0  (empty x16)
├── 00:03.0  (empty x16)
├── 00:04.0  (empty x16)
├── 00:05.0  (empty x16)
├── 00:07.0  (empty x16)
└── 00:08.0  (empty x16)

Root Complex 0000:80 (IOMMU ivhd1 at 80:00.2, IOMMU group 25)
├── 80:01.1 → [81] → GPU1 (80:01.0, RTX PRO 5000 72GB, dev 0x2bb3)
├── 80:01.0  (empty x16)
├── 80:02.0  (empty x16)
├── 80:03.0  (empty x16)
└── ...
```

**Key facts:**
- Single-socket EPYC 7663 (Milan, Zen 2), 1 NUMA node (NPS1).
- GPU0 under RC `0000:00`, GPU1 under RC `0000:80` — **different root complexes, different IOMMUs, different IOMMU groups (57 vs 25)**.
- No PCIe switch between them; no NVLink.
- `nvidia-smi topo -p2p r/w/wr` → **OK** (driver-level capability check passes).
- R-038 integrity probe: **data silently discarded** (all zeros) on both directions. `cudaDeviceCanAccessPeer` returns True but DMA doesn't arrive.
- `/proc/cmdline` has **no `iommu=pt`** → AMD-Vi runs in default Translated mode.
- ACS bits on root ports: **unreadable without root** (`Capabilities: <access denied>` at non-root).

### Classification

**This is a platform/firmware configuration issue, not a hard silicon limitation.**

Mechanism (inferred, consistent with all evidence):
1. GPU0 issues a P2P DMA write to GPU1's BAR address.
2. The TLP is trapped at GPU0's root port (ACS Request Redirect / Upstream Forwarding, standard on AMD server boards).
3. It reaches the IOMMU (ivhd3) in **Translated** mode.
4. The IOMMU has no peer-BAR mapping for the *target* device in the *requester's* IOMMU context → TLP is silently dropped (posted writes generate no completion; the GPU never sees an error).
5. Reading back from the "peer" BAR returns zeros (uninitialized/unmapped).

This matches the R-038 signature exactly: `canAccessPeer=True`, `topo -p2p` = OK (driver capability check only), but actual data transfers are all zeros.

### Fix attempts (require root + reboot — P11, user decision)

| Lever | What it does | Risk | Reversibility |
|-------|-------------|------|---------------|
| **`iommu=pt`** (kernel param) | Identity-maps all IOMMU domains; trapped TLPs pass through as physical addresses. Cross-RC P2P then routes via CPU data fabric (home-agent bounce, ~Gen4 x16 speed per GPU). | Low on a single-tenant box (no VM isolation lost). | Reboot without the flag. |
| **BIOS: disable ACS** (if available) | Removes the TLP trap at root ports; P2P TLPs flow directly through the PCIe crossbar without IOMMU interception. | Low. Some AMD boards expose "PCIe ACS" toggle. | BIOS change. |
| **BIOS: set IOMMU to disabled** | Eliminates IOMMU entirely. P2P TLPs pass through RC unimpeded. | Moderate: no DMA isolation. | BIOS change. |
| **`setpci` ACS disable at runtime** | `setpci -s 00:01.1 ECAP_ACS_CAP+0x06.w=0` (and 80:01.1). Non-persistent; lost on reboot. | Low, but needs to be in init script. | Trivial. |

**Expected outcome if P2P works after fix:** NCCL all-reduce over direct PCIe (Gen4 x16 ≈ 25 GB/s theoretical per direction, realistically 12–20 GB/s effective). This would eliminate the ~20-25 ms/round comm floor and the 104 host-bounce all-reduces. vLLM TP2 decode would jump from ~2.5 tok/s to perhaps 15-25 tok/s (comparable to what b12x achieves on similar topologies with PCIe all-reduce).

**If P2P still fails after `iommu=pt` + ACS disable:** it's a firmware/fabric limitation of this specific board (the H12D-8D or equivalent may not route cross-RC P2P TLPs through the data fabric). In that case P2P is a **hardware platform limitation** and the workarounds are:
- Use the b12x PCIe all-reduce (one-shot/two-shot through pinned host memory, bypasses NCCL's P2P assumption).
- Stay on the KT CPU-expert path (single GPU, no P2P needed).
- Accept the host-bounce comm floor.

### Does a 3rd 72 GB GPU help with P2P?

**No — P2P is pairwise and determined by the PCIe fabric path between two specific devices.** Adding a 3rd card doesn't create a P2P link between the existing GPU0↔GPU1 pair.

**However**, if the 3rd GPU is installed in a slot under the **same root complex** as GPU0 (RC 0000:00 has 7 empty x16 slots: 00:02.0, 00:03.0, 00:04.0, 00:05.0, 00:07.0, 00:08.0), it would share GPU0's IOMMU domain. P2P between GPU0 and the new GPU *might* work even if cross-RC GPU0↔GPU1 doesn't — but it still depends on IOMMU mode + ACS. It's a **necessary but not sufficient** improvement.

### Does a 3rd GPU help GLM-5.3-Flash serving?

| Scenario | Feasibility |
|----------|-------------|
| TP3 (all 3 GPUs) | ❌ 64 attention heads / 3 = not integer. vLLM requires even split. |
| TP2 (GPU0+GPU1) + GPU3 idle | Same as today. No improvement. |
| TP2 (GPU0+GPU3, same RC) + GPU1 idle | If P2P works on same-RC pair, this could be faster than cross-RC TP2. But still 190.5 GiB / 2 = 95 GiB/GPU > 72 GB → still needs offload. |
| 3-GPU EP (expert parallelism) | Not supported as a standalone mode; EP is within TP. |
| Run 2 model instances (1 per GPU pair) | Model doesn't fit on 1 GPU (190.5 GiB > 72 GB). |
| KT path: 3rd GPU for attention while CPU does experts | KT uses 1 GPU for attention; a 3rd GPU doesn't help the CPU-GEMM bottleneck. |

**Bottom line:** A 3rd GPU gives +72 GB VRAM total (216 GB → enough to hold 190.5 GiB NVFP4 fully in VRAM), but vLLM can't exploit 3 GPUs for this model's attention shape. It's useful for running a **second model** alongside, not for speeding up GLM-5.3-Flash.

---

## 2. What the Two References Say

### 2a. samuelcardillo / tpurtell (b12x/SparkInfer stack)

- **What it is:** A safety-hardened wrapper around `tpurtell/glm-5.3-flash-ext3-2x-rtx` v0.6 — a custom vLLM fork with B12x/SparkInfer kernels.
- **Hardware:** 2× RTX PRO 6000 96 GB (sm_120a), working P2P.
- **Quant:** EXL3 4-bit (K3), 127 GiB → fits fully in 2×96 GB, **no CPU offload**.
- **Spec decode:** DFlash2 (CC-BY-NC-ND, P12-blocked).
- **Measured:** 179 tok/s (C1) → 1045 tok/s (C16). Prefill 4000+ tok/s.
- **P12 status:** ❌ EXL3 quant (third-party) + DFlash2 (CC-BY-NC-ND) + community image. **Cannot use directly.**
- **Portable elements (Apache-2.0):**
  - `B12X_MLA_SPARSE` attention backend (now in `flashinfer/experimental/b12x/`, merged via PR #5767)
  - PCIe one-shot all-reduce (`VLLM_ENABLE_PCIE_ALLREDUCE=1`, `VLLM_PCIE_ALLREDUCE_BACKEND=b12x`)
  - Per-layer MLA ownership (`GLM53_MLA_OWNERS=split:25`)
  - Compact 528-byte NoPE KV record
  - `fp8_ds_mla` KV cache dtype
  - Full `VLLM_GLM53_*` tuning env vars

### 2b. eugr/spark-vllm-docker #409 + NVIDIA RTX PRO 6000 recipe

- **What it is:** Unresolved bug (b12x sparse-MLA indexer hang on GB10/sm_121a) + the **NVIDIA official RTX PRO 6000 launch recipe** for `nvidia/GLM-5.3-Flash-FP4-Local`.
- **Key finding:** NVIDIA published `nvidia/GLM-5.3-Flash-FP4-Local` (2026-10-05) — 166 GiB, ModelOpt NVFP4 QAD, validated on **2× RTX PRO 6000 sm_120a**. P12-clean (vendor-published).
- **NVIDIA's RTX PRO 6000 recipe** (the reference config for our hardware class):
  - `--attention-backend B12X --moe-backend b12x --linear-backend b12x`
  - `--kv-cache-dtype fp8` (fp8_ds_mla internally)
  - `--decode-context-parallel-size 2` (splits KV across GPUs, host-RAM bounce, no P2P needed)
  - `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`
  - `--max-num-seqs 8`, `--max-num-batched-tokens 4096`
  - `--max-cudagraph-capture-size 32`, `--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'`
  - `VLLM_ENABLE_PCIE_ALLREDUCE=1`, `VLLM_PCIE_ALLREDUCE_BACKEND=b12x`
  - `NCCL_P2P_LEVEL=SYS`, `NCCL_IB_DISABLE=1`
  - `VLLM_GLM53_MTP_DRAFT_HEAD=bf16`, `VLLM_GLM53_KDA_GATE_SIDE_STREAM=1`
  - `--gpu-memory-utilization 0.985` (works on 96 GB cards; NOT for our 72 GB)
  - Measured: ~31 tok/s at 0-4K ctx (clock-capped 1700 MHz)
- **Three b12x bugs documented** (#352, #404, #409): sm_120 kernel dispatched on sm_121a, multi-stream GEMM deadlock, JIT-in-flight OOM on unified memory.

### New asset: `nvidia/GLM-5.3-Flash-FP4-Local`

- 166 GiB (vs our current 190.5 GiB NVFP4)
- "Compressed scales" format (lossless, smaller)
- Requires `modelopt_mixed` loader + b12x stack
- Validated on 2× RTX PRO 6000 (sm_120a) — our exact hardware class
- P12-clean (NVIDIA vendor-published)
- **Not on disk yet** (would need ~166 GiB download; egress to Xet was blocked as of 10-12)

---

## 3. Ranked Improvement Levers for Pensive

### Tier 0 — Restore baseline (immediate, low risk)

| # | Action | Expected | Effort |
|---|--------|----------|--------|
| 0.1 | Rebuild `pensive/glm53-kt:latest` from `recipe/Dockerfile.glm53-kt` (optionally bump to ktransformers 0.7.2) | Restores 5.81 tok/s KT path | ~30 min build + 30-60 min load |
| 0.2 | `--smoke` → `--serve` to re-establish full-ctx serving | Back to 501025 ctx, 5.81 tok/s | 30-60 min |

### Tier 1 — vLLM NVFP4 MTP (untried, high upside, P12-clean)

| # | Action | Expected | Effort | Risk |
|---|--------|----------|--------|------|
| 1.1 | `SPEC_CONFIG='{"method":"mtp","num_speculative_tokens":2}'` on existing NoPE-ported image | 2.4→~5-7 tok/s (P10: 2-3× on comm-bound box, per Qwen precedent) | 1 env var + 25 min dummy + 20 min load | Medium: MTP+eager interaction untested; K=5 crashed on Qwen sibling (use K=2) |
| 1.2 | `VLLM_GLM53_MTP_DRAFT_HEAD=bf16` | +5-15% acceptance | 1 env var | Low |
| 1.3 | `VLLM_GLM53_KDA_GATE_SIDE_STREAM=1` | +5-10% (overlap KDA gate) | 1 env var | Low |
| 1.4 | `VLLM_GLM53_L2_PREFETCH=1` | +5% | 1 env var | Low |

**Why this is attractive:** No new image needed (image already exists). 190 GiB load (vs 305 GiB for KT). If MTP works on the NoPE kernel, we get ~6-7 tok/s with less RAM and faster loads than KT.

### Tier 2 — KT path tuning (after Tier 0)

| # | Action | Expected | Effort |
|---|--------|----------|--------|
| 2.1 | `KT_THREADPOOL` 4→8→16 sweep (single-NUMA now) | +10-30% (P10: better DRAM BW utilisation) | 1 env var each |
| 2.2 | `KT_NUM_GPU_EXPERTS=32` (short prompts ≤2048 tok) | +20-40% for short prompts | 1 env var |
| 2.3 | `KT_METHOD=MOE_INT8` + AMD BLIS source build | +30-80% (P10: BLIS hand-tuned for Zen 3, much closer to DRAM ceiling) | High: source build + weight conversion |

### Tier 3 — b12x stack port (large project, 2-4 weeks)

Port `flashinfer/experimental/b12x` + LIL vLLM model code into our own image:
- `--attention-backend B12X --moe-backend b12x --linear-backend b12x`
- `--kv-cache-dtype fp8` (fp8_ds_mla)
- `VLLM_ENABLE_PCIE_ALLREDUCE=1` (replaces NCCL host-bounce)
- `--decode-context-parallel-size 2` (host-RAM KV split, no P2P needed)
- Per-layer MLA ownership (v0.8.0)
- Could reach 15-30 tok/s if PCIe all-reduce works on our topology
- **P12 status:** P12-permitted if built from official vLLM + Apache-2.0 b12x/FlashInfer + ported model code (same pattern as our existing NoPE-ported image). Do NOT use community images directly.

### Tier 4 — Structural (user decision needed)

| Lever | Action | Impact |
|-------|--------|--------|
| `iommu=pt` | Add to kernel cmdline + reboot. Re-run P2P integrity probe. If P2P works: `NCCL_P2P_DISABLE=0` + `CUSTOM_ALL_REDUCE=1` → eliminates 20-25 ms comm floor. | **Potentially 3-5× on vLLM path** |
| BIOS ACS disable | If `iommu=pt` alone doesn't fix P2P. Needs physical/BIOS access. | Same as above |
| 3rd GPU on RC 0000:00 | If P2P works same-RC: enables TP2 on (GPU0+GPU3) with working P2P. Still needs offload (190.5/2 > 72 GB). | Modest |

---

## 4. What NOT to Chase (research-informed dead ends)

| Idea | Why not |
|------|---------|
| AVX2 FP8 dequant LUT→arithmetic (KT #2245) | Measured no whole-model gain on Zen 3 (2.87→2.82 tok/s). |
| EXL3 4-bit quant (127 GiB, no offload) | P12 violation (third-party `wrldsuksgo2mars`). Also needs 96 GB cards. |
| DFlash2 draft model | CC-BY-NC-ND 4.0. P12 violation. Use native MTP instead. |
| `local-inference-lab/GLM-5.3-Flash-NVFP4-Spark` | P12 violation (community quant). |
| DCP2 on v0.6 b12x | Requires working P2P for cross-GPU KV. Our P2P is broken. |
| `--kv-cache-dtype fp8` on current NoPE-ported image | Kernel is bf16-KV-only. Needs b12x backend. |
| TP3 with 3rd GPU | 64 attention heads / 3 = not integer. vLLM requires even split. |
| 1M context on 2×72 GB | 166-190 GiB weights + KV > 144 GB. Doesn't fit. |
| `NCCL_P2P_DISABLE=0` without fixing IOMMU/ACS | R-038 proved: silent data corruption. Will hang or produce garbage. |

---

## 5. 3rd GPU Analysis

**Does it fix P2P?** No. P2P is a pairwise property of the PCIe fabric between two specific devices. Adding a 3rd card doesn't create a P2P path between GPU0↔GPU1.

**Does it help GLM-5.3-Flash specifically?**

- Total VRAM: 216 GB → 190.5 GiB NVFP4 fits without offload (216 − 190.5 = 25.5 GB for KV/acts).
- BUT: TP3 requires 64 heads / 3 = 21.33 → **not integer, vLLM rejects**.
- TP2 + 3rd GPU idle: same as today (no improvement).
- TP2 on GPU0+GPU3 (same RC 0000:00, if P2P works there): still 95 GiB/GPU > 72 GB → still needs offload. Marginal.
- **Realistic use for 3rd GPU:** run a second model (e.g., Qwen3.8-27B for routing/summarization) on GPU2, or use as a "warm spare" for the KT path if GPU0 fails.

**If placed on RC 0000:00 (slots 00:02.0 through 00:08.0):** shares GPU0's IOMMU domain. P2P with GPU0 *might* work (still needs `iommu=pt` or ACS off), but this is untested.

---

## 6. Recommended Action Sequence

1. **Now (this session):** Write this doc. Try MTP K=2 on the vLLM NVFP4 path (Stage-3 increment, `--dummy` first, then `--serve`).
2. **In parallel (background):** Rebuild `pensive/glm53-kt:latest` (Dockerfile exists, ~30 min build).
3. **Next session:** KT `--smoke` → `--serve` to restore 5.81 tok/s baseline.
4. **After baseline restored:** KT threadpool sweep (single-NUMA topology), then MOE_INT8+BLIS A/B.
5. **User decision (P11):** `iommu=pt` reboot to test if P2P can be revived. If yes → massive vLLM throughput unlock.
6. **If P2P stays dead and user wants max throughput:** b12x port (Tier 3, 2-4 weeks).
7. **3rd GPU:** install on RC 0000:00 if/when P2P is fixed (enables same-RC TP2 with working P2P). Otherwise use for a second model.

---

## 7. Source URLs

1. https://github.com/samuelcardillo/glm-5.3-flash-2x-rtx-pro-6000-blackwell
2. https://github.com/eugr/spark-vllm-docker/issues/409
3. https://github.com/eugr/spark-vllm-docker/issues/352
4. https://github.com/eugr/spark-vllm-docker/issues/404
5. https://github.com/kvcache-ai/ktransformers (PR #2173, issue #2245)
6. https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/kt-kernel/GLM-5.3-Flash-Tutorial.md
7. https://huggingface.co/nvidia/GLM-5.3-Flash-FP4-Local
8. https://huggingface.co/zai-org/GLM-5.3-Flash
9. https://github.com/local-inference-lab/vllm (B12x fork)
10. https://github.com/flashinfer-ai/flashinfer/pull/5767 (b12x merge)
11. https://github.com/canada-quant/vllm-glm53-flash-sm121
12. https://recipes.vllm.ai/zai-org/GLM-5.3-Flash
13. https://vllm.ai/blog/2026-09-08-glm53-part1-hybrid-sparse-offloading
14. https://www.datacamp.com/tutorial/ktransformers-tutorial
15. Live `lspci -tv`, `/proc/cmdline`, `/sys/class/iommu/`, `nvidia-smi topo -p2p` (2026-10-17)
