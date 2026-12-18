#!/usr/bin/env python3
"""P2.2 self-test: exact DeepGEMM FP8xFP4 grouped GEMM + UVA vs index_select staging.

Run inside vllm/vllm-openai:nightly on a free GPU:

  docker run --rm --gpus all --ipc host --network none \
    -v "$PWD/recipe/experiments:/work:ro" \
    --entrypoint python3 vllm/vllm-openai:nightly \
    /work/p2_staging_selftest.py --gpu 0

Builds synthetic weights in the exact vLLM DeepSeek-V4.1 TP2 shapes:
  w1 [384, 2304, 2560] u8 (FP4-packed), w1_scale transformed via
  deepgemm_post_process_weight_scale_block, w2 [384, 5120, 576] u8, w2_scale.
Then:
  1. runs the exact DeepGEMM grouped GEMM pair with weights in GPU HBM (baseline)
  2. runs the same with weights in pinned CPU memory via UVA views (offloaded path)
  3. stages then runs with torch.index_select on dim 0 (copy 6 active experts ->
     GPU staging, remap topk_ids to 0..5) -- checks bitwise/numeric equality with
     (2) and measures copy + GEMM time
Also times the 4 index_select copies alone (UVA -> GPU) to report GB/s.
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch


W1_SHAPE = (384, 2304, 2560)
W1S_SHAPE = (384, 2304, 160)
W2_SHAPE = (384, 5120, 576)
W2S_SHAPE = (384, 5120, 36)
ACTIVE_IDS = [0, 17, 63, 128, 255, 383]
TOPK = 6


def timed(fn, reps=20, warmup=3, stream=None):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        starts[i].record(stream)
        fn()
        ends[i].record(stream)
    torch.cuda.synchronize()
    ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return {
        "median_ms": statistics.median(ms),
        "mean_ms": statistics.mean(ms),
        "min_ms": min(ms),
        "max_ms": max(ms),
        "n": reps,
    }


def fill_expert_pattern(t, base_mod=251):
    # cheap expert-distinct byte content, touch all pages
    for e in range(t.shape[0]):
        t[e].fill_((e * 37 + base_mod) % 256)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.cuda.set_device(args.gpu)
    dev = torch.device(f"cuda:{args.gpu}")
    print(f"GPU {args.gpu}: {torch.cuda.get_device_name(args.gpu)}", flush=True)

    from vllm.utils.deep_gemm import (
        get_mk_alignment_for_contiguous_layout,
        m_grouped_fp8_fp4_gemm_nt_contiguous,
    )
    from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
        deepgemm_moe_permute,
    )
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        deepgemm_post_process_weight_scale_block,
    )
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    R = {
        "gpu": args.gpu,
        "device": torch.cuda.get_device_name(args.gpu),
        "results": {},
    }

    print("building expert-distinct host tensors...", flush=True)
    t0 = time.time()
    w1_cpu = torch.empty(W1_SHAPE, dtype=torch.uint8, pin_memory=True)
    w1s_u8_cpu = torch.empty(W1S_SHAPE, dtype=torch.uint8, pin_memory=True)
    w2_cpu = torch.empty(W2_SHAPE, dtype=torch.uint8, pin_memory=True)
    w2s_u8_cpu = torch.empty(W2S_SHAPE, dtype=torch.uint8, pin_memory=True)
    fill_expert_pattern(w1_cpu, 11)
    fill_expert_pattern(w1s_u8_cpu, 124)
    fill_expert_pattern(w2_cpu, 73)
    fill_expert_pattern(w2s_u8_cpu, 126)
    # keep scale exponents in a sane range (118..130) rather than arbitrary 0..255
    w1s_u8_cpu = (w1s_u8_cpu % 12 + 120).to(torch.uint8)
    w2s_u8_cpu = (w2s_u8_cpu % 12 + 120).to(torch.uint8)
    print(f"  done in {time.time()-t0:.1f}s", flush=True)

    # transform scales exactly as vLLM does at load time (needs GPU)
    print("transforming scales via deepgemm_post_process_weight_scale_block...", flush=True)
    w1s_t = deepgemm_post_process_weight_scale_block(
        ws=w1s_u8_cpu.to(dev),
        mn=2304,
        k=5120,
        quant_block_shape=(1, 32),
        num_groups=384,
    )
    w2s_t = deepgemm_post_process_weight_scale_block(
        ws=w2s_u8_cpu.to(dev),
        mn=5120,
        k=1152,  # UNPACKED GEMM2 K (moe_intermediate/rank); 36 blocks x 32 = 1152.
                 # (Fix 2026-12-18: was k=2304 -> DeepGEMM layout assert sf.size(-1)==36.)
        quant_block_shape=(1, 32),
        num_groups=384,
    )
    print(f"  w1_scale transformed: shape={tuple(w1s_t.shape)} dtype={w1s_t.dtype} "
          f"contig={w1s_t.is_contiguous()} device={w1s_t.device}", flush=True)
    print(f"  w2_scale transformed: shape={tuple(w2s_t.shape)} dtype={w2s_t.dtype} "
          f"contig={w2s_t.is_contiguous()} device={w2s_t.device}", flush=True)
    R["transformed_scale_meta"] = {
        "w1_scale": {"shape": list(w1s_t.shape), "dtype": str(w1s_t.dtype),
                     "contiguous": bool(w1s_t.is_contiguous())},
        "w2_scale": {"shape": list(w2s_t.shape), "dtype": str(w2s_t.dtype),
                     "contiguous": bool(w2s_t.is_contiguous())},
    }
    assert w1s_t.shape[0] == 384 and w2s_t.shape[0] == 384, "scale group dim not E"

    # Recreate the offloaded (UVA) scale tensors: vLLM offloads the transformed
    # parameter to pinned CPU memory and uses a CUDA view of it.
    w1s_host = w1s_t.detach().cpu().pin_memory()
    w2s_host = w2s_t.detach().cpu().pin_memory()
    uva_w1 = get_accelerator_view_from_cpu_tensor(w1_cpu)
    uva_w1s = get_accelerator_view_from_cpu_tensor(w1s_host)
    uva_w2 = get_accelerator_view_from_cpu_tensor(w2_cpu)
    uva_w2s = get_accelerator_view_from_cpu_tensor(w2s_host)
    print(f"  UVA views: w1={uva_w1.device} ptr={hex(uva_w1.data_ptr())} "
          f"scale={uva_w1s.device}", flush=True)

    # GPU-resident copies for baseline
    gpu_w1 = torch.empty_like(w1_cpu, device=dev)
    gpu_w1.copy_(w1_cpu)
    gpu_w2 = torch.empty_like(w2_cpu, device=dev)
    gpu_w2.copy_(w2_cpu)
    gpu_w1s = w1s_t.detach().clone()
    gpu_w2s = w2s_t.detach().clone()

    # synthetic activations for a c=1 step routed to 6 distinct experts
    torch.manual_seed(0)
    topk_ids = torch.tensor([ACTIVE_IDS], dtype=torch.int32, device=dev)
    a1q = (torch.randn(1, 5120, device=dev) * 0.1).to(torch.float8_e4m3fn)
    a1q_scale = torch.full((1, 40), 0.01, dtype=torch.float32, device=dev)

    align = get_mk_alignment_for_contiguous_layout()
    print(f"  mk alignment={align}", flush=True)

    # Build the exact DeepGEMM inputs for the ORIGINAL (global-id) routing.
    def make_layout(ids, local_experts):
        aq_p, aq_s, grouped, inv_perm, align_used = deepgemm_moe_permute(
            aq=a1q,
            aq_scale=a1q_scale,
            topk_ids=ids,
            local_num_experts=local_experts,
            expert_map=None,
            expert_tokens_meta=None,
            use_psum_layout=False,
        )
        return aq_p, aq_s, grouped, inv_perm, align_used

    a1qp, a1qs, grouped_orig, inv_orig, align_used = make_layout(topk_ids, 384)
    print(f"  orig layout: a1q={tuple(a1qp.shape)} scale={tuple(a1qs.shape)} "
          f"grouped={tuple(grouped_orig.shape)} align_used={align_used} "
          f"active_ids={topk_ids.tolist()}", flush=True)
    M_sum = a1qp.shape[0]
    N = 2304
    K = 5120
    # residual/output buffers for GEMM1 (workspace dtype = bf16 in vLLM)
    mm1 = torch.empty((M_sum, N), dtype=torch.bfloat16, device=dev)

    def gemm1(w1, w1s):
        from vllm.utils.deep_gemm import m_grouped_fp8_fp4_gemm_nt_contiguous as f
        f(
            (a1qp, a1qs),
            (w1.view(torch.int8), w1s),
            mm1,
            grouped_orig,
            recipe_a=(1, 128),
            recipe_b=(1, 32),
        )

    # 1) HBM baseline
    t = timed(lambda: gemm1(gpu_w1, gpu_w1s), reps=args.reps)
    R["results"]["gemm1_gpu_hbm"] = t
    print(f"1) GEMM1 HBM baseline: {t['median_ms']:.4f} ms", flush=True)

    # 2) UVA zero-copy (the current offloaded path)
    t = timed(lambda: gemm1(uva_w1, uva_w1s), reps=args.reps)
    R["results"]["gemm1_uva"] = t
    print(f"2) GEMM1 UVA path: {t['median_ms']:.4f} ms", flush=True)
    mm1_uva = mm1.detach().clone()

    # 3) staged: index_select 6 experts into GPU buffers, remap ids to 0..5
    max_slots = 72
    st_w1 = torch.empty((max_slots,) + W1_SHAPE[1:], dtype=torch.uint8, device=dev)
    st_w2 = torch.empty((max_slots,) + W2_SHAPE[1:], dtype=torch.uint8, device=dev)

    def strided_stage(src):
        # Scale staging must reproduce the SOURCE's TMA-aligned N-major stride layout
        # (e.g. (E,N,K/128) strides (N*K/128, 1, N)) — contiguous buffers trip the
        # DeepGEMM layout assert (layout.hpp:124). Fix 2026-12-18 (matches the fork
        # patch run-2 fix; fork run 1 died on that assert).
        inner = tuple(src.stride()[1:])
        flat = torch.empty(max_slots * src.stride(0), dtype=src.dtype, device=dev)
        return flat.as_strided((max_slots,) + tuple(src.shape[1:]), (src.stride(0),) + inner)

    st_w1s = strided_stage(w1s_t)
    st_w2s = strided_stage(w2s_t)
    slots = TOPK
    ids_flat = topk_ids.reshape(-1)
    safe_ids = torch.clamp(ids_flat, min=0)
    local_ids = torch.arange(max_slots, dtype=torch.int32, device=dev)[:slots].view_as(topk_ids)

    def stage_copy():
        torch.index_select(uva_w1, 0, safe_ids, out=st_w1[:slots])
        torch.index_select(uva_w1s, 0, safe_ids, out=st_w1s[:slots])
        torch.index_select(uva_w2, 0, safe_ids, out=st_w2[:slots])
        torch.index_select(uva_w2s, 0, safe_ids, out=st_w2s[:slots])

    active_bytes = slots * (
        W1_SHAPE[1] * W1_SHAPE[2]
        + W2_SHAPE[1] * W2_SHAPE[2]
        + w1s_t.numel() // 384 * w1s_t.element_size()
        + w2s_t.numel() // 384 * w2s_t.element_size()
    )
    t = timed(stage_copy, reps=args.reps, warmup=3)
    t["bytes"] = active_bytes
    t["GBps"] = active_bytes / (t["median_ms"] / 1000.0) / 1e9
    R["results"]["index_select_stage_copy"] = t
    print(f"3) index_select staging copy ({slots} experts, {active_bytes/2**20:.2f} MiB): "
          f"{t['median_ms']:.4f} ms -> {t['GBps']:.2f} GB/s", flush=True)

    # Layout for local ids 0..5
    a1qp_l, a1qs_l, grouped_loc, inv_loc, align_loc = make_layout(local_ids, slots)
    print(f"  local layout: a1q={tuple(a1qp_l.shape)} grouped={tuple(grouped_loc.shape)} "
          f"align_used={align_loc}", flush=True)
    mm1_loc = torch.empty((a1qp_l.shape[0], N), dtype=torch.bfloat16, device=dev)

    def gemm1_local():
        from vllm.utils.deep_gemm import m_grouped_fp8_fp4_gemm_nt_contiguous as f
        f(
            (a1qp_l, a1qs_l),
            (st_w1[:slots].view(torch.int8), st_w1s[:slots]),
            mm1_loc,
            grouped_loc,
            recipe_a=(1, 128),
            recipe_b=(1, 32),
        )

    t = timed(gemm1_local, reps=args.reps)
    R["results"]["gemm1_local_staged"] = t
    print(f"   GEMM1 on staged weights: {t['median_ms']:.4f} ms", flush=True)

    def staged_full():
        stage_copy()
        gemm1_local()

    t = timed(staged_full, reps=args.reps)
    R["results"]["gemm1_stage_plus_gemm"] = t
    print(f"   stage+GEMM1 total: {t['median_ms']:.4f} ms", flush=True)

    # compare outputs on valid token rows (inv_perm maps each slot to its padded row)
    idx_orig = inv_orig.reshape(-1).long()
    idx_loc = inv_loc.reshape(-1).long()
    u = mm1_uva.index_select(0, idx_orig)
    s = mm1_loc.index_select(0, idx_loc)
    diff = (s - u).abs()
    R["results"]["gemm1_compare"] = {
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "allclose_1e-2": bool(torch.allclose(s, u, atol=1e-2, rtol=1e-2)),
        "bitwise_equal": bool(torch.equal(s, u)),
        "uva_norm": float(u.abs().mean().item()),
        "staged_norm": float(s.abs().mean().item()),
        "M_sum_orig": int(a1qp.shape[0]),
        "M_sum_local": int(a1qp_l.shape[0]),
    }
    print(f"   compare GEMM1 valid rows: max_abs_diff={diff.max().item():.6g} "
          f"bitwise={torch.equal(s, u)} allclose={torch.allclose(s, u, atol=1e-2, rtol=1e-2)} "
          f"M_sum {a1qp.shape[0]} vs {a1qp_l.shape[0]}", flush=True)

    # ---------------- GEMM2 (down projection) ----------------
    # GEMM2 consumes GEMM1's padded activation rows directly (same grouped_layout):
    # input [M_sum, 1152] FP8 with scales [M_sum, 9] fp32, weights
    # w2 [E, 5120, 576], scales w2_scale, output [M_sum, 5120].
    # Place the same logical per-slot activation row at each layout's valid rows.
    torch.manual_seed(1)
    base_rows = (torch.randn(TOPK, 1152, device=dev) * 0.1).to(torch.float8_e4m3fn)
    a2q = torch.zeros((M_sum, 1152), dtype=torch.float8_e4m3fn, device=dev)
    a2q[idx_orig] = base_rows
    a2q_scale = torch.full((M_sum, 9), 0.01, dtype=torch.float32, device=dev)
    M_sum_l = a1qp_l.shape[0]
    a2qp_l = torch.zeros((M_sum_l, 1152), dtype=torch.float8_e4m3fn, device=dev)
    a2qp_l[idx_loc] = base_rows
    a2qs_l = torch.full((M_sum_l, 9), 0.01, dtype=torch.float32, device=dev)
    mm2_uva = torch.empty((M_sum, 5120), dtype=torch.bfloat16, device=dev)
    mm2_loc = torch.empty((M_sum_l, 5120), dtype=torch.bfloat16, device=dev)

    def gemm2_uva_fn():
        from vllm.utils.deep_gemm import m_grouped_fp8_fp4_gemm_nt_contiguous as f
        f(
            (a2q, a2q_scale),
            (uva_w2.view(torch.int8), uva_w2s),
            mm2_uva,
            grouped_orig,
            recipe_a=(1, 128),
            recipe_b=(1, 32),
        )

    def gemm2_loc_fn():
        from vllm.utils.deep_gemm import m_grouped_fp8_fp4_gemm_nt_contiguous as f
        f(
            (a2qp_l, a2qs_l),
            (st_w2[:slots].view(torch.int8), st_w2s[:slots]),
            mm2_loc,
            grouped_loc,
            recipe_a=(1, 128),
            recipe_b=(1, 32),
        )

    t = timed(gemm2_uva_fn, reps=args.reps)
    R["results"]["gemm2_uva"] = t
    print(f"4) GEMM2 UVA path: {t['median_ms']:.4f} ms", flush=True)
    t = timed(gemm2_loc_fn, reps=args.reps)
    R["results"]["gemm2_local_staged"] = t
    print(f"   GEMM2 on staged weights: {t['median_ms']:.4f} ms", flush=True)

    u2 = mm2_uva.index_select(0, idx_orig)
    s2 = mm2_loc.index_select(0, idx_loc)
    d2 = (s2 - u2).abs()
    R["results"]["gemm2_compare"] = {
        "max_abs_diff": float(d2.max().item()),
        "mean_abs_diff": float(d2.mean().item()),
        "allclose_1e-2": bool(torch.allclose(s2, u2, atol=1e-2, rtol=1e-2)),
        "bitwise_equal": bool(torch.equal(s2, u2)),
        "uva_norm": float(u2.abs().mean().item()),
        "staged_norm": float(s2.abs().mean().item()),
    }
    print(f"   compare GEMM2 valid rows: max_abs_diff={d2.max().item():.6g} "
          f"bitwise={torch.equal(s2, u2)} allclose={torch.allclose(s2, u2, atol=1e-2, rtol=1e-2)}",
          flush=True)

    out = args.out or f"/var/tmp/p2-staging-selftest-gpu{args.gpu}.json"
    with open(out, "w") as f:
        json.dump(R, f, indent=2)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
