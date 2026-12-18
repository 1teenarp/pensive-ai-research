#!/usr/bin/env python3
"""P2 probe 3: launch the SERVER's exact cached fp8_fp4 GEMM config (E=384, M_sum=768,
N=2304, K=5120, BLOCK 128/128/128 stages=2 = cache entry a62c5d4b...) in a fresh container.

Decision-critical: if this faults, JIT kernel launches are broken host-wide right now and the
canonical restore (which launches these kernels at graph-capture/warmup) will hit the same wall.
If it passes, only fresh-compiled variants (probe's tiny config) fault.

Stages:
  A. transform w1_scale (E=384)                     [precompiled deep_gemm op]
  B. GEMM1 full shape, HBM weights, server config   [JIT, cache-hit]
  C. GEMM1 full shape, UVA host-mapped weights      [JIT, cache-hit, offloaded path]
  D. index_select staging copy timing (UVA->GPU)    [the P2 mechanism, no DeepGEMM]
"""
import argparse
import statistics
import sys
import time
import traceback

import torch

W1_SHAPE = (384, 2304, 2560)
W1S_SHAPE = (384, 2304, 160)


def stage(name):
    def deco(fn):
        def wrapped(*a, **k):
            print(f"== stage {name}: begin", flush=True)
            try:
                r = fn(*a, **k)
                torch.cuda.synchronize()
                print(f"== stage {name}: OK", flush=True)
                return r
            except Exception:
                torch.cuda.synchronize()
                print(f"== stage {name}: FAILED", flush=True)
                traceback.print_exc()
                sys.stdout.flush()
                raise
        return wrapped
    return deco


def timed(fn, reps=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return {"median_ms": statistics.median(ms), "mean_ms": statistics.mean(ms),
            "min_ms": min(ms), "max_ms": max(ms), "n": reps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    torch.cuda.set_device(args.gpu)
    dev = torch.device(f"cuda:{args.gpu}")
    print(f"GPU {args.gpu}: {torch.cuda.get_device_name(args.gpu)}", flush=True)

    from vllm.utils.deep_gemm import m_grouped_fp8_fp4_gemm_nt_contiguous
    from vllm.model_executor.layers.fused_moe.deep_gemm_utils import deepgemm_moe_permute
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        deepgemm_post_process_weight_scale_block,
    )

    print("building host tensors (E=384, expert-distinct bytes)...", flush=True)
    t0 = time.time()
    w1_cpu = torch.empty(W1_SHAPE, dtype=torch.uint8, pin_memory=True)
    w1s_u8 = torch.empty(W1S_SHAPE, dtype=torch.uint8, pin_memory=True)
    for e in range(W1_SHAPE[0]):
        w1_cpu[e].fill_((e * 37 + 11) % 256)
        w1s_u8[e].fill_((e * 13 + 120) % 12 + 120)
    print(f"  done in {time.time()-t0:.1f}s", flush=True)

    @stage("A-transform-e384")
    def a():
        w1s_t = deepgemm_post_process_weight_scale_block(
            ws=w1s_u8.to(dev), mn=2304, k=5120, quant_block_shape=(1, 32), num_groups=384)
        print(f"   transformed: {tuple(w1s_t.shape)} {w1s_t.dtype} contig={w1s_t.is_contiguous()}",
              flush=True)
        return w1s_t
    w1s_t = a()

    gpu_w1 = torch.empty_like(w1_cpu, device=dev)
    gpu_w1.copy_(w1_cpu)

    def make_gemm_call(w1, w1s):
        topk_ids = torch.tensor([[0, 17, 63, 128, 255, 383]], dtype=torch.int32, device=dev)
        a1q = (torch.randn(1, 5120, device=dev) * 0.1).to(torch.float8_e4m3fn)
        a1q_scale = torch.full((1, 40), 0.01, dtype=torch.float32, device=dev)
        a1qp, a1qs, grouped, inv_perm, align_used = deepgemm_moe_permute(
            aq=a1q, aq_scale=a1q_scale, topk_ids=topk_ids,
            local_num_experts=384, expert_map=None, expert_tokens_meta=None,
            use_psum_layout=False)
        mm1 = torch.empty((a1qp.shape[0], 2304), dtype=torch.bfloat16, device=dev)
        def call():
            m_grouped_fp8_fp4_gemm_nt_contiguous(
                (a1qp, a1qs), (w1.view(torch.int8), w1s), mm1, grouped,
                recipe_a=(1, 128), recipe_b=(1, 32))
        return call, mm1, a1qp, grouped, inv_perm

    # ---- B. server config, HBM weights
    @stage("B-gemm1-e384-hbm")
    def b():
        call, mm1, a1qp, grouped, inv_perm = make_gemm_call(gpu_w1, w1s_t)
        t = timed(call)
        print(f"   GEMM1 (server config, HBM): {t['median_ms']:.4f} ms "
              f"out_mean={mm1.abs().mean().item():.4g}", flush=True)
        return mm1, a1qp, grouped, inv_perm
    mm1_hbm, a1qp, grouped, inv_perm = b()

    # ---- C. UVA host-mapped weights
    @stage("C-gemm1-e384-uva")
    def c():
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
        uva_w1 = get_accelerator_view_from_cpu_tensor(w1_cpu)
        uva_w1s = get_accelerator_view_from_cpu_tensor(w1s_t.detach().cpu().pin_memory())
        call, mm1_uva, a1qp2, grouped2, inv_perm2 = make_gemm_call(uva_w1, uva_w1s)
        t = timed(call)
        print(f"   GEMM1 (server config, UVA): {t['median_ms']:.4f} ms "
              f"out_mean={mm1_uva.abs().mean().item():.4g}", flush=True)
        idx = inv_perm.reshape(-1).long()
        h = mm1_hbm.index_select(0, idx)
        u = mm1_uva.index_select(0, idx)
        d = (h - u).abs()
        print(f"   HBM vs UVA valid rows: max_abs_diff={d.max().item():.6g} "
              f"bitwise={torch.equal(h, u)}", flush=True)
    c()

    # ---- D. index_select staging copy (the P2 mechanism)
    @stage("D-index-select-staging")
    def d():
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
        uva_w1 = get_accelerator_view_from_cpu_tensor(w1_cpu)
        uva_w1s = get_accelerator_view_from_cpu_tensor(w1s_t.detach().cpu().pin_memory())
        ids = torch.tensor([0, 17, 63, 128, 255, 383], dtype=torch.int32, device=dev)
        st_w1 = torch.empty((6,) + W1_SHAPE[1:], dtype=torch.uint8, device=dev)
        st_w1s = torch.empty((6,) + tuple(w1s_t.shape[1:]), dtype=w1s_t.dtype, device=dev)
        def copy():
            torch.index_select(uva_w1, 0, ids, out=st_w1)
            torch.index_select(uva_w1s, 0, ids, out=st_w1s)
        t = timed(copy)
        nbytes = 6 * (w1_cpu[0].numel() + w1s_t[0].numel() * w1s_t.element_size())
        print(f"   index_select 6 experts ({nbytes/2**20:.2f} MiB): {t['median_ms']:.4f} ms "
              f"-> {nbytes / (t['median_ms']/1000) / 1e9:.2f} GB/s", flush=True)
        ok = bool(torch.equal(st_w1.view(torch.int8), gpu_w1[:6].view(torch.int8)))
        print(f"   staged w1 bitwise-equal HBM reference: {ok}", flush=True)
    d()

    print("ALL STAGES OK", flush=True)


if __name__ == "__main__":
    main()
