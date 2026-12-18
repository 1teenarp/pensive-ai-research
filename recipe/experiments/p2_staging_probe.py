#!/usr/bin/env python3
"""P2 probe: isolate where the fp8_fp4 grouped GEMM pipeline trips (Xid 43 / cuBLASLt 3).

Stages, each followed by torch.cuda.synchronize():
  A. plain torch matmul sanity
  B. scale transform (deepgemm_post_process_weight_scale_block) for a TINY model
  C. tiny grouped fp8_fp4 GEMM (E=2 experts, 1 token, M_sum=128)  <- first deep_gemm runtime init
  D. full selftest-shaped GEMM1 (E=384, 6 experts, M_sum=768)
  E. repeat D with UVA host-mapped weights (the offloaded path)

Run: docker run --rm --gpus all --ipc host --network none --security-opt seccomp=unconfined \
       -v <repo>/recipe/experiments:/work:ro --entrypoint python3 vllm/vllm-openai:nightly \
       /work/p2_staging_probe.py --gpu 0
"""
import argparse
import sys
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    torch.cuda.set_device(args.gpu)
    dev = torch.device(f"cuda:{args.gpu}")
    print(f"GPU {args.gpu}: {torch.cuda.get_device_name(args.gpu)} cap={torch.cuda.get_device_capability(dev)}", flush=True)

    from vllm.utils.deep_gemm import (
        get_mk_alignment_for_contiguous_layout,
        m_grouped_fp8_fp4_gemm_nt_contiguous,
    )
    from vllm.model_executor.layers.fused_moe.deep_gemm_utils import deepgemm_moe_permute
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        deepgemm_post_process_weight_scale_block,
    )

    # ---- A. plain torch matmul
    @stage("A-torch-matmul")
    def a():
        x = torch.randn(256, 256, device=dev)
        w = torch.randn(256, 256, device=dev)
        return (x @ w).sum().item()
    a()

    # ---- B. tiny scale transform
    @stage("B-tiny-scale-transform")
    def b():
        ws = torch.full((2, 2304, 160), 124, dtype=torch.uint8, device=dev)
        t = deepgemm_post_process_weight_scale_block(
            ws=ws, mn=2304, k=5120, quant_block_shape=(1, 32), num_groups=2)
        print(f"   transformed: shape={tuple(t.shape)} dtype={t.dtype} contig={t.is_contiguous()} "
              f"stride={t.stride()}", flush=True)
        return t
    w1s_tiny = b()

    # ---- C. tiny grouped fp8_fp4 GEMM (first deep_gemm runtime init / cublasLtCreate)
    @stage("C-tiny-grouped-gemm")
    def c():
        torch.manual_seed(0)
        w = torch.full((2, 2304, 2560), 0x22, dtype=torch.uint8, device=dev)
        topk_ids = torch.tensor([[0, 1]], dtype=torch.int32, device=dev)
        a1q = (torch.randn(1, 5120, device=dev) * 0.1).to(torch.float8_e4m3fn)
        a1q_scale = torch.full((1, 40), 0.01, dtype=torch.float32, device=dev)
        aq_p, aq_s, grouped, inv_perm, align_used = deepgemm_moe_permute(
            aq=a1q, aq_scale=a1q_scale, topk_ids=topk_ids,
            local_num_experts=2, expert_map=None, expert_tokens_meta=None,
            use_psum_layout=False)
        print(f"   permute: aq={tuple(aq_p.shape)} s={tuple(aq_s.shape)} {aq_s.dtype} "
              f"grouped={grouped.tolist()} align={align_used}", flush=True)
        mm1 = torch.empty((aq_p.shape[0], 2304), dtype=torch.bfloat16, device=dev)
        m_grouped_fp8_fp4_gemm_nt_contiguous(
            (aq_p, aq_s), (w.view(torch.int8), w1s_tiny), mm1, grouped,
            recipe_a=(1, 128), recipe_b=(1, 32))
        print(f"   mm1 rows: mean_abs={mm1.abs().mean().item():.4g}", flush=True)
    c()

    # ---- D. full selftest-shaped GEMM1 (HBM weights)
    @stage("D-full-gemm1-hbm")
    def d():
        torch.manual_seed(0)
        w1_cpu = torch.empty(W1_SHAPE, dtype=torch.uint8, pin_memory=True)
        for e in range(W1_SHAPE[0]):
            w1_cpu[e].fill_((e * 37 + 11) % 256)
        w1s_u8 = torch.full(W1S_SHAPE, 124, dtype=torch.uint8, pin_memory=True)
        w1s_t = deepgemm_post_process_weight_scale_block(
            ws=w1s_u8.to(dev), mn=2304, k=5120, quant_block_shape=(1, 32), num_groups=384)
        print(f"   transformed: shape={tuple(w1s_t.shape)} dtype={w1s_t.dtype} "
              f"contig={w1s_t.is_contiguous()} stride={w1s_t.stride()}", flush=True)
        gpu_w1 = torch.empty_like(w1_cpu, device=dev)
        gpu_w1.copy_(w1_cpu)
        topk_ids = torch.tensor([[0, 17, 63, 128, 255, 383]], dtype=torch.int32, device=dev)
        a1q = (torch.randn(1, 5120, device=dev) * 0.1).to(torch.float8_e4m3fn)
        a1q_scale = torch.full((1, 40), 0.01, dtype=torch.float32, device=dev)
        a1qp, a1qs, grouped, inv_perm, align_used = deepgemm_moe_permute(
            aq=a1q, aq_scale=a1q_scale, topk_ids=topk_ids,
            local_num_experts=384, expert_map=None, expert_tokens_meta=None,
            use_psum_layout=False)
        print(f"   permute: aq={tuple(a1qp.shape)} s={tuple(a1qs.shape)} {a1qs.dtype} "
              f"grouped[:8]={grouped[:8].tolist()} align={align_used}", flush=True)
        mm1 = torch.empty((a1qp.shape[0], 2304), dtype=torch.bfloat16, device=dev)
        m_grouped_fp8_fp4_gemm_nt_contiguous(
            (a1qp, a1qs), (gpu_w1.view(torch.int8), w1s_t), mm1, grouped,
            recipe_a=(1, 128), recipe_b=(1, 32))
        print(f"   mm1 rows: mean_abs={mm1.abs().mean().item():.4g}", flush=True)
    d()

    # ---- E. same GEMM with UVA host-mapped weights (the offloaded path)
    @stage("E-full-gemm1-uva")
    def e():
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
        uva_w1 = get_accelerator_view_from_cpu_tensor(w1_cpu)
        uva_w1s = get_accelerator_view_from_cpu_tensor(w1s_t.detach().cpu().pin_memory())
        topk_ids = torch.tensor([[0, 17, 63, 128, 255, 383]], dtype=torch.int32, device=dev)
        a1q = (torch.randn(1, 5120, device=dev) * 0.1).to(torch.float8_e4m3fn)
        a1q_scale = torch.full((1, 40), 0.01, dtype=torch.float32, device=dev)
        a1qp, a1qs, grouped, inv_perm, align_used = deepgemm_moe_permute(
            aq=a1q, aq_scale=a1q_scale, topk_ids=topk_ids,
            local_num_experts=384, expert_map=None, expert_tokens_meta=None,
            use_psum_layout=False)
        mm1 = torch.empty((a1qp.shape[0], 2304), dtype=torch.bfloat16, device=dev)
        m_grouped_fp8_fp4_gemm_nt_contiguous(
            (a1qp, a1qs), (uva_w1.view(torch.int8), uva_w1s), mm1, grouped,
            recipe_a=(1, 128), recipe_b=(1, 32))
        print(f"   mm1 rows: mean_abs={mm1.abs().mean().item():.4g}", flush=True)
    e()

    print("ALL STAGES OK", flush=True)


if __name__ == "__main__":
    main()
