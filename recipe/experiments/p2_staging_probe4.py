#!/usr/bin/env python3
"""P2 probe 4: do OTHER deep_gemm JIT kernels launch, or is it all of them?

  A. plain fp8_gemm_nt (dense fp8 x fp8, JIT)         — small, valid shapes
  B. tf32_hc_prenorm_gemm (JIT, cached 12-15)         — the mHC kernel the server also uses
  C. m_grouped_fp8_gemm_nt_contiguous (fp8 x fp8, JIT)
Each stage synced; a failure marks the boundary of the breakage.
"""
import sys
import traceback

import torch


def stage(name, fatal=True):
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
                if fatal:
                    raise
                return None
        return wrapped
    return deco


def main():
    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    print(f"GPU 0: {torch.cuda.get_device_name(0)}", flush=True)

    from vllm.utils.deep_gemm import (
        fp8_gemm_nt,
        tf32_hc_prenorm_gemm,
        m_grouped_fp8_gemm_nt_contiguous,
    )

    # ---- A. plain dense fp8 GEMM
    @stage("A-fp8-gemm-nt", fatal=False)
    def a():
        torch.manual_seed(0)
        # fp8_gemm_nt((a, sa), (b, sb), d, recipe)
        M, N, K = 128, 7168, 512
        a_q = (torch.randn(M, K, device=dev) * 0.1).to(torch.float8_e4m3fn)
        a_s = torch.full((M, K // 128), 0.01, dtype=torch.float32, device=dev)
        b_q = (torch.randn(N, K, device=dev) * 0.1).to(torch.float8_e4m3fn)
        b_s = torch.full((N, K // 128), 0.01, dtype=torch.float32, device=dev)
        d = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
        fp8_gemm_nt((a_q, a_s), (b_q, b_s), d)
        print(f"   d mean={d.abs().mean().item():.4g}", flush=True)
    a()

    # ---- B. tf32 hc prenorm gemm
    @stage("B-tf32-hc-prenorm", fatal=False)
    def b():
        torch.manual_seed(0)
        # signature (from vllm usage): tf32_hc_prenorm_gemm(a, b, d) — probe shapes defensively
        import inspect
        print("   sig:", inspect.signature(tf32_hc_prenorm_gemm), flush=True)
        x = torch.randn(64, 256, device=dev, dtype=torch.float32)
        w = torch.randn(256, 256, device=dev, dtype=torch.float32)
        d = torch.empty(64, 256, device=dev, dtype=torch.float32)
        try:
            tf32_hc_prenorm_gemm(x, w, d)
        except TypeError:
            # some builds take (a, b, d, flags)
            tf32_hc_prenorm_gemm(x, w, d, 0)
        print(f"   d mean={d.abs().mean().item():.4g}", flush=True)
    b()

    # ---- C. grouped fp8 x fp8 contiguous
    @stage("C-m-grouped-fp8-contiguous", fatal=False)
    def c():
        torch.manual_seed(0)
        from vllm.model_executor.layers.fused_moe.deep_gemm_utils import deepgemm_moe_permute
        E, N, K = 8, 7168, 512
        w = (torch.randn(E, N, K, device=dev) * 0.1).to(torch.float8_e4m3fn)
        topk_ids = torch.tensor([[0, 3], [5, 7]], dtype=torch.int32, device=dev)
        a1q = (torch.randn(2, K, device=dev) * 0.1).to(torch.float8_e4m3fn)
        a1q_scale = torch.full((2, K // 128), 0.01, dtype=torch.float32, device=dev)
        aq_p, aq_s, grouped, inv_perm, align_used = deepgemm_moe_permute(
            aq=a1q, aq_scale=a1q_scale, topk_ids=topk_ids,
            local_num_experts=E, expert_map=None, expert_tokens_meta=None,
            use_psum_layout=False)
        mm1 = torch.empty((aq_p.shape[0], N), dtype=torch.bfloat16, device=dev)
        m_grouped_fp8_gemm_nt_contiguous((aq_p, aq_s), (w, None), mm1, grouped)
        print(f"   mm1 mean={mm1.abs().mean().item():.4g}", flush=True)
    c()

    print("ALL STAGES OK", flush=True)


if __name__ == "__main__":
    main()
