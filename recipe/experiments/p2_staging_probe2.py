#!/usr/bin/env python3
"""P2 probe 2: discriminate WHERE module loading breaks.

Stages (each synced):
  1. cuda-python driver API: cuModuleLoadData of a trivial PTX, cuKernelGetFunction, launch.
  2. cupy RawKernel (NVRTC, runtime API): trivial kernel launch.
  3. deep_gemm transform op (precompiled extension code path).
  4. deep_gemm tiny grouped fp8_fp4 GEMM (JIT compile+load path) — the known-failing control.

Run via p2_staging_probe2_run.sh.
"""
import argparse
import sys
import traceback

import torch

TRIVIAL_C = r"""
extern "C" __global__ void trivial(int* out) { out[threadIdx.x] = threadIdx.x; }
"""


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
    print(f"GPU {args.gpu}: {torch.cuda.get_device_name(args.gpu)}", flush=True)

    # ---- 1. driver API module load of NVRTC-compiled PTX
    @stage("1-driverapi-ptx-load")
    def s1():
        from cuda.bindings import nvrtc, driver as cu
        def chk(res, what):
            e, *rest = res
            assert e == cu.CUresult.CUDA_SUCCESS, f"{e} at {what} {rest}"
        chk(cu.cuInit(0), "cuInit")
        # NVRTC -> PTX
        e, prog = nvrtc.nvrtcCreateProgram(TRIVIAL_C.encode(), b"trivial.cu", 0, [], [])
        assert e == nvrtc.nvrtcResult.NVRTC_SUCCESS, e
        sm = "".join(f"--gpu-architecture=compute_{maj}{min_}" for maj, min_ in [torch.cuda.get_device_capability(args.gpu)])
        res = nvrtc.nvrtcCompileProgram(prog, 1, [sm.encode()])
        assert (res[0] if isinstance(res, tuple) else res) == nvrtc.nvrtcResult.NVRTC_SUCCESS, f"{res}"
        res_sz = nvrtc.nvrtcGetPTXSize(prog)
        sz = res_sz[-1] if isinstance(res_sz, tuple) else res_sz
        assert sz and sz > 0, f"PTX size query returned {res_sz}"
        try:
            buf = bytearray(int(sz))
            e = nvrtc.nvrtcGetPTX(prog, buf)
            ptx_bytes = bytes(buf)
        except TypeError:
            import ctypes
            buf = ctypes.create_string_buffer(int(sz))
            e = nvrtc.nvrtcGetPTX(prog, bytes(buf))
            ptx_bytes = buf.value
        print(f"   NVRTC PTX built ({len(ptx_bytes)} bytes, {sm})", flush=True)

        # Use torch's PRIMARY context (allocations made by torch are visible there);
        # do NOT create a private context.
        err, ctx = cu.cuCtxGetCurrent()
        chk((err, ctx), "cuCtxGetCurrent")
        if not ctx:
            err, ctx = cu.cuDevicePrimaryCtxRetain(cu.CUdevice(args.gpu))
            chk((err, ctx), "cuDevicePrimaryCtxRetain")
            err, = cu.cuCtxSetCurrent(ctx)
            chk((err,), "cuCtxSetCurrent")
        e, mod = cu.cuModuleLoadData(ptx_bytes)
        chk((e, mod), "cuModuleLoadData")
        e, fn = cu.cuModuleGetFunction(mod, b"trivial")
        chk((e, fn), "cuModuleGetFunction")
        out = torch.zeros(32, dtype=torch.int32, device=dev)
        import ctypes
        val = ctypes.c_void_p(out.data_ptr())
        param = ctypes.c_void_p(ctypes.addressof(val))
        params = (ctypes.c_void_p * 1)(param)
        res_l = cu.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, 0, params, 0)
        e = res_l[0] if isinstance(res_l, tuple) else res_l
        chk((e,), "cuLaunchKernel")
        torch.cuda.synchronize()
        print(f"   trivial PTX kernel launched, out[:4]={out[:4].tolist()}", flush=True)
    s1()

    # ---- 2. cupy RawKernel (NVRTC + runtime API)
    @stage("2-cupy-rawkernel")
    def s2():
        import cupy as cp
        with cp.cuda.Device(args.gpu):
            kern = cp.RawKernel(r"""
extern "C" __global__ void trivial2(float* x) { x[threadIdx.x] = threadIdx.x; }
""", "trivial2")
            x = cp.zeros(32, dtype=cp.float32)
            kern((1,), (32,), (x,))
            torch.cuda.synchronize()
            print(f"   cupy kernel ok, x[:4]={cp.asnumpy(x[:4])}", flush=True)
    s2()

    # ---- 3. deep_gemm transform (extension code path)
    @stage("3-deepgemm-transform")
    def s3():
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            deepgemm_post_process_weight_scale_block,
        )
        ws = torch.full((2, 2304, 160), 124, dtype=torch.uint8, device=dev)
        t = deepgemm_post_process_weight_scale_block(
            ws=ws, mn=2304, k=5120, quant_block_shape=(1, 32), num_groups=2)
        print(f"   transformed shape={tuple(t.shape)} dtype={t.dtype}", flush=True)
    s3()

    # ---- 4. deep_gemm tiny grouped GEMM (JIT path) — the failing control
    @stage("4-deepgemm-jit-gemm")
    def s4():
        from vllm.utils.deep_gemm import m_grouped_fp8_fp4_gemm_nt_contiguous
        from vllm.model_executor.layers.fused_moe.deep_gemm_utils import deepgemm_moe_permute
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            deepgemm_post_process_weight_scale_block,
        )
        w = torch.full((2, 2304, 2560), 0x22, dtype=torch.uint8, device=dev)
        ws = torch.full((2, 2304, 160), 124, dtype=torch.uint8, device=dev)
        w1s = deepgemm_post_process_weight_scale_block(
            ws=ws, mn=2304, k=5120, quant_block_shape=(1, 32), num_groups=2)
        topk_ids = torch.tensor([[0, 1]], dtype=torch.int32, device=dev)
        a1q = (torch.randn(1, 5120, device=dev) * 0.1).to(torch.float8_e4m3fn)
        a1q_scale = torch.full((1, 40), 0.01, dtype=torch.float32, device=dev)
        aq_p, aq_s, grouped, inv_perm, align_used = deepgemm_moe_permute(
            aq=a1q, aq_scale=a1q_scale, topk_ids=topk_ids,
            local_num_experts=2, expert_map=None, expert_tokens_meta=None,
            use_psum_layout=False)
        mm1 = torch.empty((aq_p.shape[0], 2304), dtype=torch.bfloat16, device=dev)
        m_grouped_fp8_fp4_gemm_nt_contiguous(
            (aq_p, aq_s), (w.view(torch.int8), w1s), mm1, grouped,
            recipe_a=(1, 128), recipe_b=(1, 32))
        print(f"   mm1 mean_abs={mm1.abs().mean().item():.4g}", flush=True)
    s4()

    print("ALL STAGES OK", flush=True)


if __name__ == "__main__":
    main()
