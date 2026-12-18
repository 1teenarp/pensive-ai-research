#!/usr/bin/env python3
"""P2.1 microbenchmark: H2D DMA path vs UVA zero-copy read path for DSV4.1 experts.

Run inside vllm/vllm-openai:nightly on a free GPU (never alongside the live serve):

  docker run --rm --gpus '"device=0"' --ipc host --network none \
    -v "$PWD":/work --entrypoint python3 vllm/vllm-openai:nightly \
    /work/recipe/experiments/p2_microbench.py --gpu 0 --out /work/.p2-mb-gpu0.json

Measures, on one GPU at a time:
  1. bulk contiguous pinned H2D (cudaMemcpyAsync via Tensor.copy_)
  2. the 56.5 MB active-expert-layer equivalent, contiguous vs 24 per-tensor expert slices
     (w1 5.625 MiB, w1_scale 0.352 MiB, w2 2.8125 MiB, w2_scale 0.176 MiB x 6 experts)
  3. UVA zero-copy GPU kernel reads of the same bytes (PyTorch reduction kernel; HBM baseline
     included) -- this is the path DeepGEMM's grouped GEMM uses on offloaded experts
  4. GPU D2D `.copy_` from a UVA view (in case runtime routes it differently)
  5. copy bandwidth with kernel launches interleaved on the same stream and concurrent on a
     side stream (does launch overlap cost copy throughput?)

Shapes mirror the live DeepseekV41 config at TP2 (hidden 5120, moe_intermediate 2304 ->
per-rank 1152, 384 experts, MXFP4 block 32, packed uint8 weights):
    w1_weight [384, 2304, 2560] u8 = 2,264,924,160 B
    w1_scale  [384, 2304,  160] u8 =   141,557,760 B
    w2_weight [384, 5120,  576] u8 = 1,132,462,080 B
    w2_scale  [384, 5120,   36] u8 =    70,778,880 B
  total 3.362 GiB/layer; 6 active experts -> ~53.9 MiB = 56.5 MB/layer.
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch


# Exact per-rank shapes observed in vllm/models/deepseek_v4*nvidia for DSV4.1 TP2
W1_SHAPE = (384, 2304, 2560)
W1S_SHAPE = (384, 2304, 160)
W2_SHAPE = (384, 5120, 576)
W2S_SHAPE = (384, 5120, 36)
ACTIVE_EXPERTS = 6
ACTIVE_IDS = [0, 17, 63, 128, 255, 383]


def timed(fn, reps=20, warmup=3, stream=None):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    t0 = time.perf_counter()
    for i in range(reps):
        starts[i].record(stream)
        fn()
        ends[i].record(stream)
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return {
        "median_ms": statistics.median(ms),
        "mean_ms": statistics.mean(ms),
        "min_ms": min(ms),
        "max_ms": max(ms),
        "wall_ms_per_rep": wall_ms / reps,
        "n": reps,
    }


def bw_gbs(nbytes, ms):
    return nbytes / (ms / 1000.0) / 1e9


def make_pinned(shape, name):
    t = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
    # touch every page so the host backing is resident before bandwidth timing
    flat = t.view(-1)
    step = 1 << 20  # 1 MiB stride
    flat[::step] = 1
    print(f"  pinned {name} {tuple(shape)} = {t.numel()/2**20:.1f} MiB", flush=True)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--skip-uva", action="store_true")
    args = ap.parse_args()

    torch.cuda.set_device(args.gpu)
    dev = torch.device(f"cuda:{args.gpu}")
    name = torch.cuda.get_device_name(args.gpu)
    props = torch.cuda.get_device_properties(args.gpu)
    print(f"GPU {args.gpu}: {name} cc={props.major}.{props.minor} "
          f"mem={props.total_memory/2**30:.1f} GiB", flush=True)

    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    results = {
        "gpu": args.gpu,
        "device_name": name,
        "compute_capability": f"{props.major}.{props.minor}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "results": {},
    }
    R = results["results"]

    # ---------------- allocate pinned host layer tensors ----------------
    print("allocating pinned host tensors (3.36 GiB layer)...", flush=True)
    w1 = make_pinned(W1_SHAPE, "w1")
    w1s = make_pinned(W1S_SHAPE, "w1_scale")
    w2 = make_pinned(W2_SHAPE, "w2")
    w2s = make_pinned(W2S_SHAPE, "w2_scale")
    layer_bytes = w1.numel() + w1s.numel() + w2.numel() + w2s.numel()
    active_bytes = ACTIVE_EXPERTS * (
        w1[0].numel() + w1s[0].numel() + w2[0].numel() + w2s[0].numel()
    )
    print(f"layer bytes={layer_bytes} active6 bytes={active_bytes} "
          f"({active_bytes/2**20:.2f} MiB)", flush=True)

    copy_stream = torch.cuda.Stream(device=dev)
    compute_stream = torch.cuda.Stream(device=dev)

    # single contiguous active-size pinned source (56.5 MB); also used for
    # packed-chunk and interleave tests below
    packed_src = torch.empty(active_bytes, dtype=torch.uint8, pin_memory=True)
    packed_src.view(-1)[::1 << 20] = 1

    # ---------------- 1. bulk contiguous pinned H2D ----------------
    print("1) bulk pinned H2D copies", flush=True)
    bulk_1g = torch.empty(1 * 1024**3, dtype=torch.uint8, pin_memory=True)
    bulk_1g.view(-1)[::1 << 20] = 1
    for label, src in [("56.5MB_src", packed_src), ("1GiB_src", bulk_1g)]:
        dst = torch.empty_like(src, device=dev)
        nbytes = src.numel()
        with torch.cuda.stream(copy_stream):
            t = timed(lambda: dst.copy_(src, non_blocking=True),
                      reps=args.reps if nbytes < 2**30 else 10,
                      stream=copy_stream)
        t["GBps_median"] = bw_gbs(nbytes, t["median_ms"])
        t["bytes"] = nbytes
        R[f"h2d_bulk_{label}"] = t
        print(f"  {label}: {t['median_ms']:.3f} ms -> {t['GBps_median']:.2f} GB/s", flush=True)
        del dst
    del bulk_1g

    # ---------------- 2. expert-slice H2D copies ----------------
    print("2) active-expert slice H2D copies (24 copies/layer)", flush=True)
    # destination buffers exactly the staged active set
    dw1 = [torch.empty_like(w1[0], device=dev) for _ in ACTIVE_IDS]
    dw1s = [torch.empty_like(w1s[0], device=dev) for _ in ACTIVE_IDS]
    dw2 = [torch.empty_like(w2[0], device=dev) for _ in ACTIVE_IDS]
    dw2s = [torch.empty_like(w2s[0], device=dev) for _ in ACTIVE_IDS]

    def copy_active_slices():
        for i, e in enumerate(ACTIVE_IDS):
            dw1[i].copy_(w1[e], non_blocking=True)
            dw1s[i].copy_(w1s[e], non_blocking=True)
            dw2[i].copy_(w2[e], non_blocking=True)
            dw2s[i].copy_(w2s[e], non_blocking=True)

    with torch.cuda.stream(copy_stream):
        t = timed(copy_active_slices, reps=args.reps, stream=copy_stream)
    t["GBps_median"] = bw_gbs(active_bytes, t["median_ms"])
    t["bytes"] = active_bytes
    R["h2d_expert_slices_24"] = t
    print(f"  24 slices: {t['median_ms']:.3f} ms -> {t['GBps_median']:.2f} GB/s "
          f"(wall/rep {t['wall_ms_per_rep']:.3f} ms)", flush=True)

    # packed-layout simulation: 6 contiguous 8.96 MiB chunks
    packed_dst = torch.empty_like(packed_src, device=dev)
    chunk = active_bytes // ACTIVE_EXPERTS
    chunks = [packed_src[i * chunk:(i + 1) * chunk] for i in range(ACTIVE_EXPERTS)]
    dchunks = [packed_dst[i * chunk:(i + 1) * chunk] for i in range(ACTIVE_EXPERTS)]

    def copy_packed_chunks():
        for i in range(ACTIVE_EXPERTS):
            dchunks[i].copy_(chunks[i], non_blocking=True)

    with torch.cuda.stream(copy_stream):
        t = timed(copy_packed_chunks, reps=args.reps, stream=copy_stream)
    t["GBps_median"] = bw_gbs(active_bytes, t["median_ms"])
    t["bytes"] = active_bytes
    R["h2d_packed_6_chunks"] = t
    print(f"  6 packed chunks: {t['median_ms']:.3f} ms -> {t['GBps_median']:.2f} GB/s",
          flush=True)

    # single contiguous active-size copy for comparison (use packed_src slice)
    one_src = packed_src[:active_bytes]
    one_dst = torch.empty_like(one_src, device=dev)
    with torch.cuda.stream(copy_stream):
        t = timed(lambda: one_dst.copy_(one_src, non_blocking=True),
                  reps=args.reps, stream=copy_stream)
    t["GBps_median"] = bw_gbs(active_bytes, t["median_ms"])
    t["bytes"] = active_bytes
    R["h2d_single_contiguous_active"] = t
    print(f"  1 contiguous active-size copy: {t['median_ms']:.3f} ms -> "
          f"{t['GBps_median']:.2f} GB/s", flush=True)

    # ---------------- 3. UVA zero-copy kernel reads ----------------
    if not args.skip_uva:
        print("3) UVA zero-copy kernel reads", flush=True)
        uva_w1 = get_accelerator_view_from_cpu_tensor(w1)
        uva_w1s = get_accelerator_view_from_cpu_tensor(w1s)
        uva_w2 = get_accelerator_view_from_cpu_tensor(w2)
        uva_w2s = get_accelerator_view_from_cpu_tensor(w2s)
        print(f"  uva w1 device={uva_w1.device} is_cuda={uva_w1.is_cuda} "
              f"dtype={uva_w1.dtype} ptr={hex(uva_w1.data_ptr())}", flush=True)

        # HBM baseline for the kernel itself: same bytes on a GPU tensor
        gpu_src = torch.ones(active_bytes, dtype=torch.uint8, device=dev)
        # view as int32 for vectorized loads
        def sum_i32(t):
            return t.view(torch.int32).sum()

        t = timed(lambda: sum_i32(gpu_src), reps=args.reps, stream=torch.cuda.current_stream())
        t["GBps_median"] = bw_gbs(active_bytes, t["median_ms"])
        t["bytes"] = active_bytes
        R["hbm_read_baseline_active"] = t
        print(f"  HBM read baseline active={active_bytes/2**20:.1f} MiB: "
              f"{t['median_ms']:.3f} ms -> {t['GBps_median']:.2f} GB/s", flush=True)
        del gpu_src

        # UVA contiguous slice of active bytes (packed_src is pinned host; make UVA view)
        # Reuse w1 first contiguous slice of 56.5MB? w1[0] is only 5.625MiB; use packed_src
        # but packed_src was allocated after w1, so make UVA view here.
        uva_packed = get_accelerator_view_from_cpu_tensor(packed_src)
        a = int(active_bytes)
        # make divisible by 4
        a4 = (a // 4) * 4
        uva_slice = uva_packed[:a4]
        t = timed(lambda: sum_i32(uva_slice), reps=args.reps)
        t["GBps_median"] = bw_gbs(a4, t["median_ms"])
        t["bytes"] = a4
        R["uva_read_contiguous_active"] = t
        print(f"  UVA contiguous active={a4/2**20:.1f} MiB: {t['median_ms']:.3f} ms -> "
              f"{t['GBps_median']:.2f} GB/s", flush=True)

        # UVA full layer read (3.36 GiB spread across the 4 tensors; sum each)
        def sum_layer_uva():
            s = sum_i32(uva_w1)
            s = s + sum_i32(uva_w1s)
            s = s + sum_i32(uva_w2)
            s = s + sum_i32(uva_w2s)
            return s

        t = timed(sum_layer_uva, reps=8, warmup=2)
        t["GBps_median"] = bw_gbs(layer_bytes, t["median_ms"])
        t["bytes"] = layer_bytes
        R["uva_read_full_layer"] = t
        print(f"  UVA full layer {layer_bytes/2**30:.2f} GiB: {t['median_ms']:.3f} ms -> "
              f"{t['GBps_median']:.2f} GB/s", flush=True)

        # UVA 6 active expert slices, separate kernel reads per tensor slice (24 reads)
        def sum_active_uva_slices():
            s = 0
            for e in ACTIVE_IDS:
                s = s + sum_i32(uva_w1[e])
                s = s + sum_i32(uva_w1s[e])
                s = s + sum_i32(uva_w2[e])
                s = s + sum_i32(uva_w2s[e])
            return s

        t = timed(sum_active_uva_slices, reps=args.reps)
        t["GBps_median"] = bw_gbs(active_bytes, t["median_ms"])
        t["bytes"] = active_bytes
        R["uva_read_expert_slices_24"] = t
        print(f"  UVA 24 expert slices: {t['median_ms']:.3f} ms -> "
              f"{t['GBps_median']:.2f} GB/s", flush=True)

        # ---------------- 4. GPU copy from UVA view ----------------
        print("4) GPU-side copy_ from UVA view", flush=True)
        try:
            uva_copy_dst = torch.empty_like(one_src, device=dev)
            with torch.cuda.stream(copy_stream):
                t = timed(lambda: uva_copy_dst.copy_(uva_slice, non_blocking=True),
                          reps=args.reps, stream=copy_stream)
            t["GBps_median"] = bw_gbs(a4, t["median_ms"])
            t["bytes"] = a4
            R["uva_copy_to_gpu_active"] = t
            print(f"  UVA copy_->GPU active: {t['median_ms']:.3f} ms -> "
                  f"{t['GBps_median']:.2f} GB/s", flush=True)
            del uva_copy_dst
        except Exception as e:  # noqa: BLE001
            R["uva_copy_to_gpu_active"] = {"error": repr(e)}
            print(f"  UVA copy_->GPU FAILED: {e!r}", flush=True)

        del uva_w1, uva_w1s, uva_w2, uva_w2s, uva_packed, uva_slice

    # ---------------- 5. interleaved and concurrent copies ----------------
    print("5) copy/kernel interleave & overlap", flush=True)
    # pick a GPU compute kernel that takes ~1ms: bf16 GEMM 2048x5120 @ 5120x2304
    A = torch.randn(2048, 5120, device=dev, dtype=torch.bfloat16)
    B = torch.randn(5120, 2304, device=dev, dtype=torch.bfloat16)
    t_compute = timed(lambda: torch.mm(A, B), reps=10)
    print(f"  dummy GEMM time: {t_compute['median_ms']:.3f} ms", flush=True)
    R["dummy_gemm"] = t_compute

    # 5a alternating copy (56.5MB) and GEMM on same stream; measure copy event alone
    C_out = torch.empty(2048, 2304, device=dev, dtype=torch.bfloat16)
    n_pairs = 10
    # warmup on copy_stream
    for _ in range(2):
        with torch.cuda.stream(copy_stream):
            one_dst.copy_(one_src, non_blocking=True)
            torch.mm(A, B, out=C_out)
    torch.cuda.synchronize()
    copy_ev = [[torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True)] for _ in range(n_pairs)]
    total_s = torch.cuda.Event(enable_timing=True)
    total_e = torch.cuda.Event(enable_timing=True)
    total_s.record(copy_stream)
    for i in range(n_pairs):
        with torch.cuda.stream(copy_stream):
            copy_ev[i][0].record(copy_stream)
            one_dst.copy_(one_src, non_blocking=True)
            copy_ev[i][1].record(copy_stream)
            torch.mm(A, B, out=C_out)
    total_e.record(copy_stream)
    torch.cuda.synchronize()
    copy_ms = statistics.median(s.elapsed_time(e) for s, e in copy_ev)
    pair_ms = total_s.elapsed_time(total_e) / n_pairs
    R["interleaved_same_stream"] = {
        "copy_median_ms": copy_ms,
        "copy_GBps": bw_gbs(active_bytes, copy_ms),
        "pair_ms_avg": pair_ms,
        "n_pairs": n_pairs,
    }
    print(f"  same-stream copy+GEMM: copy {copy_ms:.3f} ms "
          f"({bw_gbs(active_bytes, copy_ms):.2f} GB/s), pair {pair_ms:.3f} ms", flush=True)

    # 5b concurrent: copy on copy_stream while GEMM on compute_stream, repeated
    for _ in range(2):
        with torch.cuda.stream(copy_stream):
            one_dst.copy_(one_src, non_blocking=True)
        with torch.cuda.stream(compute_stream):
            torch.mm(A, B, out=C_out)
    torch.cuda.synchronize()
    cs_events = []
    for i in range(n_pairs):
        s_copy = torch.cuda.Event(enable_timing=True)
        e_copy = torch.cuda.Event(enable_timing=True)
        s_comp = torch.cuda.Event(enable_timing=True)
        e_comp = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        with torch.cuda.stream(copy_stream):
            s_copy.record(copy_stream)
            one_dst.copy_(one_src, non_blocking=True)
            e_copy.record(copy_stream)
        with torch.cuda.stream(compute_stream):
            s_comp.record(compute_stream)
            torch.mm(A, B, out=C_out)
            e_comp.record(compute_stream)
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        cs_events.append((
            s_copy.elapsed_time(e_copy),
            s_comp.elapsed_time(e_comp),
            wall_ms,
        ))
    copy_ms = statistics.median(x[0] for x in cs_events)
    comp_ms = statistics.median(x[1] for x in cs_events)
    wall_ms = statistics.median(x[2] for x in cs_events)
    R["concurrent_two_streams"] = {
        "copy_median_ms": copy_ms,
        "copy_GBps": bw_gbs(active_bytes, copy_ms),
        "gemm_median_ms": comp_ms,
        "wall_median_ms": wall_ms,
        "n_pairs": n_pairs,
    }
    print(f"  concurrent streams: copy {copy_ms:.3f} ms "
          f"({bw_gbs(active_bytes, copy_ms):.2f} GB/s), gemm {comp_ms:.3f} ms, "
          f"wall {wall_ms:.3f} ms", flush=True)

    out = args.out or f"/var/tmp/p2-microbench-gpu{args.gpu}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
