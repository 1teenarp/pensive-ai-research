#!/usr/bin/env python3
"""P2.2b copy-method microbenchmark (no DeepGEMM import -> safe in bare container).

Measures exact-shape UVA host -> GPU staging copy methods for one layer:
  w1  [384, 2304, 2560] uint8   (5.898 MB/expert)
  w1s [384, 2304,   40] int32, strides (92160, 1, 2304)  (368.6 KB/expert)
  w2  [384, 5120,  576] uint8   (2.949 MB/expert)
  w2s [384, 5120,    9] int32, strides (46080, 1, 5120)  (184.3 KB/expert)

Methods (for slots=6 c=1 and slots=72 c=12):
  stride    : torch.index_select on strided views (fork run-2 patch path)
  flat_i32  : index_select on int32 flattened contiguous expert rows
  flat_i64  : index_select on int64 flattened contiguous expert rows
  slice_ref : per-slice Tensor.copy_ (host knows ids; DMA reference, NOT graph-safe)
  bulk_ref  : one contiguous 56.4 MB copy_ (DMA ceiling reference)

Run inside vllm/vllm-openai:nightly on a free GPU:
  docker run --rm --gpus all --ipc host --network none \
    -v "$PWD/recipe/experiments:/work:ro" -v /var/tmp/p2-copybench:/out \
    --entrypoint python3 vllm/vllm-openai:nightly \
    /work/p2_copy_bench.py --gpu 0 --out /out/copybench-gpu0.json
"""
import argparse
import json
import statistics
import time

import torch


W1_SHAPE = (384, 2304, 2560)
W1S_SHAPE = (384, 2304, 40)
W1S_STRIDES = (92160, 1, 2304)
W2_SHAPE = (384, 5120, 576)
W2S_SHAPE = (384, 5120, 9)
W2S_STRIDES = (46080, 1, 5120)
MAX_SLOTS = 72


def timed(fn, reps=20, warmup=3):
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
    return {
        "median_ms": statistics.median(ms),
        "mean_ms": statistics.mean(ms),
        "min_ms": min(ms),
        "max_ms": max(ms),
        "n": reps,
    }


def make_source(dev, uva_view):
    # host pinned storage + a view with the model's exact dtype/strides
    w1 = torch.empty(W1_SHAPE, dtype=torch.uint8, pin_memory=True)
    w2 = torch.empty(W2_SHAPE, dtype=torch.uint8, pin_memory=True)
    w1s_flat = torch.empty(384 * 92160, dtype=torch.int32, pin_memory=True)
    w1s = w1s_flat.as_strided(W1S_SHAPE, W1S_STRIDES)
    w2s_flat = torch.empty(384 * 46080, dtype=torch.int32, pin_memory=True)
    w2s = w2s_flat.as_strided(W2S_SHAPE, W2S_STRIDES)
    # touch pages with expert-distinct bytes
    w1.fill_(0x22)
    w2.fill_(0x44)
    w1s_flat.fill_(127)
    w2s_flat.fill_(127)
    # UVA views
    u = {
        "w1": uva_view(w1),
        "w1s": uva_view(w1s),
        "w2": uva_view(w2),
        "w2s": uva_view(w2s),
    }
    return (w1, w1s, w2, w2s), u


def alloc_stage(dev, mode):
    """Returns (copy_fn_factory, bytes) where factory(src, ids, slots) -> fn."""
    out = {}
    # weights: source contiguous
    for name, shape, dt in (("w1", W1_SHAPE, torch.uint8), ("w2", W2_SHAPE, torch.uint8)):
        flat = torch.empty((MAX_SLOTS,) + shape[1:], dtype=dt, device=dev)
        out[name] = flat
    for name, shape, strides in (("w1s", W1S_SHAPE, W1S_STRIDES), ("w2s", W2S_SHAPE, W2S_STRIDES)):
        flat = torch.empty(MAX_SLOTS * strides[0], dtype=torch.int32, device=dev)
        out[name + "_flat"] = flat
        out[name] = flat.as_strided((MAX_SLOTS,) + shape[1:], (strides[0],) + strides[1:])
    total_bytes = (
        MAX_SLOTS * (W1_SHAPE[1] * W1_SHAPE[2] + W2_SHAPE[1] * W2_SHAPE[2])
        + MAX_SLOTS * 92160 * 4
        + MAX_SLOTS * 46080 * 4
    )
    return out, total_bytes


def active_bytes(slots):
    return slots * (
        W1_SHAPE[1] * W1_SHAPE[2]
        + W2_SHAPE[1] * W2_SHAPE[2]
        + 92160 * 4
        + 46080 * 4
    )


def flatten_rows(t):
    e = t.shape[0]
    numel = t[0].numel()
    s0 = t.stride(0)
    rows = t.as_strided((e, numel), (s0, 1))
    assert rows.is_contiguous(), (t.shape, t.stride(), rows.stride())
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.cuda.set_device(args.gpu)
    dev = torch.device(f"cuda:{args.gpu}")
    print(f"GPU {args.gpu}: {torch.cuda.get_device_name(args.gpu)}", flush=True)

    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    t0 = time.time()
    # For the bulk reference, use a separate contiguous 56.4 MB pinned tensor.
    bulk_bytes = active_bytes(6)
    bulk_host = torch.empty(bulk_bytes, dtype=torch.uint8, pin_memory=True)
    bulk_host.fill_(0x5A)
    bulk_gpu = torch.empty(bulk_bytes, dtype=torch.uint8, device=dev)
    _, u = make_source(dev, get_accelerator_view_from_cpu_tensor)
    bulk_uva = get_accelerator_view_from_cpu_tensor(bulk_host)
    print(f"sources ready in {time.time() - t0:.1f}s", flush=True)

    R = {
        "gpu": args.gpu,
        "device": torch.cuda.get_device_name(args.gpu),
        "results": {},
        "dtypes": {
            "w1": f"{u['w1'].dtype}/{u['w1'].element_size()} strides={u['w1'].stride()}",
            "w1s": f"{u['w1s'].dtype}/{u['w1s'].element_size()} strides={u['w1s'].stride()}",
            "w2": f"{u['w2'].dtype}/{u['w2'].element_size()} strides={u['w2'].stride()}",
            "w2s": f"{u['w2s'].dtype}/{u['w2s'].element_size()} strides={u['w2s'].stride()}",
        },
    }
    print(json.dumps(R["dtypes"], indent=2), flush=True)

    for slots in (6, 72):
        ids = torch.arange(slots, dtype=torch.int32, device=dev) % 384
        # representative random ids
        torch.manual_seed(7 + slots)
        ids = torch.randint(0, 384, (slots,), dtype=torch.int32, device=dev)
        nbytes = active_bytes(slots)
        stage, _ = alloc_stage(dev, "flat")

        # --- method: stride (fork run-2 path) ---
        st_w1 = torch.empty((MAX_SLOTS,) + W1_SHAPE[1:], dtype=torch.uint8, device=dev)
        st_w2 = torch.empty((MAX_SLOTS,) + W2_SHAPE[1:], dtype=torch.uint8, device=dev)
        st_w1s = torch.empty(MAX_SLOTS * W1S_STRIDES[0], dtype=torch.int32, device=dev)\
            .as_strided((MAX_SLOTS,) + W1S_SHAPE[1:], (W1S_STRIDES[0],) + W1S_STRIDES[1:])
        st_w2s = torch.empty(MAX_SLOTS * W2S_STRIDES[0], dtype=torch.int32, device=dev)\
            .as_strided((MAX_SLOTS,) + W2S_SHAPE[1:], (W2S_STRIDES[0],) + W2S_STRIDES[1:])

        def stride_copy():
            torch.index_select(u["w1"], 0, ids, out=st_w1[:slots])
            torch.index_select(u["w1s"], 0, ids, out=st_w1s[:slots])
            torch.index_select(u["w2"], 0, ids, out=st_w2[:slots])
            torch.index_select(u["w2s"], 0, ids, out=st_w2s[:slots])

        t = timed(stride_copy, reps=args.reps)
        t["bytes"] = nbytes
        t["GBps"] = nbytes / (t["median_ms"] / 1000) / 1e9
        R["results"][f"slots{slots}_stride"] = t
        print(f"slots={slots:2d} stride    : {t['median_ms']:.4f} ms -> {t['GBps']:.2f} GB/s", flush=True)

        # --- flat int32 / int64 ---
        for dt, label in ((torch.int32, "flat_i32"), (torch.int64, "flat_i64")):
            # destination vec views
            dst = {}
            for name in ("w1", "w2"):
                src = u[name]
                rows = flatten_rows(src)
                rows_v = rows.view(dt)
                flat = torch.empty((MAX_SLOTS,) + tuple(rows_v.shape[1:]), dtype=dt, device=dev)
                dst[name] = (rows_v, flat)
            for name, shape, strides in (("w1s", W1S_SHAPE, W1S_STRIDES), ("w2s", W2S_SHAPE, W2S_STRIDES)):
                src = u[name]
                rows = flatten_rows(src)
                rows_v = rows.view(dt)
                flat = torch.empty((MAX_SLOTS,) + tuple(rows_v.shape[1:]), dtype=dt, device=dev)
                dst[name] = (rows_v, flat)

            def flat_copy():
                for name in ("w1", "w1s", "w2", "w2s"):
                    rows_v, flat = dst[name]
                    torch.index_select(rows_v, 0, ids, out=flat[:slots])

            t = timed(flat_copy, reps=args.reps)
            t["bytes"] = nbytes
            t["GBps"] = nbytes / (t["median_ms"] / 1000) / 1e9
            R["results"][f"slots{slots}_{label}"] = t
            print(f"slots={slots:2d} {label:8s}: {t['median_ms']:.4f} ms -> {t['GBps']:.2f} GB/s", flush=True)

        # --- slice copy_ (host knows ids; DMA reference, not graph-safe) ---
        ids_cpu = ids.tolist()
        st_flat = {
            "w1": torch.empty((MAX_SLOTS,) + W1_SHAPE[1:], dtype=torch.uint8, device=dev),
            "w2": torch.empty((MAX_SLOTS,) + W2_SHAPE[1:], dtype=torch.uint8, device=dev),
            "w1s": torch.empty((MAX_SLOTS, 92160), dtype=torch.int32, device=dev),
            "w2s": torch.empty((MAX_SLOTS, 46080), dtype=torch.int32, device=dev),
        }
        src_rows = {n: flatten_rows(u[n]) for n in ("w1", "w1s", "w2", "w2s")}

        def slice_copy():
            for slot, e in enumerate(ids_cpu):
                for n in ("w1", "w1s", "w2", "w2s"):
                    # reshape(-1): st_flat slots are shaped (N,K) for the u8 weights while
                    # src_rows are flat per-expert rows; reshape is a view on contiguous
                    # slots so the DMA copy_ itself is unchanged. (Fix 2026-12-18: run-1
                    # crashed here with a shape mismatch before the bulk_ref/correctness
                    # stages could run.)
                    st_flat[n][slot].reshape(-1).copy_(src_rows[n][e])

        t = timed(slice_copy, reps=args.reps)
        t["bytes"] = nbytes
        t["GBps"] = nbytes / (t["median_ms"] / 1000) / 1e9
        R["results"][f"slots{slots}_slice_copy"] = t
        print(f"slots={slots:2d} slice_copy: {t['median_ms']:.4f} ms -> {t['GBps']:.2f} GB/s", flush=True)

    # --- bulk contiguous reference ---
    t = timed(lambda: bulk_gpu.copy_(bulk_uva), reps=args.reps)
    t["bytes"] = bulk_bytes
    t["GBps"] = bulk_bytes / (t["median_ms"] / 1000) / 1e9
    R["results"]["bulk_ref"] = t
    print(f"bulk_ref ({bulk_bytes/2**20:.2f} MiB): {t['median_ms']:.4f} ms -> {t['GBps']:.2f} GB/s", flush=True)

    # correctness spot-check: flat_i64 copied rows equal source rows
    for dt, label in ((torch.int32, "flat_i32"), (torch.int64, "flat_i64")):
        ok = True
        for name in ("w1", "w1s", "w2", "w2s"):
            rows = flatten_rows(u[name])
            rows_v = rows.view(dt)
            flat = torch.empty((MAX_SLOTS,) + tuple(rows_v.shape[1:]), dtype=dt, device=dev)
            ids = torch.tensor([0, 17, 63, 128, 255, 383], dtype=torch.int32, device=dev)
            torch.index_select(rows_v, 0, ids, out=flat[:6])
            ref = rows_v.index_select(0, ids)
            ok = ok and bool(torch.equal(flat[:6], ref))
        R["results"][f"correct_{label}"] = ok
        print(f"correct {label}: {ok}", flush=True)

    out = args.out or f"/var/tmp/p2-copybench-gpu{args.gpu}.json"
    with open(out, "w") as f:
        json.dump(R, f, indent=2)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
