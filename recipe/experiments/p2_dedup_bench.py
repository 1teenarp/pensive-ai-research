#!/usr/bin/env python3
"""P2.2c graph-safe unique-expert dedup + copy kernel microbenchmark (no DeepGEMM import).

Tests the Triton kernels intended for the staging patch:
  _dedup_kernel: S<=72 global expert ids -> first-appearance unique ids + local remap
  _copy_unique_kernel: copies only the U unique expert rows UVA -> GPU staging

Exact shapes as the live TP2 expert tensors (flattened to int64 rows):
  w1  [384,2304,2560] u8  ; w1s [384,2304,40] int32 strides (92160,1,2304)
  w2  [384,5120,576]  u8  ; w2s [384,5120,9]  int32 strides (46080,1,5120)

Run bare (no DeepGEMM -> no R-116 JIT fault) via p2_dedup_bench_run.sh.
"""
import argparse
import json
import statistics

import torch
import triton
import triton.language as tl

W1_SHAPE = (384, 2304, 2560)
W1S_SHAPE = (384, 2304, 40)
W1S_STRIDES = (92160, 1, 2304)
W2_SHAPE = (384, 5120, 576)
W2S_SHAPE = (384, 5120, 9)
W2S_STRIDES = (46080, 1, 5120)
MAX_SLOTS = 72
S_PAD = 128


@triton.jit
def _dedup_kernel(topk_ptr, unique_ptr, local_ptr, count_ptr, S, S_PAD: tl.constexpr):
    offs = tl.arange(0, S_PAD)
    mask = offs < S
    ids = tl.load(topk_ptr + offs, mask=mask, other=-1)
    valid = mask & (ids >= 0)
    j = offs[:, None]
    i = offs[None, :]
    eq = (ids[:, None] == ids[None, :]) & (i < j) & valid[:, None] & valid[None, :]
    is_dup = tl.sum(eq.to(tl.int32), axis=1) > 0
    first = valid & ~is_dup
    first_i = first.to(tl.int32)
    le = (i <= j).to(tl.int32)
    rank = tl.sum(first_i[None, :] * le, axis=1) - 1
    match = first_i[None, :] & (ids[:, None] == ids[None, :])
    local = tl.sum(match.to(tl.int32) * rank[None, :], axis=1)
    local = tl.where(valid, local, 0)
    tl.store(local_ptr + offs, local, mask=mask)
    tl.store(unique_ptr + local, ids, mask=first)
    num = tl.sum(first_i)
    tl.store(count_ptr, num)


@triton.jit
def _copy_unique_kernel(src_ptr, dst_ptr, unique_ptr, count_ptr,
                        ROW_ELEMS, BLOCK: tl.constexpr):
    slot = tl.program_id(0)
    chunk = tl.program_id(1)
    num = tl.load(count_ptr)
    if slot < num:
        expert = tl.load(unique_ptr + slot).to(tl.int64)
        dst_slot = slot.to(tl.int64)
        offs = chunk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < ROW_ELEMS
        val = tl.load(src_ptr + expert * ROW_ELEMS + offs, mask=mask)
        tl.store(dst_ptr + dst_slot * ROW_ELEMS + offs, val, mask=mask)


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
    return {"median_ms": statistics.median(ms), "mean_ms": statistics.mean(ms),
            "min_ms": min(ms), "max_ms": max(ms), "n": reps}


def flatten_rows(t):
    e = t.shape[0]
    numel = t[0].numel()
    s0 = t.stride(0)
    rows = t.as_strided((e, numel), (s0, 1))
    assert rows.is_contiguous(), (t.shape, t.stride())
    return rows


def active_bytes_for_ids(ids):
    u = len(set(int(x) for x in ids if int(x) >= 0))
    per_expert = (W1_SHAPE[1] * W1_SHAPE[2] + W2_SHAPE[1] * W2_SHAPE[2]
                  + 92160 * 4 + 46080 * 4)
    return u * per_expert, u


def ref_dedup(ids):
    uniq = []
    loc = []
    for x in ids:
        x = int(x)
        if x < 0:
            loc.append(0)
            continue
        if x not in uniq:
            uniq.append(x)
        loc.append(uniq.index(x))
    return uniq, loc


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

    w1 = torch.empty(W1_SHAPE, dtype=torch.uint8, pin_memory=True); w1.fill_(0x22)
    w2 = torch.empty(W2_SHAPE, dtype=torch.uint8, pin_memory=True); w2.fill_(0x44)
    w1s_flat = torch.empty(384 * 92160, dtype=torch.int32, pin_memory=True); w1s_flat.fill_(127)
    w1s = w1s_flat.as_strided(W1S_SHAPE, W1S_STRIDES)
    w2s_flat = torch.empty(384 * 46080, dtype=torch.int32, pin_memory=True); w2s_flat.fill_(127)
    w2s = w2s_flat.as_strided(W2S_SHAPE, W2S_STRIDES)
    # expert-distinct values on a small prefix of each row (checks id mapping)
    for e in range(384):
        w1[e, 0, 0] = e % 256
        w2[e, 0, 0] = (e * 3) % 256
        w1s_flat[e * 92160] = e + 1000
        w2s_flat[e * 46080] = e + 2000
    u = {n: get_accelerator_view_from_cpu_tensor(t) for n, t in
         (("w1", w1), ("w2", w2), ("w1s", w1s), ("w2s", w2s))}
    src_vec = {n: flatten_rows(u[n]).view(torch.int64) for n in ("w1", "w1s", "w2", "w2s")}
    row_elems = {n: src_vec[n].shape[1] for n in src_vec}
    dst_vec = {n: torch.empty((MAX_SLOTS, row_elems[n]), dtype=torch.int64, device=dev)
               for n in src_vec}

    R = {"gpu": args.gpu, "device": torch.cuda.get_device_name(args.gpu),
         "row_elems": row_elems, "results": {}}

    # Build test id sets: slots=6 unique; slots=72 uniform random; slots=72 with 48 unique skew.
    torch.manual_seed(11)
    sets = {
        "slots6_unique": torch.randperm(384)[:6].tolist(),
        "slots72_uniform": torch.randint(0, 384, (72,)).tolist(),
    }
    base48 = torch.randperm(384)[:48].tolist()
    sets["slots72_skew48"] = (base48 * 2)[:72]
    # optional padding test with -1s
    sets["pad_mixed"] = [3, -1, 7, 3, -1, 9]

    for name, id_list in sets.items():
        slots = len(id_list)
        ids = torch.tensor(id_list, dtype=torch.int32, device=dev)
        uniq_ref, loc_ref = ref_dedup(id_list)
        U = len(uniq_ref)
        unique_gpu = torch.zeros(MAX_SLOTS, dtype=torch.int32, device=dev)
        local_gpu = torch.zeros(MAX_SLOTS, dtype=torch.int32, device=dev)
        count_gpu = torch.zeros(1, dtype=torch.int32, device=dev)

        def run_dedup():
            _dedup_kernel[(1,)](ids, unique_gpu, local_gpu, count_gpu, slots,
                                S_PAD=S_PAD, num_warps=4)

        # correctness
        run_dedup(); torch.cuda.synchronize()
        got_u = int(count_gpu.item())
        got_unique = unique_gpu[:got_u].cpu().tolist()
        got_local = local_gpu[:slots].cpu().tolist()
        ok = (got_u == U and got_unique == uniq_ref and got_local == loc_ref)
        print(f"{name}: slots={slots} U={U} dedup_ok={ok} local={got_local[:8]}", flush=True)
        R["results"][name] = {"slots": slots, "unique": U, "dedup_ok": ok,
                              "unique_ids_ok": got_unique == uniq_ref,
                              "local_ids_ok": got_local == loc_ref}

        for BLOCK in (1024, 2048, 4096, 8192):
            def run_copy():
                for n in ("w1", "w1s", "w2", "w2s"):
                    grid = (slots, triton.cdiv(row_elems[n], BLOCK))
                    _copy_unique_kernel[grid](
                        src_vec[n], dst_vec[n], unique_gpu, count_gpu,
                        row_elems[n], BLOCK=BLOCK, num_warps=4)

            def run_all():
                run_dedup()
                run_copy()

            # copy correctness: only first U rows written correctly (stage has stale rows >U)
            dst_vec["w1"].zero_(); dst_vec["w2"].zero_()
            dst_vec["w1s"].zero_(); dst_vec["w2s"].zero_()
            run_all(); torch.cuda.synchronize()
            copy_ok = True
            if U > 0:
                uidx = torch.tensor(uniq_ref, dtype=torch.long, device=dev)
                for n in ("w1", "w1s", "w2", "w2s"):
                    ref = src_vec[n].index_select(0, uidx)
                    got = dst_vec[n][:U]
                    good = bool(torch.equal(got, ref))
                    copy_ok = copy_ok and good
            # timing (copy alone and dedup+copy)
            tc = timed(run_copy, reps=args.reps)
            ta = timed(run_all, reps=args.reps)
            td = timed(run_dedup, reps=args.reps)
            nbytes, _ = active_bytes_for_ids(id_list)
            tc["bytes"] = nbytes; tc["GBps"] = nbytes / (tc["median_ms"] / 1000) / 1e9
            ta["bytes"] = nbytes; ta["GBps"] = nbytes / (ta["median_ms"] / 1000) / 1e9
            key = f"{name}_BLOCK{BLOCK}"
            R["results"][key] = {
                "copy_ok": copy_ok, "unique": U, "bytes": nbytes,
                "copy_only_ms": tc["median_ms"], "copy_only_GBps": tc["GBps"],
                "dedup_only_ms": td["median_ms"],
                "dedup_plus_copy_ms": ta["median_ms"],
                "dedup_plus_copy_GBps": ta["GBps"],
            }
            print(f"  BLOCK={BLOCK:5d} copy_ok={copy_ok} copy={tc['median_ms']:.4f} ms "
                  f"({tc['GBps']:.2f} GB/s) dedup={td['median_ms']:.4f} ms "
                  f"all={ta['median_ms']:.4f} ms ({ta['GBps']:.2f} GB/s) "
                  f"unique_bytes={nbytes/2**20:.1f} MiB", flush=True)

    out = args.out or f"/var/tmp/p2-dedupbench-gpu{args.gpu}.json"
    with open(out, "w") as f:
        json.dump(R, f, indent=2)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
