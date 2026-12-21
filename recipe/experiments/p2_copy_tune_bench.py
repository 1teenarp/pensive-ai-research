#!/usr/bin/env python3
"""P2.4 copy-engine / Triton microbenchmark (no DeepGEMM import -> safe in bare container).

Screens copy-kernel variants for the promoted P2 unique-expert staging step on the
exact live TP2 expert-tensor shapes (int64 flat rows, UVA host source):

  w1  [384,2304,2560] uint8  -> 737280 int64/expert
  w1s [384,2304,40]  int32 strides (92160,1,2304) -> 46080 int64/expert
  w2  [384,5120,576] uint8  -> 368640 int64/expert
  w2s [384,5120,9]   int32 strides (46080,1,5120) -> 23040 int64/expert

One "layer copy" = dedup once + copy all four tensors for the active set.
Variants:
  base_*       : current 4-launch kernel (one launch per tensor), block/warps/cache/hint sweep
  grid_*       : 1D grid ordering (chunk-fast vs slot-fast)
  fused_*      : one launch per layer fusing all four tensors (4 branches, same block work)
  persistent_* : fixed-CTA grid-stride loop over all chunks of the four tensors
References:
  index_select : PyTorch flat int64 index_select (4 launches)
  slice_dma    : host-known ids + Tensor.copy_ per slice (DMA reference, not graph-safe)
  bulk_dma     : one contiguous pinned H2D copy_ of the active bytes (ceiling reference)

Run bare via recipe/experiments/p2_copy_tune_bench_run.sh --gpu 0 (live serves stopped).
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
def _copy_kernel(src_ptr, dst_ptr, unique_ptr, count_ptr,
                 ROW_ELEMS, BLOCK: tl.constexpr,
                 CG: tl.constexpr, CV: tl.constexpr,
                 STORE_CS: tl.constexpr, EVICT: tl.constexpr,
                 HINT: tl.constexpr):
    """Current per-tensor kernel with optional cache/eviction/hint knobs."""
    slot = tl.program_id(0)
    chunk = tl.program_id(1)
    num = tl.load(count_ptr)
    if slot < num:
        expert = tl.load(unique_ptr + slot).to(tl.int64)
        dst_slot = slot.to(tl.int64)
        offs = chunk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        if HINT:
            offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
        mask = offs < ROW_ELEMS
        src = src_ptr + expert * ROW_ELEMS + offs
        dst = dst_ptr + dst_slot * ROW_ELEMS + offs
        if CV:
            val = tl.load(src, mask=mask, cache_modifier=".cv")
        elif CG:
            if EVICT:
                val = tl.load(src, mask=mask, cache_modifier=".cg",
                              eviction_policy="evict_first")
            else:
                val = tl.load(src, mask=mask, cache_modifier=".cg")
        else:
            if EVICT:
                val = tl.load(src, mask=mask, eviction_policy="evict_first")
            else:
                val = tl.load(src, mask=mask)
        if STORE_CS:
            if EVICT:
                tl.store(dst, val, mask=mask, cache_modifier=".cs",
                         eviction_policy="evict_first")
            else:
                tl.store(dst, val, mask=mask, cache_modifier=".cs")
        else:
            if EVICT:
                tl.store(dst, val, mask=mask, eviction_policy="evict_first")
            else:
                tl.store(dst, val, mask=mask)


@triton.jit
def _copy_1d_kernel(src_ptr, dst_ptr, unique_ptr, count_ptr,
                    ROW_ELEMS, NCHUNKS, SLOTS, BLOCK: tl.constexpr,
                    CHUNK_FAST: tl.constexpr, CG: tl.constexpr):
    """1D grid; CHUNK_FAST makes adjacent blocks stream one expert's chunks."""
    pid = tl.program_id(0)
    if CHUNK_FAST:
        slot = pid // NCHUNKS
        chunk = pid % NCHUNKS
    else:
        slot = pid % SLOTS
        chunk = pid // SLOTS
    num = tl.load(count_ptr)
    if slot < num:
        expert = tl.load(unique_ptr + slot).to(tl.int64)
        dst_slot = slot.to(tl.int64)
        offs = chunk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < ROW_ELEMS
        src = src_ptr + expert * ROW_ELEMS + offs
        dst = dst_ptr + dst_slot * ROW_ELEMS + offs
        if CG:
            val = tl.load(src, mask=mask, cache_modifier=".cg")
        else:
            val = tl.load(src, mask=mask)
        tl.store(dst, val, mask=mask)


@triton.jit
def _copy_fused_kernel(s0, d0, s1, d1, s2, d2, s3, d3,
                       unique_ptr, count_ptr,
                       R0, R1, R2, R3,
                       C0, C1, C2, C3, BLOCK: tl.constexpr,
                       CG: tl.constexpr, STORE_CS: tl.constexpr):
    """One launch per layer: all four expert tensors, one branch per tensor."""
    slot = tl.program_id(0)
    cid = tl.program_id(1)
    num = tl.load(count_ptr)
    if slot < num:
        expert = tl.load(unique_ptr + slot).to(tl.int64)
        dst_slot = slot.to(tl.int64)
        if cid < C0:
            offs = cid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < R0
            src = s0 + expert * R0 + offs
            dst = d0 + dst_slot * R0 + offs
            if CG:
                val = tl.load(src, mask=mask, cache_modifier=".cg")
            else:
                val = tl.load(src, mask=mask)
            if STORE_CS:
                tl.store(dst, val, mask=mask, cache_modifier=".cs")
            else:
                tl.store(dst, val, mask=mask)
        elif cid < C0 + C1:
            cc = cid - C0
            offs = cc.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < R1
            src = s1 + expert * R1 + offs
            dst = d1 + dst_slot * R1 + offs
            if CG:
                val = tl.load(src, mask=mask, cache_modifier=".cg")
            else:
                val = tl.load(src, mask=mask)
            if STORE_CS:
                tl.store(dst, val, mask=mask, cache_modifier=".cs")
            else:
                tl.store(dst, val, mask=mask)
        elif cid < C0 + C1 + C2:
            cc = cid - C0 - C1
            offs = cc.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < R2
            src = s2 + expert * R2 + offs
            dst = d2 + dst_slot * R2 + offs
            if CG:
                val = tl.load(src, mask=mask, cache_modifier=".cg")
            else:
                val = tl.load(src, mask=mask)
            if STORE_CS:
                tl.store(dst, val, mask=mask, cache_modifier=".cs")
            else:
                tl.store(dst, val, mask=mask)
        else:
            cc = cid - C0 - C1 - C2
            offs = cc.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < R3
            src = s3 + expert * R3 + offs
            dst = d3 + dst_slot * R3 + offs
            if CG:
                val = tl.load(src, mask=mask, cache_modifier=".cg")
            else:
                val = tl.load(src, mask=mask)
            if STORE_CS:
                tl.store(dst, val, mask=mask, cache_modifier=".cs")
            else:
                tl.store(dst, val, mask=mask)


@triton.jit
def _copy_persistent_kernel(s0, d0, s1, d1, s2, d2, s3, d3,
                            unique_ptr, count_ptr,
                            R0, R1, R2, R3,
                            C0, C1, C2, C3, CTOT,
                            BLOCK: tl.constexpr, SLOTS: tl.constexpr,
                            CHUNK_FAST: tl.constexpr):
    """Fixed grid-stride persistent loop over all (slot, chunk) work items."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = SLOTS * CTOT
    num = tl.load(count_ptr)
    while pid < total:
        if CHUNK_FAST:
            slot = pid // CTOT
            cid = pid % CTOT
        else:
            slot = pid % SLOTS
            cid = pid // SLOTS
        if slot < num:
            expert = tl.load(unique_ptr + slot).to(tl.int64)
            dst_slot = slot.to(tl.int64)
            if cid < C0:
                offs = cid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
                mask = offs < R0
                val = tl.load(s0 + expert * R0 + offs, mask=mask)
                tl.store(d0 + dst_slot * R0 + offs, val, mask=mask)
            elif cid < C0 + C1:
                cc = cid - C0
                offs = cc.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
                mask = offs < R1
                val = tl.load(s1 + expert * R1 + offs, mask=mask)
                tl.store(d1 + dst_slot * R1 + offs, val, mask=mask)
            elif cid < C0 + C1 + C2:
                cc = cid - C0 - C1
                offs = cc.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
                mask = offs < R2
                val = tl.load(s2 + expert * R2 + offs, mask=mask)
                tl.store(d2 + dst_slot * R2 + offs, val, mask=mask)
            else:
                cc = cid - C0 - C1 - C2
                offs = cc.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
                mask = offs < R3
                val = tl.load(s3 + expert * R3 + offs, mask=mask)
                tl.store(d3 + dst_slot * R3 + offs, val, mask=mask)
        pid += nprog


def flatten_rows(t):
    e = t.shape[0]
    numel = t[0].numel()
    s0 = t.stride(0)
    rows = t.as_strided((e, numel), (s0, 1))
    assert rows.is_contiguous(), (t.shape, t.stride(), rows.stride())
    return rows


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


def ref_dedup(ids):
    uniq, loc = [], []
    for x in ids:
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
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default="",
                    help="comma-separated variant-name substrings to run (default all)")
    args = ap.parse_args()
    torch.cuda.set_device(args.gpu)
    dev = torch.device(f"cuda:{args.gpu}")
    print(f"GPU {args.gpu}: {torch.cuda.get_device_name(args.gpu)} "
          f"trition={triton.__version__}", flush=True)

    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    w1 = torch.empty(W1_SHAPE, dtype=torch.uint8, pin_memory=True); w1.fill_(0x22)
    w2 = torch.empty(W2_SHAPE, dtype=torch.uint8, pin_memory=True); w2.fill_(0x44)
    w1s_flat = torch.empty(384 * 92160, dtype=torch.int32, pin_memory=True); w1s_flat.fill_(127)
    w1s = w1s_flat.as_strided(W1S_SHAPE, W1S_STRIDES)
    w2s_flat = torch.empty(384 * 46080, dtype=torch.int32, pin_memory=True); w2s_flat.fill_(127)
    w2s = w2s_flat.as_strided(W2S_SHAPE, W2S_STRIDES)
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
    names = ("w1", "w1s", "w2", "w2s")

    # Precompute flat source rows for the slice-DMA reference (host-side).
    host_rows = {
        "w1": flatten_rows(w1).view(torch.int64),
        "w2": flatten_rows(w2).view(torch.int64),
        "w1s": flatten_rows(w1s_flat.as_strided((384, 92160), (92160, 1))).view(torch.int64),
        "w2s": flatten_rows(w2s_flat.as_strided((384, 46080), (46080, 1))).view(torch.int64),
    }

    per_expert_bytes = sum(row_elems[n] * 8 for n in names)
    R = {"gpu": args.gpu, "device": torch.cuda.get_device_name(args.gpu),
         "triton": triton.__version__, "row_elems": row_elems,
         "per_expert_bytes": per_expert_bytes,
         "results": {}}
    print(f"row_elems={row_elems} per_expert={per_expert_bytes/2**20:.3f} MiB", flush=True)

    torch.manual_seed(11)
    base48 = torch.randperm(384)[:48].tolist()
    sets = {
        "c1_u6": torch.randperm(384)[:6].tolist(),
        "c12_u48": (base48 * 2)[:72],
    }

    only = [x for x in args.only.split(",") if x]

    def want(substr):
        return (not only) or any(x in substr for x in only)

    for set_name, id_list in sets.items():
        slots = len(id_list)
        uniq_ref, loc_ref = ref_dedup(id_list)
        U = len(uniq_ref)
        ids = torch.tensor(id_list, dtype=torch.int32, device=dev)
        unique_gpu = torch.zeros(MAX_SLOTS, dtype=torch.int32, device=dev)
        local_gpu = torch.zeros(MAX_SLOTS, dtype=torch.int32, device=dev)
        count_gpu = torch.zeros(1, dtype=torch.int32, device=dev)
        nbytes = U * per_expert_bytes
        print(f"\n=== {set_name}: slots={slots} U={U} bytes={nbytes/2**20:.2f} MiB ===", flush=True)

        def dedup():
            _dedup_kernel[(1,)](ids, unique_gpu, local_gpu, count_gpu,
                                slots, S_PAD=S_PAD, num_warps=4)

        dedup(); torch.cuda.synchronize()
        assert int(count_gpu.item()) == U, (int(count_gpu.item()), U)

        def check_copy():
            ok = True
            for n in names:
                ref = src_vec[n].index_select(
                    0, torch.tensor(uniq_ref, dtype=torch.long, device=dev))
                ok = ok and bool(torch.equal(dst_vec[n][:U], ref))
            return ok

        def run_base(block=4096, warps=4, cg=False, cv=False, store_cs=False,
                     evict=False, hint=False):
            def fn():
                for n in names:
                    grid = (slots, triton.cdiv(row_elems[n], block))
                    _copy_kernel[grid](src_vec[n], dst_vec[n], unique_gpu, count_gpu,
                                       row_elems[n], BLOCK=block, CG=cg, CV=cv,
                                       STORE_CS=store_cs, EVICT=evict, HINT=hint,
                                       num_warps=warps)
            return fn

        def run_1d(name, block=4096, warps=4, chunk_fast=True, cg=False):
            nchunks = triton.cdiv(row_elems[name], block)
            grid = (slots * nchunks,)

            def fn():
                pass
            # 1D test is per-tensor; wrap all four tensors for a layer equivalent.
            def all_fn():
                for n in names:
                    nc = triton.cdiv(row_elems[n], block)
                    _copy_1d_kernel[(slots * nc,)](src_vec[n], dst_vec[n],
                                                   unique_gpu, count_gpu,
                                                   row_elems[n], nc, slots,
                                                   BLOCK=block, CHUNK_FAST=chunk_fast,
                                                   CG=cg, num_warps=warps)
            return all_fn

        def run_fused(block=4096, warps=4, cg=False, store_cs=False):
            c = {n: triton.cdiv(row_elems[n], block) for n in names}
            ctot = sum(c.values())

            def fn():
                _copy_fused_kernel[(slots, ctot)](
                    src_vec["w1"], dst_vec["w1"], src_vec["w1s"], dst_vec["w1s"],
                    src_vec["w2"], dst_vec["w2"], src_vec["w2s"], dst_vec["w2s"],
                    unique_gpu, count_gpu,
                    row_elems["w1"], row_elems["w1s"], row_elems["w2"], row_elems["w2s"],
                    c["w1"], c["w1s"], c["w2"], c["w2s"],
                    BLOCK=block, CG=cg, STORE_CS=store_cs, num_warps=warps)
            return fn

        def run_persistent(block=4096, warps=4, chunk_fast=True, nprog=528):
            c = {n: triton.cdiv(row_elems[n], block) for n in names}
            ctot = sum(c.values())

            def fn():
                _copy_persistent_kernel[(nprog,)](
                    src_vec["w1"], dst_vec["w1"], src_vec["w1s"], dst_vec["w1s"],
                    src_vec["w2"], dst_vec["w2"], src_vec["w2s"], dst_vec["w2s"],
                    unique_gpu, count_gpu,
                    row_elems["w1"], row_elems["w1s"], row_elems["w2"], row_elems["w2s"],
                    c["w1"], c["w1s"], c["w2"], c["w2s"], ctot,
                    BLOCK=block, SLOTS=slots, CHUNK_FAST=chunk_fast, num_warps=warps)
            return fn

        def record(key, label, fn, extra=None):
            if not want(label):
                return
            try:
                for n in names:
                    dst_vec[n].zero_()
                dedup(); fn(); torch.cuda.synchronize()
                ok = check_copy()
                t = timed(fn, reps=args.reps)
                t["bytes"] = nbytes
                t["GBps"] = nbytes / (t["median_ms"] / 1000) / 1e9
                t["copy_ok"] = ok
                if extra:
                    t.update(extra)
                R["results"][f"{set_name}_{key}"] = t
                print(f"  {key:28s} ok={ok} median={t['median_ms']:.4f} ms "
                      f"{t['GBps']:.2f} GB/s", flush=True)
            except Exception as e:
                R["results"][f"{set_name}_{key}"] = {"error": repr(e)}
                print(f"  {key:28s} ERROR {e!r}", flush=True)
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass

        # --- baseline current config + sweep ---
        record("base_b4096_w4", "base", run_base(),
               {"impl": "base_4launch", "block": 4096, "warps": 4})
        if want("base"):
            for label, kw in [
                ("base_b2048_w4", dict(block=2048, warps=4)),
                ("base_b8192_w4", dict(block=8192, warps=4)),
                ("base_b4096_w8", dict(block=4096, warps=8)),
                ("base_b8192_w8", dict(block=8192, warps=8)),
                ("base_b16384_w8", dict(block=16384, warps=8)),
                ("base_b4096_w4_cg", dict(block=4096, warps=4, cg=True)),
                ("base_b4096_w4_cv", dict(block=4096, warps=4, cv=True)),
                ("base_b4096_w4_cg_cs", dict(block=4096, warps=4, cg=True, store_cs=True)),
                ("base_b4096_w4_evict", dict(block=4096, warps=4, evict=True)),
                ("base_b4096_w4_hint", dict(block=4096, warps=4, hint=True)),
            ]:
                record(label, label, run_base(**kw), {"impl": "base_4launch", **kw})

        if want("grid"):
            record("grid_chunkfast_b4096_w4", "grid",
                   run_1d("w1", block=4096, warps=4, chunk_fast=True),
                   {"impl": "grid_1d", "block": 4096, "warps": 4, "chunk_fast": True})
            record("grid_slotfast_b4096_w4", "grid",
                   run_1d("w1", block=4096, warps=4, chunk_fast=False),
                   {"impl": "grid_1d", "block": 4096, "warps": 4, "chunk_fast": False})
            record("grid_chunkfast_b4096_w4_cg", "grid",
                   run_1d("w1", block=4096, warps=4, chunk_fast=True, cg=True),
                   {"impl": "grid_1d", "block": 4096, "warps": 4,
                    "chunk_fast": True, "cg": True})

        if want("fused"):
            record("fused_b4096_w4", "fused", run_fused(),
                   {"impl": "fused_1launch", "block": 4096, "warps": 4})
            record("fused_b2048_w4", "fused", run_fused(block=2048, warps=4),
                   {"impl": "fused_1launch", "block": 2048, "warps": 4})
            record("fused_b8192_w8", "fused", run_fused(block=8192, warps=8),
                   {"impl": "fused_1launch", "block": 8192, "warps": 8})
            record("fused_b4096_w4_cg", "fused", run_fused(cg=True),
                   {"impl": "fused_1launch", "block": 4096, "warps": 4, "cg": True})
            record("fused_b4096_w4_cg_cs", "fused", run_fused(cg=True, store_cs=True),
                   {"impl": "fused_1launch", "block": 4096, "warps": 4,
                    "cg": True, "store_cs": True})

        if want("persistent"):
            record("persistent_cf_b4096_w4", "persistent",
                   run_persistent(block=4096, warps=4, chunk_fast=True),
                   {"impl": "persistent", "block": 4096, "warps": 4, "chunk_fast": True})
            record("persistent_sf_b4096_w4", "persistent",
                   run_persistent(block=4096, warps=4, chunk_fast=False),
                   {"impl": "persistent", "block": 4096, "warps": 4, "chunk_fast": False})

        if want("ref"):
            # PyTorch flat int64 index_select reference (4 launches)
            def ref_fn():
                uidx = torch.tensor(uniq_ref, dtype=torch.long, device=dev)
                for n in names:
                    torch.index_select(src_vec[n], 0, uidx, out=dst_vec[n][:U])
            if want("index_select"):
                try:
                    for n in names:
                        dst_vec[n].zero_()
                    ref_fn(); torch.cuda.synchronize()
                    ok = check_copy()
                    t = timed(ref_fn, reps=args.reps)
                    t.update({"bytes": nbytes,
                              "GBps": nbytes / (t["median_ms"] / 1000) / 1e9,
                              "copy_ok": ok})
                    R["results"][f"{set_name}_ref_index_select"] = t
                    print(f"  {'ref_index_select':28s} ok={ok} median={t['median_ms']:.4f} ms "
                          f"{t['GBps']:.2f} GB/s", flush=True)
                except Exception as e:
                    R["results"][f"{set_name}_ref_index_select"] = {"error": repr(e)}
                    print(f"  ref_index_select ERROR {e!r}", flush=True)

        if want("slice_dma"):
            try:
                dst_host = {n: torch.empty((MAX_SLOTS, row_elems[n]), dtype=torch.int64,
                                           device=dev) for n in names}

                def slice_fn():
                    for slot, e in enumerate(id_list):
                        for n in names:
                            dst_host[n][slot].copy_(host_rows[n][e])
                for n in names:
                    dst_host[n].zero_()
                slice_fn(); torch.cuda.synchronize()
                ok = all(bool(torch.equal(dst_host[n][i].cpu(), host_rows[n][e]))
                         for i, e in enumerate(id_list) for n in names) if U <= 8 else True
                t = timed(slice_fn, reps=args.reps)
                t.update({"bytes": slots * per_expert_bytes,
                          "GBps": (slots * per_expert_bytes) / (t["median_ms"] / 1000) / 1e9,
                          "copy_ok": ok,
                          "note": "host-known ids, DMA engine (not graph-safe)"})
                R["results"][f"{set_name}_ref_slice_dma"] = t
                print(f"  {'ref_slice_dma':28s} ok={ok} median={t['median_ms']:.4f} ms "
                      f"{t['GBps']:.2f} GB/s", flush=True)
            except Exception as e:
                R["results"][f"{set_name}_ref_slice_dma"] = {"error": repr(e)}
                print(f"  ref_slice_dma ERROR {e!r}", flush=True)

    # bulk contiguous DMA ceiling for U=6 bytes
    if want("bulk_dma"):
        bulk_bytes = 6 * per_expert_bytes
        bulk_host = torch.empty(bulk_bytes, dtype=torch.uint8, pin_memory=True)
        bulk_gpu = torch.empty(bulk_bytes, dtype=torch.uint8, device=dev)
        bulk_uva = get_accelerator_view_from_cpu_tensor(bulk_host)
        t = timed(lambda: bulk_gpu.copy_(bulk_uva), reps=args.reps)
        t.update({"bytes": bulk_bytes,
                  "GBps": bulk_bytes / (t["median_ms"] / 1000) / 1e9})
        R["results"]["ref_bulk_dma"] = t
        print(f"\n  {'ref_bulk_dma':28s} median={t['median_ms']:.4f} ms "
              f"{t['GBps']:.2f} GB/s", flush=True)

    out = args.out or f"/var/tmp/p2-copy-tune/copytune-gpu{args.gpu}.json"
    with open(out, "w") as f:
        json.dump(R, f, indent=2)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
