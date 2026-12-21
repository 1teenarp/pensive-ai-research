# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# P2.7 experimental overlay (bind-mounted; not canonical):
# DeepGemmFP4Experts.apply stages routed experts from UVA host memory into a
# preallocated GPU buffer with graph-safe torch.index_select, then runs the
# same DeepGEMM kernels on local expert ids 0..slots-1. Env-gated:
#   VLLM_P2_EXPERT_STAGING=1 (default off)
#   VLLM_P2_MAX_ROWS=12, VLLM_P2_MAX_SLOTS=72
#   VLLM_P2_COPY_MODE=flat_i64 (flat_i32|flat_i64|stride)
#   VLLM_P2_DEDUP=1 -> graph-safe unique-expert dedup + copy only unique rows
#   VLLM_P2_COPY_BLOCK=4096 (Triton copy BLOCK elements)
# P2.7 additions (default OFF, so VLLM_P2_CACHE_SLOTS=0 reproduces P2 exactly):
#   VLLM_P2_CACHE_SLOTS=K -> per-host-layer persistent GPU LFU expert cache of
#     K experts (weights kept in HBM; hit experts gathered from cache into the
#     shared staging buffer at HBM speed instead of being re-read over UVA).
#     Cache state is per layer (keyed by the layer's w1 Parameter object);
#     miss/hit planning, staging gather and cache insert are fixed-shape Triton
#     kernels with no host sync, hence CUDA-graph safe.

import os

import torch
import triton
import triton.language as tl

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
    compute_aligned_M_and_alignment,
    deepgemm_moe_permute,
    deepgemm_unpermute_and_reduce,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
    per_token_group_quant_fp8_packed_for_deepgemm,
    silu_mul_per_token_group_quant_fp8_colmajor,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    silu_mul_quant_fp8_packed_triton as fused_silu_mul_fp8_quant_packed,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    kMxfp4Static,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    DeepGemmQuantScaleFMT,
    get_mk_alignment_for_contiguous_layout,
    is_deep_gemm_supported,
    m_grouped_fp8_fp4_gemm_nt_contiguous,
    m_grouped_fp8_gemm_nt_contiguous,
    mk_alignment_scope,
)
from vllm.utils.import_utils import has_deep_gemm

logger = init_logger(__name__)

# ---- P2 expert staging helpers -------------------------------------------
_P2_S_PAD = 128
_P2_PREWARMED: set = set()


@triton.jit
def _p2_dedup_kernel(topk_ptr, unique_ptr, local_ptr, count_ptr, S, S_PAD: tl.constexpr):
    """S<=72 global ids -> first-appearance unique ids[0..U-1], local ids[0..S-1], U."""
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
def _p2_copy_unique_kernel(src_ptr, dst_ptr, unique_ptr, count_ptr,
                           ROW_ELEMS, BLOCK: tl.constexpr):
    """Copy only the U unique expert rows; grid = (slots, cdiv(ROW_ELEMS, BLOCK))."""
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


@triton.jit
def _p2_cache_plan_kernel(
    unique_ptr, count_ptr, cache_ids_ptr, cache_last_ptr, expert_freq_ptr,
    step_ptr, stage_mode_ptr, stage_src_ptr, cache_copy_src_ptr,
    K: tl.constexpr, MAX_U: tl.constexpr,
):
    """Per-layer LFU cache plan (1 CTA, fixed shapes, no host sync).

    For i in 0..U-1: update global expert frequency, classify hit/miss, and
    for hits mark stage_mode[i]=1 / stage_src[i]=cache slot. Misses are then
    inserted into cache slots (empty first, else lowest global frequency,
    tie oldest last-use), recording for every cache slot which staging slot
    holds its new weight row (cache_copy_src[slot], -1 = unchanged).
    """
    u = tl.load(count_ptr)
    k = tl.arange(0, K)
    cids = tl.load(cache_ids_ptr + k)
    clast = tl.load(cache_last_ptr + k)
    step = tl.load(step_ptr) + 1
    tl.store(step_ptr, step)
    copy_src = tl.full((K,), -1, tl.int32)
    # pass 1: frequency + hit classification (no eviction yet)
    for i in range(0, MAX_U):
        if i < u:
            eid = tl.load(unique_ptr + i)
            f = tl.load(expert_freq_ptr + eid)
            tl.store(expert_freq_ptr + eid, f + 1)
            hit = cids == eid
            if tl.max(hit.to(tl.int32), axis=0) > 0:
                slot = tl.min(tl.where(hit, k, K), axis=0)
                tl.store(stage_mode_ptr + i, 1)
                tl.store(stage_src_ptr + i, slot)
                clast = tl.where(k == slot, step, clast)
            else:
                tl.store(stage_mode_ptr + i, 0)
                tl.store(stage_src_ptr + i, 0)
    # pass 2: insert misses into cache slots (LFU with empty-first)
    for i in range(0, MAX_U):
        if i < u:
            mode = tl.load(stage_mode_ptr + i)
            if mode == 0:
                eid = tl.load(unique_ptr + i)
                cid_safe = tl.where(cids >= 0, cids, 0)
                gf = tl.load(expert_freq_ptr + cid_safe)
                is_empty = cids < 0
                # int64 priority so large frequencies cannot overflow
                prio = tl.where(
                    is_empty,
                    tl.full((K,), -1, tl.int64),
                    gf.to(tl.int64) * 1048576 + clast.to(tl.int64),
                )
                min_prio = tl.min(prio, axis=0)
                victim = tl.min(tl.where(prio == min_prio, k, K), axis=0)
                cids = tl.where(k == victim, eid, cids)
                clast = tl.where(k == victim, step, clast)
                copy_src = tl.where(k == victim, i, copy_src)
    tl.store(cache_ids_ptr + k, cids)
    tl.store(cache_last_ptr + k, clast)
    tl.store(cache_copy_src_ptr + k, copy_src)


@triton.jit
def _p2_stage_copy_cache_kernel(
    src_ptr, cache_ptr, unique_ptr, mode_ptr, cache_slot_ptr, dst_ptr, count_ptr,
    ROW_ELEMS, BLOCK: tl.constexpr,
):
    """Gather active unique experts into staging: cache hit from HBM, miss from UVA."""
    slot = tl.program_id(0)
    chunk = tl.program_id(1)
    num = tl.load(count_ptr)
    if slot < num:
        offs = chunk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < ROW_ELEMS
        mode = tl.load(mode_ptr + slot)
        if mode == 1:
            cs = tl.load(cache_slot_ptr + slot).to(tl.int64)
            val = tl.load(cache_ptr + cs * ROW_ELEMS + offs, mask=mask)
        else:
            expert = tl.load(unique_ptr + slot).to(tl.int64)
            val = tl.load(src_ptr + expert * ROW_ELEMS + offs, mask=mask)
        tl.store(dst_ptr + slot.to(tl.int64) * ROW_ELEMS + offs, val, mask=mask)


@triton.jit
def _p2_cache_insert_kernel(
    src_ptr, dst_ptr, copy_src_ptr, ROW_ELEMS, BLOCK: tl.constexpr,
):
    """Copy staging rows into cache slots; grid = (K, cdiv(ROW_ELEMS, BLOCK))."""
    slot = tl.program_id(0)
    chunk = tl.program_id(1)
    sidx = tl.load(copy_src_ptr + slot)
    if sidx >= 0:
        offs = chunk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < ROW_ELEMS
        val = tl.load(src_ptr + sidx.to(tl.int64) * ROW_ELEMS + offs, mask=mask)
        tl.store(dst_ptr + slot.to(tl.int64) * ROW_ELEMS + offs, val, mask=mask)


def _p2_copy_block() -> int:
    try:
        return int(os.environ.get("VLLM_P2_COPY_BLOCK", "4096"))
    except Exception:
        return 4096


def _p2_cache_slots() -> int:
    try:
        k = max(0, int(os.environ.get("VLLM_P2_CACHE_SLOTS", "0")))
    except Exception:
        return 0
    if k and (k & (k - 1)) != 0:
        raise ValueError(f"VLLM_P2_CACHE_SLOTS must be 0 or a power of two, got {k}")
    return k


def _p2_prewarm_triton(device) -> None:
    key = str(device)
    if key in _P2_PREWARMED:
        return
    _P2_PREWARMED.add(key)
    try:
        max_slots = int(os.environ.get("VLLM_P2_MAX_SLOTS", "72"))
        n = max(_P2_S_PAD, max_slots)
        topk = torch.zeros((1,), dtype=torch.int32, device=device)
        uniq = torch.zeros((n,), dtype=torch.int32, device=device)
        local = torch.zeros((n,), dtype=torch.int32, device=device)
        count = torch.zeros((1,), dtype=torch.int32, device=device)
        _p2_dedup_kernel[(1,)](topk, uniq, local, count, 1,
                               S_PAD=_P2_S_PAD, num_warps=4)
        src = torch.zeros((8,), dtype=torch.int64, device=device)
        dst = torch.zeros((8,), dtype=torch.int64, device=device)
        blk = _p2_copy_block()
        _p2_copy_unique_kernel[(1, 1)](src, dst, uniq, count, 8,
                                       BLOCK=blk, num_warps=4)
        cache_k = _p2_cache_slots()
        if cache_k > 0:
            cids = torch.full((cache_k,), -1, dtype=torch.int32, device=device)
            clast = torch.zeros((cache_k,), dtype=torch.int32, device=device)
            gfreq = torch.zeros((512,), dtype=torch.int32, device=device)
            step = torch.zeros((1,), dtype=torch.int32, device=device)
            mode = torch.zeros((n,), dtype=torch.int32, device=device)
            cslot = torch.zeros((n,), dtype=torch.int32, device=device)
            csrc = torch.full((cache_k,), -1, dtype=torch.int32, device=device)
            _p2_cache_plan_kernel[(1,)](
                uniq, count, cids, clast, gfreq, step, mode, cslot, csrc,
                K=cache_k, MAX_U=max_slots, num_warps=1,
            )
            csrc_z = torch.zeros((cache_k,), dtype=torch.int32, device=device)
            cdst = torch.zeros((cache_k, 8), dtype=torch.int64, device=device)
            _p2_stage_copy_cache_kernel[(1, 1)](
                src, cdst, uniq, mode, cslot, dst, count, 8,
                BLOCK=blk, num_warps=4,
            )
            _p2_cache_insert_kernel[(cache_k, 1)](
                src, cdst, csrc_z, 8, BLOCK=blk, num_warps=4,
            )
        _p2_log(f"prewarmed triton dedup/copy kernels device={device} "
                f"S_PAD={_P2_S_PAD} block={blk} cache_slots={cache_k}")
    except Exception as e:
        _p2_log(f"triton prewarm failed device={device} err={e!r}")
_P2_STAGE_CACHE: dict = {}
_P2_CACHE_STATES: dict = {}
_P2_LOCAL_IDS: dict = {}
_P2_LOGGED: set = set()


def _p2_log(msg: str) -> None:
    if msg not in _P2_LOGGED:
        _P2_LOGGED.add(msg)
        logger.warning("P2_STAGING: %s", msg)


def _p2_env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _p2_stage_tensor(src: torch.Tensor, max_slots: int, device, copy_mode: str) -> dict:
    """Allocate a staging buffer for one expert tensor and its copy view.

    The staged view reproduces the SOURCE tensor's exact strides (DeepGEMM's
    sm120 fp8_fp4 1d1d kernels assert the TMA N-major scale layout:
    `layout.hpp:124: sf.stride(-3) == sf.stride(-1) * sf.size(-1)`).

    copy_mode:
      - "stride": plain `torch.index_select` on the strided view (run 2 baseline)
      - "flat_i32" / "flat_i64": view each expert's contiguous byte block as
        int32/int64 rows and index_select vectorized contiguous rows; the
        destination flat storage is then viewed with the source strides.
        This avoids PyTorch's slow byte/strided index_select path.
    """
    inner = tuple(src.stride()[1:])
    stride0 = src.stride(0)
    per_expert_numel = src[0].numel()
    flat = torch.empty(max_slots * stride0, dtype=src.dtype, device=device)
    view = flat.as_strided((max_slots,) + tuple(src.shape[1:]), (stride0,) + inner)
    vec = None
    vec_dtype = None
    if copy_mode in ("flat_i32", "flat_i64") and stride0 == per_expert_numel:
        rows = flat.as_strided((max_slots, per_expert_numel), (stride0, 1))
        if rows.is_contiguous():
            dt = torch.int64 if copy_mode == "flat_i64" else torch.int32
            total_bytes = per_expert_numel * src.element_size()
            if (
                total_bytes % dt.itemsize == 0
                and src.data_ptr() % dt.itemsize == 0
                and flat.data_ptr() % dt.itemsize == 0
            ):
                try:
                    vec = rows.view(dt)
                    vec_dtype = dt
                except Exception:
                    vec = None
    return {
        "view": view,
        "vec": vec,
        "mode": copy_mode if vec is not None else "stride",
        "vec_dtype": vec_dtype,
        "bytes": flat.numel() * flat.element_size(),
    }


def _p2_src_vec(src: torch.Tensor, info: dict):
    if info.get("vec") is None:
        return None
    stride0 = src.stride(0)
    numel = src[0].numel()
    if stride0 != numel or not src.is_contiguous():
        # as_strided flatten still works for transposed scale layout
        pass
    try:
        rows = src.as_strided((src.shape[0], numel), (stride0, 1))
        if not rows.is_contiguous():
            return None
        dt = info.get("vec_dtype")
        if dt is None:
            return None
        total_bytes = numel * src.element_size()
        if total_bytes % dt.itemsize or src.data_ptr() % dt.itemsize:
            return None
        return rows.view(dt)
    except Exception:
        return None


def _p2_copy_tensor(src: torch.Tensor, info: dict, ids: torch.Tensor, slots: int) -> None:
    vec = info.get("vec")
    if vec is not None:
        src_vec = _p2_src_vec(src, info)
        if src_vec is not None:
            torch.index_select(src_vec, 0, ids, out=vec[:slots])
            return
    torch.index_select(src, 0, ids, out=info["view"][:slots])


def _p2_copy_unique_tensor(src: torch.Tensor, info: dict, st: dict,
                           slots: int, block: int) -> bool:
    vec = info.get("vec")
    src_vec = _p2_src_vec(src, info) if vec is not None else None
    if src_vec is None or vec is None:
        return False
    nvec = src_vec.shape[1]
    if vec.shape[1] != nvec or vec.shape[0] < slots:
        return False
    grid = (slots, triton.cdiv(nvec, block))
    _p2_copy_unique_kernel[grid](
        src_vec, vec, st["unique_ids"], st["unique_count"], nvec,
        BLOCK=block, num_warps=4,
    )
    return True


def _p2_get_cache_state(w1, w1s, w2, w2s, cache_k: int, max_slots: int,
                       copy_mode: str) -> dict:
    key = (int(w1.data_ptr()), tuple(w1.shape), w1.dtype)
    ent = _P2_CACHE_STATES.get(key)
    if ent is not None:
        return ent[1]
    device = w1.device
    c = {
        "w1": _p2_stage_tensor(w1, cache_k, device, copy_mode),
        "w1s": _p2_stage_tensor(w1s, cache_k, device, copy_mode),
        "w2": _p2_stage_tensor(w2, cache_k, device, copy_mode),
        "w2s": _p2_stage_tensor(w2s, cache_k, device, copy_mode),
        "cache_ids": torch.full((cache_k,), -1, dtype=torch.int32, device=device),
        "cache_last": torch.zeros((cache_k,), dtype=torch.int32, device=device),
        "expert_freq": torch.zeros((int(w1.shape[0]),), dtype=torch.int32, device=device),
        "step": torch.zeros((1,), dtype=torch.int32, device=device),
        "stage_mode": torch.zeros((max_slots,), dtype=torch.int32, device=device),
        "stage_src": torch.zeros((max_slots,), dtype=torch.int32, device=device),
        "cache_copy_src": torch.full((cache_k,), -1, dtype=torch.int32, device=device),
    }
    _P2_CACHE_STATES[key] = (w1, c)
    total = sum(c[k]["bytes"] for k in ("w1", "w1s", "w2", "w2s"))
    _p2_log(
        f"allocated P2.7 cache state device={device} K={cache_k} "
        f"bytes={total / 2**20:.1f} MiB/layer layers={len(_P2_CACHE_STATES)} "
        f"modes=w1:{c['w1']['mode']} w1s:{c['w1s']['mode']} "
        f"w2:{c['w2']['mode']} w2s:{c['w2s']['mode']}"
    )
    return c


def _p2_cache_ready(w1, w1s, w2, w2s, st: dict, cache: dict) -> bool:
    for key, src in (("w1", w1), ("w1s", w1s), ("w2", w2), ("w2s", w2s)):
        info = st[key]
        cinfo = cache[key]
        if info.get("vec") is None or cinfo.get("vec") is None:
            return False
        src_vec = _p2_src_vec(src, info)
        if src_vec is None:
            return False
        nvec = src_vec.shape[1]
        if info["vec"].shape[1] != nvec or cinfo["vec"].shape[1] != nvec:
            return False
    return True


def _p2_stage_copy_with_cache(src: torch.Tensor, info: dict, cinfo: dict,
                              st: dict, cache: dict, slots: int, block: int) -> bool:
    src_vec = _p2_src_vec(src, info)
    dst_vec = info.get("vec")
    cache_vec = cinfo.get("vec")
    if src_vec is None or dst_vec is None or cache_vec is None:
        return False
    nvec = src_vec.shape[1]
    if dst_vec.shape[1] != nvec or cache_vec.shape[1] != nvec:
        return False
    grid = (slots, triton.cdiv(nvec, block))
    _p2_stage_copy_cache_kernel[grid](
        src_vec, cache_vec, st["unique_ids"], cache["stage_mode"],
        cache["stage_src"], dst_vec, st["unique_count"], nvec,
        BLOCK=block, num_warps=4,
    )
    return True


def _p2_cache_insert_tensor(cinfo: dict, info: dict, cache: dict, block: int) -> bool:
    src_vec = info.get("vec")
    dst_vec = cinfo.get("vec")
    if src_vec is None or dst_vec is None:
        return False
    nvec = src_vec.shape[1]
    if dst_vec.shape[1] != nvec:
        return False
    k = dst_vec.shape[0]
    grid = (k, triton.cdiv(nvec, block))
    _p2_cache_insert_kernel[grid](
        src_vec, dst_vec, cache["cache_copy_src"], nvec,
        BLOCK=block, num_warps=4,
    )
    return True


def _p2_get_stage(device, w1, w1s, w2, w2s, max_slots: int, copy_mode: str) -> dict:
    key = (
        str(device),
        tuple(w1.shape[1:]), str(w1.dtype),
        tuple(w1s.shape[1:]), str(w1s.dtype), w1s.stride(0),
        tuple(w2.shape[1:]), str(w2.dtype),
        tuple(w2s.shape[1:]), str(w2s.dtype), w2s.stride(0),
        max_slots, copy_mode,
    )
    st = _P2_STAGE_CACHE.get(key)
    if st is None:
        st = {
            "w1": _p2_stage_tensor(w1, max_slots, device, copy_mode),
            "w1s": _p2_stage_tensor(w1s, max_slots, device, copy_mode),
            "w2": _p2_stage_tensor(w2, max_slots, device, copy_mode),
            "w2s": _p2_stage_tensor(w2s, max_slots, device, copy_mode),
            "safe_ids": torch.zeros((max_slots,), dtype=torch.int32, device=device),
            "unique_ids": torch.zeros((max_slots,), dtype=torch.int32, device=device),
            "local_ids": torch.zeros((max_slots,), dtype=torch.int32, device=device),
            "unique_count": torch.zeros((1,), dtype=torch.int32, device=device),
        }
        total = sum(st[k]["bytes"] for k in ("w1", "w1s", "w2", "w2s"))
        _p2_log(
            f"allocated staging buffers device={device} slots={max_slots} "
            f"bytes={total / 2**30:.3f} GiB copy_mode={copy_mode} "
            f"modes=w1:{st['w1']['mode']} w1s:{st['w1s']['mode']} "
            f"w2:{st['w2']['mode']} w2s:{st['w2s']['mode']} "
            f"dtypes=w1:{w1.dtype}/{w1.element_size()} w1s:{w1s.dtype}/{w1s.element_size()} "
            f"w2:{w2.dtype}/{w2.element_size()} w2s:{w2s.dtype}/{w2s.element_size()} "
            f"strides=w1s{st['w1s']['view'].stride()} w2s{st['w2s']['view'].stride()}"
        )
        _P2_STAGE_CACHE[key] = st
    return st


def _p2_local_ids(device, max_slots: int) -> torch.Tensor:
    key = (str(device), max_slots)
    t = _P2_LOCAL_IDS.get(key)
    if t is None:
        t = torch.arange(max_slots, dtype=torch.int32, device=device)
        _P2_LOCAL_IDS[key] = t
    return t


def _fp8_workspace_shape(
    num_rows: int, num_columns: int, workspace_dtype: torch.dtype
) -> tuple[int, int]:
    """Size an FP8 byte buffer stored in a workspace of another dtype."""
    bytes_per_workspace_element = workspace_dtype.itemsize
    fp8_columns_per_workspace_element = (
        bytes_per_workspace_element // torch.float8_e4m3fn.itemsize
    )
    assert bytes_per_workspace_element % torch.float8_e4m3fn.itemsize == 0
    return (
        num_rows,
        -(-num_columns // fp8_columns_per_workspace_element),
    )


def _valid_deep_gemm_shape(M: int, N: int, K: int) -> bool:
    align = get_mk_alignment_for_contiguous_layout()[0]
    return align <= M and N % align == 0 and K % align == 0


def _valid_deep_gemm(
    hidden_states: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> bool:
    """Check if the given problem size is supported by the DeepGemm grouped
    gemm kernel.  All of M, N, K and the quantization block_shape must be
    aligned by `dg.get_m_alignment_for_contiguous_layout()`.
    """
    if not has_deep_gemm():
        logger.debug_once("DeepGemm disabled: deep_gemm not available.")
        return False

    M = hidden_states.size(0)
    _, K, N = w2.size()

    align = get_mk_alignment_for_contiguous_layout()[0]

    if not _valid_deep_gemm_shape(M, N, K):
        logger.debug_once(
            "DeepGemm disabled due to unaligned problem size. "
            "M: %s, N: %s, K: %s. M should >= %s "
            "and N and K must be multiples of %s. "
            "This is not an error and we will fall back to triton.",
            M,
            N,
            K,
            align,
            align,
        )
        return False
    elif N <= 512:
        logger.debug_once(
            "DeepGemm disabled for N <= 512. M: %s, N: %s, K: %s. "
            "This means we will fallback to triton "
            "for this specific shape for further speed up.",
            M,
            N,
            K,
        )
        return False

    if w1.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
        logger.debug_once(
            "DeepGemm disabled: invalid weight dtype(s). w1.dtype: %s, w2.dtype: %s",
            w1.dtype,
            w2.dtype,
        )
        return False

    if (
        not hidden_states.is_contiguous()
        or not w1.is_contiguous()
        or not w2.is_contiguous()
    ):
        logger.debug_once(
            "DeepGemm disabled: weights or activations not contiguous. "
            "hidden_states.is_contiguous(): %s, w1.is_contiguous(): %s, "
            "w2.is_contiguous(): %s",
            hidden_states.is_contiguous(),
            w1.is_contiguous(),
            w2.is_contiguous(),
        )
        return False

    return True


class DeepGemmExperts(mk.FusedMoEExpertsModular):
    """DeepGemm-based fused MoE expert implementation."""

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        # MXFP8: FP8 e4m3 values + UE8M0 1x32 block scales (Blackwell). Reuses
        # the same grouped GEMM (aliased to fp8_fp4) with recipe (1, 32).
        self.mxfp8 = quant_config.block_shape == [1, 32]
        if self.mxfp8:
            assert quant_config.quant_dtype == "mxfp8"
        else:
            assert quant_config.block_shape == get_mk_alignment_for_contiguous_layout()
            assert quant_config.quant_dtype == torch.float8_e4m3fn
        assert not quant_config.per_act_token_quant
        assert not quant_config.per_out_ch_quant

        self.gemm1_clamp_limit = quant_config.gemm1_clamp_limit
        # Gated-activation params: silu == swigluoai with alpha=1, beta=0.
        # FP8 (silu) configs leave these None, reproducing plain silu.
        self.gemm1_alpha = (
            quant_config.gemm1_alpha if quant_config.gemm1_alpha is not None else 1.0
        )
        self.gemm1_beta = (
            quant_config.gemm1_beta if quant_config.gemm1_beta is not None else 0.0
        )

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    @staticmethod
    def _supports_current_device() -> bool:
        return is_deep_gemm_supported()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        if (weight_key, activation_key) == (kFp8Static128BlockSym, kFp8Dynamic128Sym):
            return True
        # MXFP8 1x32 uses the fp8_fp4 grouped GEMM with recipe (1, 32) — only
        # available on Blackwell (SM100).
        if (weight_key, activation_key) == (kMxfp8Static, kMxfp8Dynamic):
            return current_platform.is_device_capability_family(100)
        return False

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        # silu/swigluoai go through the fused alpha/beta kernel; swiglustep
        # uses the unfused activation path. The fused kernel reads packed w13
        # (gate = first half, up = second half), so it implements the
        # *uninterleaved* SwiGLU-OAI variant.
        return activation in [
            MoEActivation.SILU,
            MoEActivation.SWIGLUSTEP,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        ]

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        assert self.block_shape is not None
        # Use the contiguous-layout M alignment (matches apply()); block_shape[0]
        # is the quant block (1 for MXFP8) and would under-size the workspace.
        block_m = get_mk_alignment_for_contiguous_layout()[0]
        M_sum, align_used = compute_aligned_M_and_alignment(
            M, topk, local_num_experts, block_m, expert_tokens_meta
        )
        assert M_sum % align_used == 0

        activation_out_dim = self.adjust_N_for_activation(N, activation)
        # workspace1 is allocated in the activation dtype by the workspace
        # manager, but is only ever viewed and used as FP8 in apply(). Size it
        # by bytes instead of reserving one BF16/FP16 element per FP8 element.
        workspace1 = _fp8_workspace_shape(
            M_sum,
            max(activation_out_dim, K),
            self.workspace_dtype(self.moe_config.in_dtype),
        )
        workspace2 = (M_sum, max(N, K))
        output = (M, K)
        return (workspace1, workspace2, output)

    def _act_mul_quant(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        activation: MoEActivation,
        expert_ends: torch.Tensor | None = None,
        expert_alignment: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.block_shape is not None
        block_k = self.block_shape[1]
        scale_fmt = DeepGemmQuantScaleFMT.from_oracle()

        M_sum, N = input.size()
        activation_out_dim = self.adjust_N_for_activation(N, activation)

        # silu and swigluoai are both expressible by the fused gated kernel via
        # (alpha, beta): silu uses alpha=1, beta=0; swigluoai uses config values.
        # The fused kernel reads packed w13, hence SWIGLUOAI_UNINTERLEAVE.
        fused_gated = activation in (
            MoEActivation.SILU,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        )

        # 1. DeepGemm UE8M0: fused gate+mul+clamp+quant+pack
        if scale_fmt == DeepGemmQuantScaleFMT.UE8M0:
            if fused_gated:
                return fused_silu_mul_fp8_quant_packed(
                    input=input,
                    output_q=output,
                    group_size=block_k,
                    clamp_limit=self.gemm1_clamp_limit,
                    alpha=self.gemm1_alpha,
                    beta=self.gemm1_beta,
                    expert_ends=expert_ends,
                    expert_alignment=expert_alignment,
                )
            act_out = torch.empty(
                (M_sum, activation_out_dim), dtype=input.dtype, device=input.device
            )
            self.activation(activation, act_out, input)
            a2q, a2q_scale = per_token_group_quant_fp8_packed_for_deepgemm(
                act_out,
                block_k,
                out_q=output,
            )
            return a2q, a2q_scale

        # 2. Hopper / non‑E8M0: prefer the fused gate+mul+quant kernel
        if fused_gated:
            use_ue8m0 = scale_fmt == DeepGemmQuantScaleFMT.FLOAT32_CEIL_UE8M0
            return silu_mul_per_token_group_quant_fp8_colmajor(
                input=input,
                output=output,
                use_ue8m0=use_ue8m0,
                clamp_limit=self.gemm1_clamp_limit,
                group_size=block_k,
                alpha=self.gemm1_alpha,
                beta=self.gemm1_beta,
                expert_ends=expert_ends,
                expert_alignment=expert_alignment,
            )

        # 3. fallback path for non-SiLU activations in non‑UE8M0 cases.
        act_out = torch.empty(
            (M_sum, activation_out_dim), dtype=input.dtype, device=input.device
        )
        self.activation(activation, act_out, input)
        return per_token_group_quant_fp8(
            act_out, block_k, column_major_scales=True, out_q=output
        )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        assert a1q_scale is not None
        assert a2_scale is None
        assert self.block_shape is not None
        assert self.w1_scale is not None
        assert self.w2_scale is not None

        a1q = hidden_states
        _, N, K = w1.size()

        local_num_experts = w1.size(0)
        if global_num_experts == -1:
            global_num_experts = local_num_experts

        assert w2.size(1) == K

        M_sum, _ = compute_aligned_M_and_alignment(
            M=topk_ids.size(0),
            num_topk=topk_ids.size(1),
            local_num_experts=local_num_experts,
            alignment=get_mk_alignment_for_contiguous_layout()[0],
            expert_tokens_meta=expert_tokens_meta,
        )

        a1q_perm = _resize_cache(
            workspace13.view(dtype=torch.float8_e4m3fn), (M_sum, K)
        )
        # Both GEMMs and quantization must agree on the live expert ranges.
        use_psum_layout = (
            not self.mxfp8
            and (
                current_platform.is_device_capability_family(90)
                or (
                    current_platform.is_device_capability_family(100)
                    and DeepGemmQuantScaleFMT.from_oracle()
                    == DeepGemmQuantScaleFMT.UE8M0
                )
            )
            and activation in (MoEActivation.SILU, MoEActivation.SWIGLUOAI_UNINTERLEAVE)
        )
        a1q, a1q_scale, grouped_layout, inv_perm, align_used = deepgemm_moe_permute(
            aq=a1q,
            aq_scale=a1q_scale,
            topk_ids=topk_ids,
            local_num_experts=local_num_experts,
            expert_map=expert_map,
            expert_tokens_meta=expert_tokens_meta,
            aq_out=a1q_perm,
            # MXFP8 uses a 32-element activation-scale group (block_shape[1]);
            # FP8-block keeps the default (128) alignment.
            block_size=self.block_shape[1] if self.mxfp8 else None,
            use_psum_layout=use_psum_layout,
        )
        assert a1q.size(0) == M_sum

        # MXFP8 (1x32) drives the fp8_fp4-aliased grouped GEMM with recipe
        # (1, 32); the FP8 block path keeps the default (128) recipe.
        gemm_kwargs: dict = (
            {"recipe_a": (1, self.block_shape[1]), "recipe_b": (1, self.block_shape[1])}
            if self.mxfp8
            else {}
        )

        if use_psum_layout:
            gemm_kwargs["use_psum_layout"] = True

        # Cap DG's BLOCK_M heuristic at the workspace's per-expert alignment;
        # otherwise the scheduler can pick the wrong expert id from m_indices
        # under cudagraph replay.
        with mk_alignment_scope(align_used):
            mm1_out = _resize_cache(workspace2, (M_sum, N))
            m_grouped_fp8_gemm_nt_contiguous(
                (a1q, a1q_scale),
                (w1, self.w1_scale),
                mm1_out,
                grouped_layout,
                **gemm_kwargs,
            )

            activation_out_dim = self.adjust_N_for_activation(N, activation)
            quant_out = _resize_cache(
                workspace13.view(dtype=torch.float8_e4m3fn), (M_sum, activation_out_dim)
            )
            a2q, a2q_scale = self._act_mul_quant(
                input=mm1_out.view(-1, N),
                output=quant_out,
                activation=activation,
                expert_ends=grouped_layout if use_psum_layout else None,
                expert_alignment=align_used if use_psum_layout else 0,
            )

            mm2_out = _resize_cache(workspace2, (M_sum, K))
            m_grouped_fp8_gemm_nt_contiguous(
                (a2q, a2q_scale),
                (w2, self.w2_scale),
                mm2_out,
                grouped_layout,
                **gemm_kwargs,
            )

        if apply_router_weight_on_input:
            topk_weights = torch.ones_like(topk_weights)

        deepgemm_unpermute_and_reduce(
            a=mm2_out,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            inv_perm=inv_perm,
            expert_map=expert_map,
            output=output,
        )


class DeepGemmFP4Experts(mk.FusedMoEExpertsModular):
    """DeepGemm-based fused MoE expert implementation for FP4 weights.

    Uses m_grouped_fp8_fp4_gemm_nt_contiguous with FP8 activations and
    MXFP4 (FP4 E2M1 packed as uint8) weights. Requires Blackwell-family
    GPUs (SM100 datacenter or SM120 consumer).
    """

    # FP8 activation block size (hardcoded since mxfp4_w4a8 quant config
    # does not set a block_shape on the activation descriptor).
    _ACT_BLOCK_K = 128
    # FP4 weight block size
    _WEIGHT_BLOCK_K = 32

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        assert quant_config.weight_quant_dtype == "mxfp4"
        assert not quant_config.per_act_token_quant
        assert not quant_config.per_out_ch_quant

        self.gemm1_clamp_limit = quant_config.gemm1_clamp_limit

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    @staticmethod
    def _supports_current_device() -> bool:
        from vllm.platforms import current_platform

        return is_deep_gemm_supported() and (
            current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability_family(120)
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (kMxfp4Static, kFp8Dynamic128Sym),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        # SILU has fused gate+mul+quant kernels; SWIGLUSTEP/SITU take the
        # general path (activation applied via self.activation, which forwards
        # the situ betas, then FP8 requant).
        return activation in [
            MoEActivation.SILU,
            MoEActivation.SWIGLUSTEP,
            MoEActivation.SITU,
        ]

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        block_m = get_mk_alignment_for_contiguous_layout()[0]
        M_sum, align_used = compute_aligned_M_and_alignment(
            M, topk, local_num_experts, block_m, expert_tokens_meta
        )
        assert M_sum % align_used == 0

        activation_out_dim = self.adjust_N_for_activation(N, activation)
        # workspace1 holds the permuted and requantized FP8 activations. The
        # workspace manager allocates it in the model activation dtype, so
        # account for the dtype sizes rather than overallocating BF16/FP16.
        workspace1 = _fp8_workspace_shape(
            M_sum,
            max(activation_out_dim, K),
            self.workspace_dtype(self.moe_config.in_dtype),
        )
        workspace2 = (M_sum, max(N, K))
        output = (M, K)
        return (workspace1, workspace2, output)

    def _act_mul_quant(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        activation: MoEActivation,
        expert_ends: torch.Tensor | None = None,
        expert_alignment: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        block_k = self._ACT_BLOCK_K
        scale_fmt = DeepGemmQuantScaleFMT.from_oracle()

        M_sum, N = input.size()
        activation_out_dim = self.adjust_N_for_activation(N, activation)

        if activation == MoEActivation.SILU:
            # Fused gate+mul+quant kernels for the common SILU case.
            if scale_fmt == DeepGemmQuantScaleFMT.UE8M0:
                return fused_silu_mul_fp8_quant_packed(
                    input=input,
                    output_q=output,
                    group_size=block_k,
                    clamp_limit=self.gemm1_clamp_limit,
                    expert_ends=expert_ends,
                    expert_alignment=expert_alignment,
                )
            use_ue8m0 = scale_fmt == DeepGemmQuantScaleFMT.FLOAT32_CEIL_UE8M0
            return silu_mul_per_token_group_quant_fp8_colmajor(
                input=input,
                output=output,
                use_ue8m0=use_ue8m0,
                clamp_limit=self.gemm1_clamp_limit,
            )

        # General gated activations (SWIGLUSTEP, SITU): apply the activation
        # (self.activation forwards the situ betas from moe_config) then
        # FP8-requant into the layout DeepGEMM expects for this scale format.
        act_out = torch.empty(
            (M_sum, activation_out_dim), dtype=input.dtype, device=input.device
        )
        self.activation(activation, act_out, input)
        if scale_fmt == DeepGemmQuantScaleFMT.UE8M0:
            return per_token_group_quant_fp8_packed_for_deepgemm(
                act_out, block_k, use_ue8m0=True, out_q=output
            )
        use_ue8m0 = scale_fmt == DeepGemmQuantScaleFMT.FLOAT32_CEIL_UE8M0
        return per_token_group_quant_fp8(
            act_out,
            block_k,
            column_major_scales=True,
            out_q=output,
            use_ue8m0=use_ue8m0,
        )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        assert a1q_scale is not None
        assert a2_scale is None
        assert self.w1_scale is not None
        assert self.w2_scale is not None

        a1q = hidden_states
        _, N, _ = w1.size()
        # K comes from activations (full hidden dim), not from w1 which is
        # packed FP4 (E, N, K//2).
        K = a1q.size(1)

        # ---- P2 expert staging (env-gated, graph-safe) -------------------
        w1s_eff = self.w1_scale
        w2s_eff = self.w2_scale
        orig_local_experts = w1.size(0)
        alignment = get_mk_alignment_for_contiguous_layout()[0]
        rows = topk_ids.size(0)
        topk = topk_ids.size(1)
        slots = rows * topk
        p2_dedup_enabled = _p2_env_flag("VLLM_P2_DEDUP")
        if (
            _p2_env_flag("VLLM_P2_EXPERT_STAGING")
            and p2_dedup_enabled
            and getattr(w1, "_vllm_is_uva_offloaded", False)
        ):
            _p2_prewarm_triton(w1.device)
        if _p2_env_flag("VLLM_P2_EXPERT_STAGING"):
            max_rows = int(os.environ.get("VLLM_P2_MAX_ROWS", "12"))
            max_slots = int(os.environ.get("VLLM_P2_MAX_SLOTS", "72"))
            is_uva = bool(getattr(w1, "_vllm_is_uva_offloaded", False))
            can = (
                is_uva
                and 0 < rows <= max_rows
                and 0 < slots <= max_slots
                and expert_map is None
                and expert_tokens_meta is None
                and not apply_router_weight_on_input
                and self.w1_scale.shape[0] == orig_local_experts
                and self.w2_scale.shape[0] == orig_local_experts
            )
            m_sum_orig, _ = compute_aligned_M_and_alignment(
                M=rows,
                num_topk=topk,
                local_num_experts=orig_local_experts,
                alignment=alignment,
                expert_tokens_meta=expert_tokens_meta,
            )
            if can:
                m_sum_p2, _ = compute_aligned_M_and_alignment(
                    M=rows,
                    num_topk=topk,
                    local_num_experts=slots,
                    alignment=alignment,
                    expert_tokens_meta=None,
                )
                if m_sum_p2 > m_sum_orig:
                    can = False
                else:
                    _p2_log(
                        f"staging active rows={rows} topk={topk} slots={slots} "
                        f"M_sum {m_sum_orig}->{m_sum_p2} "
                        f"w1{tuple(w1.shape)} w1s{tuple(self.w1_scale.shape)} "
                        f"w2{tuple(w2.shape)} w2s{tuple(self.w2_scale.shape)}"
                    )
            _p2_log(
                f"gate check rows={rows} topk={topk} slots={slots} is_uva={is_uva} "
                f"expert_map={expert_map is not None} meta={expert_tokens_meta is not None} "
                f"can={can} marker={getattr(w1, '_vllm_is_uva_offloaded', None)}"
            )
            if can:
                copy_mode = os.environ.get("VLLM_P2_COPY_MODE", "flat_i64").strip().lower()
                st = _p2_get_stage(
                    w1.device, w1, self.w1_scale, w2, self.w2_scale, max_slots, copy_mode
                )
                raw_ids = topk_ids.reshape(-1)
                dedup_ok = False
                if p2_dedup_enabled and all(
                    st[k].get("vec") is not None for k in ("w1", "w1s", "w2", "w2s")
                ):
                    _p2_dedup_kernel[(1,)](
                        raw_ids, st["unique_ids"], st["local_ids"], st["unique_count"],
                        slots, S_PAD=_P2_S_PAD, num_warps=4,
                    )
                    blk = _p2_copy_block()
                    cache_k = _p2_cache_slots()
                    _p2_log(
                        f"dedup copy path active slots={slots} topk={topk} "
                        f"block={blk} cache_k={cache_k} "
                        f"w1s_strides={st['w1s']['view'].stride()} "
                        f"w2s_strides={st['w2s']['view'].stride()}"
                    )
                    use_cache = False
                    if cache_k > 0:
                        cache = _p2_get_cache_state(
                            w1, self.w1_scale, w2, self.w2_scale,
                            cache_k, max_slots, copy_mode,
                        )
                        use_cache = _p2_cache_ready(
                            w1, self.w1_scale, w2, self.w2_scale, st, cache
                        )
                        if use_cache:
                            _p2_cache_plan_kernel[(1,)](
                                st["unique_ids"], st["unique_count"],
                                cache["cache_ids"], cache["cache_last"],
                                cache["expert_freq"], cache["step"],
                                cache["stage_mode"], cache["stage_src"],
                                cache["cache_copy_src"],
                                K=cache_k, MAX_U=max_slots, num_warps=1,
                            )
                            with torch.no_grad():
                                ok = _p2_stage_copy_with_cache(
                                    w1, st["w1"], cache["w1"], st, cache, slots, blk)
                                ok = ok and _p2_stage_copy_with_cache(
                                    self.w1_scale, st["w1s"], cache["w1s"], st, cache, slots, blk)
                                ok = ok and _p2_stage_copy_with_cache(
                                    w2, st["w2"], cache["w2"], st, cache, slots, blk)
                                ok = ok and _p2_stage_copy_with_cache(
                                    self.w2_scale, st["w2s"], cache["w2s"], st, cache, slots, blk)
                                if not ok:
                                    raise RuntimeError("P2.7 cache stage copy failed after cache_ready")
                                ok = _p2_cache_insert_tensor(cache["w1"], st["w1"], cache, blk)
                                ok = ok and _p2_cache_insert_tensor(cache["w1s"], st["w1s"], cache, blk)
                                ok = ok and _p2_cache_insert_tensor(cache["w2"], st["w2"], cache, blk)
                                ok = ok and _p2_cache_insert_tensor(cache["w2s"], st["w2s"], cache, blk)
                                if not ok:
                                    raise RuntimeError("P2.7 cache insert copy failed after cache_ready")
                            dedup_ok = True
                    if not use_cache:
                        with torch.no_grad():
                            dedup_ok = _p2_copy_unique_tensor(w1, st["w1"], st, slots, blk)
                            dedup_ok = dedup_ok and _p2_copy_unique_tensor(
                                self.w1_scale, st["w1s"], st, slots, blk)
                            dedup_ok = dedup_ok and _p2_copy_unique_tensor(
                                w2, st["w2"], st, slots, blk)
                            dedup_ok = dedup_ok and _p2_copy_unique_tensor(
                                self.w2_scale, st["w2s"], st, slots, blk)
                    if dedup_ok:
                        topk_ids = st["local_ids"][:slots].view_as(topk_ids)
                if not dedup_ok:
                    safe_ids = st["safe_ids"][:slots]
                    torch.clamp(raw_ids, min=0, out=safe_ids)
                    with torch.no_grad():
                        _p2_copy_tensor(w1, st["w1"], safe_ids, slots)
                        _p2_copy_tensor(self.w1_scale, st["w1s"], safe_ids, slots)
                        _p2_copy_tensor(w2, st["w2"], safe_ids, slots)
                        _p2_copy_tensor(self.w2_scale, st["w2s"], safe_ids, slots)
                    topk_ids = _p2_local_ids(w1.device, max_slots)[:slots].view_as(topk_ids)
                w1 = st["w1"]["view"][:slots]
                w2 = st["w2"]["view"][:slots]
                w1s_eff = st["w1s"]["view"][:slots]
                w2s_eff = st["w2s"]["view"][:slots]

        local_num_experts = w1.size(0)
        if global_num_experts == -1:
            global_num_experts = local_num_experts

        M_sum, _ = compute_aligned_M_and_alignment(
            M=topk_ids.size(0),
            num_topk=topk_ids.size(1),
            local_num_experts=local_num_experts,
            alignment=alignment,
            expert_tokens_meta=expert_tokens_meta,
        )

        a1q_perm = _resize_cache(
            workspace13.view(dtype=torch.float8_e4m3fn), (M_sum, K)
        )
        use_psum_layout = current_platform.is_device_capability_family(100)
        a1q, a1q_scale, grouped_layout, inv_perm, align_used = deepgemm_moe_permute(
            aq=a1q,
            aq_scale=a1q_scale,
            topk_ids=topk_ids,
            local_num_experts=local_num_experts,
            expert_map=expert_map,
            expert_tokens_meta=expert_tokens_meta,
            aq_out=a1q_perm,
            use_psum_layout=use_psum_layout,
        )
        assert a1q.size(0) == M_sum

        # Cap DG's BLOCK_M heuristic at the workspace's per-expert alignment;
        # see DeepGemmExperts.apply for rationale.
        with mk_alignment_scope(align_used):
            # FC1: FP8 activations x FP4 weights
            # DeepGEMM 2.4.2 requires FP4-packed weights as int8 (kPackedFP4).
            mm1_out = _resize_cache(workspace2, (M_sum, N))
            m_grouped_fp8_fp4_gemm_nt_contiguous(
                (a1q, a1q_scale),
                (w1.view(torch.int8), w1s_eff),
                mm1_out,
                grouped_layout,
                use_psum_layout=use_psum_layout,
                recipe_a=(1, self._ACT_BLOCK_K),
                recipe_b=(1, self._WEIGHT_BLOCK_K),
            )

            # SiLU+mul and FP8 requant use the same live expert ranges as GEMM.
            activation_out_dim = self.adjust_N_for_activation(N, activation)
            quant_out = _resize_cache(
                workspace13.view(dtype=torch.float8_e4m3fn), (M_sum, activation_out_dim)
            )
            a2q, a2q_scale = self._act_mul_quant(
                input=mm1_out.view(-1, N),
                output=quant_out,
                activation=activation,
                expert_ends=grouped_layout if use_psum_layout else None,
                expert_alignment=align_used if use_psum_layout else 0,
            )

            # FC2: FP8 activations x FP4 weights
            mm2_out = _resize_cache(workspace2, (M_sum, K))
            m_grouped_fp8_fp4_gemm_nt_contiguous(
                (a2q, a2q_scale),
                (w2.view(torch.int8), w2s_eff),
                mm2_out,
                grouped_layout,
                use_psum_layout=use_psum_layout,
                recipe_a=(1, self._ACT_BLOCK_K),
                recipe_b=(1, self._WEIGHT_BLOCK_K),
            )

        if apply_router_weight_on_input:
            topk_weights = torch.ones_like(topk_weights)

        deepgemm_unpermute_and_reduce(
            a=mm2_out,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            inv_perm=inv_perm,
            expert_map=expert_map,
            output=output,
        )
