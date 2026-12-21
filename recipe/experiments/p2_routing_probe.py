#!/usr/bin/env python3
"""P2.3 routing-skew / active-union probe against a --enable-return-routed-experts P2 fork.

Sends non-streaming chat requests, decodes the base64 .npy `routed_experts` field per choice
(shape (num_tokens-1, 40, 6), logical expert ids), extracts pure-decode rows, and reports:
  - c=1: per-token expert frequency/skew, hot-set train/test coverage, consecutive-step reuse
  - c=12: per-step/layer unique union U, union distribution, frequency/skew, hot-set coverage
  - predicted copy-time win vs U and vs a pinned top-H hot-expert cache (27 host layers,
    9,394,176 B/expert, 23.1 GB/s effective copy rate measured in R-125)
Usage: p2_routing_probe.py [--base http://127.0.0.1:8194] [--out /var/tmp/p2-routing]
"""
import argparse
import base64
import concurrent.futures as cf
import io
import json
import math
import os
import time
import requests
import numpy as np

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
B_PER_EXPERT = 9394176  # 0.630 GiB / 72 slots (P2 staging allocation, R-122/R-124)
N_HOST_LAYERS = 27
COPY_MS_P2_5 = 65.749
WALL_MS_P2_5 = 77.552
RESID_C1 = WALL_MS_P2_5 - COPY_MS_P2_5
COPY_BW_BPS = N_HOST_LAYERS * 6 * B_PER_EXPERT / (COPY_MS_P2_5 / 1000.0)

SINGLE_PROMPTS = [
    ("math", "Compute 17*23 and explain the steps concisely."),
    ("code", "Write a small Python function that reverses a linked list iteratively."),
    ("essay", "Write a detailed essay about the history of computing, essay number 500, at least 300 words. Final answer only."),
    ("list", "List the first fifteen prime numbers, separated by commas."),
    ("logic", "If all bloops are razzies and some razzies are lazzies, what can you conclude about bloops? Explain briefly."),
    ("translate", "Translate the sentence 'The quick brown fox jumps over the lazy dog' into French and Spanish."),
]


def bench_prompt(n):
    return {"role": "user", "content":
            f"Write a detailed essay about the history of computing, essay number {n}, at least 300 words. Final answer only."}


def ask(base, label, messages, max_tokens, temperature=1.0, thinking=True):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "ignore_eos": True,
        "chat_template_kwargs": {"enable_thinking": thinking},
        "routed_experts_prompt_start": 0,
    }
    t0 = time.monotonic()
    r = requests.post(f"{base}/v1/chat/completions", json=body, timeout=1800)
    wall = time.monotonic() - t0
    if r.status_code != 200:
        raise RuntimeError(f"{label}: HTTP {r.status_code}: {r.text[:800]}")
    obj = r.json()
    ch = obj["choices"][0]
    b64 = ch.get("routed_experts")
    if not b64:
        raise RuntimeError(f"{label}: response has no routed_experts field")
    arr = np.load(io.BytesIO(base64.b64decode(b64)), allow_pickle=False)
    usage = obj.get("usage") or {}
    P = int(usage.get("prompt_tokens", 0))
    C = int(usage.get("completion_tokens", 0))
    # rows 0..P-1 = prompt forwards (last prompt row produces token 1); pure decode rows = arr[P:]
    decode = arr[P:] if arr.shape[0] > P else arr[-max(C - 1, 0):]
    meta = {
        "label": label, "wall_s": round(wall, 3), "prompt_tokens": P,
        "completion_tokens": C, "arr_shape": list(arr.shape), "dtype": str(arr.dtype),
        "decode_rows": int(decode.shape[0]), "finish_reason": ch.get("finish_reason"),
        "n_layers": int(arr.shape[1]), "topk": int(arr.shape[2]),
    }
    return meta, decode.astype(np.int32, copy=False)


def freq_and_skew(ids_rows, num_experts=384):
    """ids_rows: (N, L, K) int -> per-layer counts, skew, entropy."""
    N, L, K = ids_rows.shape
    counts = np.zeros((L, num_experts), dtype=np.int64)
    flat = ids_rows.reshape(N, L, K)
    for l in range(L):
        v = flat[:, l, :].ravel()
        v = v[v >= 0]
        counts[l] = np.bincount(v, minlength=num_experts)
    out = {"counts": counts}
    tot = counts.sum(axis=1)
    nz = counts > 0
    p = np.divide(counts, np.maximum(tot[:, None], 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)
    norm_ent = ent / math.log2(num_experts)
    sorted_p = np.sort(p, axis=1)[:, ::-1]
    top10 = max(1, int(round(0.10 * num_experts)))
    out.update({
        "distinct_experts_mean": float(nz.sum(axis=1).mean()),
        "distinct_experts_min": int(nz.sum(axis=1).min()),
        "top1_selection_share": float(sorted_p[:, 0].mean()),
        "top8_selection_share": float(sorted_p[:, :8].sum(axis=1).mean()),
        "top16_selection_share": float(sorted_p[:, :16].sum(axis=1).mean()),
        "top10pct_selection_share": float(sorted_p[:, :top10].sum(axis=1).mean()),
        "norm_entropy_mean": float(norm_ent.mean()),
        "norm_entropy_min": float(norm_ent.min()),
        "norm_entropy_max": float(norm_ent.max()),
    })
    return out


def hot_union_cold_fraction(union_sets, hot_ids):
    """union_sets: dict (t,l)->set(ids); hot_ids: (L,H) array per layer top experts."""
    tot = 0
    cold = 0
    for (t, l), s in union_sets.items():
        tot += len(s)
        cold += sum(1 for e in s if e not in hot_ids[l])
    return (cold / tot) if tot else float("nan")


def selection_cold_fraction(ids_rows, hot_ids):
    N, L, K = ids_rows.shape
    tot = ids_rows.size
    if tot == 0:
        return float("nan")
    cold = 0
    for l in range(L):
        hs = hot_ids[l]
        v = ids_rows[:, l, :]
        cold += int((~np.isin(v, hs)).sum())
    return cold / tot


def top_hot(counts, H):
    return np.stack([np.argsort(counts[l])[::-1][:H] for l in range(counts.shape[0])], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8194")
    ap.add_argument("--out", default="/var/tmp/p2-routing")
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = {"base": args.base, "model": MODEL, "max_tokens": args.max_tokens,
               "temperature": args.temperature, "constants": {
                   "bytes_per_expert": B_PER_EXPERT, "host_layers": N_HOST_LAYERS,
                   "copy_ms_p2_5": COPY_MS_P2_5, "wall_ms_p2_5": WALL_MS_P2_5,
                   "resid_c1_ms": RESID_C1, "copy_bw_Bps": COPY_BW_BPS}}
    # server sanity / warmup
    try:
        m = requests.get(f"{args.base}/v1/models", timeout=10).json()
        summary["models_max_model_len"] = m["data"][0].get("max_model_len")
    except Exception as e:
        summary["models_error"] = repr(e)
    wmeta, wdec = ask(args.base, "warmup", [{"role": "user", "content": "Reply with READY."}], 4, 0.0, False)
    summary["warmup"] = wmeta
    print("warmup:", wmeta, flush=True)

    # ---------- c=1 diverse prompts (sequential) ----------
    c1 = []
    c1_decodes = []
    for label, text in SINGLE_PROMPTS:
        meta, dec = ask(args.base, f"c1-{label}", [{"role": "user", "content": text}],
                        args.max_tokens, args.temperature, True)
        print("c1", label, meta, flush=True)
        c1.append(meta)
        np.save(os.path.join(args.out, f"c1-{label}.npy"), dec)
        c1_decodes.append(dec)
    c1_all = np.concatenate([d for d in c1_decodes if d.shape[0] > 0], axis=0)
    c1_freq = freq_and_skew(c1_all)
    c1_counts = c1_freq.pop("counts")
    summary["c1"] = {"requests": c1, "decode_rows_total": int(c1_all.shape[0]),
                     "freq_skew": c1_freq}
    # stability within each prompt: consecutive-step Jaccard of topk sets
    jac1 = []
    prev_overlap1 = []
    for d in c1_decodes:
        for t in range(1, d.shape[0]):
            a = [set(map(int, d[t - 1, l])) for l in range(d.shape[1])]
            b = [set(map(int, d[t, l])) for l in range(d.shape[1])]
            jac1.append(np.mean([len(x & y) / max(len(x | y), 1) for x, y in zip(a, b)]))
            prev_overlap1.append(np.mean([len(x & y) / max(len(y), 1) for x, y in zip(a, b)]))
    summary["c1"]["consecutive_step_jaccard_mean"] = float(np.mean(jac1)) if jac1 else None
    summary["c1"]["prev_union_contains_current_frac"] = float(np.mean(prev_overlap1)) if prev_overlap1 else None
    # split-half c=1 hot set (first half of each prompt train, second half test)
    train_parts = [d[: max(d.shape[0] // 2, 1)] for d in c1_decodes if d.shape[0] > 0]
    test_parts = [d[max(d.shape[0] // 2, 1):] for d in c1_decodes if d.shape[0] > 0]
    c1_train = np.concatenate(train_parts, axis=0)
    c1_test = np.concatenate(test_parts, axis=0) if test_parts else c1_train[:0]
    tf = freq_and_skew(c1_train)
    c1_train_counts = tf["counts"]
    summary["c1"]["hot_split"] = {}
    for H in [4, 8, 16, 32]:
        hot = top_hot(c1_train_counts, H)
        sel_cov = 1.0 - selection_cold_fraction(c1_test, hot)
        union_cov = 1.0 - hot_union_cold_fraction({(t, l): set(int(x) for x in c1_test[t, l]) for t in range(c1_test.shape[0]) for l in range(c1_test.shape[1])}, hot)
        summary["c1"]["hot_split"][str(H)] = {"selection_coverage_test": float(sel_cov),
                                              "union_coverage_test": float(union_cov)}
    print("c1 summary:", json.dumps(summary["c1"]["freq_skew"], indent=1)[:1200], flush=True)

    # ---------- c=12 concurrent (bench-mimic prompts) ----------
    B = args.concurrency
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=B) as ex:
        futs = [ex.submit(ask, args.base, f"c12-{i}", [bench_prompt(500 + i)],
                          args.max_tokens, args.temperature, True) for i in range(B)]
        res = [f.result() for f in futs]
    wall_c12 = time.monotonic() - t0
    metas = [r[0] for r in res]
    decs = [r[1] for r in res]
    for i, d in enumerate(decs):
        np.save(os.path.join(args.out, f"c12-{i}.npy"), d)
    minT = min(d.shape[0] for d in decs)
    arr = np.stack([d[:minT] for d in decs], axis=0)  # (B, T, L, K)
    T, L = arr.shape[1], arr.shape[2]
    print(f"c12 wall={wall_c12:.2f}s minT={minT} arr={arr.shape}", flush=True)
    union_sets = {}
    U = np.zeros((T, L), dtype=np.int16)
    for t in range(T):
        for l in range(L):
            s = set(int(x) for x in arr[:, t, l, :].ravel() if x >= 0)
            union_sets[(t, l)] = s
            U[t, l] = len(s)
    per_layer_mean_U = U.mean(axis=0)
    summary["c12"] = {
        "requests": metas, "wall_s": round(wall_c12, 3), "stacked_shape": list(arr.shape),
        "U_mean": float(U.mean()), "U_min": int(U.min()), "U_max": int(U.max()),
        "U_p50": float(np.percentile(U, 50)), "U_p90": float(np.percentile(U, 90)),
        "U_mean_per_step": [float(x) for x in U.mean(axis=1)],
        "U_mean_per_layer": [float(x) for x in per_layer_mean_U],
        "U_hist": {str(int(k)): int(v) for k, v in zip(*np.unique(U, return_counts=True))},
    }
    # flatten tokens for frequency/skew: (T*B, L, K)
    c12_flat = np.transpose(arr, (1, 0, 2, 3)).reshape(T * B, L, arr.shape[3])
    f12 = freq_and_skew(c12_flat)
    c12_counts = f12.pop("counts")
    summary["c12"]["freq_skew"] = f12
    # step stability (union sets over B tokens)
    jac12 = []
    ovl12 = []
    for t in range(1, T):
        for l in range(L):
            a = union_sets[(t - 1, l)]
            b = union_sets[(t, l)]
            jac12.append(len(a & b) / max(len(a | b), 1))
            ovl12.append(len(a & b) / max(len(b), 1))
    summary["c12"]["consecutive_step_union_jaccard_mean"] = float(np.mean(jac12)) if jac12 else None
    summary["c12"]["prev_union_contains_current_frac"] = float(np.mean(ovl12)) if ovl12 else None
    # split-half train/test hot sets on c12 steps
    half = max(T // 2, 1)
    train_flat = np.transpose(arr[:, :half], (1, 0, 2, 3)).reshape(half * B, L, arr.shape[3])
    test_sets = {k: v for k, v in union_sets.items() if k[0] >= half}
    test_flat = np.transpose(arr[:, half:], (1, 0, 2, 3)).reshape((T - half) * B, L, arr.shape[3])
    if test_flat.shape[0] == 0:
        test_flat = train_flat
        test_sets = {k: v for k, v in union_sets.items() if k[0] < half}
    tf12 = freq_and_skew(train_flat)
    tr_counts = tf12["counts"]
    summary["c12"]["hot_split_train_half"] = {}
    for H in [4, 8, 16, 32, 64, 128]:
        hot = top_hot(tr_counts, H)
        union_cov = 1.0 - hot_union_cold_fraction(test_sets, hot)
        sel_cov = 1.0 - selection_cold_fraction(test_flat, hot)
        summary["c12"]["hot_split_train_half"][str(H)] = {
            "union_coverage_test": float(union_cov),
            "selection_coverage_test": float(sel_cov),
            "vram_GiB": float(N_HOST_LAYERS * H * B_PER_EXPERT / 2**30),
            "pred_test_copy_reduction_frac": float(union_cov),
        }
    # cross-workload: c=1-train hot set applied to c=12 test
    summary["c12"]["hot_from_c1_train"] = {}
    for H in [4, 8, 16, 32]:
        hot = top_hot(c1_train_counts, H)
        union_cov = 1.0 - hot_union_cold_fraction(test_sets, hot)
        summary["c12"]["hot_from_c1_train"][str(H)] = {
            "union_coverage_test": float(union_cov),
            "vram_GiB": float(N_HOST_LAYERS * H * B_PER_EXPERT / 2**30),
        }
    # predicted wall vs U curve
    def pred_wall(Uval, resid_ms=RESID_C1):
        return resid_ms + N_HOST_LAYERS * Uval * B_PER_EXPERT / COPY_BW_BPS * 1000.0
    summary["prediction"] = {
        "copy_bw_GBps": COPY_BW_BPS / 1e9,
        "residual_c1_ms": RESID_C1,
        "wall_vs_U_c1_residual": {str(u): round(pred_wall(u, RESID_C1), 2) for u in [6, 12, 16, 24, 32, 48, 62, 72]},
        "c12_observed_trace_wall_ms": 164.468,
        "c12_trace_residual_ms": 164.468 - 142.532,
        "wall_c12_observed_U_mean_pred": round(pred_wall(float(U.mean()), 164.468 - 142.532), 2),
    }
    # predicted c1/c12 effect of hot cache from measured coverage
    preds = {}
    for H in [8, 16, 32]:
        c1_cov = summary["c1"]["hot_split"].get(str(H), {}).get("union_coverage_test", float("nan"))
        c12_cov = summary["c12"]["hot_split_train_half"].get(str(H), {}).get("union_coverage_test", float("nan"))
        Ueff1 = 6.0 * (1.0 - c1_cov)
        Ueff12 = float(U.mean()) * (1.0 - c12_cov)
        preds[str(H)] = {
            "c1_cov": c1_cov, "c12_cov": c12_cov,
            "c1_pred_wall_ms": round(pred_wall(Ueff1, RESID_C1), 2),
            "c1_pred_gain_pct": round(100.0 * (1.0 - pred_wall(Ueff1, RESID_C1) / WALL_MS_P2_5), 2),
            "c12_pred_wall_ms": round(pred_wall(Ueff12, 164.468 - 142.532), 2),
            "c12_pred_gain_pct": round(100.0 * (1.0 - pred_wall(Ueff12, 164.468 - 142.532) / 164.468), 2),
        }
    summary["prediction"]["hot_cache"] = preds
    summary["done"] = True
    out_path = os.path.join(args.out, "routing-summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== KEY RESULTS ===", flush=True)
    print(json.dumps({
        "c1_freq_skew": summary["c1"]["freq_skew"],
        "c1_hot_split": summary["c1"]["hot_split"],
        "c12_U_mean": summary["c12"]["U_mean"],
        "c12_U_hist": summary["c12"]["U_hist"],
        "c12_freq_skew": summary["c12"]["freq_skew"],
        "c12_hot_split": summary["c12"]["hot_split_train_half"],
        "c12_hot_from_c1": summary["c12"]["hot_from_c1_train"],
        "c12_stability": {
            "jaccard": summary["c12"]["consecutive_step_union_jaccard_mean"],
            "prev_contains": summary["c12"]["prev_union_contains_current_frac"]},
        "c1_stability": {
            "jaccard": summary["c1"]["consecutive_step_jaccard_mean"],
            "prev_contains": summary["c1"]["prev_union_contains_current_frac"]},
        "prediction": summary["prediction"],
    }, indent=2), flush=True)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
