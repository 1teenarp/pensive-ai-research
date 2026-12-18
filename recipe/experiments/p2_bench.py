#!/usr/bin/env python3
"""P2 fork benchmark — campaign §4 protocol on the P2 staging fork (:8195).

Same protocol as R-102/R-108/R-109 (knee-sweep-seqs12.py): distinct essay prompts,
max_tokens=384, temp 1.0, enable_thinking true; one warmup request discarded (P6);
windowed /metrics deltas for ITL + generation tokens (P5); 2-3 passes per level.
Usage: p2_bench.py --port 8195 --levels 1,12 --passes 3 --out out.json
"""
import argparse
import json
import time
import urllib.request
import concurrent.futures as cf

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"


def prompt(n):
    return {"role": "user", "content":
        f"Write a detailed essay about the history of computing, essay number {n}, at least 300 words. Final answer only."}


def ask(port, n, max_tokens=384):
    body = json.dumps({"model": MODEL, "messages": [prompt(n)],
                       "max_tokens": max_tokens, "temperature": 1.0,
                       "chat_template_kwargs": {"enable_thinking": True}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        resp = json.load(r)
    t1 = time.time()
    return {"n": n, "tok": resp["usage"]["completion_tokens"],
            "prompt_tok": resp["usage"]["prompt_tokens"], "wall": t1 - t0,
            "finish": resp["choices"][0]["finish_reason"]}


def metrics(port):
    out = {}
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30) as r:
        for line in r.read().decode().splitlines():
            if line.startswith(("vllm:inter_token_latency_seconds_sum", "vllm:inter_token_latency_seconds_count",
                                "vllm:generation_tokens_total")):
                k, _, v = line.rpartition(" ")
                if "{" in k:
                    out[k.split("{")[0]] = out.get(k.split("{")[0], 0.0) + float(v)
    return out


def dmetrics(a, b):
    return {k: b.get(k, 0.0) - a.get(k, 0.0) for k in set(a) | set(b)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8195)
    ap.add_argument("--levels", default="1,12")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--prompt-base", type=int, default=500)
    args = ap.parse_args()

    results = []
    w = ask(args.port, 499, 32)
    print(f"warmup: {w['tok']} tok in {w['wall']:.1f}s (discarded)", flush=True)

    base = args.prompt_base
    for c in (int(x) for x in args.levels.split(",")):
        for p in range(args.passes):
            m0 = metrics(args.port)
            t0 = time.time()
            with cf.ThreadPoolExecutor(max_workers=c) as ex:
                rs = list(ex.map(lambda i: ask(args.port, base + p * 100 + i), range(c)))
            wall = time.time() - t0
            m1 = metrics(args.port)
            d = dmetrics(m0, m1)
            gen = d.get("vllm:generation_tokens_total", 0.0)
            itl_ms = 1000.0 * d.get("vllm:inter_token_latency_seconds_sum", 0.0) / d.get("vllm:inter_token_latency_seconds_count", 1.0) if d.get("vllm:inter_token_latency_seconds_count") else float("nan")
            agg = gen / wall
            r = {
                "level": c, "pass": p,
                "reqs": [{k: round(v, 3) if isinstance(v, float) else v for k, v in x.items()} for x in rs],
                "wall_s": round(wall, 2),
                "metrics_gen_tokens": gen,
                "client_completion_tokens": sum(x["tok"] for x in rs),
                "aggregate_tok_s_metrics": round(agg, 3),
                "aggregate_tok_s_client": round(sum(x["tok"] for x in rs) / wall, 3),
                "windowed_ITL_ms": round(itl_ms, 1),
                "per_stream_tok_s": round(agg / c, 3),
                "finishes": [x["finish"] for x in rs],
            }
            results.append(r)
            print(f"c={c} pass{p+1}: metrics-aggregate {agg:.2f} tok/s, client-aggregate "
                  f"{r['aggregate_tok_s_client']:.2f} tok/s, windowed ITL {itl_ms:.1f} ms, "
                  f"wall {wall:.1f}s, gen {gen:.0f} tok, finishes={r['finishes']}", flush=True)

    out = args.out or f"/tmp/opencode/p2-bench-{int(time.time())}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
