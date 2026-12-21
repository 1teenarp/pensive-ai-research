#!/usr/bin/env python3
"""P2.7 long deterministic accuracy gate (cache hit/eviction stress).

Capture the baseline from the canonical server BEFORE teardown, then replay the
same request against the P2.7 fork and compare token_ids / logprobs / text exactly.

Usage:
  python3 p27_long_gate.py capture --url http://127.0.0.1:8094 --out /path/baseline.json
  python3 p27_long_gate.py compare --url http://127.0.0.1:8197 --baseline /path/baseline.json --out /path/result.json
"""
import argparse
import json
import sys
import urllib.request

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REQUEST = {
    "model": MODEL,
    "messages": [{"role": "user", "content":
        "Write a detailed essay about the history of computing, essay number 777, "
        "at least 300 words. Final answer only."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "logprobs": True,
    "top_logprobs": 5,
    "return_token_ids": True,
    "chat_template_kwargs": {"enable_thinking": True},
}


def post(url, payload):
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def compare(ref, got):
    rc = ref["choices"][0]
    gc = got["choices"][0]
    bt, gt = rc.get("token_ids"), gc.get("token_ids")
    tokens_equal = bt is not None and gt is not None and bt == gt
    blp = rc.get("logprobs", {}).get("content", []) or []
    glp = gc.get("logprobs", {}).get("content", []) or []
    n = min(len(blp), len(glp))
    max_diff = 0.0
    first_mismatch = None
    for i in range(n):
        if blp[i]["token"] != glp[i]["token"] and first_mismatch is None:
            first_mismatch = (i, blp[i]["token"], glp[i]["token"])
        max_diff = max(max_diff, abs(blp[i]["logprob"] - glp[i]["logprob"]))
    content_equal = rc["message"].get("content") == gc["message"].get("content")
    reasoning_equal = (rc["message"].get("reasoning") or "") == (gc["message"].get("reasoning") or "")
    finish_equal = rc.get("finish_reason") == gc.get("finish_reason")
    out = {
        "baseline_tokens": len(bt or []),
        "candidate_tokens": len(gt or []),
        "tokens_equal": tokens_equal,
        "logprob_entries": [len(blp), len(glp)],
        "max_logprob_diff": max_diff,
        "first_token_mismatch": first_mismatch,
        "content_equal": content_equal,
        "reasoning_equal": reasoning_equal,
        "finish_equal": finish_equal,
        "baseline_finish": rc.get("finish_reason"),
        "candidate_finish": gc.get("finish_reason"),
    }
    ok = (tokens_equal and len(blp) == len(glp) and max_diff < 1e-3
          and content_equal and reasoning_equal and finish_equal)
    return ok, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["capture", "compare"])
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default="")
    args = ap.parse_args()
    if args.mode == "capture":
        resp = post(args.url, REQUEST)
        with open(args.out, "w") as f:
            json.dump({"request": REQUEST, "response": resp}, f, indent=2)
        c = resp["choices"][0]
        print("captured", len(c.get("token_ids") or []), "tokens, finish",
              c.get("finish_reason"), "->", args.out)
        return 0
    with open(args.baseline) as f:
        ref = json.load(f)["response"]
    got = post(args.url, REQUEST)
    ok, out = compare(ref, got)
    with open(args.out, "w") as f:
        json.dump({"comparison": out, "response": got}, f, indent=2)
    print(json.dumps(out, indent=2))
    print("LONG GATE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
