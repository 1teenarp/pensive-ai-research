#!/usr/bin/env python3
"""P2 accuracy gate: replay the exact baseline requests against the patched fork and compare.

Reads evidence/v41-p2-staging/baseline-accuracy.json, POSTs each request verbatim (same
messages, temperature 0, max_tokens, logprobs true, top_logprobs 5, return_token_ids true)
to the fork at http://127.0.0.1:8195/v1/chat/completions, saves responses to
evidence/v41-p2-staging/patched-accuracy.json, and compares:
  - token_ids: exact list equality per choice
  - chosen-token logprobs: element-wise max abs diff (token-aligned)
  - content/reasoning text equality (informational)
Exits non-zero if token ids differ or the logprob diff is material (>=1e-2).
"""
import json
import sys
import urllib.request

BASE = "http://127.0.0.1:8195/v1/chat/completions"
BASELINE = "evidence/v41-p2-staging/baseline-accuracy.json"
OUT = "evidence/v41-p2-staging/patched-accuracy.json"


def post(payload):
    req = urllib.request.Request(
        BASE, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def main():
    with open(BASELINE) as f:
        baseline = json.load(f)

    results = {}
    failures = []
    for key, entry in baseline.items():
        req = entry["request"]
        resp = entry["response"]
        print(f"== {key}: posting verbatim request (temp={req.get('temperature')}, "
              f"max_tokens={req.get('max_tokens')}) ...", flush=True)
        got = post(req)
        results[key] = {"request": req, "response": got}

        bc = resp["choices"][0]
        gc = got["choices"][0]
        bt = bc.get("token_ids")
        gt = gc.get("token_ids")
        tokens_equal = bt is not None and gt is not None and bt == gt

        blp = bc.get("logprobs", {}).get("content", [])
        glp = gc.get("logprobs", {}).get("content", [])
        n = min(len(blp), len(glp))
        max_diff = 0.0
        tok_mismatch = None
        for i in range(n):
            if blp[i]["token"] != glp[i]["token"] and tok_mismatch is None:
                tok_mismatch = (i, blp[i]["token"], glp[i]["token"])
            max_diff = max(max_diff, abs(blp[i]["logprob"] - glp[i]["logprob"]))
        len_mismatch = len(blp) != len(glp)

        print(f"   content: baseline={bc['message'].get('content')!r} "
              f"patched={gc['message'].get('content')!r}", flush=True)
        print(f"   finish: {bc.get('finish_reason')} vs {gc.get('finish_reason')}", flush=True)
        print(f"   token_ids equal: {tokens_equal} (baseline {len(bt or [])} vs patched {len(gt or [])} tokens)", flush=True)
        print(f"   logprob entries: {len(blp)} vs {len(glp)}; max abs diff over {n}: {max_diff:.3g}", flush=True)
        if tok_mismatch:
            print(f"   FIRST token mismatch at {tok_mismatch[0]}: "
                  f"{tok_mismatch[1]!r} vs {tok_mismatch[2]!r}", flush=True)

        ok = tokens_equal and max_diff < 1e-2 and not len_mismatch
        if not ok:
            failures.append(key)
        print(f"   VERDICT: {'PASS' if ok else 'FAIL'}", flush=True)

    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {OUT}", flush=True)

    if failures:
        print(f"ACCURACY GATE: FAILURE for {failures}", flush=True)
        sys.exit(1)
    print("ACCURACY GATE: PASS (token_ids exact, chosen-token logprobs max abs diff "
          f"< 1e-2)", flush=True)


if __name__ == "__main__":
    main()
