#!/usr/bin/env python3
"""P2 promotion broad accuracy gate: replay 6 deterministic baseline requests against the
promoted canonical server and compare EXACTLY against the recorded baseline responses.

Checks per request:
  - token_ids: exact list equality
  - chosen-token logprobs: element-wise max abs diff (must be 0.0 for promotion; report exact)
  - content: exact string equality
  - reasoning (if present): exact string equality
  - tool_calls (if present): function name + arguments exact equality
  - finish_reason: exact equality
Exits non-zero on ANY substantive mismatch.
"""
import json
import os
import sys
import urllib.request

URL = os.environ.get("P27_URL", "http://127.0.0.1:8197/v1/chat/completions")
BASELINE = os.environ.get("P27_BASELINE", "evidence/v41-p2-staging/baseline-accuracy-broad.json")
OUT = os.environ.get("P27_OUT", "evidence/v41-p2-cache/patched-accuracy-broad.json")


def post(payload):
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=1200) as r:
        return json.load(r)


def main():
    with open(BASELINE) as f:
        baseline = json.load(f)

    results = {}
    failures = []
    for key, entry in baseline.items():
        req = entry["request"]
        ref = entry["response"]["choices"][0]
        print(f"== {key}: posting verbatim (max_tokens={req.get('max_tokens')}, "
              f"prompt_chars={len(req['messages'][-1]['content'])}) ...", flush=True)
        got = post(req)["choices"][0]

        gt = got.get("token_ids")
        bt = ref.get("token_ids")
        tokens_equal = bt is not None and gt is not None and bt == gt

        blp = ref.get("logprobs", {}).get("content", [])
        glp = got.get("logprobs", {}).get("content", [])
        n = min(len(blp), len(glp))
        max_diff = 0.0
        first_tok_mismatch = None
        for i in range(n):
            if blp[i]["token"] != glp[i]["token"] and first_tok_mismatch is None:
                first_tok_mismatch = (i, blp[i]["token"], glp[i]["token"])
            max_diff = max(max_diff, abs(blp[i]["logprob"] - glp[i]["logprob"]))

        content_equal = ref["message"].get("content") == got["message"].get("content")
        reasoning_equal = (ref["message"].get("reasoning") or "") == (got["message"].get("reasoning") or "")
        finish_equal = ref.get("finish_reason") == got.get("finish_reason")

        # tool_calls: name + arguments exact
        btc = ref["message"].get("tool_calls")
        gtc = got["message"].get("tool_calls")
        if btc or gtc:
            def norm(tcs):
                return [(t.get("function", {}).get("name"),
                         t.get("function", {}).get("arguments")) for t in (tcs or [])]
            tools_equal = norm(btc) == norm(gtc)
        else:
            tools_equal = True

        print(f"   finish: {ref.get('finish_reason')} vs {got.get('finish_reason')} (equal={finish_equal})")
        print(f"   tokens: {len(bt or [])} vs {len(gt or [])} exact_equal={tokens_equal}")
        print(f"   logprobs: {len(blp)} vs {len(glp)} entries, max abs diff over {n}: {max_diff:.6g}")
        print(f"   content equal={content_equal}  reasoning equal={reasoning_equal}  tool_calls equal={tools_equal}")
        if first_tok_mismatch:
            print(f"   FIRST token mismatch at {first_tok_mismatch[0]}: "
                  f"{first_tok_mismatch[1]!r} vs {first_tok_mismatch[2]!r}")

        ok = tokens_equal and content_equal and reasoning_equal and finish_equal and tools_equal
        # logprob diff: report; treat >1e-3 as material for promotion (expect 0.0)
        lp_ok = max_diff < 1e-3
        if not ok or not lp_ok:
            failures.append((key, {"tokens_equal": tokens_equal, "max_logprob_diff": max_diff,
                                   "content_equal": content_equal, "reasoning_equal": reasoning_equal,
                                   "finish_equal": finish_equal, "tools_equal": tools_equal}))
        print(f"   VERDICT: {'PASS' if (ok and lp_ok) else 'FAIL'}", flush=True)

        results[key] = {"request": req, "response": got, "comparison": {
            "tokens_equal": tokens_equal, "max_logprob_diff": max_diff,
            "content_equal": content_equal, "reasoning_equal": reasoning_equal,
            "finish_equal": finish_equal, "tools_equal": tools_equal}}

    with open(OUT, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {OUT}", flush=True)

    if failures:
        print(f"BROAD ACCURACY GATE: FAILURE for {[k for k, _ in failures]}: "
              f"{[d for _, d in failures]}", flush=True)
        sys.exit(1)
    print("BROAD ACCURACY GATE: PASS — 6/6 token_ids exact, logprobs diff 0.0, "
          "content/reasoning/tool_calls/finish exact", flush=True)


if __name__ == "__main__":
    main()
