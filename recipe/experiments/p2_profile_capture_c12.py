#!/usr/bin/env python3
"""P2.5 c=12: capture steady-state TP2 decode trace at concurrency 12 (promoted P2 config).

Starts 12 concurrent streaming chat requests, waits until all 12 have produced >=5 chunks
(steady decode), calls /start_profile (delay=1, max=6, prefix p2-c12), lets requests finish,
then /stop_profile. Writes summary to /var/tmp/p2-profile/capture-summary-c12.json.
"""
import concurrent.futures as cf
import json
import os
import threading
import time
import requests

BASE = os.environ.get("P2_BASE", "http://127.0.0.1:8194")
MODEL = os.environ.get("P2_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1214")
OUT = os.environ.get("P2_OUT", "/var/tmp/p2-profile")


def get_metrics():
    try:
        txt = requests.get(f"{BASE}/metrics", timeout=10).text
        keep = {}
        for line in txt.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            for key in (
                "vllm:generation_tokens_total",
                "vllm:inter_token_latency_seconds_sum",
                "vllm:inter_token_latency_seconds_count",
                "vllm:num_requests_running",
                "vllm:num_requests_waiting",
                "vllm:request_success_total",
            ):
                if line.startswith(key):
                    name = line.split("{")[0]
                    val = float(line.rsplit(" ", 1)[1])
                    keep[name] = keep.get(name, 0.0) + val
        return keep
    except Exception as e:
        return {"error": repr(e)}


def stream_one(i, reached, max_tokens=24, timeout=1800):
    t0 = time.monotonic()
    r = requests.post(
        f"{BASE}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": f"Write a short factual paragraph about the number {i+101}, temperature 0, concise."}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        stream=True,
        timeout=timeout,
    )
    if r.status_code != 200:
        raise RuntimeError(f"req{i}: HTTP {r.status_code}: {r.text[:500]}")
    events = []
    usage = None
    finish = None
    for raw in r.iter_lines(decode_unicode=True):
        if not raw or not raw.startswith("data:"):
            continue
        payload = raw[len("data:"):].strip()
        if payload == "[DONE]":
            break
        try:
            obj = json.loads(payload)
        except Exception:
            continue
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices") or []:
            d = ch.get("delta") or {}
            text = d.get("content") or d.get("reasoning_content") or d.get("reasoning") or ""
            if text:
                events.append((time.monotonic() - t0, text))
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
        if len(events) >= 5:
            reached.set()
    return {
        "i": i,
        "wall_s": round(time.monotonic() - t0, 3),
        "n_chunks": len(events),
        "first_token_s": round(events[0][0], 3) if events else None,
        "usage": usage,
        "finish_reason": finish,
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    summary = {"base": BASE, "model": MODEL, "metrics_before": get_metrics()}
    # warmup discarded
    w = requests.post(
        f"{BASE}/v1/chat/completions",
        json={"model": MODEL, "messages": [{"role": "user", "content": "Reply with the single word READY."}],
              "max_tokens": 8, "temperature": 0.0},
        timeout=300,
    )
    summary["warmup_status"] = w.status_code
    reached = [threading.Event() for _ in range(12)]
    with cf.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(stream_one, i, reached[i]) for i in range(12)]
        all_ready = all(ev.wait(timeout=120) for ev in reached)
        t_start = time.monotonic()
        start_body = {"profile_prefix": "p2-c12", "delay_iterations": 1, "max_iterations": 6}
        try:
            resp = requests.post(f"{BASE}/start_profile", json=start_body, timeout=30)
            summary["profile_start"] = {"all_ready": all_ready, "status": resp.status_code,
                                        "text": resp.text[:500], "body": start_body}
        except Exception as e:
            summary["profile_start"] = {"all_ready": all_ready, "error": repr(e)}
        reqs = [f.result() for f in futs]
        summary["profile_start_elapsed_s"] = round(time.monotonic() - t_start, 3)
        try:
            resp = requests.post(f"{BASE}/stop_profile", timeout=180)
            summary["profile_stop"] = {"status": resp.status_code, "text": resp.text[:500]}
        except Exception as e:
            summary["profile_stop"] = {"error": repr(e)}
    summary["requests"] = reqs
    summary["metrics_after"] = get_metrics()
    time.sleep(3)
    summary["output_dir_listing"] = sorted(os.listdir(OUT))
    with open(os.path.join(OUT, "capture-summary-c12.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
