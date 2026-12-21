#!/usr/bin/env python3
"""P2.5: capture one steady-state TP2 decode trace of the PROMOTED P2 config via vLLM torch profiler.

Runs against the forked profiler-enabled server (default http://127.0.0.1:8194).
Warmup requests are discarded (P6), then a streaming request is started and
/start_profile is called after a few decode tokens; /stop_profile is called
after the stream finishes. Writes a machine-readable summary into /var/tmp/p2-profile.
"""
import json
import os
import sys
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


def stream_chat(messages, max_tokens, label):
    """Stream a chat completion; return token-event timestamps and texts."""
    t_req = time.monotonic()
    r = requests.post(
        f"{BASE}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        stream=True,
        timeout=600,
    )
    if r.status_code != 200:
        raise RuntimeError(f"{label}: HTTP {r.status_code}: {r.text[:1000]}")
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
                events.append((time.monotonic() - t_req, text))
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    t_done = time.monotonic() - t_req
    return {
        "label": label,
        "wall_s": t_done,
        "n_chunks": len(events),
        "events": events,
        "usage": usage,
        "finish_reason": finish,
        "first_token_s": events[0][0] if events else None,
        "text_preview": "".join(x[1] for x in events)[:200],
    }


def summarize(leg):
    ev = [x[0] for x in leg["events"]]
    gaps = [b - a for a, b in zip(ev, ev[1:])]
    gaps_sorted = sorted(gaps)
    if gaps_sorted:
        mid = len(gaps_sorted) // 2
        med = gaps_sorted[mid] if len(gaps_sorted) % 2 else 0.5 * (gaps_sorted[mid - 1] + gaps_sorted[mid])
    else:
        med = None
    return {
        "label": leg["label"],
        "wall_s": round(leg["wall_s"], 4),
        "n_chunks": leg["n_chunks"],
        "first_token_s": None if leg["first_token_s"] is None else round(leg["first_token_s"], 4),
        "median_chunk_gap_ms": None if med is None else round(med * 1000, 3),
        "mean_chunk_gap_ms": None if not gaps else round(1000 * sum(gaps) / len(gaps), 3),
        "min_chunk_gap_ms": None if not gaps else round(1000 * min(gaps), 3),
        "max_chunk_gap_ms": None if not gaps else round(1000 * max(gaps), 3),
        "usage": leg["usage"],
        "finish_reason": leg["finish_reason"],
        "text_preview": leg["text_preview"],
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    summary = {"base": BASE, "model": MODEL}
    try:
        m = requests.get(f"{BASE}/v1/models", timeout=10).json()
        summary["models"] = m
    except Exception as e:
        summary["models_error"] = repr(e)

    summary["metrics_before_all"] = get_metrics()

    warmup_prompts = [
        ("warmup1", [{"role": "user", "content": "Reply with the single word READY."}], 16),
        (
            "warmup2",
            [{"role": "user", "content": "Write the English alphabet A through Z, one letter per line."}],
            40,
        ),
    ]
    summary["warmups"] = []
    for label, msgs, max_tokens in warmup_prompts:
        leg = stream_chat(msgs, max_tokens, label)
        summary["warmups"].append(summarize(leg))

    # Steady-state capture request: stream, start profiler after 5 decode chunks.
    capture_msgs = [
        {
            "role": "user",
            "content": "Count upward from 1, writing one integer per line, and stop at 80. Output only the integers.",
        }
    ]
    t_req = time.monotonic()
    r = requests.post(
        f"{BASE}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": capture_msgs,
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        stream=True,
        timeout=600,
    )
    if r.status_code != 200:
        raise RuntimeError(f"capture: HTTP {r.status_code}: {r.text[:1000]}")
    capture_events = []
    usage = None
    finish = None
    profile_start = None
    profile_stop = None
    start_error = None
    stop_error = None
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
                capture_events.append((time.monotonic() - t_req, text))
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
        # Start profiling after the stream is demonstrably in steady decode.
        if profile_start is None and len(capture_events) >= 5:
            body = {
                "profile_prefix": "p2-c1",
                "delay_iterations": 1,
                "max_iterations": 6,
            }
            try:
                resp = requests.post(f"{BASE}/start_profile", json=body, timeout=30)
                profile_start = {
                    "t_since_req_s": round(time.monotonic() - t_req, 4),
                    "after_chunks": len(capture_events),
                    "status": resp.status_code,
                    "text": resp.text[:500],
                    "body": body,
                }
            except Exception as e:
                start_error = repr(e)
                profile_start = {"error": start_error}
    t_done = time.monotonic() - t_req
    # Stop (idempotent if max_iterations already auto-stopped the profiler).
    try:
        resp = requests.post(f"{BASE}/stop_profile", timeout=120)
        profile_stop = {"t_since_req_s": round(time.monotonic() - t_req, 4), "status": resp.status_code, "text": resp.text[:500]}
    except Exception as e:
        stop_error = repr(e)
        profile_stop = {"error": stop_error}

    legs = []
    summary["capture"] = {
        "wall_s": round(t_done, 4),
        "n_chunks": len(capture_events),
        "first_token_s": round(capture_events[0][0], 4) if capture_events else None,
        "events_relative_s": [round(t, 4) for t, _ in capture_events],
        "gaps_ms": [round(1000 * (b - a), 3) for (a, _), (b, _) in zip(capture_events, capture_events[1:])],
        "usage": usage,
        "finish_reason": finish,
        "text_preview": "".join(x[1] for x in capture_events)[:300],
        "profile_start": profile_start,
        "profile_stop": profile_stop,
    }
    summary["metrics_after_all"] = get_metrics()
    summary["output_dir_listing_before_flush"] = sorted(os.listdir(OUT))
    time.sleep(5)
    summary["output_dir_listing_after_5s"] = sorted(os.listdir(OUT))
    with open(os.path.join(OUT, "capture-summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
