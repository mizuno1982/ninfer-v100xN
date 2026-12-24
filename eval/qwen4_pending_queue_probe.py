#!/usr/bin/env python3
"""Queue-semantics probe for a single-slot Qwen4 server.

Question: what happens to a second request while the only slot is busy?

A server with ``--max-concurrency 1`` does not fail the second request, it
queues it, and the queue is governed by ``--pending-timeout-ms``. Measured on
2026-12-24 with a long request holding the slot:

* ``--pending-timeout-ms 600000`` -> the queued short request waited 87.3 s and
  then returned **HTTP 200** as soon as the long request released the slot.
* ``--pending-timeout-ms 30000``  -> the queued short request returned
  **HTTP 503 ``request_queue_timeout``** after 30.6 s.

The probe does not change the server configuration; it measures the timeout the
server currently runs with, which the caller records in ``--pending-timeout-ms``.
Because the gateway timeout of this deployment (120 s) is shorter than the
600 s queue timeout, a queued request is cancelled by the *client* while the
server keeps queueing it - set the pending timeout at or below the client
timeout to get an explicit failure instead of a silent one.

Usage::

    python3 eval/qwen4_pending_queue_probe.py \\
        --base-url http://127.0.0.1:8080/v1 \\
        --model Qwen4-35B-A3B-NVFP4-MTP1208 \\
        --pending-timeout-ms 600000 \\
        --out eval/results/qwen4-1208-v100x2-2026-12-24/pend-600000.json
"""
import argparse
import json
import threading
import time
import urllib.error
import urllib.request

PARAS = [
    "The harbour district was rebuilt in 1962 after a fire, and the new warehouses "
    "still follow the original granite facade that survives on the northern row. "
    "Local historians argue that the layout encodes a medieval trade custom in which "
    "goods were measured against the tide rather than against fixed marks. ",
    "Field trials in the northern valley ran for three consecutive seasons and "
    "recorded a measurable difference between the shaded and the exposed plots. "
    "The authors caution that the sample size was modest and that the follow-up "
    "study duplicated none of the soil analysis. ",
    "The committee published its interim report in the spring, together with an "
    "appendix that lists every objection raised at the public hearing. Two of the "
    "objections were later withdrawn in full, and the remaining eight are still "
    "listed as unresolved in the final annex. ",
    "Manufacturing in the region slowed sharply after the merger, and the workforce "
    "age profile shifted as experienced machinists reached retirement age. The "
    "company credits an internal retraining scheme, though the programme closed "
    "before the second wave of apprentices completed their apprenticeship. ",
    "Botanical records from the coastal cliffs describe a vegetation belt that has "
    "moved steadily inland over the past six decades. The prevailing wind direction "
    "is offered as the principal cause, but grazing patterns and the introduction of "
    "a non-native species are both cited in the discussion that follows. ",
    "The archive contains letters written to the observatory by amateur observers "
    "across four provinces, most of whom had no formal training in astronomy. "
    "Several correspondents reported a peculiar glow that the professional records "
    "of the same months do not mention at all. ",
]

TASK = ("\n\n---\nWrite a detailed, structured 250-word summary of the material "
        "above. Organise it with headings and cover every section in order.")


def filler(idx, n_chars):
    out, total, i = [], 0, idx
    while total < n_chars:
        p = PARAS[i % len(PARAS)]
        out.append(p)
        total += len(p)
        i += 1
    return "".join(out)[:n_chars]


def post(base, model, api_key, messages, max_tokens, timeout):
    """One chat request; returns (status, body, elapsed_s)."""
    body = json.dumps({
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": 0.0, "stream": False,
    }).encode()
    hdr = {"Content-Type": "application/json"}
    if api_key:
        hdr["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(base + "/chat/completions", data=body, headers=hdr)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            return r.status, raw, round(time.time() - t0, 3)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        return e.code, raw, round(time.time() - t0, 3)
    except Exception as e:
        return 0, "%s: %s" % (type(e).__name__, e), round(time.time() - t0, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="Qwen4-35B-A3B-NVFP4-MTP1208")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--pending-timeout-ms", type=int, default=0,
                    help="the --pending-timeout-ms the server currently runs with; "
                         "recorded in the output, the probe does not change it")
    ap.add_argument("--hold-chars", type=int, default=1700000,
                    help="prompt size of the request that occupies the slot; the "
                         "default is the 298,799-token document of the 2026-12-24 "
                         "measurement (1,700,000 characters, 5.6875 chars/token)")
    ap.add_argument("--hold-max-tokens", type=int, default=64)
    ap.add_argument("--short-max-tokens", type=int, default=4096)
    ap.add_argument("--settle-s", type=float, default=8.0,
                    help="delay between the slot holder and the queued request")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    hold = [{"role": "user", "content": filler(3, args.hold_chars) + TASK}]
    short = [{"role": "user", "content": "reply with OK"}]

    holder = {}

    def run_holder():
        holder["result"] = post(base, args.model, args.api_key, hold,
                                 args.hold_max_tokens, args.timeout)

    th = threading.Thread(target=run_holder, daemon=True)
    t0 = time.time()
    th.start()
    time.sleep(args.settle_s)

    status, raw, elapsed = post(base, args.model, args.api_key, short,
                                 args.short_max_tokens, args.timeout)
    th.join(timeout=args.timeout)
    hold_res = holder.get("result")

    out = {
        "base": base,
        "model": args.model,
        "pending_timeout_ms": args.pending_timeout_ms,
        "hold_chars": args.hold_chars,
        "settle_s": args.settle_s,
        "queued_request": {
            "http_status": status,
            "elapsed_s": elapsed,
            "body_head": raw[:400],
        },
        "slot_holder": None if hold_res is None else {
            "http_status": hold_res[0],
            "elapsed_s": hold_res[2],
        },
        "probe_wall_s": round(time.time() - t0, 3),
    }
    with open(args.out, "w") as f:
        f.write(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print("queued request: HTTP %s after %.3f s" % (status, elapsed), flush=True)
    if status >= 400:
        print("  body: %s" % raw[:200], flush=True)
    print("=> %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
