#!/usr/bin/env python3
"""Prefix-reuse boundary probe: two questions over the same long document.

Question: at which document length does prefix reuse stop working?

Observed in the 1M needle sweep: the second and later requests still reported
``cache=0 reuse=full_reset`` at a ~1M-token document, while a 70K document in
production reported ``cache=69632``. This probe locates the boundary by asking
two questions over the same document at 150K / 300K / 600K / 1M tokens and
reading the server-side ``cache=`` and ``reuse=`` fields.

The authoritative fields are server-side. They are read from the container log
when ``--container`` is given; the client timing alone cannot tell a cache hit
from a fast prefill, so treat the log rows as the result and the client wall
time as supporting evidence.

The server must run with a single concurrency slot
(``--max-concurrency 1``): the two requests have to be serial, otherwise the
second request does not observe the state the first one left behind.

Usage:

    python3 eval/qwen4_prefix_reuse_probe.py \\
        --base-url http://127.0.0.1:8080/v1 \\
        --model Qwen4-35B-A3B-NVFP4-MTP1208 \\
        --container ninfer-1208-standby \\
        --out eval/results/qwen4-1208-v100x2-2026-12-24/prefix-reuse.requests.jsonl
"""
import argparse
import json
import os
import re
import subprocess
import time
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

FILLER_IDX = 71
CPT = 5.6875             # measured chars/token on this host
DEFAULT_LENGTHS_TOK = [150_000, 300_000, 600_000, 1_000_000]
Q1 = "In one short sentence, what is this document about?"
Q2 = "Name the single most unusual detail you remember from the material above."


def filler(idx, n_chars):
    """Deterministic filler text of exactly ``n_chars`` characters."""
    out = []
    total = 0
    i = idx
    while total < n_chars:
        p = PARAS[i % len(PARAS)]
        out.append(p)
        total += len(p)
        i += 1
    return "".join(out)[:n_chars]


def log_lines(container):
    out = subprocess.run(["docker", "logs", "--tail", "400", container],
                         capture_output=True, text=True, timeout=60).stdout
    return out.splitlines()


def ask(url, headers, model, doc, q, max_tokens, timeout):
    payload = {"model": model, "messages": [{"role": "user", "content": doc + q}],
               "max_tokens": max_tokens, "temperature": 0.0, "stream": False}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode())
    except Exception as exc:  # noqa: BLE001
        return {"wall_s": round(time.time() - t0, 2), "error": repr(exc)[:200]}
    ch = (body.get("choices") or [{}])[0]
    usage = body.get("usage") or {}
    return {"wall_s": round(time.time() - t0, 2),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "finish": ch.get("finish_reason"),
            "content": ((ch.get("message") or {}).get("content") or "")[:100]}


def done_rows(container):
    """Parse the server's authoritative ``cache=`` / ``reuse=`` fields."""
    rows = []
    for ln in log_lines(container):
        m = re.search(r"\[req (\d+)\] done\b.*?prompt=(\d+)\b.*?gen=(\d+)\b"
                      r".*?cache=(\d+)\b.*?reuse=(\S+)"
                      r".*?ttft=(\d+)ms\b.*?prefill=(\S+).*?decode=(\S+).*?wall=(\S+)s",
                      ln)
        if m:
            rows.append({"req": int(m.group(1)), "prompt": int(m.group(2)),
                         "gen": int(m.group(3)), "cache": int(m.group(4)),
                         "reuse": m.group(5), "ttft_ms": int(m.group(6)),
                         "prefill": m.group(7), "decode": m.group(8),
                         "wall": m.group(9)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default=os.environ.get(
        "NINFER_MODEL_ID", "Qwen4-35B-A3B-NVFP4-MTP1208"))
    ap.add_argument("--api-key", default=os.environ.get("NINFER_API_KEY", ""))
    ap.add_argument("--out", default="eval/results/qwen4-1208-v100x2-2026-12-24/"
                                     "prefix-reuse.requests.jsonl")
    ap.add_argument("--container", default="",
                    help="container to read authoritative cache=/reuse= fields from")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--lengths", default=",".join(str(v) for v in DEFAULT_LENGTHS_TOK),
                    help="comma separated document lengths in tokens")
    args = ap.parse_args()

    url = args.base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = "Bearer " + args.api_key
    lengths = [int(v) for v in args.lengths.split(",") if v.strip()]

    results = []
    with open(args.out, "w", encoding="utf-8") as fh:
        for tok in lengths:
            doc = filler(FILLER_IDX, int(tok * CPT))
            print(f"\n=== document {tok:,} tokens ({len(doc):,} chars) ===", flush=True)
            seen_before = {r["req"] for r in done_rows(args.container)} if args.container else set()
            r1 = ask(url, headers, args.model, doc, Q1, args.max_tokens, args.timeout)
            print(f"  q1 wall={r1.get('wall_s')}s prompt={r1.get('prompt_tokens')} "
                  f"finish={r1.get('finish')}", flush=True)
            r2 = ask(url, headers, args.model, doc, Q2, args.max_tokens, args.timeout)
            print(f"  q2 wall={r2.get('wall_s')}s prompt={r2.get('prompt_tokens')} "
                  f"finish={r2.get('finish')}", flush=True)
            rows = [r for r in done_rows(args.container) if r["req"] not in seen_before] \
                if args.container else []
            for r in rows:
                print(f"    [req {r['req']}] prompt={r['prompt']:,} cache={r['cache']:,} "
                      f"reuse={r['reuse']} ttft={r['ttft_ms']/1000:.1f}s "
                      f"prefill={r['prefill']} decode={r['decode']} wall={r['wall']}s",
                      flush=True)
            row = {"doc_tok": tok, "q1": r1, "q2": r2, "server_rows": rows}
            results.append(row)
            fh.write(json.dumps(row) + "\n")

    print("\n==== prefix reuse boundary ====", flush=True)
    for row in results:
        rows = row["server_rows"]
        c2 = rows[-1]["cache"] if len(rows) >= 2 else None
        reuse = rows[-1]["reuse"] if len(rows) >= 2 else None
        w2 = rows[-1]["wall"] if len(rows) >= 2 else row["q2"].get("wall_s")
        print(f"  document {row['doc_tok']:>9,} tok -> q2 cache={c2} reuse={reuse} "
              f"wall={w2}s", flush=True)


if __name__ == "__main__":
    main()
