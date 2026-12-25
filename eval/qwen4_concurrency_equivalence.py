#!/usr/bin/env python3
"""Greedy output equivalence under concurrent request admission.

For each scenario the same prompt is served twice: once alone, then twice
concurrently. Under greedy decoding the three completions must be identical
character for character. Any divergence is reported with its offset and the
two divergent tails.

The prompt construction is imported from ``qwen4_concurrency_probe`` so both
tools exercise the same bytes on the wire.
"""

import argparse
import json
import os
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qwen4_concurrency_probe as probe


def ask_text(scen, timeout=1800):
    """Submit one streaming request and return (text, metrics)."""
    _, _, max_tok = probe.SCEN[scen]
    body = json.dumps({
        "model": probe.MODEL, "messages": probe.build(scen), "max_tokens": max_tok,
        "temperature": 0.0, "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    hdr = {"Content-Type": "application/json"}
    if probe.API_KEY:
        hdr["Authorization"] = "Bearer " + probe.API_KEY
    req = urllib.request.Request(probe.BASE + "/chat/completions", data=body, headers=hdr)
    t0 = time.time()
    parts = []
    usage = {}
    finish = ""
    err = ""
    ttft = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or [{}]
            delta = choices[0].get("delta", {}) or {}
            # Mirror the probe: a delta carries either visible content or
            # reasoning, never both.
            content = delta.get("content") or delta.get("reasoning_content")
            if content:
                parts.append(content)
                if ttft is None:
                    ttft = time.time() - t0
            fr = choices[0].get("finish_reason")
            if fr:
                finish = fr
    t1 = time.time()
    return "".join(parts), {
        "wall_s": round(t1 - t0, 3),
        "ttft_ms": round(ttft * 1000, 1) if ttft else None,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "finish_reason": finish,
        "error": err,
    }


def ask_concurrent(scen, count, timeout=1800):
    """Submit ``count`` identical requests released at the same instant."""
    results = [None] * count
    barrier = threading.Barrier(count)

    def work(i):
        barrier.wait()
        try:
            results[i] = ask_text(scen, timeout)
        except Exception as e:
            results[i] = ("", {"error": "%s: %s" % (type(e).__name__, e)})

    threads = [threading.Thread(target=work, args=(i,)) for i in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def first_divergence(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get(
        "NINFER_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default=os.environ.get(
        "NINFER_MODEL_ID", "Qwen4-35B-A3B-NVFP4-MTP1208"))
    ap.add_argument("--api-key", default=os.environ.get("NINFER_API_KEY", ""))
    ap.add_argument("--scenarios", default="short,medium")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    probe.BASE = args.base_url
    probe.MODEL = args.model
    probe.API_KEY = args.api_key

    report = {"label": args.label if hasattr(args, "label") else "", "model": args.model,
              "base": args.base_url, "concurrency": args.concurrency, "cases": []}
    all_equal = True
    for scen in args.scenarios.split(","):
        print("[solo] %s" % scen, flush=True)
        solo_text, solo_m = ask_text(scen)
        print("  solo wall=%8.3fs comp=%4s chars=%d %s" % (
            solo_m["wall_s"], solo_m["completion_tokens"], len(solo_text),
            solo_m.get("error", "")), flush=True)
        print("[concurrent x%d] %s" % (args.concurrency, scen), flush=True)
        conc = ask_concurrent(scen, args.concurrency)
        rows = []
        for i, (text, m) in enumerate(conc):
            off = first_divergence(solo_text, text)
            same = off == -1
            # An empty capture proves nothing; report it as void evidence.
            void = not solo_text and not text
            all_equal = all_equal and same and not void
            rows.append({"index": i, "identical": same, "void_evidence": void,
                         "divergence_offset": off, "metrics": m, "chars": len(text)})
            print("  #%d wall=%8.3fs comp=%4s chars=%d identical=%s%s%s" % (
                i, m.get("wall_s", -1), m.get("completion_tokens", 0), len(text), same,
                " VOID" if void else "",
                "" if same else " divergence_at=%d" % off), flush=True)
        report["cases"].append({"scenario": scen, "solo_metrics": solo_m,
                                "solo_chars": len(solo_text), "concurrent": rows})
    report["all_identical"] = all_equal
    with open(args.out, "w") as f:
        f.write(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print("VERDICT: %s" % ("ALL_IDENTICAL" if all_equal else "DIVERGENCE"), flush=True)
    print("=> %s" % args.out, flush=True)
    return 0 if all_equal else 1


if __name__ == "__main__":
    sys.exit(main())
