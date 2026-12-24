#!/usr/bin/env python3
"""1M-token needle sweep against a running ``ninfer-serve``.

Answers three questions about a 1,048,576-token serving window:

  1. Does ``--max-context 1048576`` actually accept a ~1,000,000-token prompt?
     A configured limit is not the same as a working one.
  2. How much host memory does the RAM-KV archive need at 1M context, and does it
     fit inside the configured budget?
  3. Is recall actually correct at depth, or does long context silently lose the
     needle?

Method: measure the real characters-per-token ratio of the filler on this host,
convert the needle depths into character offsets with it, then ask one question
per needle. Every request shares the same document prefix, so the run also shows
whether prefix reuse engages.

The corpus is deterministic: one fixed filler index, one fixed needle schedule, so
the prompt token count is stable and two runs are comparable. Do not replace the
filler with tag-length-varying text -- that changes the token count and silently
invalidates comparisons between runs.

Usage:

    python3 eval/qwen4_needle_1m_probe.py \\
        --base-url http://127.0.0.1:8080/v1 \\
        --model Qwen4-35B-A3B-NVFP4-MTP1208 \\
        --out eval/results/qwen4-1208-v100x2-2026-12-24/needle-1m.requests.jsonl

The server must be started with a 1M window, for example
``--max-context 1048576 --ram-kv-window 286720 --ram-kv-ratio 1
--ram-kv-budget-bytes 32000000000 --max-concurrency 1``.

Authoritative per-request server fields (``cache=``, ``reuse=``, prefill and decode
rates) are not returned by the API; read them from the server log:

    docker logs <container> 2>&1 | grep -E '\\[req 11[3-9]\\]|\\[req 12[0-7]\\]'
"""
import argparse
import json
import os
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

FILLER_IDX = 71          # fixed paragraph index -> stable chars/token ratio
DEFAULT_TARGET_TOKENS = 1_000_000
DEFAULT_DEPTHS_TOK = [1, 100_000, 250_000, 500_000, 750_000, 995_000]
DEFAULT_NAMES = ["north vault", "east silo", "west annex", "south tower",
                 "central archive", "upper lab"]
DEFAULT_CODES = ["7741", "2385", "9016", "4472", "6183", "5509"]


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


def mem_gb():
    """Host MemAvailable in GiB -- this is what the RAM-KV archive consumes."""
    try:
        with open("/proc/meminfo") as fh:
            info = {}
            for line in fh:
                k, _, v = line.partition(":")
                info[k] = int(v.split()[0])
        return round(info["MemAvailable"] / 1024 / 1024, 2)
    except Exception:
        return None


def ask(url, headers, model, doc, name, max_tokens, timeout):
    q = (f"What is the verification code for the {name}? "
         "Answer with the 4-digit code only.")
    payload = {"model": model, "messages": [{"role": "user", "content": doc + q}],
               "max_tokens": max_tokens, "temperature": 0.0, "stream": False}
    body_bytes = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body_bytes, headers=headers)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode())
    except Exception as exc:  # noqa: BLE001
        return {"wall_s": round(time.time() - t0, 2), "error": repr(exc)[:400],
                "prompt_tokens": None, "content": "", "reasoning": "",
                "finish": None, "req_mb": round(len(body_bytes) / 1e6, 2)}
    wall = time.time() - t0
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = body.get("usage") or {}
    return {"wall_s": round(wall, 2),
            "req_mb": round(len(body_bytes) / 1e6, 2),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "content": (msg.get("content") or "")[:160],
            "reasoning": (msg.get("reasoning_content") or "")[-200:],
            "finish": choice.get("finish_reason")}


def measure_cpt(url, headers, model, max_tokens, timeout):
    """Measure chars/token for this filler on this host; do not assume 5.68."""
    probe = filler(FILLER_IDX, 400_000)
    r = ask(url, headers, model, probe, DEFAULT_NAMES[0], max_tokens, timeout)
    pt = r.get("prompt_tokens")
    if not pt:
        print("!! chars/token measurement failed:", json.dumps(r), flush=True)
        raise SystemExit(1)
    cpt = 400_000 / pt
    print(f"[CPT] 400,000 chars -> {pt} tokens => {cpt:.4f} chars/token", flush=True)
    return cpt


def build_doc(cpt, depths_tok, names, codes):
    doc_chars = int(DEFAULT_TARGET_TOKENS * cpt)
    pieces = []
    cursor = 0
    for tok, name, code in zip(depths_tok, names, codes):
        at_chars = int(tok * cpt)
        gap = at_chars - cursor
        if gap > 0:
            pieces.append(filler(FILLER_IDX, gap))
            cursor += gap
        needle = f"\n\nThe verification code for the {name} is {code}. Remember it.\n\n"
        pieces.append(needle)
        cursor += len(needle)
    rest = doc_chars - cursor
    if rest > 0:
        pieces.append(filler(FILLER_IDX, rest))
    return "".join(pieces)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default=os.environ.get(
        "NINFER_MODEL_ID", "Qwen4-35B-A3B-NVFP4-MTP1208"))
    ap.add_argument("--api-key", default=os.environ.get("NINFER_API_KEY", ""))
    ap.add_argument("--out", default="eval/results/qwen4-1208-v100x2-2026-12-24/"
                                     "needle-1m.requests.jsonl")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--container", default="",
                    help="optional container name; its log is tailed for KV statistics")
    args = ap.parse_args()

    url = args.base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = "Bearer " + args.api_key

    print(f"target {DEFAULT_TARGET_TOKENS:,} tokens, {args.base_url}, "
          f"model {args.model}", flush=True)
    mem_before = mem_gb()
    print(f"[memory] MemAvailable before = {mem_before} GiB", flush=True)

    cpt = measure_cpt(url, headers, args.model, args.max_tokens, args.timeout)
    doc = build_doc(cpt, DEFAULT_DEPTHS_TOK, DEFAULT_NAMES, DEFAULT_CODES)
    print(f"[document] {len(doc):,} chars (~{len(doc)/cpt:,.0f} tokens), asking per needle",
          flush=True)

    rows = []
    with open(args.out, "w", encoding="utf-8") as fh:
        for tok, name, code in zip(DEFAULT_DEPTHS_TOK, DEFAULT_NAMES, DEFAULT_CODES):
            r = ask(url, headers, args.model, doc, name, args.max_tokens, args.timeout)
            blob = (r.get("content", "") + " " + r.get("reasoning", "")).lower()
            ok = code in blob
            row = {"depth_tok": tok, "depth_frac": round(tok / DEFAULT_TARGET_TOKENS, 4),
                   "name": name, "code": code, "ok": ok,
                   "prompt_tokens": r.get("prompt_tokens"),
                   "completion_tokens": r.get("completion_tokens"),
                   "wall_s": r.get("wall_s"), "finish": r.get("finish"),
                   "req_mb": r.get("req_mb"),
                   "mem_avail_gb": mem_gb(),
                   "answer": r.get("content", "")[:80], "error": r.get("error")}
            rows.append(row)
            print(json.dumps(row), flush=True)
            fh.write(json.dumps(row) + "\n")

    hit = sum(1 for r in rows if r["ok"])
    print(f"==== 1M depth sweep: {hit}/{len(rows)} recalled ====", flush=True)
    for r in rows:
        print(f"  depth={r['depth_tok']:>7} ({r['depth_frac']:.0%}) "
              f"ok={'Y' if r['ok'] else 'N'} wall={r.get('wall_s')}s "
              f"prompt_tok={r.get('prompt_tokens')} "
              f"mem_avail={r.get('mem_avail_gb')}GiB", flush=True)
    print(f"[memory] MemAvailable after = {mem_gb()} GiB (before {mem_before})", flush=True)

    if args.container:
        try:
            out = subprocess.run(["docker", "logs", "--tail", "60", args.container],
                                 capture_output=True, text=True, timeout=60).stdout
            keep = [ln for ln in out.splitlines()
                    if any(k in ln for k in ("ram-kv", "RAM-KV", "kv", "KV", "media"))]
            print("---- server log (KV related) ----", flush=True)
            for ln in keep[-12:]:
                print("   ", ln[:300], flush=True)
        except Exception as exc:  # noqa: BLE001
            print("log fetch failed:", exc, flush=True)


if __name__ == "__main__":
    main()
