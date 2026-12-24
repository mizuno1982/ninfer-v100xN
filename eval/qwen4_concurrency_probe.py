#!/usr/bin/env python3
"""Concurrency probe for a single-slot Qwen4 server (1208 standby).

Question: does the Qwen4 route on two V100 cards really run more than one request
at a time, and does a smaller ``--max-context`` slow the single stream down?

Answer measured on 2026-12-24: ``--max-concurrency 2`` is rejected by the engine
itself at startup ("Qwen4 requires SM70 TP1/2/4 PP1, concurrency above one only for
TP4 text, and native QSA/RoPE with INT8 group-64 KV"), at every context size. The
probe therefore measures what is left: the single-stream rate at two context
sizes and the behaviour of two overlapping requests on a one-slot server.

Modes:

* ``single``   -- run each scenario serially; this is the single-stream rate.
* ``overlap``  -- submit several requests at once and read the scheduler state
                  from the server log; on a one-slot server the second request
                  must sit in ``waiting`` until the first one releases the slot.
* ``all``      -- single, then overlap.

Metrics
-------
Client side: time to the first content chunk (TTFT) and
``usage.completion_tokens / (wall - ttft)`` as the decode rate.

Server side (optional, needs ``--log-jsonl``): the ``throughput`` events of the
server's ``--request-log-jsonl`` file carry ``scheduler.running`` /
``decode_ready`` / ``prefilling`` / ``waiting`` and the per-second token rates;
the ``request_done`` events carry the authoritative prefill and decode timings.
The client timing alone cannot prove that two requests overlapped, so treat the
scheduler fields as the result and the client rates as supporting evidence.

Usage::

    python3 eval/qwen4_concurrency_probe.py \\
        --base-url http://127.0.0.1:8080/v1 \\
        --model Qwen4-35B-A3B-NVFP4-MTP1208 \\
        --mode all \\
        --out eval/results/qwen4-1208-v100x2-2026-12-24/conc-c1-baseline.jsonl
"""
import argparse
import json
import os
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:8080/v1"
MODEL = "Qwen4-35B-A3B-NVFP4-MTP1208"
API_KEY = ""
LOG = ""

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

# scenario -> (filler index, prompt characters, max_tokens)
SCEN = {
    "short":  (1, 8000, 256),
    "medium": (2, 64000, 256),
    "long":   (3, 400000, 256),
}


def filler(idx, n_chars):
    out, total, i = [], 0, idx
    while total < n_chars:
        p = PARAS[i % len(PARAS)]
        out.append(p)
        total += len(p)
        i += 1
    return "".join(out)[:n_chars]


def build(scen):
    idx, chars, _ = SCEN[scen]
    return [{"role": "user", "content": filler(idx, chars) + TASK}]


def ask(scen, tag, timeout=1800):
    """Submit one streaming request and return the client-side metrics."""
    _, _, max_tok = SCEN[scen]
    body = json.dumps({
        "model": MODEL, "messages": build(scen), "max_tokens": max_tok,
        "temperature": 0.0, "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    hdr = {"Content-Type": "application/json"}
    if API_KEY:
        hdr["Authorization"] = "Bearer " + API_KEY
    req = urllib.request.Request(BASE + "/chat/completions", data=body, headers=hdr)
    t0 = time.time()
    ttft = None
    chunks = 0
    usage = {}
    finish = ""
    err = ""
    try:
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
                content = delta.get("content") or delta.get("reasoning_content")
                if content:
                    chunks += 1
                    if ttft is None:
                        ttft = time.time() - t0
                fr = choices[0].get("finish_reason")
                if fr:
                    finish = fr
    except Exception as e:  # a client timeout or disconnect is a result, not a crash
        err = "%s: %s" % (type(e).__name__, e)
    t1 = time.time()
    comp = usage.get("completion_tokens", 0)
    prompt = usage.get("prompt_tokens", 0)
    dec_window = max((t1 - t0) - (ttft or 0.0), 1e-6)
    return {
        "tag": tag, "scenario": scen,
        "start": t0, "end": t1, "wall_s": round(t1 - t0, 3),
        "ttft_ms": round(ttft * 1000, 1) if ttft else None,
        "prompt_tokens": prompt, "completion_tokens": comp,
        "decode_tps": round(comp / dec_window, 2) if comp else None,
        "chunks": chunks, "finish_reason": finish, "error": err,
    }


def attach_server(rows, done):
    """Attach the nearest server-side completion row to every client row."""
    pool = list(done)
    for r in rows:
        best, best_d = None, 1e9
        for d in pool:
            ts = d["ts"]
            if r["start"] - 1.5 <= ts <= r["end"] + 2.5:
                dist = abs(ts - r["end"])
                if dist < best_d:
                    best, best_d = d, dist
        if best is None:
            continue
        pool.remove(best)
        r["srv"] = best
        dec = best.get("decode_s")
        pre = best.get("prefill_s")
        if dec and best.get("comp"):
            r["srv_decode_tps"] = round(best["comp"] / dec, 2)
        if pre and best.get("prefill_tok"):
            r["srv_prefill_tps"] = round(best["prefill_tok"] / pre, 2)
        if best.get("ttft_s") is not None:
            r["srv_ttft_ms"] = round(best["ttft_s"] * 1000, 1)


def server_view(t_from, t_to):
    """Read the throughput and request_done events of the server log window."""
    thr, done = [], []
    if not LOG:
        return thr, done
    try:
        with open(LOG) as f:
            for line in f:
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                ts = e.get("timestamp_unix_ms", 0) / 1000.0
                if not (t_from <= ts <= t_to):
                    continue
                if e.get("event") == "throughput":
                    thr.append({
                        "ts": round(ts, 3),
                        "sched": e.get("scheduler", {}),
                        "tps": e.get("throughput_tokens_per_second", {}),
                        "tok": e.get("tokens", {}),
                        "spec": e.get("speculative", {}),
                    })
                elif e.get("event") == "request_done":
                    r = e.get("result", {})
                    tm = e.get("timings_seconds", {})
                    done.append({
                        "ts": round(ts, 3),
                        "prompt": r.get("prompt_tokens"),
                        "comp": r.get("completion_tokens"),
                        "prefill_tok": r.get("computed_prefill_tokens"),
                        "reuse": r.get("prefix_reuse_path"),
                        "cache_hit": r.get("prefix_cache_hit_tokens"),
                        "finish": r.get("finish_reason"),
                        "accept": e.get("speculative", {}).get("accepted_tokens"),
                        "drafted": e.get("speculative", {}).get("drafted_tokens"),
                        "ttft_s": tm.get("ttft"),
                        "decode_s": tm.get("decode"),
                        "prefill_s": tm.get("prefill"),
                        "total_s": tm.get("total"),
                    })
    except FileNotFoundError:
        pass
    return thr, done


def summarize(thr, done, rows):
    run_max = max([t["sched"].get("running", 0) for t in thr], default=0)
    dr_max = max([t["sched"].get("decode_ready", 0) for t in thr], default=0)
    wait_max = max([t["sched"].get("waiting", 0) for t in thr], default=0)
    pre_max = max([t["sched"].get("prefilling", 0) for t in thr], default=0)
    busy = [t for t in thr if (t["sched"].get("running", 0) or t["sched"].get("decode_ready", 0)
                              or t["sched"].get("prefilling", 0))]
    agg_dec = round(sum(t["tps"].get("decode", 0) for t in busy) / max(len(busy), 1), 2)
    agg_pre = round(sum(t["tps"].get("prefill", 0) for t in busy) / max(len(busy), 1), 2)
    return {
        "requests": rows,
        "server": {
            "throughput_events": len(thr),
            "busy_events": len(busy),
            "max_running": run_max, "max_decode_ready": dr_max,
            "max_prefilling": pre_max, "max_waiting": wait_max,
            "agg_decode_tps_busy_avg": agg_dec,
            "agg_prefill_tps_busy_avg": agg_pre,
            "request_done": done,
        },
    }


def phase_single(scen, repeat):
    rows = []
    for i in range(repeat):
        r = ask(scen, "single-%s-%d" % (scen, i))
        rows.append(r)
        print("  %-22s wall=%8.3fs ttft=%9.1fms comp=%4s decode=%7s t/s %s" % (
            r["tag"], r["wall_s"], r["ttft_ms"] or -1, r["completion_tokens"],
            r["decode_tps"], r["error"]), flush=True)
    return rows


def phase_overlap(specs):
    """specs: [(scenario, tag), ...]; all of them are submitted at the same time."""
    results = [None] * len(specs)
    barrier = threading.Barrier(len(specs))

    def work(i, scen, tag):
        try:
            barrier.wait()
            results[i] = ask(scen, tag)
        except Exception as e:  # keep the row: a dropped request is a result too
            now = time.time()
            results[i] = {"tag": tag, "scenario": scen, "start": now, "end": now,
                          "wall_s": 0.0, "ttft_ms": None, "prompt_tokens": 0,
                          "completion_tokens": 0, "decode_tps": None, "chunks": 0,
                          "finish_reason": "", "error": "%s: %s" % (type(e).__name__, e)}

    threads = []
    t0 = time.time()
    for i, (scen, tag) in enumerate(specs):
        th = threading.Thread(target=work, args=(i, scen, tag))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    t1 = time.time()
    rows = [r for r in results if r]
    for r in rows:
        print("  %-22s wall=%8.3fs ttft=%9.1fms comp=%4s decode=%7s t/s %s" % (
            r["tag"], r["wall_s"], r["ttft_ms"] or -1, r["completion_tokens"],
            r["decode_tps"], r["error"]), flush=True)
    thr, done = server_view(t0 - 1, t1 + 1)
    return rows, thr, done


def print_rows(rows):
    for r in rows:
        print("  %-24s wall=%8.3fs ttft=%9.1fms srv_ttft=%9.1fms comp=%4s "
              "dec=%7s t/s srv_dec=%7s t/s pre=%8s t/s reuse=%-18s %s" % (
                  r["tag"], r["wall_s"], r["ttft_ms"] or -1, r.get("srv_ttft_ms", -1),
                  r["completion_tokens"], r["decode_tps"], r.get("srv_decode_tps"),
                  r.get("srv_prefill_tps"), (r.get("srv") or {}).get("reuse"),
                  r["error"]), flush=True)


def main():
    global BASE, MODEL, API_KEY, LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get(
        "NINFER_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default=os.environ.get(
        "NINFER_MODEL_ID", "Qwen4-35B-A3B-NVFP4-MTP1208"))
    ap.add_argument("--api-key", default=os.environ.get("NINFER_API_KEY", ""))
    ap.add_argument("--log-jsonl", default=os.environ.get("NINFER_LOG_JSONL", ""),
                    help="server --request-log-jsonl file; empty disables the "
                         "server-side attribution")
    ap.add_argument("--mode", default="all", choices=["single", "overlap", "all"])
    ap.add_argument("--scenarios", default="short,medium")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--overlap-spec", default="short:short,medium:short",
                    help="overlap combinations, format scen:tag,scen:tag")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    BASE = args.base_url
    MODEL = args.model
    API_KEY = args.api_key
    LOG = args.log_jsonl

    out = {"label": args.label, "mode": args.mode, "model": MODEL,
           "base": BASE, "server_log": LOG, "phases": []}

    if args.mode in ("single", "all"):
        print("[single] scenarios=%s repeat=%d" % (args.scenarios, args.repeat), flush=True)
        t0 = time.time()
        rows = []
        for s in args.scenarios.split(","):
            rows += phase_single(s, args.repeat)
        t1 = time.time()
        thr, done = server_view(t0 - 1, t1 + 1)
        attach_server(rows, done)
        print_rows(rows)
        out["phases"].append(dict(summarize(thr, done, rows), phase="single"))

    if args.mode in ("overlap", "all"):
        specs = []
        for part in args.overlap_spec.split(","):
            scen, tag = part.split(":")
            specs.append((scen, tag))
        print("[overlap] combinations=%s" % (specs,), flush=True)
        rows, thr, done = phase_overlap(specs)
        attach_server(rows, done)
        print_rows(rows)
        out["phases"].append(dict(summarize(thr, done, rows), phase="overlap"))

    with open(args.out, "w") as f:
        f.write(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print("=> %s" % args.out, flush=True)
    for ph in out["phases"]:
        s = ph["server"]
        print("[%s] max_running=%s decode_ready=%s prefilling=%s waiting=%s "
              "agg_decode=%s t/s agg_prefill=%s t/s" % (
                  ph["phase"], s["max_running"], s["max_decode_ready"],
                  s["max_prefilling"], s["max_waiting"],
                  s["agg_decode_tps_busy_avg"], s["agg_prefill_tps_busy_avg"]), flush=True)


if __name__ == "__main__":
    main()
