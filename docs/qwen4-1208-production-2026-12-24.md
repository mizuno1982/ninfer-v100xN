# Qwen4-35B-A3B 1208 on 2x V100: 1M context, RAM-KV and the production balance point (2026-12-24)

Companion to [`eval/results/qwen4-1208-v100x2-2026-12-24/`](../eval/results/qwen4-1208-v100x2-2026-12-24/results.md),
which holds the raw outputs, request logs and per-request server rows behind every number here.
The Chinese long-form record of the same round is in
[`qwen4-1208-production-2026-12-24.zh-CN.md`](qwen4-1208-production-2026-12-24.zh-CN.md).

Host: 2x Tesla V100-SXM2-16GB, 62.74 GiB host RAM, Docker image `ninfer-v100:0.4.2`
(NInfer v0.4.2 / fly). Workload mix: long documents 32K–256K tokens, medium RAG 2K–32K,
short Q&A below 2K, greedy decoding.

## Summary

1. **The 1208 artifact is performance-neutral by itself.** It differs from the w16 base by exactly
   45 tensors (31 `native/mtp/` + 14 `experimental/hcx-w16/draft/`); the remaining 2,080 tensors
   are byte-identical. Measured prefill and decode match the base within noise.
2. **Its value is that it unlocks the RAM-KV preset.** With RAM-KV enabled, the 1208 head raises
   MTP acceptance from 71.9% to 87.5% on a medium prompt and lifts single-stream decode on a 70K
   prompt from 214.8 to 316.1 tok/s, while long-context prefill rises 7.9x because the prefix is
   served from the host archive.
3. **The RAM-KV preset does not work on the w16 base.** Acceptance drops to 53.9% (medium),
   44.7% (turn2) and 54.4% (long), and needle recall at the head of the haystack falls from
   82.1% to 52.5%. The 1208 head is a prerequisite, not an upgrade.
4. **A 1M-token context window works and is recall-correct: 6/6 deep needles, 0% → 99.5% depth.**
   It is a capability ceiling, not a throughput setting — the first 1M request costs ≈11 minutes.
5. **Production was left on the v3 artifact** with `--max-context 393216 --max-concurrency 4`,
   which measured **271.7 tok/s aggregate** on short prompts and a **3.51 s** tail at 32K context —
   faster than the 8-slot variant of the same build (222.8 tok/s, 4.28 s tail). Fewer slots is
   faster here, because the KV pool, not the slot count, is the bottleneck.
6. **The 1208 stack is kept as a standby orchestration** on the same port 8080, blue/green against
   production, for occasional long-context and multimodal use.
7. **Concurrency above one is impossible on this stack, and it is not a configuration problem.**
   `--max-concurrency 2` is rejected by the engine itself at startup, at every context size. The
   standby serves one request at a time and queues up to 16 more; the only queue lever is
   `--pending-timeout-ms`.

## Why the two stacks are not interchangeable

| | production v3 | 1208 candidate |
|---|---|---|
| artifact | `Qwen4-35B-A3B-UD-IQ4_XS` | `model-w8-fc32-mtp1208.ninfer` (46,101,723,148 B) |
| model id | `Qwen4-35B-A3B-UD-IQ4_XS` | `Qwen4-35B-A3B-NVFP4-MTP1208` |
| architecture | `Qwen4ExpForCausalLM`, **text only** | `Qwen4MoeForConditionalGeneration`, **vision tower included** |
| draft window | `--draft-tokens 1` | `--draft-tokens 4` |
| vision | `--vision` is an empty channel | 333 BF16 ViT tensors, 27 blocks, ≈893 MB, `--vision-device cpu` |

The production artifact has no vision tower, so its `--vision` flag enables nothing. The 1208
artifact is the only one of the two that can serve images, at ≈0.2 s per visual patch on CPU.

## The 1M context result

`--max-context 1048576` accepted a 999,466-token prompt (5.69 MB body) and returned the exact
inserted code for all six needles:

| depth | wall | prefill | decode | server `reuse=` | recall |
|---:|---:|---:|---:|---|:-:|
| 0.0% | 672.63 s | 1,490.4 tok/s | 130.3 tok/s | `full_reset` | ✅ |
| 10% | 678.44 s | 1,503.8 tok/s | 143.5 tok/s | `full_reset` | ✅ |
| 25% | 40.89 s | 681.8 tok/s | 153.4 tok/s | `restore_prefix_checkpoint` | ✅ |
| 50% | 30.50 s | 682.3 tok/s | 148.2 tok/s | `restore_prefix_checkpoint` | ✅ |
| 75% | 30.36 s | 682.3 tok/s | 142.6 tok/s | `restore_prefix_checkpoint` | ✅ |
| 99.5% | 30.44 s | 682.7 tok/s | 150.1 tok/s | `restore_prefix_checkpoint` | ✅ |

Three facts drive everything else about 1M:

- **Two cold prefills are needed before reuse engages.** The first two requests both logged
  `cache=0 reuse=full_reset`; the checkpoint only became reusable on the third. A 299K document
  needs one.
- **Restore costs ≈30 µs/token.** That is the entire latency model of a RAM-KV hit: 979,968 tokens
  restored in ≈30 s.
- **RAM-KV at 1M costs ≈19–23 GiB of host RAM** (MemAvailable fell 34.07 → 10.70 GiB during the
  sweep). It fits inside the 32 GB budget, but only with the production stack stopped — two 46 GB
  weight sets cannot be resident on 2x16 GB at the same time.

Prefix reuse degrades smoothly with length and stays linear in restore cost:

| document | 1st question | 2nd question | `cache=` | restore rate |
|---:|---:|---:|---:|---:|
| 149,939 tok | 38.99 s | **5.82 s** | 146,432 | ≈25 µs/token |
| 299,846 tok | 53.05 s | **8.50 s** | 292,864 | ≈28 µs/token |
| 599,660 tok | 152.30 s | **17.96 s** | 585,728 | ≈30 µs/token |
| 999,466 tok | 672.49 s | **30.37 s** | 979,968 | ≈30 µs/token |

A multi-turn append is cheaper still: a follow-up turn on a cached prefix is served by
`append_frontier` with a 246 ms TTFT, against 5,743 ms for the cold request that created it.

## Is 1M the best configuration?

No — it is the **maximum-context** configuration. The productivity answer is different:

| preset | context | what it is good for | cost |
|---|---:|---|---|
| production v3, 384K, 4 slots | 384K | the real workload mix (32K–256K documents, RAG, short Q&A) | none; this is the deployed stack |
| 1208 + RAM-KV, 384K–512K | 384K–512K | same workload with faster single-stream decode and 8x faster long prefill | one 46 GB artifact instead of the v3 one |
| 1208 + RAM-KV, 1M | 1M | documents that genuinely exceed 384K tokens | ≈11 min first request, ≈23 GiB host RAM, one slot |

Real workloads on this host top out at 256K tokens, which the production 384K window already
covers (a 298,799-token document was answered correctly in 83.4 s). The 1M window is insurance
against a workload that has not appeared yet, and the knob that actually matters for latency is
the prefix checkpoint at ≈30 µs/token.

## Same-host A/B

Single stream, prefill / decode tok/s, greedy:

| scenario | production v3 | 1208, no RAM-KV | 1208 + RAM-KV |
|---|---:|---:|---:|
| short | 1,970.9 / 340.7 | 1,980.7 / 346.1 | **2,215.3 / 346.6** |
| medium | 2,856.6 / 307.7 | 2,860.6 / 308.3 | **4,726.3 / 318.3** |
| turn2 | 3,100.0 / 339.7 | 3,179.4 / 340.1 | 4,525.7 / 334.3 |
| long (70K) | 553.3 / 214.8 | 553.2 / 214.9 | **4,359.8 / 316.1** |
| vlong (211K) | — | — | 3,673.7 / 278.2 |
| xlong (299K) | — | — | 3,355.1 / 246.9 |

Column 2 equals column 1: **1208 alone buys nothing.** Column 3 is the RAM-KV preset, and it is
only available on the 1208 head.

## Production configuration change

Applied and verified on 2026-12-24 10:47: `--max-context 262144 --max-concurrency 8` →
**`--max-context 393216 --max-concurrency 4`**, everything else unchanged.

| concurrency | aggregate decode tok/s, short 2K | aggregate decode tok/s, 32K ctx |
|---:|---:|---:|
| C1 | 67.9 | 9.7 |
| C2 | 141.4 | 128.5 |
| C4 | 211.4 | 189.4 |
| C8 | **270.3** | **245.8** |

The paired control on the same 384K build shows why C4 was chosen: with 8 slots the sweep reached
222.8 tok/s aggregate (4.28 s tail at 32K), with 4 slots **271.7 tok/s** (3.51 s tail). The 384K
build reports a 1,572,864-token KV pool, 17,424 MiB pinned in host memory and 727 MiB on device,
leaving 1.23 GiB free VRAM per GPU — the slot count competes with the KV pool, so fewer slots
means more room and a shorter tail. Switchover took 18 s.

## Standby orchestration (1208 + RAM-KV + 1M)

The 1208 stack stays available as a second, separately composed service on the same host and the
same port, switched in and out of service with `up.sh` / `down.sh`. It is mutually exclusive with
production: two 46 GB weight sets do not fit on 2x16 GB, and the RAM-KV archive needs the host
memory that the production stack occupies.

Effective serve command (image `ninfer-v100:0.4.2`, `restart: "no"`, network host, 32 GB shared
memory):

```bash
ninfer-serve \
  --host 0.0.0.0 --port 8080 \
  --model-id Qwen4-35B-A3B-NVFP4-MTP1208 \
  --tp 2 --devices 0,1 \
  --max-context 1048576 --kv-capacity auto --kv-dtype int8 \
  --prefill-chunk 5632 \
  --ram-kv-window 286720 --ram-kv-ratio 1 --ram-kv-budget-bytes 32000000000 \
  --max-concurrency 1 --max-pending-requests 16 --pending-timeout-ms 600000 \
  --prefix-cache-tokens 1048576 \
  --default-max-tokens 32768 --max-output-tokens 0 \
  --greedy --temperature 0.0 \
  --spec mtp --draft-tokens 4 \
  --qwen4-hcx-w16 --qwen4-short-dense-attention \
  --qwen4-mtp4-draft-dense-attention --qwen4-mtp4-early-verify --lm-head-draft \
  --volta-fast-decode \
  --vision --vision-device cpu --vision-max-tokens 4096 --media-preprocess-threads 8 \
  --request-log-jsonl /data/logs/requests.jsonl --log-stats-interval-ms 1000 \
  --preserve-thinking --cors
```

Operational rules that the two real-machine validation rounds established:

- The `.env` must carry the full preset (1048576 / auto / 5632 / 286720 / 1 / 32000000000 / 1 /
  16 / 600000 / 1048576 / 32768 / 0 / mtp / 4). Compose defaults otherwise fall back to the
  262144-token production-style profile.
- The FC32 artifact requires `--qwen4-hcx-w16`, `--qwen4-mtp4-draft-dense-attention`,
  `--qwen4-mtp4-early-verify` and `--lm-head-draft`, and forbids
  `--qwen4-mtp4-target-dense-attention`.
- TP2 plus W16 requires an MTP window of 3 or 4; `--draft-tokens 1` exits with code 1.
- Clients must send the standby `model` id, and `max_tokens` of at least 4096 — NVFP4 thinking
  otherwise consumes the whole budget and the request ends as `finish=length`.
- `--max-concurrency 1` is not a tuning choice but an engine gate (see the next section): Qwen4
  admits more than one active request only in a TP4 text domain, which two V100 cards cannot form.
  A 1M request therefore occupies the only slot for ≈11 minutes, and gateway traffic arriving in
  that window is cancelled by the client after ≈120 s. Serving a 1M stack behind a shared gateway
  needs a separate port, or an upstream queue that tolerates the wait.

Final state at the end of the round: after the 1M measurements the standby was stopped with
`down.sh` at 18:27 CST and production was restored and verified — HTTP 200 on `/v1/models`, a
real chat completion returning content, and `--max-context 393216 --max-concurrency 4` still in
force. The standby container was removed while `/data/docker-compose/ninfer-1208-standby/` and
its `.env` were kept intact, so `up.sh` recreates it in 31–38 s. This is the intended steady
state of a standby service: stopped by default, started when a long-context or multimodal job
needs it.

## The concurrency ceiling is one, and it is an engine gate

Measured on 2026-12-24 20:07–21:05 on the standby itself: the question was whether
`--max-concurrency 2` could be enabled with a smaller context, and whether a smaller context
would cost single-stream throughput. The answer to the first is no, and it is not a tuning
problem.

Handing `--max-concurrency 2` to the v0.4.2 image makes the container load the model and then
exit with code 1:

```
[2026-12-24 21:03:41.921] [error] ninfer-serve: Qwen4 requires SM70 TP1/2/4 PP1,
    concurrency above one only for TP4 text, and native QSA/RoPE with INT8 group-64 KV
```

(`eval/results/qwen4-1208-v100x2-2026-12-24/engine-gate-max-concurrency-2.txt`). Qwen4 admits
more than one active request **only in a TP4 text domain**. Two V100 cards cannot form one, so the
ceiling of this stack is 1. The gate is a property of the v0.4.2 Qwen4 path and is **independent
of the context size**:

| run | `--max-concurrency` | `--max-context` | result |
|---|---:|---:|---|
| R1 | 2 | 1048576 | startup failure (exit code 1, same gate) |
| R1b | 2 | 262144 | startup failure (exit code 1, same gate) |
| R2 | 1 | 524288 | starts normally (ready in 18 s) |

This is not a property of the 1208 artifact: the deployed v3 build serves the same workload with
`--max-concurrency 4` (271.7 tok/s aggregate, section *Production configuration change*).

The gate was removed for the Qwen4 text TP2 route in the ninfer-v100xN source
after this round. The [2026-12-25 TP2 concurrency round](qwen4-tp2-concurrency-2026-12-25.md)
measures the unlocked route: two requests are served at once with byte-identical
greedy output, but the Qwen4 packed verifiers are eight-lane constructs, so a
two-lane round runs two independent forwards and the aggregate decode rate
stays at one lane's rate. The v0.4.2 image measured in this round still
carries the gate.

Halving the context costs single-stream throughput nothing — same host, same instance, same
prompts, greedy:

| metric (C=1) | ctx 1M | ctx 512K | delta |
|---|---:|---:|---:|
| short, cold prefill | 2,123 tok/s | 2,098 tok/s | −1.2% |
| short, cold decode | 365.0 tok/s | 356.6 tok/s | −2.3% |
| medium, cold prefill | 4,750 tok/s | 4,732 tok/s | −0.4% |
| medium, cold decode | 246.2 tok/s | 246.1 tok/s | −0.0% |
| warm decode, short | 383.8 tok/s | 382.7 tok/s | −0.3% |
| warm decode, medium | 253.5 tok/s | 253.2 tok/s | −0.1% |
| two overlapping requests | `max_running=1`, `waiting=1`, second TTFT +0.76–0.88 s | same | still serial |

The real cost of the smaller window is the document ceiling: at 512K the 298,799-token document
still runs (prefill 3,346.8 tok/s, TTFT 89.6 s, decode 227.9 tok/s) while the 880K-token one is
rejected with **HTTP 400**. The resident KV pool grows from 140,864 to 205,824 tokens, because
`auto` gives a smaller `--max-context` more room for KV.

With one slot, "concurrency" is only queueing, and the queue is governed by
`--pending-timeout-ms`. Measured with a long request holding the slot and a short request
submitted 8 s later, and re-measured with the published probe:

| `--pending-timeout-ms` | queued short request |
|---:|---|
| 600000 | waits 86.4 s → **HTTP 200** (released as soon as the long request ends) |
| 30000 | 30.2 s → **HTTP 503 `request_queue_timeout`**: "inference request expired while waiting for admission" |

The gateway timeout of 120 s is shorter than the 600 s queue timeout, so a queued request is
cancelled by the *client* while the server keeps queueing it. Set the pending timeout at or below
the client timeout to get a fast, explicit failure instead.

The raw records of this section are `engine-gate-max-concurrency-2.txt`,
`conc-1208-c1-ctx1m.json`, `conc-1208-c1-ctx512k.json`, `conc-1208-c1-probe.json`,
`ctx512k-xlong-mega.jsonl`, `pend-600000.json` and `pend-30000.json` in
`eval/results/qwen4-1208-v100x2-2026-12-24/`. The published probe reproduced the overlap
serialization directly: the first request was served at TTFT 28.5 ms, the second waited for it at
TTFT 733.9 ms, and the scheduler never reported more than one running request.

The standby therefore ships **two profiles**, switched with `use-profile.sh`
([`deploy/standby-1208/`](../deploy/standby-1208/README.md)):

| profile | context | concurrency | use it for |
|---|---:|---:|---|
| `group-c` (default) | 1048576 | 1 | documents beyond 512K tokens; measured best single-stream rates |
| `agent-512k` | 524288 | 1 | occasional agent/问答 work: same single-stream throughput, worst slot occupancy ≈11 min → ≈3.5–5.5 min, at the price of rejecting >512K documents |

## Reproducing

The probes are `eval/qwen4_needle_1m_probe.py` and `eval/qwen4_prefix_reuse_probe.py`. They are
plain HTTP clients against a running `ninfer-serve`; they do not assume any repository build.

```bash
# 1M needle sweep: 6 needles, depths 0 / 10 / 25 / 50 / 75 / 99.5 %
python3 eval/qwen4_needle_1m_probe.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model Qwen4-35B-A3B-NVFP4-MTP1208 \
  --out eval/results/qwen4-1208-v100x2-2026-12-24/needle-1m.requests.jsonl

# prefix-reuse boundary at 150K / 300K / 600K tokens
python3 eval/qwen4_prefix_reuse_probe.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model Qwen4-35B-A3B-NVFP4-MTP1208 \
  --out eval/results/qwen4-1208-v100x2-2026-12-24/prefix-reuse.requests.jsonl

# authoritative server-side fields (cache= / reuse= / prefill / decode)
docker logs ninfer-1208-standby 2>&1 | grep -E '\[req 11[3-9]\]|\[req 12[0-7]\]'

# single-stream baseline and the overlap probe (server-side prefill/decode attribution)
python3 eval/qwen4_concurrency_probe.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model Qwen4-35B-A3B-NVFP4-MTP1208 \
  --log-jsonl /data/docker-compose/ninfer-1208-standby/data/logs/requests.jsonl \
  --mode all --scenarios short,medium --repeat 2 \
  --overlap-spec short:short-a,short:short-b \
  --out eval/results/qwen4-1208-v100x2-2026-12-24/conc-1208-c1-probe.json

# the queue semantics of a single-slot server (record the server's current
# --pending-timeout-ms in --pending-timeout-ms; the probe does not change it)
python3 eval/qwen4_pending_queue_probe.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model Qwen4-35B-A3B-NVFP4-MTP1208 \
  --pending-timeout-ms 600000 \
  --out eval/results/qwen4-1208-v100x2-2026-12-24/pend-600000.json
```

The needle corpus is deterministic: 5.6875 characters per token measured on this host, one
fixed filler index (71) and a fixed needle schedule, so the prompt token count is stable at
999,466–999,467 tokens and the run is reproducible. Avoid tag-length-varying filler text — it
changes the token count and silently invalidates a comparison between runs.

## Limits of this round

- Every matrix number is single-stream. Aggregate throughput claims come from the separate
  concurrency sweeps in the same results directory.
- The 1208 stack cannot serve more than one request at a time: the engine rejects
  `--max-concurrency 2` at startup for the Qwen4 path on TP2, so the 1M window was necessarily
  measured with `--max-concurrency 1` and no concurrent 1M workload exists.
- The production artifact was not exercised with images, because it has no vision tower.
- `mega` (≈880K tokens) was never run; 1M was the largest document measured.
