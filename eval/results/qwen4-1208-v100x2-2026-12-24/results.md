# Qwen4-35B-A3B 1208 on 2x V100-SXM2-16GB — 1M context, RAM-KV reuse and same-host A/B (2026-12-24)

Measurement round performed on a single host with **2x Tesla V100-SXM2-16GB** (16,384 MiB each),
62.74 GiB host RAM (ECC on), Linux, Docker, image `ninfer-v100:0.4.2`.

Two model artifacts were served one at a time on the same two GPUs:

| role | artifact | model id | notes |
|---|---|---|---|
| production baseline | `Qwen4-35B-A3B-UD-IQ4_XS` (v3, **text only**) | `Qwen4-35B-A3B-UD-IQ4_XS` | no vision tower, `--draft-tokens 1` |
| candidate | `model-w8-fc32-mtp1208.ninfer` (46,101,723,148 B, SHA-256 `9d2a8c44…d0751`) | `Qwen4-35B-A3B-NVFP4-MTP1208` | 1208 MTP head, **vision tower included**, FC32 flag set |

`verify_delta.py` proved the two artifacts differ by exactly **45 tensors** (31 `native/mtp/` +
14 `experimental/hcx-w16/draft/`); the other 2,080 tensors are byte-identical. The 1208 head is
**performance-neutral** — its value is that it unlocks the RAM-KV preset, not that it decodes faster.

Raw outputs in this directory:

| file | content |
|---|---|
| `needle-1m.requests.jsonl` | 1M-token needle sweep, one JSON object per request |
| `needle-1m.txt` | sweep console log (CPT measurement, per-needle wall time, host memory) |
| `prefix-reuse.requests.jsonl` | 150K/300K/600K prefix-reuse probe, two questions per document |
| `prefix-reuse.txt` | probe console log |
| `server-request-rows-113-127.txt` | authoritative `ninfer-serve` completion rows (req 113–129) with `cache=`, `reuse=`, prefill and decode rates |
| `results.json` | machine-readable mirror of this document |
| `prod-v3-cold-baseline.json` | production v3 cold baseline per scenario |
| `prod-v3-qa.requests.jsonl` | production v3 quality-gate answers (32/33) |
| `needle-300k-sweep.jsonl` | 299K-token 8-needle sweep on 1208 (8/8) |
| `standby-1208-bench.jsonl` | standby group-C short/medium/long/vlong matrix |
| `conc-prod-v3-384k-c4.jsonl` | production v3 `--max-context 393216 --max-concurrency 4` concurrency sweep |
| `conc-prod-v3-384k-c8.jsonl` | production v3 384K/8-slot control sweep |
| `conc-1208-warm.jsonl` | 1208 warm concurrency sweep |
| `engine-gate-max-concurrency-2.txt` | 1208 startup with `--max-concurrency 2`: exit code 1 and the engine rejection line |
| `conc-1208-c1-ctx1m.json` | 1208 single-slot probe at `--max-context 1048576` (server-attributed) |
| `conc-1208-c1-ctx512k.json` | the same probe at `--max-context 524288` |
| `conc-1208-c1-probe.json` | output of the published `eval/qwen4_concurrency_probe.py` against the live standby |
| `ctx512k-xlong-mega.jsonl` | 298,799-token document accepted and the 880K-token document rejected at 512K |
| `pend-600000.json` | queued request behind a busy slot, `--pending-timeout-ms 600000` |
| `pend-30000.json` | queued request behind a busy slot, `--pending-timeout-ms 30000` |

## 1. One-million-token context is accepted and recalled (6/6)

`--max-context 1048576` accepted a **999,466-token** prompt (5.69 MB request body) and answered
**6/6** deep needles, from the very first token of the haystack to 99.5% depth. Every answer was
the exact inserted code, `finish=stop`.

| depth | prompt tokens | wall | prefill tok/s | decode tok/s | server `cache=` | server `reuse=` | recall | MemAvailable after |
|---:|---:|---:|---:|---:|---:|---|:-:|---:|
| 1 (0.0%) | 999,466 | 672.63 s | 1,490.4 | 130.3 | 0 | `full_reset` | ✅ | 21.52 GiB |
| 100,000 (10%) | 999,467 | 678.44 s | 1,503.8 | 143.5 | 0 | `full_reset` | ✅ | 23.06 GiB |
| 250,000 (25%) | 999,466 | 40.89 s | 681.8 | 153.4 | 979,968 | `restore_prefix_checkpoint` | ✅ | 10.78 GiB |
| 500,000 (50%) | 999,466 | 30.50 s | 682.3 | 148.2 | 979,968 | `restore_prefix_checkpoint` | ✅ | 10.75 GiB |
| 750,000 (75%) | 999,466 | 30.36 s | 682.3 | 142.6 | 979,968 | `restore_prefix_checkpoint` | ✅ | 10.71 GiB |
| 995,000 (99.5%) | 999,466 | 30.44 s | 682.7 | 150.1 | 979,968 | `restore_prefix_checkpoint` | ✅ | 10.70 GiB |

**A 1M-token window needs two cold prefills before reuse engages.** Requests 113 and 115 both
reported `cache=0 reuse=full_reset`; the checkpoint only became reusable from request 118 onward.
The 299K sweep (8 needles, `needle-300k-sweep.jsonl`) needed just one.

## 2. RAM-KV prefix-reuse boundary

The RAM-KV window is an *approximate history retrieval* window, not a KV cache of the live
sequence: the server keeps a host-memory archive of prefix checkpoints and restores the longest
usable one. `--ram-kv-window 286720` with `--ram-kv-ratio 1` and a 32 GB host budget.

| document | 1st question (cold) | 2nd question | 2nd question `cache=` | 2nd question `reuse=` | restore rate |
|---:|---:|---:|---:|---|---:|
| 149,939 tok | 38.99 s @ 3,970.0 tok/s prefill | **5.82 s** | 146,432 | `restore_prefix_checkpoint` | ≈ 25 µs/token |
| 299,846 tok | 53.05 s @ 2,950.3 tok/s prefill | **8.50 s** | 292,864 | `restore_prefix_checkpoint` | ≈ 28 µs/token |
| 599,660 tok | 152.30 s @ 2,037.0 tok/s prefill | **17.96 s** | 585,728 | `restore_prefix_checkpoint` | ≈ 30 µs/token |
| 999,466 tok | 672.49 s @ 1,490.4 tok/s prefill | **30.37 s** | 979,968 | `restore_prefix_checkpoint` | ≈ 30 µs/token |

Restore cost is linear at **≈30 µs/token** — that is the whole latency model of a RAM-KV hit.
Note that `prefix-reuse.txt` prints `cache=None reuse=None`: the probe's own log-line parser did
not match this server's log format. The authoritative values above come from
`server-request-rows-113-127.txt`, i.e. from `ninfer-serve` itself.

## 3. Append-frontier reuse (multi-turn)

A follow-up turn that appends to an already-cached prefix is served by `append_frontier`, not by
a full checkpoint restore (req 128 → req 129 in `server-request-rows-113-127.txt`):

| request | prompt tokens | `cache=` | `reuse=` | TTFT | decode |
|---:|---:|---:|---|---:|---:|
| 128 | 24,839 | 0 | `full_reset` | 5,743 ms | 296.6 tok/s |
| 129 | 25,070 | 24,839 | `append_frontier` | **246 ms** | 241.2 tok/s |

## 4. Prefill and decode decay with context length (1208)

| context | prefill tok/s | decode tok/s |
|---:|---:|---:|
| ~70,000 | 4,360 | 316 |
| ~150,000 | 3,970 | 205 |
| ~299,000 | 3,355 | 247 |
| ~600,000 | 2,037 | 144 |
| ~999,000 | 1,490–1,504 | 130–153 |

## 5. Same-host A/B: 1208 vs production v3 (2x V100)

Five-quadrant matrix, prefill / decode tok/s, single stream, `--draft-tokens 4` on 1208 and
`--draft-tokens 1` on production v3:

| scenario | prod v3 | 1208 (no RAM-KV) | 1208 + RAM-KV | prod v3 (384K/4 slots) |
|---|---:|---:|---:|---:|
| warm | 989.5 / 343.6 | 911.2 / 330.4 | 996.0 / 322.7 | — |
| short | 1,970.9 / 340.7 | 1,980.7 / 346.1 | **2,215.3 / 346.6** | — |
| rag_a | 1,963.0 / 300.9 | 1,978.3 / 307.5 | 2,206.9 / 303.7 | — |
| medium | 2,856.6 / 307.7 | 2,860.6 / 308.3 | **4,726.3 / 318.3** | — |
| turn2 | 3,100.0 / 339.7 | 3,179.4 / 340.1 | 4,525.7 / 334.3 | — |
| long (70K) | 553.3 / 214.8 | 553.2 / 214.9 | 4,359.8 / 316.1 | — |
| vlong (211K) | — | — | 3,673.7 / 278.2 | — |
| xlong (299K) | — | — | 3,355.1 / 246.9 | — |

**Read this correctly.** 1208 alone is performance-neutral (column 2 ≈ column 1). The gain in
column 3 comes from the RAM-KV preset that the 1208 head makes available: single-stream decode
rises from 214.8 to 316.1 tok/s on a 70K prompt, and long-context prefill rises 7.9x because the
prefix is served from the host archive instead of the GPU.

The **w16 base + RAM-KV** combination (group D) is not usable: MTP accept rate collapses from
71.9% to 53.9% (medium), 69.5% → 44.7% (turn2), 75.8% → 54.4% (long) and needle recall drops
from 82.1% to 52.5% at the head of the haystack. The 1208 head is a prerequisite, not a nicety.

MTP accept rate with 1208 + RAM-KV: 87.5% (medium), 87.7% (turn2), 91.6% (decode), 81.7% (long),
83.9% (vlong).

## 6. Production change verified on 2026-12-24 10:47

Production was moved from `--max-context 262144 --max-concurrency 8` to
**`--max-context 393216 --max-concurrency 4`**, keeping every other flag.

| concurrency | aggregate decode tok/s, short 2K | aggregate decode tok/s, 32K ctx | tail latency, 32K ctx |
|---:|---:|---:|---:|
| C1 | 67.9 | 9.7 | — |
| C2 | 141.4 | 128.5 | — |
| C4 | 211.4 | 189.4 | — |
| C8 | **270.3** | **245.8** | 4.17 s |

The C8 variant of the same 384K build was also measured (66.2 / 141.4 / 212.1 / 222.8, tail
4.28 s) and was **slower** than C4 in the paired run (68.0 / 141.2 / 211.8 / **271.7**, tail
3.51 s). More slots do not create throughput when the KV pool is the shared bottleneck: the
384K build reports a 1,572,864-token KV pool, 17,424 MiB pinned in host memory, 727 MiB on device
and only 1.23 GiB free VRAM per GPU. Cutting slots to 4 frees VRAM, reduces the tail latency and
raises aggregate throughput. Switchover took 18 s.

A 298,799-token document was answered correctly through the new production configuration in
83.4 s. Long / vlong prefill measured 4,180 / 3,850 tok/s and decode 144.0 / 143.8 / 149.3 tok/s;
MTP accept rate 88.2 / 78.9 / 87.3%.

## 7. The concurrency ceiling of this stack is one, and it is an engine gate

Starting the 1208 image with `--max-concurrency 2` loads the model and then exits with code 1:

```
[2026-12-24 21:03:41.921] [error] ninfer-serve: Qwen4 requires SM70 TP1/2/4 PP1,
    concurrency above one only for TP4 text, and native QSA/RoPE with INT8 group-64 KV
```

(`engine-gate-max-concurrency-2.txt`). Qwen4 admits more than one active request only in a **TP4
text** domain, which two V100 cards cannot form, so the ceiling of this stack is 1. The gate is
independent of the context size: `--max-concurrency 2` was rejected at 1M, 512K and 256K alike.
The deployed production build serves the same workload with `--max-concurrency 4` (271.7 tok/s
aggregate), so this is a limitation of the v0.4.2 Qwen4 route, not of the hardware.

### Single-stream at 1M vs 512K

Same host, same instance, same prompts, greedy:

| metric (C=1) | ctx 1M | ctx 512K | delta |
|---|---:|---:|---:|
| short, cold prefill | 2,123 tok/s | 2,098 tok/s | −1.2% |
| short, cold decode | 365.0 tok/s | 356.6 tok/s | −2.3% |
| medium, cold prefill | 4,750 tok/s | 4,732 tok/s | −0.4% |
| medium, cold decode | 246.2 tok/s | 246.1 tok/s | −0.0% |
| warm decode, short | 383.8 tok/s | 382.7 tok/s | −0.3% |
| warm decode, medium | 253.5 tok/s | 253.2 tok/s | −0.1% |

Halving the window costs nothing measurable. What it costs is the document ceiling and the slot
occupancy: the 298,799-token document still runs at 512K (prefill 3,346.8 tok/s, TTFT 89.6 s,
decode 227.9 tok/s) while the 880K-token document is rejected with **HTTP 400**
(`ctx512k-xlong-mega.jsonl`), the resident KV pool grows from 140,864 to 205,824 tokens, and the
worst-case slot occupancy falls from ≈11 min to ≈3.5–5.5 min.

### One slot means queueing, and the queue has a timeout

With the slot occupied by a 298,799-token request, a short request submitted 8 s later:

| `--pending-timeout-ms` | outcome |
|---:|---|
| 600000 | waited **86.4 s** → **HTTP 200** (`pend-600000.json`) |
| 30000 | **HTTP 503** after **30.2 s** (`pend-30000.json`): `{"error":{"code":"request_queue_timeout","message":"inference request expired while waiting for admission","type":"server_error"}}` |

The gateway timeout of this deployment (120 s) is shorter than the 600 s queue timeout, so a queued
request is cancelled by the *client* while the server keeps queueing it. Set the pending timeout at
or below the client timeout to get an explicit failure instead of a silent one.

### Overlapping requests stay serialized

Two short requests submitted simultaneously on the one-slot server
(`conc-1208-c1-probe.json`): the first is served immediately (TTFT 28.5 ms), the second waits for
it (TTFT 733.9 ms, i.e. the first request's whole wall time) and the scheduler never reports more
than `max_running=1`.

The standby therefore ships two profiles, switched with `deploy/standby-1208/use-profile.sh`:
`group-c` (1M, default) and `agent-512k` (512K, same single-stream rates, shorter slot occupancy,
documents above 512K rejected).

## 8. Caveats

- **1M is capability, not throughput.** The 1208 + RAM-KV + 1M preset is the maximum-context
  configuration, not the maximum-productivity one. Real workloads here top out at 256K tokens, so
  1M is insurance, and the actual knob is the prefix checkpoint at ≈30 µs/token.
- **RAM-KV needs host memory.** The 1M archive costs ≈19–23 GiB of host RAM (MemAvailable fell
  from 34.07 GiB to 10.70 GiB during the sweep). The 32 GB budget fits, but only with the
  production stack stopped — two 46 GB weight sets cannot live on 2x16 GB at the same time.
- **One slot serializes everything.** During the 1M sweep the standby held the only
  slot for ≈11 min per cold request; gateway traffic arriving in that window was cancelled by the
  client after ≈120 s (req 114, 116, 117 in `server-request-rows-113-127.txt`). The Qwen4 route of
  this engine refuses more than one active request (§7), so the ways out are a shorter slot
  occupancy (the 512K profile), a shorter pending timeout, or a separate port — not a higher
  `--max-concurrency`.
- **The probes are single-stream.** Every number above is one request at a time; aggregate
  throughput claims come from the separate concurrency sweeps.
- **CPU vision is expensive.** The 1208 artifact carries a 333-tensor BF16 ViT tower (27 blocks,
  ≈893 MB) and `--vision-device cpu` costs ≈0.2 s per visual patch. The production v3 artifact is
  text-only (`Qwen4ExpForCausalLM`, `image_token_id: 248056` absent), so its `--vision` channel is
  empty.
