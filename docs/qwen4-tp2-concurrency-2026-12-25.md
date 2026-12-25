# Qwen4 TP2 text concurrency on two V100s (2026-12-25)

Status: implemented, built and measured. The Qwen4 package no longer rejects
`--max-concurrency 2` on TP2 text. The route serves two requests at once with
byte-identical greedy output, but it does **not** raise aggregate throughput,
because Qwen4's packed-batch decoders are eight-lane constructs and two TP2
lanes run as two independent per-lane decodes inside one scheduler round.

Everything below was measured on the two-card production host (2× Tesla
V100-SXM2 16 GB, sm_70, CUDA 12.8) on 2026-12-25, with the deployed production
container stopped for each GPU window and restored afterwards.

## 1. The gate was a design decision, not a limit of the engine

`src/targets/qwen4_35b_a3b/package.cpp:121` rejected the whole startup plan
when concurrency exceeded one for anything but TP4 text:

```
Qwen4 requires SM70 TP1/2/4 PP1, concurrency above one only for TP4 text,
and native QSA/RoPE with INT8 group-64 KV
```

The check now admits TP2 and TP4 text. TP1 stays single-request and Vision
stays single-request on every width, because the Vision path reserves one
lane's worth of tower and media state per active request.

RAM-KV also stays single-request. The packed RAM archive is priced for one
lane and is not scaled by `DecoderMemory::for_lanes`, so two lanes would share
one archive. The Qwen4 RAM-KV contract in [serving.md](serving.md) already
states one active request, and the gate keeps that true.

The engine itself was never the limit: `include/ninfer/types.h:26` defines
`kMaximumConcurrency = 8`, and `ConcurrentExecutor` only bounds-checks against
it.

| configuration | before | after |
|---|---|---|
| TP1 text, C>1 | rejected | rejected |
| TP2 text, C>1 | rejected | **admitted** |
| TP4 text, C>1 | admitted | admitted |
| Vision, C>1 (any width) | rejected | rejected |
| RAM-KV, C>1 (any width) | rejected | rejected |

## 2. Why the unlocked route does not buy throughput

`Program::decode_batch` (`src/targets/qwen4_35b_a3b/impl/program.cpp:704`)
has three routes:

1. **native** (`:713`): requires `lanes.size()==8` and `requests_mtp_batch`, and
   drives `TextDecoder::verify_mtp4_batch`.
2. **packed** (`:720`): requires `lanes.size()==8`, and drives
   `DFlash::propose_batch` plus `TextDecoder::verify_external_batch`.
3. **per-lane fallback** (`:794`): `if(!packed) state.decode(budgets[row]);` —
   every other lane count executes one independent forward pass per lane.

With two lanes the third route runs, so a scheduler round performs two separate
forwards instead of one batched one. Both lanes are correct and independent,
but the GPU does not combine their work, so the pair's aggregate decode rate
equals one lane's rate.

The eight-lane routes are not reachable from two cards: the packed verifier's
memory layout, its rank-zero argmax packet layout and its CUDA graph set are
all built for a TP4 domain (`ranks==4` branches in
`src/targets/qwen4_35b_a3b/impl/text_decoder.cpp`, and
`std::array<TextDecoder*,8>` entry points in `text_decoder.h`).

The QUASAR 27B package does have a real TP2 packed-batch route, but it lives
in the shared `src/targets/qwen3_6` family runtime, while the Qwen4 package
carries its own `program.cpp`, `text_decoder.cpp` and `dflash.cpp`. Porting a
two-lane packed verifier to Qwen4 is new kernel work (packed NVFP4 batch
projections at T2..T8 for TP2, a two-rank argmax packet layout, per-lane GDN
completion counters and a two-lane graph capture), not a reconfiguration.

## 3. What C=2 costs in memory

Each lane owns its own runtime state, so C=2 doubles the persistent, GDN,
external-feature and workspace reservation. `--estimate-memory` (no GPU
allocation, no production impact) on the 1208 artifact, TP2, INT8 group-64 KV,
MTP4, pure GPU KV:

| `--max-concurrency` | `--max-context` | weights | KV | state | workspace | total per rank |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 262144 | 11.26 GiB | 2.84 GiB | 3.05 GiB | 0.29 GiB | **17.44 GiB** |
| 2 | 131072 | 11.26 GiB | 1.42 GiB | 2.88 GiB | 0.29 GiB | **15.85 GiB** |
| 2 | 98304 | 11.26 GiB | 1.06 GiB | 2.84 GiB | 0.29 GiB | **15.45 GiB** |
| 2 | 65536 | 11.26 GiB | 0.71 GiB | 2.84 GiB | 0.29 GiB | **15.10 GiB** |

A card holds 15.42 GiB in this deployment (22.52 GiB of weights across two
cards plus 4.16 GiB free after weights). RAM-KV would not relieve the
constraint: `--ram-kv-window 131072` at C=2 and 262144 context plans
**16.04 GiB** per rank, because the RAM-KV state reservation grows with the
lane count as well, and the gate now rejects that combination anyway.

The engine handles an infeasible request cleanly rather than crashing:
`resolve_capacity` (`package.cpp:18-47`) first prices the minimum reservation
and throws `Qwen4 does not have enough free GPU memory for runtime and KV
headroom` when it does not fit, and under `--kv-capacity auto` it binary
searches the largest page count that fits.

## 4. Live measurement

Setup: image `ninfer-v100xn:0.4.2-tp2c`, text only, `--tp 2 --devices 0,1`,
`--max-concurrency 2`, `--max-context 65536`, `--kv-capacity auto`,
`--prefix-cache-tokens 65536`, `--spec mtp --draft-tokens 4`,
`--qwen4-hcx-w16 --qwen4-short-dense-attention --qwen4-mtp4-draft-dense-attention
--qwen4-mtp4-early-verify --lm-head-draft --volta-fast-decode`, greedy,
port 8080. The container reached `/v1/models` in 25 s and reported:

```
KV capacity auto resolved=65536 tokens pages=1024/1024 runtime=3.79 GiB
free-after-weights=4.16 GiB free-after-startup=371.00 MiB headroom=160.00 MiB
```

Per-request decode rates from the server log, and the server's own aggregate
counter for the two-lane intervals:

| workload | single-stream decode | C=2 per-request decode | server aggregate with 2 lanes |
|---|---:|---:|---:|
| short (1456-token prompt) | 358.4 / 383.9 tok/s | 350.1 / 384.7 tok/s | **367.9 tok/s**, `running=2 avg_decode_batch=2.00` |
| medium (11296-token prompt) | 236.6 / 243.2 tok/s | 225.7 / 252.0 tok/s | **222.9 tok/s**, `running=2 avg_decode_batch=2.00` |

The aggregate with two lanes equals the single-lane rate, which is the
signature of the per-lane fallback rather than of a packed batch.

The pair's makespan matches running the two requests back to back (short:
2.22 s concurrent against 2.10 s sequential; medium: 6.55 s against 6.52 s).
The difference is that both requests progress at the same time instead of the
second one waiting for the first to finish.

One prefill still stops the other lane completely — the server reports
`decode=0.0tok/s ... prefilling=1` for the whole prefill window. A long-document
request therefore holds the other lane exactly as it does at C=1.

## 5. Output equivalence

`eval/qwen4_concurrency_equivalence.py` serves the same prompt alone and then
twice concurrently and compares the completions character by character:

| scenario | captured characters | solo vs concurrent #0 | solo vs concurrent #1 |
|---|---:|---|---|
| short | 1169 | identical | identical |
| medium | 1352 | identical | identical |

Greedy decoding at TP2 with two active lanes therefore produces the same
tokens as the single-lane route, and the server reported no error line in
either run.

## 6. The first log line

The first line of the v0.4.2 image was

```
/opt/ninfer/libexec/ninfer-serve: /opt/ninfer/lib/libcurl.so.4: no version
information available (required by /opt/ninfer/libexec/ninfer-serve)
```

The bundled `/opt/ninfer/lib/libcurl.so.4` (873,416 bytes) has an empty
`.gnu.version_d`, so it exports no `CURL_OPENSSL_4` versioned symbols while
`ninfer-serve` requires them. The rebuilt image installs the distribution
`libcurl4t64`, which carries the version definitions, and
`apps/serve/main.cpp` now prints a version banner before the model is loaded:

```
[2026-12-25 10:03:06.056] [info] ninfer-serve: NInfer V100xN v0.4.2 build Dec 25 2026 (CUDA sm_70)
```

The banner follows the deployed v3 container's style
(`Ninfer-volta v0.1.4 build 2026-12-23-19 (nvcc 12.8.93, 70)`). Its version
comes from `project(ninfer VERSION 0.4.2)` in `CMakeLists.txt` through the
`NINFER_VERSION` definition, so the reported version and the released version
cannot drift apart.

## 7. A build defect found on the way

The first source build failed during CMake configuration, not compilation:

```
CMake Error at /build/_deps/cutlass-src/CMakeLists.txt:126 (find_package):
  Could NOT find Python3 (missing: Python3_EXECUTABLE Interpreter)
```

CUTLASS 4.4.2 requires Python 3 to configure, and the root `Dockerfile` did not
install it. The v0.4.2 image was repackaged from a prebuilt tarball, so this
source-build path had never been exercised. The build stage now installs
`python3`.

## 8. Operational record

Three GPU windows were used on 2026-12-25 (10:02–10:04, 10:07–10:10 and 11:02–11:03 server
time). In each, the production container `ninfer-all-Qwen4` was stopped, the
test container ran, and the production container was started again; the trap
restored it even on failure. The standby orchestration
(`/data/docker-compose/ninfer-1208-standby`, image `ninfer-v100:0.4.2`) was not
touched and remained stopped throughout.

The third window verified the [built-in web monitor](serving.md#built-in-web-monitor) on the
final binary and repeated the greedy equivalence check on it.

The raw records are in
[`eval/results/qwen4-tp2-concurrency-2026-12-25/`](../eval/results/qwen4-tp2-concurrency-2026-12-25/results.md):
the per-rank memory plans, the single-stream and two-lane probe runs, the server's own completion
rows, the equivalence records and the monitor verification.

## 9. What this changes

- **Production** is unchanged. It serves the deployed v3 artifact, whose TP2
  route does have a packed batch: `--max-context 393216 --max-concurrency 4`
  measured 271.7 tok/s aggregate there. That remains the production
  configuration.
- **The 1208 standby stays at `--max-concurrency 1`.** On the Qwen4 package
  C=2 buys no aggregate throughput, halves the per-lane context capacity and
  leaves only 371 MiB of GPU slack at 65536 tokens.
- **C=2 on the Qwen4 package is available** for deployments that want a second
  request admitted instead of queued behind a long one, and it is now
  documented as a per-lane route rather than a batched one.
