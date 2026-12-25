# Qwen4 TP2 text concurrency and the ported web monitor — 2x V100-SXM2-16GB (2026-12-25)

Round performed on the production host with **2x Tesla V100-SXM2-16GB** (16,384 MiB each),
Linux, Docker. The deployed production container was stopped for each GPU window and restored
afterwards; the standby orchestration was never touched.

| item | value |
|---|---|
| artifact | `model-w8-fc32-mtp1208.ninfer` (the 1208 MTP head) |
| build | `ninfer-v100xn:0.4.2-monitor` from this repository (source build, sm_70, CUDA 12.8) |
| engine configuration | `--tp 2 --devices 0,1 --spec mtp --draft-tokens 4 --qwen4-hcx-w16 --qwen4-short-dense-attention --qwen4-mtp4-draft-dense-attention --qwen4-mtp4-early-verify --lm-head-draft --volta-fast-decode --greedy` |
| concurrency run | `--max-concurrency 2 --max-context 65536 --kv-capacity auto --prefix-cache-tokens 65536`, text only, port 8080 |
| memory plans | `--estimate-memory`, no GPU allocation |

## 1. What the unlock bought

The Qwen4 package's startup gate required TP4 for every concurrency above one. It now admits
TP2 and TP4 text with complete GPU KV; TP1, Vision and RAM-KV stay single-request.

The route is **correct but not batched**. The packed verifiers in this package are eight-lane
constructs, so a two-lane scheduler round runs two independent forwards:

| workload | single-stream decode | C=2 per request | server aggregate with two lanes |
|---|---:|---:|---:|
| short (1456-token prompt) | 358.4 / 383.9 tok/s | 350.1 / 384.7 tok/s | **367.9 tok/s**, `running=2 avg_decode_batch=2.00` |
| medium (11296-token prompt) | 236.6 / 243.2 tok/s | 225.7 / 252.0 tok/s | **222.9 tok/s**, `running=2 avg_decode_batch=2.00` |

Greedy completions are byte-identical between the single-lane and the two-lane route:

| scenario | captured characters | solo vs concurrent #0 | solo vs concurrent #1 |
|---|---:|---|---|
| short | 1169 | identical | identical |
| medium | 1352 | identical | identical |

The pair's makespan matches running the two requests back to back (short 2.22 s against 2.10 s;
medium 6.55 s against 6.52 s), and one lane's prefill stops the other lane's decode for its
whole window, exactly as at C=1.

## 2. What concurrency the card can hold

Each lane owns its own runtime state: about 1.31 GiB per lane. A card holds 15.42 GiB here
(22.52 GiB of weights across two cards plus 4.16 GiB free after weights), so after the weights
and the workspace about 3.87 GiB are left for the lanes' state and the KV pool.

| `--max-concurrency` | `--max-context` | state per rank | KV per rank | total per rank | fits |
|---:|---:|---:|---:|---:|---|
| 1 | 16384 | 1.39 GiB | 0.09 GiB | 13.02 GiB | yes |
| 2 | 16384 | 2.70 GiB | 0.18 GiB | 14.42 GiB | yes |
| 3 | 16384 | 4.01 GiB | 0.27 GiB | 15.82 GiB | **no** |
| 4 | 16384 | 5.32 GiB | 0.35 GiB | 17.22 GiB | **no** |
| 8 | 16384 | 10.56 GiB | 0.71 GiB | 22.82 GiB | **no** |
| 2 | 65536 | 2.79 GiB | 0.71 GiB | **15.05 GiB** | yes, 371 MiB slack |
| 2 | 98304 | 2.84 GiB | 1.06 GiB | 15.45 GiB | marginal |
| 2 | 131072 | 2.88 GiB | 1.42 GiB | 15.85 GiB | no |
| 2 | 262144 | 3.05 GiB | 2.84 GiB | 17.44 GiB | no |

C=4 is admitted by the engine and refused by the card. The refusal is clean: the capacity
resolver prices the minimum reservation and throws `Qwen4 does not have enough free GPU memory
for runtime and KV headroom` instead of running out of device memory.

RAM-KV does not relieve the constraint (C=2 with a 131072-token RAM window at a 262144-token
context plans 16.04 GiB per rank) and the gate now rejects that combination outright.

## 3. The log's first line

```
[2026-12-25 11:02:29.856] [info] ninfer-serve: NInfer V100xN v0.4.2 build Dec 25 2026 (CUDA sm_70)
```

The v0.4.2 image's first line was a libcurl symbol-version warning instead: its bundled
`/opt/ninfer/lib/libcurl.so.4` carries an empty `.gnu.version_d`, so it exports no
`CURL_OPENSSL_4` versioned symbols while `ninfer-serve` requires them. The rebuilt image uses
the distribution `libcurl4t64`, and the banner's version comes from
`project(ninfer VERSION 0.4.2)`.

## 4. The ported web monitor

| check | result |
|---|---|
| `GET /monitor` without a key | HTTP 200, 62,647 bytes, `<title>Ninfer · Monitor</title>` |
| `X-NInfer-Version` on the response | `0.4.2` |
| `GET /metrics` without a key | HTTP 401 |
| `GET /metrics` with a key | 5,396 bytes of Prometheus text, 39 series after one request |
| GPU series | both devices report utilization, memory, temperature, power and clocks (NVML at run time) |
| host series | memory budget and CPU busy share |
| `GET /monitor/requests` | the Recent requests table with its ten columns |
| `GET /monitor/log` | the Model log |
| a chat request | `finish=stop`, content `monitor ok`, counters advance (`ninfer:requests_total 1`, `llamacpp:prompt_tokens_total 27`, `ninfer:draft_tokens_total 26`) |
| the feed's history | rows seeded from the request-log JSONL tail at startup, so a restart shows the recent history |
| server error lines | 0 |

The KV occupancy gauge stays empty: this build publishes the KV capacity at startup but no live
occupancy.

## 5. The slim runtime image

The runtime stage no longer inherits the CUDA runtime base image. The build stage stays
`nvidia/cuda:12.8.1-devel-ubuntu24.04` (it only contributes compiled artifacts); the runtime stage
is `ubuntu:24.04` plus the one CUDA file the binaries link.

| image | size |
|---|---:|
| runtime base `nvidia/cuda:12.8.1-runtime-ubuntu24.04` | 5.58 GB |
| runtime base `ubuntu:24.04` | 0.09 GB |
| the two engine binaries | 1.01 GB |
| `ninfer-v100xn:0.4.2-slim` | **2.24 GB** |
| `ninfer-v100xn:0.4.2-monitor` (same source, CUDA runtime base) | 7.70 GB |
| `ninfer-v100:0.4.2` (released package, three binaries) | 3.59 GB |

The dependency facts behind it, measured in the image:

```
$ readelf -d /usr/local/bin/ninfer-serve | grep NEEDED
libavcodec.so.60  libavformat.so.60  libavutil.so.58  libblas.so.3  libc.so.6
libcudart.so.12   libcuda.so.1        libcurl.so.4      libgcc_s.so.1  libm.so.6
libstdc++.so.6    libswscale.so.7
```

`libcuda.so.1` is the driver's, mounted at run time; `libcudart.so.12` is the only CUDA file the
image carries (728,800 bytes). The 2.6 GB of cublas, cusparse, cusolver, nccl and nvjitlink in the
CUDA runtime base are never loaded. The binaries themselves are 96% CUDA device code
(`.nv_fatbin` 199.6 MB, `__nv_relfatbin` 262.3 MB, host `.text` 11.9 MB) and carry no debug
information, so stripping them saves nothing.

Multimodal survives the slimming: the ffmpeg stack (`libavcodec60`, `libavformat60`,
`libavutil58`, `libswscale7` and their dependencies), `libopenblas0-serial` and `libcurl4t64` stay.

### The slim image on the hardware

| check | result |
|---|---|
| `ldd` unresolved | only `libcuda.so.1`, which the driver supplies |
| first log line | `NInfer V100xN v0.4.2 build Dec 25 2026 (CUDA sm_70)` |
| startup log | `monitor http://127.0.0.1:8080/monitor` and `api base http://127.0.0.1:8080/v1` |
| `GET /monitor` | HTTP 200, 62,647 bytes |
| `GET /metrics` | 401 without a key, 39 series with one |
| chat request | `finish=stop`, content `monitor ok` |
| greedy equivalence | ALL_IDENTICAL (1169 and 1352 captured characters) |
| **image request** (`--vision --vision-device cpu`) | `finish=stop`, 91 completion tokens, and the model's answer names all four quadrant colours of the generated test image correctly: "Top-left: red. Top-right: green. Bottom-left: blue. Bottom-right: yellow." |
| server error lines | 0 |

The raw records are in `slim-image-2026-12-25/`.

## Raw outputs in this directory

| file | content |
|---|---|
| `estimate-c1/c2/c3/c4/c8-ctx16384.txt` | `--estimate-memory` per rank at a fixed small context: the per-lane state cost |
| `estimate-c2-ctx65536.txt` … `estimate-c2-ctx262144.txt` | the same at the context sizes a two-lane card can hold |
| `estimate-c2-ramkv-262144.txt` | the gate's refusal of RAM-KV with concurrency above one |
| `tp2c-gputest-20261225-100232/` | the single-stream and two-lane probe run: `single.json`, `ov-short.json`, `ov-medium.json` with the console logs, the server's own completion rows in `container.log`, the startup memory line and the model listing |
| `tp2c-equiv-20261225-100909/` | the greedy equivalence run: `equiv.json` with the per-character comparison and the server rows |
| `monitor-test-20261225-110218/` | the monitor verification: the Prometheus samples, the two feeds, the page check, the version header, the chat answer and a second equivalence run on the final binary |

## Reproduction

```bash
# memory plans, no GPU allocation and no production impact
docker run --rm --gpus all -v /data/models/Ninfer/tuxjhtd/Qwen4-35B-A3B-NVFP4-NInfer:/ninfer-model-1208:ro \
  --entrypoint /usr/local/bin/ninfer-serve ninfer-v100xn:0.4.2-monitor \
  --estimate-memory /ninfer-model-1208/model-w8-fc32-mtp1208.ninfer --tp 2 --devices 0,1 \
  --max-context 65536 --kv-capacity auto --max-concurrency 2 --kv-dtype int8 --prefill-chunk 5632 \
  --spec mtp --draft-tokens 4 --qwen4-hcx-w16 --qwen4-short-dense-attention \
  --qwen4-mtp4-draft-dense-attention --qwen4-mtp4-early-verify --lm-head-draft --volta-fast-decode \
  --greedy --temperature 0.0

# greedy equivalence: the same prompt alone, then twice at the same time
python3 eval/qwen4_concurrency_equivalence.py --base-url http://127.0.0.1:8080/v1 \
  --model <model id> --scenarios short,medium --concurrency 2 --out equiv.json
```
