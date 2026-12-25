# fly documentation

**fly** is short for **Firefly** (萤火虫). The commands retain their `ninfer` prefix and models use the `.ninfer` format.

Start with the [project README](../README.md) or [中文文档](../README.zh-CN.md) for the
recommended QUASAR NVFP4 text profile, local two-V100 measurements, historical llama.cpp
comparison, CUDA 12.8 build and API launch. Other hardware and experiments have separate guides.

## User guides

| Document | Purpose |
|---|---|
| [CLI](cli.md) | text, chat-history, image/video input, output streams, sampling, MTP, dual-GPU (`--tp 2`) execution, and common runtime options |
| [HTTP serving](serving.md) | OpenAI Responses/Chat Completions, Anthropic Messages, state, streaming, token counting, authentication, tool calls, dual-GPU serving, and YaRN extended context |
| [TUI / 终端启动器](tui.md) | SSH/local terminal API launch, explicit model/device selection, MTP/DFlash presets, live logs and owned-process stop |
| [Docker](docker.md) | CUDA 12.8 / V100 image, QUASAR and Qwen4 artifact downloads, custom model URLs, persistent settings and default TUI |
| [PyQt / Web 控制台](gui.md) | 图形化启动/停止 API、TP/设备、上下文/KV、MTP/DFlash、缓存、并发和采样参数 |
| [QUASAR performance](performance.md) | local 85K code, concurrent throughput, DFlash JSONL, task matrix, numerical limits and partial GPQA |
| [llama.cpp / LM Studio](llama-comparison.md) | historical same-Q4_K_M controls and comparison conditions |
| [TP4 / NVLink](tp4.md) | separate four-V100 host, official NVFP4/native FP8, API and 1Cat controls |
| [WSL2](wsl/README.md) | experimental V100 TP2 deployment, measured bottlenecks and 0.2.0 adaptation work |
| [Other V100 measurements](performance-v100.md) | official NVFP4, Q4_K_M, transport and prefix-cache controls |
| [RAM-KV / PP2 experiments](experiments.md) | approximate retrieval and layer-pipeline measurements |
| [Qwen4 1208 on 2x V100](qwen4-1208-production-2026-12-24.md) | 1M-context validation, the RAM-KV preset, the production 384K/4-slot decision, the one-slot concurrency ceiling and the standby 1208 orchestration |
| [Qwen4 TP2 text concurrency](qwen4-tp2-concurrency-2026-12-25.md) | the removed TP2 concurrency gate, the per-lane (not packed) two-lane route, its memory cost, the measured aggregate rate and the greedy output equivalence |
| [Alternative models / Vision](alternatives.md) | Q4_K_M conversion and opt-in official-NVFP4 Vision |
| [V100 implementation](v100-implementation.md) | kernel, transport and verification details |
| [V100 decode research / 项目调研](v100-decode-survey.md) | public V100 projects, kernel sources, and prioritized candidates for further decode optimization |
| [Source-checkpoint quality](model-quality.md) | public QUASAR quality comparisons and limitations |
| [Inherited upstream performance](performance-upstream.md) | other hardware/models, concurrent decode and extended context |
| [CLI examples](../examples/cli/) | committed text, multimodal, thinking, long-decode, and long-context inputs |

The executable `--help` output is the exact source for command-line option spelling and defaults.

## Model artifacts

| Model | Weights | Download | Versioned model card source |
|---|---|---|---|
| Qwen4-35B-A3B (TP2 and TP4 native MTP4) | NVFP4 / W8G128 / W16 / FC32 | [Hugging Face](https://huggingface.co/tuxjhtd/Qwen4-35B-A3B-NVFP4-NInfer) | [configuration and quality scope](qwen4-release.md); requires a Qwen4-capable build |
| Qwen3.8-27B (recommended Text/Vision profile) | `quasar-nvfp4` | [QUASAR v3](https://huggingface.co/MirkoCovizzi/Qwen3.8-27B-QUASAR-NVFP4-NInfer/tree/v3) | [source quality](model-quality.md); Text/MTP/DFlash; optional TP2/TP4 Vision with None/MTP |
| Qwen3.6-27B | `groupwise-int` | [Hugging Face](https://huggingface.co/neroued/Qwen3.6-27B-NInfer) | [published model card](https://huggingface.co/neroued/Qwen3.6-27B-NInfer) |
| Qwen3.6-27B | `nvfp4` | [Hugging Face](https://huggingface.co/neroued/Qwen3.6-27B-nvfp4-NInfer) | [published model card](https://huggingface.co/neroued/Qwen3.6-27B-nvfp4-NInfer) |
| Qwen3.8-27B | `groupwise-int` | [Hugging Face](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) | [model card](../model-cards/Qwen3.8-27B-NInfer/README.md) |
| Qwen3.8-27B | `nvfp4` | [Hugging Face](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) | [model card](../model-cards/Qwen3.8-27B-nvfp4-NInfer/README.md) |
| Qwen3.8-27B | `gguf-q4-k-m` (local V100 profile) | generated locally as `qwen3_8_27b_q4_k_m.ninfer` | Text/MTP only; embedded Vision objects are validation-only |
| Qwen3.6-35B-A3B | `groupwise-int` | [Hugging Face](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer) | [published model card](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer) |

## Repository-local guides

- [Benchmarks](../bench/README.md)
- [Tests](../tests/README.md)
- [Maintainer tools](../tools/README.md)
- [Capability evaluation](../eval/README.md)

## Maintainer references

The active references under [`maintainer/`](maintainer/) record current architecture, model,
artifact, and maintenance contracts. These files are not additional user workflows or installed
API documentation.

Runtime and Op references:

- [Small-scale concurrent inference architecture](maintainer/concurrent-inference-architecture.md)
- [Paged KV context storage, ownership, and capacity model](maintainer/paged-kv-cache.md)
- [Op admission, contracts, ownership, qualification, and performance rules](maintainer/op-development.md)
- [ReplaySSM GDN technical reference](maintainer/replayssm-gdn.md)
- [Dual-GPU (TP2) execution and YaRN 1M context](maintainer/tp2-yarn-1m.md)
- [Linear benchmark contract and registered suites](maintainer/linear-benchmark.md)

Artifact and model references:

- [fly artifact container](maintainer/artifact-container.md)
- [Persistent tensor numeric formats](maintainer/tensor-formats.md)
- [Persistent storage layouts](maintainer/storage-layouts.md)
- [Qwen3.6-27B model semantics](maintainer/qwen3.6-27b-model.md)
- [Qwen3.6-27B artifact contracts, including NVFP4](maintainer/qwen3.6-27b-artifact.md)
- [Qwen3.8-27B artifact contracts, including the NVFP4 target](maintainer/qwen3.8-27b-artifact.md)
- [Qwen3.6-35B-A3B model semantics](maintainer/qwen3.6-35b-a3b-model.md)
- [Qwen3.6-35B-A3B artifact contracts](maintainer/qwen3.6-35b-a3b-artifact.md)

Pending implementation work:

- [Softmax Attention organization and migration](maintainer/softmax-attention.md) describes the
  single target state for an unfinished source and public-contract cutover; it is not the current
  implementation map.

- [Linux V100 prebuilt package](prebuilt.md): bundled runtime dependencies, requirements and reproduction.
- [Docker](docker.md): default QUASAR download/TUI and custom model URLs.

The experimental Qwen4 trial supports text, native GPU image/video, function tools and MTP through the Engine and HTTP serving route. See the [active adaptation reference](qwen4-release.md) for qualification and the [launcher guide](gui.md) for the 27B / 35B selector.

The [Qwen4 v0.4.2 release report](qwen4-release.md) collects the TP2 and TP4 MTP 1208 results, the five-mode 2K/85K matrix, adaptive full completions and concurrency limits.

The [2026-12-24 1208 production round](qwen4-1208-production-2026-12-24.md) measures the same 1208 artifact on two V100s against the deployed v3 artifact: a 1,048,576-token window with 6/6 deep-needle recall, the RAM-KV reuse boundary and its ≈30 µs/token restore cost, the production `--max-context 393216 --max-concurrency 4` decision, and the standby 1208 orchestration. Its [中文长文记录](qwen4-1208-production-2026-12-24.zh-CN.md) keeps the original round log; the raw outputs are in [`eval/results/qwen4-1208-v100x2-2026-12-24/`](../eval/results/qwen4-1208-v100x2-2026-12-24/results.md).

The [2026-12-25 TP2 concurrency round](qwen4-tp2-concurrency-2026-12-25.md) removes the Qwen4
package's TP2 concurrency gate and measures what the unlocked route is worth: two requests are
served at once with byte-identical greedy output, but the package's packed verifiers are
eight-lane constructs, so a two-lane round runs two independent forwards and the aggregate decode
rate stays at one lane's rate. It also records the version banner that replaces the libcurl
warning on the log's first line. The raw outputs are in
[`eval/results/qwen4-tp2-concurrency-2026-12-25/`](../eval/results/qwen4-tp2-concurrency-2026-12-25/results.md).
The [built-in web monitor](serving.md#built-in-web-monitor) serves `/monitor` with its
`/metrics`, `/monitor/requests` and `/monitor/log` feeds.

The same round shows that the Qwen4 route of v0.4.2 refuses more than one active request on two cards (an engine gate, not a tuning choice), that halving the window to 524,288 tokens costs no measurable single-stream throughput, and that the pending queue either answers after the occupied slot frees (600 s timeout) or fails with `request_queue_timeout` (30 s timeout). The reusable standby orchestration — compose file, start/stop/status scripts, the 1M and 512K profiles and the profile switcher — is published under [`deploy/standby-1208/`](../deploy/standby-1208/README.md).
