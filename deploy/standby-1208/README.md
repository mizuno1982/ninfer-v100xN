# ninfer-1208-standby —— 1208 制品常备编排

**一句话**：现网（`ninfer-all-Qwen4`，v3/IQ4_XS，384K/4 槽）之外，另备一套
**v0.5.0 + Qwen4-35B-A3B MTP 1208（FC32）+ 官方 1M RAM-KV preset**，
平时偶尔切过去用；两套**互斥**（两块 V100 装不下两套权重）。

- 目录：`/data/docker-compose/ninfer-1208-standby`
- 镜像：`ghcr.io/mizuno1982/ninfer-v100xn:v0.5.0`（2.37 GB；v0.5.0 tag 构建，
  带版本横幅、内置 web monitor、TP2 并发门禁已解除；RAM-KV 代码与 v0.5.0 发布点一致，1M 能力不变）
- 端口：**8080**（**与现网同端口** —— 两套互斥，同一时刻只跑一个，客户端地址不用改）
- 容器名：`ninfer-1208-standby`；compose project：`ninfer-1208-standby`
- 工件：`/data/models/Ninfer/tuxjhtd/Qwen4-35B-A3B-NVFP4-NInfer/model-w8-fc32-mtp1208.ninfer`
  （46,101,723,148 B，sha256 `9d2a8c447c463c9e4df25e6075ef2cc1ceb358ac75014fb12a654402cc8d0751`，两次校验一致）
- 模型 id（对外可见的名字）：**`Qwen4-35B-A3B-NVFP4-MTP1208`**
  （现网是 `Qwen4-35B-A3B-UD-IQ4_XS`；命名体现 **NVFP4 量化 + MTP1208 头**，两套一眼可分）

---

## 一、为什么留这套（测下来的性能最好的一组）

本轮 A/B 里 1208 栈共 5 组配置，这是唯一跑赢现网的一组（矩阵里的 **C 组**）：

| 指标（本组实测） | 1208 + RAM-KV 1M | 现网 v3 / IQ4_XS | 说明 |
|---|---|---|---|
| 单流 decode（short / medium / long / vlong） | **342.1 / 314.0 / 306.9 / 280.0** t/s | 157.9 / 150.1 / 143.7 / 149.1 t/s | **2.1–2.2×** |
| 预检 prefill（medium / long / vlong / 299K） | 4,719 / 4,357 / 3,660 / 3,355 t/s | 3,960 / 4,110 / 3,850 / 3,630 t/s | 持平或更好 |
| MTP 接受率（medium / long / vlong / 299K） | 71.9 / 75.8 / 72.3 / 64.5 % | 81.7 / 83.3 / 87.0 / 87.3 % | 长文接受率略低，decode 仍 1.6× |
| 逻辑上下文 | **1,048,576** | 393,216 | **>384K 的文档只有 standby 能服务** |
| 298,799 token 文档 | 200，预检 92.6 s，decode 243.4 t/s | 200，预检 83.4 s，decode 149.3 t/s | 两边都能（现网 12-24 已升 384K） |
| QA 门禁（30 题 A–G） | 32/33 | 33/33 | 唯一失分见下 |

> 上表左列是 **standby 编排本体的实测值**（2026-12-24 12:03–12:07，`/data/bench/standby-1208-bench.jsonl`），
> 与此前 C 组测试一致（short 346.6 / medium 318.3 / long 316.1 t/s，误差 <3%，属正常冷/热差异）。
> 改到 8080 端口后 **12:13–12:17 又完整复跑了一遍**：short 341.6 / medium 317.4 / long 315.6 /
> vlong 280.9 / xlong(298,799 tok) 246.3 / decode 402.5 t/s，质量门禁 3/3 —— 与首轮偏差 <1.5%，
> 说明性能只跟参数有关，跟端口无关。

**同栈其它组为什么不留**

- **w16 base + 同一 RAM-KV preset（w16-only 组）**：RAM-KV 会摧毁 w16 base 的接受率
  （medium 71.9→53.9、turn2 69.5→44.7、needle head 82.1→52.5，平均 −16 pp），
  decode 也跟着掉 20–39%。**1208 才是 RAM-KV 的使能件，必须成对使用。**
- **v0.4.2 生产风格档（262K / chunk1024 / draft4 / max-conc1）**：预检只有 553 t/s，
  明显慢于现网 v3，单流也没有本组的两倍优势 → 不留。
- **1208 vs 生产风格档（同栈）**：全指标 ±1%，逐字节差异只有 45 张 MTP 张量。

> 1208 制品本身**零性能价值**；它的价值是"让 RAM-KV preset 可用"。
> 这也是为什么本编排固定用官方 RAM-KV preset，而不是随便一个 1208 参数组合。

---

## 二、怎么用

```bash
cd /data/docker-compose/ninfer-1208-standby

./up.sh       # 停现网 → 起 standby → 等就绪 → 验活（自动发一条真实请求）
# ... 用 8080（和现网同一个端口）...
./down.sh     # 停 standby → 恢复现网 → 等就绪 → 验活
./status.sh   # 看当前跑的是哪一套、8080 上线的是谁、显存/内存
```

`up.sh` 是幂等的：standby 已在跑就直接打印状态；`down.sh` 也是（standby 没在跑也会直接把现网拉起来）。

**请求示例**（端口与现网相同，地址不用改）

```bash
export NINFER_API_KEY=sk-CHANGE-ME
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $NINFER_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4-MTP1208","messages":[{"role":"user","content":"你好"}],"max_tokens":4096,"temperature":0}'
```

模型 id 是 **`Qwen4-35B-A3B-NVFP4-MTP1208`**（现网是 `Qwen4-35B-A3B-UD-IQ4_XS`）。
服务端**严格校验**请求里的 `model` 字段：填错 → `404 model_not_found`，不填 → `400 missing required field: model`。
`up.sh` 结束时会自动用现网的 model id 试一次并打印结论。

### 切到 standby 时，客户端只需要改一处

| 客户端配置 | 现网 | standby | 要改吗 |
|---|---|---|---|
| 地址 / 端口 | `http://127.0.0.1:8080` | `http://127.0.0.1:8080` | **不用改**（同端口） |
| API key | `sk-CHANGE-ME` | 同上 | **不用改** |
| `model` 字段 | `Qwen4-35B-A3B-UD-IQ4_XS` | **`Qwen4-35B-A3B-NVFP4-MTP1208`** | **要改**（服务端严格校验） |
| `max_tokens` | 任意 | **≥4096** | **要改**（2048 会返回空 content） |

另外：standby 的 `max-concurrency=1`（并发=排队），有并发需求就别切。

---

## 三、必须知道的 6 条

1. **和现网互斥。** 切换必须走 `up.sh` / `down.sh`（先停一边，显存放干净再起另一边）。
   直接 `docker compose up -d` 而不先停现网 → 显存抢不到、且 8080 端口被占着 → 起不来。
   两套**同端口 8080** 正是因为互斥：同一时刻只有一个在监听，客户端地址全程不变。
2. **`max_tokens` 请给 ≥4096。** NVFP4 的 thinking 比现网 IQ4_XS 长 1.8×，
   `max_tokens=2048` 时服务端会返回**空 content**（QA 门禁 G_budget 唯一失分项）。
   4096 仍可能 `finish=length`，8192 起正常 `finish=stop`。
3. **并发=排队（不是调参能解决的，是引擎硬门禁）。** `--max-concurrency 1`。
   实测把 `--max-concurrency 2` 交给引擎，容器加载完模型**直接退出**：
   ```
   [error] ninfer-serve: Qwen4 requires SM70 TP1/2/4 PP1,
            concurrency above one only for TP4 text, and native QSA/RoPE with INT8 group-64 KV
   ```
   ⇒ **Qwen4 的并发 >1 只有 TP4 text 才允许**，我们是 TP2（两块 V100 也凑不出 4 卡）。
   ctx 调到 512K / 256K 同样被拒（退出码 1），与上下文大小无关。
   在途 1 + 排队 16 = 17 个请求，第 18 个立刻 429 `server_overloaded`。
   **要用并发，请留在现网**（现网 v3 的 Qwen4 支持 `--max-concurrency 4`）。
   （2026-12-25：源码已解除该门禁，standby 也已切到解除后的 `ghcr.io/mizuno1982/ninfer-v100xn:v0.5.0`；
   但解除后 C=2 不涨吞吐、上下文减半 ⇒ standby 仍保持 1。见 §三之三 的更新表。）
4. **主机内存。** RAM-KV 归档预算 32 GB（`--ram-kv-budget-bytes 32000000000`），
   实际随用随涨；本机 62.7 GiB，停现网后够用。跑完 `down.sh` 会随容器一起释放。
5. **`restart: "no"` 是刻意的。** standby 绝不自动拉起 —— 主机重启时必须让位给现网
   （现网是 `restart: unless-stopped`）。别改成 `always`，否则两套一起抢显存。
6. **前缀缓存需要贪心。** compose 里固定 `--greedy`（会覆盖客户端传的 temperature，
   见 `translate.cpp:81`）。要放开采样就删掉那行，但同文档换问法可能不再命中缓存。

---

## 三之二、多模态（看图）：standby 能看图，现网不能

**1208 工件自带完整视觉塔**，所以 standby 直接就能看图，compose 里已经开了
（`--vision --vision-device cpu --vision-max-tokens 4096`，`.env` 里可调）。

| | standby（1208） | 现网 v3 |
|---|---|---|
| 工件架构 | `Qwen4MoeForConditionalGeneration`（`language_model_only=false`，`image_token_id=248056`） | `Qwen4ExpForCausalLM`（纯文本） |
| 视觉张量 | 333 条 BF16、27 个 ViT block、≈893 MB，含 merger | **0 条** |
| compose 旗标 | `--vision --vision-device cpu --vision-max-tokens 4096` | `--vision --vision-residency resident`（**有旗标但工件无视觉塔 ⇒ 空通道**） |
| 实际看图 | ✅ HTTP 200 且描述准确 | ❌ 无权重可加载 |

**实测**（脚本 `vision_probe.py`，纯 stdlib 造 PNG）：

| 图片 | prompt | TTFT | decode | 结果 |
|---|---|---|---|---|
| 256×256 | 104 tok | **6.4 s** | 300 t/s | ✅ "红在左、蓝在右、下方一条黑横条" |
| 1024×1024 | 1,064 tok | **192.3 s** | 336 t/s | ✅ "彩色方格阵列，左红右蓝，下方黑色实心带" |
| 远程 URL（baidu logo，200） | 101 tok | 7.5 s | — | ✅ "蓝色爪印 + 红色文字 百度" |
| 远程 URL（HF，302 跳转） | 331 tok | 40.1 s | — | ✅ "两只虎斑猫躺在粉色毯子上" |

**三个必须知道的坑**

1. **视觉塔只能跑 CPU** —— `ninfer-serve --help` 写明 TP2 只支持 "text and CPU Vision"
   （GPU 视觉不被支持）。代价 ≈ **0.2 s / 视觉 patch**：256²≈6 s、1024²≈192 s。
   ⇒ **小图能用；高分辨率图 / 多图 / 扫描件基本不可用。**
2. **远程 URL 只有"直连 200"才稳** —— 服务端会自己下载图片（跟随 302，实测可以），
   但对方站点要 UA、或 URL 真 404 时会返回 **502 `media_fetch_failed`**。
   稳妥做法：客户端直接把图转成 **base64 data URL**。
3. **`reasoning_effort` 会 400** —— 带 `reasoning_effort:"medium"` 的请求被 chat template
   拒绝（`reasoning_effort_not_supported`）。这与视觉无关，但常和"看图没反应"一起出现。

其它开关：`--vision-max-tokens`（合并后视觉 token 预算，默认 4096，超出的大图会被降采样）、
`--media-preprocess-threads`（预处理线程，已显式设为 8）。
⚠ 启动日志里的 `media-workers=0` 是**启动期静态统计，不反映这个值**（v0.5.0 与现网 v3 的日志口径不同），
**别拿它判断视觉是否开启**——判断方法：看容器 args 里有 `--vision`，或直接发一张图看 HTTP 200。
外部 captioner 方案：`--vision-api-base-url URL --vision-api-model ID [--vision-api-key KEY]`
（把看图交给外部 OpenAI 兼容 VLM，本机没有外网 VLM 时用不了）。

---

## 三之三、并发档位实测（2026-12-24 20:07–21:05）

**问题**：`--max-concurrency 2` + 适当调小上下文，能不能让并发真正跑起来？单流会不会掉？

### 结论

| 问题 | 答案 |
|---|---|
| 并发 2 能不能启用 | **不能**。引擎硬门禁：`Qwen4 requires SM70 TP1/2/4 PP1, concurrency above one only for TP4 text` ⇒ 加载完模型直接退出（退出码 1），ctx 1M / 512K / 256K 全都一样被拒。**2026-12-25 起源码已解除该门禁，见下方更新** |
| 上下文调小后单流会不会掉 | **不会，零损失**（差异 < 1%，见下表） |
| 上下文调小换来什么 | 只是把"最坏槽位占用"砍一半：1M 档 ≈ 11 min → 512K 档 ≈ 3.5–5.5 min；代价是 >512K 的文档直接 HTTP 400 被拒 |

### 2026-12-25 更新：门禁已解除（C=2 能跑，但不涨吞吐）

`ninfer-v100xN` 源码已把这条门禁从「并发>1 必须 TP4」改为「**TP2/TP4 文本 + 纯 GPU KV** 可并发」；TP1、Vision、RAM-KV 仍是单请求。
**本 standby 现役镜像 `ghcr.io/mizuno1982/ninfer-v100xn:v0.5.0` 已带解除后的门禁**（2026-12-25 切换）；
   但 standby 配置是 C=1 + RAM-KV 1M，且解除后 C=2 不涨吞吐、上下文减半 ⇒ 结论不变，仍保持 1。

| 问题 | 答案（2026-12-25 两张 V100 实测） |
|---|---|
| 并发 2 能不能启用 | **能**。启动正常，两条请求同时在跑（`running=2 avg_decode_batch=2.00`），服务器零错误 |
| 单流会不会掉 | **不会**。单流 decode 358.4 / 383.9 t/s，与 C=1 基线同档 |
| 并发聚合吞吐会不会涨 | **不会**。Qwen4 包的 packed verifier 是 8 lane 结构，2 lane 落到逐 lane 独立前向 ⇒ 2 lane 聚合 = 单 lane 速率（367.9 t/s vs 单流 358.4–383.9） |
| 输出对不对 | **对**。单流与 2 路并发的贪心输出逐字节一致（1169 / 1352 字符） |
| 代价 | 每个 lane 自带运行时状态 ⇒ 2×16G 上 `--max-context` 被压到 **65536**（每卡 15.10 GiB / 可用 15.42 GiB，只剩 371 MiB 余量）；C=2@262144 需 17.44 GiB，放不下 |

⇒ **standby 仍建议保持 `--max-concurrency 1`**：C=2 不涨吞吐、上下文减半、显存余量极小。
C=2 的实际价值只有「第二条请求不必等第一条跑完」，对偶尔自用意义有限。
真要并发吞吐，用现网 v3（那是真 packed batch，`--max-concurrency 4` 聚合 271.7 t/s）。

完整轮次记录：[`docs/qwen4-tp2-concurrency-2026-12-25.md`](../../docs/qwen4-tp2-concurrency-2026-12-25.md)。

### 单流对照（同机、同实例、同一批提示词）

| 指标（C=1） | ctx 1M（默认档） | ctx 512K（备用档） |
|---|---|---|
| short 冷 prefill / decode | 2,123 / 365.0 t/s | 2,098 / 356.6 t/s |
| medium 冷 prefill / decode | 4,750 / 246.2 t/s | 4,732 / 246.1 t/s |
| warm decode short / medium | 383.8 / 253.5 t/s | 382.7 / 253.2 t/s |
| 298,799 token 文档 | prefill 3,346.8 t/s、TTFT 89.6 s、decode 227.9 t/s | 同上（ctx 512K 下正常） |
| 880K token 文档 | 正常（1M 档专属能力） | **HTTP 400 Bad Request** |
| KV 常驻池（auto 解析） | 140,864 token | 205,824 token（auto 随 max-context 放宽） |
| 两请求重叠 | `max_running=1`、`waiting=1`，第二个等约 0.8 s | 同左（依然串行） |

### 唯一还能动的杠杆：排队超时

C=1 下"并发"只能是排队，排队语义由 `--pending-timeout-ms` 决定（实测，长请求占槽 90 s）：

| `--pending-timeout-ms` | 排队中的小请求结果 |
|---|---|
| 600000（默认档） | 等 86.4 s → **HTTP 200 成功**（长请求一结束立刻放行） |
| 30000 | 30.2 s → **HTTP 503 `request_queue_timeout`**："inference request expired while waiting for admission" |

⇒ 客户端超时 < 排队超时时（现网网关 120 s < 600 s），排队请求会被客户端静默掐断，
   服务端还在替它排队。**要"快速失败"就把 `.env` 的 `NINFER_PENDING_TIMEOUT_MS` 调小。**

上表两档都用发布版探针在线上 standby 复测过（`eval/qwen4_pending_queue_probe.py`，
21:00–21:04），原始记录见 `mizuno1982/ninfer-v100xN` 的
`eval/results/qwen4-1208-v100x2-2026-12-24/pend-600000.json` 与 `pend-30000.json`；
引擎门禁的原始启动日志是同目录的 `engine-gate-max-concurrency-2.txt`。

### 两套档位（.env 是完整文件，缺字段会被 compose 默认值覆盖成 262144 生产风格档）

| 档位 | 文件 | 关键值 | 何时用 |
|---|---|---|---|
| 默认 group-c | `profile-group-c.env`（= 当前 `.env`） | ctx 1048576 / C=1 / prefix 1048576 | 长文档、>512K 的文档（1M 已实测 6/6 深位针召回） |
| 备用 agent-512k | `profile-agent-512k.env` | ctx 524288 / C=1 / prefix 524288 | 短问答为主、想缩短最坏槽位占用时 |

```bash
./use-profile.sh agent-512k     # 切到 512K 档（重建容器，约 18 s 就绪）
./use-profile.sh group-c        # 切回默认档
```

---

## 四、参数速查（= 官方 tp2-mtp4-1m RAM-KV preset）

| 参数 | 值 |
|---|---|
| `--tp` / `--devices` | 2 / 0,1 |
| `--max-context` | 1048576（1M 逻辑上下文） |
| `--kv-capacity` | auto |
| `--ram-kv-window` / `--ram-kv-ratio` | 286720（280 Ki resident GPU tokens）/ 1 |
| `--ram-kv-budget-bytes` | 32000000000（32 GB 主机归档上限） |
| `--prefill-chunk` | 5632 |
| `--max-concurrency` / `--max-pending-requests` | 1 / 16 |
| `--pending-timeout-ms` | 600000（10 min；默认 30 s 对长文档是地雷） |
| `--prefix-cache-tokens` | 1048576 |
| `--spec` / `--draft-tokens` | mtp / 4 |
| `--kv-dtype` | int8 |
| `--vision` | 开（1208 工件自带视觉塔，见 §三之二） |
| `--vision-device` / `--vision-max-tokens` | cpu（`.env: NINFER_VISION_DEVICE`）/ 4096（`.env: NINFER_VISION_MAX_TOKENS`） |
| `--media-preprocess-threads` | 8（`.env: NINFER_MEDIA_PREPROCESS_THREADS`；默认 0=auto，最多 16）。⚠ 启动日志的 `media-workers=0` 是启动期静态统计、不反映这个值，别拿它判断视觉是否开启 |
| `--default-max-tokens` / `--max-output-tokens` | 32768 / 0（关闭服务端天花板） |
| FC32 门控 flags | `--qwen4-hcx-w16 --qwen4-short-dense-attention --qwen4-mtp4-draft-dense-attention --qwen4-mtp4-early-verify --lm-head-draft --volta-fast-decode` |

⚠️ FC32 门控（`package.cpp:176-181`）：上面 5 个 flag 缺一个就启动即抛
`Qwen4 MTP4 FC32 requires W16 HC, draft dense attention and early verification`；
**禁止**追加 `--qwen4-mtp4-target-dense-attention`（门控显式排除）。

---

## 五、资源占用（实测，12:04–12:07 与 12:13–12:17 两次）

| 项 | standby | 现网 v3 |
|---|---|---|
| GPU 0 / GPU 1 | 15,140 / 15,134 MiB（共占满） | 14,890 / 13,900 MiB |
| 主机内存 | used 27 GiB / available 34 GiB（RAM-KV 归档随用随涨，预算上限 32 GB） | used 25 GiB / available 37 GiB |
| GPU 常驻 KV | `auto` 解析为 **140,864 tokens**（pages 2201/4480），其余走主机归档 | kv-resident 8192 + host pinned 17,424 MiB |
| 冷启动到就绪 | 约 40 s（权重已进页缓存时）；首次冷加载需数分钟 | 约 20 s |

---

## 六、实测来源

- 完整报告：`/data/docker-compose/ninfer-all-qwen4/reports/2026-12-24-1208-vs-v3-production-report.md`
- 本编排的两次真机验证记录：`/data/bench/standby-validate.log`、`/data/bench/standby-1208-bench.jsonl`
- 原始数据：`/data/bench/`（`v042-1208-ramkv-bench.jsonl`、`run2-ramkv.log`、
  `conc-1208-{cold,warm}.jsonl`、`prod-verify-qa.jsonl`、`needle_sweep.py` 等）
- 逐张量差异证明：`/data/build/ninfer-1208/verify_delta.py`（45 张 MTP 张量，
  2080 个非 MTP 张量完全一致）
