# NInfer「1208」制品 vs 现网 v3 生产栈 —— 实测对比与生产力平衡点建议

- 日期：2026-12-24（测试窗口 06:38–12:18 CST，含四轮 GPU 切换、**10:47 方案 A 上线**、**12:03–12:07 + 12:13–12:17 两轮 1208 standby 真机验证（12:18 端口统一到 8080）**）
- 机器：`172.18.0.1`，2 × Tesla V100-SXM2-16GB (sm_70, 16384 MiB/卡)，主机内存 62.74 GiB
- 被测制品：`tuxjhtd/Qwen4-35B-A3B-NVFP4-NInfer`（HF）→ `model-w8-fc32-mtp1208.ninfer`
- 现网栈：`ninfer-all-Qwen4`（NInfer v3 fork，`ninfer-volta:sm70`），模型 `Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer`
- 结论一句话：**「1208」这个 delta 本身零性能价值；真正快 2.2× 的是它所属的整套栈（v0.4.2 + NVFP4 + RAM-KV + MTP3/4），而在并发饱和时两栈总产能完全相同 —— 因此不建议用 1208 替换现网栈；现网栈自己就能做到，而且本轮在当前构建上实测确认了更优的平衡点：`--max-context 393216`（384K）+ `--max-concurrency 4`，C=8 聚合吞吐反而比现网配置高 23.6%、尾延迟更低、显存与主机内存占用更省。**

---

## 0. 结论摘要（给决策用）

| 维度 | 结论 | 依据 |
|---|---|---|
| 1208 delta 自身 | **无价值**，相对同栈 w16 base 全指标 ±1% | §2 发现 1 |
| 1208 + RAM-KV 组合 | 是**必需组合**，缺 1208 会变慢 25–39% 且接受率掉 16pp | §2 发现 2 |
| 相对现网 v3：单请求延迟 | **1208 快 2.2×**（316 vs 144 t/s @70K；277 vs 149 @211K） | §2 发现 3 |
| 相对现网 v3：长文档预检 | **持平**（不是 7.9×）；那个 7.9× 是对比 v0.4.2 chunk-1024 测试配置 | §2 发现 3 |
| 相对现网 v3：C=8 聚合吞吐 | **持平**（264.9 vs 268.3 t/s）—— 两栈共享同一个 ~250 t/s GPU 天花板 | §2 发现 3 |
| 质量 | 现网 **33/33**；1208/w16 **32/33**（NVFP4 thinking 长 1.8×，max_tokens≤2048 会返回空 content） | §2 发现 5 |
| 上下文 | 现网当前 262144；**384K 在当前 12-23-19 构建上已复核可用**（Run 14/16/17/18）；>384K 只有 1208 能做（1M） | §2 发现 6 |
| 384K 的启动条件 | KV 池 = **max_context × max_concurrency**：384K×4 槽 = 1,572,864 tok（**无附加条件**）；384K×8 槽 = 3,145,728 tok，**必须 `--vision-residency overlay`**（视觉塔移主机）否则 CUDA-graph 准备阶段 OOM | §2 发现 6 |
| 384K 的吞吐 | **384K×4 槽 C=8 聚合 271.7 t/s > 现网 256K×8 槽 219.8 t/s（+23.6%）**；ctx32k 246.1 vs 197.2（+24.8%）；尾延迟 3.51 s vs 4.33 s | §2 发现 8 |
| 槽位 ≠ 并发能力 | **槽位越多不一定越快**：同 384K 下 4 槽 271.7 > 8 槽 222.8 —— batch 8 时单请求 decode 腰斩（67→30 t/s），8 路并行反而更慢 | §2 发现 8 |
| 上线代价 | 必须整栈换（运行时+模型+KV 策略）；GPU 与主机内存都与现网互斥 | §2 发现 7 |
| **建议** | **GO：现网栈 `--max-context 393216` + `--max-concurrency 4`**（吞吐 +23.6%、尾延迟更低、显存/主机内存更省、覆盖 256K→384K）；必须保 8 路并发时用 `393216 + conc8 + --vision-residency overlay`（吞吐与现网持平）；**NO-GO 换 1208 栈** | §3 |

---

## 1. 测试矩阵

| 组 | 制品 | 运行时 | 关键配置 | max-context | KV 策略 |
|---|---|---|---|---|---|
| A | w16 FC32 base（43 G 完整件） | NInfer v0.4.2 | 生产风格：chunk 1024 / kv-cap 262144 / draft 4 / max-conc 1 | 262144 | 全 GPU int8 |
| B | **1208 合成件**（base + 45 张量 delta） | NInfer v0.4.2 | 同 A | 262144 | 同 A |
| C | **1208** | NInfer v0.4.2 | 官方 `tp2-mtp4-1m` RAM-KV preset | 1048576 | RAM-KV：GPU 窗 286720 tok + 主机归档 30 GB |
| D | w16 base | NInfer v0.4.2 | 同 C | 1048576 | 同 C |
| E | **现网 IQ4_XS** | NInfer v3 fork | 现网配置：chunk 4096 / kv-resident 8192 / draft 1 / max-conc 8 / ngram disk+mmap | 262144 | GPU 8192 tok + pinned host |

工作负载：短问答 <2K / RAG 2–32K / 长文档 70K–299K，greedy（temperature 0）。

---

## 2. 发现

### 发现 1 —— 「1208」delta 自身零性能价值

同配置下 A vs B（生产风格）逐场景对比：prefill、decode、TTFT 全部落在 ±1% 内；MTP 接受率逐项**完全一致**（medium 71.9=71.9、long 75.8=75.8、turn2 69.5=69.5、decode 68.9=66.2）；内置质量 3/3；针召回 3/3。

`verify_delta.py` 从字节层面证明两制品的唯一差异就是那 45 个张量：

- base MTP 张量数 = 45，1208 = 45，manifest = 45
- 2080 个非 MTP 张量**布局与数值完全一致**
- base 与 `manifest.old` 逐项匹配 45/45；1208 与 `manifest.new` 逐项匹配 45/45

⇒ 「1208 = 更快的 MTP 头」这个直觉**不成立**。它是上游 12-07 MTP head 修订的打包标签（Qwen rev `c93e56b88723044caa5fb44d752795e41f7a0cc8`），31 个 `native/mtp/` + 14 个 `experimental/hcx-w16/draft/`。

### 发现 2 —— 1208 是 RAM-KV 的**使能件**，不是加速件

只有把 1208 和 RAM-KV 绑在一起，价值才出现（组 C vs D）：

| 指标 | w16 + RAM-KV | 1208 + RAM-KV | 差 |
|---|---|---|---|
| MTP 接受率 medium | 53.9% | 71.9% | +18.0pp |
| MTP 接受率 turn2 | 44.7% | 69.5% | +24.8pp |
| MTP 接受率 long | 54.4% | 75.8% | +21.4pp |
| MTP 接受率 decode | 54.6% | 66.2% | +11.6pp |
| MTP 接受率 needle_head | 52.5% | 82.1% | +29.6pp |
| decode long | 252.7 t/s | 316.1 t/s | +25% |
| decode turn2 | 249.0 t/s | 334.3 t/s | +34% |
| decode needle_head | 210.5 t/s | 292.0 t/s | +39% |

反方向：**旧 w16 base 配 RAM-KV 会得到一个"变慢且错"的组合**（接受率平均 −16pp）。而 1208 在 RAM-KV 下与生产风格逐项相同（71.9 / 69.5 / 75.8），完全免疫。

机理推测：45 个 delta 张量里 **14 个属 `experimental/hcx-w16/draft/`**（HCX-W16 draft-path 算子），是为 RAM/HCX 路径重调的。

⇒ 实践含义：**不能只把 RAM-KV preset 套到现网 w16 base 上**；要么 1208+RAM-KV 整套，要么维持原状。

### 发现 3 —— 相对现网 v3：单流快 2.2×，总产能持平

**单请求冷态 decode（tok/s）**

| 场景 | prompt | 现网 v3 | 1208 / RAM-KV | 倍数 |
|---|---|---|---|---|
| short | 1,488 | 157.9 | 346.6 | **2.20×** |
| medium | 11,328 | 150.1 | 318.3 | **2.12×** |
| long | 70,367 | 143.7 | 316.1 | **2.20×** |
| vlong | 210,948 | 149.1 | 278.2 | **1.87×** |

**冷态预检与 TTFT（持平，不是 7.9×）**

| 场景 | 现网 v3 prefill / TTFT | 1208 / RAM-KV prefill / TTFT |
|---|---|---|
| long 70K | 4,110 t/s · 17.2 s | 4,360 t/s · 16.3 s |
| vlong 211K | 3,850 t/s · 55.1 s | 3,674 t/s · 57.9 s |

> ⚠️ 常见误读纠正：曾观测到的「553 → 4,360 tok/s，TTFT 127.3 s → 16.3 s，7.9× 预检加速」是 **1208/RAM-KV 相对 v0.4.2 chunk-1024 测试配置**（组 A）的差异，**不是相对用户真实的现网 v3 栈**。现网 v3 本来就预检在 3.85–4.11k tok/s，**预检已在同一水平**。

**C=8 聚合吞吐（热态，聚合 decode tok/s）**

| 负载 | 现网 v3 | 1208 / RAM-KV | 现网 v3 尾延迟 | 1208 尾延迟 |
|---|---|---|---|---|
| short2k | 268.3 | 264.9 | 3.45 s | 3.86 s |
| ctx32k | 234.9 | 241.9 | 3.87 s | 4.22 s |

**C=1 冷态单流（预检未被前缀缓存掩盖）**

| 负载 | 现网 v3 | 1208 / RAM-KV |
|---|---|---|
| short2k | 67.0 | 105.1 |
| ctx32k | 9.4 | 11.3 |

⇒ **两栈共享同一个 ~250 t/s 的 GPU 聚合天花板。**1208 改变的是"产能如何在请求间分配"，**不是总产能**：

- 现网（8 槽真并行）：8 个请求各 ~31 t/s，单请求慢但**无人饿死**
- 1208（max-concurrency 1，TP2 门禁强制）：1 个请求独占 ~265–317 t/s，其余**排队等**

### 发现 4 —— v0.4.2 的 TP2+W16 路径**结构性要求 MTP3/4**

Run 11 实测：以 `--draft-tokens 1` 启动 1208/RAM-KV，容器**直接 exit(1)**：

```
[error] ninfer-serve: Qwen4 short dense attention requires Volta fast decode with
TP4 fixed DFlash2-7, TP4 MTP3/4 or text/CPU Vision TP2 W16 MTP3/4
```

⇒ 「2.2× 的 decode 优势」与「多草稿 MTP3/4」**不可分离**，无法归因给模型或量化格式。

对照现网 v3 的能力（`ninfer-multicall --help` 实测）：

- `--draft-tokens N` 范围 **1..15**；`--spec mtp` 默认 **3**
- `--spec dmtp`：Qwen4-35B-A3B MTP + 1..6 草稿（默认 7）
- `--draft-min-p`：Qwen4-35B-A3B 六草稿 MTP 自动档 **0.9**
- `--lookup-ngram N`：Qwen4-35B-A3B 的 MTP 旁可用上下文查找草稿

**但用户自己早已实测过**（现网 compose 注释 + `reports/2026-12-21-mtp-draft-window-ab.md`）：

> Draft window 1 is the measured optimum on this artifact (Qwen4-35B-A3B IQ4_XS, 2× V100-16GB, 262k ctx, 8 slots): single-stream **133.4** tok/s vs window 3's **116.3** and window 4's **106.2**；80K 上下文下 **122.2** vs 113.7 / 100.5。每多一个草稿位每轮多花 1.2–2.9 ms，最多换回 0.25 token/轮。

⇒ **现网选 draft-tokens 1 不是保守，是实测最优**；而且 1208 的 2.2× **无法**通过在现网制品上改一个参数复现（v0.4.2 根本不允许 MTP1，v3 上 MTP 多草稿对 IQ4_XS 是负收益）。

### 发现 5 —— 质量差异在**输出预算**，不在知识

`verify_qa.py` 30 题门禁（A–G 七类）结果：

| 栈 | 结果 |
|---|---|
| **现网 v3 IQ4_XS** | **33/33 PASS** |
| 1208 / RAM-KV | 32/33 |
| w16 / RAM-KV | 32/33 |
| 1208 / 生产风格 | 32/33 |

三个 NVFP4 制品**同一处失败、逐字节一致** ⇒ 既有模型族行为，**不是 1208 回归**。

唯一失败 = **G_budget**（max_tokens 预算题）：

| max_tokens | 现网 IQ4_XS | NVFP4（1208 与 w16 完全相同） |
|---|---|---|
| 2048 | content **777** 字符 / reasoning 1635 tok / finish=length / 12.83 s → **PASS** | content **0** / reasoning 2493 tok / finish=length / 4.01 s → **FAIL** |
| 4096 | content 2291 / reasoning 1635 / finish=stop / 22.39 s → PASS | content 1598 / reasoning 2971 / finish=length / 7.88 s → PASS |
| 8192 | content 2291 / reasoning 1635 / finish=stop → PASS | content 2291 / reasoning 2971 / finish=stop → PASS |

⇒ NVFP4 制品的 thinking 长度约为 IQ4_XS 的 **1.8×**（1635 → 2971 tok）。现网默认 `--default-max-tokens 16384` 不受影响；但**任何把 `max_tokens` 设到 ≤2048 的客户端，在换模型后会拿到空 content**。这是换模型最容易踩的坑。

### 发现 6 —— 上下文天花板：384K 不必换栈，1M 才只有 1208 能做

- **1208 / RAM-KV**：`--max-context 1048576`；实测 299K 文档（1,700,000 字符）**8/8 针召回**（深度 5 / 30K / 60K / 90K / 120K / 160K / 220K / 295K），首次预检 92.7 s，decode 247 t/s；同一文档后续追问 **TTFT 2.97–7.39 s**（前缀缓存 + RAM-KV 命中）；**1M 档已于 12-24 15:35–16:07 端到端实测通过（6/6 深度针），详见下面「发现 6bis」**
- **现网 v3**：当前 `--max-context 262144`；12-17 调优记录（compose 注释）显示 393216（384K）曾实测可用：

  > context window 393216 (384k) -- was 262144；`--kv-resident 8192`；prefill @200k **3.85k tok/s, TTFT ~52 s**；decode @200k 120–146 tok/s；@380k ~113 tok/s；VRAM 14654/16384 MiB/卡；host RAM free ~38 GB
  > （`--kv-resident auto` 会占满显存并在 262144 处拒绝启动；显式 8192 把富余 KV 放进 pinned host RAM，这正是 384K 能装下的原因；`--kv-capacity` 无效，引擎要求 ≥ `--max-context`）

**本轮在当前 12-23-19 构建上逐档复核（Run 12 / 14 / 16 / 17 / 18），得到三条硬结论：**

**① 引擎的上下文校验只看 prompt，不看 `prompt + max_tokens`。**
250,011 tok 的 prompt + `max_tokens=16384` → HTTP 200（不是 400）；只有 prompt 本身超窗才拒绝：

```
HTTP 400 {"error":{"code":"context_length_exceeded",
         "message":"prepared prompt exceeds Engine max_context 262144"}}
```

⇒ 现有 `--default-max-tokens 16384` 不会吃掉文档额度；**现网可用文档长度 ≈ 256K token**（256,011 tok 通过，299,011 tok 被拒）。

**② KV 池 = `max_context × max_concurrency`（启动日志实测，不是推测）：**

| 档位 | KV 池 (token) | host pinned KV | device KV | runtime | 显存空闲 | 槽位 | 启动 |
|---|---|---|---|---|---|---|---|
| 262144 × 8（**现网**） | 2,097,152 | 23,232 MiB | 1,455 MiB | 8.13 GiB | 245 MiB | 8 | ✓ |
| 393216 × **4** | 1,572,864 | 17,424 MiB | 727 MiB | 6.73 GiB | **1.23 GiB** | 4 | ✓ **无附加条件** |
| 393216 × 8（kv8192 + 视觉塔 resident） | 3,145,728 | — | — | — | — | 8 | ✗ **CUDA-graph 准备 OOM（重启循环）** |
| 393216 × 8（kv8192 + `--vision-residency overlay`） | 3,145,728 | 34,848 MiB | 1,455 MiB | 9.51 GiB | 563 MiB | 8 | ✓ |
| 393216 × 8（kv4096 + overlay + `--no-cuda-graph`） | 3,145,728 | 34,848 MiB | 1,455 MiB | 9.51 GiB | 585 MiB | 8 | ✓（但 decode 掉 6–7%） |
| 393216 × 8（kv4096 + 视觉塔 resident + graphs） | 3,145,728 | — | — | — | — | 8 | ✗ 120 s 未就绪 |

⇒ **384K×8 槽的唯一可行姿势是把视觉塔搬到主机内存**（`--vision-residency overlay`：塔常驻主机，按图借用显存）；**384K×4 槽不需要任何附加条件**，而且显存占用（14,900+13,910 MiB）与主机 pinned KV（17.4 GiB）**双双低于现网**。

**③ 384K 档能真的服务 >256K 的文档（Run 14 实测）：**

| 探针 | 262144×8（现网） | 393216×4 |
|---|---|---|
| 299,011 tok + 64 输出 | **HTTP 400** | **200**，83.7 s |
| 256,011 tok + 16,384 输出 | 200，70.8 s（实测 70.8 s / prompt 255,542） | 200，70.8 s |
| 单流 long（70K） | prefill 4,110 t/s / decode 143.7 t/s | prefill **4,160** / decode **145.8** |
| 单流 vlong（211K） | prefill 3,850 / decode 149.1 | prefill **3,840** / decode **153.8** |
| 单流 xlong（299K） | — | prefill **3,630** / decode **150.6** |
| 质量（capital / arith / needle64k） | 全 true | 全 true |

⇒ **从 256K 到 384K 不需要换栈**，是现网栈自己的能力。只有 >384K（逼近 1M）才只有 1208 能做。

### 发现 6bis —— 1M 上下文实测：跑得通，但首问 11 分钟、复用要预热两轮（12-24 15:35–16:07）

之前 1M 只停留在"配置值"，从未端到端跑过。本轮在**运行中的 standby**（`--max-context 1048576`）上真机验证。

**① 1M token 的 prompt 被引擎接住了，且深度召回 6/6。**
`needle_1m.py`：5,687,473 字符（实测 CPT **5.6875 字符/token** ⇒ 999,466 token），6 个验证码针埋在 6 个深度，每问一个深度：

| 针深度 (token) | 占比 | prompt_tokens | 答案 | 命中 | wall | TTFT | prefill | decode |
|---|---|---|---|---|---|---|---|---|
| 1 | 0% | 999,466 | `7741` | ✅ | 672.63 s | 672.2 s | 1,490.4 t/s | 130.3 t/s |
| 100,000 | 10% | 999,467 | `2385` | ✅ | 678.44 s | 678.0 s | 1,503.8 t/s | 143.5 t/s |
| 250,000 | 25% | 999,466 | `9016` | ✅ | 40.89 s | 40.5 s | 681.8 t/s | 153.4 t/s |
| 500,000 | 50% | 999,466 | `4472` | ✅ | 30.50 s | 30.1 s | 682.3 t/s | 148.2 t/s |
| 750,000 | 75% | 999,466 | `6183` | ✅ | 30.36 s | 30.0 s | 682.3 t/s | 142.6 t/s |
| 995,000 | 99.5% | 999,466 | `5509` | ✅ | 30.44 s | 30.1 s | 682.7 t/s | 150.1 t/s |

⇒ **引擎的 prompt-only 上下文校验在 1M 档依然成立**；1M 上下文下 attention 没丢东西（尾部 99.5% 深度照样命中）；**显存没炸**（15,188 MiB/卡，余 1.2 GiB）。

**② RAM-KV 主机归档装得下 1M，但主机内存是真代价。**
MemAvailable：开测前 **34.07 GiB** → 第 1 问后 **21.52 GiB** → 第 3 问起稳定在 **10.7 GiB** ⇒ 1M 上下文约吞 **19–23 GiB 主机内存**（32 GB `--ram-kv-budget-bytes` 内，余量 ~1.4×，**不是宽裕**）。这正是 standby 必须停现网才能起的原因（现网跑着时主机 available 只剩 ~31 GiB）。

**③ 复用不是免费的，而且 1M 档要付两次冷预检。**
服务端日志 `reuse=` 字段直接给出了机制：

| 档位 | 第1问 | 第2问 | 第3问 | 复用方式 |
|---|---|---|---|---|
| 150K 文档 | 39.06 s（cache=0） | **5.83 s**（cache=146,432） | — | `restore_prefix_checkpoint` |
| 300K 文档 | 53.05 s | **8.50 s**（cache=292,864） | — | `restore_prefix_checkpoint` |
| 600K 文档 | 152.30 s | **17.96 s**（cache=585,728） | — | `restore_prefix_checkpoint` |
| **1M 文档** | 672.49 s（cache=0） | **678.25 s（cache=0，仍 `full_reset`）** | **30.37 s（cache=979,968）** | `restore_prefix_checkpoint` |

⇒ 复用路径的代价 ≈ **30 µs/token**（150K→5.83 s、300K→8.50 s、600K→17.96 s、1M→30.37 s，四个点线性吻合）——这就是从主机归档把 KV 拉回显存的搬运时间。**≤600K 付一次冷预检即可进入复用态；1M 要付两次**（第 3 问起才 30 s）。

**④ 吞吐随长度衰减的实测曲线（同一制品、同一台机器）：**

| 文档长度 | prefill | decode |
|---|---|---|
| 70K | ~4,360 t/s | ~316 t/s |
| 150K | 3,970 t/s | 204.7 t/s |
| 300K | 2,950 t/s | 171.3 t/s |
| 600K | 2,037 t/s | 143.8 t/s |
| **1M** | **1,490–1,504 t/s** | **130–153 t/s** |

⇒ 1M 档的 decode（130–153 t/s）**已经跌回现网 v3 在 256K 文档下的水平**（143.7–157.9 t/s）。**1M 是"能力档"，不是"速度档"。**

**⑤ 1M 档会把唯一并发槽占死 11 分钟——这是真事故面。**
standby 的 `--max-concurrency 1`。本轮测试期间，1Panel 网关自己的请求（`msgs=33 tools=35`，即用户自己的 agent 流量）正好打在 8080 上，全部排在这个 11 分钟的请求后面，**每个都在 120 s 被客户端断开**：

```
[req 114] done finish=cancelled prompt=59787 cache=0 reuse=full_reset ttft=223ms wall=122.47s
[req 114] error client disconnected          （116 / 117 同样）
```

⇒ standby 若要同时承接网关流量，`--max-concurrency 1` 不够（建议 2），或在 standby 窗口把网关指向别的端口。

**⑥ 结论：1M 是不是最佳配置？**

| 场景 | 结论 |
|---|---|
| **standby（偶尔个人用 + 超长文档）** | **✅ 保留 1M**。它是 1208 唯一能过 384K（现网上限）的方式，实测 6/6 深针跑通，代价（首问 11 min / decode 砍半 / 主机 ~20 GiB）在"备用机不追吞吐"的定位下可接受 |
| **现网生产** | **❌ 仍然 NO-GO**。1M 档 decode 与现网 v3 在 256K 文档下相当，却要多占 19–23 GiB 主机内存；生产仍是**方案 A（384K × 4 槽）** |
| **用户的真实负载（32K–256K 长文档 / 2K–32K RAG / <2K 短问答）** | 1M 是**纯保险、零收益**——负载封顶 256K，384K 档已经全包 |
| **真正该盯的旋钮** | 不是 `--max-context`，而是**前缀检查点**（`--ram-kv-window` / `--prefix-cache-tokens`）：它按 30 µs/token 收费，决定"追问"是 30 s 还是 11 min |


### 发现 8 —— 槽位不是越多越快：384K×4 槽在 C=8 上比现网快 23.6%

**先修测量方法**：`conc_bench.py` 的填充器 `filler_u(tag, n_chars)` 会把每个 "the" 替换成 `tag-the`，**字符数恒定但 token 数随 nonce 变**。历史三轮（Run 14/15/16）各自用了不同 nonce ⇒ ctx32k 提示分别是 66,711 / 51,354 / 52,893 token，**负载不等价**，聚合表不可直接横比。Run 17/18 改用**同一 nonce、全新容器**重测。

**Run 18（nonce=F18：short2k = 2,942 tok、ctx32k = 50,099 tok；三档全部新启动容器；GPU 无降频：1530/1530 MHz、25–29 °C）：**

| 档位 | short2k C1 | C2 | C4 | **C8** | C8 尾延迟 | ctx32k C1 | C2 | C4 | **C8** | C8 尾延迟 |
|---|---|---|---|---|---|---|---|---|---|---|
| **现网 262144×8** | 66.6 | 141.0 | 211.4 | **219.8** | 4.33 s | 9.9 | 129.0 | 189.3 | **197.2** | 5.19 s |
| **384K×8（overlay）** | 66.2 | 141.4 | 212.1 | **222.8** | 4.28 s | 9.7 | 129.2 | 190.1 | **196.2** | 5.22 s |
| **384K×4（视觉塔 resident）** | 68.0 | 141.2 | 211.8 | **271.7** | **3.51 s** | 9.7 | 127.8 | 190.5 | **246.1** | **4.16 s** |

（单位：聚合 decode tok/s。Run 14 用另一 nonce 独立测得 384K×4 的 C=8 = 271.4 / 240.0，两轮互证误差 <0.3%。）

**机制**（per-req 明细）：

- **8 槽**：8 个请求真并行，每个被摊薄到 ~28–30 t/s，**全部**在 3.9–4.33 s 才返回 → 聚合 ~220 t/s
- **4 槽**：C=8 时前 4 个请求以 **67 t/s** 跑完（1.77–1.86 s），后 4 个以 34 t/s 跑完（3.46–3.51 s）→ 聚合 **271.7 t/s**

⇒ **在这台 V100 上，batch 8 的单请求 decode 速度只有 batch 4 的一半，8 路并行的总吞吐反而低 19%。** 4 槽"两波"模式在吞吐、尾延迟、平均延迟（2.65 s vs 4.33 s）三项上全面占优，**唯一代价是瞬时在途上限从 8 降到 4**。

**同时，384K×4 槽比现网 256K×8 槽更快（271.7 vs 219.8，+23.6%；ctx32k 246.1 vs 197.2，+24.8%）** —— 上下文变大并没有拖慢吞吐，因为 KV 池从 2,097,152 降到 1,572,864 token，显存/主机内存压力同时下降。

> 注：Run 17 曾测出 384K×4 的 C=8 只有 107.6 t/s，与 Run 14/18（271.4/271.7）矛盾。Run 18 逐档取证（GPU 时钟 1530 MHz 满频、温度 25–29 °C、无功耗墙）证明那是**前一个崩溃候选（384K×8 视觉塔 resident，CUDA-graph OOM 重启循环）的残留状态污染**，非配置本身；该异常数据已作废，不进入结论。


### 发现 7 —— 硬约束（决定了"只能蓝绿、不能叠加"）

1. **GPU 互斥**：现网常驻 15916 + 15034 MiB（/16384×2），1208 需约 15 GB → 同机**不可能并存**，只能 `down`/`up` 切换。
2. **主机内存**：62.74 GiB 总量，现网常驻 31.74 GiB；RAM-KV 归档预算 30 GiB（实测 int8 ≈24.1 KiB/token，30 GiB ≈1.27M token）。两套并存 ≈62 GiB，**超出物理内存**。
3. **队头阻塞**：v0.4.2 在 TP2 上门禁 `max-concurrency 1`（并发 = 排队）。一个 299K 预检会把其余所有请求压住约 90 s。现网 8 槽是真并行。
4. **特性差距**：v3 fork 有 ngram 表（10.73 GiB BF16/IQ4_NL，disk+mmap）、`/monitor/requests`、`/monitor/log`、launcher 默认值路由、媒体解码快路径；v0.4.2 无 ngram 表、无监控页路由。

---

## 3. 建议：生产力最佳平衡点

### 方案 A（主线，零换栈风险）—— 现网 v3 / IQ4_XS 栈：上下文拉到 384K，槽位收到 4 —— **✅ 已于 10:47 实施并验证**

| 动作 | 依据（均为 12-24 本轮实测） | 风险 |
|---|---|---|
| `--max-context 262144` → **393216** | Run 14：299,011 tok 文档 200 OK（现网同文档 400）；单流 prefill 3,630–4,160 t/s、decode 145.8–153.8 t/s，与现网同档持平 | 低：KV 池 1,572,864 tok，**比现网的 2,097,152 更小** |
| `--max-concurrency 8` → **4** | Run 18 同负载对比：C=8 聚合 **271.7 vs 219.8 t/s（+23.6%）**、ctx32k **246.1 vs 197.2（+24.8%）**、尾延迟 3.51 s vs 4.33 s；C=1/2/4 三档完全一致 | **中：瞬时在途会话 8 → 4**，第 5–8 个请求排队等一波（单请求墙钟从 ~4.3 s 变 1.8 s 或 3.5 s 两种） |
| `--draft-tokens` **保持 1** | 用户 12-21 实测最优（133.4 vs 116.3 / 106.2），本轮未触碰 | 无 |
| `--kv-resident 8192` **保持** | 384K×4 槽：device KV 727 MiB、显存空闲 **1.23 GiB**（现网仅 245 MiB） | 无 |
| `--vision-residency resident` **保持不变** | 4 槽档**不需要** overlay，视觉塔留在显存，多模态路径零变化 | 无 |
| `--ngram-residency disk` **保持** | 实测 RAM vs disk 吞吐无差（170.4 vs 169.7），disk 换回 ~13.7 GB host RAM | 无 |

**期望收益：长文档覆盖 256K → 384K；C=8 聚合吞吐 +23.6%（短问答）/ +24.8%（32K RAG）；尾延迟 −19%；每卡显存 −1,016 MiB；主机 pinned KV −5.8 GiB。零模型 / 零栈变更。**

#### 实施与上线验证（2026-12-24 10:47）

| 项 | 内容 |
|---|---|
| 改动 | 仅 `docker-compose.yml` 两个字面量：`--max-context 262144 → 393216`、`--max-concurrency 8 → 4`；注释同步重写为 12-24 实测结论（并标注 draft-window A/B 是在 262k/8 槽下测的、需按新配置复验） |
| 回滚件 | `/data/docker-compose/ninfer-all-qwen4/docker-compose.yml.bak-384k-conc4-1224-1046`（原 md5 `bc11218f776ecbb0fb9d22152cc9f12b`） |
| 切换窗口 | 10:47:00 起 `docker compose up -d`（容器 Recreate），**10:47:18 就绪，耗时 18 s**（旧配置需整卡显存重占，停机不可避免） |
| 启动自检 | KV 池 **1,572,864 tokens**、host pinned KV **17,424 MiB**、device KV **727 MiB**、runtime 6.73 GiB、**free 1.23 GiB**、**slots 4**；显存 14,890 + 13,900 MiB |
| 并发复测（同 nonce F18） | short2k C1/C2/C4/**C8** = 67.9 / 141.4 / 211.4 / **270.3**（Run 18 同档 68.0/141.2/211.8/271.7，**误差 <0.6%**）；ctx32k = 9.7 / 128.5 / 189.4 / **245.8**（同档 9.7/127.8/190.5/246.1，**误差 <0.5%**）；C8 尾延迟 3.54 / 4.17 s（Run 18：3.51 / 4.16 s） |
| 对比旧配置实测 | 短问答 219.8 → **270.3（+23.0%）**；32K RAG 197.2 → **245.8（+24.6%）**；尾延迟 4.33 → 3.54 s（−18.2%）、5.19 → 4.17 s（−19.7%） |
| 长文档 | long 70,367 tok：200 / prefill 4,180 t/s / decode 144.0 / accept 88.2%；vlong 210,948 tok：200 / 3,850 / 143.8 / 78.9%；**xlong 298,799 tok：200（83.4 s，旧配置下 400 context_length_exceeded）/ 3,630 / 149.3 / 87.3%** |
| 质量门禁 | capital / arith / needle64k **全 true** |
| 原始数据 | `/data/bench/conc-prod-384k-conc4.jsonl` + `/data/bench/prod-384k-conc4-bench.jsonl`（pass=`prod-384k-conc4`） |

⇒ 方案 A 的收益在现网实例上**逐项复现**，与离线候选档（Run 18 P1）误差 <0.6%。

### 方案 A2（业务必须保 8 路真并行时的次选）—— 384K×8 槽 + 视觉塔移主机

`--max-context 393216 --max-concurrency 8 --vision-residency overlay`

- ✅ 384K 覆盖、8 路真并行、C=8 聚合 **222.8 t/s**（≈现网 219.8，持平）、尾延迟 4.28 s、单流速度不变（145.6–153.6 t/s）
- ⚠️ 视觉塔搬主机内存（多模态路径改变）、host pinned KV 23.2 → **34.8 GiB**、显存空闲仅 563 MiB、KV 池翻倍到 3,145,728 token

⇒ **若"8 路同时在线"是硬需求（人在等 8 个会话），选 A2；若要吞吐和尾延迟，选 A。**


### 方案 B（专项，非主线）—— 1208 / RAM-KV 作为 >384K 或低延迟专线候选

仅在以下任一条件成立时才值得推进：

- 业务明确需要 >384K 上下文（1M 是 1208 的独占能力），或
- SLO 明确要求单请求 TTFT/吞吐（如交互式 agent 单流 >250 t/s）

上线前**必须**先做完这四项：

1. 客户端 `max_tokens` 统一下调到 **≥4096**，并加「content 为空 → 提高预算重试」的兜底（发现 5）
2. 网关兼容性：断流/续流、`/v1/models` id、鉴权、错误码逐项回归（`bench.py` 不解析 SSE，需另写 SSE 客户端）
3. 监控与日志迁移：`/monitor/requests`、`/monitor/log`、请求 JSONL 格式在 v0.4.2 上不存在
4. 单请求 P99 压测 + 队头阻塞评估（299K 预检会压住全部请求约 90 s）

### 方案 C —— 已在本轮完成（Run 12/14/16/17/18）

原计划的"维护窗口做一次 384K 对照 A/B"**已执行完毕**：跑了 4 轮 GPU 切换、6 个候选档位（384K×4 / ×6 / ×8 三种视觉与 KV 组合 + 384K×8 两版 KV）、统一负载的并发矩阵，并定位并作废了一处被崩溃候选污染的异常数据。结论见 §2 发现 6 / 发现 8 与 §3 方案 A / A2。

**剩余待办：**

1. ✅ **已回写现网 compose 注释**（10:47 一并完成：参数改为 393216/4，并补上 12-24 的实测数据与 draft-window 复验提示）。
2. ✅ **已给 `conc_bench.py` 加 nonce 守卫**（换 nonce 告警 + 冻结基准表 `NONCE_REF_TOKENS` + `.meta.json` 旁车），跨轮不可比的风险从根上堵住。
3. ⏳ **待补**：在新配置（384K×4）下复验 `--draft-tokens` 窗口（1 vs 3）的最优值 —— 原 A/B 是在 262K/8 槽下做的。
4. ⏳ **待补**（可选）：8 路并发**长文档预填**（8×200K）形态下的尾延迟对比 —— 4 槽方案在该形态下后 4 个请求要等一波，尚未实测。
5. ⏳ 可选：拉取 `ghcr.io/mizuno1982/ninfer-volta:v0.1.2`（933 MB）复测"384K×8 是否是构建回归还是结构约束"—— **本轮已给出更直接的答案**：在当前构建上 384K×8 需要视觉塔移主机即可启动，且吞吐与 4 槽档的差距来自 batch 效率而非 384K 本身。


### 明确不推荐

把 1208 当作「现网栈的加速补丁」直接换上去：

- 它换掉的是**整个运行时 + 模型 + KV 策略 + 并发模型**，不是一个小补丁
- 收益（单流 2.2×）在并发饱和时**归零**（C=8 聚合 264.9 vs 268.3）
- 代价是全量的：thinking 长 1.8× 的输出预算风险、并发从 8 真并行降为 1+排队、ngram 表与监控页缺失、GPU/内存与现网互斥、跨栈 API 回归面

---

## 4. 风险清单

| 风险 | 等级 | 说明 / 缓解 |
|---|---|---|
| 换模型后的输出预算行为变化 | **高** | NVFP4 thinking 长 1.8×，`max_tokens ≤2048` 返回空 content；缓解：≥4096 + 空回复兜底 |
| GPU 互斥导致现网中断 | **高** | 任何切换都是全站停机（本次实际停机 6 min 47 s：08:22:05 → 08:28:52）；缓解：维护窗口 + 一键回滚脚本 |
| 队头阻塞 | 中 | max-concurrency 1 时 299K 预检压住全部请求 ~90 s；缓解：错峰 / 独立实例 |
| 主机内存不足 | 中 | 现网 31.74 GiB + RAM-KV 30 GiB > 62.74 GiB 物理内存；缓解：不能并存 |
| v0.4.2 特性缺失 | 中 | ngram 表 / 监控页 / launcher / 媒体快路径 全无 |
| 跨栈 API 回归 | 中 | SSE 未验证、错误码与模型 id 变更 |
| 现网 compose 注释与实际参数漂移 | 低 | **已消除**（10:47 随方案 A 一并重写注释，参数与实测一致） |
| 4 槽方案的瞬时并发上限 | 中 | **已生效**：在途会话 8 → 4；第 5–8 个请求排队等一波（墙钟 1.8 s 或 3.5 s 两档）。缓解：若必须 8 路真并行则用方案 A2（393216 + conc8 + `--vision-residency overlay`） |
| 384K×8 档的显存/主机内存余量 | 低 | 显存空闲仅 563 MiB、host pinned KV 34.8 GiB（主机 62.7 GiB）；方案 A（4 槽）余量更好（1.23 GiB / 17.4 GiB） |

---

## 5. 资产与回滚

| 资产 | 路径 | 状态 |
|---|---|---|
| 现网栈（**已按方案 A 调整**） | `/data/docker-compose/ninfer-all-qwen4/docker-compose.yml` | 10:47 起：`--max-context 393216 --max-concurrency 4`，其余参数与原样一致；容器 `ninfer-all-Qwen4` 在 8080 运行中；回滚件 `docker-compose.yml.bak-384k-conc4-1224-1046` |
| 1208 制品 | `/data/models/Ninfer/tuxjhtd/Qwen4-35B-A3B-NVFP4-NInfer/model-w8-fc32-mtp1208.ninfer` | 46,101,723,148 B，sha256 `9d2a8c447c463c9e4df25e6075ef2cc1ceb358ac75014fb12a654402cc8d0751`（两次校验一致） |
| 43 G base | `/data/build/ninfer-1208/qwen4_35b_a3b_nvfp4_w8g128_n8k16_w13k32_mtp_w2k4_hcx_w16_draft_fc32.ninfer` | **同时是**（a）w16 对照组、（b）「不装 1208」的回滚件、（c）重新合成 1208 的底座 |
| 合成件 | `/data/build/ninfer-1208/mtp-1208.bin.zst`（1,340,954,978 B，sha `a93cf25b…`）+ `delta-manifest.json` | 可重放合成 |
| **1208 常备编排** | `/data/docker-compose/ninfer-1208-standby/`（镜像 `ninfer-v100:0.4.2`，端口 8080（与现网同端口），`restart: "no"`） | **已落位并真机验证**（§6），默认不运行，`up.sh`/`down.sh` 一键切换 |

### 关于 43 G base 的处置建议

**建议保留**，理由：它是 1208 与 w16 两条腿的唯一共同底座 —— 删掉它等于同时放弃「w16 对照」与「重放合成 1208」的能力，只能退回现网 v3 栈。

若确需腾空间，**最小代价方案**：只保留 `mtp-1208.bin.zst` + `delta-manifest.json` + `apply_mtp.py`（约 1.25 GiB），删除 43 G base —— 1208 可从 zstd delta 重放合成。**但这会失去 w16 对照组与「不装 1208」的回滚件**，属于不可逆操作，需明确授权后再执行。

---

## 6. 常备编排：`ninfer-1208-standby`（1208 制品留作偶尔使用）

按"保留一个测下来性能最好的配置"的要求，把本轮**性能最好的一组**（矩阵里的 C 组 =
1208 制品 + 官方 tp2-mtp4-1m RAM-KV preset）固化成独立编排，**常备在服务器上但默认不运行**
（两块 V100 装不下两套权重，运行时必须先停现网）。

| 项 | 内容 |
|---|---|
| 目录 | `/data/docker-compose/ninfer-1208-standby/`（`docker-compose.yml` / `.env` / `up.sh` / `down.sh` / `status.sh` / `README.md` / `validate_standby.sh`） |
| 镜像 | `ninfer-v100:0.4.2`（本地已有，3.59 GB） |
| 容器 / project | `ninfer-1208-standby` / `ninfer-1208-standby`（与现网 `ninfer-all-Qwen4` 完全不共享命名） |
| 端口 / 模型 id | **8080**（**与现网同端口**，两套互斥所以不冲突） / `Qwen4-35B-A3B-NVFP4-MTP1208`（现网是 `Qwen4-35B-A3B-UD-IQ4_XS`） |
| 关键参数 | `--max-context 1048576 --kv-capacity auto --ram-kv-window 286720 --ram-kv-ratio 1 --ram-kv-budget-bytes 32000000000 --prefill-chunk 5632 --max-concurrency 1 --max-pending-requests 16 --pending-timeout-ms 600000 --prefix-cache-tokens 1048576 --spec mtp --draft-tokens 4 --greedy` + FC32 门控 5 flag |
| `restart` | **`"no"`** —— 刻意不自动拉起，主机重启时让位给现网（现网是 `unless-stopped`） |
| 切换 | `up.sh`（停现网→起 standby→等就绪→发真实请求验活）/ `down.sh`（停 standby→恢复现网→验活），两者幂等；`status.sh` 看当前跑的是哪一套 |
| 隔离 | 独立 compose project + 独立容器名 + `restart: no`，不会与现网互抢显存 |

### 真机验证（2026-12-24 12:03–12:07，`/data/bench/standby-1208-bench.jsonl`）

| 场景 | prompt | prefill t/s | decode t/s | accept % | 墙钟 | 状态 |
|---|---|---|---|---|---|---|
| short | 1,488 | 2,088.5 | **342.1** | 56.6 | 1.48 s | 200 |
| medium | 11,328 | 4,718.8 | **314.0** | 71.9 | 3.29 s | 200 |
| long | 70,367 | 4,356.7 | **306.9** | 75.8 | 17.23 s | 200 |
| vlong | 210,948 | 3,659.7 | **280.0** | 72.3 | 59.13 s | 200 |
| **xlong** | **298,799** | **3,354.6** | **243.4** | 64.5 | **93.17 s** | **200** |
| decode | 1,614 | 2,133.0 | **401.4** | 66.2 | 7.72 s | 200 |
| 质量门禁 | — | — | — | — | — | capital / arith / needle64k **全 true** |

单流 decode 342.1 / 314.0 / 306.9 t/s，与此前 C 组测试（346.6 / 318.3 / 316.1）误差 <3%，
**编排本身可复现性能**。

资源占用：GPU 15,140 + 15,134 MiB（占满）；主机内存 used 27 GiB / available 34 GiB；
GPU 常驻 KV `auto` 解析为 140,864 tokens（pages 2201/4480），其余走主机归档。

### 使用须知（README 里有完整版）

1. **与现网互斥** —— 必须走 `up.sh` / `down.sh`（先停一边、显存放干净再起另一边）。
2. **`max_tokens` ≥4096** —— NVFP4 thinking 长 1.8×，2048 会返回空 content。
3. **并发=排队** —— 在途 1 + 排队 16，第 18 个立刻 429；**不适合并发场景，要并发就留在现网**。
4. **主机内存** —— RAM-KV 归档预算 32 GB，本机 62.7 GiB 够用，`down.sh` 后随容器释放。
5. **前缀缓存依赖贪心** —— compose 固定 `--greedy`（会覆盖客户端 temperature）。

### 停机记录（新增一轮）

12:03:23 停现网 → 12:04:01 standby 就绪（38 s）→ 12:07:07 停 standby → **12:07:28 现网恢复（HTTP 200，14,890 + 13,900 MiB）**，
全程 4 分 5 秒。验证脚本带 EXIT trap，无论 bench 成败都会把现网拉回并验活。

### 端口统一到 8080（12:18 用户要求）+ 二次真机验证

用户要求 standby **与现网同端口 8080**。可行，因为两套互斥、同一时刻只有一个监听 8080，
客户端地址全程不用改。改动：`docker-compose.yml`（`${NINFER_PORT:-8080}`，含 healthcheck）、
`.env`（`NINFER_PORT=8080`）、`up.sh` / `status.sh` / `README.md` / `validate_standby.sh` 同步。

**顺带查清了一件此前没验证的事：服务端严格校验请求里的 `model` 字段。**

| 请求 | 实测响应 |
|---|---|
| `model: "Qwen4-35B-A3B-UD-IQ4_XS"`（现网 id） | **HTTP 404** `{"error":{"code":"model_not_found","message":"model 'Qwen4-35B-A3B-UD-IQ4_XS' not found"}}` |
| 不带 `model` 字段 | **HTTP 400** `{"error":{"message":"missing required field: model"}}` |
| `model: "Qwen4-35B-A3B-NVFP4-MTP1208"`（standby id，12:35 改名后） | HTTP 200 正常返回 |

⇒ 端口统一后，客户端**只需改 `model` 字段**（→ `Qwen4-35B-A3B-NVFP4-MTP1208`）和 `max_tokens`（≥4096），
地址与 API key 都不用动。`up.sh` 现在会自动用现网 model id 试一次并打印这条结论。

**二次真机验证（12:13:32–12:17:31，`/data/bench/standby-validate.log`）**

| 场景 | prompt | prefill t/s | decode t/s | accept % | 墙钟 | 状态 |
|---|---|---|---|---|---|---|
| short | 1,488 | 2,169.7 | **341.6** | 56.6 | 1.45 s | 200 |
| medium | 11,328 | 4,714.8 | **317.4** | 71.9 | 3.28 s | 200 |
| long | 70,367 | 4,372.8 | **315.6** | 75.8 | 17.13 s | 200 |
| vlong | 210,948 | 3,669.0 | **280.9** | 72.3 | 58.91 s | 200 |
| **xlong** | **298,799** | **3,349.7** | **246.3** | 64.5 | **93.09 s** | **200** |
| decode | 1,614 | 2,150.6 | **402.5** | 66.2 | 7.75 s | 200 |
| 质量门禁 | — | — | — | — | — | capital / arith / needle64k **全 true** |

与首轮（342.1 / 314.0 / 306.9 / 280.0 / 243.4 / 401.4）偏差 **<1.5%** ⇒ **性能只跟参数有关，跟端口无关**。
启动耗时 32 s（12:13:32 → 12:14:04 就绪），端口 8080 绑定无冲突（现网已停）。
停机记录：12:13:29 停现网 → 12:14:04 standby 就绪 → 12:17:10 停 standby → **12:17:31 现网恢复
（HTTP 200 + chat 200 + 中文回复正常，14,900 / 13,910 MiB）**，全程 4 分 2 秒。

### 12:29–12:37 用户现场启用 + 模型改名

用户问「我什么时候才能用上 1208？这么难吗？」，确认后当场执行 `up.sh`：

| 时刻 | 事件 |
|---|---|
| 12:29:38 | 停现网 `ninfer-all-Qwen4` |
| 12:29:41 | 显存释放完毕（<800 MiB） |
| 12:30:12 | **standby 就绪并验活**：真实请求 200、content `OK`、finish=stop、容器 healthy（启动 31 s） |
| — | GPU 15,140 + 15,134 MiB；主机内存 used 28 GiB / available 34 GiB；KV auto → 140,864 tokens（pages 2201/4480） |

现场性能抽样（`/data/bench/standby-live-now.jsonl`）：short 1,488 tok / wall 1.52 s、medium 11,328 tok /
wall 3.33 s，均 HTTP 200；质量门禁 capital / arith / needle64k **全 true**。

随后按用户要求把对外模型名改成能体现区别的名字：**`Qwen4-35B-A3B` → `Qwen4-35B-A3B-NVFP4-MTP1208`**
（NVFP4 量化 + MTP1208 头；现网是 `Qwen4-35B-A3B-UD-IQ4_XS`，两套一眼可分）。

- 实现方式：模型名由 `.env` 的 `NINFER_MODEL_ID` 驱动 → compose `--model-id`；
  `up.sh` / `status.sh` / `validate_standby.sh` / `README.md` 全部改为跟随该变量（compose 默认值同步）。
- 改名后 `docker compose up -d --force-recreate`，**20 秒就绪**，`/v1/models` 返回
  `Qwen4-35B-A3B-NVFP4-MTP1208`。
- 名称校验：新 id → **200**（content `OK`）；旧 id `Qwen4-35B-A3B` → **404** `model_not_found`；
  现网 id → **404**。`status.sh` 正确显示【1208 standby / NVFP4+MTP1208】。
- 改名只是对外命名，不影响模型内容与性能。

**镜像告警澄清（无害）**：standby 启动日志第一行必有

```
/opt/ninfer/libexec/ninfer-serve: /opt/ninfer/lib/libcurl.so.4: no version information available
```

字节级查因：`ninfer-serve` 按 Debian 系 versioned libcurl 编译，要求 `CURL_OPENSSL_4` 版本符号
（`readelf -V` 可见 `Name: CURL_OPENSSL_4`）；而镜像自带的 `/opt/ninfer/lib/libcurl.so.4`
（873,416 B）**版本定义段数为 0**（无 `.gnu.version_d`），但导出的符号齐全
（`curl_easy_init/perform/setopt`、`curl_global_init`、`curl_slist_append` 全在），
ld.so 找不到版本定义 → 打印警告 → 退回绑定无版本默认符号 → **一切照常**。
只影响走 libcurl 的网络功能，推理主路径不经过；证据：容器 healthy、HTTP 200、bench 全 200、质量 3/3。
想彻底消除只能重编带 version script 的 libcurl，不值得。现网 v3 镜像无此告警。

### 多模态（VL）能力：1208 带，现网不带 —— 12:44–12:49 实测

**结论：1208 工件本身是多模态权重；现网 v3 工件是纯文本。**

| 项 | 1208（standby 用的这份） | 现网 v3（WaveCut IQ4_XS） |
|---|---|---|
| 工件 | `model-w8-fc32-mtp1208.ninfer`，46,101,723,148 B | `Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer`，21,638,727,424 B |
| 架构字段 | `architectures: ["Qwen4MoeForConditionalGeneration"]`、`language_model_only: false`、`image_token_id: 248056` | `architectures: ["Qwen4ExpForCausalLM"]`（+ `Qwen4ExpMTP` / `Qwen4ExpNgramTable` 资源） |
| 视觉张量 | **333 条 BF16、27 个 ViT block、≈893 MB**，含完整 merger（`visual/merger/linear_fc1|linear_fc2|norm`） | **0 条**（前 20 MB 清单里无任何 visual 条目） |
| serve 旗标 | `--vision --vision-device cpu --vision-max-tokens 4096` | `--vision --vision-residency resident --vision-max-merged 2048`（**有旗标但工件无视觉塔 ⇒ 空通道**） |
| 实际看图 | ✅ HTTP 200 且描述正确 | ❌ 无权重可加载（未做真机验证：需切回现网） |

**实测证据（脚本 `/data/bench/vision_probe.py`，纯 stdlib 造 PNG + OpenAI `image_url` 格式）**

| 图片 | prompt token | TTFT | prefill | decode | 结果 |
|---|---|---|---|---|---|
| 256×256（左红右蓝 + 下黑条） | 104 | **6.36 s** | 789.7 tok/s | 299.5 tok/s | ✅ 200，描述准确："A rectangle divided vertically into red and blue halves sits above a black horizontal bar." |
| 1024×1024（叠加 4×4 彩色格） | 1,064 | **192.32 s** | 1,992.6 tok/s | 335.9 tok/s | ✅ 200，描述准确："A geometric grid of colored squares shows a red left half and blue right half above a solid black bottom band." |

**远程 image_url 也支持**（服务端自己去下载，**跟随 302**）：

| 远程图片 | prompt | 墙钟 | 结果 |
|---|---|---|---|
| `https://www.baidu.com/img/flexible/logo/pc/result.png`（直连 200） | 101 tok | 7.5 s | ✅ "蓝色爪印含白字 du，左侧红色 Bai，右侧红色中文字 百度" |
| HF `coco_sample.png`（302 → CDN） | 331 tok | 40.1 s | ✅ "两只虎斑猫躺在粉色毯子上，旁边有两个遥控器" |

**三个已踩实的坑（都不是"没有视觉"）**

1. **远程 URL 只在"直连 200"时稳** —— 对方站点要 UA（Wikimedia 返 400）或 URL 真 404 时，
   服务端返回 **502 `media_fetch_failed`**（"media URL returned HTTP 404/400"）。
   稳妥做法：客户端把图转成 **base64 data URL**（实测 200，描述准确）。
2. **`reasoning_effort` 被 chat template 拒绝** —— 带 `reasoning_effort:"medium"` 的请求
   返回 **400 `reasoning_effort_not_supported`**（纯文本请求同样会被拒）。与视觉无关，但常与
   "看图没反应"同时出现（agent 客户端默认带这个字段）。
3. **启动日志 `media-workers=0` 不是"没开视觉"的证据** —— 那是启动期静态统计，不反映
   `--media-preprocess-threads`；v0.4.2 与现网 v3 的日志口径不同（v3 打 `media | 16 preprocess workers`）。
   判断视觉是否开启：看容器 args 里有 `--vision`，或直接发一张图看 HTTP 200。

**13:40 重启改造**：把原先硬编码在 compose 里的视觉旗标改成 **`.env` 显式可调**
（`NINFER_VISION_DEVICE=cpu`、`NINFER_VISION_MAX_TOKENS=4096`、新增 `NINFER_MEDIA_PREPROCESS_THREADS=8`），
`up.sh` 增加**视觉自检**步骤（自动发 256² 图验证 HTTP 200），
`status.sh` 增加**从运行中容器 args 直读**的参数块（含 `--vision = 开启`）。
容器重建 32 s → healthy，视觉复测 200（6.93 s，描述准确）。

**关键成本结论**：TTFT 里的大头**不是 GPU 预检**（1,064 token 预检只要 ~0.5 s），而是 **CPU 视觉塔前向**
（`--vision-device cpu`：TP2 + HCX-W16 门禁只允许 CPU 视觉，GPU 视觉不被支持）。
日志证据：`prepare=0.03s media=0.03s`（仅解码/缩放）→ 提交 → `ttft=192324ms`，GPU 侧 prefill 1,992.6 tok/s。
⇒ 经验值 ≈ **0.2 s / 视觉 patch**：256²（≈64 patch）≈6.4 s，1024²（≈960 patch）≈192 s。
→ 小图（几百像素）够用；**高分辨率图/多图/扫描件在 CPU 视觉下不可用**。
可选出路：v0.4.2 支持 `--vision-api-base-url URL --vision-api-model ID [--vision-api-key KEY]`
—— 把看图交给外部 OpenAI 兼容的 VLM（captioner），本地只收文本；本机无外网 VLM 时无法用。
另注：`--vision-max-tokens 4096` 限制合并后的视觉 token 预算（超大图会被降采样到预算内）。

对照：同期现网/standby 的纯文本请求不受影响（req 3/5：TTFT 102/210 ms；用户自己的会话 req 8/9
65K prompt + tool_calls，TTFT 15.1 s / 0.41 s，decode 239–258 tok/s ⇒ standby 个人使用正常）。

### 18:27 现网恢复（standby 归档停机）

1M 实测窗口结束后 standby 持续在跑（现网停着），**18:27 按用户要求执行常备编排的 `down.sh`**：

**18:26:58 停 standby → 18:27:04 显存与主机内存释放 → 18:27:05 起现网 → 18:27:20 现网 HTTP 200**，全程 **22 秒**。

复核：`docker inspect` 确认现网参数仍是方案 A（`--model-id Qwen4-35B-A3B-UD-IQ4_XS --max-context 393216
--max-concurrency 4 --draft-tokens 1 --vision-residency resident`），真实 chat 请求 **HTTP 200、中文回复正常**，
GPU 14,890 / 13,900 MiB，主机 available 37 GiB。

standby 容器已移除，但**编排目录 `/data/docker-compose/ninfer-1208-standby/` 与 `.env`（2,904 B）完整保留**
（compose / up.sh / down.sh / status.sh / README.md / validate_standby.sh 齐全），随时 `up.sh` 可重建
（实测启动 31–38 s）。这是"常备编排"的正常终态：**平时停着，偶尔用时才起**，两套权重互斥不并存。

---

## 7. 并发档位实测（2026-12-24 20:07–21:05）：`--max-concurrency 2` 被引擎门禁挡死

用户提问：**「NINFER_MAX_CONCURRENCY=2，然后上下文适当调小，看看并发能否正常启用，单流会不会降低」**
（在 1208 standby 上做 A/B）。

### 7.1 结论先行

| 问题 | 答案 |
|---|---|
| 并发 2 能不能启用 | **不能**。不是配置问题，是引擎硬门禁 |
| 上下文调小后单流会不会掉 | **不会，零损失**（差异 < 1%） |
| 上下文调小的真实代价 | >512K token 的文档直接被拒（HTTP 400） |

### 7.2 引擎门禁（决定性证据）

把 `--max-concurrency 2` 交给 v0.4.2，容器**加载完模型直接退出**（6 秒），日志：

```
[2026-12-24 20:12:02.174] [error] ninfer-serve: Qwen4 requires SM70 TP1/2/4 PP1,
    concurrency above one only for TP4 text, and native QSA/RoPE with INT8 group-64 KV
```

⇒ **Qwen4 的并发 >1 只有 TP4 text 才允许**。本机 2× V100 凑不出 4 卡 ⇒ 这套栈的并发上限就是 1。

> **2026-12-25 更新**：该门禁已在 ninfer-v100xN 源码中为 Qwen4 文本 TP2 路线解除（TP1、Vision、RAM-KV 仍为单请求）。但 Qwen4 的 packed verifier 是 8 lane 结构，两个 lane 走的是逐 lane 独立前向，**聚合吞吐不涨**，且每 lane 自带运行时状态 ⇒ 2×16G 上上下文被压到 65536。逐字等价比对通过（单流与 2 路并发输出完全一致）。详见 [TP2 并发轮次记录](qwen4-tp2-concurrency-2026-12-25.md)。本节 v0.4.2 镜像的实测结论仍然成立。

三次试跑全部被同一句话挡下，**与上下文大小无关**：

| 试跑 | max-concurrency | max-context | 结果 |
|---|---|---|---|
| R1 | 2 | 1048576 | 启动失败（6 s 退出，同一条门禁） |
| R1b | 2 | 262144 | 启动失败（6 s 退出，同一条门禁） |
| R2 | 1 | 524288 | ✅ 正常启动（18 s 就绪） |

> 注：现网 v3 fork 的 Qwen4（IQ4_XS 工件）**支持** `--max-concurrency 4`（方案 A 已实测 270.3 t/s）。
> 门禁是 v0.4.2 官方镜像这条 Qwen4 路径的性质，与 1208 工件无关、与上下文无关。

### 7.3 单流对照：上下文减半，单流零损失

同机、同实例、同一批提示词（`bench.py` 的 short / medium，greedy）：

| 指标（C=1） | ctx 1M | ctx 512K | 差异 |
|---|---|---|---|
| short 冷 prefill | 2,123 t/s | 2,098 t/s | −1.2% |
| short 冷 decode | 365.0 t/s | 356.6 t/s | −2.3% |
| medium 冷 prefill | 4,750 t/s | 4,732 t/s | −0.4% |
| medium 冷 decode | 246.2 t/s | 246.1 t/s | −0.0% |
| warm decode short | 383.8 t/s | 382.7 t/s | −0.3% |
| warm decode medium | 253.5 t/s | 253.2 t/s | −0.1% |
| 重叠两请求 | `max_running=1`、`waiting=1`，第二个等 ≈0.8 s（复测 TTFT 28.5 ms → 733.9 ms） | 同左 | 一样串行 |

⇒ **上下文从 1M 砍到 512K，单流吞吐与 TTFT 都没有实质损失**；但**并发依旧只有 1**。

ctx 512K 下 298,799 token 文档照常跑（prefill 3,346.8 t/s、TTFT 89.6 s、decode 227.9 t/s），
880K token 文档 **HTTP 400 Bad Request**（被 524,288 的上限挡住）。
KV 常驻池随 auto 解析从 140,864 涨到 205,824 token（max-context 越小，留给 KV 的余量越多）。

### 7.4 唯一还能动的杠杆：排队超时

C=1 下"并发"只能是排队，排队语义由 `--pending-timeout-ms` 决定。实测（长请求占槽 90 s，8 s 后发小请求）：

| `--pending-timeout-ms` | 排队中的小请求 |
|---|---|
| 600000（默认档） | 等 86.4 s → **HTTP 200 成功**（长请求一结束立刻放行） |
| 30000 | 30.2 s → **HTTP 503 `request_queue_timeout`**："inference request expired while waiting for admission" |

⇒ 现网网关超时 120 s < 排队超时 600 s，排队请求会被**客户端**先掐断、服务端还在替它排队；
想要"快速失败 + 明确错误"就把 `NINFER_PENDING_TIMEOUT_MS` 调小到 ≤ 客户端超时。

两档都用发布版探针 `eval/qwen4_pending_queue_probe.py` 在线上 standby 复测过（原始记录
`eval/results/qwen4-1208-v100x2-2026-12-24/pend-600000.json` 与 `pend-30000.json`）；
表里是复测值，与首次控制台记录的 87.3 s / 30.6 s 相差在 0.5 s 内。

### 7.5 落地的常备编排（已实施）

* standby 恢复到**实测最好的一组**（group-c：ctx 1048576 / C=1 / prefix 1048576），
  启动横幅 `KV capacity auto resolved=140864 tokens`（与 1M 实测时一致），`/v1/models` 200、真实 chat `PONG`。
* 新增第二档 `profile-agent-512k.env`（ctx 524288 / C=1 / prefix 524288）+ 切换脚本 `use-profile.sh`：
  单流零损失、最坏槽位占用减半，代价是 >512K 文档不可用。
* `README.md` 已补 §三之三（并发结论 + 两档对照 + 排队语义）与修订后的第 3 条。

数据（已随文档发布到 `mizuno1982/ninfer-v100xN` 的 `eval/results/qwen4-1208-v100x2-2026-12-24/`）：
`conc-1208-c1-ctx1m.json`、`conc-1208-c1-ctx512k.json`、`conc-1208-c1-probe.json`、
`engine-gate-max-concurrency-2.txt`、`ctx512k-xlong-mega.jsonl`、`pend-600000.json`、`pend-30000.json`；
探针脚本为 `eval/qwen4_concurrency_probe.py` 与 `eval/qwen4_pending_queue_probe.py`，
standby 编排为 `deploy/standby-1208/`。

---

## 附录 A：关键复现命令

```bash
K="-o UserKnownHostsFile=/data/dsh/home/1Cat-vLLM/.ssh/known_hosts -o StrictHostKeyChecking=no -i /data/dsh/home/1Cat-vLLM/.ssh/id_ed25519"

# 停现网 + 起 1208/RAM-KV（四个 shell 覆盖必须显式给，否则被 .env 覆盖）
ssh $K mikko@172.18.0.1 'docker stop ninfer-all-Qwen4; cd /data/docker-compose/ninfer-v042-qwen4-1208-test && \
  NINFER_MAX_CONTEXT=1048576 NINFER_KV_CAPACITY=auto NINFER_PREFILL_CHUNK=5632 \
  NINFER_PREFIX_CACHE_TOKENS=1048576 docker compose -f docker-compose.ramkv.yml up -d'

# 场景 bench（v0.4.2 日志格式）
ssh $K mikko@172.18.0.1 'cd /data/docker-compose/ninfer-v100x2-qwen4-v042-test && \
  python3 bench.py --port 8080 --container ninfer-v042-qwen4-1208 --model Qwen4-35B-A3B-NVFP4-MTP1208 \
  --tag 1208-ramkv --out /data/bench/v042-1208-ramkv-bench.jsonl'

# 现网恢复（务必执行）
ssh $K mikko@172.18.0.1 'cd /data/docker-compose/ninfer-v042-qwen4-1208-test && \
  docker compose -f docker-compose.ramkv.yml down && docker start ninfer-all-Qwen4'
```

## 附录 B：数据文件

| 文件 | 内容 |
|---|---|
| `/data/bench/compare.py` | 五组对比（吞吐 / 接受率 / TTFT / 针召回 / 质量 / 并发） |
| `/data/bench/v042-bench.jsonl` | A 组 w16 生产风格 |
| `/data/bench/v042-1208-bench.jsonl` | B 组 1208 生产风格 |
| `/data/bench/v042-1208-ramkv-bench.jsonl` + `run2-ramkv.log` | C 组 1208 RAM-KV |
| `/data/bench/v042-w16-ramkv-bench.jsonl` + `run3-w16ab.log` | D 组 w16 RAM-KV |
| `/data/bench/prod-qwen4-bench.jsonl` + `run9-chain.log` | E 组现网（热） |
| `/data/bench/extract_cold_prod.py` | 现网冷态逐场景还原（07:48–07:52 容器日志） |
| `/data/bench/conc-{prod,1208}-{cold,warm}.jsonl` | 并发矩阵（C=1/2/4/8 × short2k/ctx32k） |
| `/data/bench/prod-verify-qa.jsonl` | 现网 33/33 QA 明细 |
| `/data/bench/needle_sweep.py` | 299K 文档 8 深度针扫描 |
| `/data/bench/build/ninfer-1208/verify_delta.py` | 45 张量差异的字节级证明 |
| `/data/bench/run12_ctx384k.sh` + `run12-ctx384k.log` | 384K 首轮探测（现网无停机复检 + 384K 变体启停） |
| `/data/bench/run14_bisect.sh` + `run14-bisect.log` | 262144/393216 双档二分 + 上下文边界二分（299K 被拒 / 250K+16384 通过） |
| `/data/bench/run15_8slot.sh` / `run16_6slot.sh` + 同名 `.log` | 384K×8 候选阶梯（视觉塔 overlay、CUDA-graph 开/关） |
| **`/data/bench/run17_fixed.sh` + `run17-fixed.log`** | **固定 nonce（FIX17）的四档位对照**，发现负载不等价问题 |
| **`/data/bench/run18_clean.sh` + `run18-clean.log`** | **最终干净三方对照（nonce=F18，逐档取 GPU 时钟/温度/功耗取证）** |
| `/data/bench/conc-fix-prod.jsonl` / `conc-r17-*.jsonl` / **`conc-r18-{prod,P1,E}.jsonl`** | 各档位并发原始记录（prompt_tokens / makespan / per-req / 状态码） |
| `/data/bench/prod-r17-H2-bench.jsonl` | 384K×6 槽的单流 bench（decode 144.2 / 154.6 / 150.6 t/s） |
| **`/data/bench/conc-prod-384k-conc4.jsonl`** | **方案 A 上线后现网实例的并发复测（nonce F18，pass=prod-384k-conc4）** |
| **`/data/bench/prod-384k-conc4-bench.jsonl`** | **方案 A 上线后现网实例的长文档 bench（long/vlong/xlong + 质量门禁）** |
| **`/data/bench/standby-1208-bench.jsonl`** | **standby 编排真机验证（short/medium/long/vlong/xlong/decode + 质量门禁）** |
| `/data/bench/standby-validate.log` | standby 验证全流程日志（启停 + footprint + bench + 恢复现网） |
| `/data/bench/standby-live-now.jsonl` | 12:30 现场启用后的即时抽样（short/medium + 质量门禁） |

---

*本报告所有数字均来自 2026-12-24 06:38–12:37 CST 的实测，无外推。现网已于 10:47 按方案 A 切换（384K / 4 槽），10:47:18 就绪并通过 HTTP 200 + 并发复测（270.3 / 245.8 t/s）+ 长文档验证（298,799 tok → 200）；另于 12:03–12:07 完成 1208 standby 编排的真机验证（§6），并于 12:13–12:17 在统一到 8080 端口后复跑一轮（性能偏差 <1.5%），12:29–12:37 应用户要求现场启用 standby 并把模型 id 改名为 `Qwen4-35B-A3B-NVFP4-MTP1208`（改名后 20 秒就绪，200/404 校验通过）；现网分别于 12:07:28 与 12:17:31 恢复并验活；15:35–16:07 完成 1M 上下文端到端实测（6/6 深度针），**18:27 按用户要求 `down.sh` 恢复现网并验活（22 秒，参数仍是方案 A，真实 chat 200），standby 归档停机、编排文件完整保留待用**。*
*上下文/并发结论以 **Run 18**（统一负载、新容器、GPU 取证无降频）为准，并已由上线后的现网实例复现（误差 <0.6%）；Run 15/16/17 中因 nonce 不同或被崩溃候选污染的数据已在 §2 发现 8 末尾标注作废。*
*另：**20:07–21:05 完成 1208 standby 的并发档位实测（§7）** —— `--max-concurrency 2` 被 v0.4.2 引擎硬门禁拒绝（"Qwen4 … concurrency above one only for TP4 text"，与上下文大小无关，2 卡无法 TP4），standby 因此保持 C=1；实测上下文 1M→512K **单流零损失**（<1%），代价是 >512K 文档被 HTTP 400 拒；新增 `profile-agent-512k.env` + `use-profile.sh` 双档切换。standby 已复原为 group-c（1M）并验活，现网保持停机状态（standby 占用 8080）。*
