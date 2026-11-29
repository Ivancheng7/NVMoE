[English](README.md) | [简体中文](README.zh-CN.md)

# 想不想在你的游戏本上试试亲自全量部署1.6T的MoE大模型呢？

你的下一台LLM基础设施，何必是H100

[![Rust Preflight](https://github.com/Ivancheng7/NVMoE/actions/workflows/rust-preflight.yml/badge.svg)](https://github.com/Ivancheng7/NVMoE/actions/workflows/rust-preflight.yml)
[![CI](https://github.com/Ivancheng7/NVMoE/actions/workflows/ci.yml/badge.svg)](https://github.com/Ivancheng7/NVMoE/actions/workflows/ci.yml)
[![Check](https://github.com/Ivancheng7/NVMoE/actions/workflows/check.yml/badge.svg)](https://github.com/Ivancheng7/NVMoE/actions/workflows/check.yml)
![CUDA 12.8+ | sm_120](https://img.shields.io/badge/CUDA-12.8%2B%20%7C%20sm__120-76B900?logo=nvidia)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

| 全量检查点 | 稳态解码（`RTX 5060 Ti 16GB`, `sm_120`） | 长上下文与 Live HTTP SSE 服务面 |
| --- | --- | --- |
| `DeepSeek-V4-Flash-0731` FP4（`156 GiB`，43 层，256 选 6 路由） | CLI 真实 Prompt（32–512 tok）**`0.289–0.338 s/tok`（`2.96–3.46 tok/s`）**（`100%` bit-exact）；冷启动 1-tok 闸门 `12.873s → 0.808s/tok`（`pos 1..7`，稳态尾步 `0.622–0.668 s/tok`） | 上下文默认 **`8192`**（支持 **`32768+`**）；多轮中文 SSE 稳态 ITL **`360–380 ms/tok`（`2.63–2.78 tok/s`）**，Turn 3 TTFT **`67.70s → 18.84s`（`-72.2%`）**，精确 Prefix 命中 **`11.99 ms`**，路由读盘 **`-78.8%`** |

![sm_120稳态每token链路](docs/assets/readme/25-sm120-steady-chain.svg)

**NVMoE**（**NV**Me 直读流式 + **NV**IDIA 消费级显卡 + **MoE**）是基于 Rust 与 `cuda-oxide` 构建的全量 MoE 推理引擎，可在单张 16 GB 消费级显卡上运行官方全量 `deepseek-ai/DeepSeek-V4-Flash-0731`（revision `9e165c30e2704aec5d9d593cce3eebd58bbef1cb`，`156 GiB`，43 层，256 选 6 路由专家，单专家 `12.75 MiB`），并提供 CLI 与 OpenAI 兼容的 `/v1/chat/completions` HTTP SSE 服务。

无需多卡 H100 集群或有损重量化，NVMoE 将 NVMe 到显存的数据搬运作为一等推理任务调度：权重存于 WSL 原生 ext4 块设备，统一 `FlashVramBudget` 将 16 GB 显存（`15.93 GiB`，实测峰值 `14.8–15.1 GiB`，`0 OOM`）精细划分为 43 层固定权重（`6.40 GiB`）、常驻 BF16 Final Head（`1.01 GiB`）、全模型压缩 GPU KV（`DeviceModelKvCache`）以及自动占满剩余空闲显存的 **VRAM L1 级路由专家缓存**（`440–476` 槽，`~5.5–5.9 GiB`），配合 6 流专家并行与跨层路由前瞻预取。

## 单卡 16 GB RTX 5060 Ti（`sm_120`）实测结果

以下全部数据均在同一台机器实测：**WSL2 + NVIDIA GeForce RTX 5060 Ti 16 GB（`sm_120`，`15.93 GiB` VRAM，`15 GiB` Host RAM）+ CUDA 12.8**，权重位于 WSL 原生 ext4 块设备。阶段 3 OFF/ON 对比均使用同一份 release 二进制（SHA-256 `963e7a32...c1ec6`），**100% bit-exact**（峰值显存 `14.8–15.1 GiB / 16 GiB`，`0 OOM`）。

### 1. 阶段 3 同二进制 CLI 与 Live HTTP SSE 实测对比（`OFF → ON`）

| 实测负载 | 阶段 3 OFF | 阶段 3 ON（当前默认） | 提速与验证口径 |
| --- | ---: | ---: | --- |
| CLI `512-tok + 8-step`（`4×128`，CSA/4=128 行，HCA/128=4 行） | `0.653 s/tok` | **`0.289 s/tok`（`3.46 tok/s`）** | **`2.26×`**，VRAM 稳态命中 `98.8%`，Attention 稳定 `114.9 ms/tok` |
| CLI `260-tok + 8-step`（`2×128+4`） | `0.653 s/tok` | **`0.290 s/tok`（`3.45 tok/s`）** | **`2.25×`**，VRAM 稳态命中 `98.5%`，对比串行 host 参考链 `263/263` tok × 43 层 `100%` bit-exact |
| CLI `32-tok + 8-step`（中文） | `0.671 s/tok` | **`0.329 s/tok`（`3.04 tok/s`）** | **`2.04×`**，VRAM 稳态命中 `94.9%`，`routed 130.9 ms` |
| CLI `zh167 + 16-step`（中文 `>128`） | — | **`0.338 s/tok`（`2.96 tok/s`）** | VRAM 稳态命中 `94.6%`，`routed 138.1 ms` |
| CLI `1-tok + 8-step`（极端冷启动） | `0.812 s/tok`（`pos 1..7: 0.981s`） | **`0.622–0.668 s/tok`（`1.50–1.61 tok/s`）** | `pos 1..7` `0.981 → 0.808 s/tok`，Routed 读盘 **`-51%`** |
| **Live HTTP SSE** 3 轮中文对话（跨 `>128` 与 `>256` 上下文） | ITL `664–681 ms/tok`<br>3 轮总耗时 `180.76 s`<br>Routed 读盘 `388.14 GB` | ITL **`360–380 ms/tok`（`2.63–2.78 tok/s`）**<br>3 轮总耗时 **`84.68 s`（`2.13×`）**<br>Routed 读盘 **`82.36 GB`（`-78.8%`）** | ITL 较同二进制 OFF **`1.79×–1.85×`**（较阶段 1+2 基线 `905–974 ms/tok` 提速 **`~2.6×`**）；Turn 2（`179+24=203` tok）TTFT **`43.59s → 16.92s`（`-61.2%`**，Prefix 跳过 `105/179`）；Turn 3（`287+24=311` tok）TTFT **`67.70s → 18.84s`（`-72.2%`**，Prefix 跳过 `202/287`）；精确 Prefix 命中（`82/82` tok）TTFT **`11.99 ms`**；VRAM L1 命中率 `77.3%–77.5%`，3 轮逐 token 与全关基线 `100%` 一致 |

### 2. 完整优化演进链路（`A → 阶段 3`）

| 阶段 | 已落地的核心优化 | 实测时延 / 吞吐 | 验证口径与说明 |
| --- | --- | --- | --- |
| `A` | 早期非驻留基线（`04bcf43`） | `12.873 s/tok`（8 步 e2e `103.381 s`） | `sm_120` 首条 43 层精确锚点（峰值显存 `1.47 GB`） |
| `B` | 固定参数主机常驻 + Prompt Chunk + Attention 设备链 + 路由直入锁页槽 + Final Head 6 线程（`dc22c8e`） | `12.873 → 3.183 s/tok`（e2e `33.88–36.82 s`） | Attention `18.6 → 13.5 ms/层`，Final Head `440 → 102 ms/tok` |
| `C → D` | 43 层固定权重常驻显存（`b620ef7`） | `3.183 → 2.304 s/tok`（配对中位数 `1.378×`） | 4 轮正反交错 A/B，`4/4` 逐位一致（显存 `+6.35 GB`） |
| `E` | 路由 6 专家 6 流并行 fan-out（`9799a0c`） | `2.39 → 1.98 s/tok`（1-tok）；`1.581 s/tok`（32-tok） | CLI 与服务面交错配对 A/B（峰值显存 `8.24 GB`） |
| `F` | 服务面跨请求显存常驻与路由槽位缓冲复用（`9dc963a`） | 第 2 请求起 TTFT `18.5–19.1s → 13.6–14.4s` | 跨请求 `344/344` 层全显存命中 |
| **阶段 1+2 + 长上下文** | 全链路 GPU 驻留单 token 与唯一专家去重批处理 Prefill（4-row tiled FP4 `block32`）+ BF16 Final Head 常驻（`1.01 GiB`，`~5.6–6.2 ms/step`）+ `DeviceModelKvCache` + 解除 `128` 上下文硬限制（`COLIBRI_V4_MAX_CONTEXT=8192`，支持 `32768+`）+ GPU `indexer_topk_v4_f32`（32K 实测 `74.9 µs/call`）+ LRU `PrefixKvCache` | 服务面基线 `905–974 ms/tok`；叠加 0-stack FP4（OFF）达 `0.653–0.671 s/tok` | 保留 `KV_WINDOW = 128` 模型滑动窗语义的同时彻底解除 `128` 长度上限；统一 `FlashVramBudget` |
| **阶段 3（当前默认）** | **FP4 核去栈优化**（`0 B stack, 0 STL/LDL`，提速 `7.7×–8.5×`）+ **VRAM L1 级路由专家缓存**（`440–476` 槽，`2Q/LFRU + TinyLFU`）+ **跨层路由前瞻预取**（`76.5 MiB` 独立锁页池，0 VRAM 污染）+ `PinnedHostBuffer` 异步传输与 Serve `CANCEL` 即时中断 | CLI **`0.289–0.338 s/tok`（`2.96–3.46 tok/s`）**；Live SSE **`360–380 ms/tok`（`2.63–2.78 tok/s`）** | 同二进制 A/B 提速 `1.79×–2.26×`，路由读盘直降 `51%–78.8%`，`100%` bit-exact（峰值 `14.8–15.1 GiB`，`0 OOM`） |

![sm_120 16GB显存预算与多轮服务收益](docs/assets/readme/26-sm120-residency-tradeoff.svg)

| 运行配置（`RTX 5060 Ti 16 GB`，`15.93 GiB` VRAM） | 稳态解码速度 | 峰值显存 | 显存分配与说明 |
| --- | ---: | ---: | --- |
| **阶段 3 默认**（`FlashVramBudget` + VRAM L1 `auto` + 跨层预取） | **`0.289–0.338 s/tok`**（`2.96–3.46 tok/s` CLI）/ **`360–380 ms/tok`** SSE | `14.8–15.1 GiB` | 固定权重 `6.40 GiB` + BF16 Final Head `1.01 GiB` + 8K KV `59 MiB` + VRAM L1 `~5.5–5.9 GiB`（`440–476` 槽），`0 OOM` |
| 关闭阶段 3 缓存与预取（`VRAM_EXPERT_CACHE_SLOTS=0`, `CROSS_LAYER_PREFETCH=0`） | `0.653–0.671 s/tok`（`1.49–1.53 tok/s`） | 不含 `~5.5–5.9 GiB` L1 缓存 | 保留 `6.40 GiB` 固定权重、`1.01 GiB` BF16 Final Head、0-stack FP4 与长上下文 |
| 关闭固定权重常驻（`COLIBRI_V4_FIXED_RESIDENT_GIB=0`, `VRAM_EXPERT_CACHE_SLOTS=0`） | `3.183 s/tok`（历史 `C` 基线） | `1,825 MB` | 低显存回退模式（剩余约 `14 GB`） |

> [!NOTE]
> 完整运行台账与图表数据源见 [`sm120-steady-ab.csv`](docs/assets/readme/sm120-steady-ab.csv)、[`sm120-figure-data.json`](docs/assets/readme/sm120-figure-data.json) 与 [`docs/experiments/`](docs/experiments/)。

## 核心架构设计

### 1. 全链路 GPU 驻留、0-Stack FP4 内核与批处理 Prefill
- **非路由路径全显存常驻**：43 层固定权重（`6.40 GiB`）、BF16 Final Head（`1.01 GiB`，`~5.6–6.2 ms/step`）以及全模型压缩 GPU KV（`DeviceModelKvCache`）跨 token 与跨 HTTP 请求常驻 VRAM。
- **FP4 反量化核零栈优化**：消除 `decode_fp4_nibble`/`decode_e4m3fn` 中 `544 B/线程` 的 local-memory 栈开销（`ptxas` 实证 `0 B stack, 0 STL/LDL`），在保持 `block32` 逐位一致的前提下实现 **`7.7×–8.5×`** 内核提速。
- **按唯一专家去重批处理 Prefill**：多 token 预填充按每层命中的唯一专家去重加载，并以 4-row tiled FP4 `block32` 内核批量执行，避免重复读盘。

### 2. 解除 `128` 上下文硬限制（默认 `8192`，支持 `32768+`）与 Prefix KV 复用
- **统一长上下文参数**：通过 `COLIBRI_V4_MAX_CONTEXT`（默认 `8192`，按显存预算支持 `32768+`）解除旧 `128` 硬上限，同时严格保留模型原生的 `KV_WINDOW = 128` 滑动窗语义。
- **极低压缩 KV 占用**：全模型 43 层 GPU KV 仅占 **`5.38 MiB + 6.72 KiB/tok`**（4K 仅 `32 MiB`，8K 仅 `59 MiB`，32K 仅 `220 MiB`）。
- **并行 GPU Top-K 索引核**：`indexer_topk_v4_f32` 在 32K（`keys=8192, topk=512`）下实测仅 **`74.9 µs/call`**。
- **字节预算 LRU `PrefixKvCache` 与多轮零重传复用**：通过 `COLIBRI_V4_PREFIX_CACHE_MIB`（默认 `512 MiB`）管理前缀缓存，结合 Serve 连续多轮 GPU KV 零重传复用——3 轮对话 Turn 3（`>256` 上下文）TTFT 直降 **`-72.2%`**，精确 Prefix 命中恢复（`82/82` tok）TTFT 仅 **`11.99 ms`**。
- **统一 `FlashVramBudget`**：按「固定权重 → BF16 Final Head → GPU KV 与 Scratch → 安全余量（`COLIBRI_V4_VRAM_HEADROOM_MIB`，默认 `1024 MiB`）→ 剩余显存全部划给 VRAM L1 专家缓存」顺序编排。

### 3. VRAM L1 级路由专家缓存与跨层前瞻预取
- **零拷贝 VRAM L1 路由专家缓存（`COLIBRI_V4_VRAM_EXPERT_CACHE_SLOTS`）**：自动利用剩余空闲 VRAM 分配约 `440–476` 槽（单专家 `12.75 MiB`，合计 `~5.5–5.9 GiB`）；命中时 **零读盘、零 PCIe H2D、零 D2D 拷贝**，直接驱动 FP4 内核执行。
- **抗扫描与防冲刷策略**：采用 `2Q/LFRU + TinyLFU` 策略抵御 43 层循环扫描与批处理 prefill 冲刷，并在 Serve 模式下跨请求持久化（Live 3 轮 SSE 命中率 `77.3%–77.5%`，CLI 稳态命中率 `94.6%–98.8%`）。
- **跨层路由前瞻预取（`COLIBRI_V4_CROSS_LAYER_PREFETCH`）**：`L0..2` 利用确定性 `tid2eid` 精确预取，`L3..42` 由轻量预测核异步预取至 `76.5 MiB` 独立主机锁页池（`0` VRAM 污染）。
- **低竞争异步下发与即时中断**：`PinnedHostBuffer` 异步 H2D 与主线程直发 VRAM 命中消除 CUDA 驱动锁竞争；Serve `CANCEL` 支持即时中断并排空在途预取任务。

### 4. `sm_120` 数值可复现基线

所有优化阶段均以 43 层贪婪解码结果逐位一致作为准入门槛：

```text
argmax                 55222
hidden_bf16_digest     5ed8bf88beae3cfe
layers                 43
fp4_accum              block32
final_head             gpu_bf16_resident（默认） | canonical_cpu_streamed_bf16（cpu 臂）
```

由 `verify_baseline.py`（配合 `COLIBRI_V4_FLASH_FINAL_HEAD_ARM=cpu`）与 `outputs_match.py` 逐 token 校验的 8 步 `hidden_bf16_digest` 链：

```text
5ed8bf88beae3cfe, 316e5495ca424b39, a521547b2586e458, 1963dfeaaf30264c,
b970da7913a57a1c, 12c6b45cecf9d53b, e0f441542fa53991, 69ed859929ee9042
```

- **长上下文逐位等价**：`260-tok + 8-step`（`2×128+4`）已与串行 host 参考链完成 `263/263` tok × `43` 层 `100%` bit-exact 验证；Live 3 轮中文 SSE（`>256` 上下文）逐 token 与全关基线 `100%` 一致。
- **关于 `sm_120` 与官方 TileLang FP4 的说明**：在消费级 Blackwell（`sm_120`）上，官方 TileLang 0.1.8 FP4 内核存在跨次运行不一致；将官方 oracle 升级至 TileLang 0.1.14 后，双方首步 argmax 均对齐到 `55222`（第 0–7 层逐位一致，第 8 层 `route_weight_bits` 首次分叉）。早期 Ada `sm_89` 的 `43/43` 对齐记录保存在[归档 README](docs/archive/README.sm89-12gb-rtx4080.zh-CN.md)。
- **移除 `DSpark` 投机解码臂（`2026-10-01`）**：设置 `COLIBRI_V4_FLASH_DSPARK` 将显式报错，详见 [`docs/experiments/2026-09-18-sm120-dspark-acceptance.md`](docs/experiments/2026-09-18-sm120-dspark-acceptance.md)。

## 快速开始

### 环境要求
- **系统与存储**：WSL2 / Linux，模型权重必须放在 **WSL 原生 ext4 块设备**上（运行时会拒绝 `/mnt/c` 和 `/mnt/d` 挂载路径）。
- **显卡与工具链**：NVIDIA Blackwell `sm_120` 显卡（默认常驻 + VRAM L1 缓存建议 16 GB 显存）+ **CUDA Toolkit 12.8+**。

### 1. 准备权重与编译

将官方 `deepseek-ai/DeepSeek-V4-Flash-0731`（revision `9e165c30e2704aec5d9d593cce3eebd58bbef1cb`）下载到 WSL 原生 ext4 目录（可从 Hugging Face 获取，或运行 `python3 tools/download_modelscope_0731.py`），随后构建 `sm_120` release 二进制：

```bash
git clone https://github.com/Ivancheng7/NVMoE.git
cd NVMoE/rust

export COLIBRI_DSV4_MODEL_DIR=/mnt/colibri-native/deepseek-v4-flash-0731-9e165c30e2704aec5d9d593cce3eebd58bbef1cb
export COLIBRI_CUBLAS_EXACT_LIB=/usr/local/cuda-12.8/targets/x86_64-linux/lib/libcublas.so.12.8.5.5
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}

cargo oxide doctor
./run-identified.sh build --arch sm_120 -- --release -p colibri-cuda
```

### 2. CLI 生成与数值基线校验

使用默认启动脚本执行 8 步贪婪解码（若运行旧版 `verify_baseline.py` 校验 `canonical_cpu_streamed_bf16`，可显式指定 `COLIBRI_V4_FLASH_FINAL_HEAD_ARM=cpu`）：

```bash
COLIBRI_V4_RESULT_JSONL="$PWD/flash-result.jsonl" ./colibri-cuda/tools/run_flash_cli.sh
COLIBRI_V4_FLASH_FINAL_HEAD_ARM=cpu COLIBRI_V4_RESULT_JSONL="$PWD/flash-cpu-check.jsonl" ./colibri-cuda/tools/run_flash_cli.sh
python3 colibri-cuda/tools/verify/verify_baseline.py "$PWD/flash-cpu-check.jsonl"
```

<details>
<summary>核心运行时环境变量与可选调优开关</summary>

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `COLIBRI_V4_MAX_CONTEXT` | `8192` | 统一最大上下文长度（按显存预算支持 `32768+`，保留 `KV_WINDOW = 128` 滑动窗语义） |
| `COLIBRI_V4_PREFIX_CACHE_MIB` | `512` | `PrefixKvCache` 主机内存字节预算（MiB，`0` 为关闭） |
| `COLIBRI_V4_VRAM_EXPERT_CACHE_SLOTS` | `auto` | VRAM L1 路由专家缓存槽位（`auto` 在 16 GB 卡自动分配 `~440–476` 槽；`0` 关闭；`<N>` 指定上限） |
| `COLIBRI_V4_CROSS_LAYER_PREFETCH` | `1` | 跨层路由前瞻预取至 `76.5 MiB` 锁页主机池（`1` 开，`0` 关） |
| `COLIBRI_V4_VRAM_HEADROOM_MIB` | `1024` | `FlashVramBudget` 保留的显存安全余量（MiB） |
| `COLIBRI_V4_FIXED_RESIDENT_GIB` | `10` | 43 层固定权重显存常驻上限（设 `0` 关闭常驻，峰值可压回约 `1.8 GB`） |
| `COLIBRI_V4_FLASH_FINAL_HEAD_ARM` | `gpu_bf16` | Final Head 执行臂（`gpu_bf16` 常驻 `1.01 GiB`，`~5.6–6.2 ms/step`；`cpu` 为流式 BF16） |

直接调用二进制示例：

```bash
env \
  COLIBRI_V4_FLASH_BASE=1 \
  COLIBRI_V4_FLASH_TOKEN_IDS=0 \
  COLIBRI_V4_GREEDY_STEPS=8 \
  COLIBRI_V4_MAX_CONTEXT=8192 \
  COLIBRI_V4_STREAM_READ_MODE=buffered \
  COLIBRI_V4_FLASH_PREFETCH=1 \
  COLIBRI_V4_FLASH_MHC_LINEAR_ARM=cublas \
  COLIBRI_V4_FLASH_ROUTER_LINEAR_ARM=cublas \
  COLIBRI_V4_FLASH_ROUTER_SCORE_ARM=libdevice \
  COLIBRI_V4_RESULT_JSONL="$PWD/flash-result.jsonl" \
  "$PWD/target/release/colibri-cuda"
```
</details>

### 3. 启动 OpenAI 兼容 HTTP 服务

启动本地 `/v1/chat/completions` SSE 服务（默认 `COLIBRI_V4_MAX_CONTEXT=8192`、`MAX_TOKENS=1024`，固定权重、BF16 Final Head、VRAM L1 专家缓存与 Prefix KV 缓存跨请求持久化）：

```bash
COLIBRI_V4_MAX_CONTEXT=8192 MAX_TOKENS=1024 ./colibri-cuda/tools/run_flash_serve.sh
```

在另一个终端发起流式对话请求：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4-flash-0731",
    "messages": [{"role": "user", "content": "你好，请用两句话介绍你自己。"}],
    "max_tokens": 128,
    "stream": true
  }'
```

## 仓库结构

| 路径 | 职责说明 |
| --- | --- |
| [`rust/colibri-cuda/`](rust/colibri-cuda/) | 面向 `sm_120` 的 `DeepSeek-V4-Flash-0731` Rust + `cuda-oxide` 主推理引擎（含 `vram_expert_cache.rs` 与 `expert_prefetch.rs`） |
| [`rust/colibri-cuda/tools/`](rust/colibri-cuda/tools/) | CLI 与服务启动脚本（`run_flash_cli.sh`、`run_flash_serve.sh`）、A/B 评测脚本及数值校验工具（`verify/`） |
| [`c/`](c/) | 上游 Colibri C/CUDA 引擎与 [`openai_server.py`](c/openai_server.py) OpenAI 兼容 HTTP SSE 网关 |
| [`tools/download_modelscope_0731.py`](tools/download_modelscope_0731.py) | 支持断点续传与 SHA-256 校验的 `Flash-0731` ModelScope 权重下载脚本 |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 端到端调用链、16 GB 显存预算与数据搬运架构说明 |
| [`docs/experiments/`](docs/experiments/) | RTX 5060 Ti（`sm_120`）上的全套实测优化记录与消融实验数据 |

## 许可证与致谢

NVMoE 代码采用 [Apache License 2.0](LICENSE) 开源许可证，模型权重遵循原检查点许可证。计时表背后的原始 JSONL 运行日志保存在仓库之外。

NVMoE 基于 [andyzpb/localMoE](https://github.com/andyzpb/localMoE) 与 [JustVugg/colibri](https://github.com/JustVugg/colibri) 演进，持续推进消费级 Blackwell（`sm_120`）硬件上的可用全量权重 MoE 推理。早期 12 GB RTX 4080 Laptop 上的 `sm_89` 测量记录保存在 [docs/archive](docs/archive/README.sm89-12gb-rtx4080.zh-CN.md)。
