# NVMoE `v0.1.0` 发布准备清单与中英双语 Release Notes

> 本文档用于 `NVMoE` 首个里程碑版本 **`v0.1.0`** 的发版收口与一键推送/打 Tag 复核。所有数值均来自本仓 RTX 5060 Ti 16 GB（`sm_120`，CUDA 12.8）实测台账与纯 CPU 验证结果，无任何私密路径或密钥信息。

---

## 1. 发版前合规与验证门禁摘要

| 检查项 | 状态 | 证物说明 |
| --- | :---: | --- |
| 杂项清理与 `git status` | PASS | 已核实并删除根目录 0 字节空垃圾文件 `9999d6c0ba260bf5f79cd6603a6dac28a9e807ac` 与无关残留日志 `main.log`；`.gitignore` 放行 `docs/RELEASE_v0.1.0_READY.md` |
| 全仓隐私与密钥扫描 | PASS | 全仓扫描无用户本机绝对路径、API Key、Token 或私钥泄露（`c/` 下少量路径与测试凭据均为上游 `JustVugg/colibri` 历史代码或单测固定字符串 `secret`） |
| `AGENTS.md` 四句固定标语校验 | PASS | `README.md` 与 `README.zh-CN.md` 中 4 句标语逐字节保持未改 |
| README 断链与文档漂移修复 | PASS | 修复 `README.md` / `README.zh-CN.md` 中已失效的 `DSpark` 文档断链；移除过期 `L3..42` 预测器描述，同步 `6634a71`（Predictor B 切除 + P0 加固）与 `9999d6c`（`sm_120` 启动预检、纯 CPU 护栏测试、防漂移验证与已知边界） |
| README 图表与证据文件校验 | PASS | `generate_sm120_figures.py --check` PASS；3 个 JSON 证据文件解析 PASS；17 个 README SVG XML 解析 PASS |
| 纯 CPU 单元测试（Windows 实跑） | PASS（注明平台范围） | `c/tests/test_openai_server.py` + `test_anthropic_messages.py`：**81/81 PASS**；`rust/colibri-cuda/tools/test_harness_scripts.py` 平台无关护栏（`IdentityTest` / `OutputsMatchTest` / `VerifyBaselineTest`）：**17/17 PASS**（注：`DownloadModelscopeValidationTest` 的 `/mnt/*` ext4 挂载测试与 `resource` 模块测试为 Linux/WSL2 专用，已在 GitHub Actions `rust-preflight.yml` 的 `ubuntu-24.04` 跑全量；Windows 原生未安装 `cargo`，Rust 纯 CPU 护栏测试 `cargo test --locked -p colibri-cuda --no-default-features --test v4_chat --test cpu_guardrails` 在 Linux/WSL2 与 CI 中运行） |
| 未执行远端推送 | PASS | 仅保留本地干净提交，待人工审阅后使用第 4 节命令推送与打 Tag |

---

## 2. 与 `qwen4-sm120` 的项目定位区分

同一消费级显卡（**RTX 5060 Ti 16 GB，Blackwell `sm_120`**）上的两套互补系统工程项目，分别解决 LLM 推理中**“显存超售数据搬运”**与**“单卡极致算子效率”**两大核心命题：

| 对比维度 | **`NVMoE`（本仓库）** | **`qwen4-sm120`（姊妹项目）** |
| --- | --- | --- |
| **核心命题** | **10× 显存超售下的全量巨型 MoE 推理**（NVMe → Host → VRAM 数据搬运与缓存编排） | **零第三方库、从零手写 `sm_120a` Blackwell 原生 CUDA/PTX 内核引擎** |
| **目标模型与规模** | `DeepSeek-V4-Flash-0731` FP4 官方全量检查点（**`156 GiB`**，43 层，256 选 6 路由，单专家 `12.75 MiB`） | `Qwen4-35B-A3B` 40 层混合架构（30× GDN + 10× QSA + 256E MoE + `10.73 GiB` Layer-1 PLE/Engram，`.q4sm120` 权重 `12.65 GiB` 整包驻留 `12.38 GiB` Arena） |
| **实现语言与技术栈** | **Rust + `cuda-oxide`** 主引擎 + Python OpenAI 兼容 HTTP SSE 网关（精确 GEMM 锁定 `libcublas.so.12.8.5.5` SHA-256，FP4/Top-K 自研 0-stack 内核） | **纯 C++/CUDA/PTX**（核心库 `libqwen4_sm120` **仅链接 `libcudart`**，零 `cuBLAS`/`CUTLASS`/`FlashInfer`，全核 `0 B stack / 0 spill`） |
| **核心突破点** | `FlashVramBudget` 统一 16 GB 显存编排、`2Q/LFRU + TinyLFU` VRAM L1 路由专家缓存（`440–476` 槽）、`L0..2` 确定性 `tid2eid` 跨层预取（诚实消融切除负收益 `L3..42` Predictor B）、压缩 GPU KV + LRU `PrefixKvCache` 多轮零重传复用 | `OMMA.SF` NVFP4 TMA GEMM（`332.3 TF`）、`QMMA.SF` 2× FP8 分组 MoE Prefill（`8,054–9,084 tok/s`）、单 Launch GDN 8K Prefill（`0.824 ms`）、`Q8_DP4A` Decode（`147–166 tok/s` 非投机 / `256–276 tok/s` 无损 SAM）、`402 MiB` 主机峰值内存 |
| **RTX 5060 Ti 16 GB 实测定位** | 从 `12.873 s/tok` 推进至 **CLI `0.289–0.338 s/tok`（`2.96–3.46 tok/s`）**、**Live SSE `360–380 ms/tok`（`2.63–2.78 tok/s`）**，`100%` bit-exact，峰值显存 `14.8–15.1 GiB`（`0 OOM`） | 整包驻留型高吞吐推理，同文件 `UD-IQ2_XS` 与自研 `.q4sm120` 全链路超越 `ik_llama.cpp` / `ExLlamaV3` |
| **一句话对外定位** | **“把 156 GiB 全量 1.6T 级 MoE 塞进单张 16 GB 消费级显卡跑出可用实时流式服务”** | **“把消费级 Blackwell `sm_120a` Tensor Core 与 GDDR7 带宽榨干到接近硬件物理天花板”** |

---

## 3. 中英双语 GitHub Release Notes（可直接复制发布）

### 简体中文版（Release Title：`NVMoE v0.1.0 — 单张 16 GB RTX 5060 Ti (sm_120) 全量 156 GiB DeepSeek-V4-Flash-0731 实时流式推理里程碑`）

```markdown
## NVMoE v0.1.0

**NVMoE**（NVMe streaming + NVIDIA consumer silicon + MoE）首个开源里程碑版本发布：在**单张消费级 RTX 5060 Ti 16 GB（Blackwell `sm_120`，CUDA 12.8，WSL2）**上，以 **Rust + `cuda-oxide`** 全链路跑通官方全量 **`156 GiB` `DeepSeek-V4-Flash-0731` FP4**（revision `9e165c30e2704aec5d9d593cce3eebd58bbef1cb`，43 层，256 选 6 路由专家），实现 CLI 与 OpenAI 兼容 `/v1/chat/completions` HTTP SSE 服务，且全程 **`100%` bit-exact、`0 OOM`**（峰值显存 `14.8–15.1 GiB / 15.93 GiB`）。

### 核心实测成绩（RTX 5060 Ti 16 GB, `sm_120`）
- **完整优化链路（`A → 阶段 3`）**：单步解码从初始非驻留基线 `12.873 s/tok` 优化至 CLI 真实 Prompt（32–512 tok）**`0.289–0.338 s/tok`（`2.96–3.46 tok/s`）**，1-tok 极端冷启动压至 `0.808 s/tok`（`pos 1..7`，尾步 `0.622–0.668 s/tok`）。
- **Live 多轮中文 HTTP SSE 服务**：稳态 ITL **`360–380 ms/tok`（`2.63–2.78 tok/s`）**，3 轮总耗时 `180.76s → 84.68s`（**`2.13×`**），Turn 3 TTFT **`67.70s → 18.84s`（`-72.2%`）**，精确 Prefix 命中（`82/82` tok）TTFT 仅 **`11.99 ms`**，路由专家读盘直降 **`-78.8%`**（`388.14 GB → 82.36 GB`）。
- **长上下文支持**：解除旧 `128`-tok 硬限制，统一 `COLIBRI_V4_MAX_CONTEXT=8192`（支持 `32768+`），压缩 GPU KV 仅占 `5.38 MiB + 6.72 KiB/tok`（8K 仅 `59 MiB`），32K GPU `indexer_topk_v4_f32` 仅 `74.9 µs/call`；`260-tok + 8-step` 经验证 `263/263` tok × `43` 层 `100%` bit-exact。

### 关键工程亮点与 `v0.1.0` 收口加固
1. **统一 `FlashVramBudget` + 零拷贝 VRAM L1 专家缓存**：固定权重 `6.40 GiB` + BF16 Final Head `1.01 GiB` + 压缩 GPU KV + `1024 MiB` 安全余量，剩余显存自动划给 `440–476` 槽 `2Q/LFRU + TinyLFU` VRAM L1 缓存（CLI 命中 `94.6%–98.8%`，SSE 命中 `77.3%–77.5%`），配合 `0 B stack / 0 STL/LDL` FP4 内核（提速 `7.7×–8.5×`）。
2. **真卡消融诚实切除负收益 `L3..42` Predictor B（`6634a71`）**：RTX 5060 Ti 三臂真机消融证明 `L3..42` 投机预测器纯命中仅 `39.2%–47.4%`（误报 `53%–61%`），白烧 `+4.67~6.52 GB` 物理读盘并拖慢冷盘端到端 `+0.93 s`。本版本彻底切除 `CrossLayerRouterPredictor` 及其 3 个 CUDA 核，仅保留 **`100%` 命中、`0` 浪费读盘的 `L0..2` 确定性 `tid2eid` 预取**（`mode=hash_only`，`76.5 MiB` 独立主机锁页池，`0 B` VRAM 污染），并新增 `physical_read_bytes` 诚实记账。
3. **8 项 P0 并发/内存/流式缺陷修复与瘦身（`6634a71`）**：多流 `release_hit` 事件链与 RAII Lease 消除 Use-After-Evict 竞态；prefetch worker 增加 `catch_unwind` 防 `CANCEL` 死锁；O(1) 滑窗 `IncrementalTokenDecoder` 根治中文/4 字节 emoji 跨 token 流式复读；`COLIBRI_FIRST_TOKEN_TIMEOUT_S` 默认放宽至 `600s`；回收 `76.5 MiB` 死锁页内存并砍掉每 token `258` 次冗余 sync 与 10 个死核/预测核。
4. **`sm_120` 启动预检、纯 CPU 护栏测试与防漂移验证（`9999d6c`）**：新增 `arch_preflight.rs`（默认校验 Compute Capability `>= sm_120`，支持 `COLIBRI_ALLOW_UNVERIFIED_ARCH=1` 显式覆盖）、零 GPU 集成测试 `tests/cpu_guardrails.rs` + `tests/v4_chat.rs`（`--no-default-features`）与 `tools/verify/identity.py` 防漂移身份采集工具，并清理 9 个历史实验遗留模块。

### 当前已知边界
- **单槽位串行服务（`kv_slots = 1`）**：本地 serve 仅接受 `cache_slot == 0`，并发请求由 `c/openai_server.py` 排队串行处理。
- **纯贪婪解码（`temperature = 0.0`）**：暂未接入非零温度随机采样。
- **暂不支持 Grammar 约束、Tool Calling 与已移除的 `DSpark`**：`grammar_bytes > 0` 与 `COLIBRI_V4_FLASH_DSPARK` 均显式报错。
- **存储与工具链约束**：权重须置于 WSL 原生块设备 `ext4`（运行时拒绝 `/mnt/c`、`/mnt/d`、DrvFS/9p 与符号链接）；精确 GEMM 锁定 `libcublas.so.12.8.5.5` SHA-256；默认要求 `>= sm_120`。
```

---

### English Version (Release Title: `NVMoE v0.1.0 — Full-Weight 156 GiB DeepSeek-V4-Flash-0731 Streaming Inference on a Single 16 GB RTX 5060 Ti (sm_120)`)

```markdown
## NVMoE v0.1.0

First open-source milestone release of **NVMoE** (**NV**Me streaming + **NV**IDIA consumer silicon + **MoE**): a Rust + `cuda-oxide` inference engine running the full-weight **`156 GiB` `deepseek-ai/DeepSeek-V4-Flash-0731` FP4** checkpoint (revision `9e165c30e2704aec5d9d593cce3eebd58bbef1cb`, 43 layers, 256→6 routed experts at `12.75 MiB` each) on a **single 16 GB consumer RTX 5060 Ti (`sm_120`, CUDA 12.8, WSL2)** with both a CLI and an OpenAI-compatible `/v1/chat/completions` HTTP SSE server—**100% bit-exact** and **`0 OOM`** (`14.8–15.1 GiB / 15.93 GiB` peak VRAM).

### Headline Measured Results (RTX 5060 Ti 16 GB, `sm_120`)
- **Full optimization ladder (`A → Stage 3`)**: Improved steady decode from the initial `12.873 s/tok` non-resident anchor to **`0.289–0.338 s/tok` (`2.96–3.46 tok/s`)** on 32–512 tok CLI prompts, and `0.808 s/tok` (`pos 1..7`, warm tail `0.622–0.668 s/tok`) on extreme 1-tok cold start.
- **Live 3-turn Chinese HTTP SSE serving**: Steady ITL **`360–380 ms/tok` (`2.63–2.78 tok/s`)**, 3-turn wall time `180.76s → 84.68s` (**`2.13×`**), Turn 3 TTFT **`67.70s → 18.84s` (`-72.2%`)**, exact prefix hit (`82/82` tok) TTFT **`11.99 ms`**, and routed disk I/O **`-78.8%`** (`388.14 GB → 82.36 GB`).
- **Long context**: Lifted the legacy `128`-tok hard ceiling to `COLIBRI_V4_MAX_CONTEXT=8192` (`32768+` capable) while preserving `KV_WINDOW = 128`; whole-model compressed GPU KV takes only `5.38 MiB + 6.72 KiB/tok` (`59 MiB` @ 8K), GPU `indexer_topk_v4_f32` runs in `74.9 µs/call` at 32K, and `260-tok + 8-step` is verified `263/263` tok × `43` layers `100%` bit-exact.

### Key Engineering Highlights & `v0.1.0` Hardening
1. **Unified `FlashVramBudget` + Zero-Copy VRAM L1 Expert Cache**: Packs 43-layer fixed weights (`6.40 GiB`), resident BF16 Final Head (`1.01 GiB`), compressed GPU KV, and `1024 MiB` safety headroom, allocating remaining VRAM to `440–476` `2Q/LFRU + TinyLFU` L1 expert slots (`94.6%–98.8%` CLI hit rate, `77.3%–77.5%` 3-turn SSE hit rate) driving `0 B stack / 0 STL/LDL` FP4 kernels (`7.7×–8.5×` faster).
2. **Honest Real-GPU Ablation Excision of Negative-ROI `L3..42` Predictor B (`6634a71`)**: Three-arm RTX 5060 Ti ablation revealed that speculative `L3..42` prediction (`CrossLayerRouterPredictor` + 3 CUDA kernels) achieved only `39.2%–47.4%` pure hit rate (`53%–61%` misprediction), wasting `+4.67–6.52 GB` of physical disk reads and slowing cold E2E by `+0.93 s`. We excised Predictor B completely, keeping only **100%-hit, 0-waste `L0..2` deterministic `tid2eid` prefetch** (`mode=hash_only`, `76.5 MiB` isolated pinned host pool, `0 B` VRAM pollution) with honest `physical_read_bytes` telemetry.
3. **8 P0 Concurrency/Memory/Streaming Fixes & Slop Removal (`6634a71`)**: Event-chained `release_hit` + RAII lease guards eliminating use-after-evict races; `catch_unwind` in prefetch workers preventing `CANCEL` deadlocks; O(1) sliding-window `IncrementalTokenDecoder` fixing multi-byte UTF-8/emoji replay bugs; configurable `COLIBRI_FIRST_TOKEN_TIMEOUT_S` (default `600s`); reclaimed `76.5 MiB` dead pinned RAM, eliminated `258` redundant syncs/tok, and removed 10 dead/prediction/test-only CUDA kernels.
4. **`sm_120` Startup Preflight, Zero-GPU Pure-CPU Guardrails & Anti-Drift Provenance (`9999d6c`)**: Added `arch_preflight.rs` (enforcing `>= sm_120` by default with `COLIBRI_ALLOW_UNVERIFIED_ARCH=1` override), zero-GPU integration tests (`tests/cpu_guardrails.rs` + `tests/v4_chat.rs` under `--no-default-features`), `tools/verify/identity.py` provenance locking, and removed 9 legacy experimental modules.

### Known Boundaries
- **Single-slot serial serving (`kv_slots = 1`)**: Local serve worker accepts `cache_slot == 0` only; concurrent HTTP requests are serialized by `c/openai_server.py`.
- **Greedy decoding only (`temperature = 0.0`)**: Non-zero temperature sampling is not yet wired.
- **No Grammar constraints, Tool Calling, or removed `DSpark`**: `grammar_bytes > 0` and `COLIBRI_V4_FLASH_DSPARK` hard-error explicitly.
- **Storage & Toolchain locks**: Weights must reside on a WSL-native `ext4` block device (`/mnt/c`, `/mnt/d`, DrvFS/9p, and symlinks are rejected); exact GEMM pins `libcublas.so.12.8.5.5` SHA-256; default preflight requires `>= sm_120`.
```

---

## 4. 一键推送与打 Tag / 发 Release 命令（人工审阅后执行）

> 以下命令**未自动执行**，请在确认本地 `git log -n 3` 与 `git status` 无误后按需执行。

### PowerShell 5.1（Windows 本地仓库根目录）

```powershell
# 1. 复核分支与提交状态（确认 working tree clean 且无敏感文件）
git status
git log -n 4 --oneline

# 2. 推送 main 分支到 GitHub 公共远端（origin）
git push origin main

# 3. 创建带附注的 v0.1.0 Tag 并推送
git tag -a v0.1.0 -m "NVMoE v0.1.0: 156 GiB DeepSeek-V4-Flash-0731 on single 16 GB RTX 5060 Ti (sm_120)"
git push origin v0.1.0

# 4. （可选）使用 GitHub CLI 创建正式 Release（可将第 3 节正文另存为 release_notes.md）
# gh release create v0.1.0 --title "NVMoE v0.1.0" --notes-file release_notes.md
```

### Bash（Linux / WSL2 同仓库）

```bash
git status && git log -n 4 --oneline
git push origin main
git tag -a v0.1.0 -m "NVMoE v0.1.0: 156 GiB DeepSeek-V4-Flash-0731 on single 16 GB RTX 5060 Ti (sm_120)"
git push origin v0.1.0
```
