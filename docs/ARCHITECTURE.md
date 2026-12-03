# NVMoE 架构与执行路径说明

本文档说明 `DeepSeek-V4-Flash-0731`（revision `9e165c30e2704aec5d9d593cce3eebd58bbef1cb`）在消费级单卡（RTX 5060 Ti 16 GB，Blackwell `sm_120`，WSL2 + CUDA 12.8+）上的真实推理链路、显存与磁盘所有权，以及代码目录职责。

## 1. 一条真实调用链

项目对外提供 CLI 与 OpenAI 兼容服务两个入口，共用同一套 43 层精确执行内核（`run_v4_b2_generate_arm`），并在启动期先过硬件与存储预检：

```text
启动预检（arch_preflight 检查 Compute Capability >= sm_120；v4_state 校验块设备 ext4 与 48 分片字节数；cublas_exact 校验 cuBLAS 12.8 SHA-256）
  -> FlashVramBudget 显存编排（固定权重常驻 + GPU BF16 Final Head + DeviceModelKvCache + VRAM L1 专家缓存）
  -> 跨层异步路由前瞻预取（L0..2 确定性 tid2eid 异步跨层预取 -> 76.5 MiB 独立主机锁页池）
  -> 43 层前向（mHC -> 设备侧 MLA/CSA/HCA 注意力链与 GPU Top-K 索引 -> 专家路由 -> Shared MLP + 6 路并发 Routed Experts：命中 VRAM L1 2Q/LFRU+TinyLFU 零拷贝直发，未命中走锁页直读 + 异步 H2D + 0-stack FP4 内核）
  -> DeviceModelKvCache 与 PrefixKvCache 更新/复用（Prefill 按唯一专家去重批处理）
  -> 默认 GPU BF16 常驻 Final Head（~5.6–6.2 ms/step，支持 COLIBRI_V4_FLASH_FINAL_HEAD_ARM=cpu 6 线程流式回退）
  -> CLI 结果输出（COLIBRI_V4_FLASH_BASE=1）或 OpenAI 兼容服务流式返回（COLIBRI_V4_FLASH_SERVE=1）
```

### 入口分工

| 入口 | 代码位置 | 职责 |
| --- | --- | --- |
| CLI 生成与基准 | `rust/colibri-cuda/src/generate.rs` (`run_real_v4_flash_base`) | 按给定 token 序列执行贪婪解码，输出生成结果、逐层摘要链与相位耗时 JSONL |
| 本地推理服务内核 | `rust/colibri-cuda/src/v4_serve.rs` + `generate.rs` (`run_real_v4_flash_serve`) | 常驻进程，通过 stdin/stdout 帧协议接收请求，跨请求复用固定权重、BF16 Final Head、VRAM L1 专家缓存与 Prefix KV，并支持 `CANCEL` 即时中断 |
| OpenAI 兼容 HTTP 网关 | `c/openai_server.py` (`--flash-base`) | 提供 `/v1/chat/completions`、`/v1/completions` 与 `/v1/models`，管理排队与 SSE 流式输出 |

---

## 2. 显存预算与数据搬运设计（16 GB 单卡）

1.6T 级 MoE 全量检查点（`156 GiB`）无法整包放进显存，瓶颈不在算力而在**每生成一个 token 需要搬运多少字节**。Stage 3 默认由 `FlashVramBudget` 统一划分 `15.93 GiB` 显存，实测峰值 `~14.8–15.1 GiB`（`0 OOM`）：

1. **统一 `FlashVramBudget`（安全余量 `COLIBRI_V4_VRAM_HEADROOM_MIB=1024`）**
   - 按「43 层固定权重 → GPU BF16 Final Head → 全模型压缩 GPU KV 与设备 Scratch → 预留 `1024 MiB` 安全余量 → 剩余显存全量分配给 VRAM L1 专家缓存」顺序编排。
2. **非路由路径全显存常驻（固定权重 `6.40 GiB` + BF16 Final Head `1.01 GiB`）**
   - 43 层非路由固定张量合计约 `6.40 GiB`（`COLIBRI_V4_FIXED_RESIDENT_GIB=10`），词表输出头 BF16 常驻占 `1.01 GiB`（`~5.6–6.2 ms/step`；设 `COLIBRI_V4_FLASH_FINAL_HEAD_ARM=cpu` 可回退 6 线程流式 CPU 归约，设 `COLIBRI_V4_FIXED_RESIDENT_GIB=0` 与 `COLIBRI_V4_VRAM_EXPERT_CACHE_SLOTS=0` 可回退 ~1.8 GiB 低显存模式）。
3. **长上下文压缩 GPU KV 与前缀复用（`DeviceModelKvCache` + `PrefixKvCache`）**
   - `COLIBRI_V4_MAX_CONTEXT` 默认 `8192`（按显存预算支持 `32768+`），严格保留模型 `KV_WINDOW = 128` 滑动窗语义。全模型 43 层压缩 GPU KV 仅占 `5.38 MiB + 6.72 KiB/tok`（8K 约 `59 MiB`，32K 约 `220 MiB`）。
   - 主机侧字节预算 LRU `PrefixKvCache`（`COLIBRI_V4_PREFIX_CACHE_MIB=512`）配合 Serve 多轮 GPU KV 零重传复用，消除多轮对话前缀重算。
4. **VRAM L1 级路由专家缓存（默认 `COLIBRI_V4_VRAM_EXPERT_CACHE_SLOTS=auto`）**
   - 16 GB 卡上自动分配 `440–476` 槽（单专家 `12.75 MiB`，合计 `~5.5–5.9 GiB`），采用 `2Q/LFRU + TinyLFU` 抵御 43 层扫描与 Prefill 冲刷；命中时零读盘、零 H2D、零 D2D，主线程直发 0-stack FP4 内核。
5. **跨层前瞻预取与 6 路并发专家 fan-out（`COLIBRI_V4_CROSS_LAYER_PREFETCH=1`）**
   - `L0..2` 用确定性 `tid2eid` 异步跨层预取至 `76.5 MiB` 独立主机锁页池（`0` VRAM 污染）；未命中专家由 6 路独立工作线程直接 `pread` 进 `PinnedHostBuffer` 锁页槽并异步 H2D，Prefill 阶段按每层唯一专家去重批量执行（4-row tiled FP4 `block32`）。

---

## 3. 数值可复现基线（Golden Values）

任何性能优化或重构都以不改变前向数值为前提。在 `sm_120` + CUDA 12.8 下，输入 `token_id = 0` 的贪婪解码固定产出：

- **第 1 步**：`argmax = 55222`，`hidden_bf16_digest = 5ed8bf88beae3cfe`，`layers = 43`，`fp4_accum = block32`，`final_head = gpu_bf16_resident`（默认；`COLIBRI_V4_FLASH_FINAL_HEAD_ARM=cpu` 时为 `canonical_cpu_streamed_bf16`）
- **连续 8 步 `hidden_bf16_digest` 链**：
  `5ed8bf88beae3cfe, 316e5495ca424b39, a521547b2586e458, 1963dfeaaf30264c, b970da7913a57a1c, 12c6b45cecf9d53b, e0f441542fa53991, 69ed859929ee9042`

校验工具位于 `rust/colibri-cuda/tools/verify/`：
- `verify_baseline.py`：校验首步 golden values，默认同时兼容 `gpu_bf16_resident` 与 `canonical_cpu_streamed_bf16`（可用 `--final-head` 锁定单一标签）；
- `outputs_match.py`：逐位比对多次运行的 8 个 hidden digest、43 层摘要链与 argmax；
- `attention_share.py`：汇总每 token 各相位耗时。

---

## 4. 目录导览

| 目录 | 说明 |
| --- | --- |
| `rust/colibri-cuda/` | DeepSeek-V4-Flash-0731 的 Rust + `cuda-oxide` 主引擎（已清理遗留 `qd4*`/`v4_loopback`/`v4_federated`/`v4_certified`/`v4_tilelang_ref` 实验路径，当前模块清单见 `rust/colibri-cuda/MODULE_LAYOUT.md`） |
| `rust/colibri-cuda/tools/` | 启动脚本（`run_flash_cli.sh`、`run_flash_serve.sh`）、同批 A/B 验收脚本（`verify_delivery_arm.sh`）、数值校验（`verify/`）与工具单测（`test_*.py`） |
| `c/` | 上游 Colibri C/CUDA 引擎与 `openai_server.py`（OpenAI 兼容 HTTP SSE 网关） |
| `tools/download_modelscope_0731.py` | ModelScope 官方版本权重断点续传与 SHA-256 校验下载器 |
| `docs/experiments/` | 从早期基线 `12.873 s/tok` 到当前 Stage 3（CLI 真实 Prompt `0.289–0.338 s/tok` / `2.96–3.46 tok/s`，Live SSE 多轮稳态 ITL `360–380 ms/tok` / `2.63–2.78 tok/s`）的完整实测与消融记录 |
| `web/` & `desktop/` | 本地聊天前端与桌面端外壳 |

---

## 5. 当前已知边界（后续演进入口）

1. **单槽位串行服务（`kv_slots = 1`）**：本地服务进程当前仅接受 `cache_slot == 0`，并发请求由 `c/openai_server.py` 排队串行处理，尚未支持多请求并发批处理（continuous batching）。
2. **仅支持纯贪婪解码（`temperature = 0.0`）**：`v4_serve` 强制校验 `temperature == 0.0` 且 `0.0 <= top_p <= 1.0`，非零温度采样尚未接入。
3. **暂不支持 Grammar 约束与 Tool Calling**：`grammar_bytes > 0` 会被服务内核显式拒绝（`DSPARK_AND_GRAMMAR_DEFERRED`），`DSpark` 投机解码臂已移除且不再支持。
4. **存储路径硬约束**：权重目录必须位于 WSL 原生块设备 `ext4` 上，运行时主动拒绝 `/mnt/c`、`/mnt/d` 等 DrvFS/9p 挂载、非块设备挂载、符号链接目录/分片以及字节数漂移。
5. **cuBLAS 12.8 精确 SHA-256 锁定**：精确矩阵乘路径通过 `cublas_exact.rs` 校验 `libcublas.so.12.8.5.5` 的绝对路径、版本号（`120805`）与 SHA-256 指纹，升级 CUDA 版本时需同步更新校验常量并复测数值基线。
6. **默认架构预检（`sm_120`）**：`arch_preflight.rs` 在启动期拒绝低于 `sm_120`（Blackwell）的 GPU，以防默认 `sm_120` PTX 在旧架构上触发不透明的驱动报错；在其他架构上实验需使用 `--arch sm_<XY>` 重新构建并显式设置 `COLIBRI_ALLOW_UNVERIFIED_ARCH=1`。
