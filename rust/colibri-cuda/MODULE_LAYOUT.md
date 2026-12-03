# Rust 侧模块划分说明

`rust/colibri-cuda/src/` 采用“轻量入口 + 独立职责模块 + 内联设备核模块”的组织方式，已移除早期 `qd4*`、`v4_loopback`、`v4_federated`、`v4_certified`、`loopback_wire`、`v4_tilelang_ref` 等历史实验模块。

## 命名规约

顶层函数前缀区分两类职责：

- **`run_*` = 可独立运行的入口程序**：自己读取配置、执行任务并打印或写出结果文件（如 `run_real_v4_flash_base`、`run_real_v4_flash_serve`）。
- **`step_*` = 模型前向执行中的计算步骤**：由层循环或生成主路径调用，不直接解析命令行/环境参数（如 `step_real_layer_rows`）。

## 核心模块地图

| 文件 | 职责说明 |
| --- | --- |
| `main.rs` | 二进制入口：挂载子模块、内联设备 PTX 模块，并分发 `FLASH_SERVE`、`FLASH_BASE` 与默认自检 |
| `kernels_module.rs` | `#[cuda_module] mod kernels` 设备端 CUDA 核函数实现（含 0-stack FP4 核与 GPU Top-K 索引核，由 `main.rs` 通过 `include!` 引入） |
| `arch_preflight.rs` | 纯 CPU 的 CUDA Compute Capability 启动预检（默认要求 `>= sm_120`，支持 `COLIBRI_ALLOW_UNVERIFIED_ARCH=1` 覆盖） |
| `generate.rs` | Flash-0731 CLI 贪婪生成、本地服务请求驱动主循环与 `PrefixKvCache` / `FlashRunResources` 管理 |
| `v4_serve.rs` / `v4_chat.rs` / `v4_tokenizer.rs` | 本地服务帧协议校验、对话模板拼装与分词器加载 |
| `b2_runtime.rs` / `b2_generate.rs` / `env_flags.rs` | `FlashVramBudget` 显存编排、`B2RawRuntime` / `DeviceModelKvCache` 资源管理与运行时环境变量解析 |
| `layer_rows.rs` / `layer_loading.rs` | 单层前向主干编排（注意力相位、路由、Shared MLP、6 路并发专家 fan-out）与层权重加载上传 |
| `layer_ops.rs` / `launch_wrappers.rs` | 层内算子封装（mHC、RMSNorm、RoPE、压缩器、稀疏注意力、路由、Shared Expert）与 CUDA 核启动封装 |
| `attention_device_chain.rs` / `device_attention.rs` | 设备侧注意力链执行、KV/压缩器边界提交（`commit_layer_attention_state`）与设备 scratch |
| `device_geometry.rs` / `device_weights.rs` | 设备侧张量布局、scratch 字节预算与 `LayerDeviceWeights` / `DeviceFp8Matrix` 封装 |
| `vram_expert_cache.rs` / `expert_prefetch.rs` | VRAM L1 路由专家缓存（`2Q/LFRU + TinyLFU`）与跨层路由前瞻预取（独立 `76.5 MiB` 锁页池与 I/O 并发门限） |
| `expert_slot.rs` / `v4_expert.rs` | 路由专家锁页读槽、异步 H2D 上传与 FP4 块缩放解码 |
| `fixed_host_cache.rs` / `fixed_layer_slot.rs` / `fixed_prefetch.rs` | 固定权重主机缓存、跨层设备槽位复用与后台预取线程 |
| `final_head.rs` | Final Head 执行与抓包校验（默认常驻 `1.01 GiB` GPU BF16 臂，支持 6 线程流式 CPU BF16 回退） |
| `v4_state.rs` / `v4_fp4.rs` / `v4_router.rs` / `v4_spec.rs` | `V4Spec` 模型几何契约、块设备 `ext4` 存储安全校验、E2M1 FP4 布局与精确路由/CPU oracle 归约 |
| `cublas_exact.rs` / `flash_arms.rs` | 指定版本 cuBLAS 12.8 动态加载（路径/版本/SHA-256 锁定）与算子后端配置 |
| `safetensors.rs` / `artifacts.rs` | Safetensors 分片按需范围读取（buffered / direct）与 SHA-256 校验工具 |
| `phase_profiles.rs` / `run_records.rs` | 逐层逐相位耗时统计与 JSONL 结果序列化 |
| `slice_checks.rs` / `expert_slices.rs` / `l0_bench.rs` | 算子切片自检、单专家切片自检与 Layer 0 独立微基准 |
| `tests.rs` / `tests_continued.rs` | crate 内 CUDA 与数值对齐单元测试套件 |
| `tests/v4_chat.rs` / `tests/cpu_guardrails.rs` | 无 GPU 独立纯 CPU 集成测试（对话模板、模型几何/存储安全、FP4 布局、cuBLAS 校验、服务协议与 `sm_120` 预检） |

## 结构约定

1. **设备模块通过 `include!("kernels_module.rs");` 粘回 `main.rs`**：`cuda-oxide` 的 `#[cuda_module]` 宏要求内联模块以可见化核函数签名，`kernels_module.rs` 作为纯内联片段维护，文件头部不加 `use super::*;`。
2. **`mod` 声明位于 `tilelang_sum4!` 宏定义之后**：保证文本作用域宏对所有子模块可见。

## 开发与验证硬约束

1. **构建与无 GPU 测试命令分离**：完整构建与实机运行必须通过 `./run-identified.sh` / `cargo oxide`（直接 `cargo build` 会因缺少 `cuda_oxide_artifact_anchor_*` 符号链接失败）；无 GPU 环境下跑纯 CPU 集成测试使用：
   ```bash
   cd rust
   RUSTC_WRAPPER="$PWD/rustc-human-wrapper.sh" cargo test --locked -p colibri-cuda --no-default-features --test v4_chat --test cpu_guardrails
   ```
   完整实机构建命令：
   ```bash
   cd rust
   ./run-identified.sh build --arch sm_120 -- --release -p colibri-cuda
   ```
2. **Wrapper 与删死代码红线**：`cargo check` / `cargo clippy` 必须携带绝对路径 `RUSTC_WRAPPER="$PWD/rustc-human-wrapper.sh"` 以绕过 pinned nightly（`nightly-2026-04-03`）诊断 ICE（`run-identified.sh` 已自动注入）。清理死代码时必须用 `--all-targets` 验证，防止误删测试引用的 CPU oracle 函数；**永不删除** `cuda_oxide_device_extern_*` 锚点符号。
3. **几何契约单一来源**：禁止把 `v4_state.rs` 中历史 Pro 几何常量当成相等判据；模型几何参数与配置校验统一走 `V4Spec`（`FLASH_0731`）与 `validate_config`。
4. **WSL2 性能评测必须同批换序 A/B**：WSL2 虚拟盘冷读速度会在宿主机 I/O 竞争下出现双档波动（~25%），任何性能结论必须使用同批换序 A/B 并防止并发进程污染（统一使用 `rust/colibri-cuda/tools/verify_delivery_arm.sh`）。
5. **离线官方 TileLang 数值对照版本锁定**：在 `sm_120`（Blackwell）上运行官方 TileLang FP4 对照时必须 pin TileLang `0.1.14`（`0.1.8` 在 Blackwell 上存在跨次运行非确定性）。
