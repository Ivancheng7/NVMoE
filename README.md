[English](README.md) | [简体中文](README.zh-CN.md)

# Want to Try Deploying a Full 1.6T MoE Model on Your Gaming Laptop?

Does Your Next LLM Infrastructure Really Need to Be an H100?

[![Rust Preflight](https://github.com/Ivancheng7/NVMoE/actions/workflows/rust-preflight.yml/badge.svg)](https://github.com/Ivancheng7/NVMoE/actions/workflows/rust-preflight.yml)
[![CI](https://github.com/Ivancheng7/NVMoE/actions/workflows/ci.yml/badge.svg)](https://github.com/Ivancheng7/NVMoE/actions/workflows/ci.yml)
[![Check](https://github.com/Ivancheng7/NVMoE/actions/workflows/check.yml/badge.svg)](https://github.com/Ivancheng7/NVMoE/actions/workflows/check.yml)
![CUDA 12.8+ | sm_120](https://img.shields.io/badge/CUDA-12.8%2B%20%7C%20sm__120-76B900?logo=nvidia)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

| Full checkpoint | Steady decode (`RTX 5060 Ti 16GB`, `sm_120`) | Long context & Live HTTP SSE Serve |
| --- | --- | --- |
| `DeepSeek-V4-Flash-0731` FP4 (`156 GiB`, 43L, 256→6 routed) | CLI **`0.289–0.338 s/tok` (`2.96–3.46 tok/s`)** on 32–512 tok prompts (`100%` bit-exact); cold 1-tok gate `12.873s → 0.808s/tok` (`pos 1..7`, `0.622–0.668 s/tok` warm tail) | Default **`8192`** ctx (`32768+` capable); live multi-turn SSE ITL **`360–380 ms/tok` (`2.63–2.78 tok/s`)**, Turn 3 TTFT **`67.70s → 18.84s` (`-72.2%`)**, exact prefix hit **`11.99 ms`**, routed disk I/O **`-78.8%`** |

![sm_120 steady per-token chain](docs/assets/readme/25-sm120-steady-chain.svg)

**NVMoE** (**NV**Me streaming + **NV**IDIA consumer silicon + **MoE**) is a Rust + `cuda-oxide` inference engine that runs the full-weight `deepseek-ai/DeepSeek-V4-Flash-0731` checkpoint (revision `9e165c30e2704aec5d9d593cce3eebd58bbef1cb`, `156 GiB`, 43 layers, 256→6 routed experts at `12.75 MiB` each) on a single 16 GB consumer GPU, exposing both a CLI and an OpenAI-compatible `/v1/chat/completions` HTTP SSE server.

Instead of multi-GPU H100 clusters or lossy re-quantization, NVMoE treats NVMe-to-VRAM movement as first-class inference work: weights stay on a WSL-native ext4 block device, `FlashVramBudget` partitions the 16 GB card (`15.93 GiB` VRAM, peak `14.8–15.1 GiB`, `0 OOM`) across 43-layer fixed weights (`6.40 GiB`), a resident BF16 Final Head (`1.01 GiB`), whole-model compressed GPU KV (`DeviceModelKvCache`), and an automatic **VRAM L1 routed-expert cache** (`440–476` slots, `~5.5–5.9 GiB`), backed by 6-stream routed fan-out and deterministic `L0..2` `tid2eid` cross-layer prefetch.

## Measured Results on RTX 5060 Ti 16 GB (`sm_120`)

All figures below were measured on one machine: **WSL2 + NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120`, `15.93 GiB` VRAM, `15 GiB` Host RAM) + CUDA 12.8**, with the pinned checkpoint on a WSL-native ext4 block device. Stage 3 OFF/ON pairs share the same release binary (SHA-256 `963e7a32...c1ec6`) and are **100% bit-exact** (`0 OOM`, peak VRAM `14.8–15.1 GiB / 16 GiB`).

### 1. Stage 3 Same-Binary CLI & Live HTTP SSE Benchmarks (`OFF → ON`)

| Workload | Stage 3 OFF | Stage 3 ON (Default) | Speedup / Notes |
| --- | ---: | ---: | --- |
| CLI `512-tok + 8-step` (`4×128`, CSA/4=128, HCA/128=4) | `0.653 s/tok` | **`0.289 s/tok` (`3.46 tok/s`)** | **`2.26×`**, VRAM L1 hit `98.8%`, attention steady `114.9 ms/tok` |
| CLI `260-tok + 8-step` (`2×128+4`) | `0.653 s/tok` | **`0.290 s/tok` (`3.45 tok/s`)** | **`2.25×`**, VRAM L1 hit `98.5%`, `263/263` tok × 43L `100%` bit-exact vs serial host reference |
| CLI `32-tok + 8-step` (Chinese) | `0.671 s/tok` | **`0.329 s/tok` (`3.04 tok/s`)** | **`2.04×`**, VRAM L1 hit `94.9%`, `routed 130.9 ms` |
| CLI `zh167 + 16-step` (Chinese `>128`) | — | **`0.338 s/tok` (`2.96 tok/s`)** | VRAM L1 hit `94.6%`, `routed 138.1 ms` |
| CLI `1-tok + 8-step` (extreme cold start) | `0.812 s/tok` (`pos 1..7: 0.981s`) | **`0.622–0.668 s/tok` (`1.50–1.61 tok/s`)** | `pos 1..7` `0.981 → 0.808 s/tok`, routed disk reads **`-51%`** |
| **Live HTTP SSE** 3-turn Chinese chat (`>128` & `>256` ctx) | ITL `664–681 ms/tok`<br>3-turn wall `180.76 s`<br>Routed I/O `388.14 GB` | ITL **`360–380 ms/tok` (`2.63–2.78 tok/s`)**<br>3-turn wall **`84.68 s` (`2.13×`)**<br>Routed I/O **`82.36 GB` (`-78.8%`)** | **`1.79×–1.85×`** ITL vs same-binary OFF (`~2.6×` vs Stage 1+2 `905–974 ms/tok`); Turn 2 (`179+24=203t`) TTFT **`43.59s → 16.92s` (`-61.2%`**, prefix `105/179`); Turn 3 (`287+24=311t`) TTFT **`67.70s → 18.84s` (`-72.2%`**, prefix `202/287`); exact prefix hit (`82/82`) TTFT **`11.99 ms`**; VRAM L1 hit `77.3%–77.5%`, 3/3 turns `100%` token-identical |

### 2. Full Optimization Chain (`A → Stage 3`)

| Stage | What landed | Measured latency / throughput | Verification & notes |
| --- | --- | --- | --- |
| `A` | Pinned non-resident baseline (`04bcf43`) | `12.873 s/tok` (8-step e2e `103.381 s`) | Initial `sm_120` 43-layer exact anchor (`1.47 GB` peak VRAM) |
| `B` | Host fixed cache + prompt chunk + device attention chain + pinned lane read + 6-thread final head (`dc22c8e`) | `12.873 → 3.183 s/tok` (e2e `33.88–36.82 s`) | Attention `18.6 → 13.5 ms/layer`, final head `440 → 102 ms/tok` |
| `C → D` | 43-layer fixed weights resident in VRAM (`b620ef7`) | `3.183 → 2.304 s/tok` (`1.378×` paired median) | 4-round interleaved A/B, `4/4` bit-exact (`+6.35 GB` VRAM) |
| `E` | 6-stream routed expert fan-out (`9799a0c`) | `2.39 → 1.98 s/tok` (1-tok); `1.581 s/tok` (32-tok) | Order-balanced A/B on CLI & Serve (`8.24 GB` peak VRAM) |
| `F` | Cross-request VRAM residency & scratch persistence (`9dc963a`) | Req 2+ TTFT `18.5–19.1s → 13.6–14.4s` | `344/344` resident layer hits across requests |
| **Stage 1+2 + Long Context** | Full GPU-resident decode + unique-expert batched prefill (4-row tiled FP4 `block32`) + BF16 Final Head (`1.01 GiB`, `~5.6–6.2 ms/step`) + `DeviceModelKvCache` + lift `128`-tok hard limit (`COLIBRI_V4_MAX_CONTEXT=8192`, `32768+` capable) + GPU `indexer_topk_v4_f32` (`74.9 µs/call` @ 32K) + LRU `PrefixKvCache` | Serve baseline `905–974 ms/tok`; 0-stack FP4 (`OFF`) `0.653–0.671 s/tok` | Eliminates `128`-tok context ceiling while preserving `KV_WINDOW = 128` sliding-window semantics; unified `FlashVramBudget` |
| **Stage 3 (Default, hardened in `6634a71` / `9999d6c`)** | **0-stack FP4 kernels** (`0 B stack, 0 STL/LDL`, `7.7×–8.5×` faster) + **VRAM L1 Routed Expert Cache** (`440–476` slots, `2Q/LFRU + TinyLFU`, event-chained release) + **deterministic `L0..2` `tid2eid` prefetch** (`mode=hash_only`, `100%` hit, `0` wasted reads after honestly excising negative-ROI `L3..42` Predictor B) + `PinnedHostBuffer` async H2D, O(1) UTF-8 `IncrementalTokenDecoder`, `sm_120` startup preflight & pure-CPU guardrails | CLI **`0.289–0.338 s/tok` (`2.96–3.46 tok/s`)**; Live SSE **`360–380 ms/tok` (`2.63–2.78 tok/s`)** | Same-binary A/B `1.79×–2.26×`, routed disk I/O `-51%` to `-78.8%`, `100%` bit-exact (`14.8–15.1 GiB` peak VRAM, `0 OOM`); `6634a71` excised `L3..42` Predictor B (`-4.67` to `-6.52 GB` wasted disk I/O) and hardened 8 P0 concurrency/memory paths |

![sm_120 16 GB VRAM budget and live serve gains](docs/assets/readme/26-sm120-residency-tradeoff.svg)

| Configuration (`RTX 5060 Ti 16 GB`, `15.93 GiB` VRAM) | Steady Decode | Peak VRAM | Notes |
| --- | ---: | ---: | --- |
| **Stage 3 Default** (`FlashVramBudget` + VRAM L1 `auto` + Prefetch) | **`0.289–0.338 s/tok`** (`2.96–3.46 tok/s` CLI) / **`360–380 ms/tok`** SSE | `14.8–15.1 GiB` | `6.40 GiB` fixed + `1.01 GiB` BF16 head + `59 MiB` 8K KV + `~5.5–5.9 GiB` VRAM L1 (`440–476` slots), `0 OOM` |
| Stage 3 OFF (`VRAM_EXPERT_CACHE_SLOTS=0`, `CROSS_LAYER_PREFETCH=0`) | `0.653–0.671 s/tok` (`1.49–1.53 tok/s`) | Excl. `~5.5–5.9 GiB` L1 cache | Keeps `6.40 GiB` fixed weights, `1.01 GiB` BF16 Final Head, 0-stack FP4, and long context |
| Residency off (`COLIBRI_V4_FIXED_RESIDENT_GIB=0`, `VRAM_EXPERT_CACHE_SLOTS=0`) | `3.183 s/tok` (historical `C`) | `1,825 MB` | Low-VRAM fallback (`~14 GB` free) |

> [!NOTE]
> Full run-level records and figure provenance live in [`sm120-steady-ab.csv`](docs/assets/readme/sm120-steady-ab.csv), [`sm120-figure-data.json`](docs/assets/readme/sm120-figure-data.json), and [`docs/experiments/`](docs/experiments/).

## Architecture Highlights

### 1. GPU-Resident Execution, 0-Stack FP4 Kernels & Batched Prefill
- **Resident non-routed pipeline**: All 43 layers of fixed weights (`6.40 GiB`), the BF16 Final Head (`1.01 GiB`, `~5.6–6.2 ms/step`), and whole-model compressed GPU KV (`DeviceModelKvCache`) remain resident in VRAM across tokens and HTTP requests.
- **0-stack FP4 dequantization**: Eliminated the `544 B/thread` local-memory stack frame in `decode_fp4_nibble`/`decode_e4m3fn` (`ptxas` verified `0 B stack, 0 STL/LDL`), speeding up FP4 kernels by **`7.7×–8.5×`** while remaining bit-identical (`block32`).
- **Unique-expert batched prefill**: Multi-token prefill groups tokens by unique routed expert per layer and executes 4-row tiled FP4 `block32` kernels, avoiding redundant expert loads.

### 2. Long Context (`8192` Default, `32768+` Capable) & Prefix KV Reuse
- **Context ceiling lifted beyond `128`**: `COLIBRI_V4_MAX_CONTEXT` (default `8192`, scalable to `32768+` within VRAM budget) removes the old `128`-token hard limit while preserving the model's `KV_WINDOW = 128` sliding-window semantics.
- **Compact compressed GPU KV**: Whole-model 43-layer KV costs only **`5.38 MiB + 6.72 KiB/tok`** (`32 MiB` @ 4K, `59 MiB` @ 8K, `220 MiB` @ 32K).
- **Parallel GPU top-k indexer**: `indexer_topk_v4_f32` runs on device in **`74.9 µs/call`** at 32K (`keys=8192, topk=512`).
- **Byte-budgeted LRU `PrefixKvCache` & Serve reuse**: Controlled by `COLIBRI_V4_PREFIX_CACHE_MIB` (default `512 MiB`), paired with zero-retransfer multi-turn GPU KV reuse in Serve—cutting Turn 3 (`>256` ctx) TTFT by **`-72.2%`** and exact prefix recovery (`82/82` tok) to **`11.99 ms`**.
- **Unified `FlashVramBudget`**: Allocates fixed weights → BF16 Final Head → KV & scratch → safety headroom (`COLIBRI_V4_VRAM_HEADROOM_MIB`, default `1024 MiB`) → remaining free VRAM for the L1 expert cache.

### 3. VRAM L1 Routed Expert Cache & Deterministic `L0..2` Prefetch (Honest Ablation Excision of `L3..42` Predictor B)
- **Zero-copy VRAM L1 expert cache (`COLIBRI_V4_VRAM_EXPERT_CACHE_SLOTS`)**: Automatically claims remaining free VRAM (`~440–476` slots × `12.75 MiB` ≈ `5.5–5.9 GiB` on a 16 GB card). Cache hits drive FP4 kernels directly in VRAM with **zero disk I/O, zero PCIe H2D, and zero D2D copy**. Multi-stream `release_hit` uses an explicit wait+record CUDA event chain and RAII lease guards to eliminate use-after-evict races.
- **Scan- & prefill-resistant admission**: Uses a `2Q/LFRU + TinyLFU` policy to resist 43-layer cyclic scans and prevent batched prefill bursts from decaying or evicting hot decode experts, persisting across HTTP requests (`77.3%–77.5%` hit rate in 3-turn SSE, `94.6%–98.8%` steady hit rate in CLI).
- **Honest real-GPU ablation → excised negative-ROI `L3..42` Predictor B (`6634a71`)**: Three-arm hardware ablation on RTX 5060 Ti (`sm_120`) showed that the speculative `L3..42` predictor (`CrossLayerRouterPredictor` + 3 prediction CUDA kernels) achieved only **`39.2%–47.4%`** pure hit rate (`53%–61%` misprediction), burning **`+4.67–6.52 GB`** of wasted physical disk reads while slowing cold-disk end-to-end latency by **`+0.93 s`** (and cold 180-tok steady median by **`+16.6 ms/tok`**, `295.3` vs `278.7 ms/tok`). We therefore deleted Predictor B and its 3 CUDA kernels outright, retaining only **100%-hit, 0-waste `L0..2` deterministic `tid2eid` prefetch** (`COLIBRI_V4_CROSS_LAYER_PREFETCH`, `mode = hash_only`, `wasted = 0`, `hit_rate = 1.0`, isolated `76.5 MiB` pinned host ring, `0 B` VRAM pollution, process-wide `IoConcurrencyGate` capping concurrent `pread` syscalls at 6, and honest `physical_read_bytes` telemetry). See [`docs/commit-6634a71-changes.html`](docs/commit-6634a71-changes.html) for full ablation plots and source diffs.
- **Low-contention async execution, O(1) UTF-8 streaming & instant `CANCEL`**: `PinnedHostBuffer` async H2D transfers overlap with compute, VRAM hits dispatch directly on the main thread (eliminating CUDA driver lock contention), `IncrementalTokenDecoder` streams multi-byte UTF-8/emoji in O(1) per step without replay bugs, and Serve `CANCEL` immediately aborts and drains in-flight prefetch work (with `catch_unwind` worker protection).

### 4. `sm_120` Startup Preflight, Pure-CPU Guardrails & Numerical Reproducibility

Every run passes fail-fast hardware/storage/provenance guards before execution, and every stage is gated on bit-identical 43-layer greedy reproduction:

- **Startup preflight (`arch_preflight.rs`, `v4_state.rs`, `cublas_exact.rs`)**:
  - Rejects GPUs below Compute Capability `sm_120` (Blackwell) at startup so default `sm_120` PTX never triggers opaque driver errors on older silicon; experimenting on older GPUs requires rebuilding with `--arch sm_<XY>` and setting `COLIBRI_ALLOW_UNVERIFIED_ARCH=1`.
  - Enforces WSL-native block-device `ext4` weights (rejecting `/mnt/c`, `/mnt/d`, DrvFS/9p, symlinks, and shard byte drift) and pins `libcublas.so.12.8.5.5` (`120805` + SHA-256).
- **Zero-GPU pure-CPU guardrails & anti-drift verification (`9999d6c`)**:
  - `tests/cpu_guardrails.rs` + `tests/v4_chat.rs` verify `V4Spec` geometry, storage safety, FP4 layout, cuBLAS SHA-256 locks, serve frame protocol, chat templates, and `sm_120` preflight with `--no-default-features` (no GPU required).
  - `tools/verify/identity.py` and `tools/test_harness_scripts.py` lock binary SHA-256, git provenance, and declared A/B arm deltas across `serve_arm.sh`, `verify_delivery_arm.sh`, `verify_baseline.py`, `outputs_match.py`, and CI (`rust-preflight.yml`).

```text
argmax                 55222
hidden_bf16_digest     5ed8bf88beae3cfe
layers                 43
fp4_accum              block32
final_head             gpu_bf16_resident (default) | canonical_cpu_streamed_bf16 (cpu arm)
```

8-step greedy `hidden_bf16_digest` chain verified by `verify_baseline.py` (accepts both `gpu_bf16_resident` and `canonical_cpu_streamed_bf16` by default; pass `--final-head <label>` to pin one arm) and `outputs_match.py`:

```text
5ed8bf88beae3cfe, 316e5495ca424b39, a521547b2586e458, 1963dfeaaf30264c,
b970da7913a57a1c, 12c6b45cecf9d53b, e0f441542fa53991, 69ed859929ee9042
```

- **Long-context exactness**: The `260-tok + 8-step` (`2×128+4`) path is verified `100%` bit-exact across all `263/263` tokens × `43` layers against the serial host reference chain; all 3 live SSE turns (`>256` ctx) match the OFF baseline token-for-token.
- **Note on `sm_120` vs. official TileLang FP4**: On consumer Blackwell (`sm_120`), upstream TileLang 0.1.8 FP4 kernels are non-deterministic across runs; pinning TileLang 0.1.14 stabilizes the official oracle and agrees on token `55222` (layers 0–7 bit-identical before diverging at layer 8 `route_weight_bits`). Earlier Ada `sm_89` `43/43` reference results are in the [archived README](docs/archive/README.sm89-12gb-rtx4080.md).
- **Speculative decoding (`DSpark`) removed (`2026-10-01`, commit `93423d8`)**: Setting `COLIBRI_V4_FLASH_DSPARK` explicitly hard-errors; see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#5-当前已知边界后续演进入口).

## Known Boundaries (Current Scope)

1. **Single-slot serial serving (`kv_slots = 1`)**: The local serve worker currently accepts `cache_slot == 0` only; concurrent HTTP requests are queued serially by `c/openai_server.py` (continuous batching is not yet implemented).
2. **Greedy decoding only (`temperature = 0.0`)**: `v4_serve` enforces `temperature == 0.0` (`0.0 <= top_p <= 1.0`); non-zero temperature sampling is not yet wired.
3. **No Grammar constraints or Tool Calling in Flash Serve**: Requests with `grammar_bytes > 0` are explicitly rejected (`DSPARK_AND_GRAMMAR_DEFERRED`), and `DSpark` speculative decoding has been removed.
4. **Storage, cuBLAS & Architecture locks**: Weights must live on a WSL-native `ext4` block device (rejecting `/mnt/c`, `/mnt/d`, DrvFS/9p, symlinks, and shard size drift); the exact GEMM path verifies `libcublas.so.12.8.5.5` (`120805` + SHA-256); startup preflight requires `>= sm_120` unless rebuilt with `--arch sm_<XY>` and `COLIBRI_ALLOW_UNVERIFIED_ARCH=1`.

## Quick Start

### Prerequisites
- **OS & Storage**: WSL2 / Linux with the model checkpoint stored on a **native ext4 block device** (paths under `/mnt/c` and `/mnt/d` are rejected at runtime).
- **GPU & Toolkit**: NVIDIA Blackwell `sm_120` GPU (16 GB VRAM recommended for full residency + VRAM L1 cache) with **CUDA Toolkit 12.8+**.

### 1. Prepare weights & build

Download the pinned `deepseek-ai/DeepSeek-V4-Flash-0731` (`9e165c30e2704aec5d9d593cce3eebd58bbef1cb`) checkpoint onto a native ext4 volume (via Hugging Face or `python3 tools/download_modelscope_0731.py`), then build the `sm_120` release binary:

```bash
git clone https://github.com/Ivancheng7/NVMoE.git
cd NVMoE/rust

export COLIBRI_DSV4_MODEL_DIR=/mnt/colibri-native/deepseek-v4-flash-0731-9e165c30e2704aec5d9d593cce3eebd58bbef1cb
export COLIBRI_CUBLAS_EXACT_LIB=/usr/local/cuda-12.8/targets/x86_64-linux/lib/libcublas.so.12.8.5.5
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}

cargo oxide doctor
./run-identified.sh build --arch sm_120 -- --release -p colibri-cuda
```

### 2. CLI generation, baseline check & pure-CPU guardrails

Run an 8-step greedy decode and verify the golden baseline directly (`verify_baseline.py` accepts both `gpu_bf16_resident` and `canonical_cpu_streamed_bf16` by default; pass `--final-head canonical_cpu_streamed_bf16` when pinning the CPU arm):

```bash
COLIBRI_V4_RESULT_JSONL="$PWD/flash-result.jsonl" ./colibri-cuda/tools/run_flash_cli.sh
python3 colibri-cuda/tools/verify/verify_baseline.py "$PWD/flash-result.jsonl"

# Optional: verify CPU-streamed Final Head arm explicitly
COLIBRI_V4_FLASH_FINAL_HEAD_ARM=cpu COLIBRI_V4_RESULT_JSONL="$PWD/flash-cpu-check.jsonl" ./colibri-cuda/tools/run_flash_cli.sh
python3 colibri-cuda/tools/verify/verify_baseline.py --final-head canonical_cpu_streamed_bf16 "$PWD/flash-cpu-check.jsonl"
```

Run zero-GPU pure-CPU guardrails and harness unit tests (no CUDA device needed):

```bash
RUSTC_WRAPPER="$PWD/rustc-human-wrapper.sh" cargo test --locked -p colibri-cuda --no-default-features --test v4_chat --test cpu_guardrails
python3 -m unittest discover -s colibri-cuda/tools -p 'test_*.py' -v
```

<details>
<summary>Runtime environment variables & tuning flags</summary>

| Variable | Default | Purpose |
| --- | --- | --- |
| `COLIBRI_V4_MAX_CONTEXT` | `8192` | Unified max context length (supports `32768+` within VRAM budget; preserves `KV_WINDOW = 128`) |
| `COLIBRI_V4_PREFIX_CACHE_MIB` | `512` | Host RAM byte budget (MiB) for LRU `PrefixKvCache` (`0` disables) |
| `COLIBRI_V4_VRAM_EXPERT_CACHE_SLOTS` | `auto` | VRAM L1 routed-expert slots (`auto` ≈ `440–476` slots on 16 GB; `0` disables; `<N>` caps slot count) |
| `COLIBRI_V4_CROSS_LAYER_PREFETCH` | `1` (`hash_only`) | Deterministic `L0..2` `tid2eid` prefetch into `76.5 MiB` pinned host pool (`1`/`true`/`on`/`hash_only` on, `0`/`false`/`off` off; `L3..42` Predictor B removed) |
| `COLIBRI_V4_PREFETCH_CAP` | `6` | Max deterministic prefetched experts per `L0..2` layer (`0..=6`) |
| `COLIBRI_V4_VRAM_HEADROOM_MIB` | `1024` | Safety headroom (MiB) reserved by `FlashVramBudget` (unified across fixed weights, Final Head, KV & L1 cache) |
| `COLIBRI_V4_FIXED_RESIDENT_GIB` | `10` | 43-layer fixed-weight VRAM residency budget (`0` disables residency for `~1.8 GB` VRAM peak) |
| `COLIBRI_V4_FLASH_FINAL_HEAD_ARM` | `gpu_bf16` | Final-head arm (`gpu_bf16` resident `1.01 GiB`, `~5.6–6.2 ms/step`; `cpu` streamed BF16) |
| `COLIBRI_ALLOW_UNVERIFIED_ARCH` | unset (`0`) | Set to `1` (after rebuilding with `--arch sm_<XY>`) to bypass the `>= sm_120` startup preflight check |
| `COLIBRI_FIRST_TOKEN_TIMEOUT_S` | `600` | First-token deadline (seconds) in `c/openai_server.py` before issuing `CANCEL` for long cold prefills |

Direct binary invocation example:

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

### 3. OpenAI-compatible HTTP server

Start the local `/v1/chat/completions` SSE endpoint (defaults to `COLIBRI_V4_MAX_CONTEXT=8192`, `MAX_TOKENS=1024`, with fixed weights, BF16 Final Head, VRAM L1 expert cache, and prefix KV cache persisting across requests):

```bash
COLIBRI_V4_MAX_CONTEXT=8192 MAX_TOKENS=1024 ./colibri-cuda/tools/run_flash_serve.sh
```

Query it from another terminal:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4-flash-0731",
    "messages": [{"role": "user", "content": "Hello! Introduce yourself in two sentences."}],
    "max_tokens": 128,
    "stream": true
  }'
```

## Repository Layout

| Path | Role |
| --- | --- |
| [`rust/colibri-cuda/`](rust/colibri-cuda/) | Primary Rust + `cuda-oxide` engine for `DeepSeek-V4-Flash-0731` on `sm_120` (`vram_expert_cache.rs`, `expert_prefetch.rs`, `arch_preflight.rs`, `tests/cpu_guardrails.rs`; module map in [`MODULE_LAYOUT.md`](rust/colibri-cuda/MODULE_LAYOUT.md)) |
| [`rust/colibri-cuda/tools/`](rust/colibri-cuda/tools/) | CLI & server launchers (`run_flash_cli.sh`, `run_flash_serve.sh`), A/B harnesses (`verify_delivery_arm.sh`), anti-drift provenance (`verify/identity.py`), golden checks (`verify/`), and unit tests (`test_harness_scripts.py`) |
| [`c/`](c/) | Upstream Colibri C/CUDA engine and [`openai_server.py`](c/openai_server.py) OpenAI-compatible HTTP SSE gateway |
| [`tools/download_modelscope_0731.py`](tools/download_modelscope_0731.py) | Resumable, SHA-256-verified downloader for the pinned `Flash-0731` checkpoint |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | End-to-end execution path, 16 GB VRAM budget, golden values, and known boundaries |
| [`docs/commit-6634a71-changes.html`](docs/commit-6634a71-changes.html) | Interactive architecture diff & RTX 5060 Ti three-arm ablation report documenting P0 hardening and `L3..42` Predictor B excision |
| [`docs/experiments/`](docs/experiments/) | Hardware-verified optimization logs and ablation records on RTX 5060 Ti (`sm_120`) |

## License & Inspiration

NVMoE code is licensed under the [Apache License 2.0](LICENSE); model weights are governed by the checkpoint license. Raw JSONL timing logs live outside the repository.

NVMoE builds upon [andyzpb/localMoE](https://github.com/andyzpb/localMoE) and [JustVugg/colibri](https://github.com/JustVugg/colibri), advancing full-weight MoE inference on consumer Blackwell (`sm_120`) hardware. Earlier `sm_89` measurements on a 12 GB RTX 4080 Laptop are preserved in [docs/archive](docs/archive/README.sm89-12gb-rtx4080.md).
