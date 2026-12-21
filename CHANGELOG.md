# Changelog

All notable changes to NVMoE are documented in this file.

## [0.1.0] - 2026-12-21

### Added
- **Unified `FlashVramBudget` & Zero-Copy VRAM L1 Expert Cache**: Packs 43-layer fixed weights (6.40 GiB), resident BF16 Final Head (1.01 GiB), compressed GPU KV, and safety headroom, allocating remaining VRAM on a single 16 GB RTX 5060 Ti (`sm_120`) to `2Q/LFRU + TinyLFU` L1 expert slots (`94.6%–98.8%` CLI hit rate, `77.3%–77.5%` 3-turn SSE hit rate).
- **Streaming `DeepSeek-V4-Flash-0731` FP4 (156 GiB) on 16 GB GPU**: 100% bit-exact inference with 0 OOM (`15.1 GiB` peak), 0-stack FP4 kernels (`7.7×–8.5×` faster), and 3-turn SSE speedup `2.13×` (`-78.8%` disk I/O, `-72.2%` Turn 3 TTFT).
- **Long Context Support**: Raised legacy 128-token ceiling to `COLIBRI_V4_MAX_CONTEXT=8192` (`32768+` capable) with compressed GPU KV (`5.38 MiB + 6.72 KiB/tok`).
- **`sm_120` Startup Preflight & Pure-CPU Guardrails**: Added `arch_preflight.rs`, zero-GPU integration tests under `--no-default-features`, and `tools/verify/identity.py` provenance locking.

### Changed
- **Honest Ablation of Predictor B**: Excised negative-ROI `L3..42` speculative predictor after three-arm RTX 5060 Ti ablation, keeping deterministic `L0..2` `tid2eid` prefetch (`mode=hash_only`, 0 B VRAM pollution).
- **Concurrency, Memory & Streaming Hardening**: Event-chained `release_hit` + RAII lease guards, `catch_unwind` in prefetch workers, O(1) sliding-window `IncrementalTokenDecoder`, and configurable `COLIBRI_FIRST_TOKEN_TIMEOUT_S`.
