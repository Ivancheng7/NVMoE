use super::*;

pub(crate) fn parse_optional_one_flag(
    name: &str,
    value: Option<&std::ffi::OsStr>,
) -> Result<bool, Box<dyn Error>> {
    match value {
        None => Ok(false),
        Some(value) if value == "1" => Ok(true),
        Some(_) => Err(format!("{name} must be exactly 1 when set").into()),
    }
}

pub(crate) fn optional_one_flag(name: &str) -> Result<bool, Box<dyn Error>> {
    let value = std::env::var_os(name);
    parse_optional_one_flag(name, value.as_deref())
}

pub(crate) fn validate_flash_parity_stop_mode() -> Result<(), Box<dyn Error>> {
    if std::env::var_os("COLIBRI_V4_FLASH_PARITY_STOP_AFTER_LAYER").is_none() {
        return Ok(());
    }
    let base = optional_one_flag("COLIBRI_V4_FLASH_BASE")?;
    let serve = optional_one_flag("COLIBRI_V4_FLASH_SERVE")?;
    if !base || serve {
        return Err(
            "COLIBRI_V4_FLASH_PARITY_STOP_AFTER_LAYER is only valid when Flash base mode is the selected execution"
                .into(),
        );
    }
    Ok(())
}

/// Fan-out GPU-phase window: how many lanes may be inside their upload +
/// kernel section at the same time. Unset or 0 means unlimited, which is the
/// shipped shape; 1-6 bounds the six lanes. Reads are never gated by this.
pub(crate) fn fanout_gpu_window() -> Result<usize, Box<dyn Error>> {
    match std::env::var("COLIBRI_V4_FLASH_FANOUT_GPU_WINDOW") {
        Ok(value) => {
            let window = value.parse::<usize>()?;
            if window > 6 {
                return Err("COLIBRI_V4_FLASH_FANOUT_GPU_WINDOW must be at most 6 when set".into());
            }
            Ok(window)
        }
        Err(std::env::VarError::NotPresent) => Ok(0),
        Err(error) => Err(error.into()),
    }
}

pub(crate) fn parse_default_true_zero_one_flag(
    name: &str,
    value: Option<&std::ffi::OsStr>,
) -> Result<bool, Box<dyn Error>> {
    match value {
        None => Ok(true),
        Some(value) if value == "1" => Ok(true),
        Some(value) if value == "0" => Ok(false),
        Some(_) => Err(format!("{name} must be exactly 0 or 1 when set").into()),
    }
}

/// Default unified maximum context length (prompt + decode - 1) for V4 CLI & Serve.
pub(crate) const DEFAULT_V4_MAX_CONTEXT: usize = 8_192;
/// Hard ceiling matching `v4_state::LayerStationaryRequestPlan::for_context`.
pub(crate) const MAX_V4_MAX_CONTEXT: usize = 1_048_576;
/// Default host RAM byte budget (in MiB) for `PrefixKvCache`.
pub(crate) const DEFAULT_V4_PREFIX_CACHE_MIB: usize = 512;
/// Default VRAM safety headroom (in MiB) reserved by `FlashVramBudget`.
pub(crate) const DEFAULT_V4_VRAM_HEADROOM_MIB: usize = 1_024;

pub(crate) fn parse_v4_max_context(value: Option<&std::ffi::OsStr>) -> usize {
    let Some(raw) = value else {
        return DEFAULT_V4_MAX_CONTEXT;
    };
    let text = raw.to_string_lossy();
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return DEFAULT_V4_MAX_CONTEXT;
    }
    match trimmed.parse::<usize>() {
        Ok(parsed) => parsed.clamp(v4_state::KV_WINDOW, MAX_V4_MAX_CONTEXT),
        Err(_) => {
            eprintln!(
                "warning: ignoring invalid COLIBRI_V4_MAX_CONTEXT={trimmed:?}, using default {DEFAULT_V4_MAX_CONTEXT}"
            );
            DEFAULT_V4_MAX_CONTEXT
        }
    }
}

/// Reads `COLIBRI_V4_MAX_CONTEXT`, defaulting to `8192` and clamping to
/// `[v4_state::KV_WINDOW (128), 1_048_576]`.
pub(crate) fn v4_max_context() -> usize {
    parse_v4_max_context(std::env::var_os("COLIBRI_V4_MAX_CONTEXT").as_deref())
}

pub(crate) fn parse_v4_prefix_cache_mib(value: Option<&std::ffi::OsStr>) -> usize {
    let Some(raw) = value else {
        return DEFAULT_V4_PREFIX_CACHE_MIB;
    };
    let text = raw.to_string_lossy();
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return DEFAULT_V4_PREFIX_CACHE_MIB;
    }
    match trimmed.parse::<usize>() {
        Ok(parsed) => parsed,
        Err(_) => {
            eprintln!(
                "warning: ignoring invalid COLIBRI_V4_PREFIX_CACHE_MIB={trimmed:?}, using default {DEFAULT_V4_PREFIX_CACHE_MIB}"
            );
            DEFAULT_V4_PREFIX_CACHE_MIB
        }
    }
}

/// Reads `COLIBRI_V4_PREFIX_CACHE_MIB`, defaulting to `512` (`0` disables caching).
pub(crate) fn v4_prefix_cache_mib() -> usize {
    parse_v4_prefix_cache_mib(std::env::var_os("COLIBRI_V4_PREFIX_CACHE_MIB").as_deref())
}

pub(crate) fn parse_v4_vram_headroom_mib(value: Option<&std::ffi::OsStr>) -> usize {
    let Some(raw) = value else {
        return DEFAULT_V4_VRAM_HEADROOM_MIB;
    };
    let text = raw.to_string_lossy();
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return DEFAULT_V4_VRAM_HEADROOM_MIB;
    }
    match trimmed.parse::<usize>() {
        Ok(parsed) => parsed,
        Err(_) => {
            eprintln!(
                "warning: ignoring invalid COLIBRI_V4_VRAM_HEADROOM_MIB={trimmed:?}, using default {DEFAULT_V4_VRAM_HEADROOM_MIB}"
            );
            DEFAULT_V4_VRAM_HEADROOM_MIB
        }
    }
}

/// Reads `COLIBRI_V4_VRAM_HEADROOM_MIB`, defaulting to `1024` (1 GiB safety margin
/// shared across Module A KV/scratch and Module B VRAM expert cache budgeting).
pub(crate) fn v4_vram_headroom_mib() -> usize {
    parse_v4_vram_headroom_mib(std::env::var_os("COLIBRI_V4_VRAM_HEADROOM_MIB").as_deref())
}

pub(crate) fn parse_v4_vram_expert_cache_slots(value: Option<&std::ffi::OsStr>) -> Option<usize> {
    let raw = value?;
    let text = raw.to_string_lossy();
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return None;
    }
    match trimmed.parse::<usize>() {
        Ok(slots) => Some(slots),
        Err(_) => {
            eprintln!(
                "warning: ignoring invalid COLIBRI_V4_VRAM_EXPERT_CACHE_SLOTS={trimmed:?}, using auto"
            );
            None
        }
    }
}

/// Reads `COLIBRI_V4_VRAM_EXPERT_CACHE_SLOTS`: `None` = auto-size from remaining
/// `FlashVramBudget`, `Some(0)` = disabled, `Some(n)` = cap at `n` slots.
pub(crate) fn v4_vram_expert_cache_slots() -> Option<usize> {
    parse_v4_vram_expert_cache_slots(
        std::env::var_os("COLIBRI_V4_VRAM_EXPERT_CACHE_SLOTS").as_deref(),
    )
}

/// Default per-layer deterministic prefetch cap for `L0..2` hash layers (all 6 routed experts).
pub(crate) const DEFAULT_V4_PREFETCH_CAP: usize = 6;

pub(crate) fn parse_v4_cross_layer_prefetch(value: Option<&std::ffi::OsStr>) -> bool {
    let Some(raw) = value else {
        return true;
    };
    let text = raw.to_string_lossy();
    let trimmed = text.trim();
    if trimmed.is_empty()
        || trimmed == "1"
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("on")
        || trimmed.eq_ignore_ascii_case("hash_only")
        || trimmed.eq_ignore_ascii_case("hash-only")
        || trimmed.eq_ignore_ascii_case("hash")
    {
        true
    } else if trimmed == "0"
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off")
    {
        false
    } else {
        eprintln!(
            "warning: ignoring invalid COLIBRI_V4_CROSS_LAYER_PREFETCH={trimmed:?}, using default hash_only"
        );
        true
    }
}

/// Reads `COLIBRI_V4_CROSS_LAYER_PREFETCH`, defaulting to enabled (`L0..2` deterministic `tid2eid`).
/// Supports `1`/`true`/`on`/`hash_only` (enabled) and `0`/`false`/`off` (disabled).
pub(crate) fn v4_cross_layer_prefetch() -> bool {
    parse_v4_cross_layer_prefetch(
        std::env::var_os("COLIBRI_V4_CROSS_LAYER_PREFETCH").as_deref(),
    )
}

pub(crate) fn parse_v4_prefetch_cap(value: Option<&std::ffi::OsStr>) -> usize {
    let Some(raw) = value else {
        return DEFAULT_V4_PREFETCH_CAP;
    };
    let text = raw.to_string_lossy();
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return DEFAULT_V4_PREFETCH_CAP;
    }
    match trimmed.parse::<usize>() {
        Ok(parsed) => parsed.min(6),
        Err(_) => {
            eprintln!(
                "warning: ignoring invalid COLIBRI_V4_PREFETCH_CAP={trimmed:?}, using default {DEFAULT_V4_PREFETCH_CAP}"
            );
            DEFAULT_V4_PREFETCH_CAP
        }
    }
}

/// Reads `COLIBRI_V4_PREFETCH_CAP`, defaulting to `6` (clamped to `0..=6`, applies to `L0..2`).
pub(crate) fn v4_prefetch_cap() -> usize {
    parse_v4_prefetch_cap(std::env::var_os("COLIBRI_V4_PREFETCH_CAP").as_deref())
}

/// Effective deterministic prefetch expert count cap for `target_layer`:
/// - `L0..2` (hash layers, 100% exact `tid2eid`): `cap.min(6)` (`0` disables prefetch);
/// - `L3..42` (learned layers): `0`.
pub(crate) fn prefetch_target_limit_for_layer(target_layer: usize, cap: usize) -> usize {
    if target_layer < 3 { cap.min(6) } else { 0 }
}

/// Enables per-lane CUDA event `elapsed_ms()` queries in the Flash B1 fast path
/// only when profiling or serve phase logging is explicitly requested.
pub(crate) fn flash_event_timing_enabled() -> bool {
    bench_telemetry_enabled() || std::env::var_os("COLIBRI_V4_FLASH_SERVE_PHASE_JSONL").is_some()
}
