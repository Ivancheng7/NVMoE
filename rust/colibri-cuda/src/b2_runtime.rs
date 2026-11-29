use super::*;

/// Device VRAM headroom reserved when clamping fixed-weight residency budgets.
pub(crate) const V4_DEVICE_CAPACITY_HEADROOM_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Incremental compressed-KV VRAM cost per context token on Flash-0731:
/// 21 CSA/4 layers * (512 + 128) * 2 B / 4 (= 6720 B/tok) +
/// 20 HCA/128 layers * 512 * 2 B / 128 (= 160 B/tok) = 6880 B/tok.
#[cfg(test)]
pub(crate) const FLASH_KV_BYTES_PER_TOKEN: usize = 6_880;

/// Conservative upper bound for Flash-0731's 43-layer fixed-weight residency
/// pool plus cached learned-router `gate_f32` tables (~6.65 GiB measured).
pub(crate) const FLASH_FIXED_RESIDENT_ESTIMATE_BYTES: usize = 7 * 1024 * 1024 * 1024;

/// Conservative estimate for non-KV, non-attention runtime GPU scratch
/// (single-row FFN scratch + 128-row batched prefill FFN scratch + 6 routed
/// fan-out execution slots).
pub(crate) const FLASH_RUNTIME_SCRATCH_ESTIMATE_BYTES: usize = 256 * 1024 * 1024;

/// Unified priority-ordered VRAM budget shared by Module A (long-context KV +
/// attention scratch) and Module B (VRAM routed-expert cache).
///
/// Priority order:
/// 1. `fixed_resident_bytes` (43-layer fixed weights)
/// 2. `final_head_bytes` (resident BF16 / exact final head)
/// 3. `kv_cache_bytes + attention_scratch_bytes + runtime_scratch_bytes`
/// 4. `safety_headroom_bytes` (`COLIBRI_V4_VRAM_HEADROOM_MIB`, default 1024 MiB)
/// 5. Remaining VRAM -> `available_for_vram_expert_cache_bytes` (Module B)
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct FlashVramBudget {
    pub(crate) available_vram_bytes: usize,
    pub(crate) fixed_resident_bytes: usize,
    pub(crate) final_head_bytes: usize,
    pub(crate) kv_cache_bytes: usize,
    pub(crate) attention_scratch_bytes: usize,
    pub(crate) runtime_scratch_bytes: usize,
    pub(crate) safety_headroom_bytes: usize,
    pub(crate) requested_max_context: usize,
    pub(crate) effective_max_context: usize,
    pub(crate) available_for_vram_expert_cache_bytes: usize,
    pub(crate) configured_expert_cache_slots: Option<usize>,
}

impl FlashVramBudget {
    /// Incremental KV bytes per context token for `spec` (`6880` for Flash-0731).
    pub(crate) fn kv_bytes_per_token(spec: &'static v4_spec::V4Spec) -> usize {
        let mut total = 0_usize;
        for layer in 0..spec.layers {
            match spec.compression_ratio(layer) {
                Ok(4) => {
                    total = total.saturating_add(
                        (v4_state::Q_HEAD_DIM + 128) * std::mem::size_of::<u16>() / 4,
                    );
                }
                Ok(128) => {
                    total = total
                        .saturating_add(v4_state::Q_HEAD_DIM * std::mem::size_of::<u16>() / 128);
                }
                _ => {}
            }
        }
        total
    }

    /// Combined `(kv_cache_bytes, attention_scratch_bytes)` for `max_context`.
    pub(crate) fn kv_and_scratch_bytes(
        spec: &'static v4_spec::V4Spec,
        max_context: usize,
    ) -> Result<(usize, usize), Box<dyn Error>> {
        let ctx = max_context.clamp(v4_state::KV_WINDOW, MAX_V4_MAX_CONTEXT);
        let kv_bytes = DeviceModelKvCache::estimate_bytes(spec, ctx)?;
        let scratch_bytes =
            AttentionDeviceScratch::estimate_bytes(spec, ATTENTION_DEVICE_CHAIN_MAX_ROWS, ctx)?;
        Ok((kv_bytes, scratch_bytes))
    }

    /// Estimated VRAM footprint for the requested final-head execution arm.
    pub(crate) fn estimate_final_head_bytes(
        spec: &'static v4_spec::V4Spec,
        arm: FlashFinalHeadArm,
    ) -> usize {
        match arm {
            FlashFinalHeadArm::Cpu => 0,
            FlashFinalHeadArm::GpuBf16 => spec
                .vocab
                .saturating_mul(spec.hidden)
                .saturating_mul(std::mem::size_of::<u16>())
                .saturating_add(spec.vocab.saturating_mul(std::mem::size_of::<f32>()))
                .saturating_add(spec.hidden.saturating_mul(std::mem::size_of::<u16>())),
            FlashFinalHeadArm::GpuExact => spec
                .vocab
                .saturating_mul(spec.hidden)
                .saturating_mul(std::mem::size_of::<f32>()),
        }
    }

    /// Estimated fixed-weight residency claim for planning before warmup,
    /// respecting `COLIBRI_V4_FIXED_RESIDENT_GIB` (`0` disables residency).
    pub(crate) fn estimate_fixed_resident_bytes(
        spec: &'static v4_spec::V4Spec,
    ) -> Result<usize, Box<dyn Error>> {
        if !flash_b1_resident_enabled(spec, 1)? {
            return Ok(0);
        }
        let requested = match std::env::var_os("COLIBRI_V4_FIXED_RESIDENT_GIB") {
            None => 10 * 1024 * 1024 * 1024,
            Some(value) => {
                let text = value.to_string_lossy();
                let gib = text
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| "COLIBRI_V4_FIXED_RESIDENT_GIB must be a GiB value")?;
                if !gib.is_finite() || gib < 0.0 {
                    return Err(
                        "COLIBRI_V4_FIXED_RESIDENT_GIB must be finite and non-negative".into(),
                    );
                }
                (gib * 1024.0 * 1024.0 * 1024.0) as usize
            }
        };
        Ok(requested.min(FLASH_FIXED_RESIDENT_ESTIMATE_BYTES))
    }

    /// Plans the unified VRAM budget given `available_vram_bytes` and priority
    /// reservations. If `requested_max_context` exceeds the remaining KV+scratch
    /// capacity, `effective_max_context` is safely clamped downward (at least
    /// `KV_WINDOW = 128`) and a warning is emitted to stderr.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan(
        spec: &'static v4_spec::V4Spec,
        available_vram_bytes: usize,
        fixed_resident_bytes: usize,
        final_head_bytes: usize,
        runtime_scratch_bytes: usize,
        safety_headroom_bytes: usize,
        requested_max_context: usize,
        configured_expert_cache_slots: Option<usize>,
    ) -> Result<Self, Box<dyn Error>> {
        let requested_max_context =
            requested_max_context.clamp(v4_state::KV_WINDOW, MAX_V4_MAX_CONTEXT);
        let reserved_non_kv = fixed_resident_bytes
            .saturating_add(final_head_bytes)
            .saturating_add(runtime_scratch_bytes)
            .saturating_add(safety_headroom_bytes);
        let kv_and_scratch_cap = available_vram_bytes.saturating_sub(reserved_non_kv);

        let (req_kv, req_scratch) = Self::kv_and_scratch_bytes(spec, requested_max_context)?;
        let req_total = req_kv.saturating_add(req_scratch);

        let (effective_max_context, kv_cache_bytes, attention_scratch_bytes) = if req_total
            <= kv_and_scratch_cap
        {
            (requested_max_context, req_kv, req_scratch)
        } else {
            let (base_kv, base_scratch) = Self::kv_and_scratch_bytes(spec, v4_state::KV_WINDOW)?;
            let base_total = base_kv.saturating_add(base_scratch);
            if kv_and_scratch_cap <= base_total {
                eprintln!(
                    "VRAM_BUDGET_CLAMP requested_max_context={requested_max_context} effective_max_context={} kv_and_scratch_cap={kv_and_scratch_cap} base_required={base_total}",
                    v4_state::KV_WINDOW
                );
                (v4_state::KV_WINDOW, base_kv, base_scratch)
            } else {
                let mut lo = v4_state::KV_WINDOW;
                let mut hi = requested_max_context;
                while lo < hi {
                    let mid = lo + (hi - lo).div_ceil(2);
                    let (kv_b, sc_b) = Self::kv_and_scratch_bytes(spec, mid)?;
                    if kv_b.saturating_add(sc_b) <= kv_and_scratch_cap {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                let clamped = (lo / 4 * 4).max(v4_state::KV_WINDOW);
                let (kv_b, sc_b) = Self::kv_and_scratch_bytes(spec, clamped)?;
                eprintln!(
                    "VRAM_BUDGET_CLAMP requested_max_context={requested_max_context} effective_max_context={clamped} kv_and_scratch_cap={kv_and_scratch_cap} kv_bytes={kv_b} scratch_bytes={sc_b} kv_bytes_per_token={}",
                    Self::kv_bytes_per_token(spec)
                );
                (clamped, kv_b, sc_b)
            }
        };

        let total_committed = reserved_non_kv
            .saturating_add(kv_cache_bytes)
            .saturating_add(attention_scratch_bytes);
        let available_for_vram_expert_cache_bytes =
            available_vram_bytes.saturating_sub(total_committed);

        Ok(Self {
            available_vram_bytes,
            fixed_resident_bytes,
            final_head_bytes,
            kv_cache_bytes,
            attention_scratch_bytes,
            runtime_scratch_bytes,
            safety_headroom_bytes,
            requested_max_context,
            effective_max_context,
            available_for_vram_expert_cache_bytes,
            configured_expert_cache_slots,
        })
    }

    /// Plans the budget directly from live `cuMemGetInfo_v2` and `env_flags`.
    pub(crate) fn plan_from_device(
        spec: &'static v4_spec::V4Spec,
        fixed_resident_bytes: usize,
        final_head_bytes: usize,
        runtime_scratch_bytes: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let available_vram_bytes = device_available_bytes()?;
        let safety_headroom_bytes = v4_vram_headroom_mib().saturating_mul(1024 * 1024);
        let requested_max_context = v4_max_context();
        let configured_expert_cache_slots = v4_vram_expert_cache_slots();
        Self::plan(
            spec,
            available_vram_bytes,
            fixed_resident_bytes,
            final_head_bytes,
            runtime_scratch_bytes,
            safety_headroom_bytes,
            requested_max_context,
            configured_expert_cache_slots,
        )
    }

    /// Refreshes remaining VRAM available for Module B's routed-expert cache
    /// from live free VRAM after fixed weights, final head, KV cache, and
    /// attention scratches have been allocated.
    pub(crate) fn refresh_available_for_expert_cache(
        &self,
        live_free_vram_bytes: usize,
        unallocated_runtime_scratch_bytes: usize,
    ) -> Self {
        let mut refreshed = *self;
        refreshed.available_for_vram_expert_cache_bytes = live_free_vram_bytes
            .saturating_sub(unallocated_runtime_scratch_bytes)
            .saturating_sub(self.safety_headroom_bytes);
        refreshed
    }

    /// Computes how many VRAM routed-expert cache slots Module B may allocate
    /// given the byte footprint of one expert slot (`expert_slot_bytes`).
    pub(crate) fn vram_expert_cache_slots(&self, expert_slot_bytes: usize) -> usize {
        if expert_slot_bytes == 0 {
            return 0;
        }
        let budget_cap = self.available_for_vram_expert_cache_bytes / expert_slot_bytes;
        match self.configured_expert_cache_slots {
            None => budget_cap,
            Some(0) => 0,
            Some(configured) => configured.min(budget_cap),
        }
    }
}

pub(crate) fn parse_gib_budget(name: &str) -> Result<usize, Box<dyn Error>> {
    let value = match std::env::var(name) {
        Ok(value) => value.parse::<f64>()?,
        Err(std::env::VarError::NotPresent) => 0.0,
        Err(error) => return Err(error.into()),
    };
    if !value.is_finite() || value < 0.0 {
        return Err(format!("{name} must be a finite non-negative GiB value").into());
    }
    Ok((value * 1024.0 * 1024.0 * 1024.0) as usize)
}

pub(crate) fn preflight_cache_budget(
    requested: usize,
    available: usize,
    headroom: usize,
    name: &str,
) -> usize {
    let effective = requested.min(available.saturating_sub(headroom));
    if effective < requested {
        eprintln!(
            "CACHE_PREFLIGHT_FALLBACK {name} requested_bytes={requested} effective_bytes={effective} available_bytes={available} headroom_bytes={headroom}"
        );
    }
    effective
}

pub(crate) fn host_available_bytes() -> Result<usize, Box<dyn Error>> {
    let meminfo = std::fs::read_to_string("/proc/meminfo")?;
    let kib = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|value| value.split_whitespace().next())
        .ok_or("MemAvailable is missing from /proc/meminfo")?
        .parse::<usize>()?;
    kib.checked_mul(1024)
        .ok_or_else(|| "MemAvailable byte count overflow".into())
}

pub(crate) fn device_available_bytes() -> Result<usize, Box<dyn Error>> {
    let (mut free, mut total) = (0_usize, 0_usize);
    let result = unsafe { sys::cuMemGetInfo_v2(&mut free, &mut total) };
    if result != 0 {
        return Err(format!("cuMemGetInfo_v2 failed with {result:?}").into());
    }
    Ok(free)
}

pub(crate) struct B2RawRuntime {
    pub(crate) raw: RawLoadedLayerRuntime,
    pub(crate) fixed_source_bytes: usize,
    pub(crate) fixed_h2d_bytes: usize,
    pub(crate) fixed: FixedLoadTelemetry,
}

pub(crate) fn flash_b1_prefetch_enabled(
    spec: &'static v4_spec::V4Spec,
    requests: usize,
) -> Result<bool, Box<dyn Error>> {
    // Confined to single-request Flash-0731 (base and serve).
    if spec != &v4_spec::FLASH_0731 || requests != 1 {
        return Ok(false);
    }
    let base =
        std::env::var_os("COLIBRI_V4_FLASH_BASE").as_deref() == Some(std::ffi::OsStr::new("1"));
    let serve =
        std::env::var_os("COLIBRI_V4_FLASH_SERVE").as_deref() == Some(std::ffi::OsStr::new("1"));
    if !base && !serve {
        return Ok(false);
    }
    // On by default since the serve gate was widened: the worker is what keeps
    // the per-layer fixed load and the parallel routed read off the critical
    // path, and serve used to lose it because the gate only knew the base
    // runner (`c/openai_server.py` never sets COLIBRI_V4_FLASH_PREFETCH).
    // `=0` puts the serial loader back so runs recorded against it stay
    // reproducible.
    match std::env::var_os("COLIBRI_V4_FLASH_PREFETCH").as_deref() {
        None => Ok(true),
        Some(value) if value == "1" => Ok(true),
        Some(value) if value == "0" => Ok(false),
        Some(_) => Err("COLIBRI_V4_FLASH_PREFETCH must be 1 or 0 when set".into()),
    }
}

pub(crate) fn flash_b1_prompt_chunk_enabled(
    spec: &'static v4_spec::V4Spec,
    requests: usize,
) -> Result<bool, Box<dyn Error>> {
    // Confined to single-request Flash-0731 (base and serve).
    if spec != &v4_spec::FLASH_0731 || requests != 1 {
        return Ok(false);
    }
    let base =
        std::env::var_os("COLIBRI_V4_FLASH_BASE").as_deref() == Some(std::ffi::OsStr::new("1"));
    let serve =
        std::env::var_os("COLIBRI_V4_FLASH_SERVE").as_deref() == Some(std::ffi::OsStr::new("1"));
    if !base && !serve {
        return Ok(false);
    }
    // On by default since the merged-tree verification: same digests as the
    // per-position sweep, fewer fixed-weight sweeps for the prompt. `=0` puts
    // the pre-chunk loop back so runs recorded against it stay reproducible.
    match std::env::var_os("COLIBRI_V4_FLASH_PROMPT_CHUNK").as_deref() {
        None => Ok(true),
        Some(value) if value == "1" => Ok(true),
        Some(value) if value == "0" => Ok(false),
        Some(_) => Err("COLIBRI_V4_FLASH_PROMPT_CHUNK must be 1 or 0 when set".into()),
    }
}

pub(crate) fn flash_b1_fixed_slot_enabled(
    spec: &'static v4_spec::V4Spec,
    requests: usize,
) -> Result<bool, Box<dyn Error>> {
    // Confined to the two delivery Flash surfaces, same as the prompt chunk and
    // the prefetch worker: the slot is only measured there.
    if spec != &v4_spec::FLASH_0731 || requests != 1 {
        return Ok(false);
    }
    let base =
        std::env::var_os("COLIBRI_V4_FLASH_BASE").as_deref() == Some(std::ffi::OsStr::new("1"));
    let serve =
        std::env::var_os("COLIBRI_V4_FLASH_SERVE").as_deref() == Some(std::ffi::OsStr::new("1"));
    if !base && !serve {
        return Ok(false);
    }
    // On by default: one device slot per layer type means the per-layer
    // `LayerDeviceWeights` is restaged instead of rebuilt, which took `fixed`
    // from 1.02 to 0.71 s/token for +216 MB of device memory with bit-identical
    // outputs. `=0` rebuilds every layer so runs recorded against the old shape
    // stay reproducible.
    match std::env::var_os("COLIBRI_V4_FLASH_FIXED_SLOT").as_deref() {
        None => Ok(true),
        Some(value) if value == "1" => Ok(true),
        Some(value) if value == "0" => Ok(false),
        Some(_) => Err("COLIBRI_V4_FLASH_FIXED_SLOT must be 1 or 0 when set".into()),
    }
}

pub(crate) fn flash_b1_compressor_arena_enabled(
    spec: &'static v4_spec::V4Spec,
    requests: usize,
) -> Result<bool, Box<dyn Error>> {
    // Confined to the two delivery Flash surfaces, same as the prompt chunk, the
    // prefetch worker and the fixed-layer slot.
    if spec != &v4_spec::FLASH_0731 || requests != 1 {
        return Ok(false);
    }
    let base =
        std::env::var_os("COLIBRI_V4_FLASH_BASE").as_deref() == Some(std::ffi::OsStr::new("1"));
    let serve =
        std::env::var_os("COLIBRI_V4_FLASH_SERVE").as_deref() == Some(std::ffi::OsStr::new("1"));
    if !base && !serve {
        return Ok(false);
    }
    // On by default: the compressor used to re-allocate every host expansion
    // (2x29 MB for Csa4) and every device buffer on each call, which the probe
    // instrumented at +15 ms per call in host expansion alone. The arena keeps
    // them and the static check proves reuse does not reallocate.
    // `=0` restores the per-call allocation so runs recorded against it stay
    // reproducible.
    match std::env::var_os("COLIBRI_V4_FLASH_COMPRESSOR_ARENA").as_deref() {
        None => Ok(true),
        Some(value) if value == "1" => Ok(true),
        Some(value) if value == "0" => Ok(false),
        Some(_) => Err("COLIBRI_V4_FLASH_COMPRESSOR_ARENA must be 1 or 0 when set".into()),
    }
}

/// Budget in bytes for holding the whole per-layer fixed tensor set resident in
/// device memory on the two delivery Flash surfaces.
///
/// On by default there: the fixed tensors never change during a request, so a
/// request that has read a layer once can serve every later token from VRAM
/// instead of re-uploading 6.71 GB/token over PCIe. Measured 2026-09-20 at
/// `3.183 -> 2.305 s/token` steady state for `+6.35 GB` of device memory, with
/// bit-identical outputs. `=0` puts the streaming path back so runs recorded
/// against it stay reproducible; any other whole number of GiB becomes the
/// budget. The result is clamped to what the card actually has free (minus
/// headroom) by [`flash_b1_resident_budget_bytes_with_existing`], so a small card keeps a
/// prefix resident instead of failing to allocate.
pub(crate) fn flash_b1_resident_enabled(
    spec: &'static v4_spec::V4Spec,
    requests: usize,
) -> Result<bool, Box<dyn Error>> {
    if spec != &v4_spec::FLASH_0731 || requests != 1 {
        return Ok(false);
    }
    let base =
        std::env::var_os("COLIBRI_V4_FLASH_BASE").as_deref() == Some(std::ffi::OsStr::new("1"));
    let serve =
        std::env::var_os("COLIBRI_V4_FLASH_SERVE").as_deref() == Some(std::ffi::OsStr::new("1"));
    if !base && !serve {
        return Ok(false);
    }
    // The whole fixed model is 6.71 GB; 8 GiB holds every layer with room to
    // spare, and the preflight below cuts it down on a card that is smaller.
    match std::env::var_os("COLIBRI_V4_FIXED_RESIDENT_GIB").as_deref() {
        None => Ok(true),
        Some(value) if value == "0" => Ok(false),
        Some(_) => Ok(true),
    }
}

pub(crate) fn clamp_resident_budget_with_existing(
    requested: usize,
    existing_resident_bytes: usize,
    available_device_bytes: usize,
) -> usize {
    let remaining_requested = requested.saturating_sub(existing_resident_bytes);
    if remaining_requested == 0 {
        return existing_resident_bytes;
    }
    let additional = preflight_cache_budget(
        remaining_requested,
        available_device_bytes,
        V4_DEVICE_CAPACITY_HEADROOM_BYTES,
        "fixed_resident",
    );
    existing_resident_bytes.saturating_add(additional)
}

/// Computes the total residency budget in bytes taking already-resident bytes
/// into account so repeated serve requests never exceed `COLIBRI_V4_FIXED_RESIDENT_GIB`
/// or repeatedly claim fresh VRAM headroom beyond the configured cap.
pub(crate) fn flash_b1_resident_budget_bytes_with_existing(
    spec: &'static v4_spec::V4Spec,
    requests: usize,
    existing_resident_bytes: usize,
) -> Result<usize, Box<dyn Error>> {
    if !flash_b1_resident_enabled(spec, requests)? {
        return Ok(existing_resident_bytes);
    }
    let requested = match std::env::var_os("COLIBRI_V4_FIXED_RESIDENT_GIB") {
        None => 10 * 1024 * 1024 * 1024,
        Some(value) => {
            let value = value.to_string_lossy();
            let gib = value
                .trim()
                .parse::<f64>()
                .map_err(|_| "COLIBRI_V4_FIXED_RESIDENT_GIB must be a GiB value")?;
            if !gib.is_finite() || gib < 0.0 {
                return Err("COLIBRI_V4_FIXED_RESIDENT_GIB must be finite and non-negative".into());
            }
            (gib * 1024.0 * 1024.0 * 1024.0) as usize
        }
    };
    Ok(clamp_resident_budget_with_existing(
        requested,
        existing_resident_bytes,
        device_available_bytes()?,
    ))
}

/// Pure diagnostic, off by default: print the inside of the `shared` window.
///
/// The phase wall around `shared` covers both the shared MLP and the routed
/// read it overlaps, so it cannot say which of the two bounds it. A run with
/// this set times the MLP's own return and each read worker's own window, and
/// prints one `SHAREDPROBE` line per layer. Numbers do not move; only stderr
/// grows.
pub(crate) fn flash_shared_probe_enabled() -> bool {
    std::env::var_os("COLIBRI_V4_FLASH_SHARED_PROBE").as_deref() == Some(std::ffi::OsStr::new("1"))
}

/// Pure diagnostic, off by default: print the inside of one Compressor call.
///
/// The phase table prices the compressor as one number per call and the bench
/// block as one sync wall per step, neither of which says which segment carries
/// the 10 ms / 19 ms tier. This splits the reusable-arena path into its nine
/// segments. Numbers do not move; only stderr grows.
pub(crate) fn flash_compressor_probe_enabled() -> bool {
    std::env::var_os("COLIBRI_V4_FLASH_COMPRESSOR_PROBE").as_deref()
        == Some(std::ffi::OsStr::new("1"))
}

pub(crate) fn flash_b1_prefetch_next_layer(
    current_layer: usize,
    layer_count: usize,
) -> Result<Option<usize>, Box<dyn Error>> {
    if layer_count == 0 || current_layer >= layer_count {
        return Err("Flash B1 fixed prefetch layer is outside the model".into());
    }
    Ok((current_layer + 1 < layer_count).then_some(current_layer + 1))
}

pub(crate) fn flash_b1_prefetch_worker_result<T>(
    expected_layer: usize,
    scheduled_layer: usize,
    result: Result<T, String>,
) -> Result<T, Box<dyn Error>> {
    if scheduled_layer != expected_layer {
        return Err("Flash B1 fixed prefetch lost layer order".into());
    }
    result.map_err(|error| format!("Flash B1 fixed prefetch worker failed: {error}").into())
}

pub(crate) fn b2_raw_runtime_ledger(
    fixed_source_bytes: usize,
    fixed_h2d_without_wo_a_bytes: usize,
    raw_wo_a_h2d_bytes: usize,
) -> Result<(usize, usize), Box<dyn Error>> {
    Ok((
        fixed_source_bytes,
        fixed_h2d_without_wo_a_bytes
            .checked_add(raw_wo_a_h2d_bytes)
            .ok_or("B2 raw fixed H2D byte count overflow")?,
    ))
}

pub(crate) fn load_b2_raw_runtime(
    model_dir: &std::path::Path,
    layer: usize,
    stream: &CudaStream,
) -> Result<B2RawRuntime, Box<dyn Error>> {
    load_b2_raw_runtime_for(&v4_spec::PRO, model_dir, layer, stream)
}

pub(crate) fn load_b2_raw_runtime_for(
    spec: &'static v4_spec::V4Spec,
    model_dir: &std::path::Path,
    layer: usize,
    stream: &CudaStream,
) -> Result<B2RawRuntime, Box<dyn Error>> {
    // Request-specific router metadata belongs to the request ledger, not the
    // immutable layer runtime. `load_layer_state_weights` accepts this empty
    // row set only to build the hash-router mode without reading a request row.
    let (mut host, telemetry) = load_layer_host_inner_for(spec, model_dir, layer, &[], true)?;
    let raw_wo_a = host
        .tail
        .wo_a_raw
        .take()
        .ok_or("B2 raw layer host omitted wo_a")?;
    load_b2_raw_runtime_from_host_ref_for(
        spec, model_dir, layer, &host, &raw_wo_a, telemetry, stream,
    )
}

/// Uploads a layer from a host payload the caller keeps.
///
/// The Flash B1 decode loop borrows the payload out of its retention cache here.
/// Because the caller owns it, releasing it is the caller's step, and a retained
/// payload outlives the layer instead of being rebuilt next token. Raw `wo_a`
/// travels beside the host, never inside it: `new_layer` rejects a host that
/// still carries it.
pub(crate) fn load_b2_raw_runtime_from_host_ref_for(
    spec: &'static v4_spec::V4Spec,
    model_dir: &std::path::Path,
    layer: usize,
    host: &DecodedLayerHost,
    raw_wo_a_host: &[u8],
    telemetry: FixedLoadTelemetry,
    stream: &CudaStream,
) -> Result<B2RawRuntime, Box<dyn Error>> {
    load_b2_raw_runtime_from_host_ref_with_weights(
        spec,
        model_dir,
        layer,
        host,
        raw_wo_a_host,
        telemetry,
        stream,
        None,
    )
}

/// Same as [`load_b2_raw_runtime_from_host_ref_for`], but the caller may hand in
/// an existing `LayerDeviceWeights` to restage into instead of building one.
///
/// This is the fixed-layer slot: the weights already carry the right buffers for
/// this layer type, so the ~20 `cuMemAlloc`/`cuMemFree` pairs per layer go away.
/// The byte ledger stays what it was — a restage copies the whole tensor set, and
/// `num_bytes()` measures exactly that. The restage itself runs in the caller
/// (`FixedLayerSlot::take_restaged`), which starts its own timer before handing
/// the slot in and overwrites `fixed_h2d_ns` with the whole span, so a restaged
/// layer's time-to-device covers the restage and not just the small wo_a upload.
/// The honest witness for this change is still the `fixed` wall in the phase
/// profile plus the output digests, not the byte account.
pub(crate) fn load_b2_raw_runtime_from_host_ref_with_weights(
    spec: &'static v4_spec::V4Spec,
    model_dir: &std::path::Path,
    layer: usize,
    host: &DecodedLayerHost,
    raw_wo_a_host: &[u8],
    telemetry: FixedLoadTelemetry,
    stream: &CudaStream,
    weights: Option<LayerDeviceWeights>,
) -> Result<B2RawRuntime, Box<dyn Error>> {
    if host.tail.wo_a_raw.is_some() {
        return Err("B2 raw layer host still owns its raw wo_a".into());
    }
    if raw_wo_a_host.is_empty() {
        return Err("B2 raw layer host omitted wo_a".into());
    }
    if !host.tail.wo_a_bf16.is_empty() {
        return Err("B2 raw layer host retained decoded wo_a".into());
    }
    let h2d_started = std::time::Instant::now();
    let runtime = match weights {
        Some(weights) => LoadedLayerRuntime {
            weights,
            // The slot restages the weights but not the expert shard handle,
            // which each layer pass opens for the routed read.
            expert_shard: std::sync::Arc::new(safetensors::ShardFile::open(
                model_dir.join(spec.shard_name(layer + 2)?),
            )?),
        },
        None => upload_layer_runtime_for(spec, model_dir, layer, host, stream)?,
    };
    let fixed_h2d_without_wo_a_bytes = runtime.weights.num_bytes();
    let wo_a_raw = DeviceBuffer::from_host(stream, raw_wo_a_host)?;
    stream.synchronize()?;
    let raw_h2d_bytes = wo_a_raw.num_bytes();
    let fixed_h2d_ns = u64::try_from(h2d_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let (fixed_source_bytes, fixed_h2d_bytes) = b2_raw_runtime_ledger(
        telemetry.fixed_source_bytes,
        fixed_h2d_without_wo_a_bytes,
        raw_h2d_bytes,
    )?;
    let resident_bytes = runtime
        .weights
        .num_bytes()
        .checked_add(wo_a_raw.num_bytes())
        .ok_or("B2 raw device resident byte overflow")?;
    Ok(B2RawRuntime {
        fixed_source_bytes,
        fixed_h2d_bytes,
        fixed: FixedLoadTelemetry {
            fixed_read_alloc_ns: telemetry.fixed_read_alloc_ns,
            fixed_decode_ns: telemetry.fixed_decode_ns,
            fixed_h2d_ns,
            fixed_h2d_bytes,
            fixed_source_bytes,
            cache_status: telemetry.cache_status,
            ..FixedLoadTelemetry::default()
        },
        raw: RawLoadedLayerRuntime {
            runtime,
            wo_a_raw,
            gate_f32: None,
            resident_bytes,
        },
    })
}

pub(crate) fn step_b2_layer<'module>(
    context: &std::sync::Arc<CudaContext>,
    module: &'module kernels::LoadedModule,
    stream: &std::sync::Arc<CudaStream>,
    flash_cublas: Option<&FlashCublasSession>,
    runtime: &LoadedLayerRuntime,
    lanes: &mut [ExpertSlot<'_>],
    hash_ids: &[i64],
    hidden: &[u16],
    token_id: i64,
    token_position: usize,
    persistent: &mut v4_state::V4SerialPersistentState,
    strict_scratch: Option<&mut StrictCompressorScratch>,
    routed_slot_scratch: Option<&mut RoutedSlotScratch<'module>>,
    attention_scratch: Option<&mut AttentionDeviceScratch>,
) -> Result<(Vec<u16>, B2LayerDigest, LayerStageTelemetry), Box<dyn Error>> {
    let layer = runtime.weights.layer;
    let spec = runtime.weights.spec;
    let mut result = None;
    persistent.transaction(layer, |state| {
        let run = step_real_layer_rows(
            context,
            module,
            stream,
            flash_cublas,
            runtime,
            (spec == &v4_spec::PRO).then_some(lanes),
            None,
            None,
            hash_ids,
            hidden,
            &[token_id],
            token_position,
            Some(state),
            None,
            None,
            false,
            None,
            false,
            None,
            strict_scratch,
            routed_slot_scratch,
            attention_scratch,
        )?;
        let main = state.compressor();
        let indexer = state.indexer();
        let digest = B2LayerDigest {
            layer,
            route_ids: run.routes.ids.clone(),
            route_weight_bits: run
                .routes
                .weights
                .iter()
                .map(|value| value.to_bits())
                .collect(),
            attention_topk_digest: run.attention_topk_digest,
            hidden_digest: fnv1a_u16(&run.output),
            kv_digest: fnv1a_u16(state.active_kv_bf16()),
            main_kv_state_digest: fnv1a_f32(main.kv()),
            main_score_state_digest: fnv1a_f32(main.score()),
            indexer_kv_state_digest: indexer.map(|value| fnv1a_f32(value.kv())),
            indexer_score_state_digest: indexer.map(|value| fnv1a_f32(value.score())),
        };
        result = Some((run.output, digest, run.stage));
        Ok(())
    })?;
    result.ok_or_else(|| "B2 layer transaction produced no result".into())
}

pub(crate) fn prepare_b2_prefix(
    context: &std::sync::Arc<CudaContext>,
    module: &kernels::LoadedModule,
    stream: &std::sync::Arc<CudaStream>,
    model_dir: &std::path::Path,
    token_id: i64,
    lanes: &mut [ExpertSlot<'_>],
) -> Result<Vec<u16>, Box<dyn Error>> {
    let mut hidden = prepare_b2_initial_hidden(model_dir, token_id)?;
    let mut persistent = v4_state::V4SerialPersistentState::new(1)?;
    for layer in 0..3 {
        let (runtime, _) = load_layer_runtime(model_dir, layer, &[token_id], stream)?;
        let hash_ids = load_layer_hash_ids(model_dir, layer, &[token_id])?;
        let mut next = None;
        persistent.transaction(layer, |state| {
            next = Some(
                step_real_layer_rows(
                    context,
                    module,
                    stream,
                    None,
                    &runtime,
                    Some(lanes),
                    None,
                    None,
                    &hash_ids,
                    &hidden,
                    &[token_id],
                    0,
                    Some(state),
                    None,
                    None,
                    false,
                    None,
                    false,
                    None,
                    None,
                    None,
                    None, // attention device chain (not this path)
                )?
                .output,
            );
            Ok(())
        })?;
        hidden = next.ok_or("B2 prefix transaction produced no output")?;
    }
    Ok(hidden)
}

pub(crate) fn prepare_b2_initial_hidden(
    model_dir: &std::path::Path,
    token_id: i64,
) -> Result<Vec<u16>, Box<dyn Error>> {
    Ok(prepare_b2_initial_hidden_with_source_bytes(model_dir, token_id)?.0)
}

pub(crate) fn prepare_b2_initial_hidden_with_source_bytes(
    model_dir: &std::path::Path,
    token_id: i64,
) -> Result<(Vec<u16>, usize), Box<dyn Error>> {
    prepare_b2_initial_hidden_with_source_bytes_for(&v4_spec::PRO, model_dir, token_id)
}

pub(crate) fn prepare_b2_initial_hidden_with_source_bytes_for(
    spec: &'static v4_spec::V4Spec,
    model_dir: &std::path::Path,
    token_id: i64,
) -> Result<(Vec<u16>, usize), Box<dyn Error>> {
    let state = v4_state::load_for(spec, model_dir, &[token_id])?;
    let initial_state_source_bytes = state.range_bytes;
    let embedding = state.embedding;
    let mut hidden = Vec::with_capacity(v4_state::HC * spec.hidden);
    for _ in 0..v4_state::HC {
        hidden.extend_from_slice(&embedding);
    }
    Ok((hidden, initial_state_source_bytes))
}

pub(crate) fn prepare_two_token_prefix(
    context: &std::sync::Arc<CudaContext>,
    module: &kernels::LoadedModule,
    stream: &std::sync::Arc<CudaStream>,
    model_dir: &std::path::Path,
    token_ids: [i64; 2],
    lanes: &mut [ExpertSlot<'_>],
) -> Result<[Vec<u16>; 2], Box<dyn Error>> {
    let mut hidden = token_ids
        .map(|token_id| v4_state::load(model_dir, &[token_id]).map(|state| state.embedding))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .map(|embedding| {
            let mut row = Vec::with_capacity(v4_state::HC * v4_state::HIDDEN);
            for _ in 0..v4_state::HC {
                row.extend_from_slice(&embedding);
            }
            row
        })
        .collect::<Vec<_>>();
    let mut persistent = v4_state::V4SerialPersistentState::new(2)?;
    for layer in 0..3 {
        let (runtime, _) = load_layer_runtime(model_dir, layer, &token_ids, stream)?;
        let hash_ids = load_layer_hash_ids(model_dir, layer, &token_ids)?;
        for position in 0..2 {
            let row_hash_ids = if runtime.weights.hash_router {
                &hash_ids[position * v4_router::V4_TOPK..(position + 1) * v4_router::V4_TOPK]
            } else {
                &[]
            };
            let mut next = None;
            persistent.transaction(layer, |state| {
                next = Some(
                    step_real_layer_rows(
                        context,
                        module,
                        stream,
                        None,
                        &runtime,
                        Some(lanes),
                        None,
                        None,
                        row_hash_ids,
                        &hidden[position],
                        &[token_ids[position]],
                        position,
                        Some(state),
                        None,
                        None,
                        false,
                        None,
                        false,
                        None,
                        None,
                        None,
                        None, // attention device chain (not this path)
                    )?
                    .output,
                );
                Ok(())
            })?;
            hidden[position] = next.ok_or("two-token prefix produced no output")?;
        }
    }
    hidden
        .try_into()
        .map_err(|_| "two-token prefix changed row count".into())
}
