use super::*;

/// Default device VRAM headroom reserved across fixed-weight residency,
/// BF16 final head, and Module A/B budgeting (`DEFAULT_V4_VRAM_HEADROOM_MIB = 1024 MiB`).
#[cfg(test)]
pub(crate) const V4_DEVICE_CAPACITY_HEADROOM_BYTES: usize =
    DEFAULT_V4_VRAM_HEADROOM_MIB * 1024 * 1024;

/// Unified VRAM safety headroom in bytes from `COLIBRI_V4_VRAM_HEADROOM_MIB`.
pub(crate) fn v4_vram_headroom_bytes() -> usize {
    v4_vram_headroom_mib().saturating_mul(1024 * 1024)
}

/// Incremental compressed-KV VRAM cost per context token on Flash-0731:
/// 21 CSA/4 layers * (512 + 128) * 2 B / 4 (= 6720 B/tok) +
/// 20 HCA/128 layers * 512 * 2 B / 128 (= 160 B/tok) = 6880 B/tok.
#[cfg(test)]
pub(crate) const FLASH_KV_BYTES_PER_TOKEN: usize = 6_880;

/// Conservative upper bound for Flash-0731's 43-layer fixed-weight residency
/// pool plus cached learned-router `gate_f32` tables (~6.65 GiB measured).
pub(crate) const FLASH_FIXED_RESIDENT_ESTIMATE_BYTES: usize = 7 * 1024 * 1024 * 1024;

/// Conservative estimate for non-KV, non-attention runtime GPU scratch
/// allocated after initial budget planning:
/// - `StrictCompressorScratch` (HCA + CSA + indexer BF16/FP32 + cuBLAS workspaces): ~81 MiB
/// - single-row `FfnDeviceScratch`: ~5 MiB
/// - 128-row batched prefill `FfnDeviceScratch` reserve: 80 MiB
/// - 6 routed fan-out `ExpertSlot` lanes reserve: 96 MiB
/// - fixed-layer swap / CUDA runtime & allocator margin: ~250 MiB
/// Total: 512 MiB (previously 256 MiB, which underestimated real peak runtime scratch).
pub(crate) const FLASH_RUNTIME_SCRATCH_ESTIMATE_BYTES: usize = 512 * 1024 * 1024;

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
    /// reservations.
    ///
    /// - Fails fast with a clear error when raw `available_vram_bytes` cannot
    ///   even fit `runtime_scratch_bytes` plus the minimum `KV_WINDOW = 128`
    ///   KV/attention scratch (preventing a guaranteed OOM on allocation).
    /// - If `requested_max_context` exceeds the remaining KV+scratch capacity
    ///   after fixed/final-head/headroom reservations, clamps
    ///   `effective_max_context` downward (at least `KV_WINDOW = 128`) and
    ///   emits an explicit stderr diagnostic.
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
        let (base_kv, base_scratch) = Self::kv_and_scratch_bytes(spec, v4_state::KV_WINDOW)?;
        let base_total = base_kv.saturating_add(base_scratch);
        let min_hard_required = base_total.saturating_add(runtime_scratch_bytes);
        if available_vram_bytes < min_hard_required {
            return Err(format!(
                "insufficient VRAM for minimum Flash context (KV_WINDOW={}): requires at least \
                 {min_hard_required} bytes (kv={base_kv}, attn_scratch={base_scratch}, \
                 runtime_scratch={runtime_scratch_bytes}), available={available_vram_bytes}",
                v4_state::KV_WINDOW
            )
            .into());
        }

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
        } else if kv_and_scratch_cap < base_total {
            eprintln!(
                "VRAM_BUDGET_OVERCOMMIT requested_max_context={requested_max_context} \
                 effective_max_context={} available_vram_bytes={available_vram_bytes} \
                 kv_and_scratch_cap={kv_and_scratch_cap} base_required={base_total} \
                 safety_headroom_bytes={safety_headroom_bytes}; clamping to KV_WINDOW and \
                 relying on partial fixed residency / CPU final-head fallback \
                 (lower COLIBRI_V4_FIXED_RESIDENT_GIB or COLIBRI_V4_VRAM_HEADROOM_MIB if OOM)",
                v4_state::KV_WINDOW
            );
            (v4_state::KV_WINDOW, base_kv, base_scratch)
        } else if kv_and_scratch_cap == base_total {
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
        let safety_headroom_bytes = v4_vram_headroom_bytes();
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

pub(crate) fn clamp_resident_budget_with_existing_and_headroom(
    requested: usize,
    existing_resident_bytes: usize,
    available_device_bytes: usize,
    headroom_bytes: usize,
) -> usize {
    let remaining_requested = requested.saturating_sub(existing_resident_bytes);
    if remaining_requested == 0 {
        return existing_resident_bytes;
    }
    let additional = preflight_cache_budget(
        remaining_requested,
        available_device_bytes,
        headroom_bytes,
        "fixed_resident",
    );
    existing_resident_bytes.saturating_add(additional)
}

#[cfg(test)]
pub(crate) fn clamp_resident_budget_with_existing(
    requested: usize,
    existing_resident_bytes: usize,
    available_device_bytes: usize,
) -> usize {
    clamp_resident_budget_with_existing_and_headroom(
        requested,
        existing_resident_bytes,
        available_device_bytes,
        V4_DEVICE_CAPACITY_HEADROOM_BYTES,
    )
}

/// Computes the total residency budget in bytes taking already-resident bytes
/// and the unified `headroom_bytes` (`COLIBRI_V4_VRAM_HEADROOM_MIB`) into
/// account so repeated serve requests never exceed `COLIBRI_V4_FIXED_RESIDENT_GIB`
/// or claim VRAM below the configured safety headroom.
pub(crate) fn flash_b1_resident_budget_bytes_with_existing(
    spec: &'static v4_spec::V4Spec,
    requests: usize,
    existing_resident_bytes: usize,
    headroom_bytes: usize,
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
    Ok(clamp_resident_budget_with_existing_and_headroom(
        requested,
        existing_resident_bytes,
        device_available_bytes()?,
        headroom_bytes,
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

/// Uploads a layer from a host payload the caller keeps, optionally restaging
/// into an existing `LayerDeviceWeights` (the fixed-layer slot) instead of
/// rebuilding device buffers per layer.
///
/// Raw `wo_a` travels beside the host, never inside it: `new_layer` rejects a
/// host that still carries it. The caller (`load_flash_b1_layer_from_host`)
/// wraps both slot restage and `wo_a` upload into `fixed_h2d_ns`.
#[allow(clippy::too_many_arguments)]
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_b2_layer<'module>(
    context: &std::sync::Arc<CudaContext>,
    module: &'module kernels::LoadedModule,
    stream: &std::sync::Arc<CudaStream>,
    flash_cublas: Option<&FlashCublasSession>,
    runtime: &LoadedLayerRuntime,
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
    let mut result = None;
    persistent.transaction(layer, |state| {
        let run = step_real_layer_rows(
            context,
            module,
            stream,
            flash_cublas,
            runtime,
            None,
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
