use super::*;

pub(crate) const V4_EOS_TOKEN_ID: i64 = 1;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GreedyStopReason {
    Eos,
    MaxNewTokens,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GreedyDecision {
    IgnorePrompt,
    EmitAndContinue,
    EmitAndStop(GreedyStopReason),
}

pub(crate) fn greedy_argmax_decision(
    prompt_len: usize,
    token_position: usize,
    generated_count: usize,
    max_new_tokens: usize,
    argmax: i64,
) -> GreedyDecision {
    if token_position + 1 < prompt_len {
        GreedyDecision::IgnorePrompt
    } else if argmax == V4_EOS_TOKEN_ID {
        GreedyDecision::EmitAndStop(GreedyStopReason::Eos)
    } else if generated_count + 1 == max_new_tokens {
        GreedyDecision::EmitAndStop(GreedyStopReason::MaxNewTokens)
    } else {
        GreedyDecision::EmitAndContinue
    }
}

pub(crate) fn b1_needs_final_head(prompt_len: usize, token_position: usize) -> bool {
    token_position + 1 >= prompt_len
}

pub(crate) fn greedy_forward_tokens(
    prompt_len: usize,
    greedy_steps: usize,
) -> Result<usize, Box<dyn Error>> {
    if prompt_len == 0 {
        return Err("greedy decoding requires at least one prompt token".into());
    }
    prompt_len
        .checked_add(greedy_steps.saturating_sub(1))
        .ok_or_else(|| "greedy decoding token count overflow".into())
}

pub(crate) fn device_used_bytes() -> Result<usize, Box<dyn Error>> {
    let (mut free, mut total) = (0_usize, 0_usize);
    let result = unsafe { sys::cuMemGetInfo_v2(&mut free, &mut total) };
    if result != 0 {
        return Err(format!("cuMemGetInfo_v2 failed with {result:?}").into());
    }
    Ok(total.saturating_sub(free))
}

/// Returns the newly appended suffix of `candidate` relative to `emitted`,
/// guaranteed never to re-emit already-sent history even if a tokenizer
/// normalizes across token boundaries.
fn safe_suffix<'a>(emitted: &str, candidate: &'a str) -> &'a str {
    if let Some(delta) = candidate.strip_prefix(emitted) {
        return delta;
    }
    let common = emitted
        .chars()
        .zip(candidate.chars())
        .take_while(|(a, b)| a == b)
        .map(|(a, _)| a.len_utf8())
        .sum::<usize>();
    let start = if common > 0 {
        common
    } else {
        candidate
            .char_indices()
            .find_map(|(idx, _)| (idx >= emitted.len()).then_some(idx))
            .unwrap_or(candidate.len())
    };
    &candidate[start..]
}

/// O(1)-per-token incremental streaming token decoder.
///
/// Maintains a bounded sliding window of anchor + pending tokens instead of
/// re-decoding the entire generated history on every step (eliminating O(N^2)
/// decoding) and holds trailing `\u{FFFD}` UTF-8 fragments until subsequent
/// tokens complete valid multi-byte characters (Chinese, 4-byte emoji, etc.),
/// guaranteeing already-emitted text is never duplicated.
pub(crate) struct IncrementalTokenDecoder {
    window: Vec<i64>,
    emitted: String,
}

impl IncrementalTokenDecoder {
    const ANCHOR_TOKENS: usize = 2;
    const FALLBACK_COMPACT_THRESHOLD: usize = 32;
    const FALLBACK_KEEP_TOKENS: usize = 8;

    pub(crate) fn new() -> Self {
        Self {
            window: Vec::with_capacity(Self::FALLBACK_KEEP_TOKENS),
            emitted: String::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn window_len(&self) -> usize {
        self.window.len()
    }

    pub(crate) fn push<F, E>(&mut self, token_id: i64, mut decode: F) -> Result<String, E>
    where
        F: FnMut(&[i64]) -> Result<String, E>,
    {
        self.window.push(token_id);
        let full = decode(&self.window)?;
        let stable_len = full.trim_end_matches('\u{FFFD}').len();
        let stable = &full[..stable_len];
        let delta = safe_suffix(&self.emitted, stable).to_owned();
        if !delta.is_empty() {
            self.emitted = stable.to_owned();
        }

        if stable_len == full.len() && self.window.len() > Self::ANCHOR_TOKENS {
            let preferred_cut = self.window.len() - Self::ANCHOR_TOKENS;
            let last_cut = self.window.len() - 1;
            let mut compacted = false;
            // Prefer keeping ANCHOR_TOKENS for tokenizer spacing context, then
            // try 1-token anchor (e.g. clean ASCII right after split UTF-8),
            // then scan backward for the smallest clean multi-token UTF-8 tail.
            for cut in [preferred_cut, last_cut]
                .into_iter()
                .chain((1..preferred_cut).rev())
            {
                let tail = decode(&self.window[cut..])?;
                if !tail.is_empty() && !tail.contains('\u{FFFD}') && full.ends_with(&tail) {
                    self.window.drain(..cut);
                    self.emitted = tail;
                    compacted = true;
                    break;
                }
            }
            if !compacted && self.window.len() >= Self::FALLBACK_COMPACT_THRESHOLD {
                let cut = self.window.len() - Self::FALLBACK_KEEP_TOKENS;
                let tail = decode(&self.window[cut..])?;
                if !tail.is_empty() {
                    self.window.drain(..cut);
                    self.emitted = tail;
                }
            }
        } else if self.window.len() >= Self::FALLBACK_COMPACT_THRESHOLD {
            // Sustained overlapping partial UTF-8 tokens: drop old prefix tokens
            // once a valid-character barrier separates leading broken bytes from
            // trailing pending bytes.
            let cut = self.window.len() - Self::FALLBACK_KEEP_TOKENS;
            let tail = decode(&self.window[cut..])?;
            let tail_stable = tail.trim_end_matches('\u{FFFD}');
            if !tail_stable.is_empty() {
                self.window.drain(..cut);
                self.emitted = tail_stable.to_owned();
            }
        }

        Ok(delta)
    }

    pub(crate) fn flush<F, E>(&mut self, mut decode: F) -> Result<String, E>
    where
        F: FnMut(&[i64]) -> Result<String, E>,
    {
        if self.window.is_empty() {
            return Ok(String::new());
        }
        let full = decode(&self.window)?;
        let delta = safe_suffix(&self.emitted, &full).to_owned();
        self.window.clear();
        self.emitted.clear();
        Ok(delta)
    }
}

/// Uploads one fixed layer out of a host payload the caller owns.
///
/// When the payload is retained (the cache still holds a reference) nothing is
/// freed here and the release costs nothing; when it is the last reference the
/// release is timed, because that free used to land on the main thread inside
/// the fixed window.
fn load_flash_b1_layer_from_host(
    spec: &'static v4_spec::V4Spec,
    model_dir: &std::path::Path,
    layer: usize,
    host: std::sync::Arc<fixed_host_cache::ResidentLayerHost>,
    telemetry: FixedLoadTelemetry,
    stream: &CudaStream,
    request_started: std::time::Instant,
    slot: Option<&mut fixed_layer_slot::FixedLayerSlot>,
) -> Result<B2RawRuntime, Box<dyn Error>> {
    let h2d_started = std::time::Instant::now();
    let restaged = match slot {
        Some(slot) => slot.take_restaged(stream, &host.host)?,
        None => None,
    };
    let mut loaded = load_b2_raw_runtime_from_host_ref_with_weights(
        spec,
        model_dir,
        layer,
        &host.host,
        &host.wo_a_raw,
        telemetry,
        stream,
        restaged,
    )?;
    loaded.fixed.fixed_h2d_ns = u64::try_from(h2d_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let released_bytes = if std::sync::Arc::strong_count(&host) == 1 {
        host.bytes()
    } else {
        0
    };
    let release_started_ns = timeline_elapsed_ns(request_started);
    drop(host);
    loaded.fixed.window_release_ns =
        timeline_elapsed_ns(request_started).saturating_sub(release_started_ns);
    loaded.fixed.window_release_bytes = released_bytes;
    Ok(loaded)
}

/// Maximum number of prompt tokens grouped into one Phase 2.1 batched prefill
/// chunk. At 128 tokens (768 route visits across 128 Flash experts), intra-layer
/// expert deduplication is already saturated while batched FFN scratch stays
/// bounded (~53 MiB VRAM, 80 MiB reserve).
pub(crate) const MAX_BATCHED_PREFILL_CHUNK: usize = 128;

/// Safety upper bound on the number of entries retained by `PrefixKvCache`
/// (eviction is primarily governed by `COLIBRI_V4_PREFIX_CACHE_MIB`, default 512 MiB).
pub(crate) const DEFAULT_PREFIX_CACHE_MAX_ENTRIES: usize = 64;

/// Default-on switch for Phase 2.2 multi-turn Prefix KV Caching
/// (`COLIBRI_V4_PREFIX_CACHE=0` disables lookup & storage for A/B comparison).
pub(crate) fn flash_prefix_cache_enabled() -> Result<bool, Box<dyn Error>> {
    let value = std::env::var_os("COLIBRI_V4_PREFIX_CACHE");
    parse_default_true_zero_one_flag("COLIBRI_V4_PREFIX_CACHE", value.as_deref())
}

#[derive(Clone)]
pub(crate) struct PrefixKvSnapshot {
    pub(crate) token_ids: Vec<i64>,
    pub(crate) prefix_len: usize,
    pub(crate) persistent: v4_state::V4SerialPersistentState,
    pub(crate) last_hidden: Vec<u16>,
}

struct PrefixKvEntry {
    token_ids: Vec<i64>,
    persistent: v4_state::V4SerialPersistentState,
    last_hidden: Vec<u16>,
    bytes: usize,
}

impl PrefixKvEntry {
    fn compute_bytes(
        token_ids: &[i64],
        persistent: &v4_state::V4SerialPersistentState,
        last_hidden: &[u16],
    ) -> usize {
        token_ids
            .len()
            .saturating_mul(std::mem::size_of::<i64>())
            .saturating_add(persistent.heap_bytes())
            .saturating_add(last_hidden.len().saturating_mul(std::mem::size_of::<u16>()))
    }
}

/// Exact-prefix LRU cache storing 43-layer `V4SerialPersistentState` snapshots
/// (raw sliding KV ring, compressed KV, CSA4 rolling compressor & indexer state)
/// plus the post-last-layer hidden state of the final prefix token.
///
/// Eviction is governed by a host RAM byte budget (`max_bytes`, from
/// `COLIBRI_V4_PREFIX_CACHE_MIB`) with a secondary entry-count cap (`max_entries`).
pub(crate) struct PrefixKvCache {
    max_entries: usize,
    max_bytes: usize,
    used_bytes: usize,
    entries: std::collections::VecDeque<PrefixKvEntry>,
    hits: usize,
    skipped_tokens_total: usize,
}

impl PrefixKvCache {
    pub(crate) fn new_with_budget(max_bytes: usize, max_entries: usize) -> Self {
        let enabled = max_bytes > 0 && max_entries > 0;
        Self {
            max_entries: if enabled { max_entries } else { 0 },
            max_bytes: if enabled { max_bytes } else { 0 },
            used_bytes: 0,
            entries: std::collections::VecDeque::with_capacity(if enabled {
                max_entries.min(64)
            } else {
                0
            }),
            hits: 0,
            skipped_tokens_total: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn new(capacity: usize) -> Self {
        if capacity == 0 {
            Self::new_with_budget(0, 0)
        } else {
            Self::new_with_budget(usize::MAX, capacity)
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.max_entries > 0 && self.max_bytes > 0
    }

    pub(crate) fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub(crate) fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn hits(&self) -> usize {
        self.hits
    }

    pub(crate) fn skipped_tokens_total(&self) -> usize {
        self.skipped_tokens_total
    }

    /// Finds the longest cached snapshot whose `token_ids` is a prefix of
    /// `prompt_ids` (strict prefix or exact match), updating LRU order.
    pub(crate) fn lookup(&mut self, prompt_ids: &[i64]) -> Option<PrefixKvSnapshot> {
        if !self.is_enabled() || prompt_ids.is_empty() {
            return None;
        }
        let best_idx = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                !entry.token_ids.is_empty()
                    && entry.token_ids.len() <= prompt_ids.len()
                    && prompt_ids.starts_with(&entry.token_ids)
            })
            .max_by_key(|(_, entry)| entry.token_ids.len())
            .map(|(idx, _)| idx)?;
        let entry = self.entries.remove(best_idx)?;
        let snapshot = PrefixKvSnapshot {
            token_ids: entry.token_ids.clone(),
            prefix_len: entry.token_ids.len(),
            persistent: entry.persistent.clone(),
            last_hidden: entry.last_hidden.clone(),
        };
        self.entries.push_back(entry);
        self.hits += 1;
        self.skipped_tokens_total += snapshot.prefix_len;
        Some(snapshot)
    }

    /// Inserts or refreshes a snapshot for `token_ids`, ignoring entries larger
    /// than `max_bytes` and evicting LRU entries from the front until both the
    /// byte budget and entry cap are satisfied.
    pub(crate) fn insert(
        &mut self,
        token_ids: Vec<i64>,
        persistent: v4_state::V4SerialPersistentState,
        last_hidden: Vec<u16>,
    ) {
        if !self.is_enabled() || token_ids.is_empty() {
            return;
        }
        let entry_bytes = PrefixKvEntry::compute_bytes(&token_ids, &persistent, &last_hidden);
        if entry_bytes > self.max_bytes {
            return;
        }
        if let Some(existing) = self
            .entries
            .iter()
            .position(|entry| entry.token_ids == token_ids)
            && let Some(removed) = self.entries.remove(existing)
        {
            self.used_bytes = self.used_bytes.saturating_sub(removed.bytes);
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || self.used_bytes.saturating_add(entry_bytes) > self.max_bytes)
        {
            if let Some(evicted) = self.entries.pop_front() {
                self.used_bytes = self.used_bytes.saturating_sub(evicted.bytes);
            }
        }
        if self.used_bytes.saturating_add(entry_bytes) > self.max_bytes {
            return;
        }
        self.used_bytes = self.used_bytes.saturating_add(entry_bytes);
        self.entries.push_back(PrefixKvEntry {
            token_ids,
            persistent,
            last_hidden,
            bytes: entry_bytes,
        });
    }
}

/// Conservative upper bound for one Flash-0731 fixed layer in VRAM (including
/// cached learned-router `gate_f32`; measured average ~158 MiB, max ~185 MiB).
const FIXED_LAYER_MAX_RESERVE_BYTES: usize = 192 * 1024 * 1024;
/// Swap-slot VRAM reserve kept free when fewer than 43 fixed layers are resident
/// so streaming non-resident fixed layers never OOMs.
const FIXED_SWAP_RESERVE_BYTES: usize = 256 * 1024 * 1024;
/// Lazy batched-prefill FFN scratch VRAM reserve (`MAX_BATCHED_PREFILL_CHUNK = 128`).
pub(crate) const BATCHED_FFN_RESERVE_BYTES: usize = 80 * 1024 * 1024;
/// Lazy 6-lane routed fan-out execution slot VRAM reserve (`6 * ~13.5 MiB`).
const FANOUT_LANES_RESERVE_BYTES: usize = 96 * 1024 * 1024;

/// Estimates device bytes allocated by `FfnDeviceScratch::new(..., spec, rows)`
/// (including `SharedMlpScratch` and chunk routed contribution buffers).
pub(crate) fn estimate_batched_ffn_scratch_bytes(spec: &v4_spec::V4Spec, rows: usize) -> usize {
    if rows == 0 {
        return 0;
    }
    let hidden = spec.hidden;
    let inter = spec.moe_intermediate;
    let routed_experts = spec.routed_experts;
    let ept = spec.experts_per_token;

    // Fixed `router_gate_f32` buffer (independent of `rows`).
    let fixed_bytes = routed_experts
        .saturating_mul(hidden)
        .saturating_mul(std::mem::size_of::<f32>());

    // Per-row device buffers in `FfnDeviceScratch` + `SharedMlpScratch`.
    let per_row_u16 = (v4_state::HC * hidden) // hc_input
        + hidden // mhc_collapsed
        + hidden // ffn_input
        + hidden // moe_bf16
        + (v4_state::HC * hidden) // layer_output
        + (3 * inter) // shared_mlp: gate_bf16, up_bf16, activated
        + hidden; // shared_mlp: out_bf16
    let per_row_f32 = v4_state::MIX // mhc_mixes
        + v4_state::HC // mhc_pre
        + v4_state::HC // mhc_post
        + (v4_state::HC * v4_state::HC) // mhc_comb
        + (v4_state::HC * hidden) // mhc_input_f32
        + (v4_state::HC * hidden) // mhc_squares
        + v4_state::MIX // mhc_raw_dot
        + 1 // mhc_rsqrt
        + hidden // router_input_f32
        + routed_experts // router_logits
        + ept // router_weights
        + (2 * inter) // shared_mlp: gate_f32, up_f32
        + hidden // shared_mlp: out_f32
        + if rows > 1 { ept * hidden } else { 0 }; // chunk_routed_contrib
    let per_row_i32 = ept // router_ids
        + if rows > 1 { ept } else { 0 }; // chunk_sorted_slots_dev
    let per_row_i64 = ept; // router_hash_ids
    let per_row_u8 = hidden // ffn_fp8
        + (hidden / v4_state::FP8_BLOCK) // ffn_fp8_scales
        + inter // shared_mlp: act_fp8
        + (inter / v4_state::FP8_BLOCK); // shared_mlp: act_scales

    let per_row_bytes = per_row_u16
        .saturating_mul(std::mem::size_of::<u16>())
        .saturating_add(per_row_f32.saturating_mul(std::mem::size_of::<f32>()))
        .saturating_add(per_row_i32.saturating_mul(std::mem::size_of::<i32>()))
        .saturating_add(per_row_i64.saturating_mul(std::mem::size_of::<i64>()))
        .saturating_add(per_row_u8);

    fixed_bytes.saturating_add(rows.saturating_mul(per_row_bytes))
}

/// Remaining VRAM reserve needed so a future `MAX_BATCHED_PREFILL_CHUNK` (128-row)
/// batched prefill scratch allocation cannot OOM after a smaller prompt (e.g.
/// `chunk = 2`) has already populated `batched_ffn_scratch`.
pub(crate) fn batched_ffn_remaining_reserve_bytes(
    spec: &v4_spec::V4Spec,
    allocated_rows: Option<usize>,
    batched_prefill_eligible: bool,
) -> usize {
    if !batched_prefill_eligible {
        return 0;
    }
    let current_rows = allocated_rows.unwrap_or(0);
    if current_rows >= MAX_BATCHED_PREFILL_CHUNK {
        return 0;
    }
    let peak_bytes = BATCHED_FFN_RESERVE_BYTES.max(estimate_batched_ffn_scratch_bytes(
        spec,
        MAX_BATCHED_PREFILL_CHUNK,
    ));
    let current_bytes = estimate_batched_ffn_scratch_bytes(spec, current_rows);
    peak_bytes.saturating_sub(current_bytes)
}

pub(crate) fn cross_layer_prefetch_mode_name(enabled: bool) -> &'static str {
    if enabled { "hash_only" } else { "off" }
}

fn disabled_vram_expert_cache_json() -> serde_json::Value {
    serde_json::json!({
        "enabled": false,
        "vram_cache_slots": 0,
        "allocated_slots": 0,
        "resident_slots": 0,
        "vram_hits": 0,
        "vram_misses": 0,
        "vram_hit_rate": 0.0,
        "vram_fills": 0,
        "vram_evictions": 0,
        "vram_bypasses": 0,
        "vram_aborted_fills": 0,
        "vram_bytes": 0,
    })
}

fn cross_layer_prefetch_summary_json(
    pool: Option<&ExpertPrefetchPool>,
    delta: Option<ExpertPrefetchStats>,
) -> serde_json::Value {
    match (pool, delta) {
        (Some(pool), Some(delta)) => {
            delta.summary_json(true, pool.ring_slots(), pool.prefetch_cap())
        }
        _ => ExpertPrefetchStats::default().summary_json(false, 0, 0),
    }
}

/// Process-scoped reusable resources hoisted outside the serve request loop
/// (avoiding per-request `CublasExact` `sha256sum`, shard reopenings, pinned
/// scratch allocation, and final-head weight reloads).
pub(crate) struct FlashRunResources<'module> {
    pub(crate) compressor_scratch: Option<StrictCompressorScratch>,
    pub(crate) attention_device_scratch: Option<AttentionDeviceScratch>,
    pub(crate) ffn_device_scratch: Option<FfnDeviceScratch>,
    pub(crate) batched_ffn_scratch: Option<FfnDeviceScratch>,
    pub(crate) device_model_kv: Option<DeviceModelKvCache>,
    pub(crate) embed_reader: Option<v4_state::EmbedShardReader>,
    pub(crate) bf16_final_head: Option<FlashBf16ResidentFinalHead<'module>>,
    pub(crate) prefix_cache: PrefixKvCache,
    pub(crate) vram_expert_cache: Option<VramRoutedExpertCache>,
    pub(crate) expert_prefetch_pool: Option<ExpertPrefetchPool>,
}

impl<'module> FlashRunResources<'module> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_for_context(
        spec: &'static v4_spec::V4Spec,
        context: &std::sync::Arc<CudaContext>,
        module: &'module kernels::LoadedModule,
        stream: &std::sync::Arc<CudaStream>,
        flash_cublas: Option<&FlashCublasSession>,
        model_dir: &std::path::Path,
        final_weights: Option<&v4_state::FinalHeadWeights>,
        final_head_arm: FlashFinalHeadArm,
        enable_prefix_cache: bool,
        max_context: usize,
        safety_headroom_bytes: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let max_context = max_context.max(v4_state::KV_WINDOW);
        let compressor_scratch = (flash_b1_compressor_arena_enabled(spec, 1)?
            && strict_compressor_enabled())
        .then(|| {
            StrictCompressorScratch::new_with_shared_cublas(
                stream,
                spec.hidden,
                flash_cublas.is_some(),
            )
        })
        .transpose()?;
        let device_chain_on = attention_device_chain_enabled()?;
        let attention_device_scratch = device_chain_on
            .then(|| {
                AttentionDeviceScratch::new_for_context(
                    stream,
                    spec,
                    ATTENTION_DEVICE_CHAIN_MAX_ROWS,
                    max_context,
                )
            })
            .transpose()?;
        let ffn_device_scratch = device_chain_on
            .then(|| FfnDeviceScratch::new(stream, spec, 1))
            .transpose()?;
        let device_model_kv = device_chain_on
            .then(|| DeviceModelKvCache::new_for_context(stream, spec, max_context))
            .transpose()?;
        let embed_reader = Some(v4_state::EmbedShardReader::open(spec, model_dir)?);
        let bf16_final_head = match (final_head_arm, final_weights) {
            (FlashFinalHeadArm::GpuBf16, Some(weights)) => {
                FlashBf16ResidentFinalHead::try_new_with_headroom(
                    context,
                    module,
                    stream,
                    weights,
                    u64::try_from(safety_headroom_bytes)?,
                )?
            }
            _ => None,
        };
        let prefix_cache = if enable_prefix_cache && flash_prefix_cache_enabled()? {
            let max_bytes = v4_prefix_cache_mib().saturating_mul(1024 * 1024);
            PrefixKvCache::new_with_budget(max_bytes, DEFAULT_PREFIX_CACHE_MAX_ENTRIES)
        } else {
            PrefixKvCache::new_with_budget(0, 0)
        };
        let prefetch_cap = v4_prefetch_cap();
        let expert_prefetch_pool = if spec == &v4_spec::FLASH_0731
            && device_chain_on
            && v4_cross_layer_prefetch()
            && prefetch_cap > 0
        {
            Some(ExpertPrefetchPool::new(
                context,
                spec,
                DEFAULT_PREFETCH_RING_SLOTS,
                prefetch_cap,
            )?)
        } else {
            None
        };
        Ok(Self {
            compressor_scratch,
            attention_device_scratch,
            ffn_device_scratch,
            batched_ffn_scratch: None,
            device_model_kv,
            embed_reader,
            bf16_final_head,
            prefix_cache,
            vram_expert_cache: None,
            expert_prefetch_pool,
        })
    }

    pub(crate) fn init_vram_expert_cache(
        &mut self,
        context: &std::sync::Arc<CudaContext>,
        spec: &'static v4_spec::V4Spec,
        budget: &FlashVramBudget,
        initial_reserve_bytes: usize,
    ) {
        let slot_bytes = routed_expert_vram_slot_bytes(spec);
        let max_slots = budget.vram_expert_cache_slots(slot_bytes);
        if max_slots > 0 {
            self.vram_expert_cache = Some(VramRoutedExpertCache::new(
                context,
                spec,
                max_slots,
                budget.safety_headroom_bytes,
                initial_reserve_bytes,
                budget.configured_expert_cache_slots,
            ));
        } else {
            self.vram_expert_cache = None;
        }
    }

    pub(crate) fn final_head_label(&self, arm: FlashFinalHeadArm) -> &'static str {
        match arm {
            FlashFinalHeadArm::Cpu => "canonical_cpu_streamed_bf16",
            FlashFinalHeadArm::GpuBf16 => {
                if self.bf16_final_head.is_some() {
                    "gpu_bf16_resident"
                } else {
                    "canonical_cpu_streamed_bf16"
                }
            }
            FlashFinalHeadArm::GpuExact => "gpu_exact",
        }
    }

    pub(crate) fn prefetch_mode_name(&self) -> &'static str {
        cross_layer_prefetch_mode_name(self.expert_prefetch_pool.is_some())
    }
}

fn layer_gate_f32_extra_bytes(
    spec: &'static v4_spec::V4Spec,
    router_linear_arm: FlashMhcLinearArm,
    raw: &RawLoadedLayerRuntime,
) -> usize {
    if spec == &v4_spec::FLASH_0731
        && router_linear_arm == FlashMhcLinearArm::Cublas
        && raw.gate_f32.is_none()
    {
        raw.runtime
            .weights
            .gate
            .len()
            .saturating_mul(std::mem::size_of::<f32>())
    } else {
        0
    }
}

fn ensure_layer_gate_f32(
    spec: &'static v4_spec::V4Spec,
    router_linear_arm: FlashMhcLinearArm,
    module: &kernels::LoadedModule,
    stream: &CudaStream,
    raw: &mut RawLoadedLayerRuntime,
) -> Result<(), Box<dyn Error>> {
    if layer_gate_f32_extra_bytes(spec, router_linear_arm, raw) > 0 {
        let mut gate_f32 = DeviceBuffer::<f32>::zeroed(stream, raw.runtime.weights.gate.len())?;
        launch_v4_bf16_to_f32(module, stream, &raw.runtime.weights.gate, &mut gate_f32)?;
        raw.resident_bytes = raw.resident_bytes.saturating_add(gate_f32.num_bytes());
        raw.gate_f32 = Some(gate_f32);
    }
    Ok(())
}

/// Pre-fills the GPU-resident fixed-weight pool (all 43 layers within budget),
/// caches learned-router `gate_f32`, and warms the persistent routed worker pool,
/// pinned read pool, and 6 fan-out execution slots before `READY` is emitted.
#[allow(clippy::too_many_arguments)]
fn warmup_flash_serve_resident<'module>(
    spec: &'static v4_spec::V4Spec,
    context: &std::sync::Arc<CudaContext>,
    module: &'module kernels::LoadedModule,
    stream: &std::sync::Arc<CudaStream>,
    model_dir: &std::path::Path,
    resident: &mut Vec<Option<B2RawRuntime>>,
    routed_slot_scratch: &mut RoutedSlotScratch<'module>,
    vram_headroom_bytes: usize,
) -> Result<(), Box<dyn Error>> {
    let warmup_started = std::time::Instant::now();
    let router_linear_arm = flash_router_linear_arm(spec)?;
    if resident.len() != spec.layers {
        *resident = (0..spec.layers).map(|_| None).collect();
    }
    let mut resident_bytes: usize = resident
        .iter()
        .flatten()
        .map(|entry| entry.raw.resident_bytes)
        .sum();
    let resident_budget_bytes =
        flash_b1_resident_budget_bytes_with_existing(spec, 1, resident_bytes, vram_headroom_bytes)?;
    if resident_budget_bytes > resident_bytes {
        let host_cache = std::sync::Arc::new(std::sync::Mutex::new(
            fixed_host_cache::FixedHostCache::from_env(spec.layers)?,
        ));
        let prefetch_on = flash_b1_prefetch_enabled(spec, 1)?;
        std::thread::scope(|scope| -> Result<(), Box<dyn Error>> {
            let mut prefetched_next: Option<fixed_host_cache::ResidentPrefetch<'_>> = None;
            for layer in 0..spec.layers {
                if resident[layer].is_some() {
                    continue;
                }
                let mut loaded = if let Some(task) = prefetched_next.take() {
                    let prefetched = task
                        .worker
                        .join()
                        .map_err(|_| "serve warmup fixed prefetch worker panicked")?;
                    let prefetched =
                        flash_b1_prefetch_worker_result(layer, task.layer, prefetched)?;
                    load_flash_b1_layer_from_host(
                        spec,
                        model_dir,
                        layer,
                        prefetched.host,
                        prefetched.telemetry,
                        stream,
                        warmup_started,
                        None,
                    )?
                } else {
                    let (host, telemetry) = fixed_host_cache::resolve_host_layer(
                        spec,
                        model_dir,
                        layer,
                        host_cache.as_ref(),
                    )?;
                    load_flash_b1_layer_from_host(
                        spec,
                        model_dir,
                        layer,
                        host,
                        telemetry,
                        stream,
                        warmup_started,
                        None,
                    )?
                };
                if prefetch_on && layer + 1 < spec.layers && resident[layer + 1].is_none() {
                    let next_layer = layer + 1;
                    let worker_root = model_dir.to_owned();
                    let worker_cache = host_cache.clone();
                    let worker_started = timeline_elapsed_ns(warmup_started);
                    let worker = scope.spawn(move || {
                        let (host, telemetry) = fixed_host_cache::resolve_host_layer(
                            spec,
                            &worker_root,
                            next_layer,
                            worker_cache.as_ref(),
                        )
                        .map_err(|error| error.to_string())?;
                        let worker_ended = timeline_elapsed_ns(warmup_started);
                        Ok(fixed_host_cache::ResidentPrefetched {
                            layer: next_layer,
                            host,
                            telemetry,
                            worker_start_ns: worker_started,
                            worker_end_ns: worker_ended,
                        })
                    });
                    prefetched_next = Some(fixed_host_cache::ResidentPrefetch {
                        layer: next_layer,
                        worker,
                    });
                }
                let gate_extra = layer_gate_f32_extra_bytes(spec, router_linear_arm, &loaded.raw);
                if resident_bytes
                    .saturating_add(loaded.raw.resident_bytes)
                    .saturating_add(gate_extra)
                    <= resident_budget_bytes
                {
                    ensure_layer_gate_f32(
                        spec,
                        router_linear_arm,
                        module,
                        stream,
                        &mut loaded.raw,
                    )?;
                    resident_bytes = resident_bytes.saturating_add(loaded.raw.resident_bytes);
                    resident[layer] = Some(loaded);
                } else {
                    if let Some(task) = prefetched_next.take() {
                        let _ = task.worker.join();
                    }
                    break;
                }
            }
            if let Some(task) = prefetched_next.take() {
                let _ = task.worker.join();
            }
            Ok(())
        })?;
        stream.synchronize()?;
    }
    // Pre-warm persistent routed worker pool, pinned read lanes, and 6 fan-out
    // GPU execution slots so Request #1 pays zero thread-spawn or cuMemHostAlloc.
    if flash_b1_prefetch_enabled(spec, 1)? && routed_fanout_enabled()? {
        let ept = spec.experts_per_token;
        routed_slot_scratch.ensure_worker_pool(context, ept)?;
        if routed_expert_cache_capacity() == 0 && !routed_slot_scratch.has_pool() {
            routed_slot_scratch.put_pool(RoutedReadPool::new(context, spec)?);
        }
        let slots = routed_slot_scratch.take_fanout_lanes(ept, spec, context, module)?;
        routed_slot_scratch.put_fanout_lanes(slots);
    }
    let layers_resident = resident.iter().filter(|slot| slot.is_some()).count();
    eprintln!(
        "serve warmup complete in {:.2}s: {layers_resident}/{} fixed layers resident ({resident_bytes} bytes)",
        warmup_started.elapsed().as_secs_f64(),
        spec.layers,
    );
    Ok(())
}

/// Runs the final head for one decision point (`state.position`), updating
/// telemetry, physical ledger, `state.finals`, `generated_ids`/`input_ids`, and
/// `active`, and invoking `on_generated`.
#[allow(clippy::too_many_arguments)]
fn run_flash_final_head_decision(
    token_id: i64,
    input_kind: &str,
    greedy_steps: usize,
    flash_b1_profile: bool,
    final_head_arm: FlashFinalHeadArm,
    final_weights: Option<&v4_state::FinalHeadWeights>,
    flash_final_head_gpu: Option<&FlashDsparkFinalHeadGpuWorkspace>,
    bf16_final_head: Option<&mut FlashBf16ResidentFinalHead<'_>>,
    state: &mut B2GenerateRequest,
    physical: &mut B2Physical,
    active: &mut bool,
    on_generated: &mut dyn FnMut(i64, Option<GreedyStopReason>) -> Result<(), Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    let final_head_started = std::time::Instant::now();
    let final_weights = final_weights.ok_or("row-set generation needs final head weights")?;
    let final_head_dump = final_head_dump_dir()?;
    if let Some(directory) = final_head_dump.as_deref() {
        write_final_head_input(directory, &state.hidden)?;
    }
    let mut gpu_exact_telemetry = None;
    let mut used_head_name = match final_head_arm {
        FlashFinalHeadArm::Cpu => "canonical_cpu_streamed_bf16",
        FlashFinalHeadArm::GpuBf16 => "gpu_bf16_resident",
        FlashFinalHeadArm::GpuExact => "gpu_exact",
    };
    let cpu = match final_head_arm {
        FlashFinalHeadArm::Cpu => {
            v4_state::final_checkpoint_head_cpu_timed(final_weights, &state.hidden, 1)?
        }
        FlashFinalHeadArm::GpuBf16 => {
            if let Some(bf16_head) = bf16_final_head {
                bf16_head.step_timed(final_weights, &state.hidden)?
            } else {
                used_head_name = "canonical_cpu_streamed_bf16";
                v4_state::final_checkpoint_head_cpu_timed(final_weights, &state.hidden, 1)?
            }
        }
        FlashFinalHeadArm::GpuExact => {
            let (gpu, artifact_dir) = if let Some(workspace) = flash_final_head_gpu {
                (workspace.step_runtime(&state.hidden)?, None)
            } else {
                let output_dir = flash_final_head_gpu_production_dir()?;
                let verification_manifest =
                    std::env::var_os("COLIBRI_V4_FLASH_FINAL_HEAD_OFFICIAL_DIR")
                        .map(|_| serde_json::json!({"config": final_head_capture_config()}));
                (
                    step_flash_final_head_gpu_exact(
                        &output_dir,
                        verification_manifest.as_ref(),
                        &state.hidden,
                        final_weights,
                    )?,
                    Some(output_dir),
                )
            };
            let wall_ns =
                (gpu.timing["total"].as_f64().unwrap_or(f64::INFINITY) * 1_000_000.0) as u64;
            gpu_exact_telemetry = Some(serde_json::json!({
                "timing_ms": gpu.timing,
                "memory_bytes": gpu.memory,
                "artifact_dir": artifact_dir,
            }));
            v4_state::FinalHeadCpuRun {
                output: gpu.output,
                read_ns: 0,
                streamed_source_bytes: gpu.source_bytes,
                wall_ns,
            }
        }
    };
    if let Some(directory) = final_head_dump.as_deref() {
        write_final_head_output(directory, &state.hidden, &cpu, "base_capture")?;
    }
    let final_head_wall_ns =
        u64::try_from(final_head_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    if cpu.wall_ns > final_head_wall_ns {
        return Err("Flash B1 final-head timing exceeds its outer scope".into());
    }
    if flash_b1_profile {
        state.flash_b1_phase.final_head_outer_ns = state
            .flash_b1_phase
            .final_head_outer_ns
            .checked_add(final_head_wall_ns)
            .ok_or("Flash B1 final-head timing overflow")?;
        state.flash_b1_phase.final_heads.push(serde_json::json!({
            "token_position": state.position,
            "outer": {"wall_ns": final_head_wall_ns},
            "top_level": {
                "cpu_streamed_final_head": {
                    "wall_ns": cpu.wall_ns,
                    "streamed_weight_read_ns": cpu.read_ns,
                    "source_bytes": cpu.streamed_source_bytes,
                },
            },
            "unattributed_gap_ns": final_head_wall_ns.saturating_sub(cpu.wall_ns),
            "closure": {
                "equation": "cpu_streamed_final_head.wall_ns + unattributed_gap_ns == outer.wall_ns",
                "exact": true,
            },
        }));
    }
    state
        .physical
        .record_final_head_source_bytes(cpu.streamed_source_bytes)?;
    physical.record_final_head_source_bytes(cpu.streamed_source_bytes)?;
    let next_id = i64::try_from(cpu.output.argmax[0])?;
    let decision = greedy_argmax_decision(
        state.prompt_ids.len(),
        state.position,
        state.generated_ids.len(),
        greedy_steps,
        next_id,
    );
    let decision_name = match decision {
        GreedyDecision::IgnorePrompt => "ignore_prompt",
        GreedyDecision::EmitAndContinue => "emit_and_continue",
        GreedyDecision::EmitAndStop(GreedyStopReason::Eos) => "emit_and_stop_eos",
        GreedyDecision::EmitAndStop(GreedyStopReason::MaxNewTokens) => {
            "emit_and_stop_max_new_tokens"
        }
    };
    state.finals.push(serde_json::json!({
        "token_position": state.position,
        "input_id": token_id,
        "input_kind": input_kind,
        "head": used_head_name,
        "collapsed_bf16_digest": format!("{:016x}", fnv1a_u16(&cpu.output.collapsed_bf16)),
        "normalized_bf16_digest": format!("{:016x}", fnv1a_u16(&cpu.output.normalized_bf16)),
        "logits_f32_digest": format!("{:016x}", fnv1a_f32(&cpu.output.logits_f32)),
        "argmax": cpu.output.argmax[0],
        "gpu_exact": gpu_exact_telemetry,
        "decision": decision_name,
        "status": "PASS",
    }));
    match decision {
        GreedyDecision::IgnorePrompt => {}
        GreedyDecision::EmitAndContinue => on_generated(next_id, None)?,
        GreedyDecision::EmitAndStop(reason) => on_generated(next_id, Some(reason))?,
    }
    match decision {
        GreedyDecision::IgnorePrompt => {}
        GreedyDecision::EmitAndContinue => {
            state.generated_ids.push(next_id);
            state.input_ids.push(next_id);
        }
        GreedyDecision::EmitAndStop(reason) => {
            state.generated_ids.push(next_id);
            state.input_ids.push(next_id);
            state.stop_reason = Some(reason);
            *active = false;
        }
    }
    Ok(())
}

fn b2_prompt_chunk_span(
    chunk_enabled: bool,
    max_span: usize,
    request: &B2GenerateRequest,
) -> usize {
    if chunk_enabled && request.position < request.prompt_ids.len() {
        (request.prompt_ids.len() - request.position).min(max_span.max(1))
    } else {
        1
    }
}

/// RAII guard owning an active layer's `B2RawRuntime` while it executes.
///
/// Guarantees that:
/// 1. A resident layer taken from `resident[layer]` is ALWAYS returned to
///    `resident[layer]` on any `?` early exit or panic (never permanently lost);
/// 2. The swapped `wo_a` scratch buffer is ALWAYS restored (after synchronizing
///    `stream` on abnormal exits) so subsequent layers never see a swapped-out scratch.
struct ActiveLayerGuard<'a> {
    resident_slot: &'a mut Option<B2RawRuntime>,
    scratch: &'a mut DeviceBuffer<u16>,
    stream: &'a CudaStream,
    loaded: Option<B2RawRuntime>,
    from_resident: bool,
    wo_a_swapped: bool,
}

impl<'a> ActiveLayerGuard<'a> {
    fn new(
        resident_slot: &'a mut Option<B2RawRuntime>,
        scratch: &'a mut DeviceBuffer<u16>,
        stream: &'a CudaStream,
        loaded: B2RawRuntime,
        from_resident: bool,
    ) -> Self {
        Self {
            resident_slot,
            scratch,
            stream,
            loaded: Some(loaded),
            from_resident,
            wo_a_swapped: false,
        }
    }

    fn loaded(&self) -> &B2RawRuntime {
        self.loaded.as_ref().expect("active layer must be loaded")
    }

    fn loaded_mut(&mut self) -> &mut B2RawRuntime {
        self.loaded.as_mut().expect("active layer must be loaded")
    }

    /// Launches async E4M3FN->BF16 decode into `scratch` (no host sync) and
    /// swaps `scratch` into `loaded.raw.runtime.weights.wo_a`.
    fn decode_and_swap_wo_a(
        &mut self,
        module: &kernels::LoadedModule,
    ) -> Result<u64, Box<dyn Error>> {
        let loaded = self.loaded.as_mut().expect("active layer must be loaded");
        let started = std::time::Instant::now();
        launch_e4m3fn_to_bf16(module, self.stream, &loaded.raw.wo_a_raw, self.scratch)?;
        let launch_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        std::mem::swap(&mut loaded.raw.runtime.weights.wo_a, self.scratch);
        self.wo_a_swapped = true;
        Ok(launch_ns)
    }

    fn unswap_wo_a(&mut self) {
        if self.wo_a_swapped {
            if let Some(loaded) = self.loaded.as_mut() {
                std::mem::swap(&mut loaded.raw.runtime.weights.wo_a, self.scratch);
            }
            self.wo_a_swapped = false;
        }
    }

    /// Commits the layer back to residency (or releases to `fixed_layer_slot`)
    /// with zero fallible operations, ensuring no resident slot can ever be lost.
    fn finish(
        mut self,
        resident_enabled: bool,
        resident_budget_bytes: usize,
        resident_bytes: &mut usize,
        resident_layer_count: &mut usize,
        flash_b1_fixed_slot: bool,
        fixed_layer_slot: &mut fixed_layer_slot::FixedLayerSlot,
    ) {
        self.unswap_wo_a();
        let loaded = self.loaded.take().expect("active layer must be loaded");
        if resident_enabled {
            if self.from_resident {
                *self.resident_slot = Some(loaded);
            } else {
                let bytes = loaded.raw.resident_bytes;
                if resident_bytes.saturating_add(bytes) <= resident_budget_bytes {
                    *resident_bytes += bytes;
                    *resident_layer_count += 1;
                    *self.resident_slot = Some(loaded);
                }
            }
        } else if flash_b1_fixed_slot {
            fixed_layer_slot.release(loaded.raw.runtime.weights);
        }
    }
}

impl Drop for ActiveLayerGuard<'_> {
    fn drop(&mut self) {
        if self.wo_a_swapped {
            let _ = self.stream.synchronize();
            self.unswap_wo_a();
        }
        if self.from_resident
            && let Some(loaded) = self.loaded.take()
        {
            *self.resident_slot = Some(loaded);
        }
    }
}

/// RAII cleanup guard ensuring background speculative prefetch IO is always
/// drained on every exit (success, cancellation, error, or panic) and GPU KV
/// is marked dirty on abnormal exits.
struct RunCleanupGuard<'a, 'module> {
    res: &'a mut FlashRunResources<'module>,
    succeeded: bool,
    drained: bool,
}

impl<'a, 'module> RunCleanupGuard<'a, 'module> {
    fn new(res: &'a mut FlashRunResources<'module>) -> Self {
        Self {
            res,
            succeeded: false,
            drained: false,
        }
    }

    fn drain_prefetch(&mut self) {
        if !self.drained {
            if let Some(pool) = self.res.expert_prefetch_pool.as_ref() {
                pool.cancel_and_drain();
            }
            self.drained = true;
        }
    }
}

impl Drop for RunCleanupGuard<'_, '_> {
    fn drop(&mut self) {
        self.drain_prefetch();
        if !self.succeeded
            && let Some(dkv) = self.res.device_model_kv.as_mut()
        {
            dkv.mark_dirty();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_vram_cache_reserve(
    spec: &v4_spec::V4Spec,
    resident_enabled: bool,
    fixed_residency_stabilized: bool,
    resident_budget_bytes: usize,
    effective_resident_layers: usize,
    effective_resident_bytes: usize,
    batched_ffn_rows: Option<usize>,
    batched_prefill_fast_eligible: bool,
    has_fanout_lanes: bool,
) -> usize {
    let all_fixed_loaded = effective_resident_layers >= spec.layers;
    let unloaded_layers = spec.layers.saturating_sub(effective_resident_layers);
    let unloaded_fixed_reserve =
        if resident_enabled && !all_fixed_loaded && !fixed_residency_stabilized {
            resident_budget_bytes
                .saturating_sub(effective_resident_bytes)
                .min(unloaded_layers.saturating_mul(FIXED_LAYER_MAX_RESERVE_BYTES))
        } else {
            0
        };
    let fixed_swap_reserve = if all_fixed_loaded {
        0
    } else {
        FIXED_SWAP_RESERVE_BYTES
    };
    let batched_ffn_reserve =
        batched_ffn_remaining_reserve_bytes(spec, batched_ffn_rows, batched_prefill_fast_eligible);
    let fanout_reserve = if has_fanout_lanes {
        0
    } else {
        FANOUT_LANES_RESERVE_BYTES
    };
    unloaded_fixed_reserve
        .saturating_add(fixed_swap_reserve)
        .saturating_add(batched_ffn_reserve)
        .saturating_add(fanout_reserve)
}

#[allow(clippy::too_many_arguments)]
fn apply_prefix_kv_cache_lookup(
    spec: &'static v4_spec::V4Spec,
    res: &mut FlashRunResources<'_>,
    request: &mut B2GenerateRequest,
    physical: &mut B2Physical,
    active: &mut bool,
    forward_tokens: usize,
    greedy_steps: usize,
    flash_b1_profile: bool,
    single_row_fast_eligible: bool,
    final_head_arm: FlashFinalHeadArm,
    final_weights: Option<&v4_state::FinalHeadWeights>,
    flash_final_head_gpu: Option<&FlashDsparkFinalHeadGpuWorkspace>,
    parity_stop_after_layer: Option<&FlashParityStopAfterLayer>,
    on_generated: &mut dyn FnMut(i64, Option<GreedyStopReason>) -> Result<(), Box<dyn Error>>,
) -> Result<bool, Box<dyn Error>> {
    if spec == &v4_spec::FLASH_0731
        && parity_stop_after_layer.is_none()
        && let Some(hit) = res.prefix_cache.lookup(&request.prompt_ids)
    {
        let mut cached_persistent = hit.persistent;
        cached_persistent.expand_for_context(forward_tokens)?;
        let gpu_kv_prefix_reused = single_row_fast_eligible
            && res
                .device_model_kv
                .as_ref()
                .is_some_and(|dkv| dkv.matches_resident_prefix(&hit.token_ids, &cached_persistent));
        if !gpu_kv_prefix_reused && let Some(dkv) = res.device_model_kv.as_mut() {
            dkv.reset();
        }
        request.persistent = cached_persistent;
        eprintln!(
            "prefix kv cache hit: skipped {}/{} prompt tokens{}",
            hit.prefix_len,
            request.prompt_ids.len(),
            if gpu_kv_prefix_reused {
                " (GPU KV resident reuse)"
            } else {
                ""
            }
        );
        if hit.prefix_len == request.prompt_ids.len() {
            let last_pos = hit.prefix_len - 1;
            let last_token_id = request.prompt_ids[last_pos];
            request.hidden = hit.last_hidden;
            request.position = last_pos;
            run_flash_final_head_decision(
                last_token_id,
                "prompt",
                greedy_steps,
                flash_b1_profile,
                final_head_arm,
                final_weights,
                flash_final_head_gpu,
                res.bf16_final_head.as_mut(),
                request,
                physical,
                active,
                on_generated,
            )?;
            request.position = request
                .position
                .checked_add(1)
                .ok_or("B2 token position overflow")?;
            return Ok(true);
        }
        request.position = hit.prefix_len;
        return Ok(false);
    }
    if let Some(dkv) = res.device_model_kv.as_mut() {
        dkv.reset();
    }
    Ok(false)
}

fn prefetch_initial_hash_layers(
    spec: &'static v4_spec::V4Spec,
    layer_count: usize,
    resident: &[Option<B2RawRuntime>],
    res: &FlashRunResources<'_>,
    flat_ids: &[i64],
    cancel_token: &std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<[Option<Vec<i64>>; 3], Box<dyn Error>> {
    let mut pre_hash_ids: [Option<Vec<i64>>; 3] = [None, None, None];
    let Some(pool) = res.expert_prefetch_pool.as_ref() else {
        return Ok(pre_hash_ids);
    };
    for (h, slot) in pre_hash_ids
        .iter_mut()
        .enumerate()
        .take(spec.hash_layers.min(layer_count).min(3))
    {
        if let Some(entry) = resident[h].as_ref() {
            *slot = Some(read_v4_hash_rows_for(
                spec,
                &entry.raw.runtime.expert_shard,
                &format!("layers.{h}.ffn.gate.tid2eid"),
                flat_ids,
            )?);
        }
    }
    if let (Some(entry0), Some(ids0)) = (resident[0].as_ref(), pre_hash_ids[0].as_deref()) {
        let candidates = hash_ids_to_u16_candidates(spec, ids0);
        let missing = plan_prefetch_targets(
            0,
            &candidates,
            res.vram_expert_cache.as_ref(),
            pool.prefetch_cap(),
        );
        if !missing.is_empty() {
            pool.submit_layer_prefetch(
                0,
                std::sync::Arc::clone(&entry0.raw.runtime.expert_shard),
                &missing,
                cancel_token,
            );
        }
    }
    Ok(pre_hash_ids)
}

fn build_next_layer_prefetch_target<'a>(
    spec: &v4_spec::V4Spec,
    layer: usize,
    layer_count: usize,
    next_resident: Option<&'a B2RawRuntime>,
    pre_hash_ids: &'a [Option<Vec<i64>>; 3],
) -> Option<NextLayerPrefetchTarget<'a>> {
    let next_layer = layer + 1;
    if next_layer >= layer_count || next_layer >= spec.hash_layers {
        return None;
    }
    let entry = next_resident?;
    let ids = pre_hash_ids.get(next_layer)?.as_deref()?;
    Some(NextLayerPrefetchTarget {
        next_layer,
        shard: std::sync::Arc::clone(&entry.raw.runtime.expert_shard),
        hash_ids: ids,
    })
}

#[allow(clippy::too_many_arguments)]
fn log_run_telemetry_summary(
    resident_enabled: bool,
    resident: &[Option<B2RawRuntime>],
    resident_hits: usize,
    res: &FlashRunResources<'_>,
    physical: &B2Physical,
    vram_stats_before: Option<VramCacheStats>,
    prefetch_stats_before: Option<ExpertPrefetchStats>,
) {
    if resident_enabled {
        let layers_resident = resident.iter().filter(|slot| slot.is_some()).count();
        let pool_bytes: usize = resident
            .iter()
            .flatten()
            .map(|entry| entry.raw.resident_bytes)
            .sum();
        eprintln!(
            "fixed residency: {layers_resident} layers resident ({pool_bytes} bytes), \
             {resident_hits} layer-visits served from VRAM"
        );
    }
    if let (Some(cache), Some(before)) = (res.vram_expert_cache.as_ref(), vram_stats_before) {
        let delta = cache.stats().delta_since(before);
        eprintln!(
            "vram expert cache: slots={}/{} ({} bytes), vram_hits={} vram_misses={} vram_hit_rate={:.1}% fills={} evictions={} bypasses={}",
            cache.allocated_slots(),
            cache.max_slots(),
            cache.vram_bytes(),
            delta.hits,
            delta.misses,
            delta.hit_rate() * 100.0,
            delta.fills,
            delta.evictions,
            delta.bypasses,
        );
    }
    if let (Some(pool), Some(before)) = (res.expert_prefetch_pool.as_ref(), prefetch_stats_before) {
        let delta = pool.stats().delta_since(before);
        let total_physical_routed = physical.total_physical_routed_read_bytes(Some(delta));
        eprintln!(
            "cross-layer prefetch: mode={} issued={} completed={} hits={} in_flight_hits={} wasted={} errors={} hit_rate={:.1}% bytes_saved={} prefetch_physical_read_bytes={} logical_routed_bytes={} total_physical_routed_read_bytes={} canceled={}",
            cross_layer_prefetch_mode_name(true),
            delta.issued,
            delta.completed,
            delta.hits,
            delta.in_flight_hits,
            delta.wasted,
            delta.errors,
            delta.hit_rate() * 100.0,
            delta.bytes_saved,
            delta.physical_read_bytes,
            physical.routed_source_bytes,
            total_physical_routed,
            delta.canceled,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_v4_b2_generate_arm<'module>(
    spec: &'static v4_spec::V4Spec,
    context: &std::sync::Arc<CudaContext>,
    module: &'module kernels::LoadedModule,
    stream: &std::sync::Arc<CudaStream>,
    flash_cublas: Option<&FlashCublasSession>,
    model_dir: &std::path::Path,
    final_weights: Option<&v4_state::FinalHeadWeights>,
    flash_final_head_gpu: Option<&FlashDsparkFinalHeadGpuWorkspace>,
    scratch: &mut DeviceBuffer<u16>,
    resident: &mut Vec<Option<B2RawRuntime>>,
    routed_slot_scratch: &mut RoutedSlotScratch<'module>,
    flash_resources: &mut FlashRunResources<'module>,
    vram_headroom_bytes: usize,
    prompt_ids: Vec<i64>,
    greedy_steps: usize,
    forward_tokens: usize,
    record_final_head_loader: bool,
    capture_layer_trace: bool,
    parity_stop_after_layer: Option<&FlashParityStopAfterLayer>,
    cancel_token: &std::sync::Arc<std::sync::atomic::AtomicBool>,
    on_generated: &mut dyn FnMut(i64, Option<GreedyStopReason>) -> Result<(), Box<dyn Error>>,
) -> Result<B2GenerateArm, Box<dyn Error>> {
    let mut cleanup = RunCleanupGuard::new(flash_resources);

    let wo_a_elements = spec
        .q_heads
        .checked_mul(spec.q_head_dim)
        .and_then(|value| value.checked_mul(spec.o_lora_rank))
        .ok_or("row-set wo_a scratch size overflow")?;
    if scratch.len() != wo_a_elements {
        return Err(format!(
            "{} row-set wo_a scratch has {} elements, expected {wo_a_elements}",
            spec.name,
            scratch.len()
        )
        .into());
    }
    let mut request = B2GenerateRequest {
        input_ids: prompt_ids.clone(),
        prompt_ids,
        position: 0,
        persistent: v4_state::V4SerialPersistentState::new_for_spec(spec, forward_tokens, 1)?,
        hidden: Vec::new(),
        generated_ids: Vec::with_capacity(greedy_steps),
        stop_reason: None,
        tokens: Vec::with_capacity(forward_tokens),
        finals: Vec::with_capacity(greedy_steps),
        physical: B2RequestPhysical::default(),
        flash_b1_phase: FlashB1PhaseTiming::default(),
    };
    let mut active = true;
    let mut physical = B2Physical::default();
    if record_final_head_loader {
        let final_weights = final_weights.ok_or("row-set generation needs final head weights")?;
        request
            .physical
            .record_final_head_source_bytes(final_weights.loader_source_bytes)?;
        physical.record_final_head_source_bytes(final_weights.loader_source_bytes)?;
        if let Some(bf16_head) = cleanup.res.bf16_final_head.as_ref() {
            request
                .physical
                .record_final_head_source_bytes(bf16_head.head_source_bytes)?;
            physical.record_final_head_source_bytes(bf16_head.head_source_bytes)?;
        }
    }
    let mut peak_device_bytes = device_used_bytes()?;
    let request_started = std::time::Instant::now();
    let flash_b1_profile = spec == &v4_spec::FLASH_0731;
    let final_head_arm = flash_final_head_arm(spec)?;
    let router_linear_arm = flash_router_linear_arm(spec)?;
    let fp4_accum_arm = flash_fp4_accum_arm(spec)?;
    if resident.len() != spec.layers {
        *resident = (0..spec.layers).map(|_| None).collect();
    }
    let already_resident_bytes: usize = resident
        .iter()
        .flatten()
        .map(|entry| entry.raw.resident_bytes)
        .sum();
    let all_layers_resident = resident.iter().all(Option::is_some);
    let resident_budget_bytes = if all_layers_resident {
        already_resident_bytes
    } else {
        flash_b1_resident_budget_bytes_with_existing(
            spec,
            1,
            already_resident_bytes,
            vram_headroom_bytes,
        )?
    };
    let resident_enabled = resident_budget_bytes > 0 || resident.iter().any(Option::is_some);
    let mut resident_bytes = already_resident_bytes;
    let mut resident_layer_count = resident.iter().filter(|slot| slot.is_some()).count();
    let mut fixed_residency_stabilized = resident_layer_count == spec.layers;
    let mut resident_hits = 0usize;
    let vram_stats_before = cleanup
        .res
        .vram_expert_cache
        .as_ref()
        .map(VramRoutedExpertCache::stats);
    let prefetch_stats_before = cleanup
        .res
        .expert_prefetch_pool
        .as_ref()
        .map(ExpertPrefetchPool::stats);
    let flash_b1_prefetch = flash_b1_prefetch_enabled(spec, 1)?;
    let flash_b1_prompt_chunk = flash_b1_prompt_chunk_enabled(spec, 1)?;
    let flash_b1_fixed_slot = !resident_enabled && flash_b1_fixed_slot_enabled(spec, 1)?;
    let routed_fanout = routed_fanout_enabled()?;
    let batched_prefill_on = flash_batched_prefill_enabled()?;
    let diagnostics_disabled = parity_stop_after_layer.is_none()
        && std::env::var_os("COLIBRI_V4_FLASH_PARITY_DUMP_DIR").is_none()
        && std::env::var_os("COLIBRI_V4_FLASH_ROUTER_TRACE_DUMP_DIR").is_none()
        && std::env::var_os("COLIBRI_V4_AUDIT_LAYER").is_none()
        && std::env::var_os("COLIBRI_V4_WAVEFRONT_ATTENTION_BENCH").is_none();
    let single_row_fast_eligible = spec == &v4_spec::FLASH_0731
        && flash_b1_prefetch
        && routed_fanout
        && fp4_accum_arm.uses_raw_fp8()
        && diagnostics_disabled
        && cleanup.res.attention_device_scratch.is_some()
        && cleanup.res.ffn_device_scratch.is_some();
    let batched_prefill_fast_eligible = single_row_fast_eligible
        && batched_prefill_on
        && fp4_accum_arm == FlashFp4AccumArm::Block32;
    let layer_count = parity_stop_after_layer
        .map(|stop| {
            stop.layer
                .checked_add(1)
                .ok_or("Flash parity stop layer overflow")
        })
        .transpose()?
        .unwrap_or(spec.layers);
    if layer_count == 0 || layer_count > spec.layers {
        return Err("Flash parity stop layer is outside the model depth".into());
    }
    let host_cache = std::sync::Arc::new(std::sync::Mutex::new(
        fixed_host_cache::FixedHostCache::from_env(spec.layers)?,
    ));
    let mut fixed_layer_slot = fixed_layer_slot::FixedLayerSlot::new();
    let compute_state_digests =
        capture_layer_trace || std::env::var_os("COLIBRI_V4_FLASH_SERVE_PHASE_JSONL").is_some();

    let exact_prefix_hit = apply_prefix_kv_cache_lookup(
        spec,
        cleanup.res,
        &mut request,
        &mut physical,
        &mut active,
        forward_tokens,
        greedy_steps,
        flash_b1_profile,
        single_row_fast_eligible,
        final_head_arm,
        final_weights,
        flash_final_head_gpu,
        parity_stop_after_layer,
        on_generated,
    )?;
    let mut ran_any_layer = false;
    let mut gpu_kv_touched_all_layers = true;

    while active {
        if cancel_token.load(std::sync::atomic::Ordering::Acquire) {
            return Err(Box::new(FlashServeCancelled));
        }
        ran_any_layer = true;
        if let Some(dkv) = cleanup.res.device_model_kv.as_mut() {
            // Mark GPU KV dirty before mutating layers so any error/cancellation
            // forces a clean reset on the next request.
            dkv.mark_dirty();
        }
        let chunk =
            b2_prompt_chunk_span(flash_b1_prompt_chunk, MAX_BATCHED_PREFILL_CHUNK, &request);
        if parity_stop_after_layer.is_some() && chunk != 1 {
            return Err("Flash parity stop requires one position per layer pass".into());
        }
        let token_ids =
            (0..chunk)
                .map(|offset| {
                    let absolute = request
                        .position
                        .checked_add(offset)
                        .ok_or("B2 token position overflow")?;
                    request.input_ids.get(absolute).copied().ok_or_else(|| {
                        "B2 request has no input token at its active position".into()
                    })
                })
                .collect::<Result<Vec<i64>, Box<dyn Error>>>()?;
        let mut hidden_rows: Vec<Vec<u16>> = Vec::with_capacity(chunk);
        for &token_id in &token_ids {
            let (hidden, initial_state_source_bytes) =
                if let Some(reader) = cleanup.res.embed_reader.as_ref() {
                    reader.read_initial_hidden(token_id)?
                } else {
                    prepare_b2_initial_hidden_with_source_bytes_for(spec, model_dir, token_id)?
                };
            request
                .physical
                .record_initial_state_source_bytes(initial_state_source_bytes)?;
            physical.record_initial_state_source_bytes(initial_state_source_bytes)?;
            hidden_rows.push(hidden);
        }
        if chunk > 1
            && batched_prefill_fast_eligible
            && cleanup
                .res
                .batched_ffn_scratch
                .as_ref()
                .is_none_or(|s| s.rows != chunk)
        {
            if cleanup.res.batched_ffn_scratch.is_some() {
                // Drain stream and free old batched scratch BEFORE allocating
                // the new chunk size so we never pay a 2x transient VRAM peak.
                stream.synchronize()?;
                cleanup.res.batched_ffn_scratch = None;
            }
            cleanup.res.batched_ffn_scratch = Some(FfnDeviceScratch::new(stream, spec, chunk)?);
            peak_device_bytes = peak_device_bytes.max(device_used_bytes()?);
        }
        let pre_hash_ids = if chunk == 1 && single_row_fast_eligible {
            prefetch_initial_hash_layers(
                spec,
                layer_count,
                resident,
                cleanup.res,
                &token_ids,
                cancel_token,
            )?
        } else {
            [None, None, None]
        };
        let mut digests: Vec<Vec<B2LayerDigest>> = (0..chunk)
            .map(|_| Vec::with_capacity(spec.layers))
            .collect();
        let token_started = std::time::Instant::now();
        std::thread::scope(|scope| -> Result<(), Box<dyn Error>> {
            let mut prefetched_next: Option<fixed_host_cache::ResidentPrefetch<'_>> = None;
            for layer in 0..layer_count {
                if cancel_token.load(std::sync::atomic::Ordering::Acquire) {
                    if let Some(task) = prefetched_next.take() {
                        let _ = task.worker.join();
                    }
                    return Err(Box::new(FlashServeCancelled));
                }
                let layer_started = std::time::Instant::now();
                let (before_and_cur, after_cur) = resident.split_at_mut(layer + 1);
                let resident_slot = &mut before_and_cur[layer];
                let next_resident = after_cur.first().and_then(Option::as_ref);

                let mut from_prefetch = false;
                let mut from_resident = false;
                let loaded = if resident_enabled && resident_slot.is_some() {
                    from_resident = true;
                    resident_hits += 1;
                    let mut entry = resident_slot
                        .take()
                        .ok_or("resident fixed layer disappeared")?;
                    // Nothing was read or copied on this visit; the fill pass
                    // already charged those bytes to the ledger.
                    entry.fixed_source_bytes = 0;
                    entry.fixed_h2d_bytes = 0;
                    entry.fixed = FixedLoadTelemetry {
                        cache_status: "resident_hit",
                        ..FixedLoadTelemetry::default()
                    };
                    entry
                } else if let Some(task) = prefetched_next.take() {
                    from_prefetch = true;
                    let scheduled_layer = task.layer;
                    let join_entered_ns = timeline_elapsed_ns(request_started);
                    let prefetched = task
                        .worker
                        .join()
                        .map_err(|_| "Flash B1 fixed prefetch worker panicked")?;
                    let window_join_ns =
                        timeline_elapsed_ns(request_started).saturating_sub(join_entered_ns);
                    let prefetched =
                        flash_b1_prefetch_worker_result(layer, scheduled_layer, prefetched)?;
                    if prefetched.layer != layer {
                        return Err(
                            "Flash B1 fixed prefetch worker returned the wrong layer".into()
                        );
                    }
                    let window_worker_ns = prefetched
                        .worker_end_ns
                        .saturating_sub(prefetched.worker_start_ns);
                    let window_worker_ready = prefetched.worker_end_ns <= join_entered_ns;
                    let mut loaded = load_flash_b1_layer_from_host(
                        spec,
                        model_dir,
                        layer,
                        prefetched.host,
                        prefetched.telemetry,
                        stream,
                        request_started,
                        flash_b1_fixed_slot.then_some(&mut fixed_layer_slot),
                    )?;
                    if loaded.fixed.cache_status != "host_resident_hit" {
                        loaded.fixed.cache_status = "prefetched_host";
                    }
                    loaded.fixed.window_join_ns = window_join_ns;
                    loaded.fixed.window_worker_ns = window_worker_ns;
                    loaded.fixed.window_worker_ready = window_worker_ready;
                    loaded
                } else {
                    let (host, telemetry) = fixed_host_cache::resolve_host_layer(
                        spec,
                        model_dir,
                        layer,
                        host_cache.as_ref(),
                    )?;
                    load_flash_b1_layer_from_host(
                        spec,
                        model_dir,
                        layer,
                        host,
                        telemetry,
                        stream,
                        request_started,
                        flash_b1_fixed_slot.then_some(&mut fixed_layer_slot),
                    )?
                };

                // Immediately wrap `loaded` in `ActiveLayerGuard` so EVERY `?`
                // below (and any unwind) restores `resident[layer]` and `scratch`.
                let mut layer_guard =
                    ActiveLayerGuard::new(resident_slot, scratch, stream, loaded, from_resident);

                if flash_b1_prefetch
                    && let Some(next_layer) = flash_b1_prefetch_next_layer(layer, layer_count)?
                {
                    let next_is_resident = resident_enabled && next_resident.is_some();
                    if !next_is_resident {
                        let worker_root = model_dir.to_owned();
                        let worker_cache = host_cache.clone();
                        let worker_started = timeline_elapsed_ns(request_started);
                        let spawn_started_ns = timeline_elapsed_ns(request_started);
                        let worker = scope.spawn(move || {
                            let (host, telemetry) = fixed_host_cache::resolve_host_layer(
                                spec,
                                &worker_root,
                                next_layer,
                                worker_cache.as_ref(),
                            )
                            .map_err(|error| error.to_string())?;
                            let worker_ended = timeline_elapsed_ns(request_started);
                            Ok(fixed_host_cache::ResidentPrefetched {
                                layer: next_layer,
                                host,
                                telemetry,
                                worker_start_ns: worker_started,
                                worker_end_ns: worker_ended,
                            })
                        });
                        prefetched_next = Some(fixed_host_cache::ResidentPrefetch {
                            layer: next_layer,
                            worker,
                        });
                        layer_guard.loaded_mut().fixed.window_spawn_ns =
                            timeline_elapsed_ns(request_started).saturating_sub(spawn_started_ns);
                    }
                }
                let fixed_prepare_ns =
                    u64::try_from(layer_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                if from_prefetch {
                    let fixed = &mut layer_guard.loaded_mut().fixed;
                    fixed.window_residual_ns = fixed_prepare_ns
                        .saturating_sub(fixed.window_join_ns)
                        .saturating_sub(fixed.fixed_h2d_ns)
                        .saturating_sub(fixed.window_spawn_ns);
                }
                let will_be_resident = from_resident
                    || (resident_enabled
                        && resident_bytes
                            .saturating_add(layer_guard.loaded().raw.resident_bytes)
                            .saturating_add(layer_gate_f32_extra_bytes(
                                spec,
                                router_linear_arm,
                                &layer_guard.loaded().raw,
                            ))
                            <= resident_budget_bytes);
                if will_be_resident {
                    ensure_layer_gate_f32(
                        spec,
                        router_linear_arm,
                        module,
                        stream,
                        &mut layer_guard.loaded_mut().raw,
                    )?;
                }
                let hash_ids = if layer < spec.hash_layers {
                    if let Some(cached_ids) = pre_hash_ids.get(layer).and_then(|opt| opt.as_ref()) {
                        cached_ids.clone()
                    } else {
                        read_v4_hash_rows_for(
                            spec,
                            &layer_guard.loaded().raw.runtime.expert_shard,
                            &format!("layers.{layer}.ffn.gate.tid2eid"),
                            &token_ids,
                        )?
                    }
                } else {
                    Vec::new()
                };
                let hash_router = layer_guard.loaded().raw.runtime.weights.hash_router;
                let router_rows = (0..chunk)
                    .map(|row| b2_router_metadata_row(hash_router, &hash_ids, row, chunk))
                    .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
                physical.fixed_source_bytes += layer_guard.loaded().fixed_source_bytes;
                physical.fixed_h2d_bytes += layer_guard.loaded().fixed_h2d_bytes;
                for row in &router_rows {
                    physical.record_request_router_metadata(hash_router, row)?;
                }
                let vram_alloc_before = cleanup
                    .res
                    .vram_expert_cache
                    .as_ref()
                    .map_or(0, VramRoutedExpertCache::allocated_slots);
                if !from_resident {
                    peak_device_bytes = peak_device_bytes.max(device_used_bytes()?);
                }
                let wo_a_decode_launch_ns = layer_guard.decode_and_swap_wo_a(module)?;

                if let Some(vram_cache) = cleanup.res.vram_expert_cache.as_mut() {
                    let effective_resident_layers =
                        resident_layer_count + usize::from(!from_resident && will_be_resident);
                    let effective_resident_bytes =
                        resident_bytes.saturating_add(if !from_resident && will_be_resident {
                            layer_guard.loaded().raw.resident_bytes
                        } else {
                            0
                        });
                    let reserve = compute_vram_cache_reserve(
                        spec,
                        resident_enabled,
                        fixed_residency_stabilized,
                        resident_budget_bytes,
                        effective_resident_layers,
                        effective_resident_bytes,
                        cleanup.res.batched_ffn_scratch.as_ref().map(|s| s.rows),
                        batched_prefill_fast_eligible,
                        routed_slot_scratch.has_fanout_lanes(spec.experts_per_token),
                    );
                    vram_cache.set_reserve_bytes(reserve);
                }

                let mut flash_stage = None;
                let raw_runtime = &layer_guard.loaded().raw;
                if chunk > 1
                    && batched_prefill_fast_eligible
                    && cleanup.res.attention_device_scratch.is_some()
                    && cleanup.res.batched_ffn_scratch.is_some()
                {
                    let (next_rows, layer_digests, stage) = step_flash_chunk_layer_batched(
                        context,
                        module,
                        stream,
                        flash_cublas,
                        &raw_runtime.runtime,
                        raw_runtime.gate_f32.as_ref(),
                        &hash_ids,
                        &hidden_rows,
                        request.position,
                        &mut request.persistent,
                        cleanup.res.compressor_scratch.as_mut(),
                        routed_slot_scratch,
                        cleanup
                            .res
                            .attention_device_scratch
                            .as_mut()
                            .expect("checked"),
                        cleanup
                            .res
                            .device_model_kv
                            .as_mut()
                            .and_then(|kv| kv.layer_mut(layer)),
                        cleanup.res.batched_ffn_scratch.as_mut().expect("checked"),
                        cleanup.res.vram_expert_cache.as_mut(),
                        compute_state_digests,
                        cancel_token,
                    )?;
                    physical.routed_source_bytes += stage.routed_source_bytes;
                    physical.routed_h2d_bytes += stage.routed_h2d_bytes;
                    hidden_rows = next_rows;
                    for (offset, digest) in layer_digests.into_iter().enumerate() {
                        digests[offset].push(digest);
                    }
                    if flash_b1_profile {
                        flash_stage = Some(stage);
                    }
                } else if chunk == 1
                    && single_row_fast_eligible
                    && cleanup.res.attention_device_scratch.is_some()
                    && cleanup.res.ffn_device_scratch.is_some()
                {
                    let next_layer_prefetch = build_next_layer_prefetch_target(
                        spec,
                        layer,
                        layer_count,
                        next_resident,
                        &pre_hash_ids,
                    );
                    let (next, digest, stage) = step_flash_layer_device_fast(
                        context,
                        module,
                        stream,
                        flash_cublas,
                        &raw_runtime.runtime,
                        raw_runtime.gate_f32.as_ref(),
                        router_rows[0],
                        &hidden_rows[0],
                        request.position,
                        &mut request.persistent,
                        cleanup.res.compressor_scratch.as_mut(),
                        routed_slot_scratch,
                        cleanup
                            .res
                            .attention_device_scratch
                            .as_mut()
                            .expect("checked"),
                        cleanup
                            .res
                            .device_model_kv
                            .as_mut()
                            .and_then(|kv| kv.layer_mut(layer)),
                        cleanup.res.ffn_device_scratch.as_mut().expect("checked"),
                        cleanup.res.vram_expert_cache.as_mut(),
                        compute_state_digests,
                        next_layer_prefetch,
                        cleanup.res.expert_prefetch_pool.as_ref(),
                        cancel_token,
                    )?;
                    physical.routed_source_bytes += stage.routed_source_bytes;
                    physical.routed_h2d_bytes += stage.routed_h2d_bytes;
                    hidden_rows[0] = next;
                    digests[0].push(digest);
                    if flash_b1_profile {
                        flash_stage = Some(stage);
                    }
                } else {
                    // Fallback / parity / non-fanout path does not update `device_model_kv`.
                    gpu_kv_touched_all_layers = false;
                    for offset in 0..chunk {
                        let absolute = request
                            .position
                            .checked_add(offset)
                            .ok_or("B2 token position overflow")?;
                        let (next, digest, stage) = step_b2_layer(
                            context,
                            module,
                            stream,
                            flash_cublas,
                            &raw_runtime.runtime,
                            router_rows[offset],
                            &hidden_rows[offset],
                            token_ids[offset],
                            absolute,
                            &mut request.persistent,
                            cleanup.res.compressor_scratch.as_mut(),
                            Some(routed_slot_scratch),
                            cleanup.res.attention_device_scratch.as_mut(),
                        )?;
                        physical.routed_source_bytes += stage.routed_source_bytes;
                        physical.routed_h2d_bytes += stage.routed_h2d_bytes;
                        hidden_rows[offset] = next;
                        digests[offset].push(digest);
                        if flash_b1_profile {
                            match flash_stage.as_mut() {
                                Some(accumulated) => *accumulated += stage,
                                None => flash_stage = Some(stage),
                            }
                        }
                    }
                }

                // Layer execution succeeded and synchronized `stream`: unswap `wo_a`
                // while `layer_guard` still protects `resident[layer]` across
                // fallible telemetry checks below.
                layer_guard.unswap_wo_a();
                if let Some(stage) = flash_stage.as_ref() {
                    let layer_outer_ns =
                        u64::try_from(layer_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    let profile = flash_b1_layer_phase_profile_json(
                        layer,
                        layer_outer_ns,
                        fixed_prepare_ns,
                        &layer_guard.loaded().fixed,
                        wo_a_decode_launch_ns,
                        stage,
                        chunk,
                    )?;
                    let timing = &mut request.flash_b1_phase;
                    timing.layer_outer_ns = timing
                        .layer_outer_ns
                        .checked_add(layer_outer_ns)
                        .ok_or("Flash B1 layer outer timing overflow")?;
                    timing.layers.push(profile);
                }
                let vram_alloc_after = cleanup
                    .res
                    .vram_expert_cache
                    .as_ref()
                    .map_or(0, VramRoutedExpertCache::allocated_slots);
                if !from_resident || vram_alloc_after > vram_alloc_before {
                    peak_device_bytes = peak_device_bytes.max(device_used_bytes()?);
                }
                layer_guard.finish(
                    resident_enabled,
                    resident_budget_bytes,
                    &mut resident_bytes,
                    &mut resident_layer_count,
                    flash_b1_fixed_slot,
                    &mut fixed_layer_slot,
                );
            }
            if prefetched_next.is_some() {
                return Err("Flash B1 fixed prefetch left an unconsumed host slot".into());
            }
            Ok(())
        })?;
        peak_device_bytes = peak_device_bytes.max(device_used_bytes()?);
        if !fixed_residency_stabilized && layer_count == spec.layers {
            fixed_residency_stabilized = true;
            if let Some(vram_cache) = cleanup.res.vram_expert_cache.as_mut() {
                let post_reserve = compute_vram_cache_reserve(
                    spec,
                    resident_enabled,
                    true,
                    resident_budget_bytes,
                    resident_layer_count,
                    resident_bytes,
                    cleanup.res.batched_ffn_scratch.as_ref().map(|s| s.rows),
                    batched_prefill_fast_eligible,
                    routed_slot_scratch.has_fanout_lanes(spec.experts_per_token),
                );
                vram_cache
                    .refresh_max_slots_from_live_vram(device_available_bytes()?, post_reserve);
            }
        }
        if let Some(stop) = parity_stop_after_layer {
            let elapsed_ns = u64::try_from(token_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let phase_profile = flash_b1_profile
                .then(|| flash_b1_request_phase_profile_json(&request.flash_b1_phase, elapsed_ns))
                .transpose()?;
            let path = write_flash_parity_stop(stop, spec, &digests[0], phase_profile.as_ref())?;
            return Err(Box::new(FlashParityStopped { path }));
        }
        let elapsed_ns = u64::try_from(token_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        for offset in 0..chunk {
            let token_id = token_ids[offset];
            if digests[offset].len() != spec.layers {
                return Err(format!(
                    "{} row-set request committed fewer than {} layers",
                    spec.name, spec.layers
                )
                .into());
            }
            let input_kind = if request.position < request.prompt_ids.len() {
                "prompt"
            } else {
                "generated"
            };
            let ordered_layer_digest_sha256 =
                B2LayerDigest::ordered_chain_sha256(&digests[offset])?;
            request.hidden = std::mem::take(&mut hidden_rows[offset]);
            request.tokens.push(serde_json::json!({
                "token_position": request.position,
                "input_id": token_id,
                "input_kind": input_kind,
                "e2e_ns": elapsed_ns,
                "hidden_bf16_digest": format!("{:016x}", fnv1a_u16(&request.hidden)),
                "ordered_layer_digest_sha256": ordered_layer_digest_sha256,
                "layers": if capture_layer_trace {
                    digests[offset].iter().map(B2LayerDigest::json).collect::<Vec<_>>()
                } else {
                    Vec::new()
                },
            }));
            if spec == &v4_spec::FLASH_0731
                && !exact_prefix_hit
                && request.position + 1 == request.prompt_ids.len()
                && cleanup.res.prefix_cache.is_enabled()
            {
                cleanup.res.prefix_cache.insert(
                    request.prompt_ids.clone(),
                    request.persistent.clone(),
                    request.hidden.clone(),
                );
            }
            if b1_needs_final_head(request.prompt_ids.len(), request.position) {
                run_flash_final_head_decision(
                    token_id,
                    input_kind,
                    greedy_steps,
                    flash_b1_profile,
                    final_head_arm,
                    final_weights,
                    flash_final_head_gpu,
                    cleanup.res.bf16_final_head.as_mut(),
                    &mut request,
                    &mut physical,
                    &mut active,
                    on_generated,
                )?;
            }
            request.position = request
                .position
                .checked_add(1)
                .ok_or("B2 token position overflow")?;
        }
    }
    if request.stop_reason.is_none() {
        return Err("B2 greedy generation ended without a stop reason".into());
    }
    if spec == &v4_spec::FLASH_0731
        && request.position > 0
        && request.position <= request.input_ids.len()
    {
        if ran_any_layer
            && gpu_kv_touched_all_layers
            && let Some(dkv) = cleanup.res.device_model_kv.as_mut()
        {
            dkv.mark_resident_clean(request.input_ids[..request.position].to_vec());
        }
        if request.position > request.prompt_ids.len() && cleanup.res.prefix_cache.is_enabled() {
            cleanup.res.prefix_cache.insert(
                request.input_ids[..request.position].to_vec(),
                request.persistent.clone(),
                request.hidden.clone(),
            );
        }
    }
    let duration_ns = u64::try_from(request_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    // Drain prefetch pool before printing summary so completed/wasted/physical
    // NVMe read counters reflect all background IO from this request.
    cleanup.drain_prefetch();
    log_run_telemetry_summary(
        resident_enabled,
        resident,
        resident_hits,
        cleanup.res,
        &physical,
        vram_stats_before,
        prefetch_stats_before,
    );
    peak_device_bytes = peak_device_bytes.max(device_used_bytes()?);
    cleanup.succeeded = true;
    Ok(B2GenerateArm {
        request,
        physical,
        duration_ns,
        peak_device_bytes,
    })
}

pub(crate) fn run_real_v4_flash_base(
    context: &std::sync::Arc<CudaContext>,
    module: &kernels::LoadedModule,
    stream: &std::sync::Arc<CudaStream>,
) -> Result<(), Box<dyn Error>> {
    let spec = &v4_spec::FLASH_0731;
    let mhc_linear_arm = flash_mhc_linear_arm(spec)?;
    let router_linear_arm = flash_router_linear_arm(spec)?;
    let router_score_arm = flash_router_score_arm(spec)?;
    let fp4_accum_arm = flash_fp4_accum_arm(spec)?;
    let final_head_arm = flash_final_head_arm(spec)?;
    let flash_cublas = (mhc_linear_arm == FlashMhcLinearArm::Cublas
        || router_linear_arm == FlashMhcLinearArm::Cublas)
        .then(|| FlashCublasSession::new(stream))
        .transpose()?;
    let cublas = flash_cublas.as_ref().map(|session| &session.cublas);
    let mhc_cublas = (mhc_linear_arm == FlashMhcLinearArm::Cublas)
        .then(|| flash_mhc_cublas_provenance(cublas.ok_or("Flash mHC provenance session missing")?))
        .transpose()?;
    let router_cublas = (router_linear_arm == FlashMhcLinearArm::Cublas)
        .then(|| {
            flash_router_cublas_provenance(cublas.ok_or("Flash router provenance session missing")?)
        })
        .transpose()?;
    let token_ids_env = "COLIBRI_V4_FLASH_TOKEN_IDS";
    let [prompt_ids] = parse_b2_generate_token_ids_for::<1>(
        spec,
        &std::env::var(token_ids_env)
            .map_err(|_| format!("set {token_ids_env}='<comma-separated ids>'"))?,
        token_ids_env,
    )?;
    let greedy_steps = std::env::var("COLIBRI_V4_GREEDY_STEPS")
        .map_err(|_| "set COLIBRI_V4_GREEDY_STEPS for Flash-0731 generation")?
        .parse::<usize>()?;
    let parity_stop = flash_parity_stop_after_layer(spec)?;
    let model_dir = v4_model_dir_for(spec)?;
    let final_weights = parity_stop
        .is_none()
        .then(|| v4_state::load_final_head_for(spec, &model_dir))
        .transpose()?;
    let flash_final_head_gpu = match final_head_arm {
        FlashFinalHeadArm::Cpu | FlashFinalHeadArm::GpuBf16 => None,
        FlashFinalHeadArm::GpuExact => Some(FlashDsparkFinalHeadGpuWorkspace::new_on_context(
            context,
            stream,
            final_weights
                .as_ref()
                .ok_or("Flash GPU exact final head requires final-head weights")?,
        )?),
    };
    let wo_a_elements = spec.q_heads * spec.q_head_dim * spec.o_lora_rank;
    let mut scratch = DeviceBuffer::<u16>::zeroed(stream, wo_a_elements)?;
    let mut resident = Vec::new();
    let mut routed_slot_scratch = RoutedSlotScratch::new();
    let planned_fixed_bytes = FlashVramBudget::estimate_fixed_resident_bytes(spec)?;
    let planned_final_head_bytes = match final_head_arm {
        FlashFinalHeadArm::GpuBf16 if final_weights.is_some() => {
            FlashVramBudget::estimate_final_head_bytes(spec, final_head_arm)
        }
        _ => 0,
    };
    let vram_budget = FlashVramBudget::plan_from_device(
        spec,
        planned_fixed_bytes,
        planned_final_head_bytes,
        FLASH_RUNTIME_SCRATCH_ESTIMATE_BYTES,
    )?;
    let [forward_tokens] = validate_b2_generate_inputs_with_max_context::<1>(
        std::array::from_ref(&prompt_ids),
        greedy_steps,
        vram_budget.effective_max_context,
    )?;
    let cli_kv_context = forward_tokens.max(v4_state::KV_WINDOW);
    let mut flash_resources = FlashRunResources::new_for_context(
        spec,
        context,
        module,
        stream,
        flash_cublas.as_ref(),
        &model_dir,
        final_weights.as_ref(),
        final_head_arm,
        false,
        cli_kv_context,
        vram_budget.safety_headroom_bytes,
    )?;
    let initial_cli_reserve = planned_fixed_bytes
        .saturating_add(FIXED_SWAP_RESERVE_BYTES)
        .saturating_add(BATCHED_FFN_RESERVE_BYTES)
        .saturating_add(FANOUT_LANES_RESERVE_BYTES);
    flash_resources.init_vram_expert_cache(context, spec, &vram_budget, initial_cli_reserve);
    let final_head_label = flash_resources.final_head_label(final_head_arm);
    let cancel_token = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let arm = match run_v4_b2_generate_arm(
        spec,
        context,
        module,
        stream,
        flash_cublas.as_ref(),
        &model_dir,
        final_weights.as_ref(),
        flash_final_head_gpu.as_ref(),
        &mut scratch,
        &mut resident,
        &mut routed_slot_scratch,
        &mut flash_resources,
        vram_budget.safety_headroom_bytes,
        prompt_ids,
        greedy_steps,
        forward_tokens,
        parity_stop.is_none(),
        true,
        parity_stop.as_ref(),
        &cancel_token,
        &mut |_, _| Ok(()),
    ) {
        Ok(arm) => arm,
        Err(error) if error.downcast_ref::<FlashParityStopped>().is_some() => return Ok(()),
        Err(error) => return Err(error),
    };
    let result_path = std::env::var_os("COLIBRI_V4_RESULT_JSONL")
        .map(std::path::PathBuf::from)
        .ok_or("set COLIBRI_V4_RESULT_JSONL")?;
    let mut result = PendingResultFile::reserve(result_path)?;
    let phase_profile =
        flash_b1_request_phase_profile_json(&arm.request.flash_b1_phase, arm.duration_ns)?;
    let vram_expert_cache_json = flash_resources
        .vram_expert_cache
        .as_ref()
        .map(|cache| cache.summary_json(cache.stats()))
        .unwrap_or_else(disabled_vram_expert_cache_json);
    let prefetch_delta = flash_resources
        .expert_prefetch_pool
        .as_ref()
        .map(ExpertPrefetchPool::stats);
    let cross_layer_prefetch_json = cross_layer_prefetch_summary_json(
        flash_resources.expert_prefetch_pool.as_ref(),
        prefetch_delta,
    );
    let cross_layer_prefetch_mode = flash_resources.prefetch_mode_name();
    writeln!(
        result.file_mut(),
        "{}",
        serde_json::json!({
            "event": "run",
            "schema": "colibri-deepseek-v4-flash-0731-base-v1",
            "implementation": "rust-cuda",
            "profile": spec.name,
            "model_revision": spec.revision,
            "model_dir": model_dir,
            "layers": spec.layers,
            "hidden_size": spec.hidden,
            "attention_heads": spec.q_heads,
            "routed_experts": spec.routed_experts,
            "experts_per_token": spec.experts_per_token,
            "generation_mode": "id_only_greedy_argmax",
            "execution": "base_only_no_speculation",
            "base_only_no_speculation": spec.base_only_no_speculation,
            "dspark": "disabled",
            "mhc_linear": {
                "arm": mhc_linear_arm.name(),
                "cublas": mhc_cublas,
            },
            "router_linear": {
                "arm": router_linear_arm.name(),
                "cublas": router_cublas,
            },
            "router_score": flash_router_score_provenance(router_score_arm),
            "fp4_accum": fp4_accum_arm.name(),
            "greedy_steps": greedy_steps,
            "eos_token_id": V4_EOS_TOKEN_ID,
            "final_head": final_head_label,
            "qd4_lanes": 0,
            "raw_scratch_bytes": scratch.num_bytes(),
            "request_e2e_ns": arm.duration_ns,
            "vram_expert_cache": vram_expert_cache_json,
            "cross_layer_prefetch_mode": cross_layer_prefetch_mode,
            "cross_layer_prefetch": cross_layer_prefetch_json,
            "phase_profile": phase_profile,
            "physical": arm.physical.json_with_prefetch(prefetch_delta),
            "requests": [b2_generate_request_json(0, &arm.request)],
            "peak_device_used_bytes": arm.peak_device_bytes,
        })
    )?;
    result.commit()?;
    println!(
        "{{\"status\":\"PASS\",\"mode\":\"v4-flash-0731-base\",\"base_only_no_speculation\":true,\"dspark\":\"disabled\",\"result_jsonl\":{}}}",
        serde_json::to_string(result.path())?
    );
    Ok(())
}

#[derive(Debug)]
pub(crate) struct FlashServeCancelled;

impl std::fmt::Display for FlashServeCancelled {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("CANCELLED")
    }
}

impl Error for FlashServeCancelled {}

/// Opt-in per-request phase account for the Flash serve surface.
struct ServePhaseSink {
    file: Option<std::fs::File>,
}

impl ServePhaseSink {
    fn from_env() -> Result<Self, Box<dyn Error>> {
        let Some(path) = std::env::var_os("COLIBRI_V4_FLASH_SERVE_PHASE_JSONL") else {
            return Ok(Self { file: None });
        };
        let path = std::path::PathBuf::from(path);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)?;
        Ok(Self { file: Some(file) })
    }

    fn record(&mut self, value: &serde_json::Value) -> Result<(), Box<dyn Error>> {
        let Some(file) = self.file.as_mut() else {
            return Ok(());
        };
        serde_json::to_writer(&mut *file, value)?;
        std::io::Write::write_all(file, b"\n")?;
        std::io::Write::flush(file)?;
        Ok(())
    }

    fn is_enabled(&self) -> bool {
        self.file.is_some()
    }
}

pub(crate) fn run_real_v4_flash_serve(
    context: &std::sync::Arc<CudaContext>,
    module: &kernels::LoadedModule,
    stream: &std::sync::Arc<CudaStream>,
) -> Result<(), Box<dyn Error>> {
    use std::collections::VecDeque;
    use std::io::{BufReader, BufWriter};
    use std::sync::mpsc;

    let spec = &v4_spec::FLASH_0731;
    let model_dir = v4_model_dir_for(spec)?;
    let tokenizer = v4_tokenizer::V4Tokenizer::open(&model_dir)?;
    let final_weights = v4_state::load_final_head_for(spec, &model_dir)?;
    let final_head_arm = flash_final_head_arm(spec)?;
    let flash_final_head_gpu = match final_head_arm {
        FlashFinalHeadArm::Cpu | FlashFinalHeadArm::GpuBf16 => None,
        FlashFinalHeadArm::GpuExact => Some(FlashDsparkFinalHeadGpuWorkspace::new_on_context(
            context,
            stream,
            &final_weights,
        )?),
    };
    let wo_a_elements = spec.q_heads * spec.q_head_dim * spec.o_lora_rank;
    let mut scratch = DeviceBuffer::<u16>::zeroed(stream, wo_a_elements)?;
    let mut resident = Vec::new();
    let mut routed_slot_scratch = RoutedSlotScratch::new();
    let flash_cublas = (flash_mhc_linear_arm(spec)? == FlashMhcLinearArm::Cublas
        || flash_router_linear_arm(spec)? == FlashMhcLinearArm::Cublas)
        .then(|| FlashCublasSession::new(stream))
        .transpose()?;
    let planned_fixed_bytes = FlashVramBudget::estimate_fixed_resident_bytes(spec)?;
    let planned_final_head_bytes = match final_head_arm {
        FlashFinalHeadArm::GpuBf16 => {
            FlashVramBudget::estimate_final_head_bytes(spec, final_head_arm)
        }
        _ => 0,
    };
    let vram_budget = FlashVramBudget::plan_from_device(
        spec,
        planned_fixed_bytes,
        planned_final_head_bytes,
        FLASH_RUNTIME_SCRATCH_ESTIMATE_BYTES,
    )?;
    let effective_max_context = vram_budget.effective_max_context;
    let mut flash_resources = FlashRunResources::new_for_context(
        spec,
        context,
        module,
        stream,
        flash_cublas.as_ref(),
        &model_dir,
        Some(&final_weights),
        final_head_arm,
        true,
        effective_max_context,
        vram_budget.safety_headroom_bytes,
    )?;
    // Pre-fill the resident fixed-weight pool & warm worker threads BEFORE
    // signalling READY so Request #1 starts from warm VRAM.
    warmup_flash_serve_resident(
        spec,
        context,
        module,
        stream,
        &model_dir,
        &mut resident,
        &mut routed_slot_scratch,
        vram_budget.safety_headroom_bytes,
    )?;
    let all_layers_resident = resident.iter().all(Option::is_some);
    let fixed_swap_reserve = if all_layers_resident {
        0
    } else {
        FIXED_SWAP_RESERVE_BYTES
    };
    let unallocated_reserve =
        batched_ffn_remaining_reserve_bytes(spec, None, true).saturating_add(fixed_swap_reserve);
    let live_vram_budget = vram_budget
        .refresh_available_for_expert_cache(device_available_bytes()?, unallocated_reserve);
    flash_resources.init_vram_expert_cache(context, spec, &live_vram_budget, unallocated_reserve);
    let vram_cache_slots = flash_resources
        .vram_expert_cache
        .as_ref()
        .map_or(0, VramRoutedExpertCache::max_slots);
    let vram_cache_max_bytes = vram_cache_slots.saturating_mul(routed_expert_vram_slot_bytes(spec));
    eprintln!(
        "vram budget: effective_max_context={effective_max_context} (requested={}) kv_bytes={} attn_scratch_bytes={} headroom_bytes={} available_for_expert_cache_bytes={} vram_cache_slots={vram_cache_slots} vram_cache_max_bytes={vram_cache_max_bytes}",
        live_vram_budget.requested_max_context,
        flash_resources
            .device_model_kv
            .as_ref()
            .map_or(0, DeviceModelKvCache::num_bytes),
        flash_resources
            .attention_device_scratch
            .as_ref()
            .map_or(0, AttentionDeviceScratch::num_bytes),
        live_vram_budget.safety_headroom_bytes,
        live_vram_budget.available_for_vram_expert_cache_bytes,
    );

    let active_cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let active_request_id: std::sync::Arc<std::sync::Mutex<Option<String>>> =
        std::sync::Arc::new(std::sync::Mutex::new(None));
    let reader_cancel = std::sync::Arc::clone(&active_cancel);
    let reader_active_id = std::sync::Arc::clone(&active_request_id);
    let (command_tx, command_rx) = mpsc::channel::<Result<v4_serve::Command, String>>();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        let mut input = BufReader::new(stdin.lock());
        loop {
            match v4_serve::read_command(&mut input) {
                Ok(Some(command)) => {
                    if let v4_serve::Command::Cancel(ref cancel_id) = command
                        && let Ok(guard) = reader_active_id.lock()
                        && guard.as_deref() == Some(cancel_id.as_str())
                    {
                        reader_cancel.store(true, std::sync::atomic::Ordering::Release);
                    }
                    if command_tx.send(Ok(command)).is_err() {
                        return;
                    }
                }
                Ok(None) => return,
                Err(error) => {
                    let _ = command_tx.send(Err(error.to_string()));
                    return;
                }
            }
        }
    });

    let stdout = std::io::stdout();
    let mut output = BufWriter::new(stdout.lock());
    v4_serve::write_ready(&mut output)?;
    let mut phase_sink = ServePhaseSink::from_env()?;
    let mut pending = VecDeque::new();
    loop {
        let command = if let Some(command) = pending.pop_front() {
            command
        } else {
            match command_rx.recv() {
                Ok(command) => command,
                Err(_) => return Ok(()),
            }
        };
        let command = match command {
            Ok(command) => command,
            Err(message) => {
                v4_serve::write_error(&mut output, "0", &format!("PROTOCOL {message}"))?;
                return Ok(());
            }
        };
        let v4_serve::Command::Submit(submit) = command else {
            continue;
        };
        let request_id = submit.request_id.clone();
        let formatted = match v4_chat::format_messages_json_0731(
            &submit.payload,
            v4_chat::ThinkingMode::Chat,
        ) {
            Ok(formatted) => formatted,
            Err(message) => {
                v4_serve::write_error(&mut output, &request_id, &format!("PROMPT {message}"))?;
                continue;
            }
        };
        let prompt_ids = match tokenizer.encode_raw(&formatted) {
            Ok(ids) => ids,
            Err(error) => {
                v4_serve::write_error(&mut output, &request_id, &format!("TOKENIZER {error}"))?;
                continue;
            }
        };
        if let Err(message) = v4_serve::validate_submit_with_max_context(
            &submit,
            prompt_ids.len(),
            effective_max_context,
        ) {
            v4_serve::write_error(&mut output, &request_id, &message)?;
            continue;
        }
        let forward_tokens = match greedy_forward_tokens(prompt_ids.len(), submit.max_tokens) {
            Ok(tokens) if tokens <= effective_max_context => tokens,
            Ok(tokens) => {
                v4_serve::write_error(
                    &mut output,
                    &request_id,
                    &format!("CONTEXT_EXCEEDED {tokens} {effective_max_context}"),
                )?;
                continue;
            }
            Err(error) => {
                v4_serve::write_error(&mut output, &request_id, &error.to_string())?;
                continue;
            }
        };

        let started = std::time::Instant::now();
        let mut boundaries = Vec::with_capacity(submit.max_tokens);
        let mut stream_decoder = IncrementalTokenDecoder::new();
        active_cancel.store(false, std::sync::atomic::Ordering::Release);
        {
            let mut guard = active_request_id.lock().unwrap();
            *guard = Some(request_id.clone());
        }
        let mut pre_cancelled = false;
        while let Ok(command) = command_rx.try_recv() {
            match command {
                Ok(v4_serve::Command::Cancel(cancel_id)) if cancel_id == request_id => {
                    pre_cancelled = true;
                }
                other => pending.push_back(other),
            }
        }
        if !pre_cancelled {
            let mut retained = VecDeque::with_capacity(pending.len());
            while let Some(command) = pending.pop_front() {
                match command {
                    Ok(v4_serve::Command::Cancel(cancel_id)) if cancel_id == request_id => {
                        pre_cancelled = true;
                    }
                    other => retained.push_back(other),
                }
            }
            pending = retained;
        }
        if pre_cancelled {
            active_cancel.store(true, std::sync::atomic::Ordering::Release);
        }
        let callback_cancel = std::sync::Arc::clone(&active_cancel);
        let mut on_generated =
            |token_id: i64, stop: Option<GreedyStopReason>| -> Result<(), Box<dyn Error>> {
                while let Ok(command) = command_rx.try_recv() {
                    match command {
                        Ok(v4_serve::Command::Cancel(cancel_id)) if cancel_id == request_id => {
                            callback_cancel.store(true, std::sync::atomic::Ordering::Release);
                            return Err(Box::new(FlashServeCancelled));
                        }
                        other => pending.push_back(other),
                    }
                }
                if callback_cancel.load(std::sync::atomic::Ordering::Acquire) {
                    return Err(Box::new(FlashServeCancelled));
                }
                boundaries.push(std::time::Instant::now());
                if stop == Some(GreedyStopReason::Eos) {
                    let tail = stream_decoder.flush(|ids| tokenizer.decode(ids))?;
                    if !tail.is_empty() {
                        v4_serve::write_data(&mut output, &request_id, tail.as_bytes())?;
                    }
                } else {
                    let mut delta = stream_decoder.push(token_id, |ids| tokenizer.decode(ids))?;
                    if stop.is_some() {
                        delta.push_str(&stream_decoder.flush(|ids| tokenizer.decode(ids))?);
                    }
                    if !delta.is_empty() {
                        v4_serve::write_data(&mut output, &request_id, delta.as_bytes())?;
                    }
                }
                Ok(())
            };
        let prefix_skipped_before = flash_resources.prefix_cache.skipped_tokens_total();
        let serve_vram_stats_before = flash_resources
            .vram_expert_cache
            .as_ref()
            .map(VramRoutedExpertCache::stats);
        let serve_prefetch_stats_before = flash_resources
            .expert_prefetch_pool
            .as_ref()
            .map(ExpertPrefetchPool::stats);
        let result = run_v4_b2_generate_arm(
            spec,
            context,
            module,
            stream,
            flash_cublas.as_ref(),
            &model_dir,
            Some(&final_weights),
            flash_final_head_gpu.as_ref(),
            &mut scratch,
            &mut resident,
            &mut routed_slot_scratch,
            &mut flash_resources,
            vram_budget.safety_headroom_bytes,
            prompt_ids.clone(),
            submit.max_tokens,
            forward_tokens,
            false,
            false,
            None,
            &active_cancel,
            &mut on_generated,
        );
        drop(on_generated);
        {
            let mut guard = active_request_id.lock().unwrap();
            *guard = None;
        }
        active_cancel.store(false, std::sync::atomic::Ordering::Release);
        // `RunCleanupGuard` inside `run_v4_b2_generate_arm` already drained
        // prefetch IO and marked GPU KV dirty on every error/cancel exit.
        let arm = match result {
            Ok(arm) => arm,
            Err(error) if error.downcast_ref::<FlashServeCancelled>().is_some() => {
                v4_serve::write_error(&mut output, &request_id, "CANCELLED")?;
                continue;
            }
            Err(error) => {
                v4_serve::write_error(&mut output, &request_id, &format!("ENGINE {error}"))?;
                continue;
            }
        };
        let request = &arm.request;
        let elapsed = started.elapsed().as_secs_f64();
        let completion_tokens = request.generated_ids.len();
        let tokens_per_second = completion_tokens as f64 / elapsed.max(f64::EPSILON);
        let ttft_ms = boundaries.first().map_or(elapsed * 1_000.0, |time| {
            time.duration_since(started).as_secs_f64() * 1_000.0
        });
        let itl_ms = if boundaries.len() < 2 {
            0.0
        } else {
            boundaries
                .last()
                .unwrap()
                .duration_since(boundaries[0])
                .as_secs_f64()
                * 1_000.0
                / (boundaries.len() - 1) as f64
        };
        let stop = request
            .stop_reason
            .ok_or("Flash serve request lacked stop reason")?;
        if flash_resources.prefix_cache.is_enabled() {
            eprintln!(
                "prefix kv cache summary: entries={} used_bytes={}/{} hits={} skipped_tokens_total={}",
                flash_resources.prefix_cache.len(),
                flash_resources.prefix_cache.used_bytes(),
                flash_resources.prefix_cache.max_bytes(),
                flash_resources.prefix_cache.hits(),
                flash_resources.prefix_cache.skipped_tokens_total(),
            );
        }
        let serve_vram_cache_json = match (
            flash_resources.vram_expert_cache.as_ref(),
            serve_vram_stats_before,
        ) {
            (Some(cache), Some(before)) => {
                let delta = cache.stats().delta_since(before);
                eprintln!(
                    "vram expert cache summary: vram_cache_slots={} allocated={} vram_hits={} vram_misses={} vram_hit_rate={:.1}% vram_bytes={}",
                    cache.max_slots(),
                    cache.allocated_slots(),
                    delta.hits,
                    delta.misses,
                    delta.hit_rate() * 100.0,
                    cache.vram_bytes(),
                );
                cache.summary_json(delta)
            }
            _ => disabled_vram_expert_cache_json(),
        };
        let serve_prefetch_delta = match (
            flash_resources.expert_prefetch_pool.as_ref(),
            serve_prefetch_stats_before,
        ) {
            (Some(pool), Some(before)) => Some(pool.stats().delta_since(before)),
            _ => None,
        };
        let serve_prefetch_json = cross_layer_prefetch_summary_json(
            flash_resources.expert_prefetch_pool.as_ref(),
            serve_prefetch_delta,
        );
        let serve_prefetch_mode = flash_resources.prefetch_mode_name();
        let cached_prompt_tokens = flash_resources
            .prefix_cache
            .skipped_tokens_total()
            .saturating_sub(prefix_skipped_before)
            .min(prompt_ids.len());
        if phase_sink.is_enabled() {
            let phase_profile =
                flash_b1_request_phase_profile_json(&arm.request.flash_b1_phase, arm.duration_ns)?;
            phase_sink.record(&serde_json::json!({
                "event": "serve_request",
                "schema": "colibri-deepseek-v4-flash-0731-base-v1",
                "implementation": "rust-cuda",
                "profile": spec.name,
                "model_revision": spec.revision,
                "model_dir": model_dir,
                "request_id": &request_id,
                "prompt_tokens": prompt_ids.len(),
                "completion_tokens": completion_tokens,
                "ttft_ms": ttft_ms,
                "itl_ms": itl_ms,
                "request_e2e_ns": arm.duration_ns,
                "peak_device_used_bytes": arm.peak_device_bytes,
                "effective_max_context": effective_max_context,
                "prefix_cache": {
                    "entries": flash_resources.prefix_cache.len(),
                    "used_bytes": flash_resources.prefix_cache.used_bytes(),
                    "max_bytes": flash_resources.prefix_cache.max_bytes(),
                    "hits": flash_resources.prefix_cache.hits(),
                    "cached_prompt_tokens": cached_prompt_tokens,
                    "skipped_tokens_total": flash_resources.prefix_cache.skipped_tokens_total(),
                },
                "vram_expert_cache": serve_vram_cache_json,
                "cross_layer_prefetch_mode": serve_prefetch_mode,
                "cross_layer_prefetch": serve_prefetch_json,
                "phase_profile": phase_profile,
                "physical": arm.physical.json_with_prefetch(serve_prefetch_delta),
                "requests": [b2_generate_request_json(0, &arm.request)],
            }))?;
        }
        v4_serve::write_done(
            &mut output,
            &request_id,
            completion_tokens,
            tokens_per_second,
            prompt_ids.len(),
            stop == GreedyStopReason::MaxNewTokens,
            ttft_ms,
            itl_ms,
            b2_generate_stop_reason(stop),
            &request.generated_ids,
            cached_prompt_tokens,
        )?;
    }
}
