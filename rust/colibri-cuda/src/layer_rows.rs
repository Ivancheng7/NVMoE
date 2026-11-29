use super::*;

pub(crate) const V4_LAYER_EXPERT_RETAINED_SLOTS: usize = 32;

pub(crate) fn should_retain_layer_expert(retained: usize) -> bool {
    retained < V4_LAYER_EXPERT_RETAINED_SLOTS
}

/// How many threads the Flash B1 routed prefetch uses to read this layer's
/// experts: one per routed expert, which is the shape the disk serves well
/// (3.7 GB/s against 1.35 GB/s single-threaded, 2026-09-16 measurements).
///
/// This is only worth having next to the resident fixed payload. Without it the
/// fixed stream takes back whatever the routed read gives up and the wall does
/// not move (91.4 s against 91.9 s for eight steps); with it the same change is
/// 73.1 s against 51.2 s.
pub(crate) fn routed_read_threads() -> usize {
    std::env::var("COLIBRI_V4_ROUTED_READ_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|threads| (1..=16).contains(threads))
        .unwrap_or(6)
}

/// How many routed experts the request-scoped identity cache retains, from
/// `COLIBRI_V4_ROUTED_EXPERT_CACHE`. Off (0) when unset, so the pinned read pool
/// behaves exactly as before. A hit skips the read and serves the H2D from the
/// retained lane, so this trades host page-locked memory (12.75 MiB per expert)
/// for reads. Measured reuse is ~63% between consecutive decode tokens, but the
/// reuse distance is a full 43-layer sweep, so a useful capacity is about one
/// token's working set (layers x experts_per_token); below that it thrashes and
/// buys nothing.
pub(crate) fn routed_expert_cache_capacity() -> usize {
    std::env::var("COLIBRI_V4_ROUTED_EXPERT_CACHE")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(0)
}

/// Whether the Flash B1 routed drain fans out over one thread per route slot,
/// from `COLIBRI_V4_FLASH_ROUTED_FANOUT`. On by default: each route slot's read,
/// upload and kernels run in their own thread against their own slot and stream,
/// so the six experts overlap each other and the reads. The matched batch took
/// the steady token from `1.913` to `1.581 s` on the real-prompt shape and from
/// `2.240` to `1.805 s` on the single-token shape, with bit-identical outputs
/// and `+64 MiB` of peak device memory; the serve surface repeats the same eight
/// ids and reports `-0.464 s/char`. `=0` keeps the pipelined drain: six experts
/// in route order through one execution slot on one stream, which spends the
/// whole drain behind the weight H2D, so runs recorded against the old shape
/// stay reproducible.
pub(crate) fn routed_fanout_enabled() -> Result<bool, Box<dyn Error>> {
    let value = std::env::var_os("COLIBRI_V4_FLASH_ROUTED_FANOUT");
    parse_default_true_zero_one_flag("COLIBRI_V4_FLASH_ROUTED_FANOUT", value.as_deref())
}

/// One route slot's fan-out result: the expert has already run on its own slot
/// and stream. The drain afterwards only places `output` and folds these
/// counters, so the numbers it reports are the ones the pipelined drain would
/// have produced for the same work.
struct RoutedLaneOutcome<'a> {
    route_slot: usize,
    expert_id: u16,
    hit: bool,
    read_ns: u64,
    h2d_ms: f64,
    setup_ns: u64,
    kernel_ns: u64,
    /// This lane's whole wall: its read, upload and kernels. The fan-out's
    /// critical path for the layer is the longest of the six.
    lane_wall_ns: u64,
    output: Vec<f32>,
    trace: Option<FlashExpertTrace>,
    lane: RoutedReadLane,
    slot: ExpertSlot<'a>,
}

/// Counted gate over the fan-out lanes' GPU phase (upload + kernels on their
/// own streams). Reads are taken before the gate on purpose: the one resource
/// six-way concurrency is known to help is the disk. Width 0 means no gate is
/// built at all and the lanes keep the shipped unlimited overlap.
struct FanoutGpuWindow {
    free: std::sync::Mutex<usize>,
    released: std::sync::Condvar,
}

impl FanoutGpuWindow {
    fn new(width: usize) -> Self {
        Self {
            free: std::sync::Mutex::new(width),
            released: std::sync::Condvar::new(),
        }
    }

    fn acquire(&self) -> FanoutGpuWindowGuard<'_> {
        let mut free = self.free.lock().unwrap();
        while *free == 0 {
            free = self.released.wait(free).unwrap();
        }
        *free -= 1;
        FanoutGpuWindowGuard { window: self }
    }
}

struct FanoutGpuWindowGuard<'a> {
    window: &'a FanoutGpuWindow,
}

impl Drop for FanoutGpuWindowGuard<'_> {
    fn drop(&mut self) {
        let mut free = self.window.free.lock().unwrap();
        *free += 1;
        self.window.released.notify_one();
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_real_layer_attention_rows(
    module: &kernels::LoadedModule,
    stream: &CudaStream,
    flash_cublas: Option<&FlashCublasSession>,
    runtime: &LoadedLayerRuntime,
    hc_hidden: &[u16],
    start_pos: usize,
    state: &mut v4_state::V4LayerPersistentState,
    cublas: Option<&cublas_exact::CublasExact>,
    mut strict_scratch: Option<&mut StrictCompressorScratch>,
) -> Result<RealAttentionRun, Box<dyn Error>> {
    let weights = &runtime.weights;
    let spec = weights.spec;
    let mhc_linear_arm = flash_mhc_linear_arm(spec)?;
    let row_width = v4_state::HC * spec.hidden;
    let rows = hc_hidden.len() / row_width;
    if rows == 0
        || rows > 2
        || hc_hidden.len() != rows * row_width
        || state.layer() != weights.layer
        || state.committed_kv_rows() != start_pos
    {
        return Err(format!(
            "layer {} real attention input/state contract mismatch",
            weights.layer
        )
        .into());
    }
    let attention_started = std::time::Instant::now();
    let profile_enabled = bench_telemetry_enabled();
    let mut profile = AttentionProfile::default();
    macro_rules! profile_step {
        ($field:ident, $operation:expr) => {{
            let started = std::time::Instant::now();
            let events = profile_enabled
                .then(|| {
                    Ok::<_, Box<dyn Error>>((
                        stream
                            .context()
                            .new_event(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?,
                        stream
                            .context()
                            .new_event(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?,
                    ))
                })
                .transpose()?;
            if let Some((start, _)) = events.as_ref() {
                start.record(stream)?;
            }
            let value = $operation?;
            if let Some((start, end)) = events.as_ref() {
                end.record(stream)?;
                end.synchronize()?;
                profile.$field.gpu_event_ns = profile
                    .$field
                    .gpu_event_ns
                    .saturating_add((start.elapsed_ms(end)? as f64 * 1_000_000.0) as u64);
                profile.$field.sync_wall_ns = profile.$field.sync_wall_ns.saturating_add(
                    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
            value
        }};
    }
    let capture_stages = std::env::var_os("COLIBRI_V4_WAVEFRONT_ATTENTION_BENCH").is_some();
    let parity_dump = flash_parity_dump_dir(spec, weights.layer, start_pos, rows)?;
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(
            dir,
            "input_hidden_bf16",
            &[rows, v4_state::HC, spec.hidden],
            hc_hidden,
        )?;
    }
    let mut stage_digests = Vec::new();
    let mut freqs = Vec::with_capacity(rows * v4_state::Q_ROPE_DIM);
    for row in 0..rows {
        freqs.extend(v4_state::attention_rope_freqs(
            spec,
            weights.layer,
            start_pos + row,
        )?);
    }
    if optional_one_flag("COLIBRI_V4_ROPE_TRACE")?
        && start_pos == 1
        && rows == 1
        && weights.layer <= 2
    {
        let ratio = v4_state::compression_ratio_for_spec_layer(spec, weights.layer)?;
        let (scheme, theta, yarn_factor) = match ratio {
            v4_state::CompressionRatio::WindowOnly => ("base", 10_000, None),
            v4_state::CompressionRatio::Csa4 | v4_state::CompressionRatio::Hca128 => {
                ("compressed", 160_000, Some(16))
            }
        };
        eprintln!(
            "{}",
            serde_json::json!({
                "event": "v4-rope-trace",
                "layer": weights.layer,
                "position": start_pos,
                "compression_ratio": ratio.get(),
                "scheme": scheme,
                "theta": theta,
                "yarn_factor": yarn_factor,
            })
        );
    }
    let attn_hc = profile_step!(
        mhc,
        step_l0_mhc_pre_with_arm(
            module,
            stream,
            hc_hidden,
            &weights.hc_attn_fn,
            &weights.hc_attn_scale,
            &weights.hc_attn_base,
            mhc_linear_arm,
            parity_dump.is_some(),
            flash_cublas,
        )
    );
    maybe_write_v4_audit_f32(weights.layer, "attn_hc_post", &attn_hc.post)?;
    maybe_write_v4_audit_f32(weights.layer, "attn_hc_comb", &attn_hc.comb)?;
    if let Some(dir) = parity_dump.as_deref() {
        let debug = attn_hc
            .debug
            .as_ref()
            .ok_or("Flash parity dump did not retain mHC debug state")?;
        flash_parity_dump_f32(
            dir,
            "attn_hc_mixes_f32",
            &[rows, v4_state::MIX],
            &debug.mixes,
        )?;
        flash_parity_dump_f32(
            dir,
            "attn_hc_sinkhorn_trace_f32",
            &[rows, 41, v4_state::HC, v4_state::HC],
            &debug.sinkhorn_trace,
        )?;
        flash_parity_dump_f32(dir, "attn_hc_pre_f32", &[rows, v4_state::HC], &debug.pre)?;
        flash_parity_dump_f32(
            dir,
            "attn_hc_post_f32",
            &[rows, v4_state::HC],
            &attn_hc.post,
        )?;
        flash_parity_dump_f32(
            dir,
            "attn_hc_comb_f32",
            &[rows, v4_state::HC, v4_state::HC],
            &attn_hc.comb,
        )?;
        if mhc_linear_arm == FlashMhcLinearArm::Cublas {
            let raw_dot = debug
                .raw_dot
                .as_deref()
                .ok_or("Flash cuBLAS mHC parity dump did not retain raw dots")?;
            let rsqrt = debug
                .rsqrt
                .as_deref()
                .ok_or("Flash cuBLAS mHC parity dump did not retain rsqrt")?;
            flash_parity_dump_f32(dir, "hc_raw_dot_f32", &[rows, v4_state::MIX], raw_dot)?;
            flash_parity_dump_f32(dir, "hc_rsqrt_f32", &[rows], rsqrt)?;
            let rsqrt_debug = debug
                .rsqrt_debug
                .as_deref()
                .ok_or("Flash cuBLAS mHC parity dump did not retain rsqrt debug words")?;
            if rsqrt_debug.len() != rows * FLASH_MHC_RSQRT_DEBUG_FIELDS {
                return Err("Flash cuBLAS mHC rsqrt debug geometry mismatch".into());
            }
            flash_parity_dump_u32(
                dir,
                "hc_rsqrt_debug_u32",
                &[rows, FLASH_MHC_RSQRT_DEBUG_FIELDS],
                rsqrt_debug,
            )?;
            flash_parity_dump_f32(
                dir,
                "hc_scaled_mixes_f32",
                &[rows, v4_state::MIX],
                &debug.mixes,
            )?;
        }
    }
    if capture_stages {
        stage_digests.extend([
            ("mhc_collapsed", fnv1a_u16(&attn_hc.collapsed)),
            ("mhc_post", fnv1a_f32(&attn_hc.post)),
            ("mhc_comb", fnv1a_f32(&attn_hc.comb)),
        ]);
    }
    let attn_input =
        if spec == &v4_spec::FLASH_0731 && spec.hidden == 4_096 && weights.attn_norm.len() == 4_096
        {
            let input = DeviceBuffer::from_host(stream, &attn_hc.collapsed)?;
            let mut output = DeviceBuffer::<u16>::zeroed(stream, input.len())?;
            let mut trace = DeviceBuffer::<f32>::zeroed(stream, 0)?;
            profile_step!(
                attn_norm,
                step_flash_learned_rmsnorm_4096_device_into(
                    module,
                    stream,
                    &input,
                    &weights.attn_norm,
                    &mut output,
                    &mut trace,
                )
            );
            profile_step!(attn_norm, output.to_host_vec(stream))
        } else {
            profile_step!(
                attn_norm,
                step_l0_rmsnorm(
                    module,
                    stream,
                    &attn_hc.collapsed,
                    &weights.attn_norm,
                    spec.hidden,
                )
            )
        };
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(dir, "attn_norm_bf16", &[rows, spec.hidden], &attn_input)?;
    }
    if capture_stages {
        stage_digests.push(("attn_input", fnv1a_u16(&attn_input)));
    }
    let (_, q_lora_raw) = profile_step!(
        q_a_projection,
        step_l0_fp8_linear(module, stream, &attn_input, &weights.wq_a, false)
    );
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(
            dir,
            "q_a_linear_bf16",
            &[rows, spec.q_lora_rank],
            &q_lora_raw,
        )?;
    }
    if capture_stages {
        stage_digests.push(("q_lora_raw", fnv1a_u16(&q_lora_raw)));
    }
    maybe_write_v4_audit_u16(weights.layer, "q_lora_raw", &q_lora_raw)?;
    let q_lora = profile_step!(
        q_a_norm,
        step_l0_rmsnorm(
            module,
            stream,
            &q_lora_raw,
            &weights.q_norm,
            weights.wq_a.out_features,
        )
    );
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(dir, "q_a_norm_bf16", &[rows, spec.q_lora_rank], &q_lora)?;
    }
    if capture_stages {
        stage_digests.push(("q_lora", fnv1a_u16(&q_lora)));
    }
    let (_, q_raw) = profile_step!(
        q_b_projection,
        step_l0_fp8_linear(module, stream, &q_lora, &weights.wq_b, true)
    );
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(
            dir,
            "q_b_logical_bf16",
            &[rows, spec.q_heads, spec.q_head_dim],
            &q_raw,
        )?;
    }
    if capture_stages {
        stage_digests.push(("q_raw", fnv1a_u16(&q_raw)));
    }
    maybe_write_v4_audit_u16(weights.layer, "q_raw", &q_raw)?;
    let unit_norm = DeviceBuffer::<u16>::zeroed(stream, 0)?;
    let q = profile_step!(
        q_b_norm,
        step_l0_rmsnorm(module, stream, &q_raw, &unit_norm, v4_state::Q_HEAD_DIM)
    );
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(
            dir,
            "q_b_norm_bf16",
            &[rows, spec.q_heads, spec.q_head_dim],
            &q,
        )?;
    }
    if capture_stages {
        stage_digests.push(("q_norm", fnv1a_u16(&q)));
    }
    maybe_write_v4_audit_u16(weights.layer, "q_norm", &q)?;
    let q = profile_step!(
        q_rope,
        step_l0_rope(module, stream, &q, &freqs, spec.q_heads, false)
    );
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(
            dir,
            "q_rope_bf16",
            &[rows, spec.q_heads, spec.q_head_dim],
            &q,
        )?;
    }
    if capture_stages {
        stage_digests.push(("q_rope", fnv1a_u16(&q)));
    }
    let (_, kv) = profile_step!(
        kv_projection,
        step_l0_fp8_linear(module, stream, &attn_input, &weights.wkv, false)
    );
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(dir, "wkv_linear_bf16", &[rows, spec.q_head_dim], &kv)?;
    }
    if capture_stages {
        stage_digests.push(("kv_raw", fnv1a_u16(&kv)));
    }
    let kv = profile_step!(
        kv_norm,
        step_l0_rmsnorm(module, stream, &kv, &weights.kv_norm, v4_state::Q_HEAD_DIM)
    );
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(dir, "kv_norm_bf16", &[rows, spec.q_head_dim], &kv)?;
    }
    if capture_stages {
        stage_digests.push(("kv_norm", fnv1a_u16(&kv)));
    }
    let kv = profile_step!(
        kv_rope_quantize,
        step_l0_rope(module, stream, &kv, &freqs, 1, false)
    );
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(dir, "k_rope_bf16", &[rows, 1, spec.q_head_dim], &kv)?;
    }
    if capture_stages {
        stage_digests.push(("kv_rope", fnv1a_u16(&kv)));
    }
    let kv = profile_step!(kv_rope_quantize, step_l0_kv_quantize(module, stream, &kv));
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(dir, "cache_kv_row_bf16", &[rows, spec.q_head_dim], &kv)?;
    }
    if capture_stages {
        stage_digests.push(("kv_ready", fnv1a_u16(&kv)));
    }
    let compressor = if weights.compression_ratio == v4_state::CompressionRatio::WindowOnly {
        None
    } else {
        Some(profile_step!(
            compressor,
            step_layer_compressor(
                module,
                stream,
                &attn_input,
                weights,
                start_pos,
                cublas,
                strict_scratch.as_deref_mut(),
            )
        ))
    };
    if let Some(compressor) = compressor.as_ref() {
        if let Some(dir) = parity_dump
            .as_deref()
            .filter(|_| weights.layer == 2 && start_pos == 0)
        {
            let width = compressor.kv_f32.len() / rows;
            if width == 0 || compressor.kv_f32.len() != rows * width {
                return Err("Flash L2 main Compressor precommit geometry mismatch".into());
            }
            flash_parity_dump_f32(
                dir,
                "main_compressor_kv_precommit_f32",
                &[rows, 1, width],
                &compressor.kv_f32,
            )?;
            flash_parity_dump_f32(
                dir,
                "main_compressor_score_precommit_f32",
                &[rows, 1, width],
                &compressor.score_plus_ape_f32,
            )?;
        }
        if l0_pos0_compressor_probe_enabled(weights.layer, start_pos) {
            print_l0_pos0_compressor_probe(
                "host_pre_commit",
                &compressor.kv_f32,
                &compressor.score_f32,
                &compressor.score_plus_ape_f32,
            );
        }
        if capture_stages {
            stage_digests.extend([
                ("compressor_kv", fnv1a_f32(&compressor.kv_f32)),
                ("compressor_score", fnv1a_f32(&compressor.score_f32)),
                (
                    "compressor_score_plus_ape",
                    fnv1a_f32(&compressor.score_plus_ape_f32),
                ),
            ]);
        }
    }
    let indexer = if let Some(indexer) = weights.indexer.as_ref() {
        Some(profile_step!(
            indexer,
            step_csa_indexer_projections(
                spec,
                module,
                stream,
                &attn_input,
                &q_lora,
                &freqs,
                indexer,
                start_pos,
                cublas,
                strict_scratch.as_deref_mut(),
            )
        ))
    } else {
        None
    };
    if let Some((dir, indexer)) = parity_dump
        .as_deref()
        .filter(|_| weights.layer == 2 && start_pos == 0)
        .zip(indexer.as_ref())
    {
        let width = indexer.compressor.kv_f32.len() / rows;
        if width == 0 || indexer.compressor.kv_f32.len() != rows * width {
            return Err("Flash L2 indexer Compressor precommit geometry mismatch".into());
        }
        flash_parity_dump_f32(
            dir,
            "indexer_compressor_kv_precommit_f32",
            &[rows, 1, width],
            &indexer.compressor.kv_f32,
        )?;
        flash_parity_dump_f32(
            dir,
            "indexer_compressor_score_precommit_f32",
            &[rows, 1, width],
            &indexer.compressor.score_plus_ape_f32,
        )?;
    }
    let commit_started = std::time::Instant::now();
    let (topk, indexer_topk_gpu_ns) = profile_step!(
        commit_topk,
        commit_layer_attention_state(
            module,
            stream,
            weights,
            state,
            &kv,
            compressor.as_ref(),
            indexer.as_ref(),
            start_pos,
        )
    );
    let commit_ns = u64::try_from(commit_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    maybe_write_v4_audit_f32(
        weights.layer,
        "main_compressor_kv_state",
        state.compressor().kv(),
    )?;
    maybe_write_v4_audit_f32(
        weights.layer,
        "main_compressor_score_state",
        state.compressor().score(),
    )?;
    let attention_topk_digest = fnv1a_i32(&topk.indices);
    let cache = state.attention_cache_bf16();
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(
            dir,
            "cache_kv_bf16",
            &[cache.len() / spec.q_head_dim, spec.q_head_dim],
            &cache,
        )?;
    }
    let sparse = match sparse_attention_arm_from_env()? {
        SparseAttentionArm::Reference => {
            profile_step!(
                sparse_score,
                step_sparse_attention(module, stream, &q, &cache, &weights.attn_sink, &topk)
            )
        }
        SparseAttentionArm::ScoreReuse => {
            profile_step!(
                sparse_score,
                step_sparse_attention_score_reuse(
                    module,
                    stream,
                    &q,
                    &cache,
                    &weights.attn_sink,
                    &topk
                )
            )
        }
        SparseAttentionArm::Sm89Crossover if topk.per_row >= SM89_SCORE_REUSE_MIN_TOPK => {
            profile_step!(
                sparse_score,
                step_sparse_attention_score_reuse(
                    module,
                    stream,
                    &q,
                    &cache,
                    &weights.attn_sink,
                    &topk
                )
            )
        }
        SparseAttentionArm::Sm89Crossover => {
            profile_step!(
                sparse_score,
                step_sparse_attention(module, stream, &q, &cache, &weights.attn_sink, &topk)
            )
        }
    };
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(
            dir,
            "attn_context_bf16",
            &[rows, spec.q_heads, spec.q_head_dim],
            &sparse,
        )?;
    }
    if capture_stages {
        stage_digests.push(("sparse", fnv1a_u16(&sparse)));
    }
    let sparse = profile_step!(
        sparse_inverse_rope,
        step_l0_rope(module, stream, &sparse, &freqs, spec.q_heads, true)
    );
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(
            dir,
            "attn_context_inverse_rope_bf16",
            &[rows, spec.q_heads, spec.q_head_dim],
            &sparse,
        )?;
    }
    if capture_stages {
        stage_digests.push(("sparse_inverse", fnv1a_u16(&sparse)));
    }
    let wo_a = profile_step!(
        wo_a,
        step_l0_wo_a_for(spec, module, stream, &sparse, &weights.wo_a)
    );
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(
            dir,
            "wo_a_logical_bf16",
            &[rows, spec.o_groups, spec.o_lora_rank],
            &wo_a,
        )?;
    }
    if capture_stages {
        stage_digests.push(("wo_a", fnv1a_u16(&wo_a)));
    }
    maybe_write_v4_audit_u16(weights.layer, "wo_a", &wo_a)?;
    let (_, attention) = profile_step!(
        wo_b,
        step_l0_fp8_linear(module, stream, &wo_a, &weights.wo_b, false)
    );
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(dir, "wo_b_hidden_bf16", &[rows, spec.hidden], &attention)?;
    }
    if capture_stages {
        stage_digests.push(("attention", fnv1a_u16(&attention)));
    }
    if let Some(dir) = parity_dump.as_deref() {
        let audit = step_l0_hc_post_trace(
            module,
            stream,
            &attention,
            hc_hidden,
            &attn_hc.post,
            &attn_hc.comb,
            16_102,
        )?;
        flash_parity_dump_u32(dir, "attn_hc_post_index16102_u32", &[audit.len()], &audit)?;
    }
    maybe_write_v4_audit_u16(weights.layer, "attention", &attention)?;
    let output = profile_step!(
        hc_post,
        step_l0_hc_post(
            module,
            stream,
            &attention,
            hc_hidden,
            &attn_hc.post,
            &attn_hc.comb,
        )
    );
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(
            dir,
            "post_attn_hidden_bf16",
            &[rows, v4_state::HC, spec.hidden],
            &output,
        )?;
    }
    if capture_stages {
        stage_digests.push(("attention_post", fnv1a_u16(&output)));
    }
    maybe_write_v4_audit_u16(weights.layer, "attention_post", &output)?;
    Ok(RealAttentionRun {
        output,
        topk: Some(topk.indices.clone()),
        stage_digests,
        attention_topk_digest,
        attention_topk_per_row: topk.per_row,
        indexer_topk_gpu_ns,
        attention_ns: u64::try_from(attention_started.elapsed().as_nanos())
            .unwrap_or(u64::MAX)
            .saturating_sub(commit_ns),
        commit_ns,
        device_transfer: None,
        profile: profile_enabled.then_some(profile),
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_real_layer_rows<'module, 'slots, 'lane>(
    context: &std::sync::Arc<CudaContext>,
    module: &'module kernels::LoadedModule,
    stream: &std::sync::Arc<CudaStream>,
    flash_cublas: Option<&FlashCublasSession>,
    runtime: &LoadedLayerRuntime,
    qd4_lanes: Option<&mut [ExpertSlot<'lane>]>,
    qd4_immutable_cache: Option<&mut Qd4ImmutableExpertCache<'lane>>,
    mut expert_slots: Option<&'slots mut BTreeMap<u16, ExpertSlot<'module>>>,
    hash_ids: &[i64],
    hc_hidden: &[u16],
    token_ids: &[i64],
    start_pos: usize,
    state: Option<&mut v4_state::V4LayerPersistentState>,
    device_state: Option<&mut DeviceTokenState>,
    device_rope_lut: Option<&DeviceRequestRopeLut>,
    device_observe_topk: bool,
    critical_path_origin: Option<std::time::Instant>,
    capture_routed_contributions: bool,
    generic_device: Option<(
        &mut DeviceLayerPersistentState,
        &mut DeviceRequestScratch,
        Option<&[u16]>,
    )>,
    strict_scratch: Option<&mut StrictCompressorScratch>,
    mut routed_slot_scratch: Option<&mut RoutedSlotScratch<'module>>,
    mut attention_scratch: Option<&mut AttentionDeviceScratch>,
) -> Result<RealLayerRun, Box<dyn Error>> {
    let weights = &runtime.weights;
    let spec = weights.spec;
    let mhc_linear_arm = flash_mhc_linear_arm(spec)?;
    let row_width = v4_state::HC * spec.hidden;
    let rows = hc_hidden.len() / row_width;
    if rows == 0
        || rows > 2
        || hc_hidden.len() != rows * row_width
        || token_ids.len() != rows
        || device_state.is_none()
            && generic_device.is_none()
            && state.as_ref().is_none_or(|state| {
                state.layer() != weights.layer || state.committed_kv_rows() != start_pos
            })
    {
        return Err(format!(
            "layer {} real runner input/state contract mismatch",
            weights.layer
        )
        .into());
    }
    if capture_routed_contributions && rows != 1 {
        return Err("routed contribution audit requires exactly one row".into());
    }
    if device_state.is_some() && generic_device.is_some() {
        return Err("real layer runner cannot mix frozen and generic device state".into());
    }
    let parity_dump = flash_parity_dump_dir(spec, weights.layer, start_pos, rows)?;
    if parity_dump.is_some() && qd4_lanes.is_some() {
        return Err("Flash parity dump requires the single-stream routed path".into());
    }
    let mut stage = LayerStageTelemetry::default();
    let mut critical_path_timeline = critical_path_origin.map(CriticalPathTimeline::new);
    if let Some(timeline) = critical_path_timeline.as_mut() {
        timeline.attention_start_ns = timeline.now();
    }
    let mut state = state;
    let mut strict_scratch = strict_scratch;
    let mut generic_prepared = None;
    let attention = if let Some((state, scratch, audit_expected_compressed_prefix)) = generic_device
    {
        let prepared = prepare_generic_device_attention_row(
            module,
            stream,
            runtime,
            state,
            scratch,
            hc_hidden,
            start_pos,
            audit_expected_compressed_prefix,
        )?;
        let attention = prepared.attention.clone();
        generic_prepared = Some((state, scratch, prepared, audit_expected_compressed_prefix));
        attention
    } else if let Some(device_state) = device_state {
        step_device_attention_row(
            module,
            stream,
            runtime,
            device_state,
            device_rope_lut.ok_or("device attention row is missing request RoPE LUT")?,
            hc_hidden,
            start_pos,
            device_observe_topk,
        )?
    } else if let Some((state, attention_scratch)) =
        state.as_mut().zip(attention_scratch.as_deref_mut())
    {
        step_real_layer_attention_rows_device(
            module,
            stream,
            flash_cublas,
            runtime,
            hc_hidden,
            start_pos,
            state,
            flash_cublas.map(|session| &session.cublas),
            strict_scratch.as_deref_mut(),
            attention_scratch,
        )?
    } else {
        step_real_layer_attention_rows(
            module,
            stream,
            flash_cublas,
            runtime,
            hc_hidden,
            start_pos,
            state.ok_or("host layer runner is missing persistent state")?,
            flash_cublas.map(|session| &session.cublas),
            strict_scratch,
        )?
    };
    let after_attention = attention.output;
    let attention_output = after_attention.clone();
    let attention_topk = attention.topk;
    let device_transfer = attention.device_transfer;
    let attention_topk_digest = attention.attention_topk_digest;
    let attention_topk_per_row = attention.attention_topk_per_row;
    let indexer_topk_gpu_ns = attention.indexer_topk_gpu_ns;
    stage.attention_ns = attention.attention_ns;
    stage.commit_ns = attention.commit_ns;
    stage.attention_profile = attention.profile;
    if let Some(transfer) = device_transfer.as_ref() {
        stage.attention_hidden_h2d_count = transfer.h2d_count;
        stage.attention_hidden_h2d_bytes = transfer.h2d_bytes;
        stage.attention_rope_lut_d2d_count = transfer.rope_lut_d2d_count;
        stage.attention_rope_lut_d2d_bytes = transfer.rope_lut_d2d_bytes;
        stage.attention_terminal_d2h_count = transfer.terminal_d2h_count;
        stage.attention_terminal_d2h_bytes = transfer.terminal_d2h_bytes;
        stage.attention_intermediate_or_audit_d2h_count = transfer.intermediate_or_audit_d2h_count;
        stage.attention_intermediate_or_audit_d2h_bytes = transfer.intermediate_or_audit_d2h_bytes;
    }
    if let Some(timeline) = critical_path_timeline.as_mut() {
        timeline.attention_end_ns = timeline.now();
        timeline.attention_commit_ns = attention.commit_ns;
        timeline.router_start_ns = timeline.now();
    }
    let router_started = std::time::Instant::now();
    let ffn_hc = step_l0_mhc_pre_with_arm(
        module,
        stream,
        &after_attention,
        &weights.hc_ffn_fn,
        &weights.hc_ffn_scale,
        &weights.hc_ffn_base,
        mhc_linear_arm,
        false,
        flash_cublas,
    )?;
    if let Some(dir) = parity_dump.as_deref() {
        let debug = ffn_hc
            .debug
            .as_ref()
            .ok_or("Flash ffn mHC coefficient trace was not retained")?;
        if debug.pre.len() != v4_state::HC {
            return Err("Flash ffn mHC coefficient trace must be one four-lane row".into());
        }
        flash_parity_dump_u16(
            dir,
            "ffn_hc_collapsed_bf16",
            &[rows, spec.hidden],
            &ffn_hc.collapsed,
        )?;
        flash_parity_dump_f32(
            dir,
            "ffn_hc_pre_for_hidden124_f32",
            &[v4_state::HC],
            &debug.pre,
        )?;
        flash_parity_dump_f32(dir, "ffn_hc_post_f32", &[rows, v4_state::HC], &ffn_hc.post)?;
        flash_parity_dump_f32(
            dir,
            "ffn_hc_comb_f32",
            &[rows, v4_state::HC, v4_state::HC],
            &ffn_hc.comb,
        )?;
    }
    stage.router_mhc_ns = ffn_hc.telemetry.wall_ns;
    stage.router_mhc_input_alloc_h2d_sync_ns = ffn_hc.telemetry.input_alloc_h2d_sync_ns;
    stage.router_mhc_workspace_alloc_sync_ns = ffn_hc.telemetry.workspace_alloc_sync_ns;
    stage.router_mhc_workspace_init_gpu_ns = ffn_hc.telemetry.workspace_init_gpu_ns;
    stage.router_mhc_mixing_linear_sync_ns = ffn_hc.telemetry.mixing_linear_sync_ns;
    stage.router_mhc_mixing_linear_gpu_ns = ffn_hc.telemetry.mixing_linear_gpu_ns;
    stage.router_mhc_sinkhorn_normalize_collapse_sync_ns =
        ffn_hc.telemetry.sinkhorn_normalize_collapse_sync_ns;
    stage.router_mhc_sinkhorn_normalize_collapse_gpu_ns =
        ffn_hc.telemetry.sinkhorn_normalize_collapse_gpu_ns;
    stage.router_mhc_output_d2h_sync_ns = ffn_hc.telemetry.output_d2h_sync_ns;
    stage.router_mhc_other_ns = ffn_hc.telemetry.other_ns;
    let router_host_prep_started = std::time::Instant::now();
    let hash_ids = if weights.hash_router {
        if hash_ids.len() != rows * spec.experts_per_token {
            return Err(format!("layer {} hash router rows disappeared", weights.layer).into());
        }
        hash_ids.to_vec()
    } else {
        Vec::new()
    };
    stage.router_host_prep_ns =
        u64::try_from(router_host_prep_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let router_parity_dump = flash_router_trace_dump_dir(spec, weights.layer, start_pos, rows)?;
    let router = step_layer_router(
        module,
        stream,
        flash_cublas,
        &ffn_hc.collapsed,
        weights,
        &hash_ids,
        router_parity_dump.is_some(),
    )?;
    if let Some(dir) = router_parity_dump.as_deref() {
        let debug = router
            .debug
            .as_ref()
            .ok_or("Flash parity dump did not retain GPU router debug buffers")?;
        let has_learned_router_rmsnorm = !weights.hash_router;
        if debug.rmsnorm.len() != rows * 3
            || (has_learned_router_rmsnorm && debug.rmsnorm_squares.len() != rows * spec.hidden)
            || debug.logits.len() != rows * spec.routed_experts
            || debug.softplus.len() != debug.logits.len()
            || debug.post_scores.len() != debug.logits.len()
            || debug.selected_scores.len() != rows * spec.experts_per_token
            || debug.denom_steps.len() != rows * spec.experts_per_token
        {
            return Err("Flash parity router debug geometry mismatch".into());
        }
        flash_parity_dump_u16(
            dir,
            "router_input_bf16",
            &[rows, spec.hidden],
            &router.input,
        )?;
        if has_learned_router_rmsnorm {
            flash_parity_dump_f32(
                dir,
                "router_rmsnorm_square_f32",
                &[rows, spec.hidden],
                &debug.rmsnorm_squares,
            )?;
            flash_parity_dump_f32(
                dir,
                "router_rmsnorm_sum_sq_f32",
                &[rows],
                &debug.rmsnorm[0..rows],
            )?;
            flash_parity_dump_f32(
                dir,
                "router_rmsnorm_mean_f32",
                &[rows],
                &debug.rmsnorm[rows..rows * 2],
            )?;
            flash_parity_dump_f32(
                dir,
                "router_rmsnorm_inv_f32",
                &[rows],
                &debug.rmsnorm[rows * 2..rows * 3],
            )?;
        }
        flash_parity_dump_f32(
            dir,
            "router_gate_logits_f32",
            &[rows, spec.routed_experts],
            &debug.logits,
        )?;
        flash_parity_dump_f32(
            dir,
            "router_softplus_f32",
            &[rows, spec.routed_experts],
            &debug.softplus,
        )?;
        flash_parity_dump_f32(
            dir,
            "router_post_score_f32",
            &[rows, spec.routed_experts],
            &debug.post_scores,
        )?;
        flash_parity_dump_f32(
            dir,
            "selected_scores_f32",
            &[rows, spec.experts_per_token],
            &debug.selected_scores,
        )?;
        flash_parity_dump_f32(
            dir,
            "route_denom_steps_f32",
            &[rows, spec.experts_per_token],
            &debug.denom_steps,
        )?;
        let route_denoms = debug
            .denom_steps
            .chunks_exact(spec.experts_per_token)
            .map(|steps| steps[spec.experts_per_token - 1])
            .collect::<Vec<_>>();
        flash_parity_dump_f32(dir, "route_denom_f32", &[rows], &route_denoms)?;
        flash_parity_dump_i32(
            dir,
            "route_ids_i32",
            &[rows, spec.experts_per_token],
            &router.routes.ids,
        )?;
        flash_parity_dump_f32(
            dir,
            "route_weights_f32",
            &[rows, spec.experts_per_token],
            &router.routes.weights,
        )?;
    }
    let ffn_input = router.input;
    let routes = router.routes;
    stage.router_alloc_h2d_sync_ns = router.telemetry.alloc_h2d_sync_ns;
    stage.router_workspace_alloc_ns = router.telemetry.workspace_alloc_ns;
    stage.router_kernel_select_sync_ns = router.telemetry.kernel_select_sync_ns;
    stage.router_kernel_select_gpu_ns = router.telemetry.kernel_select_gpu_ns;
    stage.router_d2h_sync_ns = router.telemetry.d2h_sync_ns;
    maybe_write_v4_audit_u16(weights.layer, "ffn_input", &ffn_input)?;
    stage.router_ns = u64::try_from(router_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    stage.router_other_ns = stage.router_ns.saturating_sub(stage.router_accounted_ns());
    if let Some(timeline) = critical_path_timeline.as_mut() {
        timeline.router_end_ns = timeline.now();
        timeline.shared_start_ns = timeline.now();
    }
    let flash_routed_prefetch =
        flash_b1_prefetch_enabled(spec, rows)? && qd4_lanes.is_none() && expert_slots.is_none();
    // This layer's routed read lands either in the request-scoped pinned pool
    // (straight from disk, no staging copy) or in the `Vec`-backed
    // `RoutedExpert` the streamed loader allocates. The pool only exists when
    // the caller kept a scratch; without one it stays empty and the block
    // below falls back to the old load, so the pool is never rebuilt per layer.
    //
    // When the identity cache is on it replaces the pool: it too owns the
    // page-locked lanes, but keys them by `(layer, expert)` across layers, so a
    // hit skips the read and the drain uploads from the retained lane. Off (the
    // default) leaves the pool path exactly as it was.
    let routed_cache_capacity = routed_expert_cache_capacity();
    let mut routed_read_pool = match routed_slot_scratch.as_deref_mut() {
        // Build the pool on first use and hand it back at the end of the
        // layer, so page-locking six lanes is a once-per-request cost and the
        // same pinned memory serves every layer. Skip it entirely when this
        // layer does not route through the prefetch block, or when the identity
        // cache owns the lanes instead.
        Some(scratch) if flash_routed_prefetch && routed_cache_capacity == 0 => {
            Some(match scratch.take_pool() {
                Some(pool) if pool.shapes_match(spec) => pool,
                _ => RoutedReadPool::new(context, spec)?,
            })
        }
        _ => None,
    };
    if flash_routed_prefetch && routed_cache_capacity > 0 {
        if let Some(scratch) = routed_slot_scratch.as_deref_mut() {
            scratch.ensure_cache(context, spec, routed_cache_capacity)?;
        }
    }
    let mut prefetched_routed_experts = None;
    let mut prefetched_routed_lane_reads = None;
    // The fan-out drain hands its six already-executed route slots back here,
    // and closes its own two windows from inside the scope: `shared` when the
    // MLP returns, `routed` when the last lane returns. Both stay `None` on
    // every other path, which keeps their existing stamps.
    let mut fanout_lane_outcomes: Option<Vec<RoutedLaneOutcome<'module>>> = None;
    let mut fanout_shared_ns: Option<u64> = None;
    let mut fanout_routed_started: Option<std::time::Instant> = None;
    // The layer's lanes live here between being read and being drained, so the
    // drain uploads them by route slot and the handback returns them to whoever
    // lent them (the pool or the identity cache).
    let mut routed_lane_batch: Vec<RoutedReadLane> = Vec::new();
    let mut routed_lane_hits: Vec<bool> = Vec::new();
    // The shared window runs the shared MLP on this thread while the routed
    // read workers fetch this layer's experts, so its wall is whichever of the
    // two finishes last. Time both from the inside to tell them apart.
    let shared_probe = flash_shared_probe_enabled();
    let mut shared_probe_mlp_us = 0_u128;
    let mut shared_probe_worker_sum_us = 0_u128;
    let mut shared_probe_worker_max_us = 0_u128;
    let mut shared_probe_workers = 0_usize;
    let shared_started = std::time::Instant::now();
    let (shared, shared_bf16) = if flash_routed_prefetch {
        if routes.ids.len() != spec.experts_per_token {
            return Err("Flash B1 routed prefetch requires exactly one route row".into());
        }
        let route_ids = routes.ids.clone();
        let read_threads = routed_read_threads();
        // Lanes come from the identity cache (which may mark slots as hits) or
        // from the pool (every slot to be read). Both hand one owned lane per
        // route slot; the drain uploads them by slot and the handback below
        // returns them to their owner.
        let (mut lanes, hits) = if let Some(scratch) = routed_slot_scratch
            .as_deref_mut()
            .filter(|_| routed_cache_capacity > 0)
        {
            scratch.take_cache_lanes(weights.layer, &route_ids)?
        } else if let Some(pool) = routed_read_pool.as_mut() {
            (pool.take_lanes(), vec![false; route_ids.len()])
        } else {
            (Vec::new(), Vec::new())
        };
        let use_lanes = !lanes.is_empty();
        routed_lane_hits = hits;
        // Fan-out drain: one thread per route slot, each reading its own lane and
        // running its own expert on its own slot and stream. It replaces the
        // pipelined prefetch below, and closes both windows from the inside.
        let fanout_prefetch = if routed_fanout_enabled()? && rows == 1 && use_lanes {
            let parity_dir = parity_dump.as_deref();
            let mut slots = match routed_slot_scratch.as_deref_mut() {
                Some(scratch) => scratch.take_fanout_lanes(lanes.len(), spec, context, module)?,
                None => {
                    return Err("Flash B1 routed fan-out requires the request scratch".into());
                }
            };
            if slots.len() != lanes.len() {
                return Err("Flash B1 routed fan-out lost its execution lanes".into());
            }
            let lane_hits = std::mem::take(&mut routed_lane_hits);
            // `mem::replace` rather than a move: the pipelined arm below
            // borrows `lanes` from the same binding and only runs when this
            // branch did not take them.
            let lanes = std::mem::replace(&mut lanes, Vec::new());
            let gpu_window_width = fanout_gpu_window()?;
            let gpu_window = (gpu_window_width > 0).then(|| FanoutGpuWindow::new(gpu_window_width));
            // The workers capture the gate through a shared reference, the same
            // way they take `shard` and `input`; a `move` closure would try to
            // take the gate itself.
            let gpu_window = &gpu_window;
            let mut outcomes: Vec<RoutedLaneOutcome<'module>> = Vec::with_capacity(lanes.len());
            let mut lane_slots = slots.drain(..);
            let shared = std::thread::scope(|scope| -> Result<_, Box<dyn Error>> {
                let mut workers = Vec::with_capacity(lanes.len());
                for (route_slot, ((mut lane, hit), route)) in lanes
                    .into_iter()
                    .zip(lane_hits)
                    .zip(route_ids.iter())
                    .enumerate()
                {
                    let mut slot = lane_slots
                        .next()
                        .ok_or("Flash B1 routed fan-out lane count changed")?;
                    let shard = &runtime.expert_shard;
                    let layer = weights.layer;
                    let input = &ffn_input[..spec.hidden];
                    let weight = routes.weights[route_slot];
                    let expert_id = u16::try_from(*route)?;
                    workers.push(scope.spawn(
                        move || -> Result<RoutedLaneOutcome<'module>, String> {
                            let lane_started = std::time::Instant::now();
                            slot.stream
                                .context()
                                .bind_to_thread()
                                .map_err(|error| error.to_string())?;
                            // A cache hit skips the read but keeps its lane, so
                            // the upload below serves the retained weights.
                            if !hit {
                                lane.read_into(shard, layer, expert_id)
                                    .map_err(|error| error.to_string())?;
                            }
                            let read_ns = lane.read_ns();
                            // The gate, when built, bounds how many lanes
                            // upload and execute at once; the read above is
                            // never gated. Dropped at the closure's end, after
                            // `execute` has synchronized its own event.
                            let _gpu_gate = gpu_window.as_ref().map(FanoutGpuWindow::acquire);
                            let setup_started = std::time::Instant::now();
                            slot.upload_lane(&lane).map_err(|error| error.to_string())?;
                            let setup_ns = u64::try_from(setup_started.elapsed().as_nanos())
                                .unwrap_or(u64::MAX);
                            let (output, kernel_ns, trace) = if parity_dir.is_some() {
                                let (output, kernel_ns, trace) = slot
                                    .execute_with_flash_trace(input, weight)
                                    .map_err(|error| error.to_string())?;
                                (output, kernel_ns, Some(trace))
                            } else {
                                let (output, kernel_ns) = slot
                                    .execute(input, weight)
                                    .map_err(|error| error.to_string())?;
                                (output, kernel_ns, None)
                            };
                            Ok(RoutedLaneOutcome {
                                route_slot,
                                expert_id,
                                hit,
                                read_ns,
                                h2d_ms: slot.weight_h2d_ms,
                                setup_ns,
                                kernel_ns,
                                lane_wall_ns: u64::try_from(lane_started.elapsed().as_nanos())
                                    .unwrap_or(u64::MAX),
                                output,
                                trace,
                                lane,
                                slot,
                            })
                        },
                    ));
                }
                // The shared MLP runs on this thread while the six lanes read
                // and execute. Its window closes the moment it returns and the
                // routed window opens there: the lane tails that outlive it are
                // charged to routed, which is where their reads have always been
                // charged.
                let shared = if parity_dump.is_some() {
                    step_layer_shared_expert_with_bf16(module, stream, &ffn_input, weights)?
                } else {
                    (
                        step_layer_shared_expert(module, stream, &ffn_input, weights)?,
                        Vec::new(),
                    )
                };
                shared_probe_mlp_us =
                    u128::try_from(shared_started.elapsed().as_micros()).unwrap_or(u128::MAX);
                fanout_shared_ns =
                    Some(u64::try_from(shared_started.elapsed().as_nanos()).unwrap_or(u64::MAX));
                fanout_routed_started = Some(std::time::Instant::now());
                for worker in workers {
                    let outcome = worker
                        .join()
                        .map_err(|_| "Flash B1 routed fan-out worker panicked")?
                        .map_err(|error| {
                            format!("Flash B1 routed fan-out worker failed: {error}")
                        })?;
                    // Feed the shared row's read columns from the same per-lane
                    // read walls the pipelined drain's readers report.
                    let read_us = u128::from(outcome.read_ns) / 1_000;
                    shared_probe_worker_sum_us = shared_probe_worker_sum_us.saturating_add(read_us);
                    shared_probe_worker_max_us = shared_probe_worker_max_us.max(read_us);
                    shared_probe_workers += 1;
                    outcomes.push(outcome);
                }
                Ok(shared)
            })?;
            fanout_lane_outcomes = Some(outcomes);
            Some(shared)
        } else {
            None
        };
        let loaded = match fanout_prefetch {
            Some(shared) => shared,
            None => {
                std::thread::scope(|scope| -> Result<_, Box<dyn Error>> {
                    // One worker per read thread; the chunk size keeps the experts in
                    // their original order when the chunks are concatenated back.
                    let chunk_size = route_ids.len().div_ceil(read_threads);
                    if use_lanes {
                        // Read straight into the pinned lanes. The workers split both
                        // the route slots and the lanes into equal chunks, so each
                        // worker owns whole lanes for the scope and the upload below
                        // never waits on a buffer: the lanes are handed out as disjoint
                        // owned slices before any thread starts. A slot the cache
                        // already holds is skipped, but its lane still travels through
                        // so the upload has every route slot in order.
                        let mut owned_lanes = lanes.into_iter();
                        let mut workers = Vec::with_capacity(read_threads);
                        for (chunk, hit_chunk) in route_ids
                            .chunks(chunk_size)
                            .zip(routed_lane_hits.chunks(chunk_size))
                        {
                            let owned = owned_lanes.by_ref().take(chunk.len()).collect::<Vec<_>>();
                            if owned.len() != chunk.len() {
                                return Err(
                                    "routed read pool does not cover the route slots".into()
                                );
                            }
                            let hit_chunk = hit_chunk.to_vec();
                            let shard = &runtime.expert_shard;
                            let layer = weights.layer;
                            workers.push(scope.spawn(move || {
                                let worker_started = std::time::Instant::now();
                                let mut reads = Vec::with_capacity(chunk.len());
                                for ((mut lane, &expert_id), hit) in
                                    owned.into_iter().zip(chunk).zip(hit_chunk)
                                {
                                    let expert_id = u16::try_from(expert_id)
                                        .map_err(|error| error.to_string())?;
                                    if !hit {
                                        lane.read_into(shard, layer, expert_id)
                                            .map_err(|error| error.to_string())?;
                                    }
                                    reads.push((expert_id, lane.read_ns(), lane));
                                }
                                let worker_us =
                                    u128::try_from(worker_started.elapsed().as_micros())
                                        .unwrap_or(u128::MAX);
                                Ok::<_, String>((reads, worker_us))
                            }));
                        }
                        if owned_lanes.next().is_some() {
                            return Err(
                                "routed read pool has unused lanes for the route row".into()
                            );
                        }
                        // Run the shared MLP on this thread only after the readers are
                        // running, so its wall and theirs overlap instead of stacking.
                        let shared = if parity_dump.is_some() {
                            step_layer_shared_expert_with_bf16(module, stream, &ffn_input, weights)?
                        } else {
                            (
                                step_layer_shared_expert(module, stream, &ffn_input, weights)?,
                                Vec::new(),
                            )
                        };
                        shared_probe_mlp_us = u128::try_from(shared_started.elapsed().as_micros())
                            .unwrap_or(u128::MAX);
                        let mut reads = Vec::with_capacity(route_ids.len());
                        for worker in workers {
                            let (loaded, worker_us) = worker
                                .join()
                                .map_err(|_| "Flash B1 routed prefetch worker panicked")?
                                .map_err(|error| {
                                    format!("Flash B1 routed prefetch worker failed: {error}")
                                })?;
                            shared_probe_worker_sum_us =
                                shared_probe_worker_sum_us.saturating_add(worker_us);
                            shared_probe_worker_max_us = shared_probe_worker_max_us.max(worker_us);
                            shared_probe_workers += 1;
                            reads.extend(loaded);
                        }
                        prefetched_routed_lane_reads = Some(reads);
                        Ok(shared)
                    } else {
                        let workers = route_ids
                            .chunks(chunk_size)
                            .map(|chunk| {
                                scope.spawn(move || {
                                    let worker_started = std::time::Instant::now();
                                    let experts = chunk
                                        .iter()
                                        .map(|expert_id| {
                                            let expert_id = u16::try_from(*expert_id)
                                                .map_err(|error| error.to_string())?;
                                            let expert = v4_expert::RoutedExpert::load_layer_for(
                                                spec,
                                                &runtime.expert_shard,
                                                weights.layer,
                                                expert_id,
                                            )
                                            .map_err(|error| error.to_string())?;
                                            Ok::<_, String>((expert_id, expert))
                                        })
                                        .collect::<Result<Vec<_>, _>>()?;
                                    let worker_us =
                                        u128::try_from(worker_started.elapsed().as_micros())
                                            .unwrap_or(u128::MAX);
                                    Ok::<_, String>((experts, worker_us))
                                })
                            })
                            .collect::<Vec<_>>();
                        let shared = if parity_dump.is_some() {
                            step_layer_shared_expert_with_bf16(module, stream, &ffn_input, weights)?
                        } else {
                            (
                                step_layer_shared_expert(module, stream, &ffn_input, weights)?,
                                Vec::new(),
                            )
                        };
                        shared_probe_mlp_us = u128::try_from(shared_started.elapsed().as_micros())
                            .unwrap_or(u128::MAX);
                        let mut experts = Vec::with_capacity(route_ids.len());
                        for worker in workers {
                            let (loaded, worker_us) = worker
                                .join()
                                .map_err(|_| "Flash B1 routed prefetch worker panicked")?
                                .map_err(|error| {
                                    format!("Flash B1 routed prefetch worker failed: {error}")
                                })?;
                            shared_probe_worker_sum_us =
                                shared_probe_worker_sum_us.saturating_add(worker_us);
                            shared_probe_worker_max_us = shared_probe_worker_max_us.max(worker_us);
                            shared_probe_workers += 1;
                            experts.extend(loaded);
                        }
                        prefetched_routed_experts = Some(experts);
                        Ok(shared)
                    }
                })?
            }
        };
        loaded
    } else {
        let shared = if parity_dump.is_some() {
            step_layer_shared_expert_with_bf16(module, stream, &ffn_input, weights)?
        } else {
            (
                step_layer_shared_expert(module, stream, &ffn_input, weights)?,
                Vec::new(),
            )
        };
        shared_probe_mlp_us =
            u128::try_from(shared_started.elapsed().as_micros()).unwrap_or(u128::MAX);
        shared
    };
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(dir, "shared_out_bf16", &[rows, spec.hidden], &shared_bf16)?;
    }
    stage.shared_ns = fanout_shared_ns
        .unwrap_or_else(|| u64::try_from(shared_started.elapsed().as_nanos()).unwrap_or(u64::MAX));
    // Carry the shared window's own breakdown so the phase table no longer has
    // to attribute the routed read to `shared`: `main` is the shared MLP wall,
    // the worker numbers are the six routed lanes' own read walls.
    stage.shared_main_ns =
        u64::try_from(shared_probe_mlp_us.saturating_mul(1_000)).unwrap_or(u64::MAX);
    stage.shared_read_workers = shared_probe_workers;
    stage.shared_read_worker_sum_ns =
        u64::try_from(shared_probe_worker_sum_us.saturating_mul(1_000)).unwrap_or(u64::MAX);
    stage.shared_read_worker_max_ns =
        u64::try_from(shared_probe_worker_max_us.saturating_mul(1_000)).unwrap_or(u64::MAX);
    if shared_probe {
        let window_us = u128::from(stage.shared_ns) / 1_000;
        eprintln!(
            "SHAREDPROBE layer={} rows={} prefetch={} window_us={} mlp_us={} workers={} \
             worker_sum_us={} worker_max_us={} join_wait_us={}",
            weights.layer,
            rows,
            flash_routed_prefetch,
            window_us,
            shared_probe_mlp_us,
            shared_probe_workers,
            shared_probe_worker_sum_us,
            shared_probe_worker_max_us,
            window_us.saturating_sub(shared_probe_mlp_us),
        );
    }
    if let Some(timeline) = critical_path_timeline.as_mut() {
        timeline.shared_end_ns = timeline.now();
    }
    maybe_run_routed_qd4_benchmark(
        context,
        module,
        stream,
        &runtime.expert_shard,
        weights.layer,
        &ffn_input,
        &routes,
        &shared,
    )?;
    let routed_started = fanout_routed_started.unwrap_or_else(std::time::Instant::now);
    if let Some(timeline) = critical_path_timeline.as_mut() {
        timeline.routed_start_ns = timeline.now();
    }
    let (moe, routed_contributions) = if let Some(lanes) = qd4_lanes {
        if rows != 1 {
            return Err("QD4 full inference currently requires B=1/S=1".into());
        }
        let immutable_cache_enabled = qd4_immutable_cache.is_some();
        let plans: [v4_expert::RoutedExpertRangePlan; v4_router::V4_TOPK] = routes
            .ids
            .iter()
            .map(|&expert| {
                v4_expert::RoutedExpertRangePlan::new(
                    &runtime.expert_shard,
                    weights.layer,
                    u16::try_from(expert)?,
                )
            })
            .collect::<Result<Vec<_>, Box<dyn Error>>>()?
            .try_into()
            .map_err(|_| "QD4 route plan count changed")?;
        let qd4 = step_qd4_routed_once(
            lanes,
            qd4_immutable_cache,
            &runtime.expert_shard,
            weights.layer,
            &ffn_input,
            &routes,
            &shared,
            &plans,
            critical_path_origin,
            capture_routed_contributions,
        )?;
        // QD4 lanes overlap: the phase-profile child is their elapsed wall
        // scope, not the six lane-duration sum.
        stage.routed_read_ns = qd4.sample.read_wall_ns;
        stage.routed_setup_ns = 0;
        stage.routed_h2d_ns = qd4.sample.h2d_ns;
        stage.routed_kernel_ns = qd4.sample.kernel_ns;
        stage.routed_source_bytes = qd4
            .cache_miss_count
            .checked_mul(v4_expert::V4_ROUTED_EXPERT_BYTES)
            .ok_or("QD4 immutable cache routed source byte count overflow")?;
        if qd4.cache_miss_count == 0 && !immutable_cache_enabled {
            stage.routed_source_bytes = v4_expert::V4_ROUTED_EXPERT_BYTES * v4_router::V4_TOPK;
        }
        stage.routed_h2d_bytes = stage.routed_source_bytes;
        stage.routed_expert_loads = stage.routed_source_bytes / v4_expert::V4_ROUTED_EXPERT_BYTES;
        stage.routed_parallel_batch_wall_ns = Some(qd4.sample.inclusive_ns);
        stage.routed_parallel_read_horizon_ns = Some(qd4.sample.read_wall_ns);
        if let Some(timeline) = critical_path_timeline.as_mut() {
            timeline.routed = qd4.sample.timeline.clone();
        }
        (qd4.output, qd4.contributions)
    } else {
        let mut contributions: Vec<Vec<Option<Vec<f32>>>> = (0..rows)
            .map(|_| (0..spec.experts_per_token).map(|_| None).collect())
            .collect();
        let mut flash_traces = parity_dump.as_ref().map(|_| {
            (0..spec.experts_per_token)
                .map(|_| None)
                .collect::<Vec<Option<FlashExpertTrace>>>()
        });
        if let Some(outcomes) = fanout_lane_outcomes.take() {
            // The fan-out already ran every route slot on its own stream: this
            // only places the outputs and folds their per-expert telemetry, so
            // the routed row keeps the same terms as the pipelined drain.
            if rows != 1 || outcomes.len() != spec.experts_per_token {
                return Err("Flash B1 routed fan-out returned an incomplete route row".into());
            }
            stage.routed_prefetched = true;
            stage.routed_fanout = true;
            let mut slots = Vec::with_capacity(outcomes.len());
            for outcome in outcomes {
                if routes.ids[outcome.route_slot] != i32::from(outcome.expert_id) {
                    return Err("Flash B1 routed fan-out changed canonical route order".into());
                }
                let hit = outcome.hit;
                if hit {
                    stage.routed_cache_hits = stage.routed_cache_hits.saturating_add(1);
                } else {
                    stage.routed_read_ns = stage.routed_read_ns.saturating_add(outcome.read_ns);
                }
                let lane_bytes = outcome.lane.h2d_bytes();
                if !hit {
                    stage.routed_source_bytes =
                        stage.routed_source_bytes.saturating_add(lane_bytes);
                    stage.routed_expert_loads = stage.routed_expert_loads.saturating_add(1);
                }
                stage.routed_setup_ns = stage.routed_setup_ns.saturating_add(outcome.setup_ns);
                stage.routed_h2d_ns = stage
                    .routed_h2d_ns
                    .saturating_add((outcome.h2d_ms * 1_000_000.0) as u64);
                stage.routed_h2d_bytes = stage.routed_h2d_bytes.saturating_add(lane_bytes);
                stage.routed_kernel_ns = stage.routed_kernel_ns.saturating_add(outcome.kernel_ns);
                stage.routed_fanout_lane_max_ns =
                    stage.routed_fanout_lane_max_ns.max(outcome.lane_wall_ns);
                contributions[0][outcome.route_slot] = Some(outcome.output);
                if let Some(traces) = flash_traces.as_mut() {
                    traces[outcome.route_slot] = outcome.trace;
                }
                routed_lane_batch.push(outcome.lane);
                slots.push(outcome.slot);
            }
            if let Some(scratch) = routed_slot_scratch.as_deref_mut() {
                scratch.put_fanout_lanes(slots);
            }
        } else if let Some(reads) = prefetched_routed_lane_reads.take() {
            if rows != 1 || reads.len() != spec.experts_per_token {
                return Err("Flash B1 routed prefetch returned an incomplete route row".into());
            }
            let cache_owns_lanes =
                routed_slot_scratch.as_deref().is_some() && routed_cache_capacity > 0;
            if !cache_owns_lanes && routed_read_pool.is_none() {
                return Err("Flash B1 routed lane reads lost their pinned pool".into());
            }
            stage.routed_prefetched = true;
            // The weights are already page-locked in the lanes, so the only
            // per-expert host cost left is the H2D. One execution slot is still
            // enough: it is uploaded from a different lane each time and never
            // rebuilt once it exists.
            let mut recycled_slot = match routed_slot_scratch.as_deref_mut() {
                Some(scratch) => scratch.take_slot(),
                None => None,
            };
            let mut slot = match recycled_slot.take() {
                Some(slot) => slot,
                None => ExpertSlot::new_empty_for(spec, context, module, stream)?,
            };
            // Keep reading lanes empty so they can be handed straight back to
            // the pool or cache after the drain.
            for (route_slot, (expert_id, read_ns, lane)) in reads.into_iter().enumerate() {
                if routes.ids[route_slot] != i32::from(expert_id) {
                    return Err("Flash B1 routed prefetch changed canonical route order".into());
                }
                let hit = routed_lane_hits.get(route_slot).copied().unwrap_or(false);
                if hit {
                    stage.routed_cache_hits = stage.routed_cache_hits.saturating_add(1);
                } else {
                    stage.routed_read_ns = stage.routed_read_ns.saturating_add(read_ns);
                }
                let lane_bytes = lane.h2d_bytes();
                // A cache hit did not read these bytes from disk, so it does not
                // count as source; the H2D still happens for every slot.
                if !hit {
                    stage.routed_source_bytes =
                        stage.routed_source_bytes.saturating_add(lane_bytes);
                    stage.routed_expert_loads = stage.routed_expert_loads.saturating_add(1);
                }
                let setup_started = std::time::Instant::now();
                slot.upload_lane(&lane)?;
                stage.routed_setup_ns = stage.routed_setup_ns.saturating_add(
                    u64::try_from(setup_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
                stage.routed_h2d_ns = stage
                    .routed_h2d_ns
                    .saturating_add((slot.weight_h2d_ms * 1_000_000.0) as u64);
                stage.routed_h2d_bytes = stage.routed_h2d_bytes.saturating_add(lane_bytes);
                routed_lane_batch.push(lane);
                let input = &ffn_input[..spec.hidden];
                let (output, kernel_ns, trace) = if parity_dump.is_some() {
                    let (output, kernel_ns, trace) =
                        slot.execute_with_flash_trace(input, routes.weights[route_slot])?;
                    (output, kernel_ns, Some(trace))
                } else {
                    let (output, kernel_ns) = slot.execute(input, routes.weights[route_slot])?;
                    (output, kernel_ns, None)
                };
                stage.routed_kernel_ns = stage.routed_kernel_ns.saturating_add(kernel_ns);
                contributions[0][route_slot] = Some(output);
                if let Some(traces) = flash_traces.as_mut() {
                    traces[route_slot] = trace;
                }
            }
            recycled_slot = Some(slot);
            if let (Some(scratch), Some(slot)) =
                (routed_slot_scratch.as_deref_mut(), recycled_slot.take())
            {
                scratch.put_slot(slot);
            }
        } else if let Some(experts) = prefetched_routed_experts.take() {
            if rows != 1 || experts.len() != spec.experts_per_token {
                return Err("Flash B1 routed prefetch returned an incomplete route row".into());
            }
            stage.routed_prefetched = true;
            // The experts this layer visits all share one shape, so keep one
            // slot and restage it instead of page-locking six sets of staging
            // buffers. A request-scoped scratch keeps that slot across layers
            // too: the page-lock is 17 ms and would otherwise be paid once per
            // layer instead of once per request.
            let mut recycled_slot = match routed_slot_scratch.as_deref_mut() {
                Some(scratch) => scratch.take_slot(),
                None => None,
            };
            for (route_slot, (expert_id, expert)) in experts.into_iter().enumerate() {
                if routes.ids[route_slot] != i32::from(expert_id) {
                    return Err("Flash B1 routed prefetch changed canonical route order".into());
                }
                stage.routed_read_ns = stage
                    .routed_read_ns
                    .saturating_add((expert.read_ms * 1_000_000.0) as u64);
                stage.routed_alloc_ns = stage
                    .routed_alloc_ns
                    .saturating_add((expert.alloc_ms * 1_000_000.0) as u64);
                stage.routed_source_bytes =
                    stage.routed_source_bytes.saturating_add(expert.h2d_bytes());
                stage.routed_expert_loads = stage.routed_expert_loads.saturating_add(1);
                let setup_started = std::time::Instant::now();
                let mut slot = ExpertSlot::new_or_restage(
                    recycled_slot.take(),
                    context,
                    module,
                    stream,
                    &expert,
                )?;
                stage.routed_setup_ns = stage.routed_setup_ns.saturating_add(
                    u64::try_from(setup_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
                stage.routed_h2d_ns = stage
                    .routed_h2d_ns
                    .saturating_add((slot.weight_h2d_ms * 1_000_000.0) as u64);
                stage.routed_h2d_bytes = stage.routed_h2d_bytes.saturating_add(expert.h2d_bytes());
                let input = &ffn_input[..spec.hidden];
                let (output, kernel_ns, trace) = if parity_dump.is_some() {
                    let (output, kernel_ns, trace) =
                        slot.execute_with_flash_trace(input, routes.weights[route_slot])?;
                    (output, kernel_ns, Some(trace))
                } else {
                    let (output, kernel_ns) = slot.execute(input, routes.weights[route_slot])?;
                    (output, kernel_ns, None)
                };
                stage.routed_kernel_ns = stage.routed_kernel_ns.saturating_add(kernel_ns);
                contributions[0][route_slot] = Some(output);
                if let Some(traces) = flash_traces.as_mut() {
                    traces[route_slot] = trace;
                }
                recycled_slot = Some(slot);
            }
            if let (Some(scratch), Some(slot)) =
                (routed_slot_scratch.as_deref_mut(), recycled_slot.take())
            {
                scratch.put_slot(slot);
            }
        } else {
            let mut expert_union = routes
                .ids
                .iter()
                .map(|&id| u16::try_from(id))
                .collect::<Result<Vec<_>, _>>()?;
            expert_union.sort_unstable();
            expert_union.dedup();
            for expert_id in expert_union {
                let mut temporary_slot = None;
                let mut load_slot = || -> Result<ExpertSlot<'module>, Box<dyn Error>> {
                    let expert = v4_expert::RoutedExpert::load_layer_for(
                        spec,
                        &runtime.expert_shard,
                        weights.layer,
                        expert_id,
                    )?;
                    stage.routed_read_ns = stage
                        .routed_read_ns
                        .saturating_add((expert.read_ms * 1_000_000.0) as u64);
                    stage.routed_alloc_ns = stage
                        .routed_alloc_ns
                        .saturating_add((expert.alloc_ms * 1_000_000.0) as u64);
                    stage.routed_source_bytes =
                        stage.routed_source_bytes.saturating_add(expert.h2d_bytes());
                    stage.routed_expert_loads = stage.routed_expert_loads.saturating_add(1);
                    let setup_started = std::time::Instant::now();
                    let slot = ExpertSlot::new(context, module, stream, &expert)?;
                    stage.routed_setup_ns = stage.routed_setup_ns.saturating_add(
                        u64::try_from(setup_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                    stage.routed_h2d_ns = stage
                        .routed_h2d_ns
                        .saturating_add((slot.weight_h2d_ms * 1_000_000.0) as u64);
                    stage.routed_h2d_bytes =
                        stage.routed_h2d_bytes.saturating_add(expert.h2d_bytes());
                    Ok(slot)
                };
                let slot = if let Some(expert_slots) = expert_slots.as_deref_mut() {
                    if expert_slots.contains_key(&expert_id) {
                        expert_slots
                            .get_mut(&expert_id)
                            .ok_or("retained expert slot disappeared")?
                    } else if should_retain_layer_expert(expert_slots.len()) {
                        expert_slots.insert(expert_id, load_slot()?);
                        expert_slots
                            .get_mut(&expert_id)
                            .ok_or("expert slot disappeared after insertion")?
                    } else {
                        temporary_slot.insert(load_slot()?)
                    }
                } else {
                    temporary_slot.insert(load_slot()?)
                };
                drop(load_slot);
                for row in 0..rows {
                    for route_slot in 0..spec.experts_per_token {
                        let route = row * spec.experts_per_token + route_slot;
                        if routes.ids[route] == i32::from(expert_id) {
                            let input = &ffn_input[row * spec.hidden..(row + 1) * spec.hidden];
                            contributions[row][route_slot] = Some({
                                let (output, kernel_ns, trace) = if parity_dump.is_some() {
                                    let (output, kernel_ns, trace) = slot
                                        .execute_with_flash_trace(input, routes.weights[route])?;
                                    (output, kernel_ns, Some(trace))
                                } else {
                                    let (output, kernel_ns) =
                                        slot.execute(input, routes.weights[route])?;
                                    (output, kernel_ns, None)
                                };
                                stage.routed_kernel_ns =
                                    stage.routed_kernel_ns.saturating_add(kernel_ns);
                                if let Some(traces) = flash_traces.as_mut() {
                                    if row != 0 {
                                        return Err(
                                            "Flash parity dump requires exactly one row".into()
                                        );
                                    }
                                    traces[route_slot] = trace;
                                }
                                output
                            });
                        }
                    }
                }
            }
        }
        // Give the pinned lanes back so the next layer reads into the same
        // page-locked memory instead of locking a fresh set. When the identity
        // cache owns them, they go back under this layer's keys so a later token
        // can hit; otherwise they return to the pool.
        if !routed_lane_batch.is_empty() {
            let route_ids = routes.ids.clone();
            match routed_slot_scratch.as_deref_mut() {
                Some(scratch) if routed_cache_capacity > 0 => {
                    scratch.give_cache_lanes(
                        weights.layer,
                        &route_ids,
                        std::mem::take(&mut routed_lane_batch),
                    );
                }
                _ => {
                    if let Some(pool) = routed_read_pool.as_mut() {
                        pool.give_lanes(std::mem::take(&mut routed_lane_batch));
                    }
                }
            }
        }
        if let (Some(scratch), Some(pool)) =
            (routed_slot_scratch.as_deref_mut(), routed_read_pool.take())
        {
            scratch.put_pool(pool);
        }
        let mut moe = Vec::with_capacity(rows * spec.hidden);
        let mut routed_sum = parity_dump
            .as_ref()
            .map(|_| Vec::with_capacity(rows * spec.hidden));
        for row in 0..rows {
            let routed = (0..spec.experts_per_token)
                .map(|slot| {
                    Ok((
                        u16::try_from(routes.ids[row * spec.experts_per_token + slot])?,
                        contributions[row][slot]
                            .as_deref()
                            .ok_or("missing routed expert contribution")?,
                    ))
                })
                .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
            if let Some(routed_sum) = routed_sum.as_mut() {
                let (row_moe, row_routed_sum) =
                    v4_expert::reduce_moe_canonical_with_routed_sum_for(
                        spec,
                        &routed,
                        &shared[row * spec.hidden..(row + 1) * spec.hidden],
                    )?;
                moe.extend(row_moe);
                routed_sum.extend(row_routed_sum);
            } else {
                moe.extend(v4_expert::reduce_moe_canonical_for(
                    spec,
                    &routed,
                    &shared[row * spec.hidden..(row + 1) * spec.hidden],
                )?);
            }
        }
        if let Some(dir) = parity_dump.as_deref() {
            let traces = flash_traces
                .ok_or("Flash parity expert traces were not initialized")?
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .ok_or("Flash parity route slot trace is incomplete")?;
            let mut input_fp8 = Vec::with_capacity(spec.experts_per_token * spec.hidden);
            let mut input_scale =
                Vec::with_capacity(spec.experts_per_token * spec.hidden / v4_state::FP8_BLOCK);
            let mut w1 = Vec::with_capacity(spec.experts_per_token * spec.moe_intermediate);
            let mut w3 = Vec::with_capacity(spec.experts_per_token * spec.moe_intermediate);
            let mut swiglu = Vec::with_capacity(spec.experts_per_token * spec.moe_intermediate);
            let mut w2_input_fp8 =
                Vec::with_capacity(spec.experts_per_token * spec.moe_intermediate);
            let mut w2_input_scale = Vec::with_capacity(
                spec.experts_per_token * spec.moe_intermediate / v4_state::FP8_BLOCK,
            );
            let mut expert_out = Vec::with_capacity(spec.experts_per_token * spec.hidden);
            for trace in traces {
                input_fp8.extend(trace.input_fp8);
                input_scale.extend(trace.input_scale);
                w1.extend(trace.w1);
                w3.extend(trace.w3);
                swiglu.extend(trace.swiglu);
                w2_input_fp8.extend(trace.w2_input_fp8);
                w2_input_scale.extend(trace.w2_input_scale);
                expert_out.extend(trace.output);
            }
            flash_parity_dump_u8(
                dir,
                "expert_input_fp8_e4m3",
                &[rows, spec.experts_per_token, spec.hidden],
                &input_fp8,
            )?;
            flash_parity_dump_u8(
                dir,
                "expert_input_scale_e8m0",
                &[
                    rows,
                    spec.experts_per_token,
                    spec.hidden / v4_state::FP8_BLOCK,
                ],
                &input_scale,
            )?;
            flash_parity_dump_u16(
                dir,
                "routed_w1_bf16",
                &[rows, spec.experts_per_token, spec.moe_intermediate],
                &w1,
            )?;
            flash_parity_dump_u16(
                dir,
                "routed_w3_bf16",
                &[rows, spec.experts_per_token, spec.moe_intermediate],
                &w3,
            )?;
            flash_parity_dump_u16(
                dir,
                "swiglu_bf16",
                &[rows, spec.experts_per_token, spec.moe_intermediate],
                &swiglu,
            )?;
            flash_parity_dump_u8(
                dir,
                "w2_input_fp8_e4m3",
                &[rows, spec.experts_per_token, spec.moe_intermediate],
                &w2_input_fp8,
            )?;
            flash_parity_dump_u8(
                dir,
                "w2_input_scale_e8m0",
                &[
                    rows,
                    spec.experts_per_token,
                    spec.moe_intermediate / v4_state::FP8_BLOCK,
                ],
                &w2_input_scale,
            )?;
            flash_parity_dump_u16(
                dir,
                "routed_expert_out_bf16",
                &[rows, spec.experts_per_token, spec.hidden],
                &expert_out,
            )?;
            flash_parity_dump_f32(
                dir,
                "routed_sum_f32",
                &[rows, spec.hidden],
                routed_sum
                    .as_deref()
                    .ok_or("Flash parity routed sum disappeared")?,
            )?;
        }
        let audit = if capture_routed_contributions {
            Some(
                (0..spec.experts_per_token)
                    .map(|slot| {
                        contributions[0][slot]
                            .take()
                            .ok_or("routed contribution disappeared before audit")
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            )
        } else {
            None
        };
        (moe, audit)
    };
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(dir, "moe_out_bf16", &[rows, spec.hidden], &moe)?;
    }
    if let Some(timeline) = critical_path_timeline.as_mut() {
        timeline.routed_end_ns = timeline.now();
        timeline.hc_post_start_ns = timeline.now();
    }
    let output = step_l0_hc_post(
        module,
        stream,
        &moe,
        &after_attention,
        &ffn_hc.post,
        &ffn_hc.comb,
    )?;
    if let Some(dir) = parity_dump.as_deref() {
        flash_parity_dump_u16(
            dir,
            "block_output_hidden_bf16",
            &[rows, v4_state::HC, spec.hidden],
            &output,
        )?;
    }
    maybe_write_v4_audit_u16(weights.layer, "hidden", &output)?;
    if let Some((state, scratch, prepared, audit_expected_compressed_prefix)) = generic_prepared {
        stage.routed_ns = u64::try_from(routed_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let commit_started = std::time::Instant::now();
        let committed = commit_generic_device_attention_row(state, scratch, prepared, stream)?;
        if let Some(expected_prefix) = audit_expected_compressed_prefix {
            let actual = state.compressed_kv.to_host_vec(stream)?;
            let actual_prefix = actual
                .get(..expected_prefix.len())
                .ok_or("generic post-commit boundary audit device prefix is incomplete")?;
            check_compressed_boundary_bf16(
                "post_commit_compressed_prefix",
                weights.layer,
                start_pos,
                0,
                v4_state::Q_HEAD_DIM,
                expected_prefix,
                actual_prefix,
            )?;
        }
        stage.commit_ns = u64::try_from(commit_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if committed.output != after_attention {
            return Err("generic stationary attention commit output drifted".into());
        }
    } else {
        stage.routed_ns = u64::try_from(routed_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    }
    if let Some(timeline) = critical_path_timeline.as_mut() {
        timeline.hc_post_end_ns = timeline.now();
        timeline.output_ready_ns = timeline.now();
    }
    let routed_audit = routed_contributions.map(|contributions| RoutedExecutionAudit {
        after_attention_digest: fnv1a_u16(&after_attention),
        ffn_input_digest: fnv1a_u16(&ffn_input),
        shared_digest: fnv1a_f32(&shared),
        moe_digest: fnv1a_u16(&moe),
        contributions,
    });
    Ok(RealLayerRun {
        output,
        attention_output,
        routes,
        attention_topk,
        attention_topk_digest,
        attention_topk_per_row,
        device_transfer,
        indexer_topk_gpu_ns,
        stage,
        critical_path_timeline,
        routed_audit,
    })
}

/// Default-on switch for Phase 2.1 intra-layer expert deduplication + batched
/// prefill (`COLIBRI_V4_BATCHED_PREFILL=0` falls back to serial chunking).
pub(crate) fn flash_batched_prefill_enabled() -> Result<bool, Box<dyn Error>> {
    let value = std::env::var_os("COLIBRI_V4_BATCHED_PREFILL");
    parse_default_true_zero_one_flag("COLIBRI_V4_BATCHED_PREFILL", value.as_deref())
}

/// Rolls back any un-finalized VRAM L1 cache leases (aborting fills and
/// releasing hit pins) on error paths after streams have been drained.
fn rollback_vram_plans(cache: Option<&mut VramRoutedExpertCache>, plans: Vec<VramPreparedAccess>) {
    if let Some(cache) = cache {
        for plan in plans {
            match plan {
                VramPreparedAccess::Hit(lease) => cache.release_hit_after_sync(lease),
                VramPreparedAccess::AdmitFill(lease) => cache.abort_fill(lease),
                VramPreparedAccess::Bypass => {}
            }
        }
    }
}

/// Target metadata for Module C cross-layer speculative expert prefetch (`L -> L+1`).
pub(crate) enum NextLayerPrefetchTarget<'a> {
    /// Deterministic `L0..2` hash layer (`tid2eid` known ahead of time, 0% waste).
    Hash {
        next_layer: usize,
        shard: std::sync::Arc<safetensors::ShardFile>,
        hash_ids: &'a [i64],
    },
    /// Learned `L3..42` layer already resident in VRAM (Predictor B from `after_attention_L`).
    Learned {
        next_layer: usize,
        weights: &'a LayerDeviceWeights,
        shard: std::sync::Arc<safetensors::ShardFile>,
    },
}

type PlannedNextLayerPrefetch = Option<(usize, std::sync::Arc<safetensors::ShardFile>, Vec<u16>)>;
type FastRoutedDispatchOutput = (
    Result<(), Box<dyn Error>>,
    u64,
    std::time::Instant,
    Result<PlannedNextLayerPrefetch, Box<dyn Error>>,
);

#[allow(clippy::too_many_arguments)]
fn predict_next_layer_candidates(
    module: &kernels::LoadedModule,
    after_attention_dev: &DeviceBuffer<u16>,
    spec: &v4_spec::V4Spec,
    score_arm: FlashRouterScoreArm,
    target: Option<&NextLayerPrefetchTarget<'_>>,
    prefetch_pool: Option<&ExpertPrefetchPool>,
    predictor: Option<&mut CrossLayerRouterPredictor>,
    cancel_token: &std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<PlannedNextLayerPrefetch, Box<dyn Error>> {
    if cancel_token.load(std::sync::atomic::Ordering::Acquire) {
        return Ok(None);
    }
    let (Some(target), Some(_pool)) = (target, prefetch_pool) else {
        return Ok(None);
    };
    match target {
        NextLayerPrefetchTarget::Hash {
            next_layer,
            shard,
            hash_ids,
        } => {
            let candidates = hash_ids_to_u16_candidates(spec, hash_ids);
            Ok(Some((
                *next_layer,
                std::sync::Arc::clone(shard),
                candidates,
            )))
        }
        NextLayerPrefetchTarget::Learned {
            next_layer,
            weights,
            shard,
        } => {
            if let Some(predictor) = predictor {
                let top6 =
                    predictor.predict_top6(module, after_attention_dev, weights, score_arm)?;
                // Trim rank-5 (6th predicted expert) for learned layers: empirically
                // the lowest-margin borderline slot (13-42% precision), cutting ~45%
                // of wasted NVMe reads while keeping >80% of speculative hits.
                Ok(Some((
                    *next_layer,
                    std::sync::Arc::clone(shard),
                    top6[..5].to_vec(),
                )))
            } else {
                Ok(None)
            }
        }
    }
}

fn submit_planned_next_layer_prefetch(
    planned: Option<(usize, std::sync::Arc<safetensors::ShardFile>, Vec<u16>)>,
    vram_cache: Option<&VramRoutedExpertCache>,
    prefetch_pool: Option<&ExpertPrefetchPool>,
    cancel_token: &std::sync::Arc<std::sync::atomic::AtomicBool>,
) {
    if cancel_token.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let (Some((next_layer, shard, candidates)), Some(pool)) = (planned, prefetch_pool) else {
        return;
    };
    let cap = pool.prefetch_cap();
    let missing = plan_prefetch_targets(next_layer, &candidates, vram_cache, cap);
    if !missing.is_empty() {
        pool.submit_layer_prefetch(next_layer, shard, &missing, cancel_token);
    }
}

/// Phase 1 GPU-resident single-token Flash-0731 layer execution.
///
/// Keeps `after_attention`, FFN mHC, Router, single-pass FP8 activation
/// quantization, Shared MLP, all 6 routed experts, canonical MoE reduction, and
/// FFN `hc_post` resident on GPU using preallocated scratches, persistent
/// 6-thread worker pool (only woken for actual disk misses), non-blocking
/// weight uploads, GPU-resident KV cache, optional VRAM L1 routed-expert cache
/// (zero disk + zero H2D + zero D2D, dispatched directly on the main thread to
/// avoid WDDM context-lock contention), and Module C cross-layer speculative
/// expert prefetch into an isolated host pinned ring.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_flash_layer_device_fast<'module>(
    context: &std::sync::Arc<CudaContext>,
    module: &'module kernels::LoadedModule,
    stream: &std::sync::Arc<CudaStream>,
    flash_cublas: Option<&FlashCublasSession>,
    runtime: &LoadedLayerRuntime,
    cached_gate_f32: Option<&DeviceBuffer<f32>>,
    hash_ids: &[i64],
    hidden: &[u16],
    token_position: usize,
    persistent: &mut v4_state::V4SerialPersistentState,
    strict_scratch: Option<&mut StrictCompressorScratch>,
    routed_slot_scratch: &mut RoutedSlotScratch<'module>,
    attention_scratch: &mut AttentionDeviceScratch,
    device_kv: Option<&mut DeviceLayerKvCache>,
    ffn_scratch: &mut FfnDeviceScratch,
    mut vram_expert_cache: Option<&mut VramRoutedExpertCache>,
    compute_state_digests: bool,
    next_layer_prefetch: Option<NextLayerPrefetchTarget<'_>>,
    expert_prefetch_pool: Option<&ExpertPrefetchPool>,
    cross_layer_predictor: Option<&mut CrossLayerRouterPredictor>,
    cancel_token: &std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<(Vec<u16>, B2LayerDigest, LayerStageTelemetry), Box<dyn Error>> {
    if cancel_token.load(std::sync::atomic::Ordering::Acquire) {
        return Err(Box::new(FlashServeCancelled));
    }
    let weights = &runtime.weights;
    let spec = weights.spec;
    let layer = weights.layer;
    let ept = spec.experts_per_token;
    if spec != &v4_spec::FLASH_0731
        || ept != 6
        || ffn_scratch.rows != 1
        || hidden.len() != v4_state::HC * spec.hidden
    {
        return Err("Flash fast GPU layer path contract mismatch".into());
    }
    let score_arm = flash_router_score_arm(spec)?;
    persistent.with_layer_mut(layer, |state| {
        let mut stage = LayerStageTelemetry::default();
        let attention = step_real_layer_attention_rows_device_ex(
            module,
            stream,
            flash_cublas,
            runtime,
            hidden,
            token_position,
            state,
            flash_cublas.map(|session| &session.cublas),
            strict_scratch,
            attention_scratch,
            device_kv,
            true,
        )?;
        stage.attention_ns = attention.attention_ns;
        stage.commit_ns = attention.commit_ns;

        if cancel_token.load(std::sync::atomic::Ordering::Acquire) {
            return Err(Box::new(FlashServeCancelled).into());
        }

        let router_started = std::time::Instant::now();
        let routes = ffn_scratch.run_mhc_and_router_from_device(
            module,
            stream,
            flash_cublas,
            weights,
            cached_gate_f32,
            Some(&attention_scratch.after_attention),
            hash_ids,
        )?;
        stage.router_ns = u64::try_from(router_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if routes.ids.len() != ept || routes.weights.len() != ept {
            return Err("Flash fast GPU router returned an incomplete route row".into());
        }
        let mut sorted_pairs = [(0_u16, 0_usize); 6];
        for (slot_idx, pair) in sorted_pairs[..ept].iter_mut().enumerate() {
            let expert_id = u16::try_from(routes.ids[slot_idx])?;
            if usize::from(expert_id) >= spec.routed_experts {
                return Err(format!("invalid routed expert id {expert_id}").into());
            }
            *pair = (expert_id, slot_idx);
        }
        sorted_pairs.sort_unstable_by_key(|(expert_id, _)| *expert_id);
        for pair in sorted_pairs.windows(2) {
            if pair[0].0 == pair[1].0 {
                return Err(format!("duplicate routed expert id {}", pair[0].0).into());
            }
        }

        let gpu_window_width = fanout_gpu_window()?;
        routed_slot_scratch.ensure_worker_pool(context, ept)?;
        let routed_cache_capacity = routed_expert_cache_capacity();
        if routed_cache_capacity > 0 {
            routed_slot_scratch.ensure_cache(context, spec, routed_cache_capacity)?;
        }
        let mut slots = routed_slot_scratch.take_fanout_lanes(ept, spec, context, module)?;
        let mut routed_read_pool = if routed_cache_capacity == 0 {
            match routed_slot_scratch.take_pool() {
                Some(pool) if pool.shapes_match(spec) => Some(pool),
                _ => match RoutedReadPool::new(context, spec) {
                    Ok(pool) => Some(pool),
                    Err(error) => {
                        routed_slot_scratch.put_fanout_lanes(slots);
                        return Err(error);
                    }
                },
            }
        } else {
            None
        };

        // Plan all 6 experts on the main thread in canonical ascending expert_id
        // order (lock-free during worker execution).
        let vram_stats_before = vram_expert_cache
            .as_deref()
            .filter(|cache| cache.is_enabled())
            .map(VramRoutedExpertCache::stats);
        let mut vram_plans: Vec<VramPreparedAccess> =
            (0..ept).map(|_| VramPreparedAccess::Bypass).collect();
        if let Some(cache) = vram_expert_cache
            .as_deref_mut()
            .filter(|cache| cache.is_enabled())
        {
            for &(expert_id, route_slot) in &sorted_pairs[..ept] {
                vram_plans[route_slot] =
                    cache.prepare_access(layer, expert_id, VramAccessMode::Decode, stream);
            }
        }

        let mut needed_miss_ids: Vec<u16> = Vec::with_capacity(ept);
        for (route_slot, plan) in vram_plans.iter().enumerate() {
            if !matches!(plan, VramPreparedAccess::Hit(_)) {
                needed_miss_ids.push(u16::try_from(routes.ids[route_slot])?);
            }
        }
        let miss_count = needed_miss_ids.len();
        if let Some(pool) = expert_prefetch_pool {
            pool.prepare_consume_for_layer(layer, &needed_miss_ids);
        }

        let (mut lanes, lane_hits): (Vec<Option<RoutedReadLane>>, Vec<bool>) =
            if routed_cache_capacity > 0 {
                let mut miss_slots = Vec::with_capacity(ept);
                let mut miss_route_ids = Vec::with_capacity(ept);
                for (route_slot, plan) in vram_plans.iter().enumerate() {
                    if !matches!(plan, VramPreparedAccess::Hit(_)) {
                        miss_slots.push(route_slot);
                        miss_route_ids.push(routes.ids[route_slot]);
                    }
                }
                let (taken_lanes, taken_hits) = if miss_route_ids.is_empty() {
                    (Vec::new(), Vec::new())
                } else {
                    match routed_slot_scratch.take_cache_lanes(layer, &miss_route_ids) {
                        Ok(taken) => taken,
                        Err(error) => {
                            rollback_vram_plans(vram_expert_cache.as_deref_mut(), vram_plans);
                            routed_slot_scratch.put_fanout_lanes(slots);
                            return Err(error);
                        }
                    }
                };
                let mut opt_lanes: Vec<Option<RoutedReadLane>> = (0..ept).map(|_| None).collect();
                let mut hits = vec![false; ept];
                for ((slot_idx, lane), hit) in
                    miss_slots.into_iter().zip(taken_lanes).zip(taken_hits)
                {
                    opt_lanes[slot_idx] = Some(lane);
                    hits[slot_idx] = hit;
                }
                (opt_lanes, hits)
            } else {
                let pool_lanes = routed_read_pool
                    .as_mut()
                    .ok_or("routed read pool disappeared")?
                    .take_lanes();
                (pool_lanes.into_iter().map(Some).collect(), vec![false; ept])
            };

        let gpu_window = (gpu_window_width > 0).then(|| FanoutGpuWindow::new(gpu_window_width));
        let gpu_window_ref = &gpu_window;
        let shard = runtime.expert_shard.as_ref();
        let ffn_fp8 = &ffn_scratch.ffn_fp8;
        let ffn_fp8_scales = &ffn_scratch.ffn_fp8_scales;
        let ffn_fp8_ready = &ffn_scratch.ffn_fp8_ready;
        let shared_mlp = &mut ffn_scratch.shared_mlp;

        #[derive(Default)]
        struct FastLaneStats {
            read_ns: u64,
            setup_ns: u64,
            lane_wall_ns: u64,
            lane_bytes: usize,
            vram_hit: bool,
            host_hit: bool,
        }
        let mut lane_results: Vec<Result<FastLaneStats, String>> = (0..ept)
            .map(|_| Err("Flash fast GPU routed worker did not complete".to_owned()))
            .collect();
        let mut lane_read_valid: Vec<bool> = lane_hits.clone();
        // Prefetched pinned host lane leases live through `slot.complete.synchronize()`
        // (and error stream sync) so async H2D never races with slot recycling.
        let mut prefetched_leases: Vec<Option<PrefetchedLaneLease>> =
            (0..ept).map(|_| None).collect();

        let mut next_prefetch_submitted = false;
        let shared_started = std::time::Instant::now();
        let dispatch_res: Result<FastRoutedDispatchOutput, String> = if gpu_window_ref.is_none()
            && miss_count == 0
        {
            // P2.1 fast path (all 6 VRAM L1 hits): skip waking worker threads
            // completely and enqueue Shared MLP + all 6 hit lanes directly on
            // the main thread across their 7 independent CUDA streams (zero
            // WDDM CUDA context mutex contention).
            let shared_res = shared_mlp.run(module, stream, weights, ffn_fp8, ffn_fp8_scales);
            let shared_ns = u64::try_from(shared_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let routed_started = std::time::Instant::now();
            if shared_res.is_ok() {
                for (route_slot, ((slot, vram_plan), out_res)) in slots
                    .iter_mut()
                    .zip(vram_plans.iter())
                    .zip(lane_results.iter_mut())
                    .enumerate()
                {
                    let lane_started = std::time::Instant::now();
                    let route_weight = routes.weights[route_slot];
                    *out_res = match vram_plan {
                        VramPreparedAccess::Hit(hit_lease) => slot
                            .execute_prequantized_device_no_d2h_with_weights(
                                ffn_fp8,
                                ffn_fp8_scales,
                                ffn_fp8_ready,
                                route_weight,
                                hit_lease.weights_ref(),
                            )
                            .map(|()| FastLaneStats {
                                read_ns: 0,
                                setup_ns: 0,
                                lane_wall_ns: u64::try_from(lane_started.elapsed().as_nanos())
                                    .unwrap_or(u64::MAX),
                                lane_bytes: 0,
                                vram_hit: true,
                                host_hit: false,
                            })
                            .map_err(|error| error.to_string()),
                        _ => Err("all-hit VRAM fast path received non-hit plan".to_owned()),
                    };
                }
            }
            // Module C zero-NVMe-contention Case A (`miss_count == 0`):
            // Launch L+1 predictor AFTER all 7 GPU FFN streams are already running
            // so the 0.17 ms predictor hides 100% behind GPU execution while L+1
            // disk reads still overlap L FFN + L Reduce/hc_post + L+1 Attn + Router.
            let predict_res = if shared_res.is_ok() {
                predict_next_layer_candidates(
                    module,
                    &attention_scratch.after_attention,
                    spec,
                    score_arm,
                    next_layer_prefetch.as_ref(),
                    expert_prefetch_pool,
                    cross_layer_predictor,
                    cancel_token,
                )
            } else {
                Ok(None)
            };
            if let Ok(planned) = predict_res {
                submit_planned_next_layer_prefetch(
                    planned,
                    vram_expert_cache.as_deref(),
                    expert_prefetch_pool,
                    cancel_token,
                );
                next_prefetch_submitted = true;
                Ok((shared_res, shared_ns, routed_started, Ok(None)))
            } else {
                Ok((shared_res, shared_ns, routed_started, predict_res))
            }
        } else {
            let worker_pool = match routed_slot_scratch.take_worker_pool() {
                Some(pool) => pool,
                None => {
                    rollback_vram_plans(vram_expert_cache.as_deref_mut(), vram_plans);
                    routed_slot_scratch.put_fanout_lanes(slots);
                    if routed_cache_capacity > 0 {
                        let mut ret_ids = Vec::with_capacity(ept);
                        let mut ret_lanes = Vec::with_capacity(ept);
                        let mut ret_valid = Vec::with_capacity(ept);
                        for (idx, lane_opt) in lanes.into_iter().enumerate() {
                            if let Some(lane) = lane_opt {
                                ret_ids.push(routes.ids[idx]);
                                ret_lanes.push(lane);
                                ret_valid.push(lane_hits[idx]);
                            }
                        }
                        if !ret_lanes.is_empty() {
                            routed_slot_scratch
                                .give_cache_lanes_checked(layer, &ret_ids, ret_lanes, &ret_valid);
                        }
                    } else if let Some(mut pool) = routed_read_pool.take() {
                        pool.give_lanes(lanes.into_iter().flatten().collect());
                        routed_slot_scratch.put_pool(pool);
                    }
                    return Err("persistent routed worker pool disappeared".into());
                }
            };

            // P2.1 mixed fast path: when `gpu_window` is disabled, dispatch ONLY
            // the `miss_count` miss lanes to `worker_pool` and launch Shared MLP
            // plus all `VramHit` lanes directly on the main thread.
            let mut tasks: Vec<Box<dyn FnOnce() + Send + '_>> = Vec::with_capacity(ept);
            let mut main_hits: Vec<(
                &mut ExpertSlot<'module>,
                &VramPreparedAccess,
                &mut Result<FastLaneStats, String>,
                f32,
            )> = Vec::with_capacity(ept);

            for (route_slot, (((((lane_opt, slot), vram_plan), out_res), valid_out), lease_out)) in
                lanes
                    .iter_mut()
                    .zip(slots.iter_mut())
                    .zip(vram_plans.iter_mut())
                    .zip(lane_results.iter_mut())
                    .zip(lane_read_valid.iter_mut())
                    .zip(prefetched_leases.iter_mut())
                    .enumerate()
            {
                let host_hit = lane_hits[route_slot];
                let expert_id = u16::try_from(routes.ids[route_slot])?;
                let route_weight = routes.weights[route_slot];
                if gpu_window_ref.is_none() && matches!(vram_plan, VramPreparedAccess::Hit(_)) {
                    main_hits.push((slot, &*vram_plan, out_res, route_weight));
                    continue;
                }
                let cancel_ref = cancel_token;
                tasks.push(Box::new(move || {
                    let res = (|| -> Result<FastLaneStats, String> {
                        let lane_started = std::time::Instant::now();
                        if cancel_ref.load(std::sync::atomic::Ordering::Acquire) {
                            return Err("CANCELLED".to_owned());
                        }
                        match vram_plan {
                            VramPreparedAccess::Hit(hit_lease) => {
                                let _gpu_gate =
                                    gpu_window_ref.as_ref().map(FanoutGpuWindow::acquire);
                                slot.execute_prequantized_device_no_d2h_with_weights(
                                    ffn_fp8,
                                    ffn_fp8_scales,
                                    ffn_fp8_ready,
                                    route_weight,
                                    hit_lease.weights_ref(),
                                )
                                .map_err(|error| error.to_string())?;
                                if gpu_window_ref.is_some() {
                                    slot.complete
                                        .synchronize()
                                        .map_err(|error| error.to_string())?;
                                }
                                Ok(FastLaneStats {
                                    read_ns: 0,
                                    setup_ns: 0,
                                    lane_wall_ns: u64::try_from(lane_started.elapsed().as_nanos())
                                        .unwrap_or(u64::MAX),
                                    lane_bytes: 0,
                                    vram_hit: true,
                                    host_hit: false,
                                })
                            }
                            VramPreparedAccess::AdmitFill(fill_lease) => {
                                let mut read_ns = 0_u64;
                                let active_lane: &RoutedReadLane = if host_hit {
                                    lane_opt.as_ref().ok_or_else(|| {
                                        "VRAM fill slot missing host-cached lane".to_owned()
                                    })?
                                } else {
                                    let wait_started = std::time::Instant::now();
                                    let prefetched = expert_prefetch_pool.and_then(|pool| {
                                        pool.take_ready_or_wait(layer, expert_id, true)
                                    });
                                    if let Some(lease) = prefetched {
                                        read_ns = u64::try_from(wait_started.elapsed().as_nanos())
                                            .unwrap_or(u64::MAX);
                                        *lease_out = Some(lease);
                                        lease_out.as_ref().expect("just stored").lane()
                                    } else {
                                        let _io_permit = expert_prefetch_pool
                                            .map(ExpertPrefetchPool::acquire_real_io_permit);
                                        if cancel_ref.load(std::sync::atomic::Ordering::Acquire) {
                                            return Err("CANCELLED".to_owned());
                                        }
                                        let lane = lane_opt.as_mut().ok_or_else(|| {
                                            "VRAM fill slot missing pinned read lane".to_owned()
                                        })?;
                                        lane.read_into(shard, layer, expert_id)
                                            .map_err(|error| error.to_string())?;
                                        *valid_out = true;
                                        read_ns = lane.read_ns();
                                        lane
                                    }
                                };
                                let _gpu_gate =
                                    gpu_window_ref.as_ref().map(FanoutGpuWindow::acquire);
                                let setup_started = std::time::Instant::now();
                                slot.stream
                                    .wait(fill_lease.last_use_event())
                                    .map_err(|error| error.to_string())?;
                                slot.upload_lane_async_into(active_lane, fill_lease.slot_mut())
                                    .map_err(|error| error.to_string())?;
                                let setup_ns = u64::try_from(setup_started.elapsed().as_nanos())
                                    .unwrap_or(u64::MAX);
                                slot.execute_prequantized_device_no_d2h_with_weights(
                                    ffn_fp8,
                                    ffn_fp8_scales,
                                    ffn_fp8_ready,
                                    route_weight,
                                    fill_lease.weights_ref(),
                                )
                                .map_err(|error| error.to_string())?;
                                if gpu_window_ref.is_some() {
                                    slot.complete
                                        .synchronize()
                                        .map_err(|error| error.to_string())?;
                                }
                                Ok(FastLaneStats {
                                    read_ns,
                                    setup_ns,
                                    lane_wall_ns: u64::try_from(lane_started.elapsed().as_nanos())
                                        .unwrap_or(u64::MAX),
                                    lane_bytes: active_lane.h2d_bytes(),
                                    vram_hit: false,
                                    host_hit,
                                })
                            }
                            VramPreparedAccess::Bypass => {
                                let mut read_ns = 0_u64;
                                let active_lane: &RoutedReadLane = if host_hit {
                                    lane_opt.as_ref().ok_or_else(|| {
                                        "bypass slot missing host-cached lane".to_owned()
                                    })?
                                } else {
                                    let wait_started = std::time::Instant::now();
                                    let prefetched = expert_prefetch_pool.and_then(|pool| {
                                        pool.take_ready_or_wait(layer, expert_id, true)
                                    });
                                    if let Some(lease) = prefetched {
                                        read_ns = u64::try_from(wait_started.elapsed().as_nanos())
                                            .unwrap_or(u64::MAX);
                                        *lease_out = Some(lease);
                                        lease_out.as_ref().expect("just stored").lane()
                                    } else {
                                        let _io_permit = expert_prefetch_pool
                                            .map(ExpertPrefetchPool::acquire_real_io_permit);
                                        if cancel_ref.load(std::sync::atomic::Ordering::Acquire) {
                                            return Err("CANCELLED".to_owned());
                                        }
                                        let lane = lane_opt.as_mut().ok_or_else(|| {
                                            "bypass slot missing pinned read lane".to_owned()
                                        })?;
                                        lane.read_into(shard, layer, expert_id)
                                            .map_err(|error| error.to_string())?;
                                        *valid_out = true;
                                        read_ns = lane.read_ns();
                                        lane
                                    }
                                };
                                let _gpu_gate =
                                    gpu_window_ref.as_ref().map(FanoutGpuWindow::acquire);
                                let setup_started = std::time::Instant::now();
                                slot.upload_lane_async(active_lane)
                                    .map_err(|error| error.to_string())?;
                                let setup_ns = u64::try_from(setup_started.elapsed().as_nanos())
                                    .unwrap_or(u64::MAX);
                                slot.execute_prequantized_device_no_d2h(
                                    ffn_fp8,
                                    ffn_fp8_scales,
                                    ffn_fp8_ready,
                                    route_weight,
                                )
                                .map_err(|error| error.to_string())?;
                                if gpu_window_ref.is_some() {
                                    slot.complete
                                        .synchronize()
                                        .map_err(|error| error.to_string())?;
                                }
                                Ok(FastLaneStats {
                                    read_ns,
                                    setup_ns,
                                    lane_wall_ns: u64::try_from(lane_started.elapsed().as_nanos())
                                        .unwrap_or(u64::MAX),
                                    lane_bytes: active_lane.h2d_bytes(),
                                    vram_hit: false,
                                    host_hit,
                                })
                            }
                        }
                    })();
                    *out_res = res;
                }));
            }

            let res = worker_pool.scope_dispatch(tasks, || {
                let shared_res = shared_mlp.run(module, stream, weights, ffn_fp8, ffn_fp8_scales);
                let shared_ns =
                    u64::try_from(shared_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                let routed_started = std::time::Instant::now();
                if shared_res.is_ok() {
                    for (slot, vram_plan, out_res, route_weight) in main_hits {
                        let lane_started = std::time::Instant::now();
                        *out_res = match vram_plan {
                            VramPreparedAccess::Hit(hit_lease) => slot
                                .execute_prequantized_device_no_d2h_with_weights(
                                    ffn_fp8,
                                    ffn_fp8_scales,
                                    ffn_fp8_ready,
                                    route_weight,
                                    hit_lease.weights_ref(),
                                )
                                .map(|()| FastLaneStats {
                                    read_ns: 0,
                                    setup_ns: 0,
                                    lane_wall_ns: u64::try_from(lane_started.elapsed().as_nanos())
                                        .unwrap_or(u64::MAX),
                                    lane_bytes: 0,
                                    vram_hit: true,
                                    host_hit: false,
                                })
                                .map_err(|error| error.to_string()),
                            _ => Err("main-thread hit path received non-hit plan".to_owned()),
                        };
                    }
                }
                // Module C Case B: run the 0.17 ms GPU predictor on its isolated
                // stream right here while miss workers are blocked on NVMe `pread()`
                // (0 ms critical-path stall!), deferring NVMe queue submit until
                // `scope_dispatch` returns so L's misses never contend on disk.
                let predict_res = if shared_res.is_ok() {
                    predict_next_layer_candidates(
                        module,
                        &attention_scratch.after_attention,
                        spec,
                        score_arm,
                        next_layer_prefetch.as_ref(),
                        expert_prefetch_pool,
                        cross_layer_predictor,
                        cancel_token,
                    )
                } else {
                    Ok(None)
                };
                (shared_res, shared_ns, routed_started, predict_res)
            });
            routed_slot_scratch.put_worker_pool(worker_pool);
            res
        };

        let finalize = (|| -> Result<Vec<u16>, Box<dyn Error>> {
            let (shared_res, shared_ns, routed_started, predict_res) = dispatch_res
                .map_err(|error| format!("Flash fast GPU routed worker panicked: {error}"))?;
            shared_res?;
            let planned_prefetch = predict_res?;
            for res in &lane_results {
                if let Err(error) = res {
                    if cancel_token.load(std::sync::atomic::Ordering::Acquire) {
                        return Err(Box::new(FlashServeCancelled));
                    }
                    return Err(format!("Flash fast GPU routed worker failed: {error}").into());
                }
            }
            if cancel_token.load(std::sync::atomic::Ordering::Acquire) {
                return Err(Box::new(FlashServeCancelled));
            }
            for slot in &slots {
                stream.wait(&slot.complete)?;
            }
            // All 6 lanes succeeded and `stream` is ordered after every lane's
            // H2D and kernels. Commit filled VRAM slots and release hit pins now
            // (recording `last_use_event` on `stream`, zero host sync).
            if let Some(cache) = vram_expert_cache.as_deref_mut() {
                let mut recorded_hit_slots: [Option<usize>; 6] = [None; 6];
                let mut recorded_count = 0_usize;
                let mut first_err: Option<Box<dyn Error>> = None;
                for plan in std::mem::take(&mut vram_plans) {
                    match plan {
                        VramPreparedAccess::Hit(lease) => {
                            let slot_idx = lease.slot_idx();
                            let already =
                                recorded_hit_slots[..recorded_count].contains(&Some(slot_idx));
                            if !already && recorded_count < recorded_hit_slots.len() {
                                recorded_hit_slots[recorded_count] = Some(slot_idx);
                                recorded_count += 1;
                            }
                            if let Err(err) = cache.release_hit(lease, stream, !already)
                                && first_err.is_none()
                            {
                                first_err = Some(err);
                            }
                        }
                        VramPreparedAccess::AdmitFill(lease) => {
                            if let Err(err) = cache.commit_fill(lease, stream)
                                && first_err.is_none()
                            {
                                first_err = Some(err);
                            }
                        }
                        VramPreparedAccess::Bypass => {}
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
            }
            let sorted_routed = [
                &slots[sorted_pairs[0].1].output,
                &slots[sorted_pairs[1].1].output,
                &slots[sorted_pairs[2].1].output,
                &slots[sorted_pairs[3].1].output,
                &slots[sorted_pairs[4].1].output,
                &slots[sorted_pairs[5].1].output,
            ];
            ffn_scratch.enqueue_moe_reduce_and_hc_post(
                module,
                stream,
                sorted_routed,
                &attention_scratch.after_attention,
            )?;
            // Module C zero-NVMe-contention Case B (`miss_count >= 1`): all
            // current-layer disk reads are complete and GPU tail kernels are
            // enqueued on `stream`. Submit the already-predicted L+1 candidates
            // (~2 us mutex push, 0 GPU sync!) BEFORE syncing `stream`!
            if !next_prefetch_submitted {
                submit_planned_next_layer_prefetch(
                    planned_prefetch,
                    vram_expert_cache.as_deref(),
                    expert_prefetch_pool,
                    cancel_token,
                );
            }
            let output = ffn_scratch.finish_moe_reduce_and_hc_post(stream)?;
            stage.routed_prefetched = true;
            stage.routed_fanout = true;
            for (slot, res) in slots.iter_mut().zip(lane_results) {
                let stats = res.expect("checked above");
                slot.complete.synchronize()?;
                let h2d_ms = if stats.vram_hit {
                    0.0
                } else {
                    slot.weight_start.elapsed_ms(&slot.weight_end)? as f64
                };
                slot.weight_h2d_ms = h2d_ms;
                let kernel_ns =
                    (slot.kernel_start.elapsed_ms(&slot.kernel_end)? as f64 * 1_000_000.0) as u64;
                if stats.vram_hit {
                    stage.routed_cache_hits = stage.routed_cache_hits.saturating_add(1);
                } else if stats.host_hit {
                    stage.routed_cache_hits = stage.routed_cache_hits.saturating_add(1);
                    stage.routed_setup_ns = stage.routed_setup_ns.saturating_add(stats.setup_ns);
                    stage.routed_h2d_ns = stage
                        .routed_h2d_ns
                        .saturating_add((h2d_ms * 1_000_000.0) as u64);
                    stage.routed_h2d_bytes =
                        stage.routed_h2d_bytes.saturating_add(stats.lane_bytes);
                } else {
                    stage.routed_read_ns = stage.routed_read_ns.saturating_add(stats.read_ns);
                    stage.routed_source_bytes =
                        stage.routed_source_bytes.saturating_add(stats.lane_bytes);
                    stage.routed_expert_loads = stage.routed_expert_loads.saturating_add(1);
                    stage.routed_setup_ns = stage.routed_setup_ns.saturating_add(stats.setup_ns);
                    stage.routed_h2d_ns = stage
                        .routed_h2d_ns
                        .saturating_add((h2d_ms * 1_000_000.0) as u64);
                    stage.routed_h2d_bytes =
                        stage.routed_h2d_bytes.saturating_add(stats.lane_bytes);
                }
                stage.routed_kernel_ns = stage.routed_kernel_ns.saturating_add(kernel_ns);
                stage.routed_fanout_lane_max_ns =
                    stage.routed_fanout_lane_max_ns.max(stats.lane_wall_ns);
            }
            if let (Some(before), Some(cache)) = (vram_stats_before, vram_expert_cache.as_deref()) {
                let delta = cache.stats().delta_since(before);
                stage.routed_vram_hits = delta.hits;
                stage.routed_vram_misses = delta.misses;
                stage.routed_vram_fills = delta.fills;
                stage.routed_vram_evictions = delta.evictions;
                stage.routed_vram_bypasses = delta.bypasses;
            }
            stage.shared_ns = shared_ns;
            stage.routed_ns =
                u64::try_from(routed_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            Ok(output)
        })();

        // On any error/cancel path, drain every slot stream before releasing
        // pinned `lanes`, `prefetched_leases`, and uncommitted VRAM leases.
        if finalize.is_err() {
            for slot in &slots {
                let _ = slot.stream.synchronize();
            }
            let _ = stream.synchronize();
            if !vram_plans.is_empty() {
                rollback_vram_plans(vram_expert_cache, vram_plans);
            }
        }
        // Release prefetched pinned leases AFTER GPU sync so background workers
        // can safely reuse those host slots for L+1.
        drop(prefetched_leases);
        // Unconditionally return all pooled CUDA slots and pinned read lanes
        // before propagating any error so resources are never lost, and never
        // cache lanes whose `read_into` failed or was skipped.
        routed_slot_scratch.put_fanout_lanes(slots);
        if routed_cache_capacity > 0 {
            let mut ret_ids = Vec::with_capacity(ept);
            let mut ret_lanes = Vec::with_capacity(ept);
            let mut ret_valid = Vec::with_capacity(ept);
            for (idx, lane_opt) in lanes.into_iter().enumerate() {
                if let Some(lane) = lane_opt {
                    ret_ids.push(routes.ids[idx]);
                    ret_lanes.push(lane);
                    ret_valid.push(lane_read_valid[idx]);
                }
            }
            if !ret_lanes.is_empty() {
                routed_slot_scratch
                    .give_cache_lanes_checked(layer, &ret_ids, ret_lanes, &ret_valid);
            }
        } else if let Some(mut pool) = routed_read_pool.take() {
            pool.give_lanes(lanes.into_iter().flatten().collect());
            routed_slot_scratch.put_pool(pool);
        }
        let output = finalize?;

        let (
            kv_digest,
            main_kv_state_digest,
            main_score_state_digest,
            indexer_kv_state_digest,
            indexer_score_state_digest,
        ) = if compute_state_digests {
            let main = state.compressor();
            let indexer = state.indexer();
            (
                fnv1a_u16(state.active_kv_bf16()),
                fnv1a_f32(main.kv()),
                fnv1a_f32(main.score()),
                indexer.map(|value| fnv1a_f32(value.kv())),
                indexer.map(|value| fnv1a_f32(value.score())),
            )
        } else {
            (0, 0, 0, None, None)
        };
        let digest = B2LayerDigest {
            layer,
            route_ids: routes.ids,
            route_weight_bits: routes.weights.iter().map(|value| value.to_bits()).collect(),
            attention_topk_digest: attention.attention_topk_digest,
            hidden_digest: if compute_state_digests {
                fnv1a_u16(&output)
            } else {
                0
            },
            kv_digest,
            main_kv_state_digest,
            main_score_state_digest,
            indexer_kv_state_digest,
            indexer_score_state_digest,
        };
        Ok((output, digest, stage))
    })
}

type FlashChunkLayerOutput = (Vec<Vec<u16>>, Vec<B2LayerDigest>, LayerStageTelemetry);

/// Phase 2.1 intra-layer expert deduplication + batched prefill for Flash-0731.
///
/// Runs causal attention across `offset in 0..chunk` keeping `after_attention`
/// on GPU, batches FFN mHC + Router + Shared FP8 quantize across all `chunk`
/// tokens, deduplicates `(offset, route_slot)` visits by ascending `expert_id`
/// so every unique expert is read from disk and uploaded over PCIe at most ONCE
/// per layer, executes batched 4-row-tiled FP4 GEMM across the 6 persistent
/// workers pulling from a shared `AtomicUsize` cursor (overlapped with batched
/// 16-row FP8 MMA Shared MLP on the main stream), and finishes with one GPU
/// canonical MoE reduction + batched `hc_post`. Bit-identical to serial prefill.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_flash_chunk_layer_batched<'module>(
    context: &std::sync::Arc<CudaContext>,
    module: &'module kernels::LoadedModule,
    stream: &std::sync::Arc<CudaStream>,
    flash_cublas: Option<&FlashCublasSession>,
    runtime: &LoadedLayerRuntime,
    cached_gate_f32: Option<&DeviceBuffer<f32>>,
    hash_ids_flat: &[i64],
    hidden_rows: &[Vec<u16>],
    start_pos: usize,
    persistent: &mut v4_state::V4SerialPersistentState,
    strict_scratch: Option<&mut StrictCompressorScratch>,
    routed_slot_scratch: &mut RoutedSlotScratch<'module>,
    attention_scratch: &mut AttentionDeviceScratch,
    mut device_kv: Option<&mut DeviceLayerKvCache>,
    chunk_ffn: &mut FfnDeviceScratch,
    mut vram_expert_cache: Option<&mut VramRoutedExpertCache>,
    compute_state_digests: bool,
    cancel_token: &std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<FlashChunkLayerOutput, Box<dyn Error>> {
    if cancel_token.load(std::sync::atomic::Ordering::Acquire) {
        return Err(Box::new(FlashServeCancelled));
    }
    let weights = &runtime.weights;
    let spec = weights.spec;
    let layer = weights.layer;
    let ept = spec.experts_per_token;
    let chunk = hidden_rows.len();
    let hc_row_elems = v4_state::HC * spec.hidden;
    let hc_row_bytes = hc_row_elems * std::mem::size_of::<u16>();
    if spec != &v4_spec::FLASH_0731
        || ept != 6
        || chunk <= 1
        || chunk_ffn.rows != chunk
        || hidden_rows.iter().any(|row| row.len() != hc_row_elems)
    {
        return Err("Flash batched prefill layer contract mismatch".into());
    }

    struct AttentionDigestSnapshot {
        attention_topk_digest: u64,
        kv_digest: u64,
        main_kv_state_digest: u64,
        main_score_state_digest: u64,
        indexer_kv_state_digest: Option<u64>,
        indexer_score_state_digest: Option<u64>,
    }

    struct ExpertBatchWork {
        expert_id: u16,
        row_indices: Vec<usize>,
        route_weights: Vec<f32>,
        dest_ptrs: Vec<u64>,
    }

    let mut strict_scratch = strict_scratch;
    persistent.with_layer_mut(layer, |state| {
        let mut stage = LayerStageTelemetry::default();
        let mut attn_snapshots = Vec::with_capacity(chunk);
        let hc_base_ptr = chunk_ffn.hc_input.cu_deviceptr();
        for (offset, hc_hidden) in hidden_rows.iter().enumerate() {
            if cancel_token.load(std::sync::atomic::Ordering::Acquire) {
                return Err(Box::new(FlashServeCancelled).into());
            }
            let absolute = start_pos
                .checked_add(offset)
                .ok_or("batched prefill token position overflow")?;
            let attention = step_real_layer_attention_rows_device_ex(
                module,
                stream,
                flash_cublas,
                runtime,
                hc_hidden,
                absolute,
                state,
                flash_cublas.map(|session| &session.cublas),
                strict_scratch.as_deref_mut(),
                attention_scratch,
                device_kv.as_deref_mut(),
                true,
            )?;
            stage.attention_ns = stage.attention_ns.saturating_add(attention.attention_ns);
            stage.commit_ns = stage.commit_ns.saturating_add(attention.commit_ns);
            // SAFETY: `chunk_ffn.hc_input` holds `chunk` contiguous rows of
            // `hc_row_bytes`, and `after_attention` is on the same stream.
            unsafe {
                cuda_core::memory::memcpy_dtod_async(
                    hc_base_ptr + u64::try_from(offset * hc_row_bytes)?,
                    attention_scratch.after_attention.cu_deviceptr(),
                    hc_row_bytes,
                    stream.cu_stream(),
                )?;
            }
            let (
                kv_digest,
                main_kv_state_digest,
                main_score_state_digest,
                indexer_kv_state_digest,
                indexer_score_state_digest,
            ) = if compute_state_digests {
                let main = state.compressor();
                let indexer = state.indexer();
                (
                    fnv1a_u16(state.active_kv_bf16()),
                    fnv1a_f32(main.kv()),
                    fnv1a_f32(main.score()),
                    indexer.map(|value| fnv1a_f32(value.kv())),
                    indexer.map(|value| fnv1a_f32(value.score())),
                )
            } else {
                (0, 0, 0, None, None)
            };
            attn_snapshots.push(AttentionDigestSnapshot {
                attention_topk_digest: attention.attention_topk_digest,
                kv_digest,
                main_kv_state_digest,
                main_score_state_digest,
                indexer_kv_state_digest,
                indexer_score_state_digest,
            });
        }

        let router_started = std::time::Instant::now();
        let routes = chunk_ffn.run_mhc_and_router_from_device(
            module,
            stream,
            flash_cublas,
            weights,
            cached_gate_f32,
            None,
            hash_ids_flat,
        )?;
        stage.router_ns = u64::try_from(router_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if routes.ids.len() != chunk * ept || routes.weights.len() != chunk * ept {
            return Err("Flash batched prefill router returned incomplete routes".into());
        }

        // Group every `(offset, route_slot)` visit by ascending `expert_id`
        // while building the per-row canonical sorted-slot table for GPU reduce.
        let contrib_base_ptr = chunk_ffn.chunk_routed_contrib.cu_deviceptr();
        let row_f32_bytes = spec.hidden * std::mem::size_of::<f32>();
        let mut grouped: BTreeMap<u16, ExpertBatchWork> = BTreeMap::new();
        let mut sorted_slots = vec![0_i32; chunk * ept];
        for offset in 0..chunk {
            let mut row_pairs = [(0_u16, 0_usize); 6];
            for (route_slot, pair) in row_pairs[..ept].iter_mut().enumerate() {
                let idx = offset * ept + route_slot;
                let expert_id = u16::try_from(routes.ids[idx])?;
                if usize::from(expert_id) >= spec.routed_experts {
                    return Err(format!("invalid routed expert id {expert_id}").into());
                }
                *pair = (expert_id, route_slot);
                let dest_ptr = contrib_base_ptr + u64::try_from(idx * row_f32_bytes)?;
                let entry = grouped.entry(expert_id).or_insert_with(|| ExpertBatchWork {
                    expert_id,
                    row_indices: Vec::new(),
                    route_weights: Vec::new(),
                    dest_ptrs: Vec::new(),
                });
                entry.row_indices.push(offset);
                entry.route_weights.push(routes.weights[idx]);
                entry.dest_ptrs.push(dest_ptr);
            }
            row_pairs.sort_unstable_by_key(|(expert_id, _)| *expert_id);
            for pair in row_pairs.windows(2) {
                if pair[0].0 == pair[1].0 {
                    return Err(format!("duplicate routed expert id {}", pair[0].0).into());
                }
            }
            for (rank, &(_, route_slot)) in row_pairs.iter().enumerate() {
                sorted_slots[offset * ept + rank] = i32::try_from(route_slot)?;
            }
        }
        let work_items: Vec<ExpertBatchWork> = grouped.into_values().collect();
        let worker_count = ept.min(work_items.len());

        let gpu_window_width = fanout_gpu_window()?;
        routed_slot_scratch.ensure_worker_pool(context, ept)?;
        let mut slots =
            routed_slot_scratch.take_fanout_lanes(worker_count, spec, context, module)?;
        let mut routed_read_pool = match routed_slot_scratch.take_pool() {
            Some(pool) if pool.shapes_match(spec) => pool,
            _ => match RoutedReadPool::new(context, spec) {
                Ok(pool) => pool,
                Err(error) => {
                    routed_slot_scratch.put_fanout_lanes(slots);
                    return Err(error);
                }
            },
        };
        let mut lanes = routed_read_pool.take_lanes();
        let worker_pool = routed_slot_scratch
            .take_worker_pool()
            .ok_or("persistent routed worker pool disappeared")?;
        let gpu_window = (gpu_window_width > 0).then(|| FanoutGpuWindow::new(gpu_window_width));
        let gpu_window_ref = &gpu_window;
        let shard = &runtime.expert_shard;
        let chunk_fp8 = &chunk_ffn.ffn_fp8;
        let chunk_fp8_scales = &chunk_ffn.ffn_fp8_scales;
        let chunk_fp8_ready = &chunk_ffn.ffn_fp8_ready;
        let shared_mlp = &mut chunk_ffn.shared_mlp;
        let cursor = std::sync::atomic::AtomicUsize::new(0);
        let cursor_ref = &cursor;
        let work_ref = &work_items;
        let vram_stats_before = vram_expert_cache
            .as_deref()
            .filter(|cache| cache.is_enabled())
            .map(VramRoutedExpertCache::stats);
        let vram_cache_mutex = vram_expert_cache
            .as_deref_mut()
            .filter(|cache| cache.is_enabled())
            .map(std::sync::Mutex::new);
        let vram_cache_ref = vram_cache_mutex.as_ref();

        #[derive(Default)]
        struct BatchWorkerStats {
            read_ns: u64,
            setup_ns: u64,
            h2d_ns: u64,
            kernel_ns: u64,
            source_bytes: usize,
            h2d_bytes: usize,
            loads: usize,
            cache_hits: usize,
            wall_ns: u64,
        }
        let mut worker_results: Vec<Result<BatchWorkerStats, String>> = (0..worker_count)
            .map(|_| Err("Flash batched prefill routed worker did not complete".to_owned()))
            .collect();

        let shared_started = std::time::Instant::now();
        let mut tasks: Vec<Box<dyn FnOnce() + Send + '_>> = Vec::with_capacity(worker_count);
        for ((lane, slot), out_res) in lanes
            .iter_mut()
            .take(worker_count)
            .zip(slots.iter_mut())
            .zip(worker_results.iter_mut())
        {
            let cancel_ref = cancel_token;
            tasks.push(Box::new(move || {
                let res = (|| -> Result<BatchWorkerStats, String> {
                    let worker_started = std::time::Instant::now();
                    let mut stats = BatchWorkerStats::default();
                    loop {
                        if cancel_ref.load(std::sync::atomic::Ordering::Acquire) {
                            return Err("CANCELLED".to_owned());
                        }
                        let idx = cursor_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= work_ref.len() {
                            break;
                        }
                        let work = &work_ref[idx];
                        let batch_tokens = work.row_indices.len();
                        let plan = match vram_cache_ref {
                            Some(mutex) => {
                                let mut guard = mutex
                                    .lock()
                                    .map_err(|_| "VRAM expert cache mutex poisoned".to_owned())?;
                                guard.prepare_access(
                                    layer,
                                    work.expert_id,
                                    VramAccessMode::BatchedPrefill { batch_tokens },
                                    &slot.stream,
                                )
                            }
                            None => VramPreparedAccess::Bypass,
                        };
                        match plan {
                            VramPreparedAccess::Hit(hit_lease) => {
                                let _gpu_gate =
                                    gpu_window_ref.as_ref().map(FanoutGpuWindow::acquire);
                                let exec_res = slot
                                    .execute_batched_prequantized_scatter_with_weights(
                                        chunk_fp8,
                                        chunk_fp8_scales,
                                        chunk_fp8_ready,
                                        &work.row_indices,
                                        &work.route_weights,
                                        &work.dest_ptrs,
                                        hit_lease.weights_ref(),
                                        false,
                                    );
                                match exec_res {
                                    Ok((kernel_ns, _)) => {
                                        let mut guard = vram_cache_ref
                                            .expect("VRAM hit requires cache")
                                            .lock()
                                            .map_err(|_| {
                                                "VRAM expert cache mutex poisoned".to_owned()
                                            })?;
                                        guard
                                            .release_hit(hit_lease, &slot.stream, true)
                                            .map_err(|error| error.to_string())?;
                                        stats.kernel_ns = stats.kernel_ns.saturating_add(kernel_ns);
                                        stats.cache_hits = stats.cache_hits.saturating_add(1);
                                    }
                                    Err(error) => {
                                        let _ = slot.stream.synchronize();
                                        if let Ok(mut guard) =
                                            vram_cache_ref.expect("VRAM hit requires cache").lock()
                                        {
                                            guard.release_hit_after_sync(hit_lease);
                                        }
                                        return Err(error.to_string());
                                    }
                                }
                            }
                            VramPreparedAccess::AdmitFill(mut fill_lease) => {
                                if let Err(error) = lane.read_into(shard, layer, work.expert_id) {
                                    if let Ok(mut guard) =
                                        vram_cache_ref.expect("VRAM fill requires cache").lock()
                                    {
                                        guard.abort_fill(fill_lease);
                                    }
                                    return Err(error.to_string());
                                }
                                stats.read_ns = stats.read_ns.saturating_add(lane.read_ns());
                                let lane_bytes = lane.h2d_bytes();
                                stats.source_bytes = stats.source_bytes.saturating_add(lane_bytes);
                                stats.h2d_bytes = stats.h2d_bytes.saturating_add(lane_bytes);
                                stats.loads = stats.loads.saturating_add(1);

                                let _gpu_gate =
                                    gpu_window_ref.as_ref().map(FanoutGpuWindow::acquire);
                                let setup_started = std::time::Instant::now();
                                let upload_res = (|| -> Result<(), Box<dyn Error>> {
                                    slot.stream.wait(fill_lease.last_use_event())?;
                                    slot.upload_lane_async_into(lane, fill_lease.slot_mut())
                                })();
                                if let Err(error) = upload_res {
                                    let _ = slot.stream.synchronize();
                                    if let Ok(mut guard) =
                                        vram_cache_ref.expect("VRAM fill requires cache").lock()
                                    {
                                        guard.abort_fill(fill_lease);
                                    }
                                    return Err(error.to_string());
                                }
                                stats.setup_ns = stats.setup_ns.saturating_add(
                                    u64::try_from(setup_started.elapsed().as_nanos())
                                        .unwrap_or(u64::MAX),
                                );
                                let exec_res = slot
                                    .execute_batched_prequantized_scatter_with_weights(
                                        chunk_fp8,
                                        chunk_fp8_scales,
                                        chunk_fp8_ready,
                                        &work.row_indices,
                                        &work.route_weights,
                                        &work.dest_ptrs,
                                        fill_lease.weights_ref(),
                                        true,
                                    );
                                match exec_res {
                                    Ok((kernel_ns, h2d_ms)) => {
                                        let mut guard = vram_cache_ref
                                            .expect("VRAM fill requires cache")
                                            .lock()
                                            .map_err(|_| {
                                                "VRAM expert cache mutex poisoned".to_owned()
                                            })?;
                                        guard
                                            .commit_fill(fill_lease, &slot.stream)
                                            .map_err(|error| error.to_string())?;
                                        stats.kernel_ns = stats.kernel_ns.saturating_add(kernel_ns);
                                        stats.h2d_ns = stats
                                            .h2d_ns
                                            .saturating_add((h2d_ms * 1_000_000.0) as u64);
                                    }
                                    Err(error) => {
                                        let _ = slot.stream.synchronize();
                                        if let Ok(mut guard) =
                                            vram_cache_ref.expect("VRAM fill requires cache").lock()
                                        {
                                            guard.abort_fill(fill_lease);
                                        }
                                        return Err(error.to_string());
                                    }
                                }
                            }
                            VramPreparedAccess::Bypass => {
                                lane.read_into(shard, layer, work.expert_id)
                                    .map_err(|error| error.to_string())?;
                                stats.read_ns = stats.read_ns.saturating_add(lane.read_ns());
                                let lane_bytes = lane.h2d_bytes();
                                stats.source_bytes = stats.source_bytes.saturating_add(lane_bytes);
                                stats.h2d_bytes = stats.h2d_bytes.saturating_add(lane_bytes);
                                stats.loads = stats.loads.saturating_add(1);

                                let _gpu_gate =
                                    gpu_window_ref.as_ref().map(FanoutGpuWindow::acquire);
                                let setup_started = std::time::Instant::now();
                                slot.upload_lane_async(lane)
                                    .map_err(|error| error.to_string())?;
                                stats.setup_ns = stats.setup_ns.saturating_add(
                                    u64::try_from(setup_started.elapsed().as_nanos())
                                        .unwrap_or(u64::MAX),
                                );
                                let (kernel_ns, h2d_ms) = slot
                                    .execute_batched_prequantized_scatter(
                                        chunk_fp8,
                                        chunk_fp8_scales,
                                        chunk_fp8_ready,
                                        &work.row_indices,
                                        &work.route_weights,
                                        &work.dest_ptrs,
                                    )
                                    .map_err(|error| error.to_string())?;
                                stats.kernel_ns = stats.kernel_ns.saturating_add(kernel_ns);
                                stats.h2d_ns =
                                    stats.h2d_ns.saturating_add((h2d_ms * 1_000_000.0) as u64);
                            }
                        }
                    }
                    stats.wall_ns =
                        u64::try_from(worker_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    Ok(stats)
                })();
                *out_res = res;
            }));
        }

        let dispatch_res = worker_pool.scope_dispatch(tasks, || {
            let res = shared_mlp.run(module, stream, weights, chunk_fp8, chunk_fp8_scales);
            let shared_ns = u64::try_from(shared_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            (res, shared_ns, std::time::Instant::now())
        });
        routed_slot_scratch.put_worker_pool(worker_pool);

        let had_worker_failure = dispatch_res.is_err()
            || dispatch_res
                .as_ref()
                .is_ok_and(|(shared_res, _, _)| shared_res.is_err())
            || worker_results.iter().any(Result::is_err);
        if had_worker_failure {
            for slot in &slots {
                let _ = slot.stream.synchronize();
            }
            let _ = stream.synchronize();
        }
        routed_slot_scratch.put_fanout_lanes(slots);
        routed_read_pool.give_lanes(lanes);
        routed_slot_scratch.put_pool(routed_read_pool);

        let (shared_res, shared_ns, routed_started) = dispatch_res
            .map_err(|error| format!("Flash batched prefill routed worker panicked: {error}"))?;
        shared_res?;
        stage.routed_prefetched = true;
        stage.routed_fanout = true;
        for res in worker_results {
            let stats = match res {
                Ok(stats) => stats,
                Err(_) if cancel_token.load(std::sync::atomic::Ordering::Acquire) => {
                    return Err(Box::new(FlashServeCancelled).into());
                }
                Err(error) => {
                    return Err(
                        format!("Flash batched prefill routed worker failed: {error}").into(),
                    );
                }
            };
            stage.routed_read_ns = stage.routed_read_ns.saturating_add(stats.read_ns);
            stage.routed_setup_ns = stage.routed_setup_ns.saturating_add(stats.setup_ns);
            stage.routed_h2d_ns = stage.routed_h2d_ns.saturating_add(stats.h2d_ns);
            stage.routed_kernel_ns = stage.routed_kernel_ns.saturating_add(stats.kernel_ns);
            stage.routed_source_bytes =
                stage.routed_source_bytes.saturating_add(stats.source_bytes);
            stage.routed_h2d_bytes = stage.routed_h2d_bytes.saturating_add(stats.h2d_bytes);
            stage.routed_expert_loads = stage.routed_expert_loads.saturating_add(stats.loads);
            stage.routed_cache_hits = stage.routed_cache_hits.saturating_add(stats.cache_hits);
            stage.routed_fanout_lane_max_ns = stage.routed_fanout_lane_max_ns.max(stats.wall_ns);
        }
        if let (Some(before), Some(cache)) = (vram_stats_before, vram_expert_cache.as_deref()) {
            let delta = cache.stats().delta_since(before);
            stage.routed_vram_hits = delta.hits;
            stage.routed_vram_misses = delta.misses;
            stage.routed_vram_fills = delta.fills;
            stage.routed_vram_evictions = delta.evictions;
            stage.routed_vram_bypasses = delta.bypasses;
        }

        let flat_output =
            chunk_ffn.run_moe_reduce_chunk_and_hc_post(module, stream, &sorted_slots)?;
        stage.shared_ns = shared_ns;
        stage.routed_ns = u64::try_from(routed_started.elapsed().as_nanos()).unwrap_or(u64::MAX);

        let mut outputs = Vec::with_capacity(chunk);
        let mut digests = Vec::with_capacity(chunk);
        for (offset, snap) in attn_snapshots.into_iter().enumerate() {
            let row_out = flat_output[offset * hc_row_elems..(offset + 1) * hc_row_elems].to_vec();
            let route_slice = &routes.ids[offset * ept..(offset + 1) * ept];
            let weight_slice = &routes.weights[offset * ept..(offset + 1) * ept];
            digests.push(B2LayerDigest {
                layer,
                route_ids: route_slice.to_vec(),
                route_weight_bits: weight_slice.iter().map(|value| value.to_bits()).collect(),
                attention_topk_digest: snap.attention_topk_digest,
                hidden_digest: if compute_state_digests {
                    fnv1a_u16(&row_out)
                } else {
                    0
                },
                kv_digest: snap.kv_digest,
                main_kv_state_digest: snap.main_kv_state_digest,
                main_score_state_digest: snap.main_score_state_digest,
                indexer_kv_state_digest: snap.indexer_kv_state_digest,
                indexer_score_state_digest: snap.indexer_score_state_digest,
            });
            outputs.push(row_out);
        }
        Ok((outputs, digests, stage))
    })
}
