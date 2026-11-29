use super::*;

/// Default-on switch for the device-resident attention chain. The host path
/// remains fully available at `COLIBRI_V4_ATTENTION_DEVICE_CHAIN=0`, which is
/// what the A/B comparison and the parity dumps run against.
pub(crate) fn attention_device_chain_enabled() -> Result<bool, Box<dyn Error>> {
    let value = std::env::var_os("COLIBRI_V4_ATTENTION_DEVICE_CHAIN");
    parse_default_true_zero_one_flag("COLIBRI_V4_ATTENTION_DEVICE_CHAIN", value.as_deref())
}

/// The chain serves the delivery decode path, which always executes one row
/// per layer call (the prompt-chunk loop is position-inner, single row). The
/// ops derive row counts from buffer lengths, so the scratch is sized for
/// exactly one row and any other row count is a contract error.
pub(crate) const ATTENTION_DEVICE_CHAIN_MAX_ROWS: usize = 1;

/// Per-layer GPU-resident KV cache (raw sliding window + compressed KV + CSA4
/// indexer KV). Keeps the entire 43-layer KV state on GPU (~7 MiB VRAM total)
/// so steady-state decode appends only 1 KiB per layer via D2D instead of
/// rebuilding and uploading the full cache every layer.
pub(crate) struct DeviceLayerKvCache {
    pub(crate) cache: DeviceBuffer<u16>,
    pub(crate) indexer_kv_bf16: DeviceBuffer<u16>,
    pub(crate) synced_kv_rows: usize,
    pub(crate) synced_compressed_rows: usize,
    pub(crate) synced_indexer_rows: usize,
}

impl DeviceLayerKvCache {
    fn capacities_for_context(
        spec: &'static v4_spec::V4Spec,
        layer: usize,
        max_context: usize,
    ) -> Result<(usize, usize), Box<dyn Error>> {
        let ctx = max_context.max(v4_state::KV_WINDOW);
        let compression_ratio = v4_state::compression_ratio_for_spec_layer(spec, layer)?;
        let compressed_cap = match compression_ratio {
            v4_state::CompressionRatio::WindowOnly => 0,
            v4_state::CompressionRatio::Hca128 => (ctx / 128).max(2),
            v4_state::CompressionRatio::Csa4 => (ctx / 4).max(v4_state::KV_WINDOW / 4 + 2),
        };
        let indexer_cap = if compression_ratio == v4_state::CompressionRatio::Csa4 {
            compressed_cap
        } else {
            0
        };
        Ok((compressed_cap, indexer_cap))
    }

    pub(crate) fn estimate_bytes(
        spec: &'static v4_spec::V4Spec,
        layer: usize,
        max_context: usize,
    ) -> Result<usize, Box<dyn Error>> {
        let (compressed_cap, indexer_cap) = Self::capacities_for_context(spec, layer, max_context)?;
        let cache_bytes = (v4_state::KV_WINDOW + compressed_cap)
            .checked_mul(v4_state::Q_HEAD_DIM)
            .and_then(|elems| elems.checked_mul(std::mem::size_of::<u16>()))
            .ok_or("device layer KV cache byte estimate overflow")?;
        let indexer_bytes = indexer_cap
            .checked_mul(128)
            .and_then(|elems| elems.checked_mul(std::mem::size_of::<u16>()))
            .ok_or("device layer indexer KV byte estimate overflow")?;
        cache_bytes
            .checked_add(indexer_bytes)
            .ok_or_else(|| "device layer KV total byte estimate overflow".into())
    }

    pub(crate) fn new_for_context(
        stream: &CudaStream,
        spec: &'static v4_spec::V4Spec,
        layer: usize,
        max_context: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let (compressed_cap, indexer_cap) = Self::capacities_for_context(spec, layer, max_context)?;
        Ok(Self {
            cache: DeviceBuffer::zeroed(
                stream,
                (v4_state::KV_WINDOW + compressed_cap) * v4_state::Q_HEAD_DIM,
            )?,
            indexer_kv_bf16: DeviceBuffer::zeroed(stream, indexer_cap * 128)?,
            synced_kv_rows: 0,
            synced_compressed_rows: 0,
            synced_indexer_rows: 0,
        })
    }

    #[cfg(test)]
    pub(crate) fn new(
        stream: &CudaStream,
        spec: &'static v4_spec::V4Spec,
        layer: usize,
    ) -> Result<Self, Box<dyn Error>> {
        Self::new_for_context(stream, spec, layer, v4_state::KV_WINDOW)
    }

    pub(crate) fn num_bytes(&self) -> usize {
        self.cache
            .num_bytes()
            .saturating_add(self.indexer_kv_bf16.num_bytes())
    }

    pub(crate) fn reset(&mut self) {
        self.synced_kv_rows = usize::MAX;
        self.synced_compressed_rows = usize::MAX;
        self.synced_indexer_rows = usize::MAX;
    }

    pub(crate) fn ensure_synced_before_row(
        &mut self,
        stream: &CudaStream,
        state: &v4_state::V4LayerPersistentState,
    ) -> Result<(), Box<dyn Error>> {
        let expected_kv = state.committed_kv_rows();
        let expected_comp = state.compressed_kv_bf16().len() / v4_state::Q_HEAD_DIM;
        let expected_idx = state.indexer_kv_bf16().len() / 128;
        if self.synced_kv_rows == expected_kv
            && self.synced_compressed_rows == expected_comp
            && self.synced_indexer_rows == expected_idx
        {
            return Ok(());
        }
        if expected_kv == 0 && expected_comp == 0 && expected_idx == 0 {
            self.cache.zero_async(stream)?;
            if !self.indexer_kv_bf16.is_empty() {
                self.indexer_kv_bf16.zero_async(stream)?;
            }
            self.synced_kv_rows = 0;
            self.synced_compressed_rows = 0;
            self.synced_indexer_rows = 0;
            return Ok(());
        }
        let host_cache = state.attention_cache_bf16();
        let host_idx = state.indexer_kv_bf16();
        let cache_needs_grow = self.cache.len() < host_cache.len();
        let idx_needs_grow = self.indexer_kv_bf16.len() < host_idx.len();
        if (cache_needs_grow && !self.cache.is_empty())
            || (idx_needs_grow && !self.indexer_kv_bf16.is_empty())
        {
            // SAFETY: drain in-flight stream readers before replacing and dropping old buffers.
            stream.synchronize()?;
        }
        if cache_needs_grow {
            let new_len = host_cache.len().max(self.cache.len().saturating_mul(2));
            self.cache = DeviceBuffer::zeroed(stream, new_len)?;
        } else {
            self.cache.zero_async(stream)?;
        }
        // SAFETY: `stream.synchronize()` below ensures `host_cache` outlives the copy.
        unsafe {
            cuda_core::memory::memcpy_htod_async(
                self.cache.cu_deviceptr(),
                host_cache.as_ptr(),
                std::mem::size_of_val(&host_cache[..]),
                stream.cu_stream(),
            )?;
        }
        if idx_needs_grow {
            let new_len = host_idx
                .len()
                .max(self.indexer_kv_bf16.len().saturating_mul(2));
            self.indexer_kv_bf16 = DeviceBuffer::zeroed(stream, new_len)?;
        } else if !self.indexer_kv_bf16.is_empty() {
            self.indexer_kv_bf16.zero_async(stream)?;
        }
        if !host_idx.is_empty() {
            // SAFETY: `stream.synchronize()` below ensures `host_idx` outlives the copy.
            unsafe {
                cuda_core::memory::memcpy_htod_async(
                    self.indexer_kv_bf16.cu_deviceptr(),
                    host_idx.as_ptr(),
                    std::mem::size_of_val(host_idx),
                    stream.cu_stream(),
                )?;
            }
        }
        stream.synchronize()?;
        self.synced_kv_rows = expected_kv;
        self.synced_compressed_rows = expected_comp;
        self.synced_indexer_rows = expected_idx;
        Ok(())
    }

    pub(crate) fn append_kv_row_from_device(
        &mut self,
        stream: &CudaStream,
        absolute_pos: usize,
        kv_ready: &DeviceBuffer<u16>,
    ) -> Result<(), Box<dyn Error>> {
        if kv_ready.len() != v4_state::Q_HEAD_DIM {
            return Err("device KV append row width mismatch".into());
        }
        let slot = (absolute_pos % v4_state::KV_WINDOW) * v4_state::Q_HEAD_DIM;
        let byte_offset = u64::try_from(slot * std::mem::size_of::<u16>())?;
        // SAFETY: `self.cache` has at least `KV_WINDOW * Q_HEAD_DIM` elements.
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                self.cache.cu_deviceptr() + byte_offset,
                kv_ready.cu_deviceptr(),
                kv_ready.num_bytes(),
                stream.cu_stream(),
            )?;
        }
        self.synced_kv_rows = absolute_pos + 1;
        Ok(())
    }

    pub(crate) fn append_compressed_kv_row_from_device(
        &mut self,
        stream: &CudaStream,
        comp_idx: usize,
        row_device: &DeviceBuffer<u16>,
    ) -> Result<(), Box<dyn Error>> {
        if row_device.len() != v4_state::Q_HEAD_DIM {
            return Err("device compressed KV append width mismatch".into());
        }
        let needed = (v4_state::KV_WINDOW + comp_idx + 1) * v4_state::Q_HEAD_DIM;
        if self.cache.len() < needed {
            let new_len = needed.max(self.cache.len().saturating_mul(2));
            let grown = DeviceBuffer::<u16>::zeroed(stream, new_len)?;
            if !self.cache.is_empty() {
                // SAFETY: `stream.synchronize()` below ensures the old buffer outlives
                // the async D2D copy before it is dropped on reassignment.
                unsafe {
                    cuda_core::memory::memcpy_dtod_async(
                        grown.cu_deviceptr(),
                        self.cache.cu_deviceptr(),
                        self.cache.num_bytes(),
                        stream.cu_stream(),
                    )?;
                }
                stream.synchronize()?;
            }
            self.cache = grown;
        }
        let offset_elems = (v4_state::KV_WINDOW + comp_idx) * v4_state::Q_HEAD_DIM;
        let byte_offset = u64::try_from(offset_elems * std::mem::size_of::<u16>())?;
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                self.cache.cu_deviceptr() + byte_offset,
                row_device.cu_deviceptr(),
                row_device.num_bytes(),
                stream.cu_stream(),
            )?;
        }
        self.synced_compressed_rows = comp_idx + 1;
        Ok(())
    }

    pub(crate) fn append_indexer_kv_row_from_device(
        &mut self,
        stream: &CudaStream,
        comp_idx: usize,
        row_device: &DeviceBuffer<u16>,
    ) -> Result<(), Box<dyn Error>> {
        if row_device.len() != 128 {
            return Err("device indexer KV append width mismatch".into());
        }
        let needed = (comp_idx + 1) * 128;
        if self.indexer_kv_bf16.len() < needed {
            let new_len = needed.max(self.indexer_kv_bf16.len().saturating_mul(2));
            let grown = DeviceBuffer::<u16>::zeroed(stream, new_len)?;
            if !self.indexer_kv_bf16.is_empty() {
                // SAFETY: `stream.synchronize()` below ensures the old buffer outlives
                // the async D2D copy before it is dropped on reassignment.
                unsafe {
                    cuda_core::memory::memcpy_dtod_async(
                        grown.cu_deviceptr(),
                        self.indexer_kv_bf16.cu_deviceptr(),
                        self.indexer_kv_bf16.num_bytes(),
                        stream.cu_stream(),
                    )?;
                }
                stream.synchronize()?;
            }
            self.indexer_kv_bf16 = grown;
        }
        let byte_offset = u64::try_from(comp_idx * 128 * std::mem::size_of::<u16>())?;
        unsafe {
            cuda_core::memory::memcpy_dtod_async(
                self.indexer_kv_bf16.cu_deviceptr() + byte_offset,
                row_device.cu_deviceptr(),
                row_device.num_bytes(),
                stream.cu_stream(),
            )?;
        }
        self.synced_indexer_rows = comp_idx + 1;
        Ok(())
    }
}

pub(crate) struct DeviceModelKvCache {
    layers: Vec<DeviceLayerKvCache>,
    resident_tokens: Vec<i64>,
    clean: bool,
}

impl DeviceModelKvCache {
    pub(crate) fn estimate_bytes(
        spec: &'static v4_spec::V4Spec,
        max_context: usize,
    ) -> Result<usize, Box<dyn Error>> {
        let mut total = 0_usize;
        for layer in 0..spec.layers {
            total = total
                .checked_add(DeviceLayerKvCache::estimate_bytes(
                    spec,
                    layer,
                    max_context,
                )?)
                .ok_or("device model KV byte estimate overflow")?;
        }
        Ok(total)
    }

    pub(crate) fn new_for_context(
        stream: &CudaStream,
        spec: &'static v4_spec::V4Spec,
        max_context: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let layers = (0..spec.layers)
            .map(|layer| DeviceLayerKvCache::new_for_context(stream, spec, layer, max_context))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            layers,
            resident_tokens: Vec::new(),
            clean: false,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn new(
        stream: &CudaStream,
        spec: &'static v4_spec::V4Spec,
    ) -> Result<Self, Box<dyn Error>> {
        Self::new_for_context(stream, spec, v4_state::KV_WINDOW)
    }

    pub(crate) fn num_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(DeviceLayerKvCache::num_bytes)
            .fold(0, usize::saturating_add)
    }

    pub(crate) fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
        self.mark_dirty();
    }

    pub(crate) fn mark_dirty(&mut self) {
        self.clean = false;
        self.resident_tokens.clear();
    }

    pub(crate) fn mark_resident_clean(&mut self, token_ids: Vec<i64>) {
        self.resident_tokens = token_ids;
        self.clean = !self.resident_tokens.is_empty();
    }

    pub(crate) fn matches_resident_prefix(
        &self,
        token_ids: &[i64],
        persistent: &v4_state::V4SerialPersistentState,
    ) -> bool {
        if !self.clean || token_ids.is_empty() || self.resident_tokens != token_ids {
            return false;
        }
        for (layer_idx, dev_layer) in self.layers.iter().enumerate() {
            let Some(host_layer) = persistent.layer(layer_idx) else {
                return false;
            };
            let expected_kv = host_layer.committed_kv_rows();
            let expected_comp = host_layer.compressed_kv_bf16().len() / v4_state::Q_HEAD_DIM;
            let expected_idx = host_layer.indexer_kv_bf16().len() / 128;
            if dev_layer.synced_kv_rows != expected_kv
                || dev_layer.synced_compressed_rows != expected_comp
                || dev_layer.synced_indexer_rows != expected_idx
            {
                return false;
            }
        }
        true
    }

    #[cfg(test)]
    pub(crate) fn is_clean(&self) -> bool {
        self.clean
    }

    #[cfg(test)]
    pub(crate) fn resident_tokens(&self) -> &[i64] {
        &self.resident_tokens
    }

    pub(crate) fn layer_mut(&mut self, layer: usize) -> Option<&mut DeviceLayerKvCache> {
        self.layers.get_mut(layer)
    }
}

/// One preallocated set of the attention intermediates, including GPU-side mHC
/// cuBLAS scratch, CSA indexer buffers, and pinned host staging for small async
/// transfers so a layer's attention runs with zero per-layer `cuMemAlloc/Free`.
pub(crate) struct AttentionDeviceScratch {
    rows: usize,
    hidden: usize,
    q_heads: usize,
    q_head_dim: usize,
    q_lora_rank: usize,
    o_groups: usize,
    o_lora_rank: usize,
    hc_hidden_host: PinnedHostBuffer<u16>,
    freqs_host: PinnedHostBuffer<f32>,
    inverse_freqs_host: PinnedHostBuffer<f32>,
    topk_host: PinnedHostBuffer<i32>,
    kv_ready_host: PinnedHostBuffer<u16>,
    idx_valid_keys_host: PinnedHostBuffer<u32>,
    idx_selected_host: PinnedHostBuffer<i32>,
    hc_hidden: DeviceBuffer<u16>,
    mixes: DeviceBuffer<f32>,
    pre: DeviceBuffer<f32>,
    post: DeviceBuffer<f32>,
    comb: DeviceBuffer<f32>,
    trace: DeviceBuffer<f32>,
    mhc_input_f32: DeviceBuffer<f32>,
    mhc_squares: DeviceBuffer<f32>,
    mhc_raw_dot: DeviceBuffer<f32>,
    mhc_rsqrt: DeviceBuffer<f32>,
    mhc_empty_u32: DeviceBuffer<u32>,
    attn_norm_trace: DeviceBuffer<f32>,
    collapsed: DeviceBuffer<u16>,
    attn_input: DeviceBuffer<u16>,
    fp8_in: DeviceBuffer<u8>,
    fp8_in_scales: DeviceBuffer<u8>,
    fp8_qb_in: DeviceBuffer<u8>,
    fp8_qb_in_scales: DeviceBuffer<u8>,
    fp8_wob_in: DeviceBuffer<u8>,
    fp8_wob_in_scales: DeviceBuffer<u8>,
    empty_u16: DeviceBuffer<u16>,
    empty_u8: DeviceBuffer<u8>,
    q_lora_f32: DeviceBuffer<f32>,
    q_lora_raw: DeviceBuffer<u16>,
    q_lora: DeviceBuffer<u16>,
    q_f32: DeviceBuffer<f32>,
    q_raw: DeviceBuffer<u16>,
    q_norm: DeviceBuffer<u16>,
    q_rope: DeviceBuffer<u16>,
    kv_f32: DeviceBuffer<f32>,
    kv_raw: DeviceBuffer<u16>,
    kv_norm: DeviceBuffer<u16>,
    kv_rope: DeviceBuffer<u16>,
    kv_ready: DeviceBuffer<u16>,
    kv_scales: DeviceBuffer<u8>,
    freqs: DeviceBuffer<f32>,
    inverse_freqs: DeviceBuffer<f32>,
    idx_q_f32: DeviceBuffer<f32>,
    idx_q_raw: DeviceBuffer<u16>,
    idx_q_rope: DeviceBuffer<u16>,
    idx_q_sim_f32: DeviceBuffer<f32>,
    idx_weights_f32: DeviceBuffer<f32>,
    idx_scores: DeviceBuffer<f32>,
    idx_valid_keys: DeviceBuffer<u32>,
    idx_selected: DeviceBuffer<i32>,
    comp_freqs: DeviceBuffer<f32>,
    comp_main_bf16: DeviceBuffer<u16>,
    comp_main_norm: DeviceBuffer<u16>,
    comp_main_rope: DeviceBuffer<u16>,
    comp_main_ready: DeviceBuffer<u16>,
    comp_main_scales: DeviceBuffer<u8>,
    comp_idx_bf16: DeviceBuffer<u16>,
    comp_idx_norm: DeviceBuffer<u16>,
    comp_idx_rope: DeviceBuffer<u16>,
    comp_idx_sim: DeviceBuffer<u16>,
    comp_hca_kv: DeviceBuffer<f32>,
    comp_hca_score: DeviceBuffer<f32>,
    comp_hca_score_ape: DeviceBuffer<f32>,
    comp_csa_kv: DeviceBuffer<f32>,
    comp_csa_score: DeviceBuffer<f32>,
    comp_csa_score_ape: DeviceBuffer<f32>,
    comp_idx_out_kv: DeviceBuffer<f32>,
    comp_idx_out_score: DeviceBuffer<f32>,
    comp_idx_out_score_ape: DeviceBuffer<f32>,
    sparse: DeviceBuffer<u16>,
    sparse_reuse: SparseAttentionScoreReuseScratch,
    sparse_inverse: DeviceBuffer<u16>,
    wo_a: DeviceBuffer<u16>,
    attention_f32: DeviceBuffer<f32>,
    attention: DeviceBuffer<u16>,
    pub(crate) after_attention: DeviceBuffer<u16>,
    topk_device: DeviceBuffer<i32>,
    kv_cache_device: DeviceBuffer<u16>,
}

impl AttentionDeviceScratch {
    fn context_dims(
        spec: &'static v4_spec::V4Spec,
        rows: usize,
        max_context: usize,
    ) -> (usize, usize, usize, usize) {
        let ctx = max_context.max(v4_state::KV_WINDOW);
        let per_row_max_topk = (v4_state::KV_WINDOW
            + (ctx / 4).min(spec.index_topk).max(ctx / 128))
        .max(v4_state::KV_WINDOW + v4_state::KV_COMPRESSED);
        let max_topk = rows * per_row_max_topk;
        let idx_keys_cap = (ctx / 4)
            .max(v4_state::KV_WINDOW / 4 + 2)
            .max(spec.index_topk);
        let idx_selected_cap = (v4_state::KV_WINDOW / 4 + 2).max(spec.index_topk);
        (per_row_max_topk, max_topk, idx_keys_cap, idx_selected_cap)
    }

    /// Exact device VRAM byte estimate matching `AttentionDeviceScratch::num_bytes()`.
    pub(crate) fn estimate_bytes(
        spec: &'static v4_spec::V4Spec,
        rows: usize,
        max_context: usize,
    ) -> Result<usize, Box<dyn Error>> {
        let hidden = spec.hidden;
        let q_heads = spec.q_heads;
        let q_head_dim = spec.q_head_dim;
        let q_lora_rank = spec.q_lora_rank;
        let o_groups = spec.o_groups;
        let o_lora_rank = spec.o_lora_rank;
        let fp8_in_blocks = hidden / v4_state::FP8_BLOCK;
        let q_out = q_heads * q_head_dim;
        let wob_in = o_groups * o_lora_rank;
        let (per_row_max_topk, max_topk, idx_keys_cap, idx_selected_cap) =
            Self::context_dims(spec, rows, max_context);
        let idx_q_elems = rows * 64 * 128;

        let u8_b = std::mem::size_of::<u8>();
        let u16_b = std::mem::size_of::<u16>();
        let i32_b = std::mem::size_of::<i32>();
        let u32_b = std::mem::size_of::<u32>();
        let f32_b = std::mem::size_of::<f32>();

        let sparse_reuse_bytes = (rows * q_heads * per_row_max_topk * f32_b) * 2
            + (rows * q_heads * f32_b)
            + (rows * q_heads * u32_b);

        let total = [
            rows * v4_state::HC * hidden * u16_b,              // hc_hidden
            rows * v4_state::MIX * f32_b,                      // mixes
            rows * v4_state::HC * f32_b,                       // pre
            rows * v4_state::HC * f32_b,                       // post
            rows * v4_state::HC * v4_state::HC * f32_b,        // comb
            rows * 41 * v4_state::HC * v4_state::HC * f32_b,   // trace
            rows * v4_state::HC * hidden * f32_b,              // mhc_input_f32
            rows * v4_state::HC * hidden * f32_b,              // mhc_squares
            rows * v4_state::MIX * f32_b,                      // mhc_raw_dot
            rows * f32_b,                                      // mhc_rsqrt
            rows * hidden * u16_b,                             // collapsed
            rows * hidden * u16_b,                             // attn_input
            rows * hidden * u8_b,                              // fp8_in
            rows * fp8_in_blocks * u8_b,                       // fp8_in_scales
            rows * q_lora_rank * u8_b,                         // fp8_qb_in
            rows * (q_lora_rank / v4_state::FP8_BLOCK) * u8_b, // fp8_qb_in_scales
            rows * wob_in * u8_b,                              // fp8_wob_in
            rows * (wob_in / v4_state::FP8_BLOCK) * u8_b,      // fp8_wob_in_scales
            rows * q_lora_rank * f32_b,                        // q_lora_f32
            rows * q_lora_rank * u16_b,                        // q_lora_raw
            rows * q_lora_rank * u16_b,                        // q_lora
            rows * q_out * f32_b,                              // q_f32
            rows * q_out * u16_b,                              // q_raw
            rows * q_out * u16_b,                              // q_norm
            rows * q_out * u16_b,                              // q_rope
            rows * q_head_dim * f32_b,                         // kv_f32
            rows * q_head_dim * u16_b,                         // kv_raw
            rows * q_head_dim * u16_b,                         // kv_norm
            rows * q_head_dim * u16_b,                         // kv_rope
            rows * q_head_dim * u16_b,                         // kv_ready
            rows * 7 * u8_b,                                   // kv_scales
            rows * v4_state::Q_ROPE_DIM * f32_b,               // freqs
            rows * v4_state::Q_ROPE_DIM * f32_b,               // inverse_freqs
            idx_q_elems * f32_b,                               // idx_q_f32
            idx_q_elems * u16_b,                               // idx_q_raw
            idx_q_elems * u16_b,                               // idx_q_rope
            idx_q_elems * f32_b,                               // idx_q_sim_f32
            rows * 64 * f32_b,                                 // idx_weights_f32
            rows * idx_keys_cap * f32_b,                       // idx_scores
            rows * u32_b,                                      // idx_valid_keys
            rows * idx_selected_cap * i32_b,                   // idx_selected
            v4_state::Q_ROPE_DIM * f32_b,                      // comp_freqs
            q_head_dim * u16_b,                                // comp_main_bf16
            q_head_dim * u16_b,                                // comp_main_norm
            q_head_dim * u16_b,                                // comp_main_rope
            q_head_dim * u16_b,                                // comp_main_ready
            7 * u8_b,                                          // comp_main_scales
            128 * u16_b,                                       // comp_idx_bf16
            128 * u16_b,                                       // comp_idx_norm
            128 * u16_b,                                       // comp_idx_rope
            128 * u16_b,                                       // comp_idx_sim
            q_head_dim * f32_b * 3,                            // comp_hca_{kv,score,score_ape}
            1_024 * f32_b * 3,                                 // comp_csa_{kv,score,score_ape}
            256 * f32_b * 3,                                   // comp_idx_out_{kv,score,score_ape}
            rows * q_out * u16_b,                              // sparse
            sparse_reuse_bytes,                                // sparse_reuse
            rows * q_out * u16_b,                              // sparse_inverse
            rows * wob_in * u16_b,                             // wo_a
            rows * hidden * f32_b,                             // attention_f32
            rows * hidden * u16_b,                             // attention
            rows * v4_state::HC * hidden * u16_b,              // after_attention
            max_topk * i32_b,                                  // topk_device
            (v4_state::KV_WINDOW + v4_state::KV_COMPRESSED) * q_head_dim * u16_b, // kv_cache_device
        ]
        .into_iter()
        .try_fold(0_usize, |acc, item| acc.checked_add(item))
        .ok_or("attention device scratch byte estimate overflow")?;
        Ok(total)
    }

    pub(crate) fn new_for_context(
        stream: &CudaStream,
        spec: &'static v4_spec::V4Spec,
        rows: usize,
        max_context: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let context = stream.context();
        let hidden = spec.hidden;
        let q_heads = spec.q_heads;
        let q_head_dim = spec.q_head_dim;
        let q_lora_rank = spec.q_lora_rank;
        let o_groups = spec.o_groups;
        let o_lora_rank = spec.o_lora_rank;
        let fp8_in_blocks = hidden / v4_state::FP8_BLOCK;
        let q_out = q_heads * q_head_dim;
        let wob_in = o_groups * o_lora_rank;
        let (per_row_max_topk, max_topk, idx_keys_cap, idx_selected_cap) =
            Self::context_dims(spec, rows, max_context);
        let idx_q_elems = rows * 64 * 128;
        Ok(Self {
            rows,
            hidden,
            q_heads,
            q_head_dim,
            q_lora_rank,
            o_groups,
            o_lora_rank,
            hc_hidden_host: PinnedHostBuffer::zeroed(context, rows * v4_state::HC * hidden)?,
            freqs_host: PinnedHostBuffer::zeroed(context, rows * v4_state::Q_ROPE_DIM)?,
            inverse_freqs_host: PinnedHostBuffer::zeroed(context, rows * v4_state::Q_ROPE_DIM)?,
            topk_host: PinnedHostBuffer::zeroed(context, max_topk)?,
            kv_ready_host: PinnedHostBuffer::zeroed(context, rows * q_head_dim)?,
            idx_valid_keys_host: PinnedHostBuffer::zeroed(context, rows)?,
            idx_selected_host: PinnedHostBuffer::zeroed(context, rows * idx_selected_cap)?,
            hc_hidden: DeviceBuffer::zeroed(stream, rows * v4_state::HC * hidden)?,
            mixes: DeviceBuffer::zeroed(stream, rows * v4_state::MIX)?,
            pre: DeviceBuffer::zeroed(stream, rows * v4_state::HC)?,
            post: DeviceBuffer::zeroed(stream, rows * v4_state::HC)?,
            comb: DeviceBuffer::zeroed(stream, rows * v4_state::HC * v4_state::HC)?,
            trace: DeviceBuffer::zeroed(stream, rows * 41 * v4_state::HC * v4_state::HC)?,
            mhc_input_f32: DeviceBuffer::zeroed(stream, rows * v4_state::HC * hidden)?,
            mhc_squares: DeviceBuffer::zeroed(stream, rows * v4_state::HC * hidden)?,
            mhc_raw_dot: DeviceBuffer::zeroed(stream, rows * v4_state::MIX)?,
            mhc_rsqrt: DeviceBuffer::zeroed(stream, rows)?,
            mhc_empty_u32: DeviceBuffer::zeroed(stream, 0)?,
            attn_norm_trace: DeviceBuffer::zeroed(stream, 0)?,
            collapsed: DeviceBuffer::zeroed(stream, rows * hidden)?,
            attn_input: DeviceBuffer::zeroed(stream, rows * hidden)?,
            fp8_in: DeviceBuffer::zeroed(stream, rows * hidden)?,
            fp8_in_scales: DeviceBuffer::zeroed(stream, rows * fp8_in_blocks)?,
            fp8_qb_in: DeviceBuffer::zeroed(stream, rows * q_lora_rank)?,
            fp8_qb_in_scales: DeviceBuffer::zeroed(
                stream,
                rows * q_lora_rank / v4_state::FP8_BLOCK,
            )?,
            fp8_wob_in: DeviceBuffer::zeroed(stream, rows * wob_in)?,
            fp8_wob_in_scales: DeviceBuffer::zeroed(stream, rows * wob_in / v4_state::FP8_BLOCK)?,
            empty_u16: DeviceBuffer::zeroed(stream, 0)?,
            empty_u8: DeviceBuffer::zeroed(stream, 0)?,
            q_lora_f32: DeviceBuffer::zeroed(stream, rows * q_lora_rank)?,
            q_lora_raw: DeviceBuffer::zeroed(stream, rows * q_lora_rank)?,
            q_lora: DeviceBuffer::zeroed(stream, rows * q_lora_rank)?,
            q_f32: DeviceBuffer::zeroed(stream, rows * q_out)?,
            q_raw: DeviceBuffer::zeroed(stream, rows * q_out)?,
            q_norm: DeviceBuffer::zeroed(stream, rows * q_out)?,
            q_rope: DeviceBuffer::zeroed(stream, rows * q_out)?,
            kv_f32: DeviceBuffer::zeroed(stream, rows * q_head_dim)?,
            kv_raw: DeviceBuffer::zeroed(stream, rows * q_head_dim)?,
            kv_norm: DeviceBuffer::zeroed(stream, rows * q_head_dim)?,
            kv_rope: DeviceBuffer::zeroed(stream, rows * q_head_dim)?,
            kv_ready: DeviceBuffer::zeroed(stream, rows * q_head_dim)?,
            kv_scales: DeviceBuffer::zeroed(stream, rows * 7)?,
            freqs: DeviceBuffer::zeroed(stream, rows * v4_state::Q_ROPE_DIM)?,
            inverse_freqs: DeviceBuffer::zeroed(stream, rows * v4_state::Q_ROPE_DIM)?,
            idx_q_f32: DeviceBuffer::zeroed(stream, idx_q_elems)?,
            idx_q_raw: DeviceBuffer::zeroed(stream, idx_q_elems)?,
            idx_q_rope: DeviceBuffer::zeroed(stream, idx_q_elems)?,
            idx_q_sim_f32: DeviceBuffer::zeroed(stream, idx_q_elems)?,
            idx_weights_f32: DeviceBuffer::zeroed(stream, rows * 64)?,
            idx_scores: DeviceBuffer::zeroed(stream, rows * idx_keys_cap)?,
            idx_valid_keys: DeviceBuffer::zeroed(stream, rows)?,
            idx_selected: DeviceBuffer::zeroed(stream, rows * idx_selected_cap)?,
            comp_freqs: DeviceBuffer::zeroed(stream, v4_state::Q_ROPE_DIM)?,
            comp_main_bf16: DeviceBuffer::zeroed(stream, q_head_dim)?,
            comp_main_norm: DeviceBuffer::zeroed(stream, q_head_dim)?,
            comp_main_rope: DeviceBuffer::zeroed(stream, q_head_dim)?,
            comp_main_ready: DeviceBuffer::zeroed(stream, q_head_dim)?,
            comp_main_scales: DeviceBuffer::zeroed(stream, 7)?,
            comp_idx_bf16: DeviceBuffer::zeroed(stream, 128)?,
            comp_idx_norm: DeviceBuffer::zeroed(stream, 128)?,
            comp_idx_rope: DeviceBuffer::zeroed(stream, 128)?,
            comp_idx_sim: DeviceBuffer::zeroed(stream, 128)?,
            comp_hca_kv: DeviceBuffer::zeroed(stream, q_head_dim)?,
            comp_hca_score: DeviceBuffer::zeroed(stream, q_head_dim)?,
            comp_hca_score_ape: DeviceBuffer::zeroed(stream, q_head_dim)?,
            comp_csa_kv: DeviceBuffer::zeroed(stream, 1_024)?,
            comp_csa_score: DeviceBuffer::zeroed(stream, 1_024)?,
            comp_csa_score_ape: DeviceBuffer::zeroed(stream, 1_024)?,
            comp_idx_out_kv: DeviceBuffer::zeroed(stream, 256)?,
            comp_idx_out_score: DeviceBuffer::zeroed(stream, 256)?,
            comp_idx_out_score_ape: DeviceBuffer::zeroed(stream, 256)?,
            sparse: DeviceBuffer::zeroed(stream, rows * q_out)?,
            sparse_reuse: SparseAttentionScoreReuseScratch::new_for_heads(
                stream,
                rows,
                q_heads,
                per_row_max_topk,
            )?,
            sparse_inverse: DeviceBuffer::zeroed(stream, rows * q_out)?,
            wo_a: DeviceBuffer::zeroed(stream, rows * wob_in)?,
            attention_f32: DeviceBuffer::zeroed(stream, rows * hidden)?,
            attention: DeviceBuffer::zeroed(stream, rows * hidden)?,
            after_attention: DeviceBuffer::zeroed(stream, rows * v4_state::HC * hidden)?,
            topk_device: DeviceBuffer::zeroed(stream, max_topk)?,
            kv_cache_device: DeviceBuffer::zeroed(
                stream,
                (v4_state::KV_WINDOW + v4_state::KV_COMPRESSED) * q_head_dim,
            )?,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn new(
        stream: &CudaStream,
        spec: &'static v4_spec::V4Spec,
    ) -> Result<Self, Box<dyn Error>> {
        Self::new_for_context(
            stream,
            spec,
            ATTENTION_DEVICE_CHAIN_MAX_ROWS,
            v4_state::KV_WINDOW,
        )
    }

    pub(crate) fn num_bytes(&self) -> usize {
        [
            self.hc_hidden.num_bytes(),
            self.mixes.num_bytes(),
            self.pre.num_bytes(),
            self.post.num_bytes(),
            self.comb.num_bytes(),
            self.trace.num_bytes(),
            self.mhc_input_f32.num_bytes(),
            self.mhc_squares.num_bytes(),
            self.mhc_raw_dot.num_bytes(),
            self.mhc_rsqrt.num_bytes(),
            self.mhc_empty_u32.num_bytes(),
            self.attn_norm_trace.num_bytes(),
            self.collapsed.num_bytes(),
            self.attn_input.num_bytes(),
            self.fp8_in.num_bytes(),
            self.fp8_in_scales.num_bytes(),
            self.fp8_qb_in.num_bytes(),
            self.fp8_qb_in_scales.num_bytes(),
            self.fp8_wob_in.num_bytes(),
            self.fp8_wob_in_scales.num_bytes(),
            self.empty_u16.num_bytes(),
            self.empty_u8.num_bytes(),
            self.q_lora_f32.num_bytes(),
            self.q_lora_raw.num_bytes(),
            self.q_lora.num_bytes(),
            self.q_f32.num_bytes(),
            self.q_raw.num_bytes(),
            self.q_norm.num_bytes(),
            self.q_rope.num_bytes(),
            self.kv_f32.num_bytes(),
            self.kv_raw.num_bytes(),
            self.kv_norm.num_bytes(),
            self.kv_rope.num_bytes(),
            self.kv_ready.num_bytes(),
            self.kv_scales.num_bytes(),
            self.freqs.num_bytes(),
            self.inverse_freqs.num_bytes(),
            self.idx_q_f32.num_bytes(),
            self.idx_q_raw.num_bytes(),
            self.idx_q_rope.num_bytes(),
            self.idx_q_sim_f32.num_bytes(),
            self.idx_weights_f32.num_bytes(),
            self.idx_scores.num_bytes(),
            self.idx_valid_keys.num_bytes(),
            self.idx_selected.num_bytes(),
            self.comp_freqs.num_bytes(),
            self.comp_main_bf16.num_bytes(),
            self.comp_main_norm.num_bytes(),
            self.comp_main_rope.num_bytes(),
            self.comp_main_ready.num_bytes(),
            self.comp_main_scales.num_bytes(),
            self.comp_idx_bf16.num_bytes(),
            self.comp_idx_norm.num_bytes(),
            self.comp_idx_rope.num_bytes(),
            self.comp_idx_sim.num_bytes(),
            self.comp_hca_kv.num_bytes(),
            self.comp_hca_score.num_bytes(),
            self.comp_hca_score_ape.num_bytes(),
            self.comp_csa_kv.num_bytes(),
            self.comp_csa_score.num_bytes(),
            self.comp_csa_score_ape.num_bytes(),
            self.comp_idx_out_kv.num_bytes(),
            self.comp_idx_out_score.num_bytes(),
            self.comp_idx_out_score_ape.num_bytes(),
            self.sparse.num_bytes(),
            self.sparse_reuse.num_bytes(),
            self.sparse_inverse.num_bytes(),
            self.wo_a.num_bytes(),
            self.attention_f32.num_bytes(),
            self.attention.num_bytes(),
            self.after_attention.num_bytes(),
            self.topk_device.num_bytes(),
            self.kv_cache_device.num_bytes(),
        ]
        .into_iter()
        .fold(0, usize::saturating_add)
    }
}

/// Enqueues the mHC + attention projections with device-resident buffers.
///
/// Mirrors `step_real_layer_attention_rows`'s first eleven steps exactly (same
/// kernels, same argument order), minus the per-step allocations, host
/// round-trips, and their stream synchronizations. Returns nothing: every
/// intermediate stays in `scratch` until the commit boundary reads them.
struct AttentionDeviceChainRun<'scratch, 'weights> {
    weights: &'weights LayerDeviceWeights,
    spec: &'static v4_spec::V4Spec,
    module: &'weights kernels::LoadedModule,
    stream: &'weights CudaStream,
    scratch: &'scratch mut AttentionDeviceScratch,
    rows: usize,
}

impl<'scratch, 'weights> AttentionDeviceChainRun<'scratch, 'weights> {
    /// Step 1: mHC pre-projection (linear arm chosen by env, same as host).
    /// The three mHC tables come straight from the layer weights; they are
    /// already device-resident, so no upload happens here. The row input is
    /// the scratch's own copy, uploaded by the caller.
    fn mhc(
        &mut self,
        cublas_session: Option<&FlashCublasSession>,
        linear_arm: FlashMhcLinearArm,
    ) -> Result<(), Box<dyn Error>> {
        let weights = self.weights;
        let rows = self.rows;
        let scratch = &mut *self.scratch;
        let sinkhorn_launch = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        if linear_arm == FlashMhcLinearArm::Canonical {
            let linear_launch = LaunchConfig::for_num_elems(u32::try_from(
                rows.checked_mul(32).ok_or("mHC linear launch overflow")?,
            )?);
            // SAFETY: one row per validated launch, disjoint outputs.
            unsafe {
                self.module.mhc_linear_v4_bf16(
                    self.stream,
                    linear_launch,
                    &scratch.hc_hidden,
                    &weights.hc_attn_fn,
                    &mut scratch.mixes,
                )?;
            }
        } else {
            let session =
                cublas_session.ok_or("Flash cuBLAS mHC session is missing for the device chain")?;
            step_flash_mhc_cublas_linear_device_with_scratch(
                session,
                self.module,
                self.stream,
                &scratch.hc_hidden,
                &weights.hc_attn_fn,
                &mut scratch.mixes,
                &mut scratch.mhc_input_f32,
                &mut scratch.mhc_squares,
                &mut scratch.mhc_raw_dot,
                &mut scratch.mhc_rsqrt,
                &mut scratch.mhc_empty_u32,
                rows,
                self.spec.hidden,
            )?;
        }
        // SAFETY: block-parallel collapse is 100% bit-exact with `mhc_sinkhorn_v4_bf16`;
        // outputs are disjoint workspace buffers sized for this row count.
        unsafe {
            self.module.mhc_sinkhorn_block_v4_bf16(
                self.stream,
                sinkhorn_launch,
                &scratch.hc_hidden,
                &scratch.mixes,
                &weights.hc_attn_scale,
                &weights.hc_attn_base,
                &mut scratch.pre,
                &mut scratch.post,
                &mut scratch.comb,
                &mut scratch.collapsed,
                &mut scratch.trace,
            )?;
        }
        Ok(())
    }

    /// Steps 2-11: norm, q/kv projections, norms, RoPE, quantize. Same kernel
    /// order and arguments as the host path; buffers are preallocated.
    fn projections(&mut self) -> Result<(), Box<dyn Error>> {
        let spec = self.spec;
        let scratch = &mut *self.scratch;
        // Reuse `scratch.attention_f32` (not touched until wo_b) as the 4096-wide
        // squares buffer to avoid a per-layer temporary GPU alloc/zero/free.
        step_flash_learned_rmsnorm_4096_device_with_scratch(
            self.module,
            self.stream,
            &scratch.collapsed,
            &self.weights.attn_norm,
            &mut scratch.attention_f32,
            &mut scratch.attn_input,
            &mut scratch.attn_norm_trace,
        )?;
        // q_a projection: quantize attn_input then fp8 matvec, device-resident.
        step_l0_fp8_linear_device_into(
            self.module,
            self.stream,
            &scratch.attn_input,
            &self.weights.wq_a,
            &mut scratch.fp8_in,
            &mut scratch.fp8_in_scales,
            &mut scratch.empty_u16,
            &mut scratch.q_lora_f32,
            &mut scratch.q_lora_raw,
            false,
        )?;
        step_l0_rmsnorm_device_into(
            self.module,
            self.stream,
            &scratch.q_lora_raw,
            &self.weights.q_norm,
            &mut scratch.q_lora,
            self.weights.wq_a.out_features,
        )?;
        step_l0_fp8_linear_device_into(
            self.module,
            self.stream,
            &scratch.q_lora,
            &self.weights.wq_b,
            &mut scratch.fp8_qb_in,
            &mut scratch.fp8_qb_in_scales,
            &mut scratch.empty_u16,
            &mut scratch.q_f32,
            &mut scratch.q_raw,
            true,
        )?;
        step_l0_rmsnorm_device_into(
            self.module,
            self.stream,
            &scratch.q_raw,
            &scratch.empty_u16,
            &mut scratch.q_norm,
            v4_state::Q_HEAD_DIM,
        )?;
        step_rope_device_into(
            self.module,
            self.stream,
            &scratch.q_norm,
            &scratch.freqs,
            &mut scratch.q_rope,
            spec.q_heads,
            spec.q_head_dim,
        )?;
        // wkv shares the exact same attn_input already FP8-quantized by wq_a above.
        step_l0_fp8_linear_from_quantized_device_into(
            self.module,
            self.stream,
            &scratch.fp8_in,
            &scratch.fp8_in_scales,
            &self.weights.wkv,
            &mut scratch.kv_f32,
            &mut scratch.kv_raw,
            false,
        )?;
        step_l0_rmsnorm_device_into(
            self.module,
            self.stream,
            &scratch.kv_raw,
            &self.weights.kv_norm,
            &mut scratch.kv_norm,
            v4_state::Q_HEAD_DIM,
        )?;
        step_rope_device_into(
            self.module,
            self.stream,
            &scratch.kv_norm,
            &scratch.freqs,
            &mut scratch.kv_rope,
            1,
            v4_state::Q_HEAD_DIM,
        )?;
        step_l0_kv_quantize_device_into(
            self.module,
            self.stream,
            &scratch.kv_rope,
            &mut scratch.empty_u8,
            &mut scratch.kv_scales,
            &mut scratch.kv_ready,
        )?;
        Ok(())
    }
}

/// Device-resident replacement for `step_real_layer_attention_rows` on the
/// delivery decode path. Same kernels in the same order as the host path;
/// the only structural differences are the preallocated scratch (no per-step
/// `malloc` + `from_host`/`to_host_vec` pairs) and where host values are
/// actually needed: the compressor/indexer inputs and the commit boundary.
///
/// Returns the same `RealAttentionRun` contract. `attention_profile` is `None`
/// — the step split no longer exists on this path, and the phase JSON keeps
/// rendering the totals (`attention_ns`, `commit_ns`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_real_layer_attention_rows_device(
    module: &kernels::LoadedModule,
    stream: &CudaStream,
    flash_cublas: Option<&FlashCublasSession>,
    runtime: &LoadedLayerRuntime,
    hc_hidden: &[u16],
    start_pos: usize,
    state: &mut v4_state::V4LayerPersistentState,
    cublas: Option<&cublas_exact::CublasExact>,
    strict_scratch: Option<&mut StrictCompressorScratch>,
    scratch: &mut AttentionDeviceScratch,
) -> Result<RealAttentionRun, Box<dyn Error>> {
    step_real_layer_attention_rows_device_ex(
        module,
        stream,
        flash_cublas,
        runtime,
        hc_hidden,
        start_pos,
        state,
        cublas,
        strict_scratch,
        scratch,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_real_layer_attention_rows_device_ex(
    module: &kernels::LoadedModule,
    stream: &CudaStream,
    flash_cublas: Option<&FlashCublasSession>,
    runtime: &LoadedLayerRuntime,
    hc_hidden: &[u16],
    start_pos: usize,
    state: &mut v4_state::V4LayerPersistentState,
    cublas: Option<&cublas_exact::CublasExact>,
    strict_scratch: Option<&mut StrictCompressorScratch>,
    scratch: &mut AttentionDeviceScratch,
    mut device_kv: Option<&mut DeviceLayerKvCache>,
    skip_output_d2h: bool,
) -> Result<RealAttentionRun, Box<dyn Error>> {
    let weights = &runtime.weights;
    let spec = weights.spec;
    let row_width = v4_state::HC * spec.hidden;
    let rows = hc_hidden.len() / row_width;
    if rows != scratch.rows
        || hc_hidden.len() != rows * row_width
        || state.layer() != weights.layer
        || state.committed_kv_rows() != start_pos
        || spec != &v4_spec::FLASH_0731
        || scratch.hidden != spec.hidden
    {
        return Err(format!(
            "layer {} device attention chain input/state contract mismatch",
            weights.layer
        )
        .into());
    }
    if std::env::var_os("COLIBRI_V4_FLASH_PARITY_DUMP_DIR").is_some()
        || std::env::var_os("COLIBRI_V4_WAVEFRONT_ATTENTION_BENCH").is_some()
        || std::env::var_os("COLIBRI_V4_AUDIT_LAYER").is_some()
    {
        return Err("diagnostic dump paths require COLIBRI_V4_ATTENTION_DEVICE_CHAIN=0".into());
    }
    let attention_started = std::time::Instant::now();
    let linear_arm = flash_mhc_linear_arm(spec)?;
    let mut strict_scratch = strict_scratch;
    // Copy input and RoPE frequencies into pinned scratch staging so async H2D
    // never references stack buffers that could drop before completion.
    scratch
        .hc_hidden_host
        .as_mut_slice()
        .copy_from_slice(hc_hidden);
    let freqs_slice = scratch.freqs_host.as_mut_slice();
    let inv_freqs_slice = scratch.inverse_freqs_host.as_mut_slice();
    for row in 0..rows {
        let row_freqs = v4_state::attention_rope_freqs(spec, weights.layer, start_pos + row)?;
        let dst = &mut freqs_slice[row * v4_state::Q_ROPE_DIM..(row + 1) * v4_state::Q_ROPE_DIM];
        dst.copy_from_slice(&row_freqs);
        let inv_dst =
            &mut inv_freqs_slice[row * v4_state::Q_ROPE_DIM..(row + 1) * v4_state::Q_ROPE_DIM];
        inv_dst.copy_from_slice(&row_freqs);
        for sine in inv_dst.iter_mut().skip(1).step_by(2) {
            *sine = -*sine;
        }
    }
    // SAFETY: pinned staging buffers live inside `scratch` and are not overwritten
    // until after the next stream synchronization.
    unsafe {
        scratch
            .hc_hidden
            .copy_from_pinned_host_async(stream, &scratch.hc_hidden_host)?;
        scratch
            .freqs
            .copy_from_pinned_host_async(stream, &scratch.freqs_host)?;
        scratch
            .inverse_freqs
            .copy_from_pinned_host_async(stream, &scratch.inverse_freqs_host)?;
    }
    if let Some(dkv) = device_kv.as_deref_mut() {
        dkv.ensure_synced_before_row(stream, state)?;
    }

    let mut chain = AttentionDeviceChainRun {
        weights,
        spec,
        module,
        stream,
        scratch,
        rows,
    };
    chain.mhc(flash_cublas, linear_arm)?;
    chain.projections()?;
    let scratch = chain.scratch;

    // Append the new KV row into GPU-resident KV cache immediately via 1 KiB D2D.
    if let Some(dkv) = device_kv.as_deref_mut() {
        dkv.append_kv_row_from_device(stream, start_pos, &scratch.kv_ready)?;
    }

    // Run main Compressor directly from GPU `scratch.attn_input` (zero weight D2H,
    // zero CPU BF16->F32 expansion, zero weight H2D, zero per-layer alloc).
    let strict_comp = strict_compressor_enabled();
    let compressor = if weights.compression_ratio == v4_state::CompressionRatio::WindowOnly {
        None
    } else {
        let ratio = weights.compression_ratio.get();
        let outputs = weights.compressor_ape.len() / ratio;
        if strict_comp
            && strict_scratch
                .as_ref()
                .is_some_and(|s| s.hidden() == spec.hidden)
        {
            Some(
                strict_scratch
                    .as_deref_mut()
                    .expect("checked")
                    .run_from_device_gpu(
                        module,
                        stream,
                        cublas,
                        &scratch.attn_input,
                        &weights.compressor_wkv,
                        &weights.compressor_wgate,
                        &weights.compressor_ape,
                        outputs,
                        ratio,
                        start_pos,
                    )?,
            )
        } else if !strict_comp && (outputs == 512 || outputs == 1_024) {
            let (kv_dev, score_dev, score_ape_dev) = if outputs == 1_024 {
                (
                    &mut scratch.comp_csa_kv,
                    &mut scratch.comp_csa_score,
                    &mut scratch.comp_csa_score_ape,
                )
            } else {
                (
                    &mut scratch.comp_hca_kv,
                    &mut scratch.comp_hca_score,
                    &mut scratch.comp_hca_score_ape,
                )
            };
            step_compressor_device_into(
                module,
                stream,
                &scratch.attn_input,
                &weights.compressor_wkv,
                &weights.compressor_wgate,
                &weights.compressor_ape,
                kv_dev,
                score_dev,
                score_ape_dev,
                outputs,
                ratio,
                start_pos,
            )?;
            let mut kv_f32 = vec![0.0_f32; outputs];
            let mut score_f32 = vec![0.0_f32; outputs];
            let mut score_plus_ape_f32 = vec![0.0_f32; outputs];
            // SAFETY: host vecs stay live until `stream.synchronize()` below.
            unsafe {
                cuda_core::memory::memcpy_dtoh_async(
                    kv_f32.as_mut_ptr(),
                    kv_dev.cu_deviceptr(),
                    std::mem::size_of_val(&kv_f32[..]),
                    stream.cu_stream(),
                )?;
                cuda_core::memory::memcpy_dtoh_async(
                    score_f32.as_mut_ptr(),
                    score_dev.cu_deviceptr(),
                    std::mem::size_of_val(&score_f32[..]),
                    stream.cu_stream(),
                )?;
                cuda_core::memory::memcpy_dtoh_async(
                    score_plus_ape_f32.as_mut_ptr(),
                    score_ape_dev.cu_deviceptr(),
                    std::mem::size_of_val(&score_plus_ape_f32[..]),
                    stream.cu_stream(),
                )?;
            }
            stream.synchronize()?;
            Some(v4_state::CompressorPrepared {
                kv_f32,
                score_f32,
                score_plus_ape_f32,
            })
        } else {
            let attn_input = scratch.attn_input.to_host_vec(stream)?;
            Some(step_layer_compressor(
                module,
                stream,
                &attn_input,
                weights,
                start_pos,
                cublas,
                strict_scratch.as_deref_mut(),
            )?)
        }
    };

    // Run CSA4 Indexer projections 100% on GPU (zero CPU Walsh-Hadamard, zero
    // per-layer allocs, reusing already-quantized `fp8_qb_in` for `indexer.wq_b`).
    let indexer_compressor = if let Some(indexer) = weights.indexer.as_ref() {
        step_l0_fp8_linear_from_quantized_device_into(
            module,
            stream,
            &scratch.fp8_qb_in,
            &scratch.fp8_qb_in_scales,
            &indexer.wq_b,
            &mut scratch.idx_q_f32,
            &mut scratch.idx_q_raw,
            true,
        )?;
        step_rope_device_into(
            module,
            stream,
            &scratch.idx_q_raw,
            &scratch.freqs,
            &mut scratch.idx_q_rope,
            64,
            128,
        )?;
        let weight_scale = 1.0_f32 / (128.0_f32 * 64.0).sqrt();
        // SAFETY: validated single-row CSA4 indexer scratch shapes.
        unsafe {
            module.indexer_fp4_sim_v4_f32(
                stream,
                LaunchConfig::for_num_elems(u32::try_from(rows * 64)?),
                &scratch.idx_q_rope,
                &mut scratch.idx_q_sim_f32,
            )?;
            module.linear_v4_bf16_f32(
                stream,
                LaunchConfig::for_num_elems(u32::try_from(rows * 64)?),
                &scratch.attn_input,
                &indexer.weights_proj,
                &mut scratch.idx_weights_f32,
                u32::try_from(spec.hidden)?,
                64,
            )?;
            module.scale_f32_in_place_v4(
                stream,
                LaunchConfig::for_num_elems(u32::try_from(rows * 64)?),
                &mut scratch.idx_weights_f32,
                weight_scale,
            )?;
        }
        if strict_comp && let Some(strict) = strict_scratch.filter(|s| s.hidden() == spec.hidden) {
            Some(strict.run_from_device_gpu(
                module,
                stream,
                cublas,
                &scratch.attn_input,
                &indexer.compressor_wkv,
                &indexer.compressor_wgate,
                &indexer.compressor_ape,
                256,
                4,
                start_pos,
            )?)
        } else if !strict_comp {
            step_compressor_device_into(
                module,
                stream,
                &scratch.attn_input,
                &indexer.compressor_wkv,
                &indexer.compressor_wgate,
                &indexer.compressor_ape,
                &mut scratch.comp_idx_out_kv,
                &mut scratch.comp_idx_out_score,
                &mut scratch.comp_idx_out_score_ape,
                256,
                4,
                start_pos,
            )?;
            let mut kv_f32 = vec![0.0_f32; 256];
            let mut score_f32 = vec![0.0_f32; 256];
            let mut score_plus_ape_f32 = vec![0.0_f32; 256];
            // SAFETY: host vecs stay live until `stream.synchronize()` below.
            unsafe {
                cuda_core::memory::memcpy_dtoh_async(
                    kv_f32.as_mut_ptr(),
                    scratch.comp_idx_out_kv.cu_deviceptr(),
                    std::mem::size_of_val(&kv_f32[..]),
                    stream.cu_stream(),
                )?;
                cuda_core::memory::memcpy_dtoh_async(
                    score_f32.as_mut_ptr(),
                    scratch.comp_idx_out_score.cu_deviceptr(),
                    std::mem::size_of_val(&score_f32[..]),
                    stream.cu_stream(),
                )?;
                cuda_core::memory::memcpy_dtoh_async(
                    score_plus_ape_f32.as_mut_ptr(),
                    scratch.comp_idx_out_score_ape.cu_deviceptr(),
                    std::mem::size_of_val(&score_plus_ape_f32[..]),
                    stream.cu_stream(),
                )?;
            }
            stream.synchronize()?;
            Some(v4_state::CompressorPrepared {
                kv_f32,
                score_f32,
                score_plus_ape_f32,
            })
        } else {
            let attn_input = scratch.attn_input.to_host_vec(stream)?;
            let owned;
            let cublas_ref = if let Some(c) = cublas {
                c
            } else {
                owned = cublas_exact::CublasExact::load()?;
                &owned
            };
            Some(run_compressor_official_cublas_from_device(
                cublas_ref,
                stream,
                &attn_input,
                &indexer.compressor_wkv,
                &indexer.compressor_wgate,
                &indexer.compressor_ape,
                256,
                4,
                start_pos,
            )?)
        }
    } else {
        None
    };

    // Only 1 KiB `kv_ready` is downloaded via pinned staging to keep host
    // persistent state in sync (required for layer digests and Prefix KV Caching).
    unsafe {
        scratch
            .kv_ready
            .copy_to_pinned_host_async(stream, &mut scratch.kv_ready_host)?;
    }
    stream.synchronize()?;
    let kv = scratch.kv_ready_host.as_slice().to_vec();
    let commit_started = std::time::Instant::now();
    let (topk, indexer_topk_gpu_ns) = commit_layer_attention_state_device(
        module,
        stream,
        weights,
        state,
        &kv,
        compressor.as_ref(),
        indexer_compressor.as_ref(),
        start_pos,
        scratch,
        device_kv.as_deref_mut(),
    )?;
    let commit_ns = u64::try_from(commit_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let attention_topk_digest = fnv1a_i32(&topk.indices);

    if scratch.topk_device.len() < topk.indices.len()
        || scratch.topk_host.len() < topk.indices.len()
        || scratch.sparse_reuse.scores.len() < rows * scratch.q_heads * topk.per_row
    {
        // SAFETY: drain in-flight stream readers before replacing scratch buffers.
        stream.synchronize()?;
    }
    if scratch.topk_device.len() < topk.indices.len() {
        let new_len = topk
            .indices
            .len()
            .max(scratch.topk_device.len().saturating_mul(2));
        scratch.topk_device = DeviceBuffer::zeroed(stream, new_len)?;
    }
    if scratch.topk_host.len() < topk.indices.len() {
        let new_len = topk
            .indices
            .len()
            .max(scratch.topk_host.len().saturating_mul(2));
        scratch.topk_host = PinnedHostBuffer::zeroed(stream.context(), new_len)?;
    }
    if scratch.sparse_reuse.scores.len() < rows * scratch.q_heads * topk.per_row {
        let cur_per_row = scratch.sparse_reuse.scores.len() / (rows * scratch.q_heads).max(1);
        let new_per_row = topk.per_row.max(cur_per_row.saturating_mul(2));
        scratch.sparse_reuse = SparseAttentionScoreReuseScratch::new_for_heads(
            stream,
            rows,
            scratch.q_heads,
            new_per_row,
        )?;
    }
    scratch.topk_host.as_mut_slice()[..topk.indices.len()].copy_from_slice(&topk.indices);
    // SAFETY: `scratch.topk_host` is pinned and lives in `scratch` past the next sync.
    unsafe {
        cuda_core::memory::memcpy_htod_async(
            scratch.topk_device.cu_deviceptr(),
            scratch.topk_host.as_ptr(),
            std::mem::size_of_val(&topk.indices[..]),
            stream.cu_stream(),
        )?;
    }

    // Use GPU-resident per-layer KV cache directly when available; otherwise fall
    // back to uploading from host `state` (preserves unit-test compatibility).
    let kv_cache_ref: &DeviceBuffer<u16> = if let Some(dkv) = device_kv.as_deref() {
        &dkv.cache
    } else {
        let cache = state.attention_cache_bf16();
        if scratch.kv_cache_device.len() < cache.len() {
            stream.synchronize()?;
            let new_len = cache
                .len()
                .max(scratch.kv_cache_device.len().saturating_mul(2));
            scratch.kv_cache_device = DeviceBuffer::zeroed(stream, new_len)?;
        }
        // SAFETY: `stream.synchronize()` below guarantees the block-local `cache`
        // outlives the async H2D copy regardless of `skip_output_d2h`.
        unsafe {
            cuda_core::memory::memcpy_htod_async(
                scratch.kv_cache_device.cu_deviceptr(),
                cache.as_ptr(),
                std::mem::size_of_val(&cache[..]),
                stream.cu_stream(),
            )?;
        }
        stream.synchronize()?;
        &scratch.kv_cache_device
    };

    // Steps 13-16: sparse attention, inverse RoPE, wo_a, wo_b — on device.
    let arm = sparse_attention_arm_from_env()?;
    match arm {
        SparseAttentionArm::Reference => step_sparse_attention_device_into(
            module,
            stream,
            &scratch.q_rope,
            kv_cache_ref,
            &weights.attn_sink,
            &scratch.topk_device,
            &mut scratch.sparse,
            topk.per_row,
        )?,
        SparseAttentionArm::ScoreReuse | SparseAttentionArm::Sm89Crossover => {
            step_sparse_attention_score_reuse_device_into(
                module,
                stream,
                &scratch.q_rope,
                kv_cache_ref,
                &weights.attn_sink,
                &scratch.topk_device,
                &mut scratch.sparse,
                &mut scratch.sparse_reuse,
                topk.per_row,
            )?
        }
    }
    step_rope_device_into(
        module,
        stream,
        &scratch.sparse,
        &scratch.inverse_freqs,
        &mut scratch.sparse_inverse,
        spec.q_heads,
        spec.q_head_dim,
    )?;
    step_l0_wo_a_device_into_for(
        spec,
        module,
        stream,
        &scratch.sparse_inverse,
        &weights.wo_a,
        &mut scratch.wo_a,
    )?;
    step_l0_fp8_linear_device_into(
        module,
        stream,
        &scratch.wo_a,
        &weights.wo_b,
        &mut scratch.fp8_wob_in,
        &mut scratch.fp8_wob_in_scales,
        &mut scratch.empty_u16,
        &mut scratch.attention_f32,
        &mut scratch.attention,
        false,
    )?;
    // Step 17: hc_post consumes the device-resident post/comb from step 1 and
    // the scratch's own residual copy of the row input.
    step_l0_hc_post_device_into(
        module,
        stream,
        &scratch.attention,
        &scratch.hc_hidden,
        &scratch.post,
        &scratch.comb,
        &mut scratch.after_attention,
    )?;
    let output = if skip_output_d2h {
        Vec::new()
    } else {
        scratch.after_attention.to_host_vec(stream)?
    };
    let attention_ns = u64::try_from(attention_started.elapsed().as_nanos())
        .unwrap_or(u64::MAX)
        .saturating_sub(commit_ns);
    Ok(RealAttentionRun {
        output,
        topk: Some(topk.indices.clone()),
        stage_digests: Vec::new(),
        attention_topk_digest,
        attention_topk_per_row: topk.per_row,
        indexer_topk_gpu_ns,
        attention_ns,
        commit_ns,
        device_transfer: None,
        profile: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn commit_layer_attention_state_device(
    module: &kernels::LoadedModule,
    stream: &CudaStream,
    weights: &LayerDeviceWeights,
    state: &mut v4_state::V4LayerPersistentState,
    kv: &[u16],
    compressor: Option<&v4_state::CompressorPrepared>,
    indexer_compressor: Option<&v4_state::CompressorPrepared>,
    start_pos: usize,
    scratch: &mut AttentionDeviceScratch,
    mut device_kv: Option<&mut DeviceLayerKvCache>,
) -> Result<(v4_state::SparseTopk, u64), Box<dyn Error>> {
    let rows = kv.len() / v4_state::Q_HEAD_DIM;
    if rows != 1 || kv.len() != v4_state::Q_HEAD_DIM {
        return Err("device attention commit expects exactly one row".into());
    }
    if weights.compression_ratio == v4_state::CompressionRatio::WindowOnly {
        state.append_kv_row(start_pos, kv)?;
        let (indices, per_row) = v4_state::window_topk_cpu(1, start_pos, v4_state::KV_WINDOW)?;
        return Ok((
            v4_state::SparseTopk {
                indices,
                rows: 1,
                per_row,
                window_per_row: per_row,
                compressed_per_row: 0,
            },
            0,
        ));
    }
    let compressor = compressor.ok_or("compressed attention omitted compressor projections")?;
    let ratio = weights.compression_ratio.get();
    state.append_kv_row(start_pos, kv)?;
    let main_pool = state.commit_compressor_row_and_pool(start_pos, compressor)?;
    let index_pool = if let Some(idx_comp) = indexer_compressor {
        state.commit_indexer_row_and_pool(start_pos, idx_comp)?
    } else {
        None
    };
    match (main_pool, index_pool) {
        (None, None) => {}
        (Some(main), None) if weights.compression_ratio == v4_state::CompressionRatio::Hca128 => {
            let main_bf16 = main
                .into_iter()
                .map(v4_router::f32_to_bf16_rne)
                .collect::<Vec<_>>();
            let position = start_pos + 1 - ratio;
            let freqs = v4_state::compressed_rope_freqs(position);
            scratch.comp_main_bf16.copy_from_host(stream, &main_bf16)?;
            scratch.comp_freqs.copy_from_host(stream, &freqs)?;
            step_l0_rmsnorm_device_into(
                module,
                stream,
                &scratch.comp_main_bf16,
                &weights.compressor_norm,
                &mut scratch.comp_main_norm,
                v4_state::Q_HEAD_DIM,
            )?;
            step_rope_device_into(
                module,
                stream,
                &scratch.comp_main_norm,
                &scratch.comp_freqs,
                &mut scratch.comp_main_rope,
                1,
                v4_state::Q_HEAD_DIM,
            )?;
            step_l0_kv_quantize_device_into(
                module,
                stream,
                &scratch.comp_main_rope,
                &mut scratch.empty_u8,
                &mut scratch.comp_main_scales,
                &mut scratch.comp_main_ready,
            )?;
            if let Some(dkv) = device_kv.as_deref_mut() {
                dkv.append_compressed_kv_row_from_device(
                    stream,
                    start_pos / ratio,
                    &scratch.comp_main_ready,
                )?;
            }
            let ready = scratch.comp_main_ready.to_host_vec(stream)?;
            state.append_compressed_kv_row(start_pos / ratio, &ready)?;
        }
        (Some(main), Some(index))
            if weights.compression_ratio == v4_state::CompressionRatio::Csa4 =>
        {
            let indexer_weights = weights
                .indexer
                .as_ref()
                .ok_or("CSA indexer device weights disappeared")?;
            let position = start_pos + 1 - ratio;
            let freqs = v4_state::compressed_rope_freqs(position);
            let main_bf16 = main
                .into_iter()
                .map(v4_router::f32_to_bf16_rne)
                .collect::<Vec<_>>();
            let idx_bf16 = index
                .into_iter()
                .map(v4_router::f32_to_bf16_rne)
                .collect::<Vec<_>>();
            scratch.comp_main_bf16.copy_from_host(stream, &main_bf16)?;
            scratch.comp_idx_bf16.copy_from_host(stream, &idx_bf16)?;
            scratch.comp_freqs.copy_from_host(stream, &freqs)?;
            step_l0_rmsnorm_device_into(
                module,
                stream,
                &scratch.comp_main_bf16,
                &weights.compressor_norm,
                &mut scratch.comp_main_norm,
                v4_state::Q_HEAD_DIM,
            )?;
            step_rope_device_into(
                module,
                stream,
                &scratch.comp_main_norm,
                &scratch.comp_freqs,
                &mut scratch.comp_main_rope,
                1,
                v4_state::Q_HEAD_DIM,
            )?;
            step_l0_kv_quantize_device_into(
                module,
                stream,
                &scratch.comp_main_rope,
                &mut scratch.empty_u8,
                &mut scratch.comp_main_scales,
                &mut scratch.comp_main_ready,
            )?;
            step_l0_rmsnorm_device_into(
                module,
                stream,
                &scratch.comp_idx_bf16,
                &indexer_weights.compressor_norm,
                &mut scratch.comp_idx_norm,
                128,
            )?;
            step_rope_device_into(
                module,
                stream,
                &scratch.comp_idx_norm,
                &scratch.comp_freqs,
                &mut scratch.comp_idx_rope,
                1,
                128,
            )?;
            // Pure GPU Walsh-Hadamard + FP4 simulation (replaces CPU rotate_fp4_sim_bf16).
            unsafe {
                module.indexer_fp4_sim_v4_bf16(
                    stream,
                    LaunchConfig::for_num_elems(1),
                    &scratch.comp_idx_rope,
                    &mut scratch.comp_idx_sim,
                )?;
            }
            if let Some(dkv) = device_kv.as_deref_mut() {
                dkv.append_compressed_kv_row_from_device(
                    stream,
                    start_pos / ratio,
                    &scratch.comp_main_ready,
                )?;
                dkv.append_indexer_kv_row_from_device(
                    stream,
                    start_pos / ratio,
                    &scratch.comp_idx_sim,
                )?;
            }
            let ready = scratch.comp_main_ready.to_host_vec(stream)?;
            let idx_ready = scratch.comp_idx_sim.to_host_vec(stream)?;
            state.append_compressed_kv_row(start_pos / ratio, &ready)?;
            state.append_indexer_kv_row(start_pos / ratio, &idx_ready)?;
        }
        _ => {
            return Err(format!(
                "layer {} compressor/indexer boundary commit diverged",
                weights.layer
            )
            .into());
        }
    }

    if weights.compression_ratio == v4_state::CompressionRatio::Hca128 {
        return Ok((
            v4_state::build_hca_sparse_topk(1, start_pos, v4_state::KV_WINDOW, ratio)?,
            0,
        ));
    }
    let (window, window_per_row) = v4_state::window_topk_cpu(1, start_pos, v4_state::KV_WINDOW)?;
    let keys = state.indexer_kv_bf16().len() / 128;
    if keys == 0 {
        return Ok((
            v4_state::SparseTopk {
                indices: window,
                rows: 1,
                per_row: window_per_row,
                window_per_row,
                compressed_per_row: 0,
            },
            0,
        ));
    }
    let started = std::time::Instant::now();
    let valid_key = u32::try_from((start_pos + 1) / ratio)?;
    let topk = keys.min(weights.spec.index_topk);
    if scratch.idx_scores.len() < keys
        || scratch.idx_selected.len() < topk
        || scratch.idx_selected_host.len() < topk
    {
        stream.synchronize()?;
    }
    if scratch.idx_scores.len() < keys {
        let new_len = keys.max(scratch.idx_scores.len().saturating_mul(2));
        scratch.idx_scores = DeviceBuffer::zeroed(stream, new_len)?;
    }
    if scratch.idx_selected.len() < topk {
        let new_len = topk.max(scratch.idx_selected.len().saturating_mul(2));
        scratch.idx_selected = DeviceBuffer::zeroed(stream, new_len)?;
    }
    if scratch.idx_selected_host.len() < topk {
        let new_len = topk.max(scratch.idx_selected_host.len().saturating_mul(2));
        scratch.idx_selected_host = PinnedHostBuffer::zeroed(stream.context(), new_len)?;
    }
    scratch.idx_valid_keys_host.as_mut_slice()[0] = valid_key;
    // SAFETY: `idx_valid_keys_host` is pinned and stays live inside `scratch`
    // past `stream.synchronize()` below.
    unsafe {
        scratch
            .idx_valid_keys
            .copy_from_pinned_host_async(stream, &scratch.idx_valid_keys_host)?;
    }
    let owned_kv_bf16;
    let idx_kv_ref: &DeviceBuffer<u16> = if let Some(dkv) = device_kv.as_deref() {
        &dkv.indexer_kv_bf16
    } else {
        owned_kv_bf16 = DeviceBuffer::from_host(stream, state.indexer_kv_bf16())?;
        &owned_kv_bf16
    };
    unsafe {
        module.indexer_scores_v4_bf16_kv(
            stream,
            LaunchConfig::for_num_elems(u32::try_from(keys)?),
            &scratch.idx_q_sim_f32,
            idx_kv_ref,
            &scratch.idx_weights_f32,
            &mut scratch.idx_scores,
            1,
            64,
            128,
            u32::try_from(keys)?,
        )?;
        module.indexer_topk_v4_f32(
            stream,
            indexer_topk_launch_config(1)?,
            &scratch.idx_scores,
            &scratch.idx_valid_keys,
            &mut scratch.idx_selected,
            1,
            u32::try_from(keys)?,
            u32::try_from(topk)?,
            u32::try_from(v4_state::KV_WINDOW)?,
        )?;
        cuda_core::memory::memcpy_dtoh_async(
            scratch.idx_selected_host.as_mut_ptr(),
            scratch.idx_selected.cu_deviceptr(),
            topk * std::mem::size_of::<i32>(),
            stream.cu_stream(),
        )?;
    }
    stream.synchronize()?;
    let indexer_topk_gpu_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let mut indices = Vec::with_capacity(window_per_row + topk);
    indices.extend_from_slice(&window);
    indices.extend_from_slice(&scratch.idx_selected_host.as_slice()[..topk]);
    Ok((
        v4_state::SparseTopk {
            indices,
            rows: 1,
            per_row: window_per_row + topk,
            window_per_row,
            compressed_per_row: topk,
        },
        indexer_topk_gpu_ns,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_layer_attention_state(
    module: &kernels::LoadedModule,
    stream: &CudaStream,
    weights: &LayerDeviceWeights,
    state: &mut v4_state::V4LayerPersistentState,
    kv: &[u16],
    compressor: Option<&v4_state::CompressorPrepared>,
    indexer: Option<&CsaIndexerPrepared>,
    start_pos: usize,
) -> Result<(v4_state::SparseTopk, u64), Box<dyn Error>> {
    let rows = kv.len() / v4_state::Q_HEAD_DIM;
    if weights.compression_ratio == v4_state::CompressionRatio::WindowOnly {
        if rows == 0
            || kv.len() != rows * v4_state::Q_HEAD_DIM
            || indexer.is_some()
            || compressor.is_some()
        {
            return Err(format!(
                "layer {} window-only attention state input contract mismatch",
                weights.layer
            )
            .into());
        }
        for row in 0..rows {
            state.append_kv_row(
                start_pos + row,
                &kv[row * v4_state::Q_HEAD_DIM..(row + 1) * v4_state::Q_HEAD_DIM],
            )?;
        }
        let (indices, per_row) = v4_state::window_topk_cpu(rows, start_pos, v4_state::KV_WINDOW)?;
        return Ok((
            v4_state::SparseTopk {
                indices,
                rows,
                per_row,
                window_per_row: per_row,
                compressed_per_row: 0,
            },
            0,
        ));
    }
    let compressor = compressor.ok_or("compressed attention omitted compressor projections")?;
    let compressor_width = if weights.compression_ratio == v4_state::CompressionRatio::Csa4 {
        1_024
    } else {
        v4_state::Q_HEAD_DIM
    };
    if rows == 0
        || kv.len() != rows * v4_state::Q_HEAD_DIM
        || compressor.kv_f32.len() != rows * compressor_width
        || compressor.score_f32.len() != rows * compressor_width
        || compressor.score_plus_ape_f32.len() != rows * compressor_width
        || (weights.compression_ratio == v4_state::CompressionRatio::Csa4) != indexer.is_some()
    {
        return Err(format!(
            "layer {} attention state input contract mismatch",
            weights.layer
        )
        .into());
    }
    let ratio = weights.compression_ratio.get();
    for row in 0..rows {
        let absolute = start_pos + row;
        state.append_kv_row(
            absolute,
            &kv[row * v4_state::Q_HEAD_DIM..(row + 1) * v4_state::Q_HEAD_DIM],
        )?;
        let main_range = row * compressor_width..(row + 1) * compressor_width;
        let main_pool = state.commit_compressor_row_and_pool(
            absolute,
            &v4_state::CompressorPrepared {
                kv_f32: compressor.kv_f32[main_range.clone()].to_vec(),
                score_f32: compressor.score_f32[main_range.clone()].to_vec(),
                score_plus_ape_f32: compressor.score_plus_ape_f32[main_range].to_vec(),
            },
        )?;
        let index_pool = if let Some(indexer) = indexer {
            let range = row * 256..(row + 1) * 256;
            state.commit_indexer_row_and_pool(
                absolute,
                &v4_state::CompressorPrepared {
                    kv_f32: indexer.compressor.kv_f32[range.clone()].to_vec(),
                    score_f32: indexer.compressor.score_f32[range.clone()].to_vec(),
                    score_plus_ape_f32: indexer.compressor.score_plus_ape_f32[range].to_vec(),
                },
            )?
        } else {
            None
        };
        match (main_pool, index_pool) {
            (None, None) => {}
            (Some(main), None)
                if weights.compression_ratio == v4_state::CompressionRatio::Hca128 =>
            {
                let main = main
                    .into_iter()
                    .map(v4_router::f32_to_bf16_rne)
                    .collect::<Vec<_>>();
                let main = step_l0_rmsnorm(
                    module,
                    stream,
                    &main,
                    &weights.compressor_norm,
                    v4_state::Q_HEAD_DIM,
                )?;
                let position = absolute + 1 - ratio;
                let main = step_l0_rope(
                    module,
                    stream,
                    &main,
                    &v4_state::compressed_rope_freqs(position),
                    1,
                    false,
                )?;
                let main = step_l0_kv_quantize(module, stream, &main)?;
                state.append_compressed_kv_row(absolute / ratio, &main)?;
            }
            (Some(main), Some(index))
                if weights.compression_ratio == v4_state::CompressionRatio::Csa4 =>
            {
                let indexer_weights = weights
                    .indexer
                    .as_ref()
                    .ok_or("CSA indexer device weights disappeared")?;
                let position = absolute + 1 - ratio;
                let freqs = v4_state::compressed_rope_freqs(position);
                let main = main
                    .into_iter()
                    .map(v4_router::f32_to_bf16_rne)
                    .collect::<Vec<_>>();
                let main = step_l0_rmsnorm(
                    module,
                    stream,
                    &main,
                    &weights.compressor_norm,
                    v4_state::Q_HEAD_DIM,
                )?;
                let main = step_l0_rope(module, stream, &main, &freqs, 1, false)?;
                let main = step_l0_kv_quantize(module, stream, &main)?;
                state.append_compressed_kv_row(absolute / ratio, &main)?;

                let index = index
                    .into_iter()
                    .map(v4_router::f32_to_bf16_rne)
                    .collect::<Vec<_>>();
                let index = step_l0_rmsnorm(
                    module,
                    stream,
                    &index,
                    &indexer_weights.compressor_norm,
                    128,
                )?;
                let index = run_rope(module, stream, &index, &freqs, 1, 128, false)?;
                let index = v4_state::rotate_fp4_sim_bf16(&index, 1, 128)?
                    .into_iter()
                    .map(v4_router::f32_to_bf16_rne)
                    .collect::<Vec<_>>();
                state.append_indexer_kv_row(absolute / ratio, &index)?;
            }
            _ => {
                return Err(format!(
                    "layer {} compressor/indexer boundary commit diverged",
                    weights.layer
                )
                .into());
            }
        }
    }

    if weights.compression_ratio == v4_state::CompressionRatio::Hca128 {
        return Ok((
            v4_state::build_hca_sparse_topk(rows, start_pos, v4_state::KV_WINDOW, ratio)?,
            0,
        ));
    }
    let (window, window_per_row) = v4_state::window_topk_cpu(rows, start_pos, v4_state::KV_WINDOW)?;
    let keys = state.indexer_kv_bf16().len() / 128;
    if keys == 0 {
        return Ok((
            v4_state::SparseTopk {
                indices: window,
                rows,
                per_row: window_per_row,
                window_per_row,
                compressed_per_row: 0,
            },
            0,
        ));
    }
    let indexer = indexer.ok_or("CSA indexer projection result disappeared")?;
    let valid_keys = (0..rows)
        .map(|row| (start_pos + row + 1) / ratio)
        .collect::<Vec<_>>();
    let (compressed, indexer_topk_gpu_ns) = run_indexer_topk_gpu(
        weights.spec,
        module,
        stream,
        &indexer.q_f32,
        &indexer.weights_f32,
        state.indexer_kv_bf16(),
        rows,
        &valid_keys,
        v4_state::KV_WINDOW,
    )?;
    let compressed_per_row = compressed.len() / rows;
    let mut indices = Vec::with_capacity(rows * (window_per_row + compressed_per_row));
    for row in 0..rows {
        indices.extend_from_slice(&window[row * window_per_row..(row + 1) * window_per_row]);
        indices.extend_from_slice(
            &compressed[row * compressed_per_row..(row + 1) * compressed_per_row],
        );
    }
    Ok((
        v4_state::SparseTopk {
            indices,
            rows,
            per_row: window_per_row + compressed_per_row,
            window_per_row,
            compressed_per_row,
        },
        indexer_topk_gpu_ns,
    ))
}

pub(crate) struct SharedMlpScratch {
    pub(crate) empty_u16: DeviceBuffer<u16>,
    pub(crate) gate_f32: DeviceBuffer<f32>,
    pub(crate) gate_bf16: DeviceBuffer<u16>,
    pub(crate) up_f32: DeviceBuffer<f32>,
    pub(crate) up_bf16: DeviceBuffer<u16>,
    pub(crate) activated: DeviceBuffer<u16>,
    pub(crate) act_fp8: DeviceBuffer<u8>,
    pub(crate) act_scales: DeviceBuffer<u8>,
    pub(crate) out_f32: DeviceBuffer<f32>,
    pub(crate) out_bf16: DeviceBuffer<u16>,
}

impl SharedMlpScratch {
    fn new(
        stream: &CudaStream,
        rows: usize,
        hidden: usize,
        shared_intermediate: usize,
    ) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            empty_u16: DeviceBuffer::zeroed(stream, 0)?,
            gate_f32: DeviceBuffer::zeroed(stream, rows * shared_intermediate)?,
            gate_bf16: DeviceBuffer::zeroed(stream, rows * shared_intermediate)?,
            up_f32: DeviceBuffer::zeroed(stream, rows * shared_intermediate)?,
            up_bf16: DeviceBuffer::zeroed(stream, rows * shared_intermediate)?,
            activated: DeviceBuffer::zeroed(stream, rows * shared_intermediate)?,
            act_fp8: DeviceBuffer::zeroed(stream, rows * shared_intermediate)?,
            act_scales: DeviceBuffer::zeroed(
                stream,
                rows * shared_intermediate / v4_state::FP8_BLOCK,
            )?,
            out_f32: DeviceBuffer::zeroed(stream, rows * hidden)?,
            out_bf16: DeviceBuffer::zeroed(stream, rows * hidden)?,
        })
    }

    /// Runs Shared MLP (w1, w3, SwiGLU, w2) 100% on GPU, reusing the already
    /// FP8-quantized `(ffn_fp8, ffn_fp8_scales)` with zero allocs.
    pub(crate) fn run(
        &mut self,
        module: &kernels::LoadedModule,
        stream: &CudaStream,
        weights: &LayerDeviceWeights,
        ffn_fp8: &DeviceBuffer<u8>,
        ffn_fp8_scales: &DeviceBuffer<u8>,
    ) -> Result<(), Box<dyn Error>> {
        step_l0_fp8_linear_from_quantized_device_into(
            module,
            stream,
            ffn_fp8,
            ffn_fp8_scales,
            &weights.shared_w1,
            &mut self.gate_f32,
            &mut self.gate_bf16,
            false,
        )?;
        step_l0_fp8_linear_from_quantized_device_into(
            module,
            stream,
            ffn_fp8,
            ffn_fp8_scales,
            &weights.shared_w3,
            &mut self.up_f32,
            &mut self.up_bf16,
            false,
        )?;
        launch_v4_swiglu_route(
            module,
            stream,
            &self.gate_bf16,
            &self.up_bf16,
            &mut self.activated,
            1.0,
        )?;
        step_l0_fp8_linear_device_into(
            module,
            stream,
            &self.activated,
            &weights.shared_w2,
            &mut self.act_fp8,
            &mut self.act_scales,
            &mut self.empty_u16,
            &mut self.out_f32,
            &mut self.out_bf16,
            false,
        )?;
        Ok(())
    }
}

/// Device-resident scratch for FFN mHC, Router, shared FP8 activation
/// quantization, Shared MLP, canonical MoE reduction, and FFN `hc_post`.
///
/// Sized for an exact `rows` count (`1` for steady-state decode, or `chunk` for
/// batched prefill) so every kernel sees exact buffer lengths with zero per-layer
/// `cuMemAlloc/Free` and zero intermediate D2H/H2D round-trips.
pub(crate) struct FfnDeviceScratch {
    pub(crate) rows: usize,
    pub(crate) hidden: usize,
    pub(crate) experts_per_token: usize,
    pub(crate) hc_input: DeviceBuffer<u16>,
    pub(crate) mhc_mixes: DeviceBuffer<f32>,
    pub(crate) mhc_pre: DeviceBuffer<f32>,
    pub(crate) mhc_post: DeviceBuffer<f32>,
    pub(crate) mhc_comb: DeviceBuffer<f32>,
    pub(crate) mhc_trace: DeviceBuffer<f32>,
    pub(crate) mhc_collapsed: DeviceBuffer<u16>,
    pub(crate) mhc_input_f32: DeviceBuffer<f32>,
    pub(crate) mhc_squares: DeviceBuffer<f32>,
    pub(crate) mhc_raw_dot: DeviceBuffer<f32>,
    pub(crate) mhc_rsqrt: DeviceBuffer<f32>,
    pub(crate) mhc_empty_u32: DeviceBuffer<u32>,
    pub(crate) ffn_input: DeviceBuffer<u16>,
    pub(crate) ffn_fp8: DeviceBuffer<u8>,
    pub(crate) ffn_fp8_scales: DeviceBuffer<u8>,
    pub(crate) ffn_fp8_ready: cuda_core::CudaEvent,
    pub(crate) router_input_f32: DeviceBuffer<f32>,
    pub(crate) router_gate_f32: DeviceBuffer<f32>,
    pub(crate) router_logits: DeviceBuffer<f32>,
    pub(crate) router_ids: DeviceBuffer<i32>,
    pub(crate) router_weights: DeviceBuffer<f32>,
    pub(crate) router_hash_ids: DeviceBuffer<i64>,
    pub(crate) router_ids_host: PinnedHostBuffer<i32>,
    pub(crate) router_weights_host: PinnedHostBuffer<f32>,
    pub(crate) hash_ids_host: PinnedHostBuffer<i64>,
    pub(crate) empty_hash_ids: DeviceBuffer<i64>,
    pub(crate) empty_f32_0: DeviceBuffer<f32>,
    pub(crate) empty_f32_1: DeviceBuffer<f32>,
    pub(crate) empty_f32_2: DeviceBuffer<f32>,
    pub(crate) empty_f32_3: DeviceBuffer<f32>,
    pub(crate) shared_mlp: SharedMlpScratch,
    pub(crate) moe_bf16: DeviceBuffer<u16>,
    pub(crate) layer_output: DeviceBuffer<u16>,
    pub(crate) layer_output_host: PinnedHostBuffer<u16>,
    pub(crate) chunk_routed_contrib: DeviceBuffer<f32>,
    pub(crate) chunk_sorted_slots_host: PinnedHostBuffer<i32>,
    pub(crate) chunk_sorted_slots_dev: DeviceBuffer<i32>,
}

impl FfnDeviceScratch {
    pub(crate) fn new(
        stream: &CudaStream,
        spec: &'static v4_spec::V4Spec,
        rows: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let context = stream.context();
        let hidden = spec.hidden;
        let shared_intermediate = spec.moe_intermediate;
        let routed_experts = spec.routed_experts;
        let experts_per_token = spec.experts_per_token;
        let chunk_contrib_len = if rows > 1 {
            rows * experts_per_token * hidden
        } else {
            0
        };
        let chunk_slots_len = if rows > 1 {
            rows * experts_per_token
        } else {
            0
        };
        Ok(Self {
            rows,
            hidden,
            experts_per_token,
            hc_input: DeviceBuffer::zeroed(stream, rows * v4_state::HC * hidden)?,
            mhc_mixes: DeviceBuffer::zeroed(stream, rows * v4_state::MIX)?,
            mhc_pre: DeviceBuffer::zeroed(stream, rows * v4_state::HC)?,
            mhc_post: DeviceBuffer::zeroed(stream, rows * v4_state::HC)?,
            mhc_comb: DeviceBuffer::zeroed(stream, rows * v4_state::HC * v4_state::HC)?,
            mhc_trace: DeviceBuffer::zeroed(stream, rows * 41 * v4_state::HC * v4_state::HC)?,
            mhc_collapsed: DeviceBuffer::zeroed(stream, rows * hidden)?,
            mhc_input_f32: DeviceBuffer::zeroed(stream, rows * v4_state::HC * hidden)?,
            mhc_squares: DeviceBuffer::zeroed(stream, rows * v4_state::HC * hidden)?,
            mhc_raw_dot: DeviceBuffer::zeroed(stream, rows * v4_state::MIX)?,
            mhc_rsqrt: DeviceBuffer::zeroed(stream, rows)?,
            mhc_empty_u32: DeviceBuffer::zeroed(stream, 0)?,
            ffn_input: DeviceBuffer::zeroed(stream, rows * hidden)?,
            ffn_fp8: DeviceBuffer::zeroed(stream, rows * hidden)?,
            ffn_fp8_scales: DeviceBuffer::zeroed(stream, rows * hidden / v4_state::FP8_BLOCK)?,
            ffn_fp8_ready: context.new_event(None)?,
            router_input_f32: DeviceBuffer::zeroed(stream, rows * hidden)?,
            router_gate_f32: DeviceBuffer::zeroed(stream, routed_experts * hidden)?,
            router_logits: DeviceBuffer::zeroed(stream, rows * routed_experts)?,
            router_ids: DeviceBuffer::zeroed(stream, rows * experts_per_token)?,
            router_weights: DeviceBuffer::zeroed(stream, rows * experts_per_token)?,
            router_hash_ids: DeviceBuffer::zeroed(stream, rows * experts_per_token)?,
            router_ids_host: PinnedHostBuffer::zeroed(context, rows * experts_per_token)?,
            router_weights_host: PinnedHostBuffer::zeroed(context, rows * experts_per_token)?,
            hash_ids_host: PinnedHostBuffer::zeroed(context, rows * experts_per_token)?,
            empty_hash_ids: DeviceBuffer::zeroed(stream, 0)?,
            empty_f32_0: DeviceBuffer::zeroed(stream, 0)?,
            empty_f32_1: DeviceBuffer::zeroed(stream, 0)?,
            empty_f32_2: DeviceBuffer::zeroed(stream, 0)?,
            empty_f32_3: DeviceBuffer::zeroed(stream, 0)?,
            shared_mlp: SharedMlpScratch::new(stream, rows, hidden, shared_intermediate)?,
            moe_bf16: DeviceBuffer::zeroed(stream, rows * hidden)?,
            layer_output: DeviceBuffer::zeroed(stream, rows * v4_state::HC * hidden)?,
            layer_output_host: PinnedHostBuffer::zeroed(context, rows * v4_state::HC * hidden)?,
            chunk_routed_contrib: DeviceBuffer::zeroed(stream, chunk_contrib_len)?,
            chunk_sorted_slots_host: PinnedHostBuffer::zeroed(context, chunk_slots_len.max(1))?,
            chunk_sorted_slots_dev: DeviceBuffer::zeroed(stream, chunk_slots_len)?,
        })
    }

    /// Runs FFN mHC + Router RMSNorm + shared FP8 activation quantize + Router
    /// gate/selection directly on GPU from `after_attention_device` (or from
    /// `self.hc_input` when `None`), returning only the compact
    /// `RouterSelection` (ids & weights) to the host.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_mhc_and_router_from_device(
        &mut self,
        module: &kernels::LoadedModule,
        stream: &CudaStream,
        flash_cublas: Option<&FlashCublasSession>,
        weights: &LayerDeviceWeights,
        cached_gate_f32: Option<&DeviceBuffer<f32>>,
        after_attention_device: Option<&DeviceBuffer<u16>>,
        hash_ids: &[i64],
    ) -> Result<v4_router::RouterSelection, Box<dyn Error>> {
        let spec = weights.spec;
        let rows = self.rows;
        let input_dev = after_attention_device.unwrap_or(&self.hc_input);
        if input_dev.len() != rows * v4_state::HC * spec.hidden || self.hidden != spec.hidden {
            return Err("FFN device scratch input contract mismatch".into());
        }
        let mhc_arm = flash_mhc_linear_arm(spec)?;
        let row_launch = LaunchConfig::for_num_elems(u32::try_from(rows)?);
        if mhc_arm == FlashMhcLinearArm::Canonical {
            let linear_launch = LaunchConfig::for_num_elems(u32::try_from(rows * 32)?);
            unsafe {
                module.mhc_linear_v4_bf16(
                    stream,
                    linear_launch,
                    input_dev,
                    &weights.hc_ffn_fn,
                    &mut self.mhc_mixes,
                )?;
            }
        } else {
            let session = flash_cublas.ok_or("Flash cuBLAS mHC session is missing for FFN")?;
            step_flash_mhc_cublas_linear_device_with_scratch(
                session,
                module,
                stream,
                input_dev,
                &weights.hc_ffn_fn,
                &mut self.mhc_mixes,
                &mut self.mhc_input_f32,
                &mut self.mhc_squares,
                &mut self.mhc_raw_dot,
                &mut self.mhc_rsqrt,
                &mut self.mhc_empty_u32,
                rows,
                spec.hidden,
            )?;
        }
        let sinkhorn_launch = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            module.mhc_sinkhorn_block_v4_bf16(
                stream,
                sinkhorn_launch,
                input_dev,
                &self.mhc_mixes,
                &weights.hc_ffn_scale,
                &weights.hc_ffn_base,
                &mut self.mhc_pre,
                &mut self.mhc_post,
                &mut self.mhc_comb,
                &mut self.mhc_collapsed,
                &mut self.mhc_trace,
            )?;
        }
        if spec == &v4_spec::FLASH_0731
            && !weights.hash_router
            && spec.hidden == 4_096
            && weights.ffn_norm.len() == 4_096
        {
            step_flash_learned_rmsnorm_4096_device_with_scratch(
                module,
                stream,
                &self.mhc_collapsed,
                &weights.ffn_norm,
                &mut self.router_input_f32,
                &mut self.ffn_input,
                &mut self.empty_f32_0,
            )?;
        } else {
            step_l0_rmsnorm_device_into(
                module,
                stream,
                &self.mhc_collapsed,
                &weights.ffn_norm,
                &mut self.ffn_input,
                spec.hidden,
            )?;
        }
        // Quantize `ffn_input` ONCE on GPU and share across Shared MLP (w1/w3)
        // and all 6 routed experts (w1/w3), recording an event for cross-stream wait.
        launch_v4_activation_quantize_raw(
            module,
            stream,
            &self.ffn_input,
            &mut self.ffn_fp8,
            &mut self.ffn_fp8_scales,
        )?;
        self.ffn_fp8_ready.record(stream)?;

        let router_arm = flash_router_linear_arm(spec)?;
        match router_arm {
            FlashMhcLinearArm::Canonical => unsafe {
                module.gate_logits_v4_bf16(
                    stream,
                    LaunchConfig::for_num_elems(u32::try_from(self.router_logits.len())?),
                    &self.ffn_input,
                    &weights.gate,
                    &mut self.router_logits,
                    u32::try_from(spec.hidden)?,
                    u32::try_from(spec.routed_experts)?,
                )?;
            },
            FlashMhcLinearArm::Cublas => {
                let session =
                    flash_cublas.ok_or("Flash cuBLAS router session is missing for FFN")?;
                step_flash_router_cublas_linear_device_with_scratch(
                    session,
                    module,
                    stream,
                    &self.ffn_input,
                    &weights.gate,
                    cached_gate_f32,
                    &mut self.router_input_f32,
                    &mut self.router_gate_f32,
                    &mut self.router_logits,
                    rows,
                    spec.hidden,
                    spec.routed_experts,
                )?;
            }
        }
        let hash_ref = if weights.hash_router {
            if hash_ids.len() != rows * spec.experts_per_token {
                return Err("FFN device router hash_ids length mismatch".into());
            }
            self.hash_ids_host.as_mut_slice().copy_from_slice(hash_ids);
            // SAFETY: `hash_ids_host` is pinned and lives inside `self` past `stream.synchronize()`.
            unsafe {
                self.router_hash_ids
                    .copy_from_pinned_host_async(stream, &self.hash_ids_host)?;
            }
            &self.router_hash_ids
        } else {
            &self.empty_hash_ids
        };
        let score_arm = flash_router_score_arm(spec)?;
        unsafe {
            module.select_v4_router(
                stream,
                row_launch,
                &self.router_logits,
                &weights.router_bias,
                hash_ref,
                &mut self.router_ids,
                &mut self.router_weights,
                &mut self.empty_f32_0,
                &mut self.empty_f32_1,
                &mut self.empty_f32_2,
                &mut self.empty_f32_3,
                u32::from(weights.hash_router),
                u32::try_from(spec.routed_experts)?,
                spec.route_scale(),
                score_arm.kernel_flag(),
            )?;
            self.router_ids
                .copy_to_pinned_host_async(stream, &mut self.router_ids_host)?;
            self.router_weights
                .copy_to_pinned_host_async(stream, &mut self.router_weights_host)?;
        }
        stream.synchronize()?;
        Ok(v4_router::RouterSelection {
            ids: self.router_ids_host.as_slice().to_vec(),
            weights: self.router_weights_host.as_slice().to_vec(),
        })
    }

    /// Enqueues canonical GPU MoE reduction (6 sorted routed FP32 outputs + shared BF16),
    /// FFN `hc_post`, and pinned async D2H of `layer_output` without synchronizing.
    pub(crate) fn enqueue_moe_reduce_and_hc_post(
        &mut self,
        module: &kernels::LoadedModule,
        stream: &CudaStream,
        sorted_routed: [&DeviceBuffer<f32>; 6],
        residual_after_attention: &DeviceBuffer<u16>,
    ) -> Result<(), Box<dyn Error>> {
        unsafe {
            module.reduce_moe_canonical_v4_bf16(
                stream,
                LaunchConfig::for_num_elems(u32::try_from(self.moe_bf16.len())?),
                sorted_routed[0],
                sorted_routed[1],
                sorted_routed[2],
                sorted_routed[3],
                sorted_routed[4],
                sorted_routed[5],
                &self.shared_mlp.out_bf16,
                &mut self.moe_bf16,
            )?;
        }
        step_l0_hc_post_device_into(
            module,
            stream,
            &self.moe_bf16,
            residual_after_attention,
            &self.mhc_post,
            &self.mhc_comb,
            &mut self.layer_output,
        )?;
        // SAFETY: `layer_output_host` is pinned and stays owned by `self` until
        // `finish_moe_reduce_and_hc_post` synchronizes `stream`.
        unsafe {
            self.layer_output
                .copy_to_pinned_host_async(stream, &mut self.layer_output_host)?;
        }
        Ok(())
    }

    /// Completes the pinned async D2H enqueued by [`Self::enqueue_moe_reduce_and_hc_post`].
    pub(crate) fn finish_moe_reduce_and_hc_post(
        &self,
        stream: &CudaStream,
    ) -> Result<Vec<u16>, Box<dyn Error>> {
        stream.synchronize()?;
        Ok(self.layer_output_host.as_slice().to_vec())
    }

    /// Runs canonical GPU MoE reduction (6 sorted routed FP32 outputs + shared BF16)
    /// and FFN `hc_post`, downloading only the final `[rows, HC, hidden]` BF16 output.
    #[allow(dead_code)]
    pub(crate) fn run_moe_reduce_and_hc_post(
        &mut self,
        module: &kernels::LoadedModule,
        stream: &CudaStream,
        sorted_routed: [&DeviceBuffer<f32>; 6],
        residual_after_attention: &DeviceBuffer<u16>,
    ) -> Result<Vec<u16>, Box<dyn Error>> {
        self.enqueue_moe_reduce_and_hc_post(
            module,
            stream,
            sorted_routed,
            residual_after_attention,
        )?;
        self.finish_moe_reduce_and_hc_post(stream)
    }

    /// Runs batched GPU canonical MoE reduction across all `self.rows` prefill
    /// tokens (`self.chunk_routed_contrib` + `sorted_slots` + `self.shared_mlp.out_bf16`)
    /// and batched FFN `hc_post` against `self.hc_input`, downloading the full
    /// `[rows, HC, hidden]` BF16 output in one single pinned D2H.
    pub(crate) fn run_moe_reduce_chunk_and_hc_post(
        &mut self,
        module: &kernels::LoadedModule,
        stream: &CudaStream,
        sorted_slots: &[i32],
    ) -> Result<Vec<u16>, Box<dyn Error>> {
        if self.rows <= 1 || sorted_slots.len() != self.rows * self.experts_per_token {
            return Err("batched GPU MoE reduce contract mismatch".into());
        }
        self.chunk_sorted_slots_host.as_mut_slice()[..sorted_slots.len()]
            .copy_from_slice(sorted_slots);
        // SAFETY: `chunk_sorted_slots_host` and `layer_output_host` are pinned
        // and live in `self` past `stream.synchronize()` below.
        unsafe {
            cuda_core::memory::memcpy_htod_async(
                self.chunk_sorted_slots_dev.cu_deviceptr(),
                self.chunk_sorted_slots_host.as_ptr(),
                std::mem::size_of_val(sorted_slots),
                stream.cu_stream(),
            )?;
            module.reduce_moe_canonical_chunk_v4_bf16(
                stream,
                LaunchConfig::for_num_elems(u32::try_from(self.moe_bf16.len())?),
                &self.chunk_routed_contrib,
                &self.chunk_sorted_slots_dev,
                &self.shared_mlp.out_bf16,
                &mut self.moe_bf16,
                u32::try_from(self.rows)?,
                u32::try_from(self.hidden)?,
                u32::try_from(self.experts_per_token)?,
            )?;
        }
        step_l0_hc_post_device_into(
            module,
            stream,
            &self.moe_bf16,
            &self.hc_input,
            &self.mhc_post,
            &self.mhc_comb,
            &mut self.layer_output,
        )?;
        unsafe {
            self.layer_output
                .copy_to_pinned_host_async(stream, &mut self.layer_output_host)?;
        }
        stream.synchronize()?;
        Ok(self.layer_output_host.as_slice().to_vec())
    }
}
