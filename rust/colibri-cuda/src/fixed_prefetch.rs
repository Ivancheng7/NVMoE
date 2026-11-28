use super::*;

impl DecodedLayerHost {
    pub(crate) fn source_bytes(&self) -> usize {
        fn matrix(matrix: &v4_state::Fp8Matrix) -> usize {
            matrix.weight.len() + matrix.scale.len()
        }
        fn compressor(weights: &v4_state::LayerCompressorWeights) -> usize {
            (weights.wkv_bf16.len() + weights.wgate_bf16.len() + weights.norm_bf16.len()) * 2
                + weights.ape_f32.len() * 4
        }
        let state = &self.state;
        let state_bytes = (state.hc_fn.len() + state.hc_base.len() + state.hc_scale.len()) * 4
            + state.attn_norm.len() * 2
            + compressor(&state.compressor)
            + state.indexer.as_ref().map_or(0, |indexer| {
                matrix(&indexer.wq_b)
                    + indexer.weights_proj_bf16.len() * 2
                    + compressor(&indexer.compressor)
            })
            + (state.ffn_norm.len() + state.gate.len()) * 2
            + match &state.router {
                v4_state::LayerRouterWeights::Hash { ids } => ids.len() * 8,
                v4_state::LayerRouterWeights::Learned { bias } => bias.len() * 4,
            };
        // The state and tail loaders read ffn_norm and gate twice, while
        // source_range_bytes counts the unique fixed source-tensor footprint.
        let duplicated_tail_bytes =
            (self.tail.ffn_norm.len() + self.tail.gate.len()) * std::mem::size_of::<u16>();
        state_bytes + self.projections.range_bytes + self.tail.source_range_bytes
            - duplicated_tail_bytes
    }

    pub(crate) fn num_bytes(&self) -> usize {
        fn matrix(matrix: &v4_state::Fp8Matrix) -> usize {
            matrix.weight.len() + matrix.scale.len()
        }
        fn compressor(weights: &v4_state::LayerCompressorWeights) -> usize {
            (weights.wkv_bf16.len() + weights.wgate_bf16.len() + weights.norm_bf16.len()) * 2
                + weights.ape_f32.len() * 4
        }
        let state = &self.state;
        let state_bytes = (state.hc_fn.len() + state.hc_base.len() + state.hc_scale.len()) * 4
            + state.attn_norm.len() * 2
            + compressor(&state.compressor)
            + state.indexer.as_ref().map_or(0, |indexer| {
                matrix(&indexer.wq_b)
                    + indexer.weights_proj_bf16.len() * 2
                    + compressor(&indexer.compressor)
            })
            + (state.ffn_norm.len() + state.gate.len()) * 2
            + match &state.router {
                v4_state::LayerRouterWeights::Hash { ids } => ids.len() * 8,
                v4_state::LayerRouterWeights::Learned { bias } => bias.len() * 4,
            };
        let projections = &self.projections;
        let projection_bytes = matrix(&projections.wq_a.matrix)
            + projections.wq_a.norm.len() * 2
            + matrix(&projections.wq_b)
            + matrix(&projections.wkv.matrix)
            + projections.wkv.norm.len() * 2;
        let tail = &self.tail;
        let tail_bytes = tail.attn_sink.len() * 4
            + tail.wo_a_bf16.len() * 2
            + tail.wo_a_raw.as_ref().map_or(0, Vec::len)
            + matrix(&tail.wo_b)
            + (tail.hc_ffn_fn.len() + tail.hc_ffn_base.len() + tail.hc_ffn_scale.len()) * 4
            + (tail.ffn_norm.len() + tail.gate.len()) * 2
            + matrix(&tail.shared.w1)
            + matrix(&tail.shared.w2)
            + matrix(&tail.shared.w3);
        state_bytes + projection_bytes + tail_bytes
    }
}

#[derive(Default)]
pub(crate) struct FixedLoadTelemetry {
    pub(crate) fixed_read_alloc_ns: u64,
    pub(crate) fixed_decode_ns: u64,
    pub(crate) fixed_h2d_ns: u64,
    pub(crate) fixed_h2d_bytes: usize,
    pub(crate) fixed_source_bytes: usize,
    pub(crate) raw_read_ns: u64,
    pub(crate) raw_source_bytes: usize,
    pub(crate) raw_h2d_ns: u64,
    pub(crate) raw_h2d_bytes: usize,
    pub(crate) cache_status: &'static str,
    pub(crate) window_join_ns: u64,
    pub(crate) window_spawn_ns: u64,
    pub(crate) window_residual_ns: u64,
    pub(crate) window_worker_ns: u64,
    pub(crate) window_worker_ready: bool,
    pub(crate) window_release_ns: u64,
    pub(crate) window_release_bytes: usize,
}
