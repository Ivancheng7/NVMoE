use super::*;

pub(crate) fn bench_telemetry_enabled() -> bool {
    std::env::var_os("COLIBRI_V4_BENCH_TELEMETRY").as_deref() == Some(std::ffi::OsStr::new("1"))
        || std::env::var_os("COLIBRI_V4_PHASE_PROFILE").as_deref()
            == Some(std::ffi::OsStr::new("1"))
}

pub(crate) fn load_layer_host_inner_for(
    spec: &'static v4_spec::V4Spec,
    model_dir: &std::path::Path,
    layer: usize,
    token_ids: &[i64],
    raw_wo_a: bool,
) -> Result<(DecodedLayerHost, FixedLoadTelemetry), Box<dyn Error>> {
    let read_started = std::time::Instant::now();
    let state = v4_state::load_layer_state_weights_for(spec, model_dir, layer, token_ids)?;
    let projections = v4_state::load_layer_fp8_projections_for(spec, model_dir, layer)?;
    let tail = v4_state::load_layer_tail_for(spec, model_dir, layer, raw_wo_a)?;
    let fixed_decode_ns = (tail.wo_a_decode_ms * 1_000_000.0) as u64;
    let fixed_read_alloc_ns = u64::try_from(read_started.elapsed().as_nanos())
        .unwrap_or(u64::MAX)
        .saturating_sub(fixed_decode_ns);
    let host = DecodedLayerHost {
        state,
        projections,
        tail,
    };
    let fixed_source_bytes = host.source_bytes();
    Ok((
        host,
        FixedLoadTelemetry {
            fixed_read_alloc_ns,
            fixed_decode_ns,
            fixed_source_bytes,
            cache_status: "miss",
            ..FixedLoadTelemetry::default()
        },
    ))
}

pub(crate) fn upload_layer_runtime_for(
    spec: &'static v4_spec::V4Spec,
    model_dir: &std::path::Path,
    layer: usize,
    host: &DecodedLayerHost,
    stream: &CudaStream,
) -> Result<LoadedLayerRuntime, Box<dyn Error>> {
    let expert_shard = std::sync::Arc::new(safetensors::ShardFile::open(
        model_dir.join(spec.shard_name(layer + 2)?),
    )?);
    let weights =
        LayerDeviceWeights::new_layer(stream, &host.state, &host.projections, &host.tail)?;
    Ok(LoadedLayerRuntime {
        weights,
        expert_shard,
    })
}

pub(crate) fn load_layer_runtime(
    model_dir: &std::path::Path,
    layer: usize,
    token_ids: &[i64],
    stream: &CudaStream,
) -> Result<(LoadedLayerRuntime, FixedLoadTelemetry), Box<dyn Error>> {
    load_layer_runtime_for(&v4_spec::PRO, model_dir, layer, token_ids, stream)
}

pub(crate) fn load_layer_runtime_for(
    spec: &'static v4_spec::V4Spec,
    model_dir: &std::path::Path,
    layer: usize,
    token_ids: &[i64],
    stream: &CudaStream,
) -> Result<(LoadedLayerRuntime, FixedLoadTelemetry), Box<dyn Error>> {
    let (host, mut telemetry) =
        load_layer_host_inner_for(spec, model_dir, layer, token_ids, false)?;
    let h2d_started = std::time::Instant::now();
    let runtime = upload_layer_runtime_for(spec, model_dir, layer, &host, stream)?;
    if bench_telemetry_enabled() {
        stream.synchronize()?;
    }
    telemetry.fixed_h2d_ns = u64::try_from(h2d_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    telemetry.fixed_h2d_bytes = runtime.weights.num_bytes();
    Ok((runtime, telemetry))
}
