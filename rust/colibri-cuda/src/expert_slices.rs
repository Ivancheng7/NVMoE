use super::*;

pub(crate) fn run_real_v4_expert0_slice_if_available(
    context: &std::sync::Arc<CudaContext>,
    module: &kernels::LoadedModule,
    stream: &std::sync::Arc<CudaStream>,
) -> Result<(), Box<dyn Error>> {
    const WARM_REQUESTS: usize = 100;
    let path = v4_expert_shard()?;

    let range_load_start = std::time::Instant::now();
    let shard = safetensors::ShardFile::open(&path)?;
    let weights = v4_expert::RoutedExpert::load_layer(&shard, 0, 0)?;
    let range_load_elapsed = range_load_start.elapsed();
    let weight_bytes = weights.h2d_bytes();
    let route_weight = 0.625;
    let input = deterministic_v4_bf16(1, 97);
    v4_expert::validate_input(&input, route_weight)?;
    let cpu_start = std::time::Instant::now();
    let expected = v4_expert::forward_cpu(&weights, &input, route_weight)?;
    let cpu_elapsed = cpu_start.elapsed();

    let slot_start = std::time::Instant::now();
    let mut slot = ExpertSlot::new(context, module, stream, &weights)?;
    let slot_elapsed = slot_start.elapsed();
    drop(weights);
    let (warmup, _) = slot.execute(&input, route_weight)?;
    assert_v4_expert_close(&warmup, &expected);

    let mut direct_ns = Vec::with_capacity(WARM_REQUESTS);
    let mut direct_gpu_ns = Vec::with_capacity(WARM_REQUESTS);
    let mut direct_error = 0.0_f32;
    for _ in 0..WARM_REQUESTS {
        let start = std::time::Instant::now();
        let (output, gpu_ns) = slot.execute(&input, route_weight)?;
        direct_ns.push(start.elapsed().as_nanos().try_into().unwrap_or(u64::MAX));
        direct_gpu_ns.push(gpu_ns);
        direct_error = direct_error.max(v4_expert_maximum_error(&output, &expected));
    }

    let (direct_median, direct_p95) = median_p95_ms(&direct_ns);
    let (direct_gpu_median, direct_gpu_p95) = median_p95_ms(&direct_gpu_ns);
    println!(
        "COLD V4 expert-0: range load={:.3} ms, pinned staging+alloc+weight H2D={:.3} ms, weight H2D={} B, CPU oracle={:.3} ms",
        range_load_elapsed.as_secs_f64() * 1_000.0,
        slot_elapsed.as_secs_f64() * 1_000.0,
        weight_bytes,
        cpu_elapsed.as_secs_f64() * 1_000.0,
    );
    println!(
        "WARM direct-local n={WARM_REQUESTS}: service median/p95={direct_median:.3}/{direct_p95:.3} ms, CUDA median/p95={direct_gpu_median:.3}/{direct_gpu_p95:.3} ms, max error={direct_error:.6e}",
    );
    Ok(())
}
