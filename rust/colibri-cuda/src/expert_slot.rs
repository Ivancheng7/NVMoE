use super::*;

pub(crate) struct ExpertBatchScratch {
    pub(crate) rows_cap: usize,
    pub(crate) input_fp8: DeviceBuffer<u8>,
    pub(crate) input_scales: DeviceBuffer<u8>,
    pub(crate) gate: DeviceBuffer<u16>,
    pub(crate) up: DeviceBuffer<u16>,
    pub(crate) routed: DeviceBuffer<u16>,
    pub(crate) routed_fp8: DeviceBuffer<u8>,
    pub(crate) routed_scales: DeviceBuffer<u8>,
    pub(crate) output_bf16: DeviceBuffer<u16>,
    pub(crate) output_f32: DeviceBuffer<f32>,
    pub(crate) route_weights_host: PinnedHostBuffer<f32>,
    pub(crate) route_weights_dev: DeviceBuffer<f32>,
}

impl ExpertBatchScratch {
    fn new(
        context: &std::sync::Arc<CudaContext>,
        stream: &CudaStream,
        spec: &'static v4_spec::V4Spec,
        rows_cap: usize,
    ) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            rows_cap,
            input_fp8: DeviceBuffer::zeroed(stream, rows_cap * spec.hidden)?,
            input_scales: DeviceBuffer::zeroed(
                stream,
                rows_cap * spec.hidden / v4_state::FP8_BLOCK,
            )?,
            gate: DeviceBuffer::zeroed(stream, rows_cap * spec.moe_intermediate)?,
            up: DeviceBuffer::zeroed(stream, rows_cap * spec.moe_intermediate)?,
            routed: DeviceBuffer::zeroed(stream, rows_cap * spec.moe_intermediate)?,
            routed_fp8: DeviceBuffer::zeroed(stream, rows_cap * spec.moe_intermediate)?,
            routed_scales: DeviceBuffer::zeroed(
                stream,
                rows_cap * spec.moe_intermediate / v4_state::FP8_BLOCK,
            )?,
            output_bf16: DeviceBuffer::zeroed(stream, rows_cap * spec.hidden)?,
            output_f32: DeviceBuffer::zeroed(stream, rows_cap * spec.hidden)?,
            route_weights_host: PinnedHostBuffer::zeroed(context, rows_cap)?,
            route_weights_dev: DeviceBuffer::zeroed(stream, rows_cap)?,
        })
    }
}

/// Persistent worker pool replacing per-layer `std::thread::scope` spawn/join.
/// Each thread binds the CUDA context once at startup and waits on an mpsc channel.
pub(crate) struct RoutedWorkerPool {
    senders: Vec<std::sync::mpsc::Sender<Box<dyn FnOnce() + Send + 'static>>>,
    dones: Vec<std::sync::mpsc::Receiver<Result<(), String>>>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl RoutedWorkerPool {
    pub(crate) fn new(
        context: &std::sync::Arc<CudaContext>,
        count: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let mut senders = Vec::with_capacity(count);
        let mut dones = Vec::with_capacity(count);
        let mut handles = Vec::with_capacity(count);
        for _ in 0..count {
            let (task_tx, task_rx) =
                std::sync::mpsc::channel::<Box<dyn FnOnce() + Send + 'static>>();
            let (done_tx, done_rx) = std::sync::mpsc::channel::<Result<(), String>>();
            let ctx = context.clone();
            let handle = std::thread::spawn(move || {
                let bind_res = ctx.bind_to_thread().map_err(|error| error.to_string());
                let bound_ok = bind_res.is_ok();
                if done_tx.send(bind_res).is_err() || !bound_ok {
                    return;
                }
                while let Ok(task) = task_rx.recv() {
                    let status = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(task))
                    {
                        Ok(()) => Ok(()),
                        Err(payload) => {
                            let message = if let Some(s) = payload.downcast_ref::<&str>() {
                                (*s).to_owned()
                            } else if let Some(s) = payload.downcast_ref::<String>() {
                                s.clone()
                            } else {
                                "unknown panic payload".to_owned()
                            };
                            Err(message)
                        }
                    };
                    if done_tx.send(status).is_err() {
                        break;
                    }
                }
            });
            senders.push(task_tx);
            dones.push(done_rx);
            handles.push(handle);
        }
        let mut first_bind_err: Option<String> = None;
        for (index, rx) in dones.iter().enumerate() {
            match rx.recv() {
                Ok(Ok(())) => {}
                Ok(Err(message)) => {
                    if first_bind_err.is_none() {
                        first_bind_err = Some(format!(
                            "persistent routed worker {index} failed to bind CUDA context: {message}"
                        ));
                    }
                }
                Err(_) => {
                    if first_bind_err.is_none() {
                        first_bind_err = Some(format!(
                            "persistent routed worker {index} exited before binding CUDA context"
                        ));
                    }
                }
            }
        }
        if let Some(error) = first_bind_err {
            senders.clear();
            for handle in handles {
                let _ = handle.join();
            }
            return Err(error.into());
        }
        Ok(Self {
            senders,
            dones,
            handles,
        })
    }

    pub(crate) fn width(&self) -> usize {
        self.senders.len()
    }

    /// Dispatches up to `self.width()` scoped tasks onto the persistent worker
    /// threads while running `main_fn` on the caller thread, unconditionally
    /// joining every dispatched worker before returning or unwinding.
    ///
    /// Returns `Err` if any dispatched worker panicked (after all sibling
    /// workers have finished and leaving the pool healthy for future rounds).
    pub(crate) fn scope_dispatch<'env, M, R>(
        &self,
        tasks: Vec<Box<dyn FnOnce() + Send + 'env>>,
        main_fn: M,
    ) -> Result<R, String>
    where
        M: FnOnce() -> R,
    {
        struct JoinGuard<'a> {
            dones: &'a [std::sync::mpsc::Receiver<Result<(), String>>],
            dispatched: usize,
        }
        impl JoinGuard<'_> {
            fn finish(mut self) -> Result<(), String> {
                let mut first_error = None;
                for (index, rx) in self.dones[..self.dispatched].iter().enumerate() {
                    match rx.recv() {
                        Ok(Ok(())) => {}
                        Ok(Err(message)) => {
                            if first_error.is_none() {
                                first_error = Some(format!(
                                    "persistent routed worker {index} panicked: {message}"
                                ));
                            }
                        }
                        Err(_) => {
                            if first_error.is_none() {
                                first_error = Some(format!(
                                    "persistent routed worker {index} exited unexpectedly"
                                ));
                            }
                        }
                    }
                }
                self.dispatched = 0;
                match first_error {
                    Some(message) => Err(message),
                    None => Ok(()),
                }
            }
        }
        impl Drop for JoinGuard<'_> {
            fn drop(&mut self) {
                for rx in &self.dones[..self.dispatched] {
                    let _ = rx.recv();
                }
            }
        }
        assert!(
            tasks.len() <= self.senders.len(),
            "RoutedWorkerPool received more tasks than persistent workers"
        );
        let mut guard = JoinGuard {
            dones: &self.dones,
            dispatched: 0,
        };
        for (index, task) in tasks.into_iter().enumerate() {
            // SAFETY: `JoinGuard::finish` / `JoinGuard::drop` unconditionally
            // waits for every dispatched worker to finish before `scope_dispatch`
            // returns or unwinds, so `'env` strictly outlives every worker execution.
            let erased: Box<dyn FnOnce() + Send + 'static> = unsafe { std::mem::transmute(task) };
            self.senders[index]
                .send(erased)
                .expect("persistent routed worker thread exited unexpectedly");
            guard.dispatched += 1;
        }
        let result = main_fn();
        guard.finish()?;
        Ok(result)
    }
}

impl Drop for RoutedWorkerPool {
    fn drop(&mut self) {
        self.senders.clear();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

pub(crate) struct ExpertSlot<'a> {
    pub(crate) spec: &'static v4_spec::V4Spec,
    pub(crate) fp4_accum_arm: FlashFp4AccumArm,
    pub(crate) tilelang_ref: Option<v4_tilelang_ref::TilelangFp4Reference>,
    pub(crate) module: &'a kernels::LoadedModule,
    pub(crate) stream: std::sync::Arc<CudaStream>,
    pub(crate) w1_host: Option<PinnedHostBuffer<u8>>,
    pub(crate) w1_scale_host: Option<PinnedHostBuffer<u8>>,
    pub(crate) w2_host: Option<PinnedHostBuffer<u8>>,
    pub(crate) w2_scale_host: Option<PinnedHostBuffer<u8>>,
    pub(crate) w3_host: Option<PinnedHostBuffer<u8>>,
    pub(crate) w3_scale_host: Option<PinnedHostBuffer<u8>>,
    pub(crate) input_host: PinnedHostBuffer<u16>,
    pub(crate) output_host: PinnedHostBuffer<f32>,
    pub(crate) input_device: DeviceBuffer<u16>,
    pub(crate) w1_device: DeviceBuffer<u8>,
    pub(crate) w1_scale_device: DeviceBuffer<u8>,
    pub(crate) w2_device: DeviceBuffer<u8>,
    pub(crate) w2_scale_device: DeviceBuffer<u8>,
    pub(crate) w3_device: DeviceBuffer<u8>,
    pub(crate) w3_scale_device: DeviceBuffer<u8>,
    pub(crate) input_quantized: DeviceBuffer<f32>,
    pub(crate) input_fp8: Option<DeviceBuffer<u8>>,
    pub(crate) input_fp8_scales: Option<DeviceBuffer<u8>>,
    pub(crate) gate: DeviceBuffer<u16>,
    pub(crate) up: DeviceBuffer<u16>,
    pub(crate) routed: DeviceBuffer<u16>,
    pub(crate) routed_quantized: DeviceBuffer<f32>,
    pub(crate) routed_fp8: Option<DeviceBuffer<u8>>,
    pub(crate) routed_fp8_scales: Option<DeviceBuffer<u8>>,
    pub(crate) output_bf16: DeviceBuffer<u16>,
    pub(crate) output: DeviceBuffer<f32>,
    pub(crate) weight_h2d_ms: f64,
    pub(crate) weight_start: cuda_core::CudaEvent,
    pub(crate) weight_end: cuda_core::CudaEvent,
    pub(crate) kernel_start: cuda_core::CudaEvent,
    pub(crate) kernel_end: cuda_core::CudaEvent,
    pub(crate) complete: cuda_core::CudaEvent,
    pub(crate) batch: Option<ExpertBatchScratch>,
}

/// One routed expert slot held for a whole request instead of one layer.
///
/// Building a slot page-locks 12.75 MiB of staging through `cuMemHostAlloc`
/// (measured at 17.4 ms per call, plus 3.9 ms for the slot's device buffers),
/// which is 21 ms of every layer while the slot dies at the end of that layer.
/// Whoever owns this scratch keeps it in the scope that spans the layer loop.
pub(crate) struct RoutedSlotScratch<'a> {
    slot: Option<ExpertSlot<'a>>,
    pool: Option<RoutedReadPool>,
    cache: Option<RoutedExpertCache>,
    /// One execution slot per route slot for the fan-out drain, each on its own
    /// stream. The single `slot` above stays the whole-request slot for the
    /// pipelined drain; this set is only built when the fan-out asks for it.
    fanout_lanes: Vec<ExpertSlot<'a>>,
    /// Persistent OS worker pool replacing per-layer `std::thread::scope`.
    worker_pool: Option<RoutedWorkerPool>,
}

impl<'a> RoutedSlotScratch<'a> {
    pub(crate) fn new() -> Self {
        Self {
            slot: None,
            pool: None,
            cache: None,
            fanout_lanes: Vec::new(),
            worker_pool: None,
        }
    }

    pub(crate) fn ensure_worker_pool(
        &mut self,
        context: &std::sync::Arc<CudaContext>,
        width: usize,
    ) -> Result<(), Box<dyn Error>> {
        if self.worker_pool.as_ref().map(RoutedWorkerPool::width) != Some(width) {
            self.worker_pool = Some(RoutedWorkerPool::new(context, width)?);
        }
        Ok(())
    }

    pub(crate) fn take_worker_pool(&mut self) -> Option<RoutedWorkerPool> {
        self.worker_pool.take()
    }

    pub(crate) fn put_worker_pool(&mut self, pool: RoutedWorkerPool) {
        self.worker_pool = Some(pool);
    }

    /// Hands the slot to the layer being run, leaving the scratch empty.
    pub(crate) fn take_slot(&mut self) -> Option<ExpertSlot<'a>> {
        self.slot.take()
    }

    /// Takes the layer's last slot back so the next layer can restage into it.
    pub(crate) fn put_slot(&mut self, slot: ExpertSlot<'a>) {
        self.slot = Some(slot);
    }

    pub(crate) fn has_pool(&self) -> bool {
        self.pool.is_some()
    }

    pub(crate) fn has_fanout_lanes(&self, count: usize) -> bool {
        self.fanout_lanes.len() >= count
    }

    /// Hands the pinned read pool to the layer's prefetch, leaving it empty.
    pub(crate) fn take_pool(&mut self) -> Option<RoutedReadPool> {
        self.pool.take()
    }

    /// Takes the pool back after the layer's routed block drained it.
    pub(crate) fn put_pool(&mut self, pool: RoutedReadPool) {
        self.pool = Some(pool);
    }

    /// Builds the identity cache on first use, so page-locking its lanes is a
    /// once-per-request cost like the pool's.
    pub(crate) fn ensure_cache(
        &mut self,
        context: &std::sync::Arc<CudaContext>,
        spec: &'static v4_spec::V4Spec,
        capacity: usize,
    ) -> Result<(), Box<dyn Error>> {
        if self.cache.as_ref().map(|cache| cache.capacity) != Some(capacity)
            || !self
                .cache
                .as_ref()
                .map(|cache| cache.shapes_match(spec))
                .unwrap_or(false)
        {
            self.cache = Some(RoutedExpertCache::new(context, spec, capacity)?);
        }
        Ok(())
    }

    /// One lane per route slot from the identity cache, with a `true` flag where
    /// the lane already holds the expert (skip the read).
    pub(crate) fn take_cache_lanes(
        &mut self,
        layer: usize,
        route_ids: &[i32],
    ) -> Result<(Vec<RoutedReadLane>, Vec<bool>), Box<dyn Error>> {
        self.cache
            .as_mut()
            .ok_or("routed expert cache is not built")?
            .take_lanes(layer, route_ids)
    }

    /// Returns this layer's lanes to the identity cache so a later token can hit.
    pub(crate) fn give_cache_lanes(
        &mut self,
        layer: usize,
        route_ids: &[i32],
        lanes: Vec<RoutedReadLane>,
    ) {
        if let Some(cache) = self.cache.as_mut() {
            cache.give_back(layer, route_ids, lanes);
        }
    }

    /// Returns this layer's lanes to the identity cache, only caching lanes whose
    /// bytes are known-valid (`valid[i] == true`) and returning failed/unloaded
    /// lanes to `spares` so a read error can never poison the cache.
    pub(crate) fn give_cache_lanes_checked(
        &mut self,
        layer: usize,
        route_ids: &[i32],
        lanes: Vec<RoutedReadLane>,
        valid: &[bool],
    ) {
        if let Some(cache) = self.cache.as_mut() {
            cache.give_back_checked(layer, route_ids, lanes, valid);
        }
    }

    /// Hands out one execution slot per route slot, building the missing ones
    /// (and their streams) on first use.
    ///
    /// Page-locking one slot's staging is the same once-per-request cost the
    /// single slot pays, so the whole set is built on the request's first
    /// fan-out layer and kept: later layers upload straight into it.
    pub(crate) fn take_fanout_lanes(
        &mut self,
        count: usize,
        spec: &'static v4_spec::V4Spec,
        context: &std::sync::Arc<CudaContext>,
        module: &'a kernels::LoadedModule,
    ) -> Result<Vec<ExpertSlot<'a>>, Box<dyn Error>> {
        while self.fanout_lanes.len() < count {
            let lane_stream = context.new_stream()?;
            self.fanout_lanes.push(ExpertSlot::new_empty_for(
                spec,
                context,
                module,
                &lane_stream,
            )?);
        }
        Ok(self.fanout_lanes.drain(..count).collect())
    }

    /// Takes the fan-out lanes back after the layer's drain placed their
    /// outputs, so the next layer reuses the same device weights and streams.
    pub(crate) fn put_fanout_lanes(&mut self, lanes: Vec<ExpertSlot<'a>>) {
        self.fanout_lanes.extend(lanes);
    }
}

/// The page-locked staging sizes one routed expert occupies, in the same order
/// the range plan reads them. Mirrors the arithmetic `new_empty_for` uses for
/// the device side; a divergence fails loudly on the range plan's length check
/// rather than quietly reading less than an expert.
pub(crate) fn routed_lane_bytes(spec: &v4_spec::V4Spec) -> [usize; 6] {
    let w1 = spec.moe_intermediate * spec.hidden / 2;
    let w1_scale = spec.moe_intermediate * spec.hidden / 32;
    let w2 = spec.hidden * spec.moe_intermediate / 2;
    let w2_scale = spec.hidden * spec.moe_intermediate / 32;
    [w1, w1_scale, w2, w2_scale, w1, w1_scale]
}

/// One routed slot's worth of page-locked staging, filled by a prefetch worker
/// straight from disk and drained by the weight H2D.
///
/// This is the buffer `restage_weights` used to copy into. Reading into it
/// directly removes the 12.75 MiB host-side `copy_from_slice` per expert and
/// the fresh zeroed `Vec` the streamed reader allocated per tensor. The
/// 2026-09-17 replay measured pinned staging reading at the reuse-buffer rate,
/// not the fresh-buffer rate, so neither removal should cost read bandwidth.
/// One routed slot's worth of page-locked staging, stored as two contiguous
/// buffers (`w1||w2||w3` weights and `w1_scale||w2_scale||w3_scale` scales) so
/// real Flash-0731 shards fill the entire expert in 2 coalesced `pread`s.
pub(crate) struct RoutedReadLane {
    spec: &'static v4_spec::V4Spec,
    weights_host: PinnedHostBuffer<u8>,
    scales_host: PinnedHostBuffer<u8>,
    w1_bytes: usize,
    w2_bytes: usize,
    w3_bytes: usize,
    w1_scale_bytes: usize,
    w2_scale_bytes: usize,
    w3_scale_bytes: usize,
    read_ns: u64,
}

impl RoutedReadLane {
    pub(crate) fn new(
        context: &std::sync::Arc<CudaContext>,
        spec: &'static v4_spec::V4Spec,
    ) -> Result<Self, Box<dyn Error>> {
        let [w1, w1_scale, w2, w2_scale, w3, w3_scale] = routed_lane_bytes(spec);
        Ok(Self {
            spec,
            weights_host: PinnedHostBuffer::zeroed(context, w1 + w2 + w3)?,
            scales_host: PinnedHostBuffer::zeroed(context, w1_scale + w2_scale + w3_scale)?,
            w1_bytes: w1,
            w2_bytes: w2,
            w3_bytes: w3,
            w1_scale_bytes: w1_scale,
            w2_scale_bytes: w2_scale,
            w3_scale_bytes: w3_scale,
            read_ns: 0,
        })
    }

    fn shapes_match(&self, spec: &v4_spec::V4Spec) -> bool {
        let [w1, w1_scale, w2, w2_scale, w3, w3_scale] = routed_lane_bytes(spec);
        self.w1_bytes == w1
            && self.w1_scale_bytes == w1_scale
            && self.w2_bytes == w2
            && self.w2_scale_bytes == w2_scale
            && self.w3_bytes == w3
            && self.w3_scale_bytes == w3_scale
            && self.weights_host.len() == w1 + w2 + w3
            && self.scales_host.len() == w1_scale + w2_scale + w3_scale
    }

    pub(crate) fn h2d_bytes(&self) -> usize {
        self.weights_host.num_bytes() + self.scales_host.num_bytes()
    }

    pub(crate) fn read_ns(&self) -> u64 {
        self.read_ns
    }

    #[cfg(test)]
    pub(crate) fn fill_from_parts_for_test(
        &mut self,
        w1: &[u8],
        w1_scale: &[u8],
        w2: &[u8],
        w2_scale: &[u8],
        w3: &[u8],
        w3_scale: &[u8],
    ) {
        assert_eq!(w1.len(), self.w1_bytes);
        assert_eq!(w2.len(), self.w2_bytes);
        assert_eq!(w3.len(), self.w3_bytes);
        assert_eq!(w1_scale.len(), self.w1_scale_bytes);
        assert_eq!(w2_scale.len(), self.w2_scale_bytes);
        assert_eq!(w3_scale.len(), self.w3_scale_bytes);
        let w = self.weights_host.as_mut_slice();
        w[..self.w1_bytes].copy_from_slice(w1);
        w[self.w1_bytes..self.w1_bytes + self.w2_bytes].copy_from_slice(w2);
        w[self.w1_bytes + self.w2_bytes..].copy_from_slice(w3);
        let s = self.scales_host.as_mut_slice();
        s[..self.w1_scale_bytes].copy_from_slice(w1_scale);
        s[self.w1_scale_bytes..self.w1_scale_bytes + self.w2_scale_bytes].copy_from_slice(w2_scale);
        s[self.w1_scale_bytes + self.w2_scale_bytes..].copy_from_slice(w3_scale);
    }

    /// Reads the layer's expert straight into this lane's two contiguous
    /// page-locked buffers (2 coalesced `pread`s on contiguous shards, skipping
    /// the redundant 768 KiB CPU scale validation scan).
    pub(crate) fn read_into(
        &mut self,
        shard: &safetensors::ShardFile,
        layer: usize,
        expert_id: u16,
    ) -> Result<(), Box<dyn Error>> {
        let plan = v4_expert::RoutedExpertRangePlan::new_for(self.spec, shard, layer, expert_id)?;
        let started = std::time::Instant::now();
        plan.read_into_coalesced_fast(
            shard,
            self.weights_host.as_mut_slice(),
            self.scales_host.as_mut_slice(),
        )?;
        self.read_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        Ok(())
    }
}

/// The six page-locked read lanes a request-scoped scratch keeps, so the routed
/// prefetch reads disk straight into the staging the H2D drains instead of into
/// a `Vec` that is then copied across.
///
/// Six lanes because the six routed experts are read on six streams. The device
/// side still owns exactly one execution slot, so this trades pinned host
/// memory (12.75 MiB per lane) for the per-expert staging copy and per-read
/// allocation, not for six sets of device buffers.
pub(crate) struct RoutedReadPool {
    lanes: Vec<RoutedReadLane>,
}

impl RoutedReadPool {
    pub(crate) fn new(
        context: &std::sync::Arc<CudaContext>,
        spec: &'static v4_spec::V4Spec,
    ) -> Result<Self, Box<dyn Error>> {
        let lanes = (0..spec.experts_per_token)
            .map(|_| RoutedReadLane::new(context, spec))
            .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
        Ok(Self { lanes })
    }

    pub(crate) fn shapes_match(&self, spec: &v4_spec::V4Spec) -> bool {
        !self.lanes.is_empty() && self.lanes.iter().all(|lane| lane.shapes_match(spec))
    }

    /// Hands the lanes out by value so the read workers own them and the drain
    /// can carry them straight to the H2D (and, when the identity cache is on,
    /// back into it). Callers return them with [`Self::give_lanes`].
    pub(crate) fn take_lanes(&mut self) -> Vec<RoutedReadLane> {
        std::mem::take(&mut self.lanes)
    }

    pub(crate) fn give_lanes(&mut self, lanes: Vec<RoutedReadLane>) {
        self.lanes = lanes;
    }
}

/// Request-scoped cache of routed experts keyed by identity `(layer, expert)`,
/// not by route position.
///
/// The bytes a lane holds after `read_into` are exactly what the range plan
/// reads from disk, so serving a hit from a retained lane produces the same
/// device weights a fresh read would: the numeric path is untouched, only
/// *whether* a read happens changes. The cache owns every lane — `entries` for
/// the cached experts and `spares` for the checked-out/evicted ones — so a hit
/// hands its lane straight to the H2D with no copy at all.
///
/// Reuse distance is a full layer sweep (a token reads 43 layers before
/// revisiting one), measured at ~63% consecutive-token overlap on a real
/// prompt, so the payoff only appears once the capacity holds roughly a token's
/// working set (~258 experts); below that it thrashes toward 0%.
pub(crate) struct RoutedExpertCache {
    entries: std::collections::HashMap<(usize, u16), (RoutedReadLane, u64)>,
    spares: Vec<RoutedReadLane>,
    context: std::sync::Arc<CudaContext>,
    spec: &'static v4_spec::V4Spec,
    clock: u64,
    capacity: usize,
    max_lanes: usize,
    pub(crate) hits: usize,
    pub(crate) misses: usize,
}

impl RoutedExpertCache {
    pub(crate) fn new(
        context: &std::sync::Arc<CudaContext>,
        spec: &'static v4_spec::V4Spec,
        capacity: usize,
    ) -> Result<Self, Box<dyn Error>> {
        // Lanes are page-locked lazily as misses arrive, so a short request never
        // pays for the whole capacity. `experts_per_token` lanes are always kept
        // around so a layer where every route misses can still draw one each.
        Ok(Self {
            entries: std::collections::HashMap::new(),
            spares: Vec::new(),
            context: context.clone(),
            spec,
            clock: 0,
            capacity,
            max_lanes: capacity.saturating_add(spec.experts_per_token),
            hits: 0,
            misses: 0,
        })
    }

    pub(crate) fn shapes_match(&self, spec: &v4_spec::V4Spec) -> bool {
        self.entries
            .values()
            .all(|(lane, _)| lane.shapes_match(spec))
            && self.spares.iter().all(|lane| lane.shapes_match(spec))
    }

    /// A free lane, allocating one while under the cap and otherwise evicting the
    /// least-recently-used cached expert.
    fn acquire_lane(&mut self) -> Result<RoutedReadLane, Box<dyn Error>> {
        if let Some(lane) = self.spares.pop() {
            return Ok(lane);
        }
        if self.entries.len() + self.spares.len() < self.max_lanes {
            return RoutedReadLane::new(&self.context, self.spec);
        }
        let victim = self
            .entries
            .iter()
            .min_by_key(|(key, (_, tick))| (*tick, **key))
            .map(|(key, _)| *key)
            .ok_or("routed expert cache has no victim to evict")?;
        let (lane, _) = self
            .entries
            .remove(&victim)
            .ok_or("routed expert cache victim vanished")?;
        Ok(lane)
    }

    /// Hands out one lane per route slot: a cached lane for a hit (bytes already
    /// present), a free lane for a miss (to be read). The `true` flag tells the
    /// read worker to skip the disk read for that slot.
    pub(crate) fn take_lanes(
        &mut self,
        layer: usize,
        route_ids: &[i32],
    ) -> Result<(Vec<RoutedReadLane>, Vec<bool>), Box<dyn Error>> {
        let mut lanes = Vec::with_capacity(route_ids.len());
        let mut hits = Vec::with_capacity(route_ids.len());
        for &raw in route_ids {
            let expert = u16::try_from(raw).map_err(|error| error.to_string())?;
            self.clock += 1;
            match self.entries.remove(&(layer, expert)) {
                Some((lane, _)) => {
                    self.hits += 1;
                    lanes.push(lane);
                    hits.push(true);
                }
                None => {
                    self.misses += 1;
                    lanes.push(self.acquire_lane()?);
                    hits.push(false);
                }
            }
        }
        Ok((lanes, hits))
    }

    /// Takes this layer's lanes back: each becomes the cache entry for its
    /// `(layer, expert)` with a fresh use tick, and the least-recently-used
    /// experts spill into the spare pool while the capacity is exceeded.
    pub(crate) fn give_back(
        &mut self,
        layer: usize,
        route_ids: &[i32],
        lanes: Vec<RoutedReadLane>,
    ) {
        let valid = vec![true; lanes.len()];
        self.give_back_checked(layer, route_ids, lanes, &valid);
    }

    /// Like [`Self::give_back`], but any lane with `valid[i] == false` is
    /// returned to `self.spares` without inserting into `self.entries`, so an
    /// aborted or failed read can never poison an expert's cached weights.
    pub(crate) fn give_back_checked(
        &mut self,
        layer: usize,
        route_ids: &[i32],
        lanes: Vec<RoutedReadLane>,
        valid: &[bool],
    ) {
        for (index, (lane, &raw)) in lanes.into_iter().zip(route_ids).enumerate() {
            let is_valid = valid.get(index).copied().unwrap_or(false);
            let Ok(expert) = u16::try_from(raw) else {
                self.spares.push(lane);
                continue;
            };
            if !is_valid || self.capacity == 0 {
                self.spares.push(lane);
                continue;
            }
            self.clock += 1;
            self.entries.insert((layer, expert), (lane, self.clock));
            while self.entries.len() > self.capacity {
                let Some(victim) = self
                    .entries
                    .iter()
                    .min_by_key(|(key, (_, tick))| (*tick, **key))
                    .map(|(key, _)| *key)
                else {
                    break;
                };
                if let Some((evicted, _)) = self.entries.remove(&victim) {
                    self.spares.push(evicted);
                }
            }
        }
    }
}

impl<'a> ExpertSlot<'a> {
    pub(crate) fn new(
        context: &std::sync::Arc<CudaContext>,
        module: &'a kernels::LoadedModule,
        stream: &std::sync::Arc<CudaStream>,
        weights: &v4_expert::RoutedExpert,
    ) -> Result<Self, Box<dyn Error>> {
        // ponytail: one L0 expert at a time; add slot management only after
        // measured multi-expert traffic requires it.
        let w1_host = PinnedHostBuffer::from_slice(context, &weights.w1)?;
        let w1_scale_host = PinnedHostBuffer::from_slice(context, &weights.w1_scale)?;
        let w2_host = PinnedHostBuffer::from_slice(context, &weights.w2)?;
        let w2_scale_host = PinnedHostBuffer::from_slice(context, &weights.w2_scale)?;
        let w3_host = PinnedHostBuffer::from_slice(context, &weights.w3)?;
        let w3_scale_host = PinnedHostBuffer::from_slice(context, &weights.w3_scale)?;
        let spec = weights.spec;
        let input_host = PinnedHostBuffer::zeroed(context, spec.hidden)?;
        let output_host = PinnedHostBuffer::zeroed(context, spec.hidden)?;
        let input_device = unsafe { DeviceBuffer::uninitialized_async(stream, spec.hidden)? };
        let mut w1_device = unsafe { DeviceBuffer::uninitialized_async(stream, weights.w1.len())? };
        let mut w1_scale_device =
            unsafe { DeviceBuffer::uninitialized_async(stream, weights.w1_scale.len())? };
        let mut w2_device = unsafe { DeviceBuffer::uninitialized_async(stream, weights.w2.len())? };
        let mut w2_scale_device =
            unsafe { DeviceBuffer::uninitialized_async(stream, weights.w2_scale.len())? };
        let mut w3_device = unsafe { DeviceBuffer::uninitialized_async(stream, weights.w3.len())? };
        let mut w3_scale_device =
            unsafe { DeviceBuffer::uninitialized_async(stream, weights.w3_scale.len())? };
        let weight_h2d_start = context.new_event(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
        let weight_h2d_end = context.new_event(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
        weight_h2d_start.record(stream)?;
        // SAFETY: pinned weight sources live through the synchronized completion
        // event below; every destination has the exact matching allocation.
        unsafe {
            w1_device.copy_from_pinned_host_async(stream, &w1_host)?;
            w1_scale_device.copy_from_pinned_host_async(stream, &w1_scale_host)?;
            w2_device.copy_from_pinned_host_async(stream, &w2_host)?;
            w2_scale_device.copy_from_pinned_host_async(stream, &w2_scale_host)?;
            w3_device.copy_from_pinned_host_async(stream, &w3_host)?;
            w3_scale_device.copy_from_pinned_host_async(stream, &w3_scale_host)?;
        }
        weight_h2d_end.record(stream)?;
        weight_h2d_end.synchronize()?;
        let weight_h2d_ms = weight_h2d_start.elapsed_ms(&weight_h2d_end)? as f64;
        let fp4_accum_arm = flash_fp4_accum_arm(spec)?;
        let tilelang_ref = if fp4_accum_arm == FlashFp4AccumArm::TilelangRef {
            let model_dir = v4_model_dir_for(spec)?;
            let reference_dir = v4_tilelang_ref::reference_dir_from_env()?;
            Some(v4_tilelang_ref::load_for_flash(
                context,
                spec,
                &model_dir,
                &reference_dir,
            )?)
        } else {
            None
        };
        let input_quantized = unsafe { DeviceBuffer::uninitialized_async(stream, spec.hidden)? };
        let (input_fp8, input_fp8_scales, routed_fp8, routed_fp8_scales) =
            if fp4_accum_arm.uses_raw_fp8() {
                (
                    Some(DeviceBuffer::<u8>::zeroed(stream, spec.hidden)?),
                    Some(DeviceBuffer::<u8>::zeroed(
                        stream,
                        spec.hidden / v4_state::FP8_BLOCK,
                    )?),
                    Some(DeviceBuffer::<u8>::zeroed(stream, spec.moe_intermediate)?),
                    Some(DeviceBuffer::<u8>::zeroed(
                        stream,
                        spec.moe_intermediate / v4_state::FP8_BLOCK,
                    )?),
                )
            } else {
                (None, None, None, None)
            };
        let gate = unsafe { DeviceBuffer::uninitialized_async(stream, spec.moe_intermediate)? };
        let up = unsafe { DeviceBuffer::uninitialized_async(stream, spec.moe_intermediate)? };
        let routed = unsafe { DeviceBuffer::uninitialized_async(stream, spec.moe_intermediate)? };
        let routed_quantized =
            unsafe { DeviceBuffer::uninitialized_async(stream, spec.moe_intermediate)? };
        let output_bf16 = unsafe { DeviceBuffer::uninitialized_async(stream, spec.hidden)? };
        let output = unsafe { DeviceBuffer::uninitialized_async(stream, spec.hidden)? };
        let kernel_start = context.new_event(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
        let kernel_end = context.new_event(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
        let complete = context.new_event(None)?;
        complete.record(stream)?;
        complete.synchronize()?;
        Ok(Self {
            spec,
            fp4_accum_arm,
            tilelang_ref,
            module,
            stream: stream.clone(),
            w1_host: Some(w1_host),
            w1_scale_host: Some(w1_scale_host),
            w2_host: Some(w2_host),
            w2_scale_host: Some(w2_scale_host),
            w3_host: Some(w3_host),
            w3_scale_host: Some(w3_scale_host),
            input_host,
            output_host,
            input_device,
            w1_device,
            w1_scale_device,
            w2_device,
            w2_scale_device,
            w3_device,
            w3_scale_device,
            input_quantized,
            input_fp8,
            input_fp8_scales,
            gate,
            up,
            routed,
            routed_quantized,
            routed_fp8,
            routed_fp8_scales,
            output_bf16,
            output,
            weight_h2d_ms,
            weight_start: weight_h2d_start,
            weight_end: weight_h2d_end,
            kernel_start,
            kernel_end,
            complete,
            batch: None,
        })
    }

    /// Builds a slot for `weights`, restaging `recycled`'s pinned staging
    /// buffers when the shapes match and falling back to [`Self::new`] when they
    /// do not.
    ///
    /// Page-locking those six buffers is the whole cost of building a slot
    /// (measured: 12.96 ms of the 14.40 ms each expert costs in a 1-step run),
    /// and the routed experts a layer visits all have the same shape, so a layer
    /// loop can keep one slot and restage it instead of rebuilding. The caller
    /// must pass the same context/module/stream the recycled slot was built
    /// with; the restaged buffers are the source of the weight H2D copies either
    /// way, so the lifetime rule from `new` still holds.
    pub(crate) fn new_or_restage(
        recycled: Option<Self>,
        context: &std::sync::Arc<CudaContext>,
        module: &'a kernels::LoadedModule,
        stream: &std::sync::Arc<CudaStream>,
        weights: &v4_expert::RoutedExpert,
    ) -> Result<Self, Box<dyn Error>> {
        match recycled {
            Some(mut slot) if slot.staging_shapes_match(weights) => {
                slot.restage_weights(weights)?;
                Ok(slot)
            }
            _ => Self::new(context, module, stream, weights),
        }
    }

    fn staging_shapes_match(&self, weights: &v4_expert::RoutedExpert) -> bool {
        self.w1_host
            .as_ref()
            .is_some_and(|b| b.len() == weights.w1.len())
            && self
                .w1_scale_host
                .as_ref()
                .is_some_and(|b| b.len() == weights.w1_scale.len())
            && self
                .w2_host
                .as_ref()
                .is_some_and(|b| b.len() == weights.w2.len())
            && self
                .w2_scale_host
                .as_ref()
                .is_some_and(|b| b.len() == weights.w2_scale.len())
            && self
                .w3_host
                .as_ref()
                .is_some_and(|b| b.len() == weights.w3.len())
            && self
                .w3_scale_host
                .as_ref()
                .is_some_and(|b| b.len() == weights.w3_scale.len())
    }

    fn ensure_weight_host_staging(&mut self) -> Result<(), Box<dyn Error>> {
        let [w1_b, w1s_b, w2_b, w2s_b, w3_b, w3s_b] = routed_lane_bytes(self.spec);
        let ctx = self.stream.context();
        if self.w1_host.is_none() {
            self.w1_host = Some(PinnedHostBuffer::zeroed(ctx, w1_b)?);
        }
        if self.w1_scale_host.is_none() {
            self.w1_scale_host = Some(PinnedHostBuffer::zeroed(ctx, w1s_b)?);
        }
        if self.w2_host.is_none() {
            self.w2_host = Some(PinnedHostBuffer::zeroed(ctx, w2_b)?);
        }
        if self.w2_scale_host.is_none() {
            self.w2_scale_host = Some(PinnedHostBuffer::zeroed(ctx, w2s_b)?);
        }
        if self.w3_host.is_none() {
            self.w3_host = Some(PinnedHostBuffer::zeroed(ctx, w3_b)?);
        }
        if self.w3_scale_host.is_none() {
            self.w3_scale_host = Some(PinnedHostBuffer::zeroed(ctx, w3s_b)?);
        }
        Ok(())
    }

    /// Enqueues async H2D from the slot's 6 pinned weight staging buffers into
    /// its device buffers. Callers must ensure staging is populated and keep
    /// `self` alive until `self.weight_end` / `self.complete` synchronizes.
    fn enqueue_weight_host_h2d_async(&mut self) -> Result<(), Box<dyn Error>> {
        let w1_host = self.w1_host.as_ref().expect("weight host staging ensured");
        let w1_scale_host = self
            .w1_scale_host
            .as_ref()
            .expect("weight host staging ensured");
        let w2_host = self.w2_host.as_ref().expect("weight host staging ensured");
        let w2_scale_host = self
            .w2_scale_host
            .as_ref()
            .expect("weight host staging ensured");
        let w3_host = self.w3_host.as_ref().expect("weight host staging ensured");
        let w3_scale_host = self
            .w3_scale_host
            .as_ref()
            .expect("weight host staging ensured");
        // SAFETY: pinned staging buffers live through the caller's stream sync.
        unsafe {
            self.w1_device
                .copy_from_pinned_host_async(&self.stream, w1_host)?;
            self.w1_scale_device
                .copy_from_pinned_host_async(&self.stream, w1_scale_host)?;
            self.w2_device
                .copy_from_pinned_host_async(&self.stream, w2_host)?;
            self.w2_scale_device
                .copy_from_pinned_host_async(&self.stream, w2_scale_host)?;
            self.w3_device
                .copy_from_pinned_host_async(&self.stream, w3_host)?;
            self.w3_scale_device
                .copy_from_pinned_host_async(&self.stream, w3_scale_host)?;
        }
        Ok(())
    }

    /// Copies `weights` into this slot's existing pinned buffers and re-uploads
    /// them to the device, replacing both the device-side weights and
    /// `weight_h2d_ms`. Mirrors what `load_range_execute_into` does for the QD4
    /// lane path, which never rebuilds a slot per expert.
    pub(crate) fn restage_weights(
        &mut self,
        weights: &v4_expert::RoutedExpert,
    ) -> Result<(), Box<dyn Error>> {
        self.ensure_weight_host_staging()?;
        self.w1_host
            .as_mut()
            .expect("ensured")
            .as_mut_slice()
            .copy_from_slice(&weights.w1);
        self.w1_scale_host
            .as_mut()
            .expect("ensured")
            .as_mut_slice()
            .copy_from_slice(&weights.w1_scale);
        self.w2_host
            .as_mut()
            .expect("ensured")
            .as_mut_slice()
            .copy_from_slice(&weights.w2);
        self.w2_scale_host
            .as_mut()
            .expect("ensured")
            .as_mut_slice()
            .copy_from_slice(&weights.w2_scale);
        self.w3_host
            .as_mut()
            .expect("ensured")
            .as_mut_slice()
            .copy_from_slice(&weights.w3);
        self.w3_scale_host
            .as_mut()
            .expect("ensured")
            .as_mut_slice()
            .copy_from_slice(&weights.w3_scale);
        self.weight_start.record(&self.stream)?;
        self.enqueue_weight_host_h2d_async()?;
        self.weight_end.record(&self.stream)?;
        self.weight_end.synchronize()?;
        self.weight_h2d_ms = self.weight_start.elapsed_ms(&self.weight_end)? as f64;
        Ok(())
    }

    fn upload_lane_async_to_targets(
        stream: &CudaStream,
        weight_start: &cuda_core::CudaEvent,
        weight_end: &cuda_core::CudaEvent,
        lane: &RoutedReadLane,
        dst: [&mut DeviceBuffer<u8>; 6],
        mismatch_err: &'static str,
    ) -> Result<(), Box<dyn Error>> {
        let expected = [
            lane.w1_bytes,
            lane.w1_scale_bytes,
            lane.w2_bytes,
            lane.w2_scale_bytes,
            lane.w3_bytes,
            lane.w3_scale_bytes,
        ];
        if dst.iter().zip(expected).any(|(buf, len)| buf.len() != len) {
            return Err(mismatch_err.into());
        }
        weight_start.record(stream)?;
        // SAFETY: `lane.weights_host` and `lane.scales_host` are pinned buffers
        // laid out as w1||w2||w3 and s1||s2||s3; `dst` buffers are exclusively
        // borrowed and callers keep `lane` alive until `self.complete` finishes.
        unsafe {
            let w_ptr = lane.weights_host.as_ptr();
            let s_ptr = lane.scales_host.as_ptr();
            let cu_stream = stream.cu_stream();
            let srcs = [
                w_ptr,
                s_ptr,
                w_ptr.add(lane.w1_bytes),
                s_ptr.add(lane.w1_scale_bytes),
                w_ptr.add(lane.w1_bytes + lane.w2_bytes),
                s_ptr.add(lane.w1_scale_bytes + lane.w2_scale_bytes),
            ];
            for ((buf, src), bytes) in dst.into_iter().zip(srcs).zip(expected) {
                cuda_core::memory::memcpy_htod_async(buf.cu_deviceptr(), src, bytes, cu_stream)?;
            }
        }
        weight_end.record(stream)?;
        Ok(())
    }

    /// Enqueues async H2D of a coalesced pinned read lane onto `self.stream`
    /// without synchronizing the host thread. Stream FIFO order guarantees the
    /// subsequent kernels wait for the weight upload without a CPU bubble.
    pub(crate) fn upload_lane_async(
        &mut self,
        lane: &RoutedReadLane,
    ) -> Result<(), Box<dyn Error>> {
        Self::upload_lane_async_to_targets(
            &self.stream,
            &self.weight_start,
            &self.weight_end,
            lane,
            [
                &mut self.w1_device,
                &mut self.w1_scale_device,
                &mut self.w2_device,
                &mut self.w2_scale_device,
                &mut self.w3_device,
                &mut self.w3_scale_device,
            ],
            "pinned read lane does not match the execution slot geometry",
        )
    }

    /// Enqueues async H2D of a coalesced pinned read lane onto `self.stream`
    /// directly into an external `VramExpertWeightSlot` (zero D2D, zero host sync).
    /// Callers must order `self.stream.wait(&dst.last_use_event)` beforehand and
    /// keep `lane` alive until `self.complete` finishes (or is waited on the main stream).
    pub(crate) fn upload_lane_async_into(
        &self,
        lane: &RoutedReadLane,
        dst: &mut VramExpertWeightSlot,
    ) -> Result<(), Box<dyn Error>> {
        Self::upload_lane_async_to_targets(
            &self.stream,
            &self.weight_start,
            &self.weight_end,
            lane,
            [
                &mut dst.w1,
                &mut dst.w1_scale,
                &mut dst.w2,
                &mut dst.w2_scale,
                &mut dst.w3,
                &mut dst.w3_scale,
            ],
            "pinned read lane does not match VRAM expert cache slot geometry",
        )
    }

    pub(crate) fn upload_lane(&mut self, lane: &RoutedReadLane) -> Result<(), Box<dyn Error>> {
        self.upload_lane_async(lane)?;
        self.weight_end.synchronize()?;
        self.weight_h2d_ms = self.weight_start.elapsed_ms(&self.weight_end)? as f64;
        Ok(())
    }

    pub(crate) fn new_empty(
        context: &std::sync::Arc<CudaContext>,
        module: &'a kernels::LoadedModule,
        stream: &std::sync::Arc<CudaStream>,
    ) -> Result<Self, Box<dyn Error>> {
        Self::new_empty_for(&v4_spec::PRO, context, module, stream)
    }

    pub(crate) fn new_empty_for(
        spec: &'static v4_spec::V4Spec,
        context: &std::sync::Arc<CudaContext>,
        module: &'a kernels::LoadedModule,
        stream: &std::sync::Arc<CudaStream>,
    ) -> Result<Self, Box<dyn Error>> {
        let [w1_bytes, w1_scale_bytes, w2_bytes, w2_scale_bytes, w3_bytes, w3_scale_bytes] =
            routed_lane_bytes(spec);
        // Fast fan-out / VRAM-cache paths read through `RoutedReadLane` and never
        // touch per-slot `w*_host` buffers; keeping them `None` avoids 12.75 MiB
        // (76.5 MiB across 6 lanes) of unused page-locked host RAM. Legacy
        // `load_range_execute_into` / `restage_weights` lazily allocate on demand.
        let input_host = PinnedHostBuffer::zeroed(context, spec.hidden)?;
        let output_host = PinnedHostBuffer::zeroed(context, spec.hidden)?;
        let input_device = unsafe { DeviceBuffer::uninitialized_async(stream, spec.hidden)? };
        let w1_device = unsafe { DeviceBuffer::uninitialized_async(stream, w1_bytes)? };
        let w1_scale_device = unsafe { DeviceBuffer::uninitialized_async(stream, w1_scale_bytes)? };
        let w2_device = unsafe { DeviceBuffer::uninitialized_async(stream, w2_bytes)? };
        let w2_scale_device = unsafe { DeviceBuffer::uninitialized_async(stream, w2_scale_bytes)? };
        let w3_device = unsafe { DeviceBuffer::uninitialized_async(stream, w3_bytes)? };
        let w3_scale_device = unsafe { DeviceBuffer::uninitialized_async(stream, w3_scale_bytes)? };
        let fp4_accum_arm = flash_fp4_accum_arm(spec)?;
        let tilelang_ref = if fp4_accum_arm == FlashFp4AccumArm::TilelangRef {
            let model_dir = v4_model_dir_for(spec)?;
            let reference_dir = v4_tilelang_ref::reference_dir_from_env()?;
            Some(v4_tilelang_ref::load_for_flash(
                context,
                spec,
                &model_dir,
                &reference_dir,
            )?)
        } else {
            None
        };
        let input_quantized = unsafe { DeviceBuffer::uninitialized_async(stream, spec.hidden)? };
        let (input_fp8, input_fp8_scales, routed_fp8, routed_fp8_scales) =
            if fp4_accum_arm.uses_raw_fp8() {
                (
                    Some(DeviceBuffer::<u8>::zeroed(stream, spec.hidden)?),
                    Some(DeviceBuffer::<u8>::zeroed(
                        stream,
                        spec.hidden / v4_state::FP8_BLOCK,
                    )?),
                    Some(DeviceBuffer::<u8>::zeroed(stream, spec.moe_intermediate)?),
                    Some(DeviceBuffer::<u8>::zeroed(
                        stream,
                        spec.moe_intermediate / v4_state::FP8_BLOCK,
                    )?),
                )
            } else {
                (None, None, None, None)
            };
        let gate = unsafe { DeviceBuffer::uninitialized_async(stream, spec.moe_intermediate)? };
        let up = unsafe { DeviceBuffer::uninitialized_async(stream, spec.moe_intermediate)? };
        let routed = unsafe { DeviceBuffer::uninitialized_async(stream, spec.moe_intermediate)? };
        let routed_quantized =
            unsafe { DeviceBuffer::uninitialized_async(stream, spec.moe_intermediate)? };
        let output_bf16 = unsafe { DeviceBuffer::uninitialized_async(stream, spec.hidden)? };
        let output = unsafe { DeviceBuffer::uninitialized_async(stream, spec.hidden)? };
        let kernel_start = context.new_event(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
        let kernel_end = context.new_event(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
        let weight_start = context.new_event(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
        let weight_end = context.new_event(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))?;
        let complete = context.new_event(None)?;
        weight_start.record(stream)?;
        weight_end.record(stream)?;
        complete.record(stream)?;
        complete.synchronize()?;
        Ok(Self {
            spec,
            fp4_accum_arm,
            tilelang_ref,
            module,
            stream: stream.clone(),
            w1_host: None,
            w1_scale_host: None,
            w2_host: None,
            w2_scale_host: None,
            w3_host: None,
            w3_scale_host: None,
            input_host,
            output_host,
            input_device,
            w1_device,
            w1_scale_device,
            w2_device,
            w2_scale_device,
            w3_device,
            w3_scale_device,
            input_quantized,
            input_fp8,
            input_fp8_scales,
            gate,
            up,
            routed,
            routed_quantized,
            routed_fp8,
            routed_fp8_scales,
            output_bf16,
            output,
            weight_h2d_ms: 0.0,
            weight_start,
            weight_end,
            kernel_start,
            kernel_end,
            complete,
            batch: None,
        })
    }

    pub(crate) fn load_range_execute_into(
        &mut self,
        shard: &safetensors::ShardFile,
        plan: &v4_expert::RoutedExpertRangePlan,
        input: &[u16],
        route_weight: f32,
        output: &mut [f32],
        profile_origin: Option<std::time::Instant>,
        profile_submit_ns: Option<u64>,
    ) -> Result<RoutedLaneExecution, Box<dyn Error>> {
        self.ensure_weight_host_staging()?;
        let mut timeline = profile_origin.map(|origin| RoutedLaneTimeline {
            submit_ns: profile_submit_ns.unwrap_or_else(|| timeline_elapsed_ns(origin)),
            read_start_ns: timeline_elapsed_ns(origin),
            read_end_ns: 0,
            h2d_enqueued_ns: 0,
            kernel_enqueued_ns: 0,
            d2h_enqueued_ns: 0,
            complete_ns: 0,
            h2d_event_ns: 0,
            kernel_event_ns: 0,
        });
        let read_started = std::time::Instant::now();
        plan.read_into(
            shard,
            [
                self.w1_host.as_mut().expect("ensured").as_mut_slice(),
                self.w1_scale_host.as_mut().expect("ensured").as_mut_slice(),
                self.w2_host.as_mut().expect("ensured").as_mut_slice(),
                self.w2_scale_host.as_mut().expect("ensured").as_mut_slice(),
                self.w3_host.as_mut().expect("ensured").as_mut_slice(),
                self.w3_scale_host.as_mut().expect("ensured").as_mut_slice(),
            ],
        )?;
        let read_ns = u64::try_from(read_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if let Some(timeline) = timeline.as_mut() {
            timeline.read_end_ns = timeline_elapsed_ns(profile_origin.expect("timeline origin"));
        }
        self.weight_start.record(&self.stream)?;
        self.enqueue_weight_host_h2d_async()?;
        if let Some(timeline) = timeline.as_mut() {
            timeline.h2d_enqueued_ns =
                timeline_elapsed_ns(profile_origin.expect("timeline origin"));
        }
        self.weight_end.record(&self.stream)?;
        let kernel_ns = self.execute_into(
            input,
            route_weight,
            output,
            timeline.as_mut(),
            profile_origin,
        )?;
        self.weight_end.synchronize()?;
        let h2d_ns = (self.weight_start.elapsed_ms(&self.weight_end)? as f64 * 1_000_000.0) as u64;
        if let Some(timeline) = timeline.as_mut() {
            timeline.h2d_event_ns = h2d_ns;
            timeline.kernel_event_ns = kernel_ns;
        }
        Ok(RoutedLaneExecution {
            read_ns,
            h2d_ns,
            kernel_ns,
            timeline,
        })
    }

    pub(crate) fn execute(
        &mut self,
        input: &[u16],
        route_weight: f32,
    ) -> Result<(Vec<f32>, u64), Box<dyn Error>> {
        let mut output = vec![0.0_f32; self.spec.hidden];
        let gpu_ns = self.execute_into(input, route_weight, &mut output, None, None)?;
        Ok((output, gpu_ns))
    }

    pub(crate) fn execute_with_flash_trace(
        &mut self,
        input: &[u16],
        route_weight: f32,
    ) -> Result<(Vec<f32>, u64, FlashExpertTrace), Box<dyn Error>> {
        let (output, gpu_ns) = self.execute(input, route_weight)?;
        let ((input_fp8, input_scale), (w2_input_fp8, w2_input_scale)) = if self
            .fp4_accum_arm
            .uses_raw_fp8()
        {
            let input_fp8 = self
                .input_fp8
                .as_ref()
                .ok_or("Flash raw-FP8 arm lost its input FP8 buffer")?;
            let input_scale = self
                .input_fp8_scales
                .as_ref()
                .ok_or("Flash raw-FP8 arm lost its input FP8 scales")?;
            let w2_input_fp8 = self
                .routed_fp8
                .as_ref()
                .ok_or("Flash raw-FP8 arm lost its routed FP8 buffer")?;
            let w2_input_scale = self
                .routed_fp8_scales
                .as_ref()
                .ok_or("Flash raw-FP8 arm lost its routed FP8 scales")?;
            (
                (
                    input_fp8.to_host_vec(&self.stream)?,
                    input_scale.to_host_vec(&self.stream)?,
                ),
                (
                    w2_input_fp8.to_host_vec(&self.stream)?,
                    w2_input_scale.to_host_vec(&self.stream)?,
                ),
            )
        } else {
            (
                flash_parity_capture_activation_fp8(self.module, &self.stream, &self.input_device)?,
                flash_parity_capture_activation_fp8(self.module, &self.stream, &self.routed)?,
            )
        };
        Ok((
            output,
            gpu_ns,
            FlashExpertTrace {
                input_fp8,
                input_scale,
                w1: self.gate.to_host_vec(&self.stream)?,
                w3: self.up.to_host_vec(&self.stream)?,
                swiglu: self.routed.to_host_vec(&self.stream)?,
                w2_input_fp8,
                w2_input_scale,
                output: self.output_bf16.to_host_vec(&self.stream)?,
            },
        ))
    }

    pub(crate) fn execute_into(
        &mut self,
        input: &[u16],
        route_weight: f32,
        output: &mut [f32],
        mut timeline: Option<&mut RoutedLaneTimeline>,
        profile_origin: Option<std::time::Instant>,
    ) -> Result<u64, Box<dyn Error>> {
        if v4_expert::validate_input_for(self.spec, input, route_weight)? != 1 {
            return Err("resident expert slot accepts exactly one row".into());
        }
        if output.len() != self.spec.hidden {
            return Err("resident expert output requires one complete hidden row".into());
        }
        self.stream.context().bind_to_thread()?;
        self.input_host.as_mut_slice().copy_from_slice(input);
        // SAFETY: the input stager and all device buffers remain owned by this
        // slot until the reused completion event synchronizes below.
        unsafe {
            self.input_device
                .copy_from_pinned_host_async(&self.stream, &self.input_host)?;
        }
        if let (Some(timeline), Some(origin)) = (timeline.as_deref_mut(), profile_origin) {
            timeline.kernel_enqueued_ns = timeline_elapsed_ns(origin);
        }
        self.kernel_start.record(&self.stream)?;
        if self.fp4_accum_arm.uses_raw_fp8() {
            {
                let input_fp8 = self
                    .input_fp8
                    .as_mut()
                    .ok_or("Flash block32 arm lost its input FP8 buffer")?;
                let input_scales = self
                    .input_fp8_scales
                    .as_mut()
                    .ok_or("Flash block32 arm lost its input FP8 scales")?;
                launch_v4_activation_quantize_raw(
                    self.module,
                    &self.stream,
                    &self.input_device,
                    input_fp8,
                    input_scales,
                )?;
            }
            let input_fp8 = self
                .input_fp8
                .as_ref()
                .ok_or("Flash block32 arm lost its input FP8 buffer")?;
            let input_scales = self
                .input_fp8_scales
                .as_ref()
                .ok_or("Flash block32 arm lost its input FP8 scales")?;
            match self.fp4_accum_arm {
                FlashFp4AccumArm::Block32 => {
                    launch_v4_fp4_matvec_block32(
                        self.module,
                        &self.stream,
                        input_fp8,
                        input_scales,
                        &self.w1_device,
                        &self.w1_scale_device,
                        &mut self.gate,
                        1,
                        self.spec.moe_intermediate,
                        self.spec.hidden,
                    )?;
                    launch_v4_fp4_matvec_block32(
                        self.module,
                        &self.stream,
                        input_fp8,
                        input_scales,
                        &self.w3_device,
                        &self.w3_scale_device,
                        &mut self.up,
                        1,
                        self.spec.moe_intermediate,
                        self.spec.hidden,
                    )?;
                }
                FlashFp4AccumArm::TilelangRef => {
                    let reference = self
                        .tilelang_ref
                        .as_ref()
                        .ok_or("tilelang_ref arm lost its validated reference")?;
                    launch_v4_fp4_tilelang_ref(
                        reference,
                        &self.stream,
                        input_fp8,
                        input_scales,
                        &self.w1_device,
                        &self.w1_scale_device,
                        &mut self.gate,
                        1,
                        self.spec.moe_intermediate,
                        self.spec.hidden,
                    )?;
                    launch_v4_fp4_tilelang_ref(
                        reference,
                        &self.stream,
                        input_fp8,
                        input_scales,
                        &self.w3_device,
                        &self.w3_scale_device,
                        &mut self.up,
                        1,
                        self.spec.moe_intermediate,
                        self.spec.hidden,
                    )?;
                }
                FlashFp4AccumArm::Fp8Mma => {
                    launch_v4_fp4_matvec_mma(
                        self.module,
                        &self.stream,
                        input_fp8,
                        input_scales,
                        &self.w1_device,
                        &self.w1_scale_device,
                        &mut self.gate,
                        1,
                        self.spec.moe_intermediate,
                        self.spec.hidden,
                    )?;
                    launch_v4_fp4_matvec_mma(
                        self.module,
                        &self.stream,
                        input_fp8,
                        input_scales,
                        &self.w3_device,
                        &self.w3_scale_device,
                        &mut self.up,
                        1,
                        self.spec.moe_intermediate,
                        self.spec.hidden,
                    )?;
                }
                FlashFp4AccumArm::Current => {
                    return Err("current FP4 arm entered raw-FP8 branch".into());
                }
            }
        } else {
            launch_v4_activation_quantize(
                self.module,
                &self.stream,
                &self.input_device,
                &mut self.input_quantized,
            )?;
            launch_v4_fp4_matvec(
                self.module,
                &self.stream,
                &self.input_quantized,
                &self.w1_device,
                &self.w1_scale_device,
                &mut self.gate,
                1,
                self.spec.moe_intermediate,
                self.spec.hidden,
            )?;
            launch_v4_fp4_matvec(
                self.module,
                &self.stream,
                &self.input_quantized,
                &self.w3_device,
                &self.w3_scale_device,
                &mut self.up,
                1,
                self.spec.moe_intermediate,
                self.spec.hidden,
            )?;
        }
        launch_v4_swiglu_route(
            self.module,
            &self.stream,
            &self.gate,
            &self.up,
            &mut self.routed,
            route_weight,
        )?;
        if self.fp4_accum_arm.uses_raw_fp8() {
            {
                let routed_fp8 = self
                    .routed_fp8
                    .as_mut()
                    .ok_or("Flash block32 arm lost its routed FP8 buffer")?;
                let routed_scales = self
                    .routed_fp8_scales
                    .as_mut()
                    .ok_or("Flash block32 arm lost its routed FP8 scales")?;
                launch_v4_activation_quantize_raw(
                    self.module,
                    &self.stream,
                    &self.routed,
                    routed_fp8,
                    routed_scales,
                )?;
            }
            let routed_fp8 = self
                .routed_fp8
                .as_ref()
                .ok_or("Flash block32 arm lost its routed FP8 buffer")?;
            let routed_scales = self
                .routed_fp8_scales
                .as_ref()
                .ok_or("Flash block32 arm lost its routed FP8 scales")?;
            match self.fp4_accum_arm {
                FlashFp4AccumArm::Block32 => launch_v4_fp4_matvec_block32(
                    self.module,
                    &self.stream,
                    routed_fp8,
                    routed_scales,
                    &self.w2_device,
                    &self.w2_scale_device,
                    &mut self.output_bf16,
                    1,
                    self.spec.hidden,
                    self.spec.moe_intermediate,
                )?,
                FlashFp4AccumArm::TilelangRef => launch_v4_fp4_tilelang_ref(
                    self.tilelang_ref
                        .as_ref()
                        .ok_or("tilelang_ref arm lost its validated reference")?,
                    &self.stream,
                    routed_fp8,
                    routed_scales,
                    &self.w2_device,
                    &self.w2_scale_device,
                    &mut self.output_bf16,
                    1,
                    self.spec.hidden,
                    self.spec.moe_intermediate,
                )?,
                FlashFp4AccumArm::Fp8Mma => launch_v4_fp4_matvec_mma(
                    self.module,
                    &self.stream,
                    routed_fp8,
                    routed_scales,
                    &self.w2_device,
                    &self.w2_scale_device,
                    &mut self.output_bf16,
                    1,
                    self.spec.hidden,
                    self.spec.moe_intermediate,
                )?,
                FlashFp4AccumArm::Current => {
                    return Err("current FP4 arm entered raw-FP8 branch".into());
                }
            }
        } else {
            launch_v4_activation_quantize(
                self.module,
                &self.stream,
                &self.routed,
                &mut self.routed_quantized,
            )?;
            launch_v4_fp4_matvec(
                self.module,
                &self.stream,
                &self.routed_quantized,
                &self.w2_device,
                &self.w2_scale_device,
                &mut self.output_bf16,
                1,
                self.spec.hidden,
                self.spec.moe_intermediate,
            )?;
        }
        launch_v4_bf16_to_f32(
            self.module,
            &self.stream,
            &self.output_bf16,
            &mut self.output,
        )?;
        self.kernel_end.record(&self.stream)?;
        // SAFETY: output_host stays exclusively borrowed until `complete`
        // proves the D2H copy has finished.
        unsafe {
            self.output
                .copy_to_pinned_host_async(&self.stream, &mut self.output_host)?;
        }
        if let (Some(timeline), Some(origin)) = (timeline.as_deref_mut(), profile_origin) {
            timeline.d2h_enqueued_ns = timeline_elapsed_ns(origin);
        }
        self.complete.record(&self.stream)?;
        self.complete.synchronize()?;
        if let (Some(timeline), Some(origin)) = (timeline.as_deref_mut(), profile_origin) {
            timeline.complete_ns = timeline_elapsed_ns(origin);
        }
        let gpu_ns = (self.kernel_start.elapsed_ms(&self.kernel_end)? as f64 * 1_000_000.0) as u64;
        output.copy_from_slice(self.output_host.as_slice());
        Ok(gpu_ns)
    }

    /// Executes this expert on GPU using an already FP8-quantized shared
    /// `ffn_input` buffer, skipping CPU NaN scans, input H2D, input quantize,
    /// and per-lane output D2H. Leaves the FP32 contribution in `self.output`
    /// and records `self.complete` so the main stream can `stream.wait(&slot.complete)`.
    pub(crate) fn execute_prequantized_device_no_d2h(
        &mut self,
        input_fp8: &DeviceBuffer<u8>,
        input_scales: &DeviceBuffer<u8>,
        input_ready: &cuda_core::CudaEvent,
        route_weight: f32,
    ) -> Result<(), Box<dyn Error>> {
        self.execute_prequantized_device_no_d2h_inner(
            input_fp8,
            input_scales,
            input_ready,
            route_weight,
            None,
        )
    }

    /// Zero-copy variant of [`Self::execute_prequantized_device_no_d2h`] that
    /// reads weights directly from `weights` (e.g., a resident `VramExpertWeightSlot`)
    /// without any H2D or D2D copy.
    pub(crate) fn execute_prequantized_device_no_d2h_with_weights(
        &mut self,
        input_fp8: &DeviceBuffer<u8>,
        input_scales: &DeviceBuffer<u8>,
        input_ready: &cuda_core::CudaEvent,
        route_weight: f32,
        weights: ExpertDeviceWeightsRef<'_>,
    ) -> Result<(), Box<dyn Error>> {
        self.execute_prequantized_device_no_d2h_inner(
            input_fp8,
            input_scales,
            input_ready,
            route_weight,
            Some(weights),
        )
    }

    fn execute_prequantized_device_no_d2h_inner(
        &mut self,
        input_fp8: &DeviceBuffer<u8>,
        input_scales: &DeviceBuffer<u8>,
        input_ready: &cuda_core::CudaEvent,
        route_weight: f32,
        weights: Option<ExpertDeviceWeightsRef<'_>>,
    ) -> Result<(), Box<dyn Error>> {
        if !self.fp4_accum_arm.uses_raw_fp8() {
            return Err("prequantized GPU expert path requires raw-FP8 FP4 arm".into());
        }
        if !route_weight.is_finite()
            || input_fp8.len() != self.spec.hidden
            || input_scales.len() != self.spec.hidden / v4_state::FP8_BLOCK
        {
            return Err("prequantized GPU expert input contract mismatch".into());
        }
        let (w1, w1_scale, w2, w2_scale, w3, w3_scale) = match weights {
            Some(w) => (w.w1, w.w1_scale, w.w2, w.w2_scale, w.w3, w.w3_scale),
            None => (
                &self.w1_device,
                &self.w1_scale_device,
                &self.w2_device,
                &self.w2_scale_device,
                &self.w3_device,
                &self.w3_scale_device,
            ),
        };
        self.stream.wait(input_ready)?;
        self.kernel_start.record(&self.stream)?;
        match self.fp4_accum_arm {
            FlashFp4AccumArm::Block32 => {
                launch_v4_fp4_matvec_block32(
                    self.module,
                    &self.stream,
                    input_fp8,
                    input_scales,
                    w1,
                    w1_scale,
                    &mut self.gate,
                    1,
                    self.spec.moe_intermediate,
                    self.spec.hidden,
                )?;
                launch_v4_fp4_matvec_block32(
                    self.module,
                    &self.stream,
                    input_fp8,
                    input_scales,
                    w3,
                    w3_scale,
                    &mut self.up,
                    1,
                    self.spec.moe_intermediate,
                    self.spec.hidden,
                )?;
            }
            FlashFp4AccumArm::TilelangRef => {
                let reference = self
                    .tilelang_ref
                    .as_ref()
                    .ok_or("tilelang_ref arm lost its validated reference")?;
                launch_v4_fp4_tilelang_ref(
                    reference,
                    &self.stream,
                    input_fp8,
                    input_scales,
                    w1,
                    w1_scale,
                    &mut self.gate,
                    1,
                    self.spec.moe_intermediate,
                    self.spec.hidden,
                )?;
                launch_v4_fp4_tilelang_ref(
                    reference,
                    &self.stream,
                    input_fp8,
                    input_scales,
                    w3,
                    w3_scale,
                    &mut self.up,
                    1,
                    self.spec.moe_intermediate,
                    self.spec.hidden,
                )?;
            }
            FlashFp4AccumArm::Fp8Mma => {
                launch_v4_fp4_matvec_mma(
                    self.module,
                    &self.stream,
                    input_fp8,
                    input_scales,
                    w1,
                    w1_scale,
                    &mut self.gate,
                    1,
                    self.spec.moe_intermediate,
                    self.spec.hidden,
                )?;
                launch_v4_fp4_matvec_mma(
                    self.module,
                    &self.stream,
                    input_fp8,
                    input_scales,
                    w3,
                    w3_scale,
                    &mut self.up,
                    1,
                    self.spec.moe_intermediate,
                    self.spec.hidden,
                )?;
            }
            FlashFp4AccumArm::Current => unreachable!(),
        }
        launch_v4_swiglu_route(
            self.module,
            &self.stream,
            &self.gate,
            &self.up,
            &mut self.routed,
            route_weight,
        )?;
        {
            let routed_fp8 = self
                .routed_fp8
                .as_mut()
                .ok_or("Flash raw-FP8 arm lost its routed FP8 buffer")?;
            let routed_scales = self
                .routed_fp8_scales
                .as_mut()
                .ok_or("Flash raw-FP8 arm lost its routed FP8 scales")?;
            launch_v4_activation_quantize_raw(
                self.module,
                &self.stream,
                &self.routed,
                routed_fp8,
                routed_scales,
            )?;
        }
        let routed_fp8 = self
            .routed_fp8
            .as_ref()
            .ok_or("Flash raw-FP8 arm lost its routed FP8 buffer")?;
        let routed_scales = self
            .routed_fp8_scales
            .as_ref()
            .ok_or("Flash raw-FP8 arm lost its routed FP8 scales")?;
        match self.fp4_accum_arm {
            FlashFp4AccumArm::Block32 => launch_v4_fp4_matvec_block32(
                self.module,
                &self.stream,
                routed_fp8,
                routed_scales,
                w2,
                w2_scale,
                &mut self.output_bf16,
                1,
                self.spec.hidden,
                self.spec.moe_intermediate,
            )?,
            FlashFp4AccumArm::TilelangRef => launch_v4_fp4_tilelang_ref(
                self.tilelang_ref
                    .as_ref()
                    .ok_or("tilelang_ref arm lost its validated reference")?,
                &self.stream,
                routed_fp8,
                routed_scales,
                w2,
                w2_scale,
                &mut self.output_bf16,
                1,
                self.spec.hidden,
                self.spec.moe_intermediate,
            )?,
            FlashFp4AccumArm::Fp8Mma => launch_v4_fp4_matvec_mma(
                self.module,
                &self.stream,
                routed_fp8,
                routed_scales,
                w2,
                w2_scale,
                &mut self.output_bf16,
                1,
                self.spec.hidden,
                self.spec.moe_intermediate,
            )?,
            FlashFp4AccumArm::Current => unreachable!(),
        }
        launch_v4_bf16_to_f32(
            self.module,
            &self.stream,
            &self.output_bf16,
            &mut self.output,
        )?;
        self.kernel_end.record(&self.stream)?;
        self.complete.record(&self.stream)?;
        Ok(())
    }

    /// Executes a deduplicated expert across `k = row_indices.len()` prefill
    /// tokens in one batched FP4 GEMM pass (4-row tiling reuses weights in
    /// registers), scattering each output row via D2D to `dest_ptrs[u]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_batched_prequantized_scatter(
        &mut self,
        chunk_fp8: &DeviceBuffer<u8>,
        chunk_scales: &DeviceBuffer<u8>,
        input_ready: &cuda_core::CudaEvent,
        row_indices: &[usize],
        route_weights: &[f32],
        dest_ptrs: &[u64],
    ) -> Result<(u64, f64), Box<dyn Error>> {
        self.execute_batched_prequantized_scatter_inner(
            chunk_fp8,
            chunk_scales,
            input_ready,
            row_indices,
            route_weights,
            dest_ptrs,
            None,
            true,
        )
    }

    /// Zero-copy variant of [`Self::execute_batched_prequantized_scatter`] using
    /// external `weights` (e.g., a resident `VramExpertWeightSlot`). Pass
    /// `measure_weight_h2d = false` on VRAM cache hits to avoid reading stale
    /// `weight_start..weight_end` timestamps.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_batched_prequantized_scatter_with_weights(
        &mut self,
        chunk_fp8: &DeviceBuffer<u8>,
        chunk_scales: &DeviceBuffer<u8>,
        input_ready: &cuda_core::CudaEvent,
        row_indices: &[usize],
        route_weights: &[f32],
        dest_ptrs: &[u64],
        weights: ExpertDeviceWeightsRef<'_>,
        measure_weight_h2d: bool,
    ) -> Result<(u64, f64), Box<dyn Error>> {
        self.execute_batched_prequantized_scatter_inner(
            chunk_fp8,
            chunk_scales,
            input_ready,
            row_indices,
            route_weights,
            dest_ptrs,
            Some(weights),
            measure_weight_h2d,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_batched_prequantized_scatter_inner(
        &mut self,
        chunk_fp8: &DeviceBuffer<u8>,
        chunk_scales: &DeviceBuffer<u8>,
        input_ready: &cuda_core::CudaEvent,
        row_indices: &[usize],
        route_weights: &[f32],
        dest_ptrs: &[u64],
        weights: Option<ExpertDeviceWeightsRef<'_>>,
        measure_weight_h2d: bool,
    ) -> Result<(u64, f64), Box<dyn Error>> {
        let k = row_indices.len();
        let hidden = self.spec.hidden;
        let inter = self.spec.moe_intermediate;
        let act_blocks_in = hidden / v4_state::FP8_BLOCK;
        let act_blocks_inter = inter / v4_state::FP8_BLOCK;
        let [w1_b, w1s_b, w2_b, w2s_b, w3_b, w3s_b] = routed_lane_bytes(self.spec);
        let (w1, w1_scale, w2, w2_scale, w3, w3_scale) = match weights {
            Some(w) => (w.w1, w.w1_scale, w.w2, w.w2_scale, w.w3, w.w3_scale),
            None => (
                &self.w1_device,
                &self.w1_scale_device,
                &self.w2_device,
                &self.w2_scale_device,
                &self.w3_device,
                &self.w3_scale_device,
            ),
        };
        if k == 0
            || route_weights.len() != k
            || dest_ptrs.len() != k
            || self.fp4_accum_arm != FlashFp4AccumArm::Block32
            || w1.len() != w1_b
            || w1_scale.len() != w1s_b
            || w2.len() != w2_b
            || w2_scale.len() != w2s_b
            || w3.len() != w3_b
            || w3_scale.len() != w3s_b
            || route_weights.iter().any(|w| !w.is_finite())
            || row_indices.iter().any(|&row| {
                row.checked_add(1)
                    .and_then(|end| end.checked_mul(hidden))
                    .is_none_or(|end| end > chunk_fp8.len())
                    || row
                        .checked_add(1)
                        .and_then(|end| end.checked_mul(act_blocks_in))
                        .is_none_or(|end| end > chunk_scales.len())
            })
        {
            return Err("batched prequantized expert scatter contract mismatch".into());
        }
        let needs_grow = self.batch.as_ref().is_none_or(|b| b.rows_cap < k);
        if needs_grow {
            let cap = k.next_power_of_two().max(8);
            self.batch = Some(ExpertBatchScratch::new(
                self.stream.context(),
                &self.stream,
                self.spec,
                cap,
            )?);
        }
        let batch = self.batch.as_mut().expect("just ensured");
        self.stream.wait(input_ready)?;
        let cu_stream = self.stream.cu_stream();
        // Gather the `k` selected prefill rows' FP8 activations & scales into contiguous batch buffers.
        for (u, &row) in row_indices.iter().enumerate() {
            unsafe {
                cuda_core::memory::memcpy_dtod_async(
                    batch.input_fp8.cu_deviceptr() + u64::try_from(u * hidden)?,
                    chunk_fp8.cu_deviceptr() + u64::try_from(row * hidden)?,
                    hidden,
                    cu_stream,
                )?;
                cuda_core::memory::memcpy_dtod_async(
                    batch.input_scales.cu_deviceptr() + u64::try_from(u * act_blocks_in)?,
                    chunk_scales.cu_deviceptr() + u64::try_from(row * act_blocks_in)?,
                    act_blocks_in,
                    cu_stream,
                )?;
            }
        }
        batch.route_weights_host.as_mut_slice()[..k].copy_from_slice(route_weights);
        unsafe {
            cuda_core::memory::memcpy_htod_async(
                batch.route_weights_dev.cu_deviceptr(),
                batch.route_weights_host.as_ptr(),
                k * std::mem::size_of::<f32>(),
                cu_stream,
            )?;
        }
        self.kernel_start.record(&self.stream)?;
        let row_tiles = k.div_ceil(4);
        let w13_threads = u32::try_from(row_tiles * inter * 32)?;
        let w2_threads = u32::try_from(row_tiles * hidden * 32)?;
        let swiglu_elems = u32::try_from(k * inter)?;
        let quant_groups = u32::try_from(k * act_blocks_inter)?;
        let out_elems = u32::try_from(k * hidden)?;
        unsafe {
            self.module.matvec_v4_fp4_block32_rows(
                &self.stream,
                LaunchConfig::for_num_elems(w13_threads),
                &batch.input_fp8,
                &batch.input_scales,
                w1,
                w1_scale,
                &mut batch.gate,
                u32::try_from(k)?,
                u32::try_from(hidden)?,
                u32::try_from(inter)?,
            )?;
            self.module.matvec_v4_fp4_block32_rows(
                &self.stream,
                LaunchConfig::for_num_elems(w13_threads),
                &batch.input_fp8,
                &batch.input_scales,
                w3,
                w3_scale,
                &mut batch.up,
                u32::try_from(k)?,
                u32::try_from(hidden)?,
                u32::try_from(inter)?,
            )?;
            self.module.swiglu_route_bf16_batched_n(
                &self.stream,
                LaunchConfig::for_num_elems(swiglu_elems),
                &batch.gate,
                &batch.up,
                &batch.route_weights_dev,
                &mut batch.routed,
                u32::try_from(k)?,
                u32::try_from(inter)?,
            )?;
            self.module.quantize_v4_activation_raw_n(
                &self.stream,
                LaunchConfig::for_num_elems(quant_groups * 32),
                &batch.routed,
                &mut batch.routed_fp8,
                &mut batch.routed_scales,
                quant_groups,
            )?;
            self.module.matvec_v4_fp4_block32_rows(
                &self.stream,
                LaunchConfig::for_num_elems(w2_threads),
                &batch.routed_fp8,
                &batch.routed_scales,
                w2,
                w2_scale,
                &mut batch.output_bf16,
                u32::try_from(k)?,
                u32::try_from(inter)?,
                u32::try_from(hidden)?,
            )?;
            self.module.bf16_to_f32_rows_n(
                &self.stream,
                LaunchConfig::for_num_elems(out_elems),
                &batch.output_bf16,
                &mut batch.output_f32,
                out_elems,
            )?;
            let row_f32_bytes = hidden * std::mem::size_of::<f32>();
            for (u, &dest_ptr) in dest_ptrs.iter().enumerate() {
                cuda_core::memory::memcpy_dtod_async(
                    dest_ptr,
                    batch.output_f32.cu_deviceptr() + u64::try_from(u * row_f32_bytes)?,
                    row_f32_bytes,
                    cu_stream,
                )?;
            }
        }
        self.kernel_end.record(&self.stream)?;
        self.complete.record(&self.stream)?;
        self.complete.synchronize()?;
        let h2d_ms = if measure_weight_h2d {
            self.weight_start.elapsed_ms(&self.weight_end)? as f64
        } else {
            0.0
        };
        self.weight_h2d_ms = h2d_ms;
        let kernel_ns =
            (self.kernel_start.elapsed_ms(&self.kernel_end)? as f64 * 1_000_000.0) as u64;
        Ok((kernel_ns, h2d_ms))
    }

    pub(crate) fn copy_weight_tensors_from(
        &mut self,
        source: &Self,
        stream: &CudaStream,
    ) -> Result<(), Box<dyn Error>> {
        self.w1_device
            .copy_from_device_async(&source.w1_device, stream)?;
        self.w1_scale_device
            .copy_from_device_async(&source.w1_scale_device, stream)?;
        self.w2_device
            .copy_from_device_async(&source.w2_device, stream)?;
        self.w2_scale_device
            .copy_from_device_async(&source.w2_scale_device, stream)?;
        self.w3_device
            .copy_from_device_async(&source.w3_device, stream)?;
        self.w3_scale_device
            .copy_from_device_async(&source.w3_scale_device, stream)?;
        Ok(())
    }

    pub(crate) fn finish_qd4_loan(&self) -> Result<bool, Box<dyn Error>> {
        self.complete.record(&self.stream)?;
        self.complete.synchronize()?;
        Ok(true)
    }
}
