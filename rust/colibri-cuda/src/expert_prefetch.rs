use super::*;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Number of pinned host staging lanes in the speculative prefetch ring
/// (`6 * 12.75 MiB = 76.5 MiB` host RAM, `0 B` VRAM).
pub(crate) const DEFAULT_PREFETCH_RING_SLOTS: usize = 6;

/// Number of dedicated background IO threads serving speculative expert prefetch.
/// Combined with [`IoConcurrencyGate`] (`MAX_CONCURRENT_EXPERT_IO = 6`), total
/// concurrent `pread` calls across prefetch + real miss workers never exceed 6.
pub(crate) const PREFETCH_WORKER_THREADS: usize = 2;

/// Hard ceiling on simultaneous expert `pread` syscalls process-wide.
pub(crate) const MAX_CONCURRENT_EXPERT_IO: usize = 6;

/// Process-local counting semaphore enforcing `active_reads <= max_concurrent`
/// across both background prefetch threads and real routed miss workers.
pub(crate) struct IoConcurrencyGate {
    max_concurrent: usize,
    state: Mutex<(usize, usize)>, // (active, peak)
    available: Condvar,
}

impl IoConcurrencyGate {
    pub(crate) fn new(max_concurrent: usize) -> Self {
        Self {
            max_concurrent: max_concurrent.max(1),
            state: Mutex::new((0, 0)),
            available: Condvar::new(),
        }
    }

    pub(crate) fn acquire(self: &Arc<Self>) -> IoPermitGuard {
        let mut guard = self.state.lock().unwrap();
        while guard.0 >= self.max_concurrent {
            guard = self.available.wait(guard).unwrap();
        }
        guard.0 += 1;
        if guard.0 > guard.1 {
            guard.1 = guard.0;
        }
        IoPermitGuard {
            gate: Arc::clone(self),
        }
    }

    #[cfg(test)]
    pub(crate) fn peak_concurrent(&self) -> usize {
        self.state.lock().unwrap().1
    }
}

pub(crate) struct IoPermitGuard {
    gate: Arc<IoConcurrencyGate>,
}

impl Drop for IoPermitGuard {
    fn drop(&mut self) {
        let mut guard = self.gate.state.lock().unwrap();
        guard.0 = guard.0.saturating_sub(1);
        self.gate.available.notify_one();
    }
}

/// Cumulative telemetry for Module C cross-layer speculative expert prefetch.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ExpertPrefetchStats {
    pub(crate) issued: usize,
    pub(crate) completed: usize,
    pub(crate) hits: usize,
    pub(crate) in_flight_hits: usize,
    pub(crate) wasted: usize,
    pub(crate) bytes_saved: usize,
    pub(crate) canceled: usize,
}

impl ExpertPrefetchStats {
    pub(crate) fn delta_since(self, baseline: Self) -> Self {
        Self {
            issued: self.issued.saturating_sub(baseline.issued),
            completed: self.completed.saturating_sub(baseline.completed),
            hits: self.hits.saturating_sub(baseline.hits),
            in_flight_hits: self.in_flight_hits.saturating_sub(baseline.in_flight_hits),
            wasted: self.wasted.saturating_sub(baseline.wasted),
            bytes_saved: self.bytes_saved.saturating_sub(baseline.bytes_saved),
            canceled: self.canceled.saturating_sub(baseline.canceled),
        }
    }

    pub(crate) fn hit_rate(&self) -> f64 {
        let resolved = self.hits.saturating_add(self.wasted);
        if resolved == 0 {
            0.0
        } else {
            self.hits as f64 / resolved as f64
        }
    }

    pub(crate) fn summary_json(
        self,
        enabled: bool,
        ring_slots: usize,
        cap: usize,
    ) -> serde_json::Value {
        serde_json::json!({
            "enabled": enabled,
            "ring_slots": ring_slots,
            "prefetch_cap": cap,
            "issued": self.issued,
            "completed": self.completed,
            "hits": self.hits,
            "in_flight_hits": self.in_flight_hits,
            "wasted": self.wasted,
            "hit_rate": self.hit_rate(),
            "bytes_saved": self.bytes_saved,
            "canceled": self.canceled,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PrefetchSlotState {
    Empty,
    Reading {
        epoch: u64,
        layer: usize,
        expert_id: u16,
    },
    Ready {
        epoch: u64,
        layer: usize,
        expert_id: u16,
        bytes: usize,
    },
    Leased,
}

struct PrefetchSlot<L> {
    state: PrefetchSlotState,
    payload: Option<L>,
}

struct PrefetchJob<S> {
    epoch: u64,
    layer: usize,
    expert_id: u16,
    source: S,
    cancel: Arc<AtomicBool>,
}

struct PrefetchRingState<L, S> {
    slots: Vec<PrefetchSlot<L>>,
    queue: VecDeque<PrefetchJob<S>>,
    current_epoch: u64,
    min_valid_epoch: u64,
    active_layer: Option<usize>,
    shutdown: bool,
    stats: ExpertPrefetchStats,
}

struct PrefetchShared<L, S> {
    inner: Mutex<PrefetchRingState<L, S>>,
    cv: Condvar,
    io_gate: Arc<IoConcurrencyGate>,
}

/// RAII lease to a prefetched pinned host lane. While alive, the slot stays
/// `Leased` so no background prefetch thread can overwrite the pinned memory
/// during async H2D. Dropping the lease returns the lane to `Empty`.
pub(crate) struct PrefetchedLaneLeaseGeneric<L: Send + 'static, S: Send + 'static> {
    shared: Arc<PrefetchShared<L, S>>,
    slot_idx: usize,
    payload: Option<L>,
}

impl<L: Send + 'static, S: Send + 'static> PrefetchedLaneLeaseGeneric<L, S> {
    pub(crate) fn lane(&self) -> &L {
        self.payload
            .as_ref()
            .expect("prefetched lane lease must hold payload while alive")
    }
}

impl<L: Send + 'static, S: Send + 'static> Drop for PrefetchedLaneLeaseGeneric<L, S> {
    fn drop(&mut self) {
        if let Some(payload) = self.payload.take() {
            let mut state = self.shared.inner.lock().unwrap();
            let slot = &mut state.slots[self.slot_idx];
            debug_assert_eq!(slot.state, PrefetchSlotState::Leased);
            slot.payload = Some(payload);
            slot.state = PrefetchSlotState::Empty;
            self.shared.cv.notify_all();
        }
    }
}

type PrefetchReaderFn<L, S> =
    Arc<dyn Fn(&S, usize, u16, &mut L, &AtomicBool) -> Result<usize, String> + Send + Sync>;

/// Generic host-ring speculative prefetch pool decoupled from CUDA so all
/// concurrency, deduplication, in-flight joining, poison-free error handling,
/// cancellation/drain, and Drop invariants can be unit-tested exhaustively.
pub(crate) struct PrefetchPoolCore<L: Send + 'static, S: Clone + Send + 'static> {
    shared: Arc<PrefetchShared<L, S>>,
    handles: Vec<std::thread::JoinHandle<()>>,
    ring_slots: usize,
}

impl<L: Send + 'static, S: Clone + Send + 'static> PrefetchPoolCore<L, S> {
    pub(crate) fn new(
        payloads: Vec<L>,
        worker_threads: usize,
        max_concurrent_io: usize,
        reader: PrefetchReaderFn<L, S>,
    ) -> Self {
        let ring_slots = payloads.len();
        let slots = payloads
            .into_iter()
            .map(|payload| PrefetchSlot {
                state: PrefetchSlotState::Empty,
                payload: Some(payload),
            })
            .collect();
        let shared = Arc::new(PrefetchShared {
            inner: Mutex::new(PrefetchRingState {
                slots,
                queue: VecDeque::new(),
                current_epoch: 0,
                min_valid_epoch: 0,
                active_layer: None,
                shutdown: false,
                stats: ExpertPrefetchStats::default(),
            }),
            cv: Condvar::new(),
            io_gate: Arc::new(IoConcurrencyGate::new(max_concurrent_io)),
        });
        let mut handles = Vec::with_capacity(worker_threads);
        for _ in 0..worker_threads {
            let worker_shared = Arc::clone(&shared);
            let worker_reader = Arc::clone(&reader);
            handles.push(std::thread::spawn(move || {
                Self::worker_loop(worker_shared, worker_reader);
            }));
        }
        Self {
            shared,
            handles,
            ring_slots,
        }
    }

    fn worker_loop(shared: Arc<PrefetchShared<L, S>>, reader: PrefetchReaderFn<L, S>) {
        loop {
            let (job, slot_idx, mut payload) = {
                let mut state = shared.inner.lock().unwrap();
                loop {
                    if state.shutdown {
                        return;
                    }
                    let Some(job) = state.queue.pop_front() else {
                        state = shared.cv.wait(state).unwrap();
                        continue;
                    };
                    if job.epoch < state.min_valid_epoch || job.cancel.load(Ordering::Acquire) {
                        state.stats.canceled = state.stats.canceled.saturating_add(1);
                        continue;
                    }
                    let already_present = state.slots.iter().any(|slot| match slot.state {
                        PrefetchSlotState::Reading {
                            layer, expert_id, ..
                        }
                        | PrefetchSlotState::Ready {
                            layer, expert_id, ..
                        } => layer == job.layer && expert_id == job.expert_id,
                        PrefetchSlotState::Empty | PrefetchSlotState::Leased => false,
                    });
                    if already_present {
                        continue;
                    }
                    let free_slot = state
                        .slots
                        .iter()
                        .position(|slot| slot.state == PrefetchSlotState::Empty)
                        .or_else(|| {
                            let stale = state.slots.iter().position(|slot| match slot.state {
                                PrefetchSlotState::Ready { epoch, layer, .. } => {
                                    layer != job.layer || epoch < job.epoch
                                }
                                _ => false,
                            });
                            if stale.is_some() {
                                state.stats.wasted = state.stats.wasted.saturating_add(1);
                            }
                            stale
                        });
                    let Some(idx) = free_slot else {
                        // All slots are currently Leased / Reading / Ready for this layer:
                        // requeue and wait for a lease drop or generation advance.
                        state.queue.push_front(job);
                        state = shared.cv.wait(state).unwrap();
                        continue;
                    };
                    let payload = state.slots[idx]
                        .payload
                        .take()
                        .expect("available prefetch slot must hold payload");
                    state.slots[idx].state = PrefetchSlotState::Reading {
                        epoch: job.epoch,
                        layer: job.layer,
                        expert_id: job.expert_id,
                    };
                    break (job, idx, payload);
                }
            };

            let read_res = if job.cancel.load(Ordering::Acquire) {
                Err("CANCELLED".to_owned())
            } else {
                let _permit = shared.io_gate.acquire();
                if job.cancel.load(Ordering::Acquire) {
                    Err("CANCELLED".to_owned())
                } else {
                    (reader)(
                        &job.source,
                        job.layer,
                        job.expert_id,
                        &mut payload,
                        &job.cancel,
                    )
                }
            };

            {
                let mut state = shared.inner.lock().unwrap();
                state.slots[slot_idx].payload = Some(payload);
                if state.shutdown
                    || job.epoch < state.min_valid_epoch
                    || job.cancel.load(Ordering::Acquire)
                {
                    state.slots[slot_idx].state = PrefetchSlotState::Empty;
                    state.stats.canceled = state.stats.canceled.saturating_add(1);
                } else {
                    match read_res {
                        Ok(bytes) => {
                            state.stats.completed = state.stats.completed.saturating_add(1);
                            if state.active_layer == Some(job.layer) {
                                state.slots[slot_idx].state = PrefetchSlotState::Ready {
                                    epoch: job.epoch,
                                    layer: job.layer,
                                    expert_id: job.expert_id,
                                    bytes,
                                };
                            } else {
                                // Execution already moved past `job.layer` while IO ran.
                                state.slots[slot_idx].state = PrefetchSlotState::Empty;
                                state.stats.wasted = state.stats.wasted.saturating_add(1);
                            }
                        }
                        Err(_) => {
                            // Never commit failed/partial bytes to Ready (poison-free).
                            state.slots[slot_idx].state = PrefetchSlotState::Empty;
                        }
                    }
                }
                shared.cv.notify_all();
            }
        }
    }

    pub(crate) fn ring_slots(&self) -> usize {
        self.ring_slots
    }

    pub(crate) fn stats(&self) -> ExpertPrefetchStats {
        self.shared.inner.lock().unwrap().stats
    }

    pub(crate) fn acquire_real_io_permit(&self) -> IoPermitGuard {
        self.shared.io_gate.acquire()
    }

    #[cfg(test)]
    pub(crate) fn peak_concurrent_io(&self) -> usize {
        self.shared.io_gate.peak_concurrent()
    }

    /// Submits a deduplicated list of missing expert IDs for `layer` to the
    /// background prefetch ring. Stale queued tasks and unconsumed `Ready`
    /// slots from prior layers are automatically retired.
    pub(crate) fn submit_layer_prefetch(
        &self,
        layer: usize,
        source: S,
        targets: &[u16],
        cancel: &Arc<AtomicBool>,
    ) {
        if targets.is_empty() || cancel.load(Ordering::Acquire) || self.ring_slots == 0 {
            return;
        }
        let mut state = self.shared.inner.lock().unwrap();
        if state.shutdown {
            return;
        }
        state.current_epoch = state.current_epoch.saturating_add(1);
        let epoch = state.current_epoch;
        state.active_layer = Some(layer);

        let state = &mut *state;
        // Retire any queued jobs belonging to earlier layers.
        state.queue.retain(|job| job.layer == layer);
        // Reclaim any unconsumed Ready slots from earlier layers.
        for slot in &mut state.slots {
            if let PrefetchSlotState::Ready {
                layer: slot_layer, ..
            } = slot.state
                && slot_layer != layer
            {
                slot.state = PrefetchSlotState::Empty;
                state.stats.wasted = state.stats.wasted.saturating_add(1);
            }
        }

        for &expert_id in targets {
            let in_slot = state.slots.iter().any(|slot| match slot.state {
                PrefetchSlotState::Reading {
                    layer: l,
                    expert_id: e,
                    ..
                }
                | PrefetchSlotState::Ready {
                    layer: l,
                    expert_id: e,
                    ..
                } => l == layer && e == expert_id,
                PrefetchSlotState::Empty | PrefetchSlotState::Leased => false,
            });
            let in_queue = state
                .queue
                .iter()
                .any(|job| job.layer == layer && job.expert_id == expert_id);
            if in_slot || in_queue {
                continue;
            }
            state.queue.push_back(PrefetchJob {
                epoch,
                layer,
                expert_id,
                source: source.clone(),
                cancel: Arc::clone(cancel),
            });
            state.stats.issued = state.stats.issued.saturating_add(1);
        }
        self.shared.cv.notify_all();
    }

    /// Called when `layer`'s real VRAM-miss expert IDs are known, immediately
    /// before real miss workers launch:
    /// - clears any unstarted queued prefetch jobs so real workers read at full
    ///   6-way NVMe bandwidth instead of waiting behind 2 prefetch threads;
    /// - reclaims any mispredicted `Ready` slots so ring space is freed early;
    /// - keeps matching `Ready` and in-flight `Reading` slots intact for
    ///   [`Self::take_ready_or_wait`].
    pub(crate) fn prepare_consume_for_layer(&self, layer: usize, needed_misses: &[u16]) {
        let mut guard = self.shared.inner.lock().unwrap();
        let state = &mut *guard;
        state.queue.clear();
        for slot in &mut state.slots {
            if let PrefetchSlotState::Ready {
                layer: slot_layer,
                expert_id,
                ..
            } = slot.state
                && (slot_layer != layer || !needed_misses.contains(&expert_id))
            {
                slot.state = PrefetchSlotState::Empty;
                state.stats.wasted = state.stats.wasted.saturating_add(1);
            }
        }
        self.shared.cv.notify_all();
    }

    /// Attempts to claim a prefetched lane for `(layer, expert_id)`:
    /// - if `Ready`: zero-`pread` hit, returns leased pinned lane;
    /// - if `Reading` and `wait_if_in_flight`: waits on condvar for the ongoing
    ///   read to finish and adopts it without issuing a duplicate `pread`;
    /// - otherwise (not prefetched, canceled, or read failed): returns `None`
    ///   so caller falls back cleanly to normal `pread`.
    pub(crate) fn take_ready_or_wait(
        &self,
        layer: usize,
        expert_id: u16,
        wait_if_in_flight: bool,
    ) -> Option<PrefetchedLaneLeaseGeneric<L, S>> {
        let mut state = self.shared.inner.lock().unwrap();
        let mut waited = false;
        loop {
            if let Some(slot_idx) = state.slots.iter().position(|slot| {
                matches!(
                    slot.state,
                    PrefetchSlotState::Ready {
                        layer: l,
                        expert_id: e,
                        ..
                    } if l == layer && e == expert_id
                )
            }) {
                let bytes = match state.slots[slot_idx].state {
                    PrefetchSlotState::Ready { bytes, .. } => bytes,
                    _ => 0,
                };
                let payload = state.slots[slot_idx]
                    .payload
                    .take()
                    .expect("ready prefetch slot must hold payload");
                state.slots[slot_idx].state = PrefetchSlotState::Leased;
                state.stats.hits = state.stats.hits.saturating_add(1);
                state.stats.bytes_saved = state.stats.bytes_saved.saturating_add(bytes);
                if waited {
                    state.stats.in_flight_hits = state.stats.in_flight_hits.saturating_add(1);
                }
                return Some(PrefetchedLaneLeaseGeneric {
                    shared: Arc::clone(&self.shared),
                    slot_idx,
                    payload: Some(payload),
                });
            }
            let in_flight = wait_if_in_flight
                && state.slots.iter().any(|slot| {
                    matches!(
                        slot.state,
                        PrefetchSlotState::Reading {
                            layer: l,
                            expert_id: e,
                            ..
                        } if l == layer && e == expert_id
                    )
                });
            if in_flight {
                waited = true;
                state = self.shared.cv.wait(state).unwrap();
                continue;
            }
            return None;
        }
    }

    /// Cancels all queued prefetch tasks, invalidates any in-flight generation,
    /// clears `Ready` slots, and waits until all active `Reading` background IO
    /// completes so no shard handles or IO linger past request boundaries.
    pub(crate) fn cancel_and_drain(&self) {
        let mut state = self.shared.inner.lock().unwrap();
        state.current_epoch = state.current_epoch.saturating_add(1);
        state.min_valid_epoch = state.current_epoch;
        state.active_layer = None;
        let dropped = state.queue.len();
        state.queue.clear();
        state.stats.canceled = state.stats.canceled.saturating_add(dropped);
        for slot in &mut state.slots {
            if matches!(slot.state, PrefetchSlotState::Ready { .. }) {
                slot.state = PrefetchSlotState::Empty;
            }
        }
        self.shared.cv.notify_all();
        while state
            .slots
            .iter()
            .any(|slot| matches!(slot.state, PrefetchSlotState::Reading { .. }))
        {
            state = self.shared.cv.wait(state).unwrap();
        }
    }
}

impl<L: Send + 'static, S: Clone + Send + 'static> Drop for PrefetchPoolCore<L, S> {
    fn drop(&mut self) {
        {
            let mut state = self.shared.inner.lock().unwrap();
            state.shutdown = true;
            state.current_epoch = state.current_epoch.saturating_add(1);
            state.min_valid_epoch = state.current_epoch;
            state.active_layer = None;
            state.queue.clear();
            self.shared.cv.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

pub(crate) type PrefetchedLaneLease =
    PrefetchedLaneLeaseGeneric<RoutedReadLane, Arc<safetensors::ShardFile>>;

/// Production host-pinned cross-layer expert prefetch pool (`6` pinned slots =
/// `76.5 MiB` host RAM, `0 B` VRAM, `2` dedicated IO threads, process-wide `<= 6`
/// concurrent `pread` ceiling).
pub(crate) struct ExpertPrefetchPool {
    core: PrefetchPoolCore<RoutedReadLane, Arc<safetensors::ShardFile>>,
    prefetch_cap: usize,
}

impl ExpertPrefetchPool {
    pub(crate) fn new(
        context: &Arc<CudaContext>,
        spec: &'static v4_spec::V4Spec,
        ring_slots: usize,
        prefetch_cap: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let mut payloads = Vec::with_capacity(ring_slots);
        for _ in 0..ring_slots {
            payloads.push(RoutedReadLane::new(context, spec)?);
        }
        let reader: PrefetchReaderFn<RoutedReadLane, Arc<safetensors::ShardFile>> = Arc::new(
            |shard, layer, expert_id, lane, cancel| -> Result<usize, String> {
                if cancel.load(Ordering::Acquire) {
                    return Err("CANCELLED".to_owned());
                }
                lane.read_into(shard.as_ref(), layer, expert_id)
                    .map_err(|error| error.to_string())?;
                Ok(lane.h2d_bytes())
            },
        );
        Ok(Self {
            core: PrefetchPoolCore::new(
                payloads,
                PREFETCH_WORKER_THREADS,
                MAX_CONCURRENT_EXPERT_IO,
                reader,
            ),
            prefetch_cap,
        })
    }

    pub(crate) fn ring_slots(&self) -> usize {
        self.core.ring_slots()
    }

    pub(crate) fn prefetch_cap(&self) -> usize {
        self.prefetch_cap
    }

    pub(crate) fn stats(&self) -> ExpertPrefetchStats {
        self.core.stats()
    }

    pub(crate) fn acquire_real_io_permit(&self) -> IoPermitGuard {
        self.core.acquire_real_io_permit()
    }

    pub(crate) fn submit_layer_prefetch(
        &self,
        layer: usize,
        shard: Arc<safetensors::ShardFile>,
        targets: &[u16],
        cancel: &Arc<AtomicBool>,
    ) {
        self.core
            .submit_layer_prefetch(layer, shard, targets, cancel);
    }

    pub(crate) fn prepare_consume_for_layer(&self, layer: usize, needed_misses: &[u16]) {
        self.core.prepare_consume_for_layer(layer, needed_misses);
    }

    pub(crate) fn take_ready_or_wait(
        &self,
        layer: usize,
        expert_id: u16,
        wait_if_in_flight: bool,
    ) -> Option<PrefetchedLaneLease> {
        self.core
            .take_ready_or_wait(layer, expert_id, wait_if_in_flight)
    }

    pub(crate) fn cancel_and_drain(&self) {
        self.core.cancel_and_drain();
    }
}

/// Filters candidate expert IDs for `target_layer` against the read-only VRAM L1
/// residency table (zero LRU/TinyLFU side effects), deduplicates, and caps to
/// the layer-appropriate prefetch limit (`L0..2`: up to 6, `L3..10`: `min(cap, 2)`,
/// `L11..42`: `min(cap, 6)`).
pub(crate) fn plan_prefetch_targets(
    target_layer: usize,
    candidates: &[u16],
    vram_cache: Option<&VramRoutedExpertCache>,
    prefetch_cap: usize,
) -> Vec<u16> {
    let limit = prefetch_target_limit_for_layer(target_layer, prefetch_cap);
    if limit == 0 || candidates.is_empty() {
        return Vec::new();
    }
    let mut selected = Vec::with_capacity(limit.min(candidates.len()));
    for &eid in candidates {
        if selected.len() >= limit {
            break;
        }
        if selected.contains(&eid) {
            continue;
        }
        if vram_cache.is_some_and(|cache| cache.is_resident(target_layer, eid)) {
            continue;
        }
        selected.push(eid);
    }
    selected
}

/// Converts raw `tid2eid` `i64` hash-router IDs (`L0..2`, 100% deterministic)
/// into validated `u16` expert IDs for [`plan_prefetch_targets`].
pub(crate) fn hash_ids_to_u16_candidates(spec: &v4_spec::V4Spec, hash_ids: &[i64]) -> Vec<u16> {
    let mut out = Vec::with_capacity(hash_ids.len());
    for &raw in hash_ids {
        if let Ok(eid) = u16::try_from(raw)
            && usize::from(eid) < spec.routed_experts
        {
            out.push(eid);
        }
    }
    out
}

/// Lightweight GPU lookahead predictor (Predictor B: `after_attention_L` ->
/// `resident[L+1]` Top-6 routed experts).
///
/// Uses only ~17 KiB of isolated device scratch + 12 B pinned host staging on
/// its own CUDA stream: never mutates `AttentionDeviceScratch`, `FfnDeviceScratch`,
/// real routing decisions, or `VramRoutedExpertCache`.
pub(crate) struct CrossLayerRouterPredictor {
    spec: &'static v4_spec::V4Spec,
    stream: Arc<CudaStream>,
    ffn_out: DeviceBuffer<f32>,
    scores: DeviceBuffer<f32>,
    top6_dev: DeviceBuffer<u16>,
    top6_host: PinnedHostBuffer<u16>,
}

impl CrossLayerRouterPredictor {
    pub(crate) fn new(
        context: &Arc<CudaContext>,
        spec: &'static v4_spec::V4Spec,
    ) -> Result<Self, Box<dyn Error>> {
        let stream = context.new_stream()?;
        let ffn_out = DeviceBuffer::<f32>::zeroed(&stream, spec.hidden)?;
        let scores = DeviceBuffer::<f32>::zeroed(&stream, spec.routed_experts)?;
        let top6_dev = DeviceBuffer::<u16>::zeroed(&stream, spec.experts_per_token)?;
        let top6_host = PinnedHostBuffer::<u16>::zeroed(context, spec.experts_per_token)?;
        stream.synchronize()?;
        Ok(Self {
            spec,
            stream,
            ffn_out,
            scores,
            top6_dev,
            top6_host,
        })
    }

    /// Predicts Top-6 routed expert IDs for `next_weights` from the already-ready
    /// `after_attention_dev` (`[4, 4096]` BF16) using 3 fused micro-kernels
    /// (skipping 20-step Sinkhorn, ~0.05 ms/layer).
    pub(crate) fn predict_top6(
        &mut self,
        module: &kernels::LoadedModule,
        after_attention_dev: &DeviceBuffer<u16>,
        next_weights: &LayerDeviceWeights,
        score_arm: FlashRouterScoreArm,
    ) -> Result<[u16; 6], Box<dyn Error>> {
        if self.spec != &v4_spec::FLASH_0731
            || self.spec.hidden != 4_096
            || self.spec.experts_per_token != 6
            || next_weights.hash_router
            || after_attention_dev.len() != v4_state::HC * self.spec.hidden
        {
            return Err("cross-layer router predictor contract mismatch".into());
        }
        let experts_u32 = u32::try_from(self.spec.routed_experts)?;
        let score_grid = u32::try_from(self.spec.routed_experts.div_ceil(8))?;
        // SAFETY: `after_attention_dev` is read-only and already materialized before
        // invocation; all outputs are isolated inside `self` and synchronized below.
        unsafe {
            module.predict_v4_mhc_pre_collapse_rmsnorm_4096(
                &self.stream,
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                },
                after_attention_dev,
                &next_weights.hc_ffn_fn,
                &next_weights.hc_ffn_scale,
                &next_weights.hc_ffn_base,
                &next_weights.ffn_norm,
                &mut self.ffn_out,
            )?;
            module.predict_v4_router_scores_bf16_4096(
                &self.stream,
                LaunchConfig {
                    grid_dim: (score_grid, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                &self.ffn_out,
                &next_weights.gate,
                &next_weights.router_bias,
                &mut self.scores,
                experts_u32,
                score_arm.kernel_flag(),
            )?;
            module.predict_v4_select_top6_u16(
                &self.stream,
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                },
                &self.scores,
                &mut self.top6_dev,
                experts_u32,
            )?;
            self.top6_dev
                .copy_to_pinned_host_async(&self.stream, &mut self.top6_host)?;
        }
        self.stream.synchronize()?;
        let slice = self.top6_host.as_slice();
        Ok([slice[0], slice[1], slice[2], slice[3], slice[4], slice[5]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    #[test]
    fn module_c_env_flags_and_layer_cap_policy() {
        assert!(parse_v4_cross_layer_prefetch(None));
        assert!(parse_v4_cross_layer_prefetch(Some(std::ffi::OsStr::new(
            "1"
        ))));
        assert!(parse_v4_cross_layer_prefetch(Some(std::ffi::OsStr::new(
            "true"
        ))));
        assert!(parse_v4_cross_layer_prefetch(Some(std::ffi::OsStr::new(
            "ON"
        ))));
        assert!(!parse_v4_cross_layer_prefetch(Some(std::ffi::OsStr::new(
            "0"
        ))));
        assert!(!parse_v4_cross_layer_prefetch(Some(std::ffi::OsStr::new(
            "false"
        ))));
        assert!(!parse_v4_cross_layer_prefetch(Some(std::ffi::OsStr::new(
            "OFF"
        ))));

        assert_eq!(parse_v4_prefetch_cap(None), DEFAULT_V4_PREFETCH_CAP);
        assert_eq!(parse_v4_prefetch_cap(Some(std::ffi::OsStr::new("2"))), 2);
        assert_eq!(parse_v4_prefetch_cap(Some(std::ffi::OsStr::new("99"))), 6);
        assert_eq!(parse_v4_prefetch_cap(Some(std::ffi::OsStr::new("0"))), 0);

        // L0..2 hash layers always allow all 6 exact experts.
        for l in 0..=2 {
            assert_eq!(prefetch_target_limit_for_layer(l, 3), 6);
            assert_eq!(prefetch_target_limit_for_layer(l, 1), 6);
        }
        // L3..10 shallow learned layers tighten to min(cap, 2).
        for l in 3..=10 {
            assert_eq!(prefetch_target_limit_for_layer(l, 3), 2);
            assert_eq!(prefetch_target_limit_for_layer(l, 6), 2);
            assert_eq!(prefetch_target_limit_for_layer(l, 1), 1);
            assert_eq!(prefetch_target_limit_for_layer(l, 0), 0);
        }
        // L11..42 deeper learned layers use min(cap, 6).
        for l in 11..=42 {
            assert_eq!(prefetch_target_limit_for_layer(l, 3), 3);
            assert_eq!(prefetch_target_limit_for_layer(l, 4), 4);
            assert_eq!(prefetch_target_limit_for_layer(l, 9), 6);
        }
    }

    #[test]
    fn module_c_prefetch_pool_hit_inflight_merge_miss_error_poison_free_and_cancel() {
        let reads = Arc::new(AtomicUsize::new(0));
        let gate_pair = Arc::new((Mutex::new(false), Condvar::new()));
        let entered_inflight = Arc::new((Mutex::new(false), Condvar::new()));

        let reads_c = Arc::clone(&reads);
        let gate_c = Arc::clone(&gate_pair);
        let entered_c = Arc::clone(&entered_inflight);

        // Payload is just a Vec<u8> representing one expert's bytes.
        let reader: PrefetchReaderFn<Vec<u8>, ()> =
            Arc::new(move |_src, layer, eid, buf, cancel| {
                reads_c.fetch_add(1, Ordering::SeqCst);
                if eid == 99 {
                    // Simulate IO failure: write garbage first to prove poison-free rejection.
                    buf.fill(0xEE);
                    return Err("simulated EIO".to_owned());
                }
                if eid == 7 {
                    // Signal test thread that in-flight read has started, then wait until released.
                    {
                        let (m, cv) = &*entered_c;
                        *m.lock().unwrap() = true;
                        cv.notify_all();
                    }
                    let (m, cv) = &*gate_c;
                    let mut open = m.lock().unwrap();
                    while !*open && !cancel.load(Ordering::Acquire) {
                        let (g, _) = cv.wait_timeout(open, Duration::from_millis(5)).unwrap();
                        open = g;
                    }
                    if cancel.load(Ordering::Acquire) {
                        return Err("CANCELLED".to_owned());
                    }
                }
                buf.fill((layer as u8).wrapping_add(eid as u8));
                Ok(13_369_344)
            });

        let pool = PrefetchPoolCore::new(
            vec![vec![0_u8; 64]; 6],
            PREFETCH_WORKER_THREADS,
            MAX_CONCURRENT_EXPERT_IO,
            reader,
        );
        let cancel = Arc::new(AtomicBool::new(false));

        // 1. Submit 3 experts for L5: eid 10 (fast hit), eid 99 (IO error), eid 7 (slow in-flight).
        pool.submit_layer_prefetch(5, (), &[10, 99, 7], &cancel);

        // Wait until eid 7 has entered the reader (so eid 10 and 99 have been picked up/finished).
        {
            let (m, cv) = &*entered_inflight;
            let mut entered = m.lock().unwrap();
            while !*entered {
                entered = cv.wait(entered).unwrap();
            }
        }
        // Give the other worker thread a moment to finish eid 10 and fail eid 99.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while pool.stats().completed < 1 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }

        // 2. Ready hit on (5, 10): zero extra read, exact payload.
        let lease10 = pool
            .take_ready_or_wait(5, 10, true)
            .expect("eid 10 must be Ready");
        assert!(lease10.lane().iter().all(|&b| b == 15));
        drop(lease10);

        // 3. Failed IO on (5, 99): MUST NOT poison slot, returns None for clean fallback!
        assert!(pool.take_ready_or_wait(5, 99, true).is_none());

        // 4. Unprefetched miss (5, 42): returns None immediately.
        assert!(pool.take_ready_or_wait(5, 42, true).is_none());

        // 5. In-flight join on (5, 7): consumer waits while reader finishes, zero duplicate read.
        let gate_release = Arc::clone(&gate_pair);
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            let (m, cv) = &*gate_release;
            *m.lock().unwrap() = true;
            cv.notify_all();
        });
        let lease7 = pool
            .take_ready_or_wait(5, 7, true)
            .expect("eid 7 must join in-flight read and succeed");
        releaser.join().unwrap();
        assert!(lease7.lane().iter().all(|&b| b == 12));
        drop(lease7);

        let st = pool.stats();
        assert_eq!(st.issued, 3);
        assert_eq!(st.completed, 2);
        assert_eq!(st.hits, 2);
        assert_eq!(st.in_flight_hits, 1);
        assert_eq!(st.bytes_saved, 2 * 13_369_344);
        assert_eq!(reads.load(Ordering::SeqCst), 3);

        // 6. Cancel & drain while an in-flight read is blocked.
        *gate_pair.0.lock().unwrap() = false;
        *entered_inflight.0.lock().unwrap() = false;
        let cancel2 = Arc::new(AtomicBool::new(false));
        pool.submit_layer_prefetch(6, (), &[7, 11, 12, 13], &cancel2);
        {
            let (m, cv) = &*entered_inflight;
            let mut entered = m.lock().unwrap();
            while !*entered {
                entered = cv.wait(entered).unwrap();
            }
        }
        cancel2.store(true, Ordering::Release);
        pool.cancel_and_drain();
        assert!(pool.take_ready_or_wait(6, 7, false).is_none());
        assert!(pool.stats().canceled >= 1);
        assert!(pool.peak_concurrent_io() <= MAX_CONCURRENT_EXPERT_IO);
        drop(pool);
    }

    #[test]
    fn module_c_plan_prefetch_targets_l0_l2_deterministic_and_zero_vram_pollution() {
        let context = CudaContext::new(0).expect("CUDA context");
        let stream = context.default_stream();
        let spec = &v4_spec::FLASH_0731;
        let mut vram_cache = VramRoutedExpertCache::new(&context, spec, 4, 0, 0, Some(4));
        // Admit (0, 5) and (12, 33) into VRAM L1.
        for &(layer, eid) in &[(0_usize, 5_u16), (12, 33)] {
            match vram_cache.prepare_access(layer, eid, VramAccessMode::Decode, &stream) {
                VramPreparedAccess::AdmitFill(lease) => {
                    vram_cache.commit_fill(lease, &stream).unwrap();
                }
                _ => panic!("expected AdmitFill"),
            }
        }
        let stats_before = vram_cache.stats();

        // L0 hash layer: 6 deterministic experts, 1 in VRAM -> 5 missing returned (no cap at 3!).
        let l0_cands = hash_ids_to_u16_candidates(spec, &[1, 5, 9, 12, 20, 30]);
        let l0_plan = plan_prefetch_targets(0, &l0_cands, Some(&vram_cache), 3);
        assert_eq!(l0_plan, vec![1, 9, 12, 20, 30]);

        // L5 shallow learned layer: cap 3 tightened to 2.
        let l5_plan = plan_prefetch_targets(5, &[10, 11, 12, 13, 14, 15], Some(&vram_cache), 3);
        assert_eq!(l5_plan, vec![10, 11]);

        // L12 deep learned layer: filters VRAM hit 33, takes next 3 misses.
        let l12_plan = plan_prefetch_targets(12, &[33, 40, 41, 41, 42, 43], Some(&vram_cache), 3);
        assert_eq!(l12_plan, vec![40, 41, 42]);

        // Planning MUST NOT mutate VRAM L1 cache stats or residency!
        assert_eq!(vram_cache.stats(), stats_before);
        assert_eq!(vram_cache.resident_slots(), 2);
    }
}
