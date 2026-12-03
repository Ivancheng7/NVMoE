use super::*;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Number of pinned host staging lanes in the deterministic `L0..2` prefetch ring
/// (`6 * 12.75 MiB = 76.5 MiB` host RAM, `0 B` VRAM).
pub(crate) const DEFAULT_PREFETCH_RING_SLOTS: usize = 6;

/// Dedicated background IO threads serving deterministic `L0..2` expert prefetch.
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
        guard.1 = guard.1.max(guard.0);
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

/// Cumulative telemetry for deterministic `L0..2` cross-layer expert prefetch.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ExpertPrefetchStats {
    pub(crate) issued: usize,
    pub(crate) completed: usize,
    pub(crate) hits: usize,
    pub(crate) in_flight_hits: usize,
    pub(crate) wasted: usize,
    pub(crate) bytes_saved: usize,
    pub(crate) physical_read_bytes: u64,
    pub(crate) canceled: usize,
    pub(crate) errors: usize,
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
            physical_read_bytes: self
                .physical_read_bytes
                .saturating_sub(baseline.physical_read_bytes),
            canceled: self.canceled.saturating_sub(baseline.canceled),
            errors: self.errors.saturating_sub(baseline.errors),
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
            "mode": if enabled { "hash_only" } else { "off" },
            "ring_slots": ring_slots,
            "prefetch_cap": cap,
            "issued": self.issued,
            "completed": self.completed,
            "hits": self.hits,
            "in_flight_hits": self.in_flight_hits,
            "wasted": self.wasted,
            "hit_rate": self.hit_rate(),
            "bytes_saved": self.bytes_saved,
            "physical_read_bytes": self.physical_read_bytes,
            "canceled": self.canceled,
            "errors": self.errors,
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

impl PrefetchSlotState {
    fn matches_target(self, target_layer: usize, target_expert: u16) -> bool {
        matches!(
            self,
            Self::Reading {
                layer,
                expert_id,
                ..
            } | Self::Ready {
                layer,
                expert_id,
                ..
            } if layer == target_layer && expert_id == target_expert
        )
    }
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
/// `Leased` so background prefetch threads cannot overwrite pinned memory
/// during async H2D. Dropping the lease returns the lane to `Empty`.
pub(crate) struct PrefetchedLaneLease<
    L: Send + 'static = RoutedReadLane,
    S: Send + 'static = Arc<safetensors::ShardFile>,
> {
    shared: Arc<PrefetchShared<L, S>>,
    slot_idx: usize,
    payload: Option<L>,
}

impl<L: Send + 'static, S: Send + 'static> PrefetchedLaneLease<L, S> {
    pub(crate) fn lane(&self) -> &L {
        self.payload
            .as_ref()
            .expect("prefetched lane lease must hold payload while alive")
    }
}

impl<L: Send + 'static, S: Send + 'static> Drop for PrefetchedLaneLease<L, S> {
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

/// Host-pinned deterministic `L0..2` cross-layer expert prefetch pool (`6` pinned
/// slots = `76.5 MiB` host RAM, `0 B` VRAM, `2` IO threads, process-wide `<= 6`
/// concurrent `pread` ceiling). Type parameters default to the concrete production
/// lane/shard types and allow mock-reader unit tests without CUDA allocations.
pub(crate) struct ExpertPrefetchPool<
    L: Send + 'static = RoutedReadLane,
    S: Clone + Send + 'static = Arc<safetensors::ShardFile>,
> {
    shared: Arc<PrefetchShared<L, S>>,
    handles: Vec<std::thread::JoinHandle<()>>,
    ring_slots: usize,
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
        Ok(Self::new_with_reader(
            payloads,
            PREFETCH_WORKER_THREADS,
            MAX_CONCURRENT_EXPERT_IO,
            prefetch_cap,
            reader,
        ))
    }
}

impl<L: Send + 'static, S: Clone + Send + 'static> ExpertPrefetchPool<L, S> {
    fn new_with_reader(
        payloads: Vec<L>,
        worker_threads: usize,
        max_concurrent_io: usize,
        prefetch_cap: usize,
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
        let handles = (0..worker_threads)
            .map(|_| {
                let worker_shared = Arc::clone(&shared);
                let worker_reader = Arc::clone(&reader);
                std::thread::spawn(move || Self::worker_loop(worker_shared, worker_reader))
            })
            .collect();
        Self {
            shared,
            handles,
            ring_slots,
            prefetch_cap,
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
                    if state
                        .slots
                        .iter()
                        .any(|slot| slot.state.matches_target(job.layer, job.expert_id))
                    {
                        continue;
                    }
                    let free_slot = state
                        .slots
                        .iter()
                        .position(|slot| slot.state == PrefetchSlotState::Empty)
                        .or_else(|| {
                            let stale = state.slots.iter().position(|slot| {
                                matches!(
                                    slot.state,
                                    PrefetchSlotState::Ready { epoch, layer, .. }
                                        if layer != job.layer || epoch < job.epoch
                                )
                            });
                            if stale.is_some() {
                                state.stats.wasted = state.stats.wasted.saturating_add(1);
                            }
                            stale
                        });
                    let Some(idx) = free_slot else {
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
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        (reader)(
                            &job.source,
                            job.layer,
                            job.expert_id,
                            &mut payload,
                            &job.cancel,
                        )
                    }))
                    .unwrap_or_else(|panic_payload| {
                        let msg = panic_payload
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| panic_payload.downcast_ref::<String>().map(String::as_str))
                            .unwrap_or("unknown panic payload");
                        eprintln!(
                            "error: expert prefetch worker panicked on layer {} expert {}: {msg}",
                            job.layer, job.expert_id
                        );
                        Err(format!("PANIC: {msg}"))
                    })
                }
            };

            {
                let mut state = shared.inner.lock().unwrap();
                state.slots[slot_idx].payload = Some(payload);
                let invalidated = state.shutdown
                    || job.epoch < state.min_valid_epoch
                    || job.cancel.load(Ordering::Acquire);
                match read_res {
                    Ok(bytes) => {
                        // Honest physical I/O accounting: every completed disk read
                        // counts toward `physical_read_bytes` even if later wasted/drained.
                        state.stats.completed = state.stats.completed.saturating_add(1);
                        state.stats.physical_read_bytes = state
                            .stats
                            .physical_read_bytes
                            .saturating_add(u64::try_from(bytes).unwrap_or(u64::MAX));
                        if invalidated {
                            state.slots[slot_idx].state = PrefetchSlotState::Empty;
                            state.stats.canceled = state.stats.canceled.saturating_add(1);
                            state.stats.wasted = state.stats.wasted.saturating_add(1);
                        } else if state.active_layer == Some(job.layer) {
                            state.slots[slot_idx].state = PrefetchSlotState::Ready {
                                epoch: job.epoch,
                                layer: job.layer,
                                expert_id: job.expert_id,
                                bytes,
                            };
                        } else {
                            state.slots[slot_idx].state = PrefetchSlotState::Empty;
                            state.stats.wasted = state.stats.wasted.saturating_add(1);
                        }
                    }
                    Err(err_msg) => {
                        // Never commit failed/partial/panicked bytes to Ready (poison-free).
                        state.slots[slot_idx].state = PrefetchSlotState::Empty;
                        if invalidated || err_msg == "CANCELLED" {
                            state.stats.canceled = state.stats.canceled.saturating_add(1);
                        } else {
                            state.stats.errors = state.stats.errors.saturating_add(1);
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

    pub(crate) fn prefetch_cap(&self) -> usize {
        self.prefetch_cap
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

    /// Submits deduplicated missing expert IDs for `layer` (`L0..2`) to the
    /// background prefetch ring, retiring stale jobs/slots from earlier layers.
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
        let mut guard = self.shared.inner.lock().unwrap();
        if guard.shutdown {
            return;
        }
        let state = &mut *guard;
        state.current_epoch = state.current_epoch.saturating_add(1);
        let epoch = state.current_epoch;
        state.active_layer = Some(layer);

        let before_queue = state.queue.len();
        state.queue.retain(|job| job.layer == layer);
        state.stats.canceled = state
            .stats
            .canceled
            .saturating_add(before_queue.saturating_sub(state.queue.len()));
        for slot in &mut state.slots {
            if matches!(slot.state, PrefetchSlotState::Ready { layer: l, .. } if l != layer) {
                slot.state = PrefetchSlotState::Empty;
                state.stats.wasted = state.stats.wasted.saturating_add(1);
            }
        }

        for &expert_id in targets {
            let in_slot = state
                .slots
                .iter()
                .any(|slot| slot.state.matches_target(layer, expert_id));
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

    /// Clears unstarted queued prefetch jobs and reclaims unmatched `Ready` slots
    /// before `layer`'s real miss workers launch, keeping matching `Ready`/`Reading`
    /// slots intact for [`Self::take_ready_or_wait`].
    pub(crate) fn prepare_consume_for_layer(&self, layer: usize, needed_misses: &[u16]) {
        let mut guard = self.shared.inner.lock().unwrap();
        let state = &mut *guard;
        state.stats.canceled = state.stats.canceled.saturating_add(state.queue.len());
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

    /// Claims a `Ready` prefetched lane (zero `pread`), or joins an in-flight
    /// `Reading` lane when `wait_if_in_flight` is true. Returns `None` on miss/error.
    pub(crate) fn take_ready_or_wait(
        &self,
        layer: usize,
        expert_id: u16,
        wait_if_in_flight: bool,
    ) -> Option<PrefetchedLaneLease<L, S>> {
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
                return Some(PrefetchedLaneLease {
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

    /// Cancels queued tasks, invalidates in-flight jobs, reclaims `Ready` slots,
    /// and waits for all active `Reading` background IO to finish.
    pub(crate) fn cancel_and_drain(&self) {
        let mut state = self.shared.inner.lock().unwrap();
        state.current_epoch = state.current_epoch.saturating_add(1);
        state.min_valid_epoch = state.current_epoch;
        state.active_layer = None;
        state.stats.canceled = state.stats.canceled.saturating_add(state.queue.len());
        state.queue.clear();
        let mut drained_ready = 0_usize;
        for slot in &mut state.slots {
            if matches!(slot.state, PrefetchSlotState::Ready { .. }) {
                slot.state = PrefetchSlotState::Empty;
                drained_ready += 1;
            }
        }
        state.stats.wasted = state.stats.wasted.saturating_add(drained_ready);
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

impl<L: Send + 'static, S: Clone + Send + 'static> Drop for ExpertPrefetchPool<L, S> {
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

/// Filters deterministic `L0..2` candidate expert IDs against the read-only VRAM L1
/// residency table (zero LRU/TinyLFU side effects), deduplicates, and caps to
/// `prefetch_target_limit_for_layer(target_layer, prefetch_cap)`.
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
        if selected.contains(&eid)
            || vram_cache.is_some_and(|cache| cache.is_resident(target_layer, eid))
        {
            continue;
        }
        selected.push(eid);
    }
    selected
}

/// Converts raw `tid2eid` `i64` hash-router IDs (`L0..2`, 100% deterministic)
/// into validated `u16` expert IDs for [`plan_prefetch_targets`].
pub(crate) fn hash_ids_to_u16_candidates(spec: &v4_spec::V4Spec, hash_ids: &[i64]) -> Vec<u16> {
    hash_ids
        .iter()
        .filter_map(|&raw| u16::try_from(raw).ok())
        .filter(|&eid| usize::from(eid) < spec.routed_experts)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    #[test]
    fn module_c_env_flags_and_layer_cap_policy() {
        use std::ffi::OsStr;

        assert!(parse_v4_cross_layer_prefetch(None));
        assert!(parse_v4_cross_layer_prefetch(Some(OsStr::new("1"))));
        assert!(parse_v4_cross_layer_prefetch(Some(OsStr::new("true"))));
        assert!(parse_v4_cross_layer_prefetch(Some(OsStr::new("ON"))));
        assert!(parse_v4_cross_layer_prefetch(Some(OsStr::new("hash_only"))));
        assert!(parse_v4_cross_layer_prefetch(Some(OsStr::new("HASH"))));
        assert!(!parse_v4_cross_layer_prefetch(Some(OsStr::new("0"))));
        assert!(!parse_v4_cross_layer_prefetch(Some(OsStr::new("false"))));
        assert!(!parse_v4_cross_layer_prefetch(Some(OsStr::new("OFF"))));

        assert_eq!(parse_v4_prefetch_cap(None), DEFAULT_V4_PREFETCH_CAP);
        assert_eq!(DEFAULT_V4_PREFETCH_CAP, 6);
        assert_eq!(parse_v4_prefetch_cap(Some(OsStr::new("2"))), 2);
        assert_eq!(parse_v4_prefetch_cap(Some(OsStr::new("99"))), 6);
        assert_eq!(parse_v4_prefetch_cap(Some(OsStr::new("0"))), 0);

        // `cap == 0` disables prefetch across ALL layers including L0..2.
        for l in 0..43 {
            assert_eq!(prefetch_target_limit_for_layer(l, 0), 0);
        }
        // L0..2 hash layers apply `cap.min(6)`.
        for l in 0..=2 {
            assert_eq!(prefetch_target_limit_for_layer(l, 6), 6);
            assert_eq!(prefetch_target_limit_for_layer(l, 3), 3);
            assert_eq!(prefetch_target_limit_for_layer(l, 1), 1);
            assert_eq!(prefetch_target_limit_for_layer(l, 9), 6);
        }
        // L3..42 learned layers never prefetch (Predictor B removed).
        for l in 3..43 {
            assert_eq!(prefetch_target_limit_for_layer(l, 6), 0);
            assert_eq!(prefetch_target_limit_for_layer(l, 3), 0);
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

        let reader: PrefetchReaderFn<Vec<u8>, ()> =
            Arc::new(move |_src, layer, eid, buf, cancel| {
                reads_c.fetch_add(1, Ordering::SeqCst);
                if eid == 99 {
                    buf.fill(0xEE);
                    return Err("simulated EIO".to_owned());
                }
                if eid == 7 {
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

        let pool = ExpertPrefetchPool::new_with_reader(
            vec![vec![0_u8; 64]; 6],
            PREFETCH_WORKER_THREADS,
            MAX_CONCURRENT_EXPERT_IO,
            DEFAULT_V4_PREFETCH_CAP,
            reader,
        );
        let cancel = Arc::new(AtomicBool::new(false));

        pool.submit_layer_prefetch(1, (), &[10, 99, 7], &cancel);
        {
            let (m, cv) = &*entered_inflight;
            let mut entered = m.lock().unwrap();
            while !*entered {
                entered = cv.wait(entered).unwrap();
            }
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while pool.stats().completed < 1 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }

        // Ready hit on (1, 10): zero extra read, exact payload.
        let lease10 = pool
            .take_ready_or_wait(1, 10, true)
            .expect("eid 10 must be Ready");
        assert!(lease10.lane().iter().all(|&b| b == 11));
        drop(lease10);

        // Failed IO on (1, 99) and unprefetched (1, 42): poison-free None.
        assert!(pool.take_ready_or_wait(1, 99, true).is_none());
        assert!(pool.take_ready_or_wait(1, 42, true).is_none());

        // In-flight join on (1, 7): consumer waits without duplicate read.
        let gate_release = Arc::clone(&gate_pair);
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            let (m, cv) = &*gate_release;
            *m.lock().unwrap() = true;
            cv.notify_all();
        });
        let lease7 = pool
            .take_ready_or_wait(1, 7, true)
            .expect("eid 7 must join in-flight read and succeed");
        releaser.join().unwrap();
        assert!(lease7.lane().iter().all(|&b| b == 8));
        drop(lease7);

        let st = pool.stats();
        assert_eq!(st.issued, 3);
        assert_eq!(st.completed, 2);
        assert_eq!(st.hits, 2);
        assert_eq!(st.in_flight_hits, 1);
        assert_eq!(st.bytes_saved, 2 * 13_369_344);
        assert_eq!(st.physical_read_bytes, 2 * 13_369_344_u64);
        assert_eq!(st.errors, 1);
        assert_eq!(reads.load(Ordering::SeqCst), 3);

        // Cancel & drain while an in-flight read is blocked.
        *gate_pair.0.lock().unwrap() = false;
        *entered_inflight.0.lock().unwrap() = false;
        let cancel2 = Arc::new(AtomicBool::new(false));
        pool.submit_layer_prefetch(2, (), &[7, 11, 12, 13], &cancel2);
        {
            let (m, cv) = &*entered_inflight;
            let mut entered = m.lock().unwrap();
            while !*entered {
                entered = cv.wait(entered).unwrap();
            }
        }
        cancel2.store(true, Ordering::Release);
        pool.cancel_and_drain();
        assert!(pool.take_ready_or_wait(2, 7, false).is_none());
        let st_after = pool.stats();
        assert!(st_after.canceled >= 1);
        assert_eq!(st_after.hits + st_after.wasted, st_after.completed);
        assert_eq!(
            st_after.physical_read_bytes,
            (st_after.completed as u64) * 13_369_344_u64
        );
        assert!(pool.peak_concurrent_io() <= MAX_CONCURRENT_EXPERT_IO);
        drop(pool);
    }

    #[test]
    fn module_c_worker_panic_recovers_without_deadlock_and_honest_io_accounting() {
        const EXPERT_BYTES: usize = 4_096;
        let reader: PrefetchReaderFn<Vec<u8>, ()> =
            Arc::new(move |_src, layer, eid, buf, _cancel| {
                if eid == 66 {
                    panic!("simulated reader panic");
                }
                buf.fill((layer as u8).wrapping_add(eid as u8));
                Ok(EXPERT_BYTES)
            });

        let pool = ExpertPrefetchPool::new_with_reader(
            vec![vec![0_u8; 32]; 4],
            1,
            2,
            DEFAULT_V4_PREFETCH_CAP,
            reader,
        );
        let cancel = Arc::new(AtomicBool::new(false));

        pool.submit_layer_prefetch(1, (), &[66, 2, 3], &cancel);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while pool.stats().completed < 2 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        pool.cancel_and_drain();
        let st = pool.stats();
        assert_eq!(st.errors, 1, "panicked reader must record error count");
        assert_eq!(st.completed, 2);
        assert_eq!(st.hits, 0);
        assert_eq!(
            st.wasted, 2,
            "Ready slots dropped by cancel_and_drain are wasted"
        );
        assert_eq!(st.physical_read_bytes, (2 * EXPERT_BYTES) as u64);

        pool.submit_layer_prefetch(2, (), &[9], &cancel);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while pool.stats().completed < 3 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        let lease = pool
            .take_ready_or_wait(2, 9, true)
            .expect("worker must remain alive and serve jobs after panic");
        assert!(lease.lane().iter().all(|&b| b == 11));
        drop(lease);
        let st2 = pool.stats();
        assert_eq!(st2.hits, 1);
        assert_eq!(st2.physical_read_bytes, (3 * EXPERT_BYTES) as u64);
    }

    #[test]
    fn module_c_plan_prefetch_targets_l0_l2_deterministic_and_zero_vram_pollution() {
        let context = CudaContext::new(0).expect("CUDA context");
        let stream = context.default_stream();
        let spec = &v4_spec::FLASH_0731;
        let mut vram_cache = VramRoutedExpertCache::new(&context, spec, 4, 0, 0, Some(4));
        for &(layer, eid) in &[(0_usize, 5_u16), (2, 33)] {
            match vram_cache.prepare_access(layer, eid, VramAccessMode::Decode, &stream) {
                VramPreparedAccess::AdmitFill(lease) => {
                    vram_cache.commit_fill(lease, &stream).unwrap();
                }
                _ => panic!("expected AdmitFill"),
            }
        }
        let stats_before = vram_cache.stats();

        // L0 hash layer: 6 deterministic experts, 1 in VRAM -> 5 missing returned at cap=6,
        // capped to 2 at cap=2, and disabled at cap=0.
        let l0_cands = hash_ids_to_u16_candidates(spec, &[1, 5, 9, 12, 20, 30]);
        assert_eq!(
            plan_prefetch_targets(0, &l0_cands, Some(&vram_cache), 6),
            vec![1, 9, 12, 20, 30]
        );
        assert_eq!(
            plan_prefetch_targets(0, &l0_cands, Some(&vram_cache), 2),
            vec![1, 9]
        );
        assert!(plan_prefetch_targets(0, &l0_cands, Some(&vram_cache), 0).is_empty());

        // L2 hash layer deduplicates and filters VRAM hit 33.
        assert_eq!(
            plan_prefetch_targets(2, &[33, 40, 41, 41, 42, 43], Some(&vram_cache), 3),
            vec![40, 41, 42]
        );

        // L3..42 learned layers never prefetch.
        assert!(plan_prefetch_targets(3, &[10, 11, 12], Some(&vram_cache), 6).is_empty());
        assert!(plan_prefetch_targets(12, &[40, 41, 42], Some(&vram_cache), 6).is_empty());

        // Planning MUST NOT mutate VRAM L1 cache stats or residency.
        assert_eq!(vram_cache.stats(), stats_before);
        assert_eq!(vram_cache.resident_slots(), 2);
    }
}
