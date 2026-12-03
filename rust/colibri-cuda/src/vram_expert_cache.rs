use super::*;

/// Exact device byte footprint of one routed expert's 6 weight/scale tensors for `spec`.
pub(crate) fn routed_expert_vram_slot_bytes(spec: &v4_spec::V4Spec) -> usize {
    let [w1, w1s, w2, w2s, w3, w3s] = routed_lane_bytes(spec);
    w1 + w1s + w2 + w2s + w3 + w3s
}

/// Zero-copy read-only device view of one routed expert's 6 weight/scale buffers.
#[derive(Clone, Copy)]
pub(crate) struct ExpertDeviceWeightsRef<'a> {
    pub(crate) w1: &'a DeviceBuffer<u8>,
    pub(crate) w1_scale: &'a DeviceBuffer<u8>,
    pub(crate) w2: &'a DeviceBuffer<u8>,
    pub(crate) w2_scale: &'a DeviceBuffer<u8>,
    pub(crate) w3: &'a DeviceBuffer<u8>,
    pub(crate) w3_scale: &'a DeviceBuffer<u8>,
}

/// Identity key for a routed expert in the VRAM L1 cache.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct ExpertCacheKey {
    pub(crate) layer: u16,
    pub(crate) expert_id: u16,
}

impl ExpertCacheKey {
    pub(crate) const fn new(layer: u16, expert_id: u16) -> Self {
        Self { layer, expert_id }
    }
}

/// Access pattern hint separating latency-critical single-token decode from
/// multi-token batched prefill (which must not thrash decode's hot Protected set).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum VramAccessMode {
    Decode,
    BatchedPrefill { batch_tokens: usize },
}

/// Queue membership tier in the 2Q / LFRU hierarchy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CacheTier {
    Probation,
    Protected,
}

/// Lifecycle state of a single physical VRAM cache slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SlotState {
    Free,
    Resident {
        key: ExpertCacheKey,
        tier: CacheTier,
        pins: usize,
    },
    Filling {
        key: ExpertCacheKey,
    },
}

/// Pure policy decision returned before any CUDA allocation or IO.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PolicyDecision {
    /// Expert is already resident in `slot_idx` (`pins` incremented).
    Hit { slot_idx: usize },
    /// Reuse existing physical `slot_idx` (from free list or evicted victim) to fill `key`.
    AdmitReuse { slot_idx: usize },
    /// Grow the physical slot pool by allocating a new slot at `slot_idx` to fill `key`.
    AdmitAlloc { slot_idx: usize },
    /// Do not admit into the cache (run via temporary `ExpertSlot` fanout lane).
    Bypass,
}

/// Cumulative counters for VRAM L1 routed-expert cache telemetry.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct VramCacheStats {
    pub(crate) hits: usize,
    pub(crate) misses: usize,
    pub(crate) fills: usize,
    pub(crate) evictions: usize,
    pub(crate) bypasses: usize,
    pub(crate) aborted_fills: usize,
}

impl VramCacheStats {
    pub(crate) fn delta_since(self, baseline: Self) -> Self {
        Self {
            hits: self.hits.saturating_sub(baseline.hits),
            misses: self.misses.saturating_sub(baseline.misses),
            fills: self.fills.saturating_sub(baseline.fills),
            evictions: self.evictions.saturating_sub(baseline.evictions),
            bypasses: self.bypasses.saturating_sub(baseline.bypasses),
            aborted_fills: self.aborted_fills.saturating_sub(baseline.aborted_fills),
        }
    }

    pub(crate) fn hit_rate(&self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum KeyEntry {
    Absent,
    Resident(usize),
    Filling(usize),
}

#[derive(Clone, Copy, Debug)]
struct SlotMeta {
    state: SlotState,
    prev: Option<usize>,
    next: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default)]
struct IntrusiveQueue {
    head: Option<usize>, // MRU
    tail: Option<usize>, // LRU
    len: usize,
}

/// Pure, CUDA-independent 2Q/LFRU + TinyLFU admission/eviction policy for
/// `(layer, expert_id)` routed experts.
///
/// Decoupled from GPU buffers so every promotion, TinyLFU rejection, scan
/// anti-thrashing, batched-prefill Protected preservation, periodic frequency
/// decay, pin protection, duplicate-key Filling guard, and poison-free abort
/// invariant can be unit-tested exhaustively without allocating 16 GiB VRAM.
pub(crate) struct VramExpertCachePolicy {
    layers: usize,
    routed_experts: usize,
    max_slots: usize,
    protected_cap: usize,
    decay_period: u64,
    access_count: u64,
    key_table: Vec<KeyEntry>,
    freq: Vec<u16>,
    slots: Vec<SlotMeta>,
    free_slots: Vec<usize>,
    probation: IntrusiveQueue,
    protected: IntrusiveQueue,
    stats: VramCacheStats,
}

impl VramExpertCachePolicy {
    pub(crate) fn new(layers: usize, routed_experts: usize, max_slots: usize) -> Self {
        let decay_period = u64::try_from(max_slots.max(256).saturating_mul(8)).unwrap_or(u64::MAX);
        Self::with_decay_period(layers, routed_experts, max_slots, decay_period)
    }

    pub(crate) fn with_decay_period(
        layers: usize,
        routed_experts: usize,
        max_slots: usize,
        decay_period: u64,
    ) -> Self {
        let protected_cap = Self::protected_cap_for(max_slots);
        let key_space = layers.saturating_mul(routed_experts);
        Self {
            layers,
            routed_experts,
            max_slots,
            protected_cap,
            decay_period,
            access_count: 0,
            key_table: vec![KeyEntry::Absent; key_space],
            freq: vec![0_u16; key_space],
            slots: Vec::with_capacity(max_slots.min(1024)),
            free_slots: Vec::new(),
            probation: IntrusiveQueue::default(),
            protected: IntrusiveQueue::default(),
            stats: VramCacheStats::default(),
        }
    }

    fn protected_cap_for(max_slots: usize) -> usize {
        if max_slots == 0 {
            return 0;
        }
        let probation_reserve = (max_slots / 4).max(1).min(max_slots);
        max_slots.saturating_sub(probation_reserve)
    }

    #[inline]
    fn flat_index(&self, key: ExpertCacheKey) -> Option<usize> {
        let layer = usize::from(key.layer);
        let expert = usize::from(key.expert_id);
        if layer >= self.layers || expert >= self.routed_experts {
            return None;
        }
        Some(layer * self.routed_experts + expert)
    }

    pub(crate) fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub(crate) fn allocated_slots(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn resident_slots(&self) -> usize {
        self.probation.len + self.protected.len
    }

    #[cfg(test)]
    pub(crate) fn probation_len(&self) -> usize {
        self.probation.len
    }

    #[cfg(test)]
    pub(crate) fn protected_len(&self) -> usize {
        self.protected.len
    }

    pub(crate) fn free_slots_len(&self) -> usize {
        self.free_slots.len()
    }

    pub(crate) fn stats(&self) -> VramCacheStats {
        self.stats
    }

    #[cfg(test)]
    pub(crate) fn frequency(&self, key: ExpertCacheKey) -> u16 {
        self.flat_index(key).map_or(0, |idx| self.freq[idx])
    }

    #[cfg(test)]
    pub(crate) fn slot_state(&self, slot_idx: usize) -> Option<SlotState> {
        self.slots.get(slot_idx).map(|meta| meta.state)
    }

    pub(crate) fn lookup_resident_slot(&self, key: ExpertCacheKey) -> Option<usize> {
        let flat = self.flat_index(key)?;
        match self.key_table[flat] {
            KeyEntry::Resident(slot_idx) => Some(slot_idx),
            _ => None,
        }
    }

    pub(crate) fn key_is_absent(&self, key: ExpertCacheKey) -> bool {
        self.max_slots > 0
            && self
                .flat_index(key)
                .is_some_and(|flat| self.key_table[flat] == KeyEntry::Absent)
    }

    /// Updates `max_slots` (never below `allocated_slots`), rebalancing the
    /// `Protected` queue if its cap shrank.
    pub(crate) fn set_max_slots(&mut self, new_max_slots: usize) {
        let clamped = new_max_slots.max(self.slots.len());
        self.max_slots = clamped;
        self.protected_cap = Self::protected_cap_for(clamped);
        self.rebalance_protected_to_probation();
    }

    fn queue_push_front(&mut self, tier: CacheTier, slot_idx: usize) {
        debug_assert!(self.slots[slot_idx].prev.is_none());
        debug_assert!(self.slots[slot_idx].next.is_none());
        let old_head = match tier {
            CacheTier::Probation => self.probation.head,
            CacheTier::Protected => self.protected.head,
        };
        self.slots[slot_idx].prev = None;
        self.slots[slot_idx].next = old_head;
        if let Some(head_idx) = old_head {
            self.slots[head_idx].prev = Some(slot_idx);
        }
        let q = match tier {
            CacheTier::Probation => &mut self.probation,
            CacheTier::Protected => &mut self.protected,
        };
        q.head = Some(slot_idx);
        if q.tail.is_none() {
            q.tail = Some(slot_idx);
        }
        q.len += 1;
    }

    fn queue_remove(&mut self, tier: CacheTier, slot_idx: usize) {
        let prev = self.slots[slot_idx].prev.take();
        let next = self.slots[slot_idx].next.take();
        if let Some(prev_idx) = prev {
            self.slots[prev_idx].next = next;
        }
        if let Some(next_idx) = next {
            self.slots[next_idx].prev = prev;
        }
        let q = match tier {
            CacheTier::Probation => &mut self.probation,
            CacheTier::Protected => &mut self.protected,
        };
        if q.head == Some(slot_idx) {
            q.head = next;
        }
        if q.tail == Some(slot_idx) {
            q.tail = prev;
        }
        q.len = q
            .len
            .checked_sub(1)
            .expect("VRAM cache intrusive queue length underflow");
    }

    fn find_unpinned_victim_in(&self, tier: CacheTier) -> Option<(usize, ExpertCacheKey)> {
        let mut cursor = match tier {
            CacheTier::Probation => self.probation.tail,
            CacheTier::Protected => self.protected.tail,
        };
        while let Some(slot_idx) = cursor {
            if let SlotState::Resident { key, pins: 0, .. } = self.slots[slot_idx].state {
                return Some((slot_idx, key));
            }
            cursor = self.slots[slot_idx].prev;
        }
        None
    }

    fn rebalance_protected_to_probation(&mut self) {
        while self.protected.len > self.protected_cap {
            let Some(demoted_idx) = self.protected.tail else {
                break;
            };
            self.queue_remove(CacheTier::Protected, demoted_idx);
            if let SlotState::Resident { ref mut tier, .. } = self.slots[demoted_idx].state {
                *tier = CacheTier::Probation;
            }
            self.queue_push_front(CacheTier::Probation, demoted_idx);
        }
    }

    fn maybe_decay_frequencies(&mut self) {
        self.access_count = self.access_count.saturating_add(1);
        if self.decay_period > 0 && self.access_count.is_multiple_of(self.decay_period) {
            for count in &mut self.freq {
                *count >>= 1;
            }
        }
    }

    /// Plans access to `key` under `mode`. `can_allocate_new_slot` is evaluated
    /// lazily ONLY on an `Absent` miss when `free_slots` is empty and
    /// `allocated_slots < max_slots`, so `Hit` / `Filling` / free-reuse / full
    /// paths never trigger live VRAM queries.
    pub(crate) fn prepare_access_with<F: FnOnce() -> bool>(
        &mut self,
        key: ExpertCacheKey,
        mode: VramAccessMode,
        can_allocate_new_slot: F,
    ) -> PolicyDecision {
        // Unified no-op Bypass for disabled cache (`max_slots == 0`) or out-of-range keys.
        if self.max_slots == 0 {
            return PolicyDecision::Bypass;
        }
        let Some(flat) = self.flat_index(key) else {
            return PolicyDecision::Bypass;
        };
        // Only Decode traffic advances the periodic TinyLFU decay clock so
        // large batched prefills cannot halve hot Protected decode frequencies.
        if matches!(mode, VramAccessMode::Decode) {
            self.maybe_decay_frequencies();
        }

        match self.key_table[flat] {
            KeyEntry::Resident(slot_idx) => {
                self.freq[flat] = self.freq[flat].saturating_add(1);
                let current_tier = match self.slots[slot_idx].state {
                    SlotState::Resident {
                        tier, ref mut pins, ..
                    } => {
                        *pins += 1;
                        tier
                    }
                    _ => panic!("VRAM cache key_table/slot state mismatch on Hit"),
                };
                match current_tier {
                    CacheTier::Probation => {
                        self.queue_remove(CacheTier::Probation, slot_idx);
                        if self.protected_cap > 0 {
                            if let SlotState::Resident { ref mut tier, .. } =
                                self.slots[slot_idx].state
                            {
                                *tier = CacheTier::Protected;
                            }
                            self.queue_push_front(CacheTier::Protected, slot_idx);
                            self.rebalance_protected_to_probation();
                        } else {
                            self.queue_push_front(CacheTier::Probation, slot_idx);
                        }
                    }
                    CacheTier::Protected => {
                        self.queue_remove(CacheTier::Protected, slot_idx);
                        self.queue_push_front(CacheTier::Protected, slot_idx);
                    }
                }
                self.stats.hits += 1;
                PolicyDecision::Hit { slot_idx }
            }
            KeyEntry::Filling(_) => {
                // Defensive guard against concurrent double-write on the same key.
                self.stats.misses += 1;
                self.stats.bypasses += 1;
                PolicyDecision::Bypass
            }
            KeyEntry::Absent => {
                self.stats.misses += 1;
                let freq_delta: u16 = match mode {
                    VramAccessMode::Decode => 1,
                    VramAccessMode::BatchedPrefill { batch_tokens } => {
                        if batch_tokens >= 4 {
                            2
                        } else {
                            1
                        }
                    }
                };
                let candidate_freq = self.freq[flat].saturating_add(freq_delta);

                // 1. Reuse a previously aborted / free physical slot.
                if let Some(slot_idx) = self.free_slots.pop() {
                    debug_assert_eq!(self.slots[slot_idx].state, SlotState::Free);
                    self.freq[flat] = candidate_freq;
                    self.slots[slot_idx].state = SlotState::Filling { key };
                    self.key_table[flat] = KeyEntry::Filling(slot_idx);
                    return PolicyDecision::AdmitReuse { slot_idx };
                }

                // 2. Lazily allocate a new physical slot while below `max_slots` and VRAM allows.
                if self.slots.len() < self.max_slots && can_allocate_new_slot() {
                    let slot_idx = self.slots.len();
                    self.freq[flat] = candidate_freq;
                    self.slots.push(SlotMeta {
                        state: SlotState::Filling { key },
                        prev: None,
                        next: None,
                    });
                    self.key_table[flat] = KeyEntry::Filling(slot_idx);
                    return PolicyDecision::AdmitAlloc { slot_idx };
                }

                // 3. Cache full (or VRAM headroom reached): apply mode-specific TinyLFU gate.
                match mode {
                    VramAccessMode::Decode => {
                        // Record decode miss frequency so recurring experts can climb
                        // and eventually displace colder victims in TinyLFU.
                        self.freq[flat] = candidate_freq;
                        let prob_victim =
                            self.find_unpinned_victim_in(CacheTier::Probation)
                                .map(|(idx, k)| {
                                    let f = self.freq[self
                                        .flat_index(k)
                                        .expect("resident probation victim key must be in range")];
                                    (idx, k, CacheTier::Probation, f)
                                });
                        let prot_victim =
                            self.find_unpinned_victim_in(CacheTier::Protected)
                                .map(|(idx, k)| {
                                    let f = self.freq[self
                                        .flat_index(k)
                                        .expect("resident protected victim key must be in range")];
                                    (idx, k, CacheTier::Protected, f)
                                });
                        // Prefer evicting Probation LRU to protect the hot set, EXCEPT
                        // when Protected's LRU has decayed strictly colder than
                        // Probation's LRU (enabling smooth adaptation after topic shifts).
                        let victim = match (prob_victim, prot_victim) {
                            (Some(prob), Some(prot)) if prot.3 < prob.3 => Some(prot),
                            (Some(prob), _) => Some(prob),
                            (None, Some(prot)) => Some(prot),
                            (None, None) => None,
                        };
                        let Some((victim_slot, victim_key, victim_tier, victim_freq)) = victim
                        else {
                            self.stats.bypasses += 1;
                            return PolicyDecision::Bypass;
                        };
                        if candidate_freq < victim_freq {
                            self.stats.bypasses += 1;
                            return PolicyDecision::Bypass;
                        }
                        let victim_flat = self
                            .flat_index(victim_key)
                            .expect("resident victim key must be in range");
                        self.queue_remove(victim_tier, victim_slot);
                        self.key_table[victim_flat] = KeyEntry::Absent;
                        self.slots[victim_slot].state = SlotState::Filling { key };
                        self.key_table[flat] = KeyEntry::Filling(victim_slot);
                        self.stats.evictions += 1;
                        PolicyDecision::AdmitReuse {
                            slot_idx: victim_slot,
                        }
                    }
                    VramAccessMode::BatchedPrefill { batch_tokens } => {
                        // Batched prefill MUST NEVER evict the Protected hot working set,
                        // and bypassed prefill probes MUST NOT pollute the frequency table.
                        if batch_tokens < 2 {
                            self.stats.bypasses += 1;
                            return PolicyDecision::Bypass;
                        }
                        let Some((victim_slot, victim_key)) =
                            self.find_unpinned_victim_in(CacheTier::Probation)
                        else {
                            self.stats.bypasses += 1;
                            return PolicyDecision::Bypass;
                        };
                        let victim_flat = self
                            .flat_index(victim_key)
                            .expect("resident probation victim key must be in range");
                        let victim_freq = self.freq[victim_flat];
                        if candidate_freq <= victim_freq {
                            self.stats.bypasses += 1;
                            return PolicyDecision::Bypass;
                        }
                        self.freq[flat] = candidate_freq;
                        self.queue_remove(CacheTier::Probation, victim_slot);
                        self.key_table[victim_flat] = KeyEntry::Absent;
                        self.slots[victim_slot].state = SlotState::Filling { key };
                        self.key_table[flat] = KeyEntry::Filling(victim_slot);
                        self.stats.evictions += 1;
                        PolicyDecision::AdmitReuse {
                            slot_idx: victim_slot,
                        }
                    }
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn prepare_access(
        &mut self,
        key: ExpertCacheKey,
        mode: VramAccessMode,
        can_allocate_new_slot: bool,
    ) -> PolicyDecision {
        self.prepare_access_with(key, mode, || can_allocate_new_slot)
    }

    /// Rolls back a freshly requested `AdmitAlloc` when the GPU allocation itself
    /// failed (e.g., VRAM fragmentation), capping `max_slots` at the live count
    /// so subsequent accesses never OOM.
    #[cfg(test)]
    pub(crate) fn cancel_failed_alloc(&mut self, slot_idx: usize) {
        assert_eq!(
            slot_idx + 1,
            self.slots.len(),
            "cancel_failed_alloc must roll back the most recently appended slot"
        );
        let meta = self.slots.pop().expect("slot exists");
        match meta.state {
            SlotState::Filling { key } => {
                if let Some(flat) = self.flat_index(key) {
                    self.key_table[flat] = KeyEntry::Absent;
                }
            }
            _ => panic!("cancel_failed_alloc called on non-Filling slot"),
        }
        self.stats.bypasses += 1;
        let live_cap = self.slots.len();
        self.max_slots = live_cap;
        self.protected_cap = Self::protected_cap_for(live_cap);
        self.rebalance_protected_to_probation();
    }

    /// Commits a successfully read, uploaded, and kernel-launched `Filling` slot
    /// into the lookup index and `Probation` MRU.
    pub(crate) fn commit_fill(&mut self, slot_idx: usize) {
        let key = match self.slots[slot_idx].state {
            SlotState::Filling { key } => key,
            other => panic!("commit_fill called on slot {slot_idx} in state {other:?}"),
        };
        let flat = self
            .flat_index(key)
            .expect("filling key must be within key space");
        debug_assert_eq!(self.key_table[flat], KeyEntry::Filling(slot_idx));
        self.slots[slot_idx].state = SlotState::Resident {
            key,
            tier: CacheTier::Probation,
            pins: 0,
        };
        self.key_table[flat] = KeyEntry::Resident(slot_idx);
        self.queue_push_front(CacheTier::Probation, slot_idx);
        self.stats.fills += 1;
    }

    /// Aborts a failed `Filling` slot (read/upload/kernel failure): clears its
    /// index entry and returns the physical slot to `free_slots` without ever
    /// exposing unverified bytes (100% poison-free).
    pub(crate) fn abort_fill(&mut self, slot_idx: usize) {
        let key = match self.slots[slot_idx].state {
            SlotState::Filling { key } => key,
            other => panic!("abort_fill called on slot {slot_idx} in state {other:?}"),
        };
        let flat = self
            .flat_index(key)
            .expect("filling key must be within key space");
        debug_assert_eq!(self.key_table[flat], KeyEntry::Filling(slot_idx));
        self.key_table[flat] = KeyEntry::Absent;
        self.slots[slot_idx].state = SlotState::Free;
        self.free_slots.push(slot_idx);
        self.stats.aborted_fills += 1;
    }

    /// Releases one pin held by a `Hit` access after GPU work is ordered.
    pub(crate) fn release_hit(&mut self, slot_idx: usize) {
        match self.slots[slot_idx].state {
            SlotState::Resident { ref mut pins, .. } => {
                assert!(*pins > 0, "release_hit underflow on slot {slot_idx}");
                *pins -= 1;
            }
            other => panic!("release_hit called on slot {slot_idx} in state {other:?}"),
        }
    }

    #[cfg(test)]
    pub(crate) fn assert_invariants(&self) {
        assert!(self.slots.len() <= self.max_slots);
        assert!(self.protected.len <= self.protected_cap);

        let mut seen = vec![false; self.slots.len()];
        let check_queue = |q: IntrusiveQueue, expected_tier: CacheTier, seen: &mut [bool]| {
            let mut count = 0_usize;
            let mut prev = None;
            let mut cur = q.head;
            while let Some(idx) = cur {
                assert!(!seen[idx], "duplicate slot {idx} across queues");
                seen[idx] = true;
                assert_eq!(self.slots[idx].prev, prev);
                match self.slots[idx].state {
                    SlotState::Resident { key, tier, .. } => {
                        assert_eq!(tier, expected_tier);
                        let flat = self.flat_index(key).unwrap();
                        assert_eq!(self.key_table[flat], KeyEntry::Resident(idx));
                    }
                    other => panic!("non-resident slot {idx} ({other:?}) in queue"),
                }
                prev = Some(idx);
                cur = self.slots[idx].next;
                count += 1;
            }
            assert_eq!(count, q.len);
            assert_eq!(prev, q.tail);
        };
        check_queue(self.probation, CacheTier::Probation, &mut seen);
        check_queue(self.protected, CacheTier::Protected, &mut seen);

        for &idx in &self.free_slots {
            assert!(!seen[idx], "free slot {idx} also in queue");
            seen[idx] = true;
            assert_eq!(self.slots[idx].state, SlotState::Free);
            assert!(self.slots[idx].prev.is_none());
            assert!(self.slots[idx].next.is_none());
        }
        let mut filling = 0_usize;
        for (idx, meta) in self.slots.iter().enumerate() {
            if !seen[idx] {
                match meta.state {
                    SlotState::Filling { key } => {
                        let flat = self.flat_index(key).unwrap();
                        assert_eq!(self.key_table[flat], KeyEntry::Filling(idx));
                        filling += 1;
                    }
                    other => panic!("untracked slot {idx} in state {other:?}"),
                }
            }
        }
        assert_eq!(
            self.probation.len + self.protected.len + self.free_slots.len() + filling,
            self.slots.len()
        );
    }
}

/// One physical VRAM cache slot storing the 6 FP4 weight/scale tensors of a
/// single routed expert (`13,369,344 B` on Flash-0731) plus a synchronization
/// event marking the end of the slot's last GPU read/write.
pub(crate) struct VramExpertWeightSlot {
    pub(crate) w1: DeviceBuffer<u8>,
    pub(crate) w1_scale: DeviceBuffer<u8>,
    pub(crate) w2: DeviceBuffer<u8>,
    pub(crate) w2_scale: DeviceBuffer<u8>,
    pub(crate) w3: DeviceBuffer<u8>,
    pub(crate) w3_scale: DeviceBuffer<u8>,
    pub(crate) last_use_event: cuda_core::CudaEvent,
}

impl VramExpertWeightSlot {
    pub(crate) fn new(
        context: &std::sync::Arc<CudaContext>,
        stream: &std::sync::Arc<CudaStream>,
        spec: &'static v4_spec::V4Spec,
    ) -> Result<Self, Box<dyn Error>> {
        let [w1_b, w1s_b, w2_b, w2s_b, w3_b, w3s_b] = routed_lane_bytes(spec);
        // SAFETY: slot contents are always uploaded via `upload_lane_async_into`
        // before any kernel reads them; avoiding zero-init saves 12.75 MiB of
        // device memset traffic per lazily allocated slot.
        let w1 = unsafe { DeviceBuffer::uninitialized_async(stream, w1_b)? };
        let w1_scale = unsafe { DeviceBuffer::uninitialized_async(stream, w1s_b)? };
        let w2 = unsafe { DeviceBuffer::uninitialized_async(stream, w2_b)? };
        let w2_scale = unsafe { DeviceBuffer::uninitialized_async(stream, w2s_b)? };
        let w3 = unsafe { DeviceBuffer::uninitialized_async(stream, w3_b)? };
        let w3_scale = unsafe { DeviceBuffer::uninitialized_async(stream, w3s_b)? };
        let last_use_event = context.new_event(None)?;
        // Record initial event on the allocating stream so cross-stream waits
        // on a fresh slot order cleanly after stream-ordered allocation.
        last_use_event.record(stream)?;
        Ok(Self {
            w1,
            w1_scale,
            w2,
            w2_scale,
            w3,
            w3_scale,
            last_use_event,
        })
    }

    pub(crate) fn weights_ref(&self) -> ExpertDeviceWeightsRef<'_> {
        ExpertDeviceWeightsRef {
            w1: &self.w1,
            w1_scale: &self.w1_scale,
            w2: &self.w2,
            w2_scale: &self.w2_scale,
            w3: &self.w3,
            w3_scale: &self.w3_scale,
        }
    }

    #[cfg(test)]
    pub(crate) fn num_bytes(&self) -> usize {
        self.w1.num_bytes()
            + self.w1_scale.num_bytes()
            + self.w2.num_bytes()
            + self.w2_scale.num_bytes()
            + self.w3.num_bytes()
            + self.w3_scale.num_bytes()
    }
}

/// Shared read-only lease to a resident VRAM expert slot (pinned against eviction).
pub(crate) struct VramHitLease {
    slot_idx: usize,
    slot: Option<std::sync::Arc<VramExpertWeightSlot>>,
}

impl VramHitLease {
    fn new(slot_idx: usize, slot: std::sync::Arc<VramExpertWeightSlot>) -> Self {
        Self {
            slot_idx,
            slot: Some(slot),
        }
    }

    /// Synchronization event marking completion of the slot's most recent write
    /// or prior read; cross-stream hit readers should `stream.wait(...)` on it
    /// whenever the preceding fill may still be in flight asynchronously.
    pub(crate) fn last_use_event(&self) -> &cuda_core::CudaEvent {
        &self
            .slot
            .as_ref()
            .expect("VramHitLease accessed after release")
            .last_use_event
    }

    pub(crate) fn weights_ref(&self) -> ExpertDeviceWeightsRef<'_> {
        self.slot
            .as_ref()
            .expect("VramHitLease accessed after release")
            .weights_ref()
    }

    fn take_slot(&mut self) -> std::sync::Arc<VramExpertWeightSlot> {
        self.slot.take().expect("VramHitLease already released")
    }
}

impl Drop for VramHitLease {
    fn drop(&mut self) {
        if self.slot.is_some() {
            let msg = format!(
                "VramHitLease for slot {} dropped without release_hit/release_hit_after_sync (VRAM pin leak)",
                self.slot_idx
            );
            if !std::thread::panicking() {
                debug_assert!(false, "{msg}");
            }
            eprintln!("error: {msg}");
        }
    }
}

/// Exclusively owned write+read lease to a VRAM expert slot being filled.
///
/// The cache removes the slot's `Arc` while `Filling`, guaranteeing
/// `Arc::strong_count == 1` so `slot_mut()` provides safe `&mut VramExpertWeightSlot`
/// without locks or `unsafe`, even when concurrent workers grow the slot vector.
pub(crate) struct VramFillLease {
    slot_idx: usize,
    slot: Option<std::sync::Arc<VramExpertWeightSlot>>,
}

impl VramFillLease {
    fn new(slot_idx: usize, slot: std::sync::Arc<VramExpertWeightSlot>) -> Self {
        Self {
            slot_idx,
            slot: Some(slot),
        }
    }

    pub(crate) fn last_use_event(&self) -> &cuda_core::CudaEvent {
        &self
            .slot
            .as_ref()
            .expect("VramFillLease accessed after finalize")
            .last_use_event
    }

    pub(crate) fn slot_mut(&mut self) -> &mut VramExpertWeightSlot {
        std::sync::Arc::get_mut(
            self.slot
                .as_mut()
                .expect("VramFillLease accessed after finalize"),
        )
        .expect("VRAM fill lease must have exclusive ownership of its slot")
    }

    pub(crate) fn weights_ref(&self) -> ExpertDeviceWeightsRef<'_> {
        self.slot
            .as_ref()
            .expect("VramFillLease accessed after finalize")
            .weights_ref()
    }

    fn take_slot(&mut self) -> std::sync::Arc<VramExpertWeightSlot> {
        self.slot.take().expect("VramFillLease already finalized")
    }
}

impl Drop for VramFillLease {
    fn drop(&mut self) {
        if self.slot.is_some() {
            let msg = format!(
                "VramFillLease for slot {} dropped without commit_fill/abort_fill (KeyEntry::Filling leak)",
                self.slot_idx
            );
            if !std::thread::panicking() {
                debug_assert!(false, "{msg}");
            }
            eprintln!("error: {msg}");
        }
    }
}

/// Concrete GPU-backed access plan handed to a routed expert worker.
pub(crate) enum VramPreparedAccess {
    Hit(VramHitLease),
    AdmitFill(VramFillLease),
    Bypass,
}

/// RAII token tracking one in-flight out-of-lock physical slot allocation so
/// concurrent workers neither exceed `max_slots`/headroom nor leak the counter
/// on panic.
pub(crate) struct VramPendingAlloc {
    context: std::sync::Arc<CudaContext>,
    spec: &'static v4_spec::V4Spec,
    pending_counter: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    active: bool,
}

impl VramPendingAlloc {
    pub(crate) fn context(&self) -> &std::sync::Arc<CudaContext> {
        &self.context
    }

    pub(crate) fn spec(&self) -> &'static v4_spec::V4Spec {
        self.spec
    }

    fn disarm(&mut self) {
        if self.active {
            self.active = false;
            self.pending_counter
                .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        }
    }
}

impl Drop for VramPendingAlloc {
    fn drop(&mut self) {
        self.disarm();
    }
}

/// Two-phase preparation result allowing multi-worker callers to run
/// [`VramExpertWeightSlot::new`] outside the cache mutex.
pub(crate) enum VramPreparePlan {
    Ready(VramPreparedAccess),
    NeedsAlloc(VramPendingAlloc),
}

/// VRAM L1 cache for routed experts: zero disk reads, zero PCIe H2D, zero D2D
/// on hit, backed by [`VramExpertCachePolicy`] (2Q/LFRU + TinyLFU) and strict
/// live VRAM headroom enforcement.
pub(crate) struct VramRoutedExpertCache {
    context: std::sync::Arc<CudaContext>,
    spec: &'static v4_spec::V4Spec,
    slot_bytes: usize,
    safety_headroom_bytes: usize,
    reserve_bytes: usize,
    configured_max_slots: Option<usize>,
    headroom_exhausted: bool,
    pending_allocs: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    #[cfg(test)]
    vram_probe_count: usize,
    policy: VramExpertCachePolicy,
    slots: Vec<Option<std::sync::Arc<VramExpertWeightSlot>>>,
}

impl VramRoutedExpertCache {
    pub(crate) fn new(
        context: &std::sync::Arc<CudaContext>,
        spec: &'static v4_spec::V4Spec,
        max_slots: usize,
        safety_headroom_bytes: usize,
        reserve_bytes: usize,
        configured_max_slots: Option<usize>,
    ) -> Self {
        let effective_max = match configured_max_slots {
            None => max_slots,
            Some(0) => 0,
            Some(cap) => max_slots.min(cap),
        };
        let slot_bytes = routed_expert_vram_slot_bytes(spec);
        Self {
            context: context.clone(),
            spec,
            slot_bytes,
            safety_headroom_bytes,
            reserve_bytes,
            configured_max_slots,
            headroom_exhausted: false,
            pending_allocs: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            #[cfg(test)]
            vram_probe_count: 0,
            policy: VramExpertCachePolicy::new(spec.layers, spec.routed_experts, effective_max),
            slots: Vec::with_capacity(effective_max.min(1024)),
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.policy.max_slots() > 0
    }

    pub(crate) fn max_slots(&self) -> usize {
        self.policy.max_slots()
    }

    pub(crate) fn allocated_slots(&self) -> usize {
        self.policy.allocated_slots()
    }

    pub(crate) fn resident_slots(&self) -> usize {
        self.policy.resident_slots()
    }

    pub(crate) fn vram_bytes(&self) -> usize {
        self.policy
            .allocated_slots()
            .saturating_mul(self.slot_bytes)
    }

    pub(crate) fn stats(&self) -> VramCacheStats {
        self.policy.stats()
    }

    #[cfg(test)]
    pub(crate) fn vram_probe_count(&self) -> usize {
        self.vram_probe_count
    }

    /// Updates dynamic VRAM reservation (e.g., remaining unloaded fixed layers,
    /// non-resident swap buffer, or unallocated batched FFN scratch).
    pub(crate) fn set_reserve_bytes(&mut self, reserve_bytes: usize) {
        if reserve_bytes < self.reserve_bytes {
            self.headroom_exhausted = false;
        }
        self.reserve_bytes = reserve_bytes;
    }

    /// Refreshes `max_slots` from live free VRAM once fixed residency has
    /// stabilized, respecting `COLIBRI_V4_VRAM_EXPERT_CACHE_SLOTS` and never
    /// shrinking below already-allocated slots.
    pub(crate) fn refresh_max_slots_from_live_vram(
        &mut self,
        live_free_vram_bytes: usize,
        reserve_bytes: usize,
    ) {
        self.reserve_bytes = reserve_bytes;
        self.headroom_exhausted = false;
        if self.configured_max_slots == Some(0) || self.slot_bytes == 0 {
            return;
        }
        let headroom_and_reserve = self.safety_headroom_bytes.saturating_add(reserve_bytes);
        let additional_slots =
            live_free_vram_bytes.saturating_sub(headroom_and_reserve) / self.slot_bytes;
        let total_affordable = self
            .policy
            .allocated_slots()
            .saturating_add(additional_slots);
        let target = match self.configured_max_slots {
            None => total_affordable,
            Some(cap) => total_affordable.min(cap),
        };
        self.policy.set_max_slots(target);
    }

    fn probe_vram_for_new_slot(&mut self, slots_needed: usize) -> bool {
        let required = slots_needed
            .saturating_mul(self.slot_bytes)
            .saturating_add(self.reserve_bytes)
            .saturating_add(self.safety_headroom_bytes);
        #[cfg(test)]
        {
            self.vram_probe_count = self.vram_probe_count.saturating_add(1);
        }
        let ok = device_available_bytes().is_ok_and(|free| free >= required);
        if !ok {
            // Stop hammering `cuMemGetInfo_v2()` on every subsequent miss until
            // `reserve_bytes` shrinks or `refresh_max_slots_from_live_vram` runs.
            self.headroom_exhausted = true;
        }
        ok
    }

    fn apply_policy_decision(
        &mut self,
        key: ExpertCacheKey,
        mode: VramAccessMode,
        physical: Option<VramExpertWeightSlot>,
    ) -> VramPreparedAccess {
        let can_alloc = physical.is_some();
        match self.policy.prepare_access_with(key, mode, || can_alloc) {
            PolicyDecision::Hit { slot_idx } => {
                let slot = std::sync::Arc::clone(
                    self.slots[slot_idx]
                        .as_ref()
                        .expect("resident VRAM cache slot missing storage"),
                );
                VramPreparedAccess::Hit(VramHitLease::new(slot_idx, slot))
            }
            PolicyDecision::AdmitReuse { slot_idx } => {
                let slot = self.slots[slot_idx]
                    .take()
                    .expect("reused VRAM cache slot missing storage");
                VramPreparedAccess::AdmitFill(VramFillLease::new(slot_idx, slot))
            }
            PolicyDecision::AdmitAlloc { slot_idx } => {
                let physical = physical
                    .expect("prepare_access_with(can_alloc=false) cannot return AdmitAlloc");
                debug_assert_eq!(slot_idx, self.slots.len());
                self.slots.push(None);
                VramPreparedAccess::AdmitFill(VramFillLease::new(
                    slot_idx,
                    std::sync::Arc::new(physical),
                ))
            }
            PolicyDecision::Bypass => VramPreparedAccess::Bypass,
        }
    }

    /// Phase 1 of lock-minimized access planning: resolves `Hit`, `AdmitReuse`,
    /// and `Bypass` immediately without any GPU allocation or `cuMemGetInfo_v2()`,
    /// and probes live VRAM ONLY on an actual `Absent` miss when `free_slots` is
    /// empty and capacity remains below `max_slots`.
    pub(crate) fn begin_prepare_access(
        &mut self,
        layer: usize,
        expert_id: u16,
        mode: VramAccessMode,
    ) -> VramPreparePlan {
        if !self.is_enabled() {
            return VramPreparePlan::Ready(VramPreparedAccess::Bypass);
        }
        let Ok(layer_u16) = u16::try_from(layer) else {
            return VramPreparePlan::Ready(VramPreparedAccess::Bypass);
        };
        let key = ExpertCacheKey::new(layer_u16, expert_id);
        if self.policy.key_is_absent(key)
            && self.policy.free_slots_len() == 0
            && !self.headroom_exhausted
        {
            let pending = self
                .pending_allocs
                .load(std::sync::atomic::Ordering::Acquire);
            if self.policy.allocated_slots().saturating_add(pending) < self.policy.max_slots()
                && self.probe_vram_for_new_slot(pending.saturating_add(1))
            {
                self.pending_allocs
                    .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                return VramPreparePlan::NeedsAlloc(VramPendingAlloc {
                    context: self.context.clone(),
                    spec: self.spec,
                    pending_counter: std::sync::Arc::clone(&self.pending_allocs),
                    active: true,
                });
            }
        }
        VramPreparePlan::Ready(self.apply_policy_decision(key, mode, None))
    }

    /// Phase 2 of lock-minimized access planning after out-of-lock
    /// [`VramExpertWeightSlot::new`] finishes (or fails).
    pub(crate) fn complete_prepare_with_alloc(
        &mut self,
        layer: usize,
        expert_id: u16,
        mode: VramAccessMode,
        mut pending: VramPendingAlloc,
        alloc_res: Result<VramExpertWeightSlot, Box<dyn Error>>,
    ) -> VramPreparedAccess {
        pending.disarm();
        if !self.is_enabled() {
            return VramPreparedAccess::Bypass;
        }
        let Ok(layer_u16) = u16::try_from(layer) else {
            return VramPreparedAccess::Bypass;
        };
        let key = ExpertCacheKey::new(layer_u16, expert_id);
        match alloc_res {
            Ok(physical) => self.apply_policy_decision(key, mode, Some(physical)),
            Err(error) => {
                let live_slots = self.policy.allocated_slots();
                eprintln!(
                    "warning: VRAM expert cache slot alloc failed at {live_slots} slots ({error}); clamping cache capacity and bypassing"
                );
                self.headroom_exhausted = true;
                self.policy.set_max_slots(live_slots);
                self.apply_policy_decision(key, mode, None)
            }
        }
    }

    /// Plans access to `(layer, expert_id)` under `mode`, lazily allocating a
    /// physical VRAM slot on `alloc_stream` when budget and live VRAM allow.
    ///
    /// Never fails with OOM on cache growth: if live VRAM is insufficient or a
    /// GPU allocation fails, degrades cleanly to `Bypass`.
    pub(crate) fn prepare_access(
        &mut self,
        layer: usize,
        expert_id: u16,
        mode: VramAccessMode,
        alloc_stream: &std::sync::Arc<CudaStream>,
    ) -> VramPreparedAccess {
        match self.begin_prepare_access(layer, expert_id, mode) {
            VramPreparePlan::Ready(access) => access,
            VramPreparePlan::NeedsAlloc(pending) => {
                let alloc_res =
                    VramExpertWeightSlot::new(pending.context(), alloc_stream, pending.spec());
                self.complete_prepare_with_alloc(layer, expert_id, mode, pending, alloc_res)
            }
        }
    }

    /// Read-only residency check with zero side effects on LRU/TinyLFU or stats.
    pub(crate) fn is_resident(&self, layer: usize, expert_id: u16) -> bool {
        if !self.is_enabled() {
            return false;
        }
        let Ok(layer_u16) = u16::try_from(layer) else {
            return false;
        };
        self.policy
            .lookup_resident_slot(ExpertCacheKey::new(layer_u16, expert_id))
            .is_some()
    }

    /// Commits a filled slot after read, async H2D, and kernel submission have
    /// all succeeded and `order_stream` is ordered after the worker stream.
    pub(crate) fn commit_fill(
        &mut self,
        mut lease: VramFillLease,
        order_stream: &CudaStream,
    ) -> Result<(), Box<dyn Error>> {
        let slot_idx = lease.slot_idx;
        let slot = lease.take_slot();
        let record_res = slot.last_use_event.record(order_stream);
        self.slots[slot_idx] = Some(slot);
        match record_res {
            Ok(()) => {
                self.policy.commit_fill(slot_idx);
                Ok(())
            }
            Err(error) => {
                // Only recycle the slot into `free_slots` if synchronizing
                // `order_stream` confirms no GPU work is still touching it.
                if order_stream.synchronize().is_ok() {
                    self.policy.abort_fill(slot_idx);
                }
                Err(error.into())
            }
        }
    }

    /// Aborts a failed fill after chaining `last_use_event` on `order_stream`,
    /// reclaiming the physical slot to `free_slots` without exposing unverified bytes.
    #[allow(dead_code)]
    pub(crate) fn abort_fill(
        &mut self,
        mut lease: VramFillLease,
        order_stream: &CudaStream,
    ) -> Result<(), Box<dyn Error>> {
        let slot_idx = lease.slot_idx;
        let slot = lease.take_slot();
        let chain_res = order_stream
            .wait(&slot.last_use_event)
            .and_then(|()| slot.last_use_event.record(order_stream));
        self.slots[slot_idx] = Some(slot);
        match chain_res {
            Ok(()) => {
                self.policy.abort_fill(slot_idx);
                Ok(())
            }
            Err(error) => {
                if order_stream.synchronize().is_ok() {
                    self.policy.abort_fill(slot_idx);
                }
                Err(error.into())
            }
        }
    }

    /// Aborts a failed fill when either no GPU work was submitted on `lease`
    /// or all streams that touched it have already been synchronized.
    pub(crate) fn abort_fill_after_sync(&mut self, mut lease: VramFillLease) {
        let slot_idx = lease.slot_idx;
        let slot = lease.take_slot();
        self.slots[slot_idx] = Some(slot);
        self.policy.abort_fill(slot_idx);
    }

    /// Releases a `Hit` lease after chaining `last_use_event` on `order_stream`
    /// and decrementing the slot's pin count.
    pub(crate) fn release_hit(
        &mut self,
        mut lease: VramHitLease,
        order_stream: &CudaStream,
    ) -> Result<(), Box<dyn Error>> {
        let slot_idx = lease.slot_idx;
        let slot = lease.take_slot();
        // Chain `order_stream` after any prior stream's `last_use_event` before
        // recording the new event. Per CUDA semantics, `cuStreamWaitEvent`
        // captures the event's previous state before `cuEventRecord` updates it,
        // so this single event strictly dominates every concurrent or sequential
        // reader stream (preventing Use-After-Evict on multi-stream Hits).
        let chain_res = order_stream
            .wait(&slot.last_use_event)
            .and_then(|()| slot.last_use_event.record(order_stream));
        drop(slot);
        match chain_res {
            Ok(()) => {
                self.policy.release_hit(slot_idx);
                Ok(())
            }
            Err(error) => {
                // Do not silently unpin on event failure: only unpin if
                // synchronizing `order_stream` proves the GPU read completed.
                if order_stream.synchronize().is_ok() {
                    self.policy.release_hit(slot_idx);
                }
                Err(error.into())
            }
        }
    }

    /// Releases a `Hit` lease on an error/cleanup path after streams were drained.
    pub(crate) fn release_hit_after_sync(&mut self, mut lease: VramHitLease) {
        let slot_idx = lease.slot_idx;
        drop(lease.take_slot());
        self.policy.release_hit(slot_idx);
    }

    pub(crate) fn summary_json(&self, stats: VramCacheStats) -> serde_json::Value {
        serde_json::json!({
            "enabled": self.is_enabled(),
            "vram_cache_slots": self.max_slots(),
            "allocated_slots": self.allocated_slots(),
            "resident_slots": self.resident_slots(),
            "vram_hits": stats.hits,
            "vram_misses": stats.misses,
            "vram_hit_rate": stats.hit_rate(),
            "vram_fills": stats.fills,
            "vram_evictions": stats.evictions,
            "vram_bypasses": stats.bypasses,
            "vram_aborted_fills": stats.aborted_fills,
            "vram_bytes": self.vram_bytes(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLASH_EXPERT_VRAM_SLOT_BYTES: usize = 13_369_344;

    fn key(layer: u16, expert: u16) -> ExpertCacheKey {
        ExpertCacheKey::new(layer, expert)
    }

    fn access_complete(
        policy: &mut VramExpertCachePolicy,
        k: ExpertCacheKey,
        mode: VramAccessMode,
        can_alloc: bool,
    ) -> PolicyDecision {
        let decision = policy.prepare_access(k, mode, can_alloc);
        match decision {
            PolicyDecision::Hit { slot_idx } => policy.release_hit(slot_idx),
            PolicyDecision::AdmitAlloc { slot_idx } | PolicyDecision::AdmitReuse { slot_idx } => {
                policy.commit_fill(slot_idx);
            }
            PolicyDecision::Bypass => {}
        }
        policy.assert_invariants();
        decision
    }

    #[test]
    fn module_b_policy_promotion_and_tinylfu_rejects_cold_experts() {
        // max_slots = 4 -> probation_cap = 1, protected_cap = 3.
        let mut policy = VramExpertCachePolicy::new(43, 256, 4);

        // Fill all 4 slots into Probation.
        for e in 0..4_u16 {
            let d = access_complete(&mut policy, key(0, e), VramAccessMode::Decode, true);
            assert!(matches!(d, PolicyDecision::AdmitAlloc { .. }));
        }
        assert_eq!(policy.allocated_slots(), 4);
        assert_eq!(policy.probation_len(), 4);
        assert_eq!(policy.protected_len(), 0);

        // Hit experts 0, 1, 2 twice each -> promote all 3 to Protected with freq >= 3.
        for _ in 0..2 {
            for e in 0..3_u16 {
                let d = access_complete(&mut policy, key(0, e), VramAccessMode::Decode, true);
                assert!(matches!(d, PolicyDecision::Hit { .. }));
            }
        }
        assert_eq!(policy.protected_len(), 3);
        assert_eq!(policy.probation_len(), 1);
        assert!(policy.lookup_resident_slot(key(0, 3)).is_some());

        // Hit expert 3 -> promotes expert 3 to Protected and demotes Protected LRU (expert 0, freq=3) to Probation!
        let d = access_complete(&mut policy, key(0, 3), VramAccessMode::Decode, true);
        assert!(matches!(d, PolicyDecision::Hit { .. }));
        assert_eq!(policy.protected_len(), 3);
        assert_eq!(policy.probation_len(), 1);
        let slot0 = policy.lookup_resident_slot(key(0, 0)).unwrap();
        assert!(matches!(
            policy.slot_state(slot0),
            Some(SlotState::Resident {
                tier: CacheTier::Probation,
                ..
            })
        ));
        assert_eq!(policy.frequency(key(0, 0)), 3);

        // Cold one-hit expert 99 arrives (freq=1 < victim freq=3): TinyLFU MUST reject (Bypass)!
        let d_cold = access_complete(&mut policy, key(0, 99), VramAccessMode::Decode, true);
        assert_eq!(d_cold, PolicyDecision::Bypass);
        assert!(policy.lookup_resident_slot(key(0, 0)).is_some());
        assert!(policy.lookup_resident_slot(key(0, 99)).is_none());

        // Second arrival of expert 99 (freq=2 < 3): still rejected.
        let d_cold2 = access_complete(&mut policy, key(0, 99), VramAccessMode::Decode, true);
        assert_eq!(d_cold2, PolicyDecision::Bypass);

        // Third arrival of expert 99 (freq=3 >= victim freq=3): now admitted, evicting expert 0.
        let d_admit = access_complete(&mut policy, key(0, 99), VramAccessMode::Decode, true);
        assert_eq!(d_admit, PolicyDecision::AdmitReuse { slot_idx: slot0 });
        assert!(policy.lookup_resident_slot(key(0, 99)).is_some());
        assert!(policy.lookup_resident_slot(key(0, 0)).is_none());
        assert_eq!(policy.stats().evictions, 1);

        // Now victim in Probation is expert 99 (freq=3). Wait: if a Probation victim has freq == 1,
        // verify it IS replaceable by a fresh freq == 1 expert.
        let mut p2 = VramExpertCachePolicy::new(43, 256, 2); // prob=1, prot=1
        access_complete(&mut p2, key(1, 0), VramAccessMode::Decode, true);
        access_complete(&mut p2, key(1, 1), VramAccessMode::Decode, true);
        // Both in Probation with freq=1; expert 2 (freq=1) replaces Probation LRU (expert 0).
        let rep = access_complete(&mut p2, key(1, 2), VramAccessMode::Decode, true);
        assert!(matches!(rep, PolicyDecision::AdmitReuse { .. }));
        assert!(p2.lookup_resident_slot(key(1, 2)).is_some());
        assert!(p2.lookup_resident_slot(key(1, 0)).is_none());
    }

    #[test]
    fn module_b_policy_43_layer_sweep_anti_thrashing() {
        // Cache smaller than 1 full 43-layer token sweep (258 experts/step):
        // max_slots = 100 -> probation_cap = 25, protected_cap = 75.
        // Working set: 60 recurring hot experts across 43 layers + 198 unique cold
        // scan experts per token. Naive LRU thrashes to 0% hits; 2Q/LFRU+TinyLFU
        // must keep all 60 hot experts pinned in Protected with ~100% hit rate.
        let mut policy = VramExpertCachePolicy::new(43, 256, 100);
        let hot_keys: Vec<ExpertCacheKey> = (0..60_u16).map(|i| key(i % 43, i / 43)).collect();

        // Warmup 2 passes on the 60 hot experts so they promote to Protected (freq >= 2).
        for _ in 0..2 {
            for &hk in &hot_keys {
                access_complete(&mut policy, hk, VramAccessMode::Decode, true);
            }
        }
        assert_eq!(policy.protected_len(), 60);

        // Run 8 full 43-layer sweeps where each sweep visits all 60 hot experts
        // plus 198 distinct one-hit cold experts (1,584 cold scan items total).
        let mut hot_hits = 0_usize;
        let mut hot_total = 0_usize;
        for sweep in 0..8_u16 {
            for layer in 0..43_u16 {
                // Visit any hot experts belonging to this layer.
                for &hk in hot_keys.iter().filter(|k| k.layer == layer) {
                    let d = access_complete(&mut policy, hk, VramAccessMode::Decode, true);
                    hot_total += 1;
                    if matches!(d, PolicyDecision::Hit { .. }) {
                        hot_hits += 1;
                    }
                }
                // Flood 5 cold experts in this layer (different every sweep, distinct from hot).
                for c in 0..5_u16 {
                    let cold_expert = 10 + sweep * 5 + c;
                    access_complete(
                        &mut policy,
                        key(layer, cold_expert),
                        VramAccessMode::Decode,
                        true,
                    );
                }
            }
        }
        assert_eq!(
            hot_hits, hot_total,
            "hot experts must survive 43-layer cold scans without thrashing"
        );
        for &hk in &hot_keys {
            assert!(policy.lookup_resident_slot(hk).is_some());
        }
    }

    #[test]
    fn module_b_policy_prefill_protects_hot_set_without_decay_or_bypass_pollution() {
        // decay_period = 64 exceeds the 20-access Decode warmup (no unintended warmup
        // decay) while staying far below the 200-access BatchedPrefill hammer (>3x period),
        // so any unintended Prefill decay would immediately halve Protected frequencies.
        let mut policy = VramExpertCachePolicy::with_decay_period(43, 256, 8, 64);

        // Warm 6 hot decode experts into Protected (freq = 3 each).
        for e in 0..6_u16 {
            for _ in 0..3 {
                access_complete(&mut policy, key(0, e), VramAccessMode::Decode, true);
            }
        }
        // Fill remaining 2 slots into Probation (freq = 1 each).
        access_complete(&mut policy, key(0, 10), VramAccessMode::Decode, true);
        access_complete(&mut policy, key(0, 11), VramAccessMode::Decode, true);
        assert_eq!(policy.protected_len(), 6);
        assert_eq!(policy.probation_len(), 2);
        let prot_freqs_before: Vec<u16> = (0..6_u16).map(|e| policy.frequency(key(0, e))).collect();
        assert_eq!(prot_freqs_before, vec![3; 6]);

        // Prefill with batch_tokens = 1 must Bypass WITHOUT polluting freq.
        let d1 = access_complete(
            &mut policy,
            key(1, 50),
            VramAccessMode::BatchedPrefill { batch_tokens: 1 },
            true,
        );
        assert_eq!(d1, PolicyDecision::Bypass);
        assert_eq!(policy.frequency(key(1, 50)), 0);

        // Prefill with batch_tokens = 8 gives candidate_freq = 2 > Probation victim (1)
        // -> replaces Probation, NEVER Protected.
        let d2 = access_complete(
            &mut policy,
            key(1, 51),
            VramAccessMode::BatchedPrefill { batch_tokens: 8 },
            true,
        );
        assert!(matches!(d2, PolicyDecision::AdmitReuse { .. }));
        assert_eq!(policy.frequency(key(1, 51)), 2);

        // Hammer 200 heavy batched-prefill experts (>3x decay_period).
        // Protected set MUST survive with ZERO frequency decay, and bypassed prefill
        // keys MUST NOT pollute the frequency table.
        let mut bypassed_key = None;
        for e in 56..256_u16 {
            let d = access_complete(
                &mut policy,
                key(2, e),
                VramAccessMode::BatchedPrefill { batch_tokens: 16 },
                true,
            );
            if d == PolicyDecision::Bypass && bypassed_key.is_none() {
                bypassed_key = Some(key(2, e));
            }
        }
        let bypassed_key =
            bypassed_key.expect("expected prefill bypasses once Probation has freq=2");
        assert_eq!(
            policy.frequency(bypassed_key),
            0,
            "bypassed BatchedPrefill access must not pollute frequency table"
        );
        assert_eq!(policy.protected_len(), 6);
        for (e, &expected_freq) in prot_freqs_before.iter().enumerate() {
            let k = key(0, e as u16);
            assert!(
                policy.lookup_resident_slot(k).is_some(),
                "BatchedPrefill must never evict Protected expert {e}"
            );
            assert_eq!(
                policy.frequency(k),
                expected_freq,
                "BatchedPrefill must not decay Protected expert {e} frequency"
            );
        }
    }

    #[test]
    fn module_b_policy_frequency_decay_adapts_working_set() {
        // Short decay period (12 accesses) so we can verify adaptation cleanly.
        let mut policy = VramExpertCachePolicy::with_decay_period(43, 256, 4, 12);

        // Working set A: experts 0..4 hammered to high frequency.
        for _ in 0..4 {
            for e in 0..4_u16 {
                access_complete(&mut policy, key(0, e), VramAccessMode::Decode, true);
            }
        }
        let freq_a_before = policy.frequency(key(0, 0));
        assert!(freq_a_before >= 2);

        // Switch topic to working set B (experts 10..14). Repeated accesses decay A
        // until B overtakes A and claims the cache slots.
        for _ in 0..20 {
            for e in 10..14_u16 {
                access_complete(&mut policy, key(0, e), VramAccessMode::Decode, true);
            }
        }
        let b_resident = (10..14_u16)
            .filter(|&e| policy.lookup_resident_slot(key(0, e)).is_some())
            .count();
        assert_eq!(
            b_resident, 4,
            "new working set B must displace decayed set A after frequency halving"
        );
        assert!(policy.frequency(key(0, 0)) < freq_a_before);
    }

    #[test]
    fn module_b_policy_hit_never_probes_vram_and_unified_disabled_stats() {
        // Unified no-op Bypass for max_slots == 0 and out-of-range keys.
        let mut disabled = VramExpertCachePolicy::new(43, 256, 0);
        assert_eq!(
            disabled.prepare_access(key(0, 0), VramAccessMode::Decode, true),
            PolicyDecision::Bypass
        );
        assert_eq!(disabled.stats(), VramCacheStats::default());

        let mut policy = VramExpertCachePolicy::new(43, 256, 4);
        assert_eq!(
            policy.prepare_access(key(99, 0), VramAccessMode::Decode, true),
            PolicyDecision::Bypass
        );
        assert_eq!(policy.stats(), VramCacheStats::default());

        // Populate 1 slot while allocated_slots (1) < max_slots (4).
        let mut probes = 0_usize;
        let d_alloc = policy.prepare_access_with(key(0, 1), VramAccessMode::Decode, || {
            probes += 1;
            true
        });
        let slot0 = match d_alloc {
            PolicyDecision::AdmitAlloc { slot_idx } => slot_idx,
            other => panic!("expected AdmitAlloc, got {other:?}"),
        };
        assert_eq!(probes, 1);

        // Duplicate Filling key MUST NOT invoke VRAM probe.
        assert_eq!(
            policy.prepare_access_with(key(0, 1), VramAccessMode::Decode, || {
                probes += 1;
                true
            }),
            PolicyDecision::Bypass
        );
        assert_eq!(probes, 1);

        // Commit and Hit while allocated_slots < max_slots: MUST NOT probe VRAM!
        policy.commit_fill(slot0);
        let hit = policy.prepare_access_with(key(0, 1), VramAccessMode::Decode, || {
            probes += 1;
            true
        });
        assert_eq!(hit, PolicyDecision::Hit { slot_idx: slot0 });
        assert_eq!(probes, 1, "Hit must never invoke live VRAM headroom probe");
        policy.release_hit(slot0);

        // Abort a fill -> free_slots == 1 -> next miss reuses free slot with 0 VRAM probes.
        let d2 = policy.prepare_access_with(key(0, 2), VramAccessMode::Decode, || {
            probes += 1;
            true
        });
        let slot1 = match d2 {
            PolicyDecision::AdmitAlloc { slot_idx } => slot_idx,
            other => panic!("expected AdmitAlloc, got {other:?}"),
        };
        assert_eq!(probes, 2);
        policy.abort_fill(slot1);
        let d3 = policy.prepare_access_with(key(0, 3), VramAccessMode::Decode, || {
            probes += 1;
            true
        });
        assert_eq!(d3, PolicyDecision::AdmitReuse { slot_idx: slot1 });
        assert_eq!(probes, 2, "free_slots reuse must not probe VRAM");
        policy.commit_fill(slot1);

        // When can_alloc = false, stops allocating; cancel_failed_alloc clamps max_slots.
        let d4 = access_complete(&mut policy, key(0, 4), VramAccessMode::Decode, false);
        assert_eq!(policy.allocated_slots(), 2);
        assert!(matches!(
            d4,
            PolicyDecision::AdmitReuse { .. } | PolicyDecision::Bypass
        ));
        let d5 = policy.prepare_access(key(0, 5), VramAccessMode::Decode, true);
        let new_slot = match d5 {
            PolicyDecision::AdmitAlloc { slot_idx } => slot_idx,
            other => panic!("expected AdmitAlloc, got {other:?}"),
        };
        policy.cancel_failed_alloc(new_slot);
        assert_eq!(policy.allocated_slots(), 2);
        assert_eq!(policy.max_slots(), 2);
        policy.assert_invariants();
    }

    #[test]
    fn module_b_policy_pin_protection_and_abort_poison_free() {
        let mut policy = VramExpertCachePolicy::new(43, 256, 4);
        for e in 0..4_u16 {
            access_complete(&mut policy, key(0, e), VramAccessMode::Decode, true);
        }
        // Pin all 4 slots: any miss MUST Bypass (0 evictions).
        let mut pinned_slots = Vec::new();
        for e in 0..4_u16 {
            match policy.prepare_access(key(0, e), VramAccessMode::Decode, true) {
                PolicyDecision::Hit { slot_idx } => pinned_slots.push(slot_idx),
                other => panic!("expected Hit for resident expert {e}, got {other:?}"),
            }
        }
        assert_eq!(
            policy.prepare_access(key(0, 99), VramAccessMode::Decode, true),
            PolicyDecision::Bypass
        );
        assert_eq!(policy.stats().evictions, 0);

        // Release only the first pin; next admitted fill MUST evict that exact slot,
        // and aborting it must leave the index poison-free and reclaim it to free_slots.
        let unpinned = pinned_slots.remove(0);
        policy.release_hit(unpinned);
        let mut evicted_slot = None;
        for _ in 0..4 {
            if let PolicyDecision::AdmitReuse { slot_idx } =
                policy.prepare_access(key(0, 99), VramAccessMode::Decode, true)
            {
                assert_eq!(slot_idx, unpinned, "must evict only the unpinned slot");
                evicted_slot = Some(slot_idx);
                break;
            }
        }
        let evicted_slot = evicted_slot.expect("expected unpinned slot eviction");
        policy.abort_fill(evicted_slot);
        assert!(policy.lookup_resident_slot(key(0, 99)).is_none());
        assert_eq!(policy.free_slots_len(), 1);
        assert_eq!(policy.stats().aborted_fills, 1);

        let reclaimed = policy.prepare_access(key(0, 100), VramAccessMode::Decode, true);
        assert_eq!(
            reclaimed,
            PolicyDecision::AdmitReuse {
                slot_idx: evicted_slot
            }
        );
        policy.commit_fill(evicted_slot);
        assert_eq!(policy.lookup_resident_slot(key(0, 100)), Some(evicted_slot));
        for s in pinned_slots {
            policy.release_hit(s);
        }
        policy.assert_invariants();
    }

    #[test]
    fn module_b_gpu_vram_cache_slot_bit_exact_and_cross_stream() {
        let context = CudaContext::new(0).expect("create CUDA context");
        let main_stream = context.default_stream();
        let stream_a = context.new_stream().expect("create stream A");
        let stream_b = context.new_stream().expect("create stream B");
        let module = kernels::load(&context).expect("load embedded Rust PTX");
        let spec = &v4_spec::FLASH_0731;
        assert_eq!(
            routed_expert_vram_slot_bytes(spec),
            FLASH_EXPERT_VRAM_SLOT_BYTES
        );
        let [w1_b, w1s_b, w2_b, w2s_b, w3_b, w3s_b] = routed_lane_bytes(spec);

        let make_lane = |seed: u8| -> RoutedReadLane {
            let mut lane = RoutedReadLane::new(&context, spec).expect("alloc pinned lane");
            let gen_weights = |len: usize, salt: u8| -> Vec<u8> {
                (0..len)
                    .map(|i| {
                        ((i.wrapping_mul(31) ^ (usize::from(seed) * 17) ^ (usize::from(salt) * 13))
                            & 0xff) as u8
                    })
                    .collect()
            };
            let gen_scales = |len: usize, salt: u8| -> Vec<u8> {
                (0..len)
                    .map(|i| {
                        124_u8 + ((i.wrapping_add(usize::from(seed) + usize::from(salt))) % 5) as u8
                    })
                    .collect()
            };
            let w1 = gen_weights(w1_b, 1);
            let w1s = gen_scales(w1s_b, 2);
            let w2 = gen_weights(w2_b, 3);
            let w2s = gen_scales(w2s_b, 4);
            let w3 = gen_weights(w3_b, 5);
            let w3s = gen_scales(w3s_b, 6);
            lane.fill_from_parts_for_test(&w1, &w1s, &w2, &w2s, &w3, &w3s);
            lane
        };

        let lane0 = make_lane(1);
        let lane1 = make_lane(2);
        let lane2 = make_lane(3);

        // Prepare quantized FP8 input activations for 2 rows on main_stream.
        let mut bf16_rows = Vec::with_capacity(2 * spec.hidden);
        for row in 0..2_usize {
            for col in 0..spec.hidden {
                let v = (((row * 97 + col * 13) % 63) as f32 - 31.0) * 0.031_25;
                bf16_rows.push(v4_router::f32_to_bf16_rne(v));
            }
        }
        let row0_bf16 = DeviceBuffer::from_host(&main_stream, &bf16_rows[..spec.hidden])
            .expect("upload row0 bf16");
        let mut row0_fp8 = DeviceBuffer::<u8>::zeroed(&main_stream, spec.hidden).unwrap();
        let mut row0_scales =
            DeviceBuffer::<u8>::zeroed(&main_stream, spec.hidden / v4_state::FP8_BLOCK).unwrap();
        launch_v4_activation_quantize_raw(
            &module,
            &main_stream,
            &row0_bf16,
            &mut row0_fp8,
            &mut row0_scales,
        )
        .unwrap();
        let input_ready = context.new_event(None).unwrap();
        input_ready.record(&main_stream).unwrap();

        let mut slot_ref = ExpertSlot::new_empty_for(spec, &context, &module, &stream_a).unwrap();
        let mut slot_a = ExpertSlot::new_empty_for(spec, &context, &module, &stream_a).unwrap();
        let mut slot_b = ExpertSlot::new_empty_for(spec, &context, &module, &stream_b).unwrap();

        let route_weight = 0.75_f32;
        let run_baseline = |slot_ref: &mut ExpertSlot<'_>, lane: &RoutedReadLane| -> Vec<u32> {
            slot_ref.upload_lane_async(lane).unwrap();
            slot_ref
                .execute_prequantized_device_no_d2h(
                    &row0_fp8,
                    &row0_scales,
                    &input_ready,
                    route_weight,
                )
                .unwrap();
            slot_ref.complete.synchronize().unwrap();
            slot_ref
                .output
                .to_host_vec(&slot_ref.stream)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };

        let ref0 = run_baseline(&mut slot_ref, &lane0);
        let ref1 = run_baseline(&mut slot_ref, &lane1);
        let ref2 = run_baseline(&mut slot_ref, &lane2);
        assert_ne!(ref0, ref1);
        assert_ne!(ref1, ref2);

        // Device capture buffers so Steps 1-4 run genuinely asynchronously across
        // stream_a and stream_b with ZERO intermediate `to_host_vec` / host syncs!
        let mut out0_dev = DeviceBuffer::<f32>::zeroed(&stream_a, spec.hidden).unwrap();
        let mut out0_hit_dev = DeviceBuffer::<f32>::zeroed(&stream_b, spec.hidden).unwrap();
        let mut out0_conc_a_dev = DeviceBuffer::<f32>::zeroed(&stream_a, spec.hidden).unwrap();
        let mut out0_conc_b_dev = DeviceBuffer::<f32>::zeroed(&stream_b, spec.hidden).unwrap();
        let mut out1_dev = DeviceBuffer::<f32>::zeroed(&stream_b, spec.hidden).unwrap();
        let mut out2_dev = DeviceBuffer::<f32>::zeroed(&stream_a, spec.hidden).unwrap();
        stream_a.synchronize().unwrap();
        stream_b.synchronize().unwrap();

        let run_and_capture = |slot: &mut ExpertSlot<'_>,
                               weights: ExpertDeviceWeightsRef<'_>,
                               dst: &mut DeviceBuffer<f32>| {
            slot.execute_prequantized_device_no_d2h_with_weights(
                &row0_fp8,
                &row0_scales,
                &input_ready,
                route_weight,
                weights,
            )
            .unwrap();
            dst.copy_from_device_async(&slot.output, &slot.stream)
                .unwrap();
        };

        // Create a real GPU VramRoutedExpertCache with 2 physical slots (25.5 MiB).
        let mut cache = VramRoutedExpertCache::new(&context, spec, 2, 0, 0, Some(2));
        assert_eq!(cache.max_slots(), 2);

        // 1. Fill expert 0 on stream_a (NO host sync after commit!).
        let mut fill0 = match cache.prepare_access(0, 0, VramAccessMode::Decode, &stream_a) {
            VramPreparedAccess::AdmitFill(lease) => lease,
            _ => panic!("expected AdmitFill for expert 0"),
        };
        assert_eq!(cache.vram_probe_count(), 1);
        slot_a.stream.wait(fill0.last_use_event()).unwrap();
        assert_eq!(fill0.slot_mut().num_bytes(), FLASH_EXPERT_VRAM_SLOT_BYTES);
        slot_a
            .upload_lane_async_into(&lane0, fill0.slot_mut())
            .unwrap();
        run_and_capture(&mut slot_a, fill0.weights_ref(), &mut out0_dev);
        cache.commit_fill(fill0, &slot_a.stream).unwrap();

        // 2. Immediately Hit expert 0 on stream_b while allocated_slots (1) < max_slots (2):
        // MUST trigger 0 live VRAM probes AND order cross-stream via `hit0.last_use_event()`.
        let probes_before_hit = cache.vram_probe_count();
        let hit0 = match cache.prepare_access(0, 0, VramAccessMode::Decode, &stream_b) {
            VramPreparedAccess::Hit(lease) => lease,
            _ => panic!("expected Hit for expert 0"),
        };
        assert_eq!(
            cache.vram_probe_count(),
            probes_before_hit,
            "VRAM Hit must never call cuMemGetInfo_v2 even when allocated_slots < max_slots"
        );
        slot_b.stream.wait(hit0.last_use_event()).unwrap();
        run_and_capture(&mut slot_b, hit0.weights_ref(), &mut out0_hit_dev);
        cache.release_hit(hit0, &slot_b.stream).unwrap();

        // 2b. Concurrent multi-stream Hits (`pins == 2`) on stream_a and stream_b,
        // exercising `last_use_event` chaining on release.
        let hit_a = match cache.prepare_access(0, 0, VramAccessMode::Decode, &stream_a) {
            VramPreparedAccess::Hit(lease) => lease,
            _ => panic!("expected concurrent Hit A"),
        };
        let hit_b = match cache.prepare_access(0, 0, VramAccessMode::Decode, &stream_b) {
            VramPreparedAccess::Hit(lease) => lease,
            _ => panic!("expected concurrent Hit B"),
        };
        slot_a.stream.wait(hit_a.last_use_event()).unwrap();
        run_and_capture(&mut slot_a, hit_a.weights_ref(), &mut out0_conc_a_dev);
        slot_b.stream.wait(hit_b.last_use_event()).unwrap();
        run_and_capture(&mut slot_b, hit_b.weights_ref(), &mut out0_conc_b_dev);
        cache.release_hit(hit_a, &slot_a.stream).unwrap();
        cache.release_hit(hit_b, &slot_b.stream).unwrap();

        // 3. Fill expert 1 on stream_b (NO host sync!).
        let mut fill1 = match cache.prepare_access(0, 1, VramAccessMode::Decode, &stream_b) {
            VramPreparedAccess::AdmitFill(lease) => lease,
            _ => panic!("expected AdmitFill for expert 1"),
        };
        slot_b.stream.wait(fill1.last_use_event()).unwrap();
        slot_b
            .upload_lane_async_into(&lane1, fill1.slot_mut())
            .unwrap();
        run_and_capture(&mut slot_b, fill1.weights_ref(), &mut out1_dev);
        cache.commit_fill(fill1, &slot_b.stream).unwrap();
        assert_eq!(cache.allocated_slots(), 2);
        assert_eq!(cache.vram_bytes(), 2 * FLASH_EXPERT_VRAM_SLOT_BYTES);

        // 4. Immediately evict Probation expert 1 on stream_a with NO host sync between
        // Step 3 and Step 4: relies purely on `slot_a.stream.wait(fill2.last_use_event())`!
        let mut fill2 = match cache.prepare_access(0, 2, VramAccessMode::Decode, &stream_a) {
            VramPreparedAccess::AdmitFill(lease) => lease,
            _ => panic!("expected AdmitFill evicting Probation expert 1"),
        };
        slot_a.stream.wait(fill2.last_use_event()).unwrap();
        slot_a
            .upload_lane_async_into(&lane2, fill2.slot_mut())
            .unwrap();
        run_and_capture(&mut slot_a, fill2.weights_ref(), &mut out2_dev);
        cache.commit_fill(fill2, &slot_a.stream).unwrap();
        assert_eq!(cache.stats().evictions, 1);

        // Now synchronize once at the end and verify every single async cross-stream result!
        let to_bits = |buf: &DeviceBuffer<f32>, s: &CudaStream| -> Vec<u32> {
            buf.to_host_vec(s)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };
        assert_eq!(to_bits(&out0_dev, &slot_a.stream), ref0);
        assert_eq!(to_bits(&out0_hit_dev, &slot_b.stream), ref0);
        assert_eq!(to_bits(&out0_conc_a_dev, &slot_a.stream), ref0);
        assert_eq!(to_bits(&out0_conc_b_dev, &slot_b.stream), ref0);
        assert_eq!(to_bits(&out1_dev, &slot_b.stream), ref1);
        assert_eq!(to_bits(&out2_dev, &slot_a.stream), ref2);

        // 5. Batched prefill scatter parity on VRAM Hit (zero H2D, h2d_ms == 0.0).
        let chunk_bf16 = DeviceBuffer::from_host(&main_stream, &bf16_rows).unwrap();
        let mut chunk_fp8 = DeviceBuffer::<u8>::zeroed(&main_stream, 2 * spec.hidden).unwrap();
        let mut chunk_scales =
            DeviceBuffer::<u8>::zeroed(&main_stream, 2 * spec.hidden / v4_state::FP8_BLOCK)
                .unwrap();
        launch_v4_activation_quantize_raw(
            &module,
            &main_stream,
            &chunk_bf16,
            &mut chunk_fp8,
            &mut chunk_scales,
        )
        .unwrap();
        let ref_dest = DeviceBuffer::<f32>::zeroed(&main_stream, 2 * spec.hidden).unwrap();
        let cache_dest = DeviceBuffer::<f32>::zeroed(&main_stream, 2 * spec.hidden).unwrap();
        let chunk_ready = context.new_event(None).unwrap();
        chunk_ready.record(&main_stream).unwrap();
        let row_bytes = (spec.hidden * std::mem::size_of::<f32>()) as u64;
        let ref_ptrs = [ref_dest.cu_deviceptr(), ref_dest.cu_deviceptr() + row_bytes];
        let cache_ptrs = [
            cache_dest.cu_deviceptr(),
            cache_dest.cu_deviceptr() + row_bytes,
        ];
        let batch_weights = [0.6_f32, 0.4_f32];

        slot_ref.upload_lane_async(&lane0).unwrap();
        slot_ref
            .execute_batched_prequantized_scatter(
                &chunk_fp8,
                &chunk_scales,
                &chunk_ready,
                &[0, 1],
                &batch_weights,
                &ref_ptrs,
            )
            .unwrap();

        let hit0_batch = match cache.prepare_access(
            0,
            0,
            VramAccessMode::BatchedPrefill { batch_tokens: 2 },
            &slot_b.stream,
        ) {
            VramPreparedAccess::Hit(lease) => lease,
            _ => panic!("expected Hit for Protected expert 0 in BatchedPrefill"),
        };
        slot_b.stream.wait(hit0_batch.last_use_event()).unwrap();
        let (_, hit_h2d_ms) = slot_b
            .execute_batched_prequantized_scatter_with_weights(
                &chunk_fp8,
                &chunk_scales,
                &chunk_ready,
                &[0, 1],
                &batch_weights,
                &cache_ptrs,
                hit0_batch.weights_ref(),
                false,
            )
            .unwrap();
        assert_eq!(hit_h2d_ms, 0.0, "VRAM Hit must report 0.0 H2D ms");
        cache.release_hit(hit0_batch, &slot_b.stream).unwrap();

        assert_eq!(
            to_bits(&cache_dest, &main_stream),
            to_bits(&ref_dest, &main_stream),
            "Batched prefill scatter on VRAM Hit must be 100% bit-exact"
        );

        // 6. Abort fill on a real GPU slot orders stream event and reclaims storage cleanly.
        let fill_abort = match cache.prepare_access(0, 3, VramAccessMode::Decode, &slot_a.stream) {
            VramPreparedAccess::AdmitFill(lease) => lease,
            _ => panic!("expected AdmitFill for expert 3"),
        };
        cache.abort_fill(fill_abort, &slot_a.stream).unwrap();
        assert_eq!(cache.allocated_slots(), 2);
        assert_eq!(cache.stats().aborted_fills, 1);

        // 7. Exhausted VRAM headroom stops probing `cuMemGetInfo_v2()` on subsequent misses
        // until `refresh_max_slots_from_live_vram` resets it.
        let mut tight = VramRoutedExpertCache::new(&context, spec, 4, usize::MAX / 2, 0, Some(4));
        assert!(matches!(
            tight.prepare_access(0, 10, VramAccessMode::Decode, &main_stream),
            VramPreparedAccess::Bypass
        ));
        assert_eq!(tight.vram_probe_count(), 1);
        for eid in 11..16_u16 {
            assert!(matches!(
                tight.prepare_access(0, eid, VramAccessMode::Decode, &main_stream),
                VramPreparedAccess::Bypass
            ));
        }
        assert_eq!(
            tight.vram_probe_count(),
            1,
            "exhausted headroom must latch and stop probing cuMemGetInfo_v2 on subsequent misses"
        );
    }
}
