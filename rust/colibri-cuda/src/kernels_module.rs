#[cuda_module]
mod kernels {
    use super::*;

    // Direct libdevice FFI: candidate-only parity probe, never a model output.
    #[device]
    unsafe extern "C" {
        fn __nv_expf(value: f32) -> f32;
        fn __nv_log1pf(value: f32) -> f32;
        fn __nv_sqrtf(value: f32) -> f32;
        fn __nv_rsqrtf(value: f32) -> f32;
    }

    #[inline(always)]
    fn mhc_committed_rsqrt(value: f32) -> f32 {
        // SAFETY: libdevice `__nv_rsqrtf` is defined for every finite input;
        // the caller supplies RMSNorm's positive epsilon-shifted mean square.
        unsafe { __nv_rsqrtf(value) }
    }

    #[inline(always)]
    fn router_softplus(logit: f32, score_arm: u32) -> f32 {
        if score_arm != 0 {
            return if logit > 20.0 {
                logit
            } else {
                // SAFETY: finite router logits are valid libdevice inputs.
                unsafe { __nv_log1pf(__nv_expf(logit)) }
            };
        }
        if logit > 20.0 {
            logit
        } else if logit > 0.0 {
            logit + libm::log1pf(libm::expf(-logit))
        } else {
            libm::log1pf(libm::expf(logit))
        }
    }

    #[inline(always)]
    fn router_sqrtsoftplus(logit: f32, score_arm: u32) -> f32 {
        let softplus = router_softplus(logit, score_arm);
        if score_arm != 0 {
            router_accurate_sqrt(softplus)
        } else {
            sqrt_newton(softplus)
        }
    }

    /// Mirrors the positive-FP32 sqrt refinement emitted by the pinned
    /// official Flash SASS: rsqrt, two FTZ multiplies, then two FTZ FMAs.
    /// Softplus is mathematically positive; preserving zero/non-finite input
    /// avoids creating a spurious `sqrt.approx` fallback in this score path.
    #[inline(always)]
    fn router_accurate_sqrt(softplus: f32) -> f32 {
        if !(softplus > 0.0) || !softplus.is_finite() {
            return softplus;
        }
        // SAFETY: the guard proves a finite positive libdevice rsqrt input.
        let reciprocal = unsafe { __nv_rsqrtf(softplus) };
        let y = cuda_device::float::mul_rn_ftz_f32(softplus, reciprocal);
        let half = cuda_device::float::mul_rn_ftz_f32(reciprocal, 0.5);
        let error = cuda_device::float::fma_rn_ftz_f32(-y, y, softplus);
        cuda_device::float::fma_rn_ftz_f32(error, half, y)
    }

    fn bf16_to_f32(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    fn f32_to_bf16_rne(value: f32) -> u16 {
        let bits = value.to_bits();
        ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16
    }

    #[inline(always)]
    fn decode_fp4_nibble(nibble: u8) -> f32 {
        // Packed half-integer magnitudes [0,1,2,3,4,6,8,12] in a single u32 immediate
        // so NVPTX keeps decoding 100% in registers (0 bytes local stack frame).
        // Negating 0 produces 0 -> +0.0, preserving LUT[8] == +0.0 bit-exact.
        let idx = (nibble & 7) as u32;
        let half_units = ((0xC864_3210_u32 >> (idx << 2)) & 0x0f) as i32;
        let signed = if (nibble & 8) != 0 {
            -half_units
        } else {
            half_units
        };
        (signed as f32) * 0.5_f32
    }

    #[inline(always)]
    fn decode_fp4(byte: u8, pair: usize) -> f32 {
        let nibble = if pair == 0 { byte & 0x0f } else { byte >> 4 };
        decode_fp4_nibble(nibble)
    }

    #[inline(always)]
    fn decode_e4m3fn(bits: u8) -> f32 {
        let sign = ((bits & 0x80) as u32) << 24;
        let magnitude = bits & 0x7f;
        if magnitude == 0x7f {
            return f32::NAN;
        }
        let exponent = (magnitude >> 3) as u32;
        let mantissa = (magnitude & 7) as u32;
        if exponent == 0 {
            // Subnormals are mantissa * 2^-9 (= 1/512); ORing `sign` preserves
            // -0.0 (bits == 0x80) and every negative subnormal bit-exact with 0 local stack.
            let mag_bits = ((mantissa as f32) * (1.0_f32 / 512.0_f32)).to_bits();
            f32::from_bits(sign | mag_bits)
        } else {
            f32::from_bits(sign | ((exponent + 120) << 23) | (mantissa << 20))
        }
    }

    #[inline(always)]
    fn quantize_e4m3fn_bits(value: f32) -> u8 {
        let raw = value.to_bits();
        let sign = ((raw >> 24) & 0x80) as u8;
        let abs_bits = raw & 0x7fff_ffff;
        if abs_bits > 0x7f80_0000 {
            return sign;
        }
        if abs_bits >= 0x43e0_0000 {
            return sign | 0x7e;
        }
        let mag_bits = if abs_bits < 0x3c80_0000 {
            let mag = f32::from_bits(abs_bits);
            let scaled = cuda_device::float::mul_rn_f32(mag, 512.0);
            let rounded = cuda_device::float::add_rn_f32(scaled, 8_388_608.0);
            (rounded.to_bits().wrapping_sub(0x4b00_0000)) as u8
        } else {
            let shifted = abs_bits.wrapping_sub(120 << 23);
            let round_bias = 0x0007_ffff + ((shifted >> 20) & 1);
            ((shifted.wrapping_add(round_bias)) >> 20) as u8
        };
        sign | mag_bits
    }

    fn quantize_e4m3fn(value: f32) -> f32 {
        decode_e4m3fn(quantize_e4m3fn_bits(value))
    }

    #[kernel]
    pub fn e4m3fn_to_bf16(input: &[u8], mut output: DisjointSlice<u16>) {
        let index = thread::index_1d().get() as usize;
        if index < input.len() && index < output.len() {
            unsafe {
                *output.as_mut_ptr().add(index) = f32_to_bf16_rne(decode_e4m3fn(input[index]));
            }
        }
    }

    fn decode_e8m0fnu(bits: u8) -> f32 {
        match bits {
            0 => f32::from_bits(1 << 22),
            255 => f32::NAN,
            exponent => f32::from_bits((exponent as u32) << 23),
        }
    }

    fn encode_e8m0_power_of_two(value: f32) -> u8 {
        if value.to_bits() == 1 << 22 {
            0
        } else {
            ((value.to_bits() >> 23) & 0xff) as u8
        }
    }

    fn pow2_ceil(value: f32) -> f32 {
        let bits = value.to_bits();
        let exponent = ((bits >> 23) & 0xff) as i32 - 127;
        let has_fraction = bits & 0x007f_ffff != 0;
        f32::from_bits(((exponent + has_fraction as i32 + 127) as u32) << 23)
    }

    fn e2m1_even(value: f32) -> bool {
        matches!(
            value.abs().to_bits(),
            0 | 0x3f80_0000 | 0x4000_0000 | 0x4080_0000
        )
    }

    fn quantize_e2m1(value: f32) -> f32 {
        const LEVELS: [f32; 15] = [
            -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        ];
        let mut best = 0.0_f32;
        let mut distance = f32::INFINITY;
        for candidate in LEVELS {
            let candidate_distance = (value - candidate).abs();
            if candidate_distance < distance
                || (candidate_distance == distance && e2m1_even(candidate) && !e2m1_even(best))
            {
                best = candidate;
                distance = candidate_distance;
            }
        }
        best
    }

    fn sqrt_newton(value: f32) -> f32 {
        if value <= 0.0 {
            return 0.0;
        }
        let mut estimate = if value < 1.0 { 1.0 } else { value };
        for _ in 0..16 {
            estimate = 0.5 * (estimate + value / estimate);
        }
        estimate
    }

    fn pytorch_square_sum_bf16(input: &[u16], start: usize, width: usize) -> f32 {
        const LANES: usize = 8;
        const ILP: usize = 4;
        const LEVELS: usize = 4;
        const LEVEL_STEP: usize = 16;
        let groups = width / (LANES * ILP);
        let mut partials = [0.0_f32; LEVELS * ILP * LANES];
        let mut group = 0;

        while group + LEVEL_STEP <= groups {
            for _ in 0..LEVEL_STEP {
                for interleave in 0..ILP {
                    let source = start + (group * ILP + interleave) * LANES;
                    for lane in 0..LANES {
                        let value = bf16_to_f32(input[source + lane]);
                        partials[interleave * LANES + lane] += value * value;
                    }
                }
                group += 1;
            }
            for level in 1..LEVELS {
                for interleave in 0..ILP {
                    for lane in 0..LANES {
                        let destination = (level * ILP + interleave) * LANES + lane;
                        let source = ((level - 1) * ILP + interleave) * LANES + lane;
                        partials[destination] += partials[source];
                        partials[source] = 0.0;
                    }
                }
                if group & (15 << (level * 4)) != 0 {
                    break;
                }
            }
        }
        while group < groups {
            for interleave in 0..ILP {
                let source = start + (group * ILP + interleave) * LANES;
                for lane in 0..LANES {
                    let value = bf16_to_f32(input[source + lane]);
                    partials[interleave * LANES + lane] += value * value;
                }
            }
            group += 1;
        }
        for level in 1..LEVELS {
            for interleave in 0..ILP {
                for lane in 0..LANES {
                    partials[interleave * LANES + lane] +=
                        partials[(level * ILP + interleave) * LANES + lane];
                }
            }
        }
        for interleave in 1..ILP {
            for lane in 0..LANES {
                partials[lane] += partials[interleave * LANES + lane];
            }
        }
        let mut sum = 0.0_f32;
        for column in groups * LANES * ILP..width {
            let value = bf16_to_f32(input[start + column]);
            sum += value * value;
        }
        for lane in 0..LANES {
            sum += partials[lane];
        }
        sum
    }

    /// PyTorch 2.10+cu126's contiguous [1, 4096] RMSNorm square pass.  Keep
    /// this materialized: the official sm86 cubin rounds the BF16->FP32 square
    /// before its separate reduction kernel.
    #[kernel]
    pub fn rmsnorm_flash_square_bf16(input: &[u16], mut squares: DisjointSlice<f32>) {
        let index = thread::index_1d();
        let index_raw = index.get() as usize;
        if index_raw >= input.len() {
            return;
        }
        let Some(square) = squares.get_mut(index) else {
            return;
        };
        let value = bf16_to_f32(input[index_raw]);
        *square = cuda_device::float::mul_rn_f32(value, value);
    }

    /// Fixed Flash mHC reduction for one contiguous [4, 4096] row.  The
    /// square pass above is intentionally separate, matching the pinned
    /// PyTorch 2.10 reduction kernel's globally materialized FP32 input.
    #[kernel]
    pub fn mhc_flash_reduce_rsqrt_16384(
        squares: &[f32],
        mut rsqrt: DisjointSlice<f32>,
        mut debug: DisjointSlice<u32>,
    ) {
        const WIDTH: usize = 16_384;
        const FIELDS: usize = 5;
        static mut REDUCE: SharedArray<f32, 512> = SharedArray::UNINIT;

        let row = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let start = row * WIDTH;
        if start + WIDTH > squares.len()
            || row >= rsqrt.len()
            || !(debug.is_empty() || debug.len() == rsqrt.len() * FIELDS)
            || tid >= 512
        {
            return;
        }

        let base = start + tid * 4;
        let mut a0 = squares[base];
        let mut a1 = squares[base + 1];
        let mut a2 = squares[base + 2];
        let mut a3 = squares[base + 3];
        for k in 1..8 {
            let offset = 2_048 * k;
            a0 = cuda_device::float::add_rn_f32(a0, squares[base + offset]);
            a1 = cuda_device::float::add_rn_f32(a1, squares[base + offset + 1]);
            a2 = cuda_device::float::add_rn_f32(a2, squares[base + offset + 2]);
            a3 = cuda_device::float::add_rn_f32(a3, squares[base + offset + 3]);
        }
        let a01 = cuda_device::float::add_rn_f32(a0, a1);
        let a012 = cuda_device::float::add_rn_f32(a01, a2);
        unsafe { REDUCE[tid] = cuda_device::float::add_rn_f32(a012, a3) };
        thread::sync_threads();
        for offset in [256_usize, 128, 64, 32] {
            if tid < offset {
                unsafe {
                    REDUCE[tid] = cuda_device::float::add_rn_f32(REDUCE[tid], REDUCE[tid + offset]);
                }
            }
            thread::sync_threads();
        }

        if tid < 32 {
            let mut sum = unsafe { REDUCE[tid] };
            sum = cuda_device::float::add_rn_f32(sum, warp::shuffle_down_f32(sum, 16));
            sum = cuda_device::float::add_rn_f32(sum, warp::shuffle_down_f32(sum, 8));
            sum = cuda_device::float::add_rn_f32(sum, warp::shuffle_down_f32(sum, 4));
            sum = cuda_device::float::add_rn_f32(sum, warp::shuffle_down_f32(sum, 2));
            sum = cuda_device::float::add_rn_f32(sum, warp::shuffle_down_f32(sum, 1));
            if tid == 0 {
                let mean = cuda_device::float::mul_rn_f32(sum, 1.0 / WIDTH as f32);
                let mean_eps = cuda_device::float::add_rn_f32(mean, 1e-6);
                let current_newton = 1.0 / sqrt_newton(mean_eps);
                let libdevice_sqrt = 1.0 / core::f32::math::sqrt(mean_eps);
                let inv = mhc_committed_rsqrt(mean_eps);
                unsafe {
                    *rsqrt.as_mut_ptr().add(row) = inv;
                    if !debug.is_empty() {
                        let base = row * FIELDS;
                        *debug.as_mut_ptr().add(base) = sum.to_bits();
                        *debug.as_mut_ptr().add(base + 1) = mean_eps.to_bits();
                        *debug.as_mut_ptr().add(base + 2) = current_newton.to_bits();
                        *debug.as_mut_ptr().add(base + 3) = libdevice_sqrt.to_bits();
                        *debug.as_mut_ptr().add(base + 4) = inv.to_bits();
                    }
                }
            }
        }
    }

    /// Replay-only final HC head: the gate's four already-normalized raw dots
    /// are transformed with the official affine/sigmoid+epsilon expression,
    /// then collapsed in source order with explicit RN operations.  It is not
    /// wired into Flash production dispatch.
    #[kernel]
    pub fn flash_final_head_sigmoid_collapse4(
        input: &[u16],
        raw_dot: &[f32],
        rsqrt: &[f32],
        hc_scale: &[f32],
        hc_base: &[f32],
        mut pre: DisjointSlice<f32>,
        mut collapsed: DisjointSlice<u16>,
    ) {
        const HC: usize = 4;
        const HIDDEN: usize = 4_096;
        let column = thread::index_1d().get() as usize;
        if column >= HIDDEN
            || input.len() != HC * HIDDEN
            || raw_dot.len() != HC
            || rsqrt.len() != 1
            || hc_scale.len() != 1
            || hc_base.len() != HC
            || pre.len() != HC
            || collapsed.len() != HIDDEN
        {
            return;
        }
        let mut gate = [0.0_f32; HC];
        for copy in 0..HC {
            let scaled = cuda_device::float::mul_rn_f32(raw_dot[copy], rsqrt[0]);
            let affine = cuda_device::float::add_rn_f32(
                cuda_device::float::mul_rn_f32(scaled, hc_scale[0]),
                hc_base[copy],
            );
            // SAFETY: finite replay inputs and locked weights make expf's
            // domain valid; this is the pinned official sigmoid expression.
            gate[copy] = 1.0 / (1.0 + unsafe { __nv_expf(-affine) }) + 1e-6;
            if column < HC {
                unsafe { *pre.as_mut_ptr().add(column) = gate[column] };
            }
        }
        let product = |copy: usize| {
            cuda_device::float::mul_rn_f32(gate[copy], bf16_to_f32(input[copy * HIDDEN + column]))
        };
        let p0 = product(0);
        let p1 = product(1);
        let p2 = product(2);
        let p3 = product(3);
        let p01 = cuda_device::float::add_rn_f32(p0, p1);
        let p012 = cuda_device::float::add_rn_f32(p01, p2);
        let value = cuda_device::float::add_rn_f32(p012, p3);
        unsafe { *collapsed.as_mut_ptr().add(column) = f32_to_bf16_rne(value) };
    }

    /// Fixed Flash learned-router reduction recovered from the pinned PyTorch
    /// 2.10+cu126 sm86 cubin.  One 512-thread block owns one contiguous row.
    #[kernel]
    pub fn rmsnorm_flash_learned_4096_bf16(
        input: &[u16],
        norm: &[u16],
        squares: &[f32],
        mut output: DisjointSlice<u16>,
        mut trace: DisjointSlice<f32>,
    ) {
        const WIDTH: usize = 4_096;
        static mut REDUCE: SharedArray<f32, 512> = SharedArray::UNINIT;

        let row = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        let start = row * WIDTH;
        if norm.len() != WIDTH
            || start + WIDTH > input.len()
            || start + WIDTH > squares.len()
            || start + WIDTH > output.len()
            || tid >= 512
        {
            return;
        }

        let base = start + tid * 4;
        let upper = base + WIDTH / 2;
        let a0 = cuda_device::float::add_rn_f32(squares[base], squares[upper]);
        let a1 = cuda_device::float::add_rn_f32(squares[base + 1], squares[upper + 1]);
        let a2 = cuda_device::float::add_rn_f32(squares[base + 2], squares[upper + 2]);
        let a3 = cuda_device::float::add_rn_f32(squares[base + 3], squares[upper + 3]);
        let p01 = cuda_device::float::add_rn_f32(a0, a1);
        let p012 = cuda_device::float::add_rn_f32(p01, a2);
        let partial = cuda_device::float::add_rn_f32(p012, a3);
        unsafe { REDUCE[tid] = partial };
        thread::sync_threads();
        for offset in [256_usize, 128, 64, 32] {
            if tid < offset {
                unsafe {
                    REDUCE[tid] = cuda_device::float::add_rn_f32(REDUCE[tid], REDUCE[tid + offset]);
                }
            }
            thread::sync_threads();
        }

        if tid < 32 {
            let mut sum = unsafe { REDUCE[tid] };
            sum = cuda_device::float::add_rn_f32(sum, warp::shuffle_down_f32(sum, 16));
            sum = cuda_device::float::add_rn_f32(sum, warp::shuffle_down_f32(sum, 8));
            sum = cuda_device::float::add_rn_f32(sum, warp::shuffle_down_f32(sum, 4));
            sum = cuda_device::float::add_rn_f32(sum, warp::shuffle_down_f32(sum, 2));
            sum = cuda_device::float::add_rn_f32(sum, warp::shuffle_down_f32(sum, 1));
            if tid == 0 {
                let mean = cuda_device::float::mul_rn_f32(sum, 1.0 / WIDTH as f32);
                let inv = mhc_committed_rsqrt(cuda_device::float::add_rn_f32(mean, 1e-6));
                unsafe { REDUCE[0] = inv };
                if trace.len().is_multiple_of(3) && row < trace.len() / 3 {
                    let rows = trace.len() / 3;
                    unsafe {
                        *trace.as_mut_ptr().add(row) = sum;
                        *trace.as_mut_ptr().add(rows + row) = mean;
                        *trace.as_mut_ptr().add(rows * 2 + row) = inv;
                    }
                }
            }
        }
        thread::sync_threads();
        let inv = unsafe { REDUCE[0] };
        for column in (tid..WIDTH).step_by(512) {
            let normalized = f32::from_bits((input[start + column] as u32) << 16) * inv;
            let value = normalized * f32::from_bits((norm[column] as u32) << 16);
            let bits = value.to_bits();
            unsafe {
                *output.as_mut_ptr().add(start + column) =
                    ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16;
            }
        }
    }

    #[kernel]
    pub fn quantize_v4_activation(input: &[u16], mut output: DisjointSlice<f32>) {
        const BLOCK: usize = 128;
        let index = thread::index_1d();
        let output_index = index.get() as usize;
        let Some(destination) = output.get_mut(index) else {
            return;
        };
        if output_index >= input.len() {
            return;
        }
        let start = output_index / BLOCK * BLOCK;
        let mut amax = 0.0_f32;
        for offset in 0..BLOCK {
            let value = bf16_to_f32(input[start + offset]).abs();
            if value > amax {
                amax = value;
            }
        }
        let scale = pow2_ceil(if amax > 1e-4 { amax } else { 1e-4 } / 448.0);
        *destination = quantize_e4m3fn(bf16_to_f32(input[output_index]) / scale) * scale;
    }

    #[kernel]
    pub fn quantize_v4_activation_raw(
        input: &[u16],
        mut output: DisjointSlice<u8>,
        mut scales: DisjointSlice<u8>,
    ) {
        const BLOCK: usize = 128;
        let tid = thread::index_1d().get() as usize;
        let group = tid / 32;
        let lane = warp::lane_id() as usize;
        if input.is_empty()
            || input.len() % BLOCK != 0
            || output.len() != input.len()
            || scales.len() != input.len() / BLOCK
            || group >= scales.len()
        {
            return;
        }
        let start = group * BLOCK;
        let mut amax = 0.0_f32;
        let mut offset = lane;
        while offset < BLOCK {
            amax = amax.max(bf16_to_f32(input[start + offset]).abs());
            offset += 32;
        }
        amax = amax.max(warp::shuffle_xor_f32(amax, 16));
        amax = amax.max(warp::shuffle_xor_f32(amax, 8));
        amax = amax.max(warp::shuffle_xor_f32(amax, 4));
        amax = amax.max(warp::shuffle_xor_f32(amax, 2));
        amax = amax.max(warp::shuffle_xor_f32(amax, 1));
        let scale = pow2_ceil(amax.max(1e-4) / 448.0);
        // SAFETY: one complete warp owns a complete 128-value activation group;
        // lane 0 writes the group scale and each lane owns disjoint offsets.
        unsafe {
            if lane == 0 {
                *scales.as_mut_ptr().add(group) = encode_e8m0_power_of_two(scale);
            }
            let mut offset = lane;
            while offset < BLOCK {
                *output.as_mut_ptr().add(start + offset) =
                    quantize_e4m3fn_bits(bf16_to_f32(input[start + offset]) / scale);
                offset += 32;
            }
        }
    }

    #[kernel]
    pub fn quantize_v4_fp8_bf16(
        input: &[u16],
        mut output: DisjointSlice<u8>,
        mut scales: DisjointSlice<u8>,
        mut dequantized: DisjointSlice<u16>,
        row_width: u32,
        quantized_width: u32,
        block_size: u32,
    ) {
        let row_width = row_width as usize;
        let quantized_width = quantized_width as usize;
        let block_size = block_size as usize;
        let tid = thread::index_1d().get() as usize;
        let group = tid / 32;
        let lane = warp::lane_id() as usize;
        if row_width == 0
            || quantized_width == 0
            || block_size == 0
            || quantized_width > row_width
            || quantized_width % block_size != 0
            || input.len() % row_width != 0
            || group >= scales.len()
        {
            return;
        }
        let rows = input.len() / row_width;
        let groups_per_row = quantized_width / block_size;
        if scales.len() != rows * groups_per_row
            || (!output.is_empty() && output.len() != rows * quantized_width)
            || (!dequantized.is_empty() && dequantized.len() != input.len())
        {
            return;
        }
        let row = group / groups_per_row;
        let group_in_row = group % groups_per_row;
        let input_start = row * row_width + group_in_row * block_size;
        let output_start = group * block_size;
        let mut amax = 0.0_f32;
        let mut column = lane;
        while column < block_size {
            amax = amax.max(bf16_to_f32(input[input_start + column]).abs());
            column += 32;
        }
        amax = amax.max(warp::shuffle_xor_f32(amax, 16));
        amax = amax.max(warp::shuffle_xor_f32(amax, 8));
        amax = amax.max(warp::shuffle_xor_f32(amax, 4));
        amax = amax.max(warp::shuffle_xor_f32(amax, 2));
        amax = amax.max(warp::shuffle_xor_f32(amax, 1));
        let scale = pow2_ceil(amax.max(1e-4) / 448.0);
        // SAFETY: one complete warp owns one complete disjoint quantization group.
        unsafe {
            if lane == 0 {
                *scales.as_mut_ptr().add(group) = encode_e8m0_power_of_two(scale);
            }
            let mut column = lane;
            while column < block_size {
                let bits = quantize_e4m3fn_bits(bf16_to_f32(input[input_start + column]) / scale);
                if !output.is_empty() {
                    *output.as_mut_ptr().add(output_start + column) = bits;
                }
                if !dequantized.is_empty() {
                    *dequantized.as_mut_ptr().add(input_start + column) =
                        f32_to_bf16_rne(decode_e4m3fn(bits) * scale);
                }
                column += 32;
            }
        }
    }

    /// Correctness-first FP8 GEMV: one warp owns one output element and
    /// accumulates official 128-K scaled partials in K order.
    #[kernel]
    pub fn matvec_v4_fp8(
        input: &[u8],
        input_scales: &[u8],
        weight: &[u8],
        weight_scales: &[u8],
        mut output_f32: DisjointSlice<f32>,
        mut output_bf16: DisjointSlice<u16>,
        in_features: u32,
        out_features: u32,
        strict_k_order: bool,
    ) {
        const BLOCK: usize = 128;
        let thread_index = thread::index_1d().get() as usize;
        let output_index = thread_index / 32;
        let lane = warp::lane_id() as usize;
        let in_features = in_features as usize;
        let out_features = out_features as usize;
        if in_features == 0 || in_features % BLOCK != 0 || out_features == 0 {
            return;
        }
        let blocks = in_features / BLOCK;
        let rows = input.len() / in_features;
        if input.len() != rows * in_features
            || input_scales.len() != rows * blocks
            || weight.len() != out_features * in_features
            || weight_scales.len() != ((out_features + BLOCK - 1) / BLOCK) * blocks
            || output_f32.len() != rows * out_features
            || output_bf16.len() != rows * out_features
            || output_index >= output_f32.len()
        {
            return;
        }
        let row = output_index / out_features;
        let output_row = output_index % out_features;
        let mut accumulated = 0.0_f32;
        if strict_k_order && lane == 0 {
            // ponytail: one lane preserves the official K order for exact BF16;
            // restore a parallel reduction only when it also passes this gate.
            for block in 0..blocks {
                let mut partial = 0.0_f32;
                let input_start = row * in_features + block * BLOCK;
                let weight_start = output_row * in_features + block * BLOCK;
                for column in 0..BLOCK {
                    partial += decode_e4m3fn(input[input_start + column])
                        * decode_e4m3fn(weight[weight_start + column]);
                }
                let scale = decode_e8m0fnu(input_scales[row * blocks + block])
                    * decode_e8m0fnu(weight_scales[(output_row / BLOCK) * blocks + block]);
                accumulated += partial * scale;
            }
        } else if !strict_k_order {
            for block in 0..blocks {
                let mut partial = 0.0_f32;
                let input_start = row * in_features + block * BLOCK;
                let weight_start = output_row * in_features + block * BLOCK;
                let mut column = lane;
                while column < BLOCK {
                    partial += decode_e4m3fn(input[input_start + column])
                        * decode_e4m3fn(weight[weight_start + column]);
                    column += 32;
                }
                partial += warp::shuffle_xor_f32(partial, 16);
                partial += warp::shuffle_xor_f32(partial, 8);
                partial += warp::shuffle_xor_f32(partial, 4);
                partial += warp::shuffle_xor_f32(partial, 2);
                partial += warp::shuffle_xor_f32(partial, 1);
                if lane == 0 {
                    let scale = decode_e8m0fnu(input_scales[row * blocks + block])
                        * decode_e8m0fnu(weight_scales[(output_row / BLOCK) * blocks + block]);
                    accumulated += partial * scale;
                }
            }
        }
        if lane == 0 {
            // SAFETY: lane zero uniquely owns this checked output element.
            unsafe {
                *output_f32.as_mut_ptr().add(output_index) = accumulated;
                *output_bf16.as_mut_ptr().add(output_index) = f32_to_bf16_rne(accumulated);
            }
        }
    }

    /// Streamed BF16 output-head GEMV: one warp owns one vocabulary row.
    #[kernel]
    pub fn matvec_bf16_streamed(
        input: &[u16],
        weight: &[u16],
        mut output: DisjointSlice<f32>,
        mut sumabs: DisjointSlice<f32>,
        mut status: DisjointSlice<u32>,
        in_features: u32,
        out_features: u32,
    ) {
        let lane = warp::lane_id() as usize;
        let output_row = thread::index_1d().get() as usize / 32;
        let in_features = in_features as usize;
        let out_features = out_features as usize;
        if input.len() != in_features
            || weight.len() < out_features * in_features
            || output.len() < out_features
            || sumabs.len() < out_features
            || status.len() < out_features
            || output_row >= out_features
        {
            return;
        }
        let mut sum = 0.0_f32;
        let mut absolute_sum = 0.0_f32;
        let mut row_status = 0_i32;
        let mut column = lane;
        while column < in_features {
            let input_bits = input[column];
            let weight_bits = weight[output_row * in_features + column];
            let input_exponent = (input_bits >> 7) & 0xff;
            let weight_exponent = (weight_bits >> 7) & 0xff;
            if input_exponent == 0xff || weight_exponent == 0xff {
                row_status |= CERTIFIED_HEAD_NONFINITE as i32;
            }
            if (input_exponent == 0 && input_bits & 0x7f != 0)
                || (weight_exponent == 0 && weight_bits & 0x7f != 0)
            {
                row_status |= CERTIFIED_HEAD_SUBNORMAL as i32;
            }
            let product = bf16_to_f32(input_bits) * bf16_to_f32(weight_bits);
            sum += product;
            absolute_sum += product.abs();
            let product_bits = product.to_bits();
            let sum_bits = sum.to_bits();
            if product_bits & 0x7f80_0000 == 0x7f80_0000 || sum_bits & 0x7f80_0000 == 0x7f80_0000 {
                row_status |= CERTIFIED_HEAD_NONFINITE as i32;
                row_status |= CERTIFIED_HEAD_OVERFLOW as i32;
            }
            if (product_bits & 0x7f80_0000 == 0 && product_bits & 0x007f_ffff != 0)
                || (sum_bits & 0x7f80_0000 == 0 && sum_bits & 0x007f_ffff != 0)
            {
                row_status |= CERTIFIED_HEAD_SUBNORMAL as i32;
            }
            column += 32;
        }
        sum += warp::shuffle_xor_f32(sum, 16);
        sum += warp::shuffle_xor_f32(sum, 8);
        sum += warp::shuffle_xor_f32(sum, 4);
        sum += warp::shuffle_xor_f32(sum, 2);
        sum += warp::shuffle_xor_f32(sum, 1);
        absolute_sum += warp::shuffle_xor_f32(absolute_sum, 16);
        absolute_sum += warp::shuffle_xor_f32(absolute_sum, 8);
        absolute_sum += warp::shuffle_xor_f32(absolute_sum, 4);
        absolute_sum += warp::shuffle_xor_f32(absolute_sum, 2);
        absolute_sum += warp::shuffle_xor_f32(absolute_sum, 1);
        row_status |= warp::shuffle_xor(row_status as u32, 16) as i32;
        row_status |= warp::shuffle_xor(row_status as u32, 8) as i32;
        row_status |= warp::shuffle_xor(row_status as u32, 4) as i32;
        row_status |= warp::shuffle_xor(row_status as u32, 2) as i32;
        row_status |= warp::shuffle_xor(row_status as u32, 1) as i32;
        if lane == 0 {
            let sum_bits = sum.to_bits();
            let sumabs_bits = absolute_sum.to_bits();
            if sum_bits & 0x7f80_0000 == 0x7f80_0000 || sumabs_bits & 0x7f80_0000 == 0x7f80_0000 {
                row_status |= CERTIFIED_HEAD_NONFINITE as i32;
                row_status |= CERTIFIED_HEAD_OVERFLOW as i32;
            }
            if (sum_bits & 0x7f80_0000 == 0 && sum_bits & 0x007f_ffff != 0)
                || (sumabs_bits & 0x7f80_0000 == 0 && sumabs_bits & 0x007f_ffff != 0)
            {
                row_status |= CERTIFIED_HEAD_SUBNORMAL as i32;
            }
            // SAFETY: lane zero uniquely owns this checked output row.
            unsafe {
                *output.as_mut_ptr().add(output_row) = sum;
                *sumabs.as_mut_ptr().add(output_row) = absolute_sum;
                *status.as_mut_ptr().add(output_row) = row_status as u32;
            }
        }
    }

    /// Official V4 FP8 GEMM arithmetic for row-major A and transposed row-major B.
    ///
    /// One warp computes a 16x8 tensor-core tile (up to 16 rows at once), sharing
    /// the B weight load across all rows in the tile while preserving exact per-row
    /// blockwise scaling and FMA accumulation order.
    #[kernel]
    pub fn matvec_v4_fp8_mma(
        input: &[u8],
        input_scales: &[u8],
        weight: &[u8],
        weight_scales: &[u8],
        mut output_f32: DisjointSlice<f32>,
        mut output_bf16: DisjointSlice<u16>,
        in_features: u32,
        out_features: u32,
    ) {
        const FP8_BLOCK: usize = 128;
        const MMA_M: usize = 16;
        const MMA_K: usize = 32;
        const MMA_N: usize = 8;
        let thread_index = thread::index_1d().get() as usize;
        let warp_index = thread_index / 32;
        let lane = warp::lane_id() as usize;
        let group = lane / 4;
        let thread_in_group = lane % 4;
        let in_features = in_features as usize;
        let out_features = out_features as usize;
        if in_features == 0
            || in_features % FP8_BLOCK != 0
            || out_features == 0
            || out_features % MMA_N != 0
        {
            return;
        }
        let rows = input.len() / in_features;
        let row_tiles = rows.div_ceil(MMA_M);
        let output_tiles = out_features / MMA_N;
        if rows == 0
            || input.len() != rows * in_features
            || output_f32.len() != rows * out_features
            || output_bf16.len() != rows * out_features
            || warp_index >= row_tiles * output_tiles
        {
            return;
        }
        let blocks = in_features / FP8_BLOCK;
        if input_scales.len() != rows * blocks
            || weight.len() != out_features * in_features
            || weight_scales.len() != ((out_features + FP8_BLOCK - 1) / FP8_BLOCK) * blocks
        {
            return;
        }
        let row_base = (warp_index / output_tiles) * MMA_M;
        let row_lo_unclamped = row_base + group;
        let row_hi_unclamped = row_base + group + 8;
        let row_lo = if row_lo_unclamped < rows {
            row_lo_unclamped
        } else {
            row_base
        };
        let row_hi = if row_hi_unclamped < rows {
            row_hi_unclamped
        } else {
            row_base
        };
        let output_start = (warp_index % output_tiles) * MMA_N;
        let weight_row = output_start + group;
        let mut total = [0.0_f32; 4];
        for block in 0..blocks {
            let mut fragment = [0.0_f32; 4];
            for mma_k in 0..(FP8_BLOCK / MMA_K) {
                let k_start = block * FP8_BLOCK + mma_k * MMA_K;
                let a0_lo_start = row_lo * in_features + k_start + thread_in_group * 4;
                let a1_lo_start = a0_lo_start + 16;
                let a0_hi_start = row_hi * in_features + k_start + thread_in_group * 4;
                let a1_hi_start = a0_hi_start + 16;
                // SAFETY: in_features is a multiple of 128 and CUDA allocations are 256B aligned.
                let (a0, a1, a2, a3, b0, b1) = unsafe {
                    let a0 = *(input.as_ptr().add(a0_lo_start) as *const u32);
                    let a2 = *(input.as_ptr().add(a1_lo_start) as *const u32);
                    let (a1, a3) = if row_hi == row_lo {
                        (a0, a2)
                    } else {
                        (
                            *(input.as_ptr().add(a0_hi_start) as *const u32),
                            *(input.as_ptr().add(a1_hi_start) as *const u32),
                        )
                    };
                    let b0_start = weight_row * in_features + k_start + thread_in_group * 4;
                    let b0 = *(weight.as_ptr().add(b0_start) as *const u32);
                    let b1 = *(weight.as_ptr().add(b0_start + 16) as *const u32);
                    (a0, a1, a2, a3, b0, b1)
                };
                // SAFETY: every active lane in this full warp executes the same
                // register-only m16n8k32 instruction with PTX-documented fragments.
                fragment = unsafe {
                    cuda_device::wmma::mma_m16n8k32_fp8_f32_e4m3_e4m3(
                        fragment,
                        [a0, a1, a2, a3],
                        [b0, b1],
                    )
                };
            }
            let w_scale = decode_e8m0fnu(weight_scales[(output_start / FP8_BLOCK) * blocks + block]);
            let scale_lo = decode_e8m0fnu(input_scales[row_lo * blocks + block]) * w_scale;
            let scale_hi = decode_e8m0fnu(input_scales[row_hi * blocks + block]) * w_scale;
            total[0] = cuda_device::float::fma_rn_f32(fragment[0], scale_lo, total[0]);
            total[1] = cuda_device::float::fma_rn_f32(fragment[1], scale_lo, total[1]);
            total[2] = cuda_device::float::fma_rn_f32(fragment[2], scale_hi, total[2]);
            total[3] = cuda_device::float::fma_rn_f32(fragment[3], scale_hi, total[3]);
        }
        if row_lo_unclamped < rows {
            let output_index = row_lo_unclamped * out_features + output_start + thread_in_group * 2;
            // SAFETY: each lane uniquely owns two outputs in this warp's 16x8 tile.
            unsafe {
                *output_f32.as_mut_ptr().add(output_index) = total[0];
                *output_f32.as_mut_ptr().add(output_index + 1) = total[1];
                *output_bf16.as_mut_ptr().add(output_index) = f32_to_bf16_rne(total[0]);
                *output_bf16.as_mut_ptr().add(output_index + 1) = f32_to_bf16_rne(total[1]);
            }
        }
        if row_hi_unclamped < rows {
            let output_index = row_hi_unclamped * out_features + output_start + thread_in_group * 2;
            // SAFETY: each lane uniquely owns two outputs in this warp's 16x8 tile.
            unsafe {
                *output_f32.as_mut_ptr().add(output_index) = total[2];
                *output_f32.as_mut_ptr().add(output_index + 1) = total[3];
                *output_bf16.as_mut_ptr().add(output_index) = f32_to_bf16_rne(total[2]);
                *output_bf16.as_mut_ptr().add(output_index + 1) = f32_to_bf16_rne(total[3]);
            }
        }
    }

    /// DeepSeek-V4-Flash FP8 x FP4 expert matvec on Ada FP8 tensor cores.
    ///
    /// One warp computes eight outputs. FP4 E2M1 nibbles are expanded in
    /// registers to raw E4M3, then each K32 partial is scaled and accumulated
    /// in the same strict order as the official 0731 kernel.
    #[kernel]
    pub fn matvec_v4_fp4_mma(
        input: &[u8],
        input_scales: &[u8],
        packed: &[u8],
        scales: &[u8],
        mut output: DisjointSlice<u16>,
        in_features: u32,
        out_features: u32,
    ) {
        const ACTIVATION_BLOCK: usize = 128;
        const WEIGHT_BLOCK: usize = 32;
        const MMA_N: usize = 8;
        let thread_index = thread::index_1d().get() as usize;
        let warp_index = thread_index / 32;
        let lane = warp::lane_id() as usize;
        let group = lane / 4;
        let thread_in_group = lane % 4;
        let in_features = in_features as usize;
        let out_features = out_features as usize;
        if in_features == 0
            || in_features % ACTIVATION_BLOCK != 0
            || out_features == 0
            || out_features % MMA_N != 0
        {
            return;
        }
        let rows = input.len() / in_features;
        let output_tiles = out_features / MMA_N;
        let activation_blocks = in_features / ACTIVATION_BLOCK;
        let weight_blocks = in_features / WEIGHT_BLOCK;
        if input.len() != rows * in_features
            || input_scales.len() != rows * activation_blocks
            || packed.len() != out_features * (in_features / 2)
            || scales.len() != out_features * weight_blocks
            || output.len() != rows * out_features
            || warp_index >= rows * output_tiles
        {
            return;
        }
        let row = warp_index / output_tiles;
        let output_start = (warp_index % output_tiles) * MMA_N;
        let weight_row = output_start + group;
        let packed_row = weight_row * (in_features / 2);
        let mut total = [0.0_f32; 4];
        for block in 0..weight_blocks {
            let k_start = block * WEIGHT_BLOCK;
            let a0_start = row * in_features + k_start + thread_in_group * 4;
            let a1_start = a0_start + 16;
            let a0 = (input[a0_start] as u32)
                | ((input[a0_start + 1] as u32) << 8)
                | ((input[a0_start + 2] as u32) << 16)
                | ((input[a0_start + 3] as u32) << 24);
            let a1 = (input[a1_start] as u32)
                | ((input[a1_start + 1] as u32) << 8)
                | ((input[a1_start + 2] as u32) << 16)
                | ((input[a1_start + 3] as u32) << 24);
            let b0_start = packed_row + k_start / 2 + thread_in_group * 2;
            let b1_start = b0_start + 8;
            let b0 = v4_fp4_pair_to_e4m3x2(packed[b0_start]) as u32
                | ((v4_fp4_pair_to_e4m3x2(packed[b0_start + 1]) as u32) << 16);
            let b1 = v4_fp4_pair_to_e4m3x2(packed[b1_start]) as u32
                | ((v4_fp4_pair_to_e4m3x2(packed[b1_start + 1]) as u32) << 16);
            // SAFETY: every active lane executes the same register-only
            // m16n8k32 instruction with PTX-documented fragment layouts.
            let fragment = unsafe {
                cuda_device::wmma::mma_m16n8k32_fp8_f32_e4m3_e4m3(
                    [0.0_f32; 4],
                    [a0, a0, a1, a1],
                    [b0, b1],
                )
            };
            let activation_scale = decode_e8m0fnu(
                input_scales[row * activation_blocks + block / (ACTIVATION_BLOCK / WEIGHT_BLOCK)],
            );
            let output_col = output_start + thread_in_group * 2;
            let weight_scale0 = decode_e8m0fnu(scales[output_col * weight_blocks + block]);
            let weight_scale1 = decode_e8m0fnu(scales[(output_col + 1) * weight_blocks + block]);
            let scaled0 = fragment[0] * activation_scale;
            let scaled1 = fragment[1] * activation_scale;
            let scaled2 = fragment[2] * activation_scale;
            let scaled3 = fragment[3] * activation_scale;
            total[0] = cuda_device::float::fma_rn_f32(scaled0, weight_scale0, total[0]);
            total[1] = cuda_device::float::fma_rn_f32(scaled1, weight_scale1, total[1]);
            total[2] = cuda_device::float::fma_rn_f32(scaled2, weight_scale0, total[2]);
            total[3] = cuda_device::float::fma_rn_f32(scaled3, weight_scale1, total[3]);
        }
        if group == 0 {
            let output_index = row * out_features + output_start + thread_in_group * 2;
            // SAFETY: lanes 0..3 uniquely own two outputs in this warp's tile.
            unsafe {
                *output.as_mut_ptr().add(output_index) = f32_to_bf16_rne(total[0]);
                *output.as_mut_ptr().add(output_index + 1) = f32_to_bf16_rne(total[1]);
            }
        }
    }

    /// V4 Compressor projection for HCA, CSA, and the CSA indexer.
    #[kernel]
    pub fn compressor_v4_bf16_f32(
        input: &[u16],
        wkv: &[u16],
        wgate: &[u16],
        ape: &[f32],
        mut kv: DisjointSlice<f32>,
        mut score: DisjointSlice<f32>,
        mut score_plus_ape: DisjointSlice<f32>,
        start_pos: u32,
        hidden: u32,
        outputs: u32,
        compress_ratio: u32,
    ) {
        const K_BLOCK: usize = 192;
        let index = thread::index_1d();
        let output_index = index.get() as usize;
        let hidden = hidden as usize;
        let outputs = outputs as usize;
        let compress_ratio = compress_ratio as usize;
        if hidden == 0 || outputs == 0 || !matches!(compress_ratio, 4 | 128) {
            return;
        }
        let rows = input.len() / hidden;
        if input.len() % hidden != 0
            || rows == 0
            || wkv.len() != outputs * hidden
            || wgate.len() != outputs * hidden
            || ape.len() != compress_ratio * outputs
            || kv.len() != rows * outputs
            || score.len() != rows * outputs
            || score_plus_ape.len() != rows * outputs
            || output_index >= rows * outputs
        {
            return;
        }
        let row = output_index / outputs;
        let output = output_index % outputs;
        let ape_row = (start_pos as usize + row) % compress_ratio;
        let ape_index = ape_row * outputs + output;
        let mut kv_accumulated = 0.0_f32;
        let mut score_accumulated = 0.0_f32;
        let mut block = 0;
        while block < hidden {
            let mut kv_block = 0.0_f32;
            let mut score_block = 0.0_f32;
            let end = (block + K_BLOCK).min(hidden);
            let mut column = block;
            while column < end {
                let value = bf16_to_f32(input[row * hidden + column]);
                kv_block = cuda_device::float::fma_rn_f32(
                    value,
                    bf16_to_f32(wkv[output * hidden + column]),
                    kv_block,
                );
                score_block = cuda_device::float::fma_rn_f32(
                    value,
                    bf16_to_f32(wgate[output * hidden + column]),
                    score_block,
                );
                column += 1;
            }
            kv_accumulated += kv_block;
            score_accumulated += score_block;
            block += K_BLOCK;
        }
        // SAFETY: this thread uniquely owns the checked row-major output.
        unsafe {
            *kv.as_mut_ptr().add(output_index) = kv_accumulated;
            *score.as_mut_ptr().add(output_index) = score_accumulated;
            *score_plus_ape.as_mut_ptr().add(output_index) = score_accumulated + ape[ape_index];
        }
    }

    /// Ratio-4 decode boundary pooling.  The first four slots are the prior
    /// overlapping window and the second four slots hold the current rows.
    #[kernel]
    pub fn compressor_pool_ratio4_v4_f32(
        persistent_kv: &[f32],
        persistent_score: &[f32],
        mut output: DisjointSlice<f32>,
        head_dim: u32,
    ) {
        let dimension = thread::index_1d().get() as usize;
        let head_dim = head_dim as usize;
        let value_width = 2 * head_dim;
        if head_dim == 0
            || output.len() != head_dim
            || persistent_kv.len() != 8 * value_width
            || persistent_score.len() != 8 * value_width
            || dimension >= head_dim
        {
            return;
        }
        let mut maximum = f32::NEG_INFINITY;
        for slot in 0..4 {
            maximum = maximum.max(persistent_score[slot * value_width + dimension]);
        }
        for slot in 0..4 {
            maximum =
                maximum.max(persistent_score[(4 + slot) * value_width + head_dim + dimension]);
        }
        let mut denominator = 0.0_f32;
        let mut numerator = 0.0_f32;
        for slot in 0..4 {
            let index = slot * value_width + dimension;
            let weight = v4_state::pytorch_sleef_expf(persistent_score[index] - maximum);
            denominator += weight;
            numerator = libm::fmaf(persistent_kv[index], weight, numerator);
        }
        for slot in 0..4 {
            let index = (4 + slot) * value_width + head_dim + dimension;
            let weight = v4_state::pytorch_sleef_expf(persistent_score[index] - maximum);
            denominator += weight;
            numerator = libm::fmaf(persistent_kv[index], weight, numerator);
        }
        unsafe { *output.as_mut_ptr().add(dimension) = numerator / denominator }
    }

    /// Ratio-128 HCA boundary pooling.  One thread owns one output channel and
    /// scans slots in the same 0..128 order as `V4CompressorState`, avoiding a
    /// nondeterministic parallel reduction at the long-context boundary.
    #[kernel]
    pub fn compressor_pool_ratio128_v4_f32(
        persistent_kv: &[f32],
        persistent_score: &[f32],
        mut output: DisjointSlice<f32>,
        head_dim: u32,
    ) {
        let dimension = thread::index_1d().get() as usize;
        let head_dim = head_dim as usize;
        const RATIO: usize = 128;
        if head_dim == 0
            || output.len() != head_dim
            || persistent_kv.len() != RATIO * head_dim
            || persistent_score.len() != RATIO * head_dim
            || dimension >= head_dim
        {
            return;
        }
        let mut maximum = f32::NEG_INFINITY;
        for slot in 0..RATIO {
            maximum = maximum.max(persistent_score[slot * head_dim + dimension]);
        }
        let mut denominator = 0.0_f32;
        let mut numerator = 0.0_f32;
        for slot in 0..RATIO {
            let index = slot * head_dim + dimension;
            let weight = v4_state::pytorch_sleef_expf(persistent_score[index] - maximum);
            denominator += weight;
            numerator = libm::fmaf(persistent_kv[index], weight, numerator);
        }
        unsafe { *output.as_mut_ptr().add(dimension) = numerator / denominator }
    }

    /// The exact host CSA indexer uses a 128-wide Walsh-Hadamard transform,
    /// BF16 rounding, then blockwise E2M1 simulation.  A single thread owns a
    /// complete vector so this preserves that observable operation order.
    #[inline(always)]
    fn indexer_fp4_sim_128_core(input: &[u16], vector: usize) -> [f32; 128] {
        const WIDTH: usize = 128;
        let mut values = [0.0_f32; WIDTH];
        for column in 0..WIDTH {
            values[column] = bf16_to_f32(input[vector * WIDTH + column]);
        }
        let mut stride = 1;
        while stride < WIDTH {
            let mut block = 0;
            while block < WIDTH {
                for offset in 0..stride {
                    let left = values[block + offset];
                    let right = values[block + stride + offset];
                    values[block + offset] = left + right;
                    values[block + stride + offset] = left - right;
                }
                block += stride * 2;
            }
            stride *= 2;
        }
        // Exact IEEE-754 `1.0_f32 / (128.0_f32).sqrt()` bit pattern (`0x3db5_04f3`).
        let scale = f32::from_bits(0x3db5_04f3);
        for value in &mut values {
            *value = bf16_to_f32(f32_to_bf16_rne(cuda_device::float::mul_rn_f32(*value, scale)));
        }
        for block in (0..WIDTH).step_by(32) {
            let mut amax = 0.0_f32;
            for offset in 0..32 {
                amax = amax.max(values[block + offset].abs());
            }
            let quant_scale = pow2_ceil((amax / 6.0).max(f32::from_bits(1 << 22)));
            for offset in 0..32 {
                values[block + offset] =
                    quantize_e2m1(values[block + offset] / quant_scale) * quant_scale;
            }
        }
        values
    }

    #[kernel]
    pub fn indexer_fp4_sim_v4_bf16(input: &[u16], mut output: DisjointSlice<u16>) {
        const WIDTH: usize = 128;
        let vector = thread::index_1d().get() as usize;
        if !input.len().is_multiple_of(WIDTH)
            || output.len() != input.len()
            || vector >= input.len() / WIDTH
        {
            return;
        }
        let values = indexer_fp4_sim_128_core(input, vector);
        for (column, &val) in values.iter().enumerate() {
            unsafe {
                *output.as_mut_ptr().add(vector * WIDTH + column) = f32_to_bf16_rne(val);
            }
        }
    }

    #[kernel]
    pub fn indexer_fp4_sim_v4_f32(input: &[u16], mut output: DisjointSlice<f32>) {
        const WIDTH: usize = 128;
        let vector = thread::index_1d().get() as usize;
        if !input.len().is_multiple_of(WIDTH)
            || output.len() != input.len()
            || vector >= input.len() / WIDTH
        {
            return;
        }
        let values = indexer_fp4_sim_128_core(input, vector);
        for (column, &val) in values.iter().enumerate() {
            unsafe {
                *output.as_mut_ptr().add(vector * WIDTH + column) = val;
            }
        }
    }

    #[kernel]
    pub fn f32_to_bf16_rne_v4(input: &[f32], mut output: DisjointSlice<u16>) {
        let index = thread::index_1d().get() as usize;
        if input.len() != output.len() || index >= input.len() {
            return;
        }
        unsafe { *output.as_mut_ptr().add(index) = f32_to_bf16_rne(input[index]) }
    }

    #[kernel]
    pub fn scale_f32_in_place_v4(mut values: DisjointSlice<f32>, scale: f32) {
        let index = thread::index_1d();
        if let Some(value) = values.get_mut(index) {
            *value *= scale;
        }
    }

    /// CSA indexer scoring after its q/kv projections, rotation, FP4
    /// simulation, and per-head weight projection.
    #[kernel]
    pub fn indexer_scores_v4_f32(
        q: &[f32],
        kv: &[f32],
        weights: &[f32],
        mut scores: DisjointSlice<f32>,
        rows: u32,
        heads: u32,
        head_dim: u32,
        keys: u32,
    ) {
        let index = thread::index_1d();
        let output = index.get() as usize;
        let rows = rows as usize;
        let heads = heads as usize;
        let head_dim = head_dim as usize;
        let keys = keys as usize;
        if rows == 0
            || heads == 0
            || head_dim == 0
            || keys == 0
            || q.len() != rows * heads * head_dim
            || kv.len() < keys * head_dim
            || weights.len() != rows * heads
            || scores.len() < rows * keys
            || output >= rows * keys
        {
            return;
        }
        let row = output / keys;
        let key = output % keys;
        let mut score = 0.0_f32;
        for head in 0..heads {
            let mut dot = 0.0_f32;
            for dimension in 0..head_dim {
                dot +=
                    q[(row * heads + head) * head_dim + dimension] * kv[key * head_dim + dimension];
            }
            score += dot.max(0.0) * weights[row * heads + head];
        }
        if let Some(destination) = scores.get_mut(index) {
            *destination = score;
        }
    }

    /// CSA indexer scoring reading BF16 indexer KV directly from device memory.
    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn indexer_scores_v4_bf16_kv(
        q: &[f32],
        kv_bf16: &[u16],
        weights: &[f32],
        mut scores: DisjointSlice<f32>,
        rows: u32,
        heads: u32,
        head_dim: u32,
        keys: u32,
    ) {
        let index = thread::index_1d();
        let output = index.get() as usize;
        let rows = rows as usize;
        let heads = heads as usize;
        let head_dim = head_dim as usize;
        let keys = keys as usize;
        if rows == 0
            || heads == 0
            || head_dim == 0
            || keys == 0
            || q.len() != rows * heads * head_dim
            || kv_bf16.len() < keys * head_dim
            || weights.len() != rows * heads
            || scores.len() < rows * keys
            || output >= rows * keys
        {
            return;
        }
        let row = output / keys;
        let key = output % keys;
        let mut score = 0.0_f32;
        for head in 0..heads {
            let mut dot = 0.0_f32;
            for dimension in 0..head_dim {
                dot += q[(row * heads + head) * head_dim + dimension]
                    * bf16_to_f32(kv_bf16[key * head_dim + dimension]);
            }
            score += dot.max(0.0) * weights[row * heads + head];
        }
        if let Some(destination) = scores.get_mut(index) {
            *destination = score;
        }
    }

    #[kernel]
    pub fn linear_v4_bf16_f32(
        input: &[u16],
        weight: &[u16],
        mut output: DisjointSlice<f32>,
        in_features: u32,
        out_features: u32,
    ) {
        let index = thread::index_1d();
        let output_index = index.get() as usize;
        let in_features = in_features as usize;
        let out_features = out_features as usize;
        if in_features == 0
            || out_features == 0
            || input.len() % in_features != 0
            || weight.len() != in_features * out_features
            || output.len() != input.len() / in_features * out_features
            || output_index >= output.len()
        {
            return;
        }
        let row = output_index / out_features;
        let column = output_index % out_features;
        let mut value = 0.0_f32;
        for feature in 0..in_features {
            value += bf16_to_f32(input[row * in_features + feature])
                * bf16_to_f32(weight[column * in_features + feature]);
        }
        if let Some(destination) = output.get_mut(index) {
            *destination = value;
        }
    }

    #[inline(always)]
    fn indexer_topk_better(score_a: f32, key_a: u32, score_b: f32, key_b: u32) -> bool {
        (score_a > score_b) || (score_a == score_b && key_a < key_b)
    }

    /// Deterministic CSA selection ordered by score descending, then key ascending.
    ///
    /// Bit-exact parallel replacement for the legacy O(topk^2 * valid) per-rank scan:
    /// launches 1 block of 256 threads per row, using shared-memory bitonic sort for
    /// `valid <= 1024` and threshold-filtered streaming + Batcher bitonic top-1024 merge
    /// for arbitrary `valid > 1024` with zero extra global memory allocations.
    #[kernel]
    pub fn indexer_topk_v4_f32(
        scores: &[f32],
        valid_keys: &[u32],
        mut output: DisjointSlice<i32>,
        rows: u32,
        keys: u32,
        topk: u32,
        offset: u32,
    ) {
        const THREADS: usize = 256;
        const K_CAP: usize = 1_024;
        static mut TOP_SCORES: SharedArray<f32, K_CAP> = SharedArray::UNINIT;
        static mut TOP_KEYS: SharedArray<u32, K_CAP> = SharedArray::UNINIT;
        static mut CAND_SCORES: SharedArray<f32, K_CAP> = SharedArray::UNINIT;
        static mut CAND_KEYS: SharedArray<u32, K_CAP> = SharedArray::UNINIT;
        static mut SCAN: SharedArray<u32, THREADS> = SharedArray::UNINIT;
        static mut NONFINITE: SharedArray<u32, 1> = SharedArray::UNINIT;

        macro_rules! bitonic_sort_shared {
            ($scores_arr:ident, $keys_arr:ident, $n:expr, $ascending:expr, $tid:expr) => {{
                let n_len: usize = $n;
                let asc: bool = $ascending;
                let half = n_len >> 1;
                let mut k = 2_usize;
                while k <= n_len {
                    let mut j = k >> 1;
                    while j > 0 {
                        let mut p = $tid;
                        while p < half {
                            let lo = ((p & !(j - 1)) << 1) | (p & (j - 1));
                            let hi = lo | j;
                            let s_lo = unsafe { $scores_arr[lo] };
                            let k_lo = unsafe { $keys_arr[lo] };
                            let s_hi = unsafe { $scores_arr[hi] };
                            let k_hi = unsafe { $keys_arr[hi] };
                            let dir_asc = ((lo & k) != 0) ^ asc;
                            // Descending (`!dir_asc`) wants better at `lo`;
                            // ascending (`dir_asc`) wants better at `hi`.
                            let swap = if dir_asc {
                                indexer_topk_better(s_lo, k_lo, s_hi, k_hi)
                            } else {
                                indexer_topk_better(s_hi, k_hi, s_lo, k_lo)
                            };
                            if swap {
                                unsafe {
                                    $scores_arr[lo] = s_hi;
                                    $keys_arr[lo] = k_hi;
                                    $scores_arr[hi] = s_lo;
                                    $keys_arr[hi] = k_lo;
                                }
                            }
                            p += THREADS;
                        }
                        thread::sync_threads();
                        j >>= 1;
                    }
                    k <<= 1;
                }
            }};
        }

        macro_rules! bitonic_merge_desc_shared {
            ($scores_arr:ident, $keys_arr:ident, $n:expr, $tid:expr) => {{
                let n_len: usize = $n;
                let half = n_len >> 1;
                let mut j = half;
                while j > 0 {
                    let mut p = $tid;
                    while p < half {
                        let lo = ((p & !(j - 1)) << 1) | (p & (j - 1));
                        let hi = lo | j;
                        let s_lo = unsafe { $scores_arr[lo] };
                        let k_lo = unsafe { $keys_arr[lo] };
                        let s_hi = unsafe { $scores_arr[hi] };
                        let k_hi = unsafe { $keys_arr[hi] };
                        if indexer_topk_better(s_hi, k_hi, s_lo, k_lo) {
                            unsafe {
                                $scores_arr[lo] = s_hi;
                                $keys_arr[lo] = k_hi;
                                $scores_arr[hi] = s_lo;
                                $keys_arr[hi] = k_lo;
                            }
                        }
                        p += THREADS;
                    }
                    thread::sync_threads();
                    j >>= 1;
                }
            }};
        }

        let rows = rows as usize;
        let keys = keys as usize;
        let topk = topk as usize;
        let row = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        if rows == 0
            || keys == 0
            || topk == 0
            || topk > K_CAP
            || topk > keys
            || scores.len() < rows * keys
            || valid_keys.len() < rows
            || output.len() < rows * topk
            || row >= rows
            || tid >= THREADS
        {
            return;
        }

        let valid = valid_keys[row] as usize;
        let out_base = row * topk;
        if valid == 0 || valid > keys {
            let mut r = tid;
            while r < topk {
                unsafe { *output.as_mut_ptr().add(out_base + r) = -1 };
                r += THREADS;
            }
            return;
        }

        if tid == 0 {
            unsafe { NONFINITE[0] = 0 };
        }
        thread::sync_threads();

        let score_base = row * keys;
        if valid <= K_CAP {
            let mut n = 1_usize;
            while n < valid {
                n <<= 1;
            }
            let mut i = tid;
            while i < n {
                if i < valid {
                    let s = scores[score_base + i];
                    if !s.is_finite() {
                        unsafe { NONFINITE[0] = 1 };
                    }
                    unsafe {
                        TOP_SCORES[i] = s;
                        TOP_KEYS[i] = i as u32;
                    }
                } else {
                    unsafe {
                        TOP_SCORES[i] = f32::NEG_INFINITY;
                        TOP_KEYS[i] = u32::MAX;
                    }
                }
                i += THREADS;
            }
            thread::sync_threads();
            if unsafe { NONFINITE[0] } != 0 {
                let mut r = tid;
                while r < topk {
                    unsafe { *output.as_mut_ptr().add(out_base + r) = -1 };
                    r += THREADS;
                }
                return;
            }
            if n > 1 {
                bitonic_sort_shared!(TOP_SCORES, TOP_KEYS, n, false, tid);
            }
            let mut r = tid;
            while r < topk {
                let value = if r < valid {
                    (offset as usize + unsafe { TOP_KEYS[r] } as usize) as i32
                } else {
                    -1
                };
                unsafe { *output.as_mut_ptr().add(out_base + r) = value };
                r += THREADS;
            }
            return;
        }

        // Streaming path (`valid > 1024`): seed `TOP[0..1024]`, then threshold-filter
        // subsequent 1024-key tiles into `CAND[0..1024]` and Batcher-merge on overflow.
        let mut i = tid;
        while i < K_CAP {
            let s = scores[score_base + i];
            if !s.is_finite() {
                unsafe { NONFINITE[0] = 1 };
            }
            unsafe {
                TOP_SCORES[i] = s;
                TOP_KEYS[i] = i as u32;
            }
            i += THREADS;
        }
        thread::sync_threads();
        if unsafe { NONFINITE[0] } != 0 {
            let mut r = tid;
            while r < topk {
                unsafe { *output.as_mut_ptr().add(out_base + r) = -1 };
                r += THREADS;
            }
            return;
        }
        bitonic_sort_shared!(TOP_SCORES, TOP_KEYS, K_CAP, false, tid);

        let mut cand_used = 0_usize;
        let mut base = K_CAP;
        while base < valid {
            let thresh_score = unsafe { TOP_SCORES[topk - 1] };
            let thresh_key = unsafe { TOP_KEYS[topk - 1] };
            let mut loc_s = [0.0_f32; 4];
            let mut loc_k = [0_u32; 4];
            let mut loc_cnt = 0_usize;
            for c in 0..4_usize {
                let key = base + tid + c * THREADS;
                if key < valid {
                    let s = scores[score_base + key];
                    if !s.is_finite() {
                        unsafe { NONFINITE[0] = 1 };
                    } else if indexer_topk_better(s, key as u32, thresh_score, thresh_key) {
                        loc_s[loc_cnt] = s;
                        loc_k[loc_cnt] = key as u32;
                        loc_cnt += 1;
                    }
                }
            }
            let mut val = loc_cnt as u32;
            unsafe { SCAN[tid] = val };
            thread::sync_threads();
            let mut step = 1_usize;
            while step < THREADS {
                let add = if tid >= step {
                    unsafe { SCAN[tid - step] }
                } else {
                    0
                };
                thread::sync_threads();
                val += add;
                unsafe { SCAN[tid] = val };
                thread::sync_threads();
                step <<= 1;
            }
            let tile_cnt = unsafe { SCAN[THREADS - 1] } as usize;
            let nonfin = unsafe { NONFINITE[0] };
            thread::sync_threads();
            if nonfin != 0 {
                let mut r = tid;
                while r < topk {
                    unsafe { *output.as_mut_ptr().add(out_base + r) = -1 };
                    r += THREADS;
                }
                return;
            }
            if tile_cnt > 0 {
                if cand_used + tile_cnt > K_CAP {
                    let mut fill = cand_used + tid;
                    while fill < K_CAP {
                        unsafe {
                            CAND_SCORES[fill] = f32::NEG_INFINITY;
                            CAND_KEYS[fill] = u32::MAX;
                        }
                        fill += THREADS;
                    }
                    thread::sync_threads();
                    bitonic_sort_shared!(CAND_SCORES, CAND_KEYS, K_CAP, true, tid);
                    let mut m = tid;
                    while m < K_CAP {
                        let cs = unsafe { CAND_SCORES[m] };
                        let ck = unsafe { CAND_KEYS[m] };
                        let ts = unsafe { TOP_SCORES[m] };
                        let tk = unsafe { TOP_KEYS[m] };
                        if indexer_topk_better(cs, ck, ts, tk) {
                            unsafe {
                                TOP_SCORES[m] = cs;
                                TOP_KEYS[m] = ck;
                            }
                        }
                        m += THREADS;
                    }
                    thread::sync_threads();
                    bitonic_merge_desc_shared!(TOP_SCORES, TOP_KEYS, K_CAP, tid);
                    cand_used = 0;
                }
                let excl_off = (val - loc_cnt as u32) as usize;
                for m in 0..loc_cnt {
                    unsafe {
                        CAND_SCORES[cand_used + excl_off + m] = loc_s[m];
                        CAND_KEYS[cand_used + excl_off + m] = loc_k[m];
                    }
                }
                cand_used += tile_cnt;
                thread::sync_threads();
            }
            base += K_CAP;
        }

        if cand_used > 0 {
            let mut fill = cand_used + tid;
            while fill < K_CAP {
                unsafe {
                    CAND_SCORES[fill] = f32::NEG_INFINITY;
                    CAND_KEYS[fill] = u32::MAX;
                }
                fill += THREADS;
            }
            thread::sync_threads();
            bitonic_sort_shared!(CAND_SCORES, CAND_KEYS, K_CAP, true, tid);
            let mut m = tid;
            while m < K_CAP {
                let cs = unsafe { CAND_SCORES[m] };
                let ck = unsafe { CAND_KEYS[m] };
                let ts = unsafe { TOP_SCORES[m] };
                let tk = unsafe { TOP_KEYS[m] };
                if indexer_topk_better(cs, ck, ts, tk) {
                    unsafe {
                        TOP_SCORES[m] = cs;
                        TOP_KEYS[m] = ck;
                    }
                }
                m += THREADS;
            }
            thread::sync_threads();
            bitonic_merge_desc_shared!(TOP_SCORES, TOP_KEYS, K_CAP, tid);
        }

        let mut r = tid;
        while r < topk {
            unsafe {
                *output.as_mut_ptr().add(out_base + r) =
                    (offset as usize + TOP_KEYS[r] as usize) as i32;
            }
            r += THREADS;
        }
    }

    /// Decode-mode FP4 matvec: one warp owns one output row. Its lanes walk
    /// strided 32-K E8M0 tiles and reduce in registers; FP4 remains packed.
    #[kernel]
    pub fn matvec_v4_fp4(
        input: &[f32],
        packed: &[u8],
        scales: &[u8],
        mut output: DisjointSlice<u16>,
        in_features: u32,
        out_features: u32,
    ) {
        const WEIGHT_BLOCK: usize = 32;
        let thread_index = thread::index_1d();
        let thread_index = thread_index.get() as usize;
        let output_index = thread_index / 32;
        let lane = warp::lane_id() as usize;
        let output_len = output.len();
        let in_features = in_features as usize;
        let out_features = out_features as usize;
        if output_index >= output_len
            || in_features == 0
            || in_features % WEIGHT_BLOCK != 0
            || output_index >= input.len() / in_features * out_features
        {
            return;
        }
        let row = output_index / out_features;
        let output_row = output_index % out_features;
        let packed_row = output_row * (in_features / 2);
        let scale_row = output_row * (in_features / WEIGHT_BLOCK);
        let input_row = row * in_features;
        let mut acc = 0.0_f32;
        let mut block = lane;
        while block < in_features / WEIGHT_BLOCK {
            let scale = f32::from_bits((scales[scale_row + block] as u32) << 23);
            let packed_start = packed_row + block * (WEIGHT_BLOCK / 2);
            let input_start = input_row + block * WEIGHT_BLOCK;
            for pair in 0..WEIGHT_BLOCK / 2 {
                let byte = packed[packed_start + pair];
                acc += input[input_start + pair * 2] * decode_fp4(byte, 0) * scale;
                acc += input[input_start + pair * 2 + 1] * decode_fp4(byte, 1) * scale;
            }
            block += 32;
        }
        acc += warp::shuffle_xor_f32(acc, 16);
        acc += warp::shuffle_xor_f32(acc, 8);
        acc += warp::shuffle_xor_f32(acc, 4);
        acc += warp::shuffle_xor_f32(acc, 2);
        acc += warp::shuffle_xor_f32(acc, 1);
        if lane == 0 {
            // SAFETY: one lane per warp writes a unique output_index; bounds
            // were checked above and the host launches exactly 32 lanes/output.
            unsafe { *output.as_mut_ptr().add(output_index) = f32_to_bf16_rne(acc) };
        }
    }

    #[inline(always)]
    fn reduce_fp4_block32_x4(in4: u32, w0: f32, w1: f32, w2: f32, w3: f32) -> (f32, f32, f32, f32) {
        let mut p0 = decode_e4m3fn((in4 & 0xff) as u8) * w0;
        let mut p1 = decode_e4m3fn(((in4 >> 8) & 0xff) as u8) * w1;
        let mut p2 = decode_e4m3fn(((in4 >> 16) & 0xff) as u8) * w2;
        let mut p3 = decode_e4m3fn((in4 >> 24) as u8) * w3;

        // Exact butterfly tree matching 32-lane xor 16/8/4/2/1 over each 32-K block:
        // 8 lanes own 4 contiguous elements each, so xor 4/2/1 in sub-lane matches
        // xor 16/8/4 in element index, then register adds finish xor 2 and xor 1.
        p0 += warp::shuffle_xor_f32(p0, 4);
        p1 += warp::shuffle_xor_f32(p1, 4);
        p2 += warp::shuffle_xor_f32(p2, 4);
        p3 += warp::shuffle_xor_f32(p3, 4);

        p0 += warp::shuffle_xor_f32(p0, 2);
        p1 += warp::shuffle_xor_f32(p1, 2);
        p2 += warp::shuffle_xor_f32(p2, 2);
        p3 += warp::shuffle_xor_f32(p3, 2);

        p0 += warp::shuffle_xor_f32(p0, 1);
        p1 += warp::shuffle_xor_f32(p1, 1);
        p2 += warp::shuffle_xor_f32(p2, 1);
        p3 += warp::shuffle_xor_f32(p3, 1);

        let partial = (p0 + p2) + (p1 + p3);
        let b0 = warp::shuffle_f32(partial, 0);
        let b1 = warp::shuffle_f32(partial, 8);
        let b2 = warp::shuffle_f32(partial, 16);
        let b3 = warp::shuffle_f32(partial, 24);
        (b0, b1, b2, b3)
    }

    /// Vectorized bit-exact Flash FP4 block32 GEMV/GEMM: 8 lanes per 32-K block
    /// (4 blocks = 128 K per warp iteration), coalesced u32 input + u16 packed
    /// weight loads, and 4-row tiling when `rows > 1` so weights are loaded and
    /// decoded once per 4 rows.
    #[kernel]
    pub fn matvec_v4_fp4_block32(
        input: &[u8],
        input_scales: &[u8],
        packed: &[u8],
        scales: &[u8],
        mut output: DisjointSlice<u16>,
        in_features: u32,
        out_features: u32,
    ) {
        const WEIGHT_BLOCK: usize = 32;
        const ACTIVATION_BLOCK: usize = 128;
        const ROW_TILE: usize = 4;
        let thread_index = thread::index_1d().get() as usize;
        let warp_index = thread_index / 32;
        let lane = warp::lane_id() as usize;
        let in_features = in_features as usize;
        let out_features = out_features as usize;
        if in_features == 0
            || !in_features.is_multiple_of(ACTIVATION_BLOCK)
            || out_features == 0
            || !input.len().is_multiple_of(in_features)
        {
            return;
        }
        let rows = input.len() / in_features;
        let row_tiles = rows.div_ceil(ROW_TILE);
        if rows == 0
            || output.len() != rows * out_features
            || input_scales.len() != input.len() / ACTIVATION_BLOCK
            || packed.len() != out_features * in_features / 2
            || scales.len() != out_features * in_features / WEIGHT_BLOCK
            || warp_index >= row_tiles * out_features
        {
            return;
        }
        let row_base = (warp_index / out_features) * ROW_TILE;
        let output_row = warp_index % out_features;
        let act_blocks = in_features / ACTIVATION_BLOCK;
        let packed_row = output_row * (in_features / 2);
        let scale_row = output_row * (in_features / WEIGHT_BLOCK);
        let tile_rows = (rows - row_base).min(ROW_TILE);

        if tile_rows == 1 {
            let input_row = row_base * in_features;
            let scale_in_row = row_base * act_blocks;
            let mut acc = 0.0_f32;
            for act_block in 0..act_blocks {
                // SAFETY: in_features is a multiple of 128 and CUDA buffers are 256B aligned.
                let (in4, pk2) = unsafe {
                    let in4 = *(input.as_ptr().add(input_row + act_block * 128 + lane * 4)
                        as *const u32);
                    let pk2 = *(packed.as_ptr().add(packed_row + act_block * 64 + lane * 2)
                        as *const u16);
                    (in4, pk2)
                };
                let w0 = decode_fp4_nibble((pk2 & 0x0f) as u8);
                let w1 = decode_fp4_nibble(((pk2 >> 4) & 0x0f) as u8);
                let w2 = decode_fp4_nibble(((pk2 >> 8) & 0x0f) as u8);
                let w3 = decode_fp4_nibble(((pk2 >> 12) & 0x0f) as u8);
                let (b0, b1, b2, b3) = reduce_fp4_block32_x4(in4, w0, w1, w2, w3);
                if lane == 0 {
                    let act_scale = decode_e8m0fnu(input_scales[scale_in_row + act_block]);
                    let ws = unsafe {
                        *(scales.as_ptr().add(scale_row + act_block * 4) as *const u32)
                    };
                    acc += b0 * act_scale * decode_e8m0fnu((ws & 0xff) as u8);
                    acc += b1 * act_scale * decode_e8m0fnu(((ws >> 8) & 0xff) as u8);
                    acc += b2 * act_scale * decode_e8m0fnu(((ws >> 16) & 0xff) as u8);
                    acc += b3 * act_scale * decode_e8m0fnu((ws >> 24) as u8);
                }
            }
            if lane == 0 {
                unsafe {
                    *output.as_mut_ptr().add(row_base * out_features + output_row) =
                        f32_to_bf16_rne(acc);
                }
            }
            return;
        }

        let r0 = row_base;
        let r1 = if tile_rows > 1 { row_base + 1 } else { r0 };
        let r2 = if tile_rows > 2 { row_base + 2 } else { r0 };
        let r3 = if tile_rows > 3 { row_base + 3 } else { r0 };
        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;
        for act_block in 0..act_blocks {
            let pk2 = unsafe {
                *(packed.as_ptr().add(packed_row + act_block * 64 + lane * 2) as *const u16)
            };
            let w0 = decode_fp4_nibble((pk2 & 0x0f) as u8);
            let w1 = decode_fp4_nibble(((pk2 >> 4) & 0x0f) as u8);
            let w2 = decode_fp4_nibble(((pk2 >> 8) & 0x0f) as u8);
            let w3 = decode_fp4_nibble(((pk2 >> 12) & 0x0f) as u8);
            let col_off = act_block * 128 + lane * 4;
            let in0 = unsafe { *(input.as_ptr().add(r0 * in_features + col_off) as *const u32) };
            let in1 = unsafe { *(input.as_ptr().add(r1 * in_features + col_off) as *const u32) };
            let in2 = unsafe { *(input.as_ptr().add(r2 * in_features + col_off) as *const u32) };
            let in3 = unsafe { *(input.as_ptr().add(r3 * in_features + col_off) as *const u32) };

            let (b0_0, b1_0, b2_0, b3_0) = reduce_fp4_block32_x4(in0, w0, w1, w2, w3);
            let (b0_1, b1_1, b2_1, b3_1) = reduce_fp4_block32_x4(in1, w0, w1, w2, w3);
            let (b0_2, b1_2, b2_2, b3_2) = reduce_fp4_block32_x4(in2, w0, w1, w2, w3);
            let (b0_3, b1_3, b2_3, b3_3) = reduce_fp4_block32_x4(in3, w0, w1, w2, w3);

            if lane == 0 {
                let ws =
                    unsafe { *(scales.as_ptr().add(scale_row + act_block * 4) as *const u32) };
                let ws0 = decode_e8m0fnu((ws & 0xff) as u8);
                let ws1 = decode_e8m0fnu(((ws >> 8) & 0xff) as u8);
                let ws2 = decode_e8m0fnu(((ws >> 16) & 0xff) as u8);
                let ws3 = decode_e8m0fnu((ws >> 24) as u8);

                let s0 = decode_e8m0fnu(input_scales[r0 * act_blocks + act_block]);
                acc0 += b0_0 * s0 * ws0;
                acc0 += b1_0 * s0 * ws1;
                acc0 += b2_0 * s0 * ws2;
                acc0 += b3_0 * s0 * ws3;

                if tile_rows > 1 {
                    let s1 = decode_e8m0fnu(input_scales[r1 * act_blocks + act_block]);
                    acc1 += b0_1 * s1 * ws0;
                    acc1 += b1_1 * s1 * ws1;
                    acc1 += b2_1 * s1 * ws2;
                    acc1 += b3_1 * s1 * ws3;
                }
                if tile_rows > 2 {
                    let s2 = decode_e8m0fnu(input_scales[r2 * act_blocks + act_block]);
                    acc2 += b0_2 * s2 * ws0;
                    acc2 += b1_2 * s2 * ws1;
                    acc2 += b2_2 * s2 * ws2;
                    acc2 += b3_2 * s2 * ws3;
                }
                if tile_rows > 3 {
                    let s3 = decode_e8m0fnu(input_scales[r3 * act_blocks + act_block]);
                    acc3 += b0_3 * s3 * ws0;
                    acc3 += b1_3 * s3 * ws1;
                    acc3 += b2_3 * s3 * ws2;
                    acc3 += b3_3 * s3 * ws3;
                }
            }
        }
        if lane == 0 {
            unsafe {
                *output.as_mut_ptr().add(r0 * out_features + output_row) = f32_to_bf16_rne(acc0);
                if tile_rows > 1 {
                    *output.as_mut_ptr().add(r1 * out_features + output_row) =
                        f32_to_bf16_rne(acc1);
                }
                if tile_rows > 2 {
                    *output.as_mut_ptr().add(r2 * out_features + output_row) =
                        f32_to_bf16_rne(acc2);
                }
                if tile_rows > 3 {
                    *output.as_mut_ptr().add(r3 * out_features + output_row) =
                        f32_to_bf16_rne(acc3);
                }
            }
        }
    }

    #[kernel]
    pub fn swiglu_route_bf16(
        gate: &[u16],
        up: &[u16],
        mut output: DisjointSlice<u16>,
        route_weight: f32,
    ) {
        let index = thread::index_1d();
        let index_raw = index.get();
        let Some(value) = output.get_mut(index) else {
            return;
        };
        if index_raw >= gate.len() || index_raw >= up.len() {
            return;
        }
        let gate = bf16_to_f32(gate[index_raw]).min(10.0);
        // Match `swiglu_route_bf16` PTX `max.f32`/`min.f32` semantics without
        // introducing `core::f32::clamp`'s panic check in device codegen.
        #[allow(clippy::manual_clamp)]
        let up = bf16_to_f32(up[index_raw]).max(-10.0).min(10.0);
        *value = f32_to_bf16_rne(gate / (1.0 + libm::expf(-gate)) * up * route_weight);
    }

    /// Capacity-aware raw FP8 activation quantizer for variable-row batched experts.
    #[kernel]
    pub fn quantize_v4_activation_raw_n(
        input: &[u16],
        mut output: DisjointSlice<u8>,
        mut scales: DisjointSlice<u8>,
        groups: u32,
    ) {
        const BLOCK: usize = 128;
        let tid = thread::index_1d().get() as usize;
        let group = tid / 32;
        let lane = warp::lane_id() as usize;
        let groups = groups as usize;
        if group >= groups
            || groups * BLOCK > input.len()
            || groups * BLOCK > output.len()
            || groups > scales.len()
        {
            return;
        }
        let start = group * BLOCK;
        let mut amax = 0.0_f32;
        let mut offset = lane;
        while offset < BLOCK {
            amax = amax.max(bf16_to_f32(input[start + offset]).abs());
            offset += 32;
        }
        amax = amax.max(warp::shuffle_xor_f32(amax, 16));
        amax = amax.max(warp::shuffle_xor_f32(amax, 8));
        amax = amax.max(warp::shuffle_xor_f32(amax, 4));
        amax = amax.max(warp::shuffle_xor_f32(amax, 2));
        amax = amax.max(warp::shuffle_xor_f32(amax, 1));
        let scale = pow2_ceil(amax.max(1e-4) / 448.0);
        unsafe {
            if lane == 0 {
                *scales.as_mut_ptr().add(group) = encode_e8m0_power_of_two(scale);
            }
            let mut offset = lane;
            while offset < BLOCK {
                *output.as_mut_ptr().add(start + offset) =
                    quantize_e4m3fn_bits(bf16_to_f32(input[start + offset]) / scale);
                offset += 32;
            }
        }
    }

    /// Capacity-aware vectorized bit-exact FP4 block32 GEMM for variable-row batched experts.
    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn matvec_v4_fp4_block32_rows(
        input: &[u8],
        input_scales: &[u8],
        packed: &[u8],
        scales: &[u8],
        mut output: DisjointSlice<u16>,
        rows: u32,
        in_features: u32,
        out_features: u32,
    ) {
        const WEIGHT_BLOCK: usize = 32;
        const ACTIVATION_BLOCK: usize = 128;
        const ROW_TILE: usize = 4;
        let thread_index = thread::index_1d().get() as usize;
        let warp_index = thread_index / 32;
        let lane = warp::lane_id() as usize;
        let rows = rows as usize;
        let in_features = in_features as usize;
        let out_features = out_features as usize;
        if rows == 0
            || in_features == 0
            || !in_features.is_multiple_of(ACTIVATION_BLOCK)
            || out_features == 0
        {
            return;
        }
        let act_blocks = in_features / ACTIVATION_BLOCK;
        let row_tiles = rows.div_ceil(ROW_TILE);
        if rows * in_features > input.len()
            || rows * act_blocks > input_scales.len()
            || rows * out_features > output.len()
            || packed.len() != out_features * in_features / 2
            || scales.len() != out_features * in_features / WEIGHT_BLOCK
            || warp_index >= row_tiles * out_features
        {
            return;
        }
        let row_base = (warp_index / out_features) * ROW_TILE;
        let output_row = warp_index % out_features;
        let packed_row = output_row * (in_features / 2);
        let scale_row = output_row * (in_features / WEIGHT_BLOCK);
        let tile_rows = (rows - row_base).min(ROW_TILE);

        if tile_rows == 1 {
            let input_row = row_base * in_features;
            let scale_in_row = row_base * act_blocks;
            let mut acc = 0.0_f32;
            for act_block in 0..act_blocks {
                let (in4, pk2) = unsafe {
                    let in4 = *(input.as_ptr().add(input_row + act_block * 128 + lane * 4)
                        as *const u32);
                    let pk2 = *(packed.as_ptr().add(packed_row + act_block * 64 + lane * 2)
                        as *const u16);
                    (in4, pk2)
                };
                let w0 = decode_fp4_nibble((pk2 & 0x0f) as u8);
                let w1 = decode_fp4_nibble(((pk2 >> 4) & 0x0f) as u8);
                let w2 = decode_fp4_nibble(((pk2 >> 8) & 0x0f) as u8);
                let w3 = decode_fp4_nibble(((pk2 >> 12) & 0x0f) as u8);
                let (b0, b1, b2, b3) = reduce_fp4_block32_x4(in4, w0, w1, w2, w3);
                if lane == 0 {
                    let act_scale = decode_e8m0fnu(input_scales[scale_in_row + act_block]);
                    let ws = unsafe {
                        *(scales.as_ptr().add(scale_row + act_block * 4) as *const u32)
                    };
                    acc += b0 * act_scale * decode_e8m0fnu((ws & 0xff) as u8);
                    acc += b1 * act_scale * decode_e8m0fnu(((ws >> 8) & 0xff) as u8);
                    acc += b2 * act_scale * decode_e8m0fnu(((ws >> 16) & 0xff) as u8);
                    acc += b3 * act_scale * decode_e8m0fnu((ws >> 24) as u8);
                }
            }
            if lane == 0 {
                unsafe {
                    *output.as_mut_ptr().add(row_base * out_features + output_row) =
                        f32_to_bf16_rne(acc);
                }
            }
            return;
        }

        let r0 = row_base;
        let r1 = if tile_rows > 1 { row_base + 1 } else { r0 };
        let r2 = if tile_rows > 2 { row_base + 2 } else { r0 };
        let r3 = if tile_rows > 3 { row_base + 3 } else { r0 };
        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;
        for act_block in 0..act_blocks {
            let pk2 = unsafe {
                *(packed.as_ptr().add(packed_row + act_block * 64 + lane * 2) as *const u16)
            };
            let w0 = decode_fp4_nibble((pk2 & 0x0f) as u8);
            let w1 = decode_fp4_nibble(((pk2 >> 4) & 0x0f) as u8);
            let w2 = decode_fp4_nibble(((pk2 >> 8) & 0x0f) as u8);
            let w3 = decode_fp4_nibble(((pk2 >> 12) & 0x0f) as u8);
            let col_off = act_block * 128 + lane * 4;
            let in0 = unsafe { *(input.as_ptr().add(r0 * in_features + col_off) as *const u32) };
            let in1 = unsafe { *(input.as_ptr().add(r1 * in_features + col_off) as *const u32) };
            let in2 = unsafe { *(input.as_ptr().add(r2 * in_features + col_off) as *const u32) };
            let in3 = unsafe { *(input.as_ptr().add(r3 * in_features + col_off) as *const u32) };

            let (b0_0, b1_0, b2_0, b3_0) = reduce_fp4_block32_x4(in0, w0, w1, w2, w3);
            let (b0_1, b1_1, b2_1, b3_1) = reduce_fp4_block32_x4(in1, w0, w1, w2, w3);
            let (b0_2, b1_2, b2_2, b3_2) = reduce_fp4_block32_x4(in2, w0, w1, w2, w3);
            let (b0_3, b1_3, b2_3, b3_3) = reduce_fp4_block32_x4(in3, w0, w1, w2, w3);

            if lane == 0 {
                let ws =
                    unsafe { *(scales.as_ptr().add(scale_row + act_block * 4) as *const u32) };
                let ws0 = decode_e8m0fnu((ws & 0xff) as u8);
                let ws1 = decode_e8m0fnu(((ws >> 8) & 0xff) as u8);
                let ws2 = decode_e8m0fnu(((ws >> 16) & 0xff) as u8);
                let ws3 = decode_e8m0fnu((ws >> 24) as u8);

                let s0 = decode_e8m0fnu(input_scales[r0 * act_blocks + act_block]);
                acc0 += b0_0 * s0 * ws0;
                acc0 += b1_0 * s0 * ws1;
                acc0 += b2_0 * s0 * ws2;
                acc0 += b3_0 * s0 * ws3;

                if tile_rows > 1 {
                    let s1 = decode_e8m0fnu(input_scales[r1 * act_blocks + act_block]);
                    acc1 += b0_1 * s1 * ws0;
                    acc1 += b1_1 * s1 * ws1;
                    acc1 += b2_1 * s1 * ws2;
                    acc1 += b3_1 * s1 * ws3;
                }
                if tile_rows > 2 {
                    let s2 = decode_e8m0fnu(input_scales[r2 * act_blocks + act_block]);
                    acc2 += b0_2 * s2 * ws0;
                    acc2 += b1_2 * s2 * ws1;
                    acc2 += b2_2 * s2 * ws2;
                    acc2 += b3_2 * s2 * ws3;
                }
                if tile_rows > 3 {
                    let s3 = decode_e8m0fnu(input_scales[r3 * act_blocks + act_block]);
                    acc3 += b0_3 * s3 * ws0;
                    acc3 += b1_3 * s3 * ws1;
                    acc3 += b2_3 * s3 * ws2;
                    acc3 += b3_3 * s3 * ws3;
                }
            }
        }
        if lane == 0 {
            unsafe {
                *output.as_mut_ptr().add(r0 * out_features + output_row) = f32_to_bf16_rne(acc0);
                if tile_rows > 1 {
                    *output.as_mut_ptr().add(r1 * out_features + output_row) =
                        f32_to_bf16_rne(acc1);
                }
                if tile_rows > 2 {
                    *output.as_mut_ptr().add(r2 * out_features + output_row) =
                        f32_to_bf16_rne(acc2);
                }
                if tile_rows > 3 {
                    *output.as_mut_ptr().add(r3 * out_features + output_row) =
                        f32_to_bf16_rne(acc3);
                }
            }
        }
    }

    #[kernel]
    pub fn swiglu_route_bf16_batched_n(
        gate: &[u16],
        up: &[u16],
        route_weights: &[f32],
        mut output: DisjointSlice<u16>,
        rows: u32,
        row_width: u32,
    ) {
        let index = thread::index_1d();
        let index_raw = index.get();
        let rows = rows as usize;
        let row_width = row_width as usize;
        let total = rows * row_width;
        let Some(value) = output.get_mut(index) else {
            return;
        };
        if row_width == 0
            || index_raw >= total
            || index_raw >= gate.len()
            || index_raw >= up.len()
        {
            return;
        }
        let row = index_raw / row_width;
        if row >= route_weights.len() {
            return;
        }
        let gate = bf16_to_f32(gate[index_raw]).min(10.0);
        // Match `swiglu_route_bf16` PTX `max.f32`/`min.f32` semantics without
        // introducing `core::f32::clamp`'s panic check in device codegen.
        #[allow(clippy::manual_clamp)]
        let up = bf16_to_f32(up[index_raw]).max(-10.0).min(10.0);
        *value = f32_to_bf16_rne(gate / (1.0 + libm::expf(-gate)) * up * route_weights[row]);
    }

    #[kernel]
    pub fn bf16_to_f32_rows_n(input: &[u16], mut output: DisjointSlice<f32>, count: u32) {
        let index = thread::index_1d();
        let index_raw = index.get();
        let count = count as usize;
        let Some(value) = output.get_mut(index) else {
            return;
        };
        if index_raw < count && index_raw < input.len() {
            *value = bf16_to_f32(input[index_raw]);
        }
    }

    /// Canonical GPU MoE reduction: sums six routed FP32 outputs (pre-sorted in
    /// ascending expert_id order by caller) then adds the shared BF16 output
    /// promoted to FP32, matching `reduce_moe_canonical_for` bit-for-bit.
    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn reduce_moe_canonical_v4_bf16(
        r0: &[f32],
        r1: &[f32],
        r2: &[f32],
        r3: &[f32],
        r4: &[f32],
        r5: &[f32],
        shared_bf16: &[u16],
        mut output: DisjointSlice<u16>,
    ) {
        let index = thread::index_1d().get() as usize;
        if index >= output.len()
            || index >= r0.len()
            || index >= r1.len()
            || index >= r2.len()
            || index >= r3.len()
            || index >= r4.len()
            || index >= r5.len()
            || index >= shared_bf16.len()
        {
            return;
        }
        let mut sum = 0.0_f32;
        sum = cuda_device::float::add_rn_f32(sum, r0[index]);
        sum = cuda_device::float::add_rn_f32(sum, r1[index]);
        sum = cuda_device::float::add_rn_f32(sum, r2[index]);
        sum = cuda_device::float::add_rn_f32(sum, r3[index]);
        sum = cuda_device::float::add_rn_f32(sum, r4[index]);
        sum = cuda_device::float::add_rn_f32(sum, r5[index]);
        sum = cuda_device::float::add_rn_f32(sum, bf16_to_f32(shared_bf16[index]));
        unsafe {
            *output.as_mut_ptr().add(index) = f32_to_bf16_rne(sum);
        }
    }

    /// Batched canonical MoE reduction across `rows` prefill tokens on GPU.
    /// `contrib_f32` is `[rows, experts_per_token, hidden]`, `sorted_slots` is
    /// `[rows, experts_per_token]` giving route slots ordered by ascending
    /// `expert_id` for each row, and `shared_bf16` is `[rows, hidden]`.
    #[kernel]
    pub fn reduce_moe_canonical_chunk_v4_bf16(
        contrib_f32: &[f32],
        sorted_slots: &[i32],
        shared_bf16: &[u16],
        mut output: DisjointSlice<u16>,
        rows: u32,
        hidden: u32,
        experts_per_token: u32,
    ) {
        let index = thread::index_1d().get() as usize;
        let rows = rows as usize;
        let hidden = hidden as usize;
        let ept = experts_per_token as usize;
        let total = rows * hidden;
        if rows == 0
            || hidden == 0
            || ept == 0
            || index >= total
            || contrib_f32.len() < rows * ept * hidden
            || sorted_slots.len() < rows * ept
            || shared_bf16.len() < total
            || output.len() < total
        {
            return;
        }
        let row = index / hidden;
        let col = index % hidden;
        let slot_base = row * ept;
        let contrib_base = row * ept * hidden;
        let mut sum = 0.0_f32;
        for k in 0..ept {
            let slot = sorted_slots[slot_base + k] as usize;
            if slot < ept {
                sum = cuda_device::float::add_rn_f32(
                    sum,
                    contrib_f32[contrib_base + slot * hidden + col],
                );
            }
        }
        sum = cuda_device::float::add_rn_f32(sum, bf16_to_f32(shared_bf16[index]));
        unsafe {
            *output.as_mut_ptr().add(index) = f32_to_bf16_rne(sum);
        }
    }

    /// Resident BF16 Final Head GEMV: coalesced shared-memory tile load (128 rows x 64 cols)
    /// with bank-conflict-free stride-66 layout and exact 0..in_features IEEE-754 left-fold
    /// matching `canonical_final_head_row_dot` bit-for-bit.
    #[kernel]
    pub fn matvec_bf16_canonical_v4(
        input: &[u16],
        weight: &[u16],
        mut output: DisjointSlice<f32>,
        in_features: u32,
        out_features: u32,
    ) {
        const TILE_ROWS: usize = 128;
        const TILE_K: usize = 64;
        const TILE_STRIDE: usize = 66;
        static mut WEIGHT_TILE: SharedArray<u16, { TILE_ROWS * TILE_STRIDE }> = SharedArray::UNINIT;
        static mut INPUT_TILE: SharedArray<u16, TILE_K> = SharedArray::UNINIT;

        let in_features = in_features as usize;
        let out_features = out_features as usize;
        if in_features == 0
            || out_features == 0
            || input.len() != in_features
            || weight.len() != out_features * in_features
            || output.len() != out_features
        {
            return;
        }
        let row_base = (thread::blockIdx_x() as usize) * TILE_ROWS;
        let tid = thread::threadIdx_x() as usize;
        let warp_id = tid / 32;
        let lane = tid % 32;
        let my_row = row_base + tid;
        let even_in = in_features.is_multiple_of(2);
        let mut sum = 0.0_f32;
        let mut k_base = 0_usize;
        while k_base < in_features {
            let k_len = (in_features - k_base).min(TILE_K);
            if tid < k_len {
                unsafe {
                    INPUT_TILE[tid] = input[k_base + tid];
                }
            }
            let mut r = warp_id;
            while r < TILE_ROWS {
                let global_row = row_base + r;
                if global_row < out_features {
                    let col_pair = lane * 2;
                    if even_in && col_pair + 1 < k_len {
                        let word = unsafe {
                            *(weight
                                .as_ptr()
                                .add(global_row * in_features + k_base + col_pair)
                                as *const u32)
                        };
                        unsafe {
                            WEIGHT_TILE[r * TILE_STRIDE + col_pair] = (word & 0xffff) as u16;
                            WEIGHT_TILE[r * TILE_STRIDE + col_pair + 1] = (word >> 16) as u16;
                        }
                    } else {
                        if col_pair < k_len {
                            unsafe {
                                WEIGHT_TILE[r * TILE_STRIDE + col_pair] =
                                    weight[global_row * in_features + k_base + col_pair];
                            }
                        }
                        if col_pair + 1 < k_len {
                            unsafe {
                                WEIGHT_TILE[r * TILE_STRIDE + col_pair + 1] =
                                    weight[global_row * in_features + k_base + col_pair + 1];
                            }
                        }
                    }
                }
                r += 4;
            }
            thread::sync_threads();
            if my_row < out_features {
                let tile_row = tid * TILE_STRIDE;
                let mut k = 0_usize;
                while k < k_len {
                    let a = bf16_to_f32(unsafe { INPUT_TILE[k] });
                    let b = bf16_to_f32(unsafe { WEIGHT_TILE[tile_row + k] });
                    let prod = cuda_device::float::mul_rn_f32(a, b);
                    sum = cuda_device::float::add_rn_f32(sum, prod);
                    k += 1;
                }
            }
            thread::sync_threads();
            k_base += TILE_K;
        }
        if my_row < out_features {
            unsafe {
                *output.as_mut_ptr().add(my_row) = sum;
            }
        }
    }

    #[kernel]
    pub fn bf16_to_f32_rows(input: &[u16], mut output: DisjointSlice<f32>) {
        let index = thread::index_1d();
        let index_raw = index.get();
        let Some(value) = output.get_mut(index) else {
            return;
        };
        if index_raw < input.len() {
            *value = bf16_to_f32(input[index_raw]);
        }
    }

    #[kernel]
    pub fn add_in_place(mut x: DisjointSlice<f32>, t: &[f32]) {
        let index = thread::index_1d();
        let index_raw = index.get();
        if let Some(value) = x.get_mut(index) {
            *value += t[index_raw];
        }
    }

    #[kernel]
    pub fn fill_f32(mut output: DisjointSlice<f32>, value: f32) {
        let index = thread::index_1d().get() as usize;
        if index < output.len() {
            unsafe { *output.as_mut_ptr().add(index) = value };
        }
    }

    #[kernel]
    pub fn fill_u32(mut output: DisjointSlice<u32>, value: u32) {
        let index = thread::index_1d().get() as usize;
        if index < output.len() {
            unsafe { *output.as_mut_ptr().add(index) = value };
        }
    }

    #[kernel]
    pub fn silu_mul_in_place(mut gate: DisjointSlice<f32>, up: &[f32]) {
        let index = thread::index_1d();
        let index_raw = index.get();
        if let Some(value) = gate.get_mut(index) {
            let input = *value;
            *value = (input / (1.0 + libm::expf(-input))) * up[index_raw];
        }
    }

    #[kernel]
    pub fn rows_add_in_place(mut x: DisjointSlice<f32>, partial: &[f32], rows: &[i32], d: u32) {
        let index = thread::index_1d();
        let index_raw = index.get();
        if index_raw >= partial.len() {
            return;
        }
        let d = d as usize;
        let partial_row = index_raw / d;
        let x_index = rows[partial_row] as usize * d + index_raw % d;
        // SAFETY: launch_rows_add proves d, lengths, and row targets before enqueueing.
        unsafe { *x.as_mut_ptr().add(x_index) += partial[index_raw] }
    }

    #[kernel]
    pub fn decode_v4_fp4_blockwise(
        packed: &[u8],
        scales: &[u8],
        mut output: DisjointSlice<f32>,
        logical_cols: u32,
    ) {
        let index = thread::index_1d();
        let index_raw = index.get();
        let Some(value) = output.get_mut(index) else {
            return;
        };
        let logical_cols = logical_cols as usize;
        let row = index_raw / logical_cols;
        let column = index_raw % logical_cols;
        let byte = packed[row * (logical_cols / 2) + column / 2];
        let nibble = if column % 2 == 0 {
            byte & 0x0f
        } else {
            byte >> 4
        };
        let magnitude = match nibble & 0x07 {
            0 => 0.0,
            1 => 0.5,
            2 => 1.0,
            3 => 1.5,
            4 => 2.0,
            5 => 3.0,
            6 => 4.0,
            _ => 6.0,
        };
        let fp4 = if magnitude == 0.0 || nibble & 0x08 == 0 {
            magnitude
        } else {
            -magnitude
        };
        let scale = scales[row * (logical_cols / 32) + column / 32];
        // E8M0's stored exponent matches the exponent field in an f32 power of two.
        *value = fp4 * f32::from_bits((scale as u32) << 23);
    }

    #[kernel]
    pub fn rmsnorm_v4_bf16(
        input: &[u16],
        norm: &[u16],
        mut output: DisjointSlice<u16>,
        hidden: u32,
    ) {
        let row = thread::index_1d().get() as usize;
        let hidden = hidden as usize;
        let start = row * hidden;
        let unit_rms = norm.is_empty();
        if start + hidden > input.len()
            || (!unit_rms && norm.len() != hidden)
            || start + hidden > output.len()
        {
            return;
        }
        let mut square_sum = 0.0;
        if unit_rms {
            for column in 0..hidden {
                let value = f32::from_bits((input[start + column] as u32) << 16);
                square_sum += bf16_to_f32(f32_to_bf16_rne(value * value));
            }
        } else {
            square_sum = pytorch_square_sum_bf16(input, start, hidden);
        }
        let inv_rms = if unit_rms {
            let mean = bf16_to_f32(f32_to_bf16_rne(square_sum / hidden as f32));
            let mean_eps = bf16_to_f32(f32_to_bf16_rne(mean + 1e-6));
            bf16_to_f32(f32_to_bf16_rne(1.0 / sqrt_newton(mean_eps)))
        } else {
            // The pinned RMSNorm evaluates rsqrt directly in FP32.  The
            // Newton reciprocal-sqrt path is one ULP high on L1's exact FFN
            // input and crosses three BF16 output boundaries.
            mhc_committed_rsqrt(square_sum / hidden as f32 + 1e-6)
        };
        for column in 0..hidden {
            let normalized = f32::from_bits((input[start + column] as u32) << 16) * inv_rms;
            let value = if unit_rms {
                normalized
            } else {
                normalized * f32::from_bits((norm[column] as u32) << 16)
            };
            let bits = value.to_bits();
            // SAFETY: the row bounds above prove this output index is valid.
            unsafe {
                *output.as_mut_ptr().add(start + column) =
                    ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16;
            }
        }
    }

    #[kernel]
    pub fn rope_v4_bf16(
        input: &[u16],
        freqs_cis_f32_pairs: &[f32],
        mut output: DisjointSlice<u16>,
        heads: u32,
        head_dim: u32,
    ) {
        const ROPE_DIM: usize = 64;
        let heads = heads as usize;
        let head_dim = head_dim as usize;
        let index = thread::index_1d();
        let offset = index.get() as usize;
        let row_width = heads * head_dim;
        if heads == 0
            || head_dim < ROPE_DIM
            || input.len() % row_width != 0
            || input.len() / row_width == 0
            || input.len() / row_width > 4
            || output.len() != input.len()
            || freqs_cis_f32_pairs.len() != input.len() / row_width * ROPE_DIM
        {
            return;
        }
        let Some(destination) = output.get_mut(index) else {
            return;
        };
        let dimension = offset % head_dim;
        if dimension < head_dim - ROPE_DIM {
            *destination = input[offset];
            return;
        }
        let position = offset / row_width;
        let pair_dimension = (dimension - (head_dim - ROPE_DIM)) / 2;
        let pair_start = offset - (dimension & 1);
        let frequency = position * ROPE_DIM + pair_dimension * 2;
        let real = bf16_to_f32(input[pair_start]);
        let imaginary = bf16_to_f32(input[pair_start + 1]);
        let cosine = freqs_cis_f32_pairs[frequency];
        let sine = freqs_cis_f32_pairs[frequency + 1];
        let product_0 = if dimension & 1 == 0 {
            real * cosine
        } else {
            real * sine
        };
        let product_1 = if dimension & 1 == 0 {
            imaginary * sine
        } else {
            imaginary * cosine
        };
        // SAFETY: volatile reads of initialized locals preserve the official
        // two-rounded-products order instead of contracting this into FMA.
        let product_0 = unsafe { core::ptr::read_volatile(&product_0) };
        let product_1 = unsafe { core::ptr::read_volatile(&product_1) };
        let rotated = if dimension & 1 == 0 {
            product_0 - product_1
        } else {
            product_0 + product_1
        };
        *destination = f32_to_bf16_rne(rotated);
    }

    #[kernel]
    pub fn causal_topk_v4_i32(mut output: DisjointSlice<i32>) {
        let index = thread::index_1d();
        let offset = index.get() as usize;
        if output.len() != 16 {
            return;
        }
        let Some(destination) = output.get_mut(index) else {
            return;
        };
        let row = offset / 4;
        let column = offset % 4;
        *destination = if column <= row { column as i32 } else { -1 };
    }

    #[kernel]
    pub fn sparse_attn_v4_bf16(
        q: &[u16],
        kv: &[u16],
        attn_sink: &[f32],
        topk: &[i32],
        mut output: DisjointSlice<u16>,
        topk_per_row: u32,
        heads: u32,
        dim: u32,
    ) {
        let heads = heads as usize;
        let dim = dim as usize;
        const SCALE: f32 = 0.044_194_173;
        let index = thread::index_1d().get() as usize;
        let topk_per_row = topk_per_row as usize;
        if heads == 0
            || dim == 0
            || q.len() != output.len()
            || q.len() % (heads * dim) != 0
            || kv.len() % dim != 0
            || attn_sink.len() != heads
            || topk_per_row == 0
            || topk.len() < q.len() / (heads * dim) * topk_per_row
            || index >= output.len()
        {
            return;
        }
        let row = index / (heads * dim);
        let head = index / dim % heads;
        let dimension = index % dim;
        let q_start = (row * heads + head) * dim;
        let mut score_max = f32::NEG_INFINITY;
        let mut valid = 0;
        for slot in 0..topk_per_row {
            let key = topk[row * topk_per_row + slot];
            if key < 0 || key as usize >= kv.len() / dim {
                continue;
            }
            let mut score = 0.0_f32;
            for column in 0..dim {
                score +=
                    bf16_to_f32(q[q_start + column]) * bf16_to_f32(kv[key as usize * dim + column]);
            }
            score *= SCALE;
            score_max = score_max.max(score);
            valid += 1;
        }
        if valid == 0 {
            unsafe { *output.as_mut_ptr().add(index) = 0 }
            return;
        }
        let mut numerator = 0.0_f32;
        let mut denominator = 0.0_f32;
        for slot in 0..topk_per_row {
            let key = topk[row * topk_per_row + slot];
            if key < 0 || key as usize >= kv.len() / dim {
                continue;
            }
            let mut score = 0.0_f32;
            for column in 0..dim {
                score +=
                    bf16_to_f32(q[q_start + column]) * bf16_to_f32(kv[key as usize * dim + column]);
            }
            let probability = libm::expf(score * SCALE - score_max);
            denominator += probability;
            numerator += probability * bf16_to_f32(kv[key as usize * dim + dimension]);
        }
        denominator += libm::expf(attn_sink[head] - score_max);
        unsafe {
            *output.as_mut_ptr().add(index) = f32_to_bf16_rne(numerator / denominator);
        }
    }

    // Candidate arm: retain the scalar kernel above as the reference.  These
    // three phases only materialize values that the reference recomputes for
    // every output dimension; every floating-point chain keeps its order.
    #[kernel]
    pub fn sparse_attn_v4_reference_state(
        q: &[u16],
        kv: &[u16],
        attn_sink: &[f32],
        topk: &[i32],
        mut scores: DisjointSlice<f32>,
        mut probabilities: DisjointSlice<f32>,
        mut denominators: DisjointSlice<f32>,
        mut valid_counts: DisjointSlice<u32>,
        topk_per_row: u32,
        heads: u32,
        dim: u32,
    ) {
        let heads = heads as usize;
        let dim = dim as usize;
        const SCALE: f32 = 0.044_194_173;
        let index = thread::index_1d().get() as usize;
        let topk_per_row = topk_per_row as usize;
        let rows = denominators.len() / heads.max(1);
        if heads == 0
            || dim == 0
            || rows == 0
            || q.len() != rows * heads * dim
            || kv.len() % dim != 0
            || attn_sink.len() != heads
            || topk_per_row == 0
            || topk.len() < rows * topk_per_row
            || scores.len() < rows * heads * topk_per_row
            || probabilities.len() < rows * heads * topk_per_row
            || valid_counts.len() != rows * heads
            || index >= denominators.len()
        {
            return;
        }
        let row = index / heads;
        let head = index % heads;
        let q_start = (row * heads + head) * dim;
        let mut score_max = f32::NEG_INFINITY;
        let mut valid = 0_u32;
        for slot in 0..topk_per_row {
            let key = topk[row * topk_per_row + slot];
            if key < 0 || key as usize >= kv.len() / dim {
                continue;
            }
            let mut score = 0.0_f32;
            for column in 0..dim {
                score +=
                    bf16_to_f32(q[q_start + column]) * bf16_to_f32(kv[key as usize * dim + column]);
            }
            unsafe { *scores.as_mut_ptr().add(index * topk_per_row + slot) = score }
            score *= SCALE;
            score_max = score_max.max(score);
            valid += 1;
        }
        if valid == 0 {
            unsafe {
                *denominators.as_mut_ptr().add(index) = 0.0;
                *valid_counts.as_mut_ptr().add(index) = 0;
            }
            return;
        }
        let mut denominator = 0.0_f32;
        for slot in 0..topk_per_row {
            let key = topk[row * topk_per_row + slot];
            if key < 0 || key as usize >= kv.len() / dim {
                continue;
            }
            let mut score = 0.0_f32;
            for column in 0..dim {
                score +=
                    bf16_to_f32(q[q_start + column]) * bf16_to_f32(kv[key as usize * dim + column]);
            }
            let probability = libm::expf(score * SCALE - score_max);
            unsafe {
                *probabilities.as_mut_ptr().add(index * topk_per_row + slot) = probability;
            }
            denominator += probability;
        }
        denominator += libm::expf(attn_sink[head] - score_max);
        unsafe {
            *denominators.as_mut_ptr().add(index) = denominator;
            *valid_counts.as_mut_ptr().add(index) = valid;
        }
    }

    #[kernel]
    pub fn sparse_attn_v4_scores(
        q: &[u16],
        kv: &[u16],
        topk: &[i32],
        mut scores: DisjointSlice<f32>,
        topk_per_row: u32,
        heads: u32,
        dim: u32,
    ) {
        let heads = heads as usize;
        let dim = dim as usize;
        let index = thread::index_1d().get() as usize;
        let topk_per_row = topk_per_row as usize;
        if heads == 0 || dim == 0 {
            return;
        }
        let score_width = heads * topk_per_row;
        let score_len = q.len() / (heads * dim) * score_width;
        if q.len() % (heads * dim) != 0
            || kv.len() % dim != 0
            || topk_per_row == 0
            || topk.len() < q.len() / (heads * dim) * topk_per_row
            || scores.len() < score_len
            || index >= score_len
        {
            return;
        }
        let row = index / score_width;
        let head = index / topk_per_row % heads;
        let slot = index % topk_per_row;
        let key = topk[row * topk_per_row + slot];
        let score = if key < 0 || key as usize >= kv.len() / dim {
            0.0_f32
        } else {
            let q_start = (row * heads + head) * dim;
            let mut score = 0.0_f32;
            for column in 0..dim {
                score +=
                    bf16_to_f32(q[q_start + column]) * bf16_to_f32(kv[key as usize * dim + column]);
            }
            score
        };
        unsafe { *scores.as_mut_ptr().add(index) = score }
    }

    #[kernel]
    pub fn sparse_attn_v4_probabilities(
        scores: &[f32],
        kv: &[u16],
        attn_sink: &[f32],
        topk: &[i32],
        mut probabilities: DisjointSlice<f32>,
        mut denominators: DisjointSlice<f32>,
        mut valid_counts: DisjointSlice<u32>,
        topk_per_row: u32,
        heads: u32,
        dim: u32,
    ) {
        let heads = heads as usize;
        let dim = dim as usize;
        const SCALE: f32 = 0.044_194_173;
        let index = thread::index_1d().get() as usize;
        let topk_per_row = topk_per_row as usize;
        let rows = denominators.len() / heads.max(1);
        if heads == 0
            || dim == 0
            || rows == 0
            || denominators.len() != rows * heads
            || valid_counts.len() != rows * heads
            || attn_sink.len() != heads
            || kv.len() % dim != 0
            || topk_per_row == 0
            || topk.len() < rows * topk_per_row
            || scores.len() < rows * heads * topk_per_row
            || probabilities.len() < rows * heads * topk_per_row
            || index >= denominators.len()
        {
            return;
        }
        let row = index / heads;
        let mut score_max = f32::NEG_INFINITY;
        let mut valid = 0_u32;
        for slot in 0..topk_per_row {
            let key = topk[row * topk_per_row + slot];
            if key < 0 || key as usize >= kv.len() / dim {
                continue;
            }
            let score = scores[index * topk_per_row + slot] * SCALE;
            score_max = score_max.max(score);
            valid += 1;
        }
        if valid == 0 {
            unsafe {
                *denominators.as_mut_ptr().add(index) = 0.0;
                *valid_counts.as_mut_ptr().add(index) = 0;
            }
            return;
        }
        let mut denominator = 0.0_f32;
        for slot in 0..topk_per_row {
            let key = topk[row * topk_per_row + slot];
            if key < 0 || key as usize >= kv.len() / dim {
                continue;
            }
            let probability = libm::expf(scores[index * topk_per_row + slot] * SCALE - score_max);
            unsafe { *probabilities.as_mut_ptr().add(index * topk_per_row + slot) = probability }
            denominator += probability;
        }
        denominator += libm::expf(attn_sink[index % heads] - score_max);
        unsafe {
            *denominators.as_mut_ptr().add(index) = denominator;
            *valid_counts.as_mut_ptr().add(index) = valid;
        }
    }

    #[kernel]
    pub fn sparse_attn_v4_values(
        kv: &[u16],
        topk: &[i32],
        probabilities: &[f32],
        denominators: &[f32],
        valid_counts: &[u32],
        mut output: DisjointSlice<u16>,
        topk_per_row: u32,
        heads: u32,
        dim: u32,
    ) {
        let heads = heads as usize;
        let dim = dim as usize;
        let index = thread::index_1d().get() as usize;
        let topk_per_row = topk_per_row as usize;
        if heads == 0 || dim == 0 {
            return;
        }
        let rows = output.len() / (heads * dim);
        if output.len() != rows * heads * dim
            || kv.len() % dim != 0
            || topk_per_row == 0
            || topk.len() < rows * topk_per_row
            || probabilities.len() < rows * heads * topk_per_row
            || denominators.len() != rows * heads
            || valid_counts.len() != rows * heads
            || index >= output.len()
        {
            return;
        }
        let row = index / (heads * dim);
        let head = index / dim % heads;
        let dimension = index % dim;
        let head_index = row * heads + head;
        if valid_counts[head_index] == 0 {
            unsafe { *output.as_mut_ptr().add(index) = 0 }
            return;
        }
        let mut numerator = 0.0_f32;
        for slot in 0..topk_per_row {
            let key = topk[row * topk_per_row + slot];
            if key < 0 || key as usize >= kv.len() / dim {
                continue;
            }
            numerator += probabilities[head_index * topk_per_row + slot]
                * bf16_to_f32(kv[key as usize * dim + dimension]);
        }
        unsafe {
            *output.as_mut_ptr().add(index) = f32_to_bf16_rne(numerator / denominators[head_index]);
        }
    }

    #[kernel]
    pub fn wo_a_v4_bf16(
        input: &[u16],
        weight: &[u16],
        mut output: DisjointSlice<u16>,
        heads: u32,
        head_dim: u32,
        groups: u32,
        group_output: u32,
    ) {
        let heads = heads as usize;
        let head_dim = head_dim as usize;
        let groups = groups as usize;
        let group_output = group_output as usize;
        if heads == 0 || head_dim == 0 || groups == 0 || heads % groups != 0 {
            return;
        }
        let group_input = heads * head_dim / groups;
        let output_width = groups * group_output;
        let index = thread::index_1d().get() as usize;
        if input.len() % (heads * head_dim) != 0
            || weight.len() != output_width * group_input
            || output.len() != input.len() / (heads * head_dim) * output_width
            || index >= output.len()
        {
            return;
        }
        let row = index / output_width;
        let output_row = index % output_width;
        let group = output_row / group_output;
        let input_start = row * heads * head_dim + group * group_input;
        let weight_start = output_row * group_input;
        let mut accumulated = 0.0_f32;
        for column in 0..group_input {
            accumulated = cuda_device::float::fma_rn_f32(
                bf16_to_f32(input[input_start + column]),
                bf16_to_f32(weight[weight_start + column]),
                accumulated,
            );
        }
        unsafe { *output.as_mut_ptr().add(index) = f32_to_bf16_rne(accumulated) }
    }

    #[kernel]
    pub fn gate_logits_v4_bf16(
        input: &[u16],
        gate: &[u16],
        mut logits: DisjointSlice<f32>,
        hidden: u32,
        experts: u32,
    ) {
        let hidden = hidden as usize;
        let experts = experts as usize;
        const K_BLOCK: usize = 192;
        let index = thread::index_1d().get() as usize;
        if hidden == 0
            || experts == 0
            || input.len() % hidden != 0
            || gate.len() != experts * hidden
            || logits.len() != input.len() / hidden * experts
            || index >= logits.len()
        {
            return;
        }
        let row = index / experts;
        let expert = index % experts;
        let mut accumulated = 0.0_f32;
        let mut block = 0;
        while block < hidden {
            let mut partial = 0.0_f32;
            let end = (block + K_BLOCK).min(hidden);
            for column in block..end {
                partial = cuda_device::float::fma_rn_f32(
                    bf16_to_f32(input[row * hidden + column]),
                    bf16_to_f32(gate[expert * hidden + column]),
                    partial,
                );
            }
            accumulated += partial;
            block += K_BLOCK;
        }
        unsafe { *logits.as_mut_ptr().add(index) = accumulated }
    }

    #[kernel]
    pub fn hc_post_v4_bf16(
        input: &[u16],
        residual: &[u16],
        post: &[f32],
        comb: &[f32],
        mut output: DisjointSlice<u16>,
    ) {
        const HC: usize = 4;
        let index = thread::index_1d().get() as usize;
        if post.len() % HC != 0 {
            return;
        }
        let rows = post.len() / HC;
        if rows == 0 || input.len() % rows != 0 {
            return;
        }
        let hidden = input.len() / rows;
        if residual.len() != input.len() * HC
            || comb.len() != rows * HC * HC
            || output.len() != residual.len()
            || index >= output.len()
        {
            return;
        }
        let row = index / (HC * hidden);
        let copy = index / hidden % HC;
        let column = index % hidden;
        let residual_start = row * HC * hidden;
        let mut products = [0.0_f32; HC];
        for source in 0..HC {
            let product = comb[(row * HC + source) * HC + copy]
                * bf16_to_f32(residual[residual_start + source * hidden + column]);
            products[source] = unsafe { core::ptr::read_volatile(&product) };
        }
        // The pinned four-lane `torch.sum(..., dim=source_lane)` kernel folds
        // source lanes in order.  Each FP32 boundary is observable at BF16
        // RNE, so spell out the three rounded adds.
        let residual_sum01 = cuda_device::float::add_rn_f32(products[0], products[1]);
        let residual_sum012 = cuda_device::float::add_rn_f32(residual_sum01, products[2]);
        let residual_sum = cuda_device::float::add_rn_f32(residual_sum012, products[3]);
        let branch = post[row * HC + copy] * bf16_to_f32(input[row * hidden + column]);
        let branch = unsafe { core::ptr::read_volatile(&branch) };
        unsafe {
            *output.as_mut_ptr().add(index) = f32_to_bf16_rne(branch + residual_sum);
        }
    }

    /// Parity-only raw-word probe for one HC-post output.  It never feeds the
    /// model result and is launched only by the Flash L0 dump path.
    #[kernel]
    pub fn hc_post_v4_bf16_trace(
        input: &[u16],
        residual: &[u16],
        post: &[f32],
        comb: &[f32],
        audit_index: u32,
        mut audit: DisjointSlice<u32>,
    ) {
        const HC: usize = 4;
        const WORDS: usize = 21;
        if thread::index_1d().get() != 0 || audit.len() != WORDS || post.len() % HC != 0 {
            return;
        }
        let rows = post.len() / HC;
        if rows == 0
            || input.len() % rows != 0
            || residual.len() != input.len() * HC
            || comb.len() != rows * HC * HC
            || audit_index as usize >= residual.len()
        {
            return;
        }
        let hidden = input.len() / rows;
        let index = audit_index as usize;
        let row = index / (HC * hidden);
        let copy = index / hidden % HC;
        let column = index % hidden;
        let residual_start = row * HC * hidden;
        let branch_input = input[row * hidden + column];
        let branch = post[row * HC + copy] * bf16_to_f32(branch_input);
        let branch = unsafe { core::ptr::read_volatile(&branch) };
        let mut products = [0.0_f32; HC];
        unsafe {
            *audit.as_mut_ptr().add(0) = audit_index;
            *audit.as_mut_ptr().add(1) = branch_input as u32;
            *audit.as_mut_ptr().add(2) = post[row * HC + copy].to_bits();
            *audit.as_mut_ptr().add(3) = branch.to_bits();
            for source in 0..HC {
                let residual_bits = residual[residual_start + source * hidden + column];
                let coefficient = comb[(row * HC + source) * HC + copy];
                let product = coefficient * bf16_to_f32(residual_bits);
                products[source] = core::ptr::read_volatile(&product);
                *audit.as_mut_ptr().add(4 + source) = residual_bits as u32;
                *audit.as_mut_ptr().add(8 + source) = coefficient.to_bits();
                *audit.as_mut_ptr().add(12 + source) = products[source].to_bits();
            }
            let sum01 = cuda_device::float::add_rn_f32(products[0], products[1]);
            let sum012 = cuda_device::float::add_rn_f32(sum01, products[2]);
            let residual_sum = cuda_device::float::add_rn_f32(sum012, products[3]);
            *audit.as_mut_ptr().add(16) = sum01.to_bits();
            *audit.as_mut_ptr().add(17) = sum012.to_bits();
            *audit.as_mut_ptr().add(18) = residual_sum.to_bits();
            *audit.as_mut_ptr().add(19) = (branch + residual_sum).to_bits();
            *audit.as_mut_ptr().add(20) = f32_to_bf16_rne(branch + residual_sum) as u32;
        }
    }

    #[kernel]
    pub fn mhc_pre_v4_bf16(
        input: &[u16],
        hc_fn: &[f32],
        hc_scale: &[f32],
        hc_base: &[f32],
        mut collapsed: DisjointSlice<u16>,
        mut post: DisjointSlice<f32>,
        mut comb: DisjointSlice<f32>,
    ) {
        const HC: usize = 4;
        const MIX: usize = 24;
        const EPS: f32 = 1e-6;
        const K_BLOCK: usize = 192;
        let row = thread::index_1d().get() as usize;
        if hc_fn.len() % (MIX * HC) != 0 {
            return;
        }
        let h = hc_fn.len() / (MIX * HC);
        if h == 0
            || input.len() % (HC * h) != 0
            || row >= input.len() / (HC * h)
            || hc_scale.len() != 3
            || hc_base.len() != MIX
            || collapsed.len() != input.len() / HC
            || post.len() != input.len() / h
            || comb.len() != input.len() / (HC * h) * HC * HC
        {
            return;
        }
        let start = row * HC * h;
        let square = pytorch_square_sum_bf16(input, start, HC * h);
        let inv = 1.0 / sqrt_newton(square / (HC * h) as f32 + EPS);
        let mut mixes = [0.0; MIX];
        for out in 0..MIX {
            let mut dot = 0.0;
            let mut block = 0;
            while block < HC * h {
                let mut partial = 0.0;
                let end = (block + K_BLOCK).min(HC * h);
                for i in block..end {
                    partial = cuda_device::float::fma_rn_f32(
                        bf16_to_f32(input[start + i]),
                        hc_fn[out * HC * h + i],
                        partial,
                    );
                }
                dot += partial;
                block += K_BLOCK;
            }
            mixes[out] = dot * inv;
        }
        let mut pre = [0.0; HC];
        for i in 0..HC {
            pre[i] = 1.0 / (1.0 + libm::expf(-(mixes[i] * hc_scale[0] + hc_base[i]))) + EPS;
            unsafe {
                *post.as_mut_ptr().add(row * HC + i) =
                    2.0 / (1.0 + libm::expf(-(mixes[HC + i] * hc_scale[1] + hc_base[HC + i])));
            }
        }
        let base = row * HC * HC;
        for i in 0..HC {
            let mut max = f32::NEG_INFINITY;
            for j in 0..HC {
                let x = mixes[2 * HC + i * HC + j] * hc_scale[2] + hc_base[2 * HC + i * HC + j];
                unsafe {
                    *comb.as_mut_ptr().add(base + i * HC + j) = x;
                }
                max = max.max(x);
            }
            let mut sum = 0.0;
            for j in 0..HC {
                let x = libm::expf(unsafe { *comb.as_mut_ptr().add(base + i * HC + j) } - max);
                unsafe {
                    *comb.as_mut_ptr().add(base + i * HC + j) = x;
                }
                sum += x;
            }
            for j in 0..HC {
                unsafe {
                    let p = comb.as_mut_ptr().add(base + i * HC + j);
                    *p = *p / sum + EPS;
                }
            }
        }
        for step in 0..20 {
            for j in 0..HC {
                let mut sum = 0.0;
                for i in 0..HC {
                    unsafe { sum += *comb.as_mut_ptr().add(base + i * HC + j) }
                }
                for i in 0..HC {
                    unsafe {
                        let p = comb.as_mut_ptr().add(base + i * HC + j);
                        *p = *p / (sum + EPS)
                    }
                }
            }
            if step != 19 {
                for i in 0..HC {
                    let mut sum = 0.0;
                    for j in 0..HC {
                        unsafe { sum += *comb.as_mut_ptr().add(base + i * HC + j) }
                    }
                    for j in 0..HC {
                        unsafe {
                            let p = comb.as_mut_ptr().add(base + i * HC + j);
                            *p = *p / (sum + EPS)
                        }
                    }
                }
            }
        }
        for col in 0..h {
            let mut value = 0.0;
            for copy in 0..HC {
                value += pre[copy] * bf16_to_f32(input[start + copy * h + col]);
            }
            unsafe {
                *collapsed.as_mut_ptr().add(row * h + col) = f32_to_bf16_rne(value);
            }
        }
    }

    /// mHC's normalized linear stage only: [rows, 4, H] -> [rows, 24].
    #[kernel]
    pub fn mhc_linear_v4_bf16_scalar(input: &[u16], hc_fn: &[f32], mut mixes: DisjointSlice<f32>) {
        const HC: usize = 4;
        const MIX: usize = 24;
        const EPS: f32 = 1e-6;
        const K_BLOCK: usize = 192;
        let row = thread::index_1d().get() as usize;
        if hc_fn.len() % (MIX * HC) != 0 {
            return;
        }
        let h = hc_fn.len() / (MIX * HC);
        if h == 0
            || input.len() % (HC * h) != 0
            || row >= input.len() / (HC * h)
            || mixes.len() != input.len() / (HC * h) * MIX
        {
            return;
        }
        let start = row * HC * h;
        let square = pytorch_square_sum_bf16(input, start, HC * h);
        let inv = 1.0 / sqrt_newton(square / (HC * h) as f32 + EPS);
        for out in 0..MIX {
            let mut dot = 0.0;
            let mut block = 0;
            while block < HC * h {
                let mut partial = 0.0;
                let end = (block + K_BLOCK).min(HC * h);
                for i in block..end {
                    partial = cuda_device::float::fma_rn_f32(
                        bf16_to_f32(input[start + i]),
                        hc_fn[out * HC * h + i],
                        partial,
                    );
                }
                dot += partial;
                block += K_BLOCK;
            }
            // SAFETY: the layout check above proves this output row exists.
            unsafe { *mixes.as_mut_ptr().add(row * MIX + out) = dot * inv }
        }
    }

    /// SM89 candidate: one warp owns one row, with lane 0 preserving the
    /// scalar RMS reduction and each of lanes 0..24 preserving one output's
    /// original 192-wide FMA/block accumulation order.
    #[kernel]
    pub fn mhc_linear_v4_bf16(input: &[u16], hc_fn: &[f32], mut mixes: DisjointSlice<f32>) {
        const HC: usize = 4;
        const MIX: usize = 24;
        const EPS: f32 = 1e-6;
        const K_BLOCK: usize = 192;
        let thread = thread::index_1d().get() as usize;
        let row = thread / 32;
        let lane = thread % 32;
        let h = hc_fn.len() / (MIX * HC);
        let layout_valid = h != 0
            && hc_fn.len() % (MIX * HC) == 0
            && input.len() % (HC * h) == 0
            && mixes.len() == input.len() / (HC * h) * MIX;
        let row_valid = layout_valid && row < input.len() / (HC * h);
        let lane_zero_inv = if row_valid && lane == 0 {
            let start = row * HC * h;
            let square = pytorch_square_sum_bf16(input, start, HC * h);
            1.0 / sqrt_newton(square / (HC * h) as f32 + EPS)
        } else {
            0.0
        };
        let inv = warp::shuffle_f32(lane_zero_inv, 0);
        if !row_valid || lane >= MIX {
            return;
        }
        let start = row * HC * h;
        let mut dot = 0.0;
        let mut block = 0;
        while block < HC * h {
            let mut partial = 0.0;
            let end = (block + K_BLOCK).min(HC * h);
            for i in block..end {
                partial = cuda_device::float::fma_rn_f32(
                    bf16_to_f32(input[start + i]),
                    hc_fn[lane * HC * h + i],
                    partial,
                );
            }
            dot += partial;
            block += K_BLOCK;
        }
        // SAFETY: the layout check above proves this output row exists.
        unsafe { *mixes.as_mut_ptr().add(row * MIX + lane) = dot * inv }
    }

    /// Flash cuBLAS arm post-GEMM scale.  The fixed 16,384-wide reduction
    /// above owns the reciprocal square root; this kernel only applies it to
    /// the 24 already-computed raw dots.
    #[kernel]
    pub fn mhc_scale_raw_dot_by_rsqrt_v4(
        raw_dot: &[f32],
        rsqrt: &[f32],
        mut mixes: DisjointSlice<f32>,
    ) {
        const MIX: usize = 24;
        let row = thread::index_1d().get() as usize;
        if raw_dot.len() % MIX != 0 {
            return;
        }
        let rows = raw_dot.len() / MIX;
        if rows == 0 || rsqrt.len() != rows || mixes.len() != raw_dot.len() || row >= rows {
            return;
        }
        let inv = rsqrt[row];
        unsafe {
            for lane in 0..MIX {
                *mixes.as_mut_ptr().add(row * MIX + lane) =
                    cuda_device::float::mul_rn_f32(raw_dot[row * MIX + lane], inv);
            }
        }
    }

    /// Parity-only mHC normalization probe.  This runs after the committed
    /// scale kernel and writes no tensor consumed by inference.
    #[kernel]
    pub fn mhc_rsqrt_debug_v4(input: &[u16], mut debug: DisjointSlice<u32>) {
        const HC: usize = 4;
        const EPS: f32 = 1e-6;
        const FIELDS: usize = 5;
        let row = thread::index_1d().get() as usize;
        if input.len() % HC != 0 || debug.len() % FIELDS != 0 {
            return;
        }
        let rows = debug.len() / FIELDS;
        if rows == 0 || input.len() % (rows * HC) != 0 || row >= rows {
            return;
        }
        let width = input.len() / rows;
        let square = pytorch_square_sum_bf16(input, row * width, width);
        let mean_eps = square / width as f32 + EPS;
        let current_newton = 1.0 / sqrt_newton(mean_eps);
        // cuda-oxide lowers `core::f32::math::sqrt` to libdevice
        // `__nv_sqrtf`; the inherent `f32::sqrt` resolves through `std` here.
        let libdevice_sqrt_value = core::f32::math::sqrt(mean_eps);
        let libdevice_sqrt = 1.0 / libdevice_sqrt_value;
        let libdevice_rsqrt = mhc_committed_rsqrt(mean_eps);
        unsafe {
            let base = row * FIELDS;
            *debug.as_mut_ptr().add(base) = square.to_bits();
            *debug.as_mut_ptr().add(base + 1) = mean_eps.to_bits();
            *debug.as_mut_ptr().add(base + 2) = current_newton.to_bits();
            *debug.as_mut_ptr().add(base + 3) = libdevice_sqrt.to_bits();
            *debug.as_mut_ptr().add(base + 4) = libdevice_rsqrt.to_bits();
        }
    }

    /// mHC's Sinkhorn/collapse stage. Trace order is logits, softmax, then
    /// every column and (except the final iteration) row normalization.
    #[kernel]
    pub fn mhc_sinkhorn_v4_bf16(
        input: &[u16],
        mixes: &[f32],
        hc_scale: &[f32],
        hc_base: &[f32],
        mut pre: DisjointSlice<f32>,
        mut post: DisjointSlice<f32>,
        mut comb: DisjointSlice<f32>,
        mut collapsed: DisjointSlice<u16>,
        mut trace: DisjointSlice<f32>,
    ) {
        const HC: usize = 4;
        const MIX: usize = 24;
        const EPS: f32 = 1e-6;
        let row = thread::index_1d().get() as usize;
        if mixes.len() % MIX != 0 {
            return;
        }
        let rows = mixes.len() / MIX;
        if rows == 0 || input.len() % (rows * HC) != 0 {
            return;
        }
        let h = input.len() / (rows * HC);
        if row >= rows
            || hc_scale.len() != 3
            || hc_base.len() != MIX
            || pre.len() != input.len() / h
            || post.len() != input.len() / h
            || comb.len() != rows * HC * HC
            || collapsed.len() != input.len() / HC
            || trace.len() != rows * 41 * HC * HC
        {
            return;
        }
        let start = row * HC * h;
        let mix = row * MIX;
        let base = row * HC * HC;
        let trace_base = row * 41 * HC * HC;
        let mut local_pre = [0.0; HC];
        for i in 0..HC {
            local_pre[i] =
                1.0 / (1.0 + libm::expf(-(mixes[mix + i] * hc_scale[0] + hc_base[i]))) + EPS;
            // SAFETY: checked row-major output layouts above.
            unsafe {
                *pre.as_mut_ptr().add(row * HC + i) = local_pre[i];
                *post.as_mut_ptr().add(row * HC + i) = 2.0
                    / (1.0 + libm::expf(-(mixes[mix + HC + i] * hc_scale[1] + hc_base[HC + i])));
            }
        }
        for i in 0..HC {
            let mut max = f32::NEG_INFINITY;
            for j in 0..HC {
                let value =
                    mixes[mix + 2 * HC + i * HC + j] * hc_scale[2] + hc_base[2 * HC + i * HC + j];
                unsafe { *comb.as_mut_ptr().add(base + i * HC + j) = value }
                max = max.max(value);
            }
            for j in 0..HC {
                unsafe {
                    *trace.as_mut_ptr().add(trace_base + i * HC + j) =
                        *comb.as_mut_ptr().add(base + i * HC + j)
                }
            }
            let mut values = [0.0; HC];
            for j in 0..HC {
                let value = libm::expf(unsafe { *comb.as_mut_ptr().add(base + i * HC + j) } - max);
                unsafe { *comb.as_mut_ptr().add(base + i * HC + j) = value }
                values[j] = value;
            }
            let sum = tilelang_sum4!(values[0], values[1], values[2], values[3]);
            for j in 0..HC {
                unsafe {
                    let value = comb.as_mut_ptr().add(base + i * HC + j);
                    *value = *value / sum + EPS;
                    *trace.as_mut_ptr().add(trace_base + HC * HC + i * HC + j) = *value;
                }
            }
        }
        for step in 0..20 {
            for j in 0..HC {
                let mut values = [0.0; HC];
                for i in 0..HC {
                    values[i] = unsafe { *comb.as_mut_ptr().add(base + i * HC + j) };
                }
                let sum = tilelang_sum4!(values[0], values[1], values[2], values[3]);
                for i in 0..HC {
                    unsafe {
                        let value = comb.as_mut_ptr().add(base + i * HC + j);
                        *value = *value / (sum + EPS);
                    }
                }
            }
            for i in 0..HC {
                for j in 0..HC {
                    unsafe {
                        *trace
                            .as_mut_ptr()
                            .add(trace_base + (2 + step * 2) * HC * HC + i * HC + j) =
                            *comb.as_mut_ptr().add(base + i * HC + j)
                    }
                }
            }
            if step != 19 {
                for i in 0..HC {
                    let mut values = [0.0; HC];
                    for j in 0..HC {
                        values[j] = unsafe { *comb.as_mut_ptr().add(base + i * HC + j) };
                    }
                    let sum = tilelang_sum4!(values[0], values[1], values[2], values[3]);
                    for j in 0..HC {
                        unsafe {
                            let value = comb.as_mut_ptr().add(base + i * HC + j);
                            *value = *value / (sum + EPS);
                        }
                    }
                }
                for i in 0..HC {
                    for j in 0..HC {
                        unsafe {
                            *trace
                                .as_mut_ptr()
                                .add(trace_base + (3 + step * 2) * HC * HC + i * HC + j) =
                                *comb.as_mut_ptr().add(base + i * HC + j)
                        }
                    }
                }
            }
        }
        for col in 0..h {
            // PyTorch's `torch.sum(..., dim=2)` at the pinned four-lane
            // boundary is a source-lane serial reduction.  Keep each product
            // and add explicitly rounded so cuda-oxide cannot contract the
            // cross-lane TileLang tree into FMAs.
            let p0 = cuda_device::float::mul_rn_f32(local_pre[0], bf16_to_f32(input[start + col]));
            let p1 =
                cuda_device::float::mul_rn_f32(local_pre[1], bf16_to_f32(input[start + h + col]));
            let p2 = cuda_device::float::mul_rn_f32(
                local_pre[2],
                bf16_to_f32(input[start + 2 * h + col]),
            );
            let p3 = cuda_device::float::mul_rn_f32(
                local_pre[3],
                bf16_to_f32(input[start + 3 * h + col]),
            );
            let p01 = cuda_device::float::add_rn_f32(p0, p1);
            let p012 = cuda_device::float::add_rn_f32(p01, p2);
            let value = cuda_device::float::add_rn_f32(p012, p3);
            unsafe { *collapsed.as_mut_ptr().add(row * h + col) = f32_to_bf16_rne(value) }
        }
    }

    #[kernel]
    pub fn select_v4_router(
        logits: &[f32],
        bias: &[f32],
        hash_ids: &[i64],
        mut output_ids: DisjointSlice<i32>,
        mut output_weights: DisjointSlice<f32>,
        mut trace_softplus: DisjointSlice<f32>,
        mut trace_post_scores: DisjointSlice<f32>,
        mut trace_selected_scores: DisjointSlice<f32>,
        mut trace_denom_steps: DisjointSlice<f32>,
        hash_mode: u32,
        experts: u32,
        route_scale: f32,
        score_arm: u32,
    ) {
        const TOPK: usize = 6;
        let experts = experts as usize;
        let row = thread::index_1d().get() as usize;
        let start = row * experts;
        let output_start = row * TOPK;
        // All trace buffers are either all zero-length (normal execution) or
        // complete row-major buffers.  The trace is written from this primary
        // selection kernel so it cannot be confused with a parity recompute.
        let trace = trace_softplus.len() == logits.len()
            && trace_post_scores.len() == logits.len()
            && trace_selected_scores.len() == output_weights.len()
            && trace_denom_steps.len() == output_weights.len();
        if experts == 0
            || start + experts > logits.len()
            || output_start + TOPK > output_ids.len()
            || output_start + TOPK > output_weights.len()
            || bias.len() != experts
            || (hash_mode != 0 && output_start + TOPK > hash_ids.len())
        {
            return;
        }

        let mut ids = [0_i32; TOPK];
        let mut raw = [0.0; TOPK];
        if hash_mode != 0 {
            for slot in 0..TOPK {
                let id = hash_ids[output_start + slot];
                if id < 0 || id >= experts as i64 {
                    return;
                }
                ids[slot] = id as i32;
                let softplus = router_softplus(logits[start + id as usize], score_arm);
                raw[slot] = if score_arm != 0 {
                    router_accurate_sqrt(softplus)
                } else {
                    sqrt_newton(softplus)
                };
                if trace {
                    unsafe {
                        *trace_softplus.as_mut_ptr().add(start + id as usize) = softplus;
                        *trace_post_scores.as_mut_ptr().add(start + id as usize) = raw[slot];
                    }
                }
            }
        } else {
            let mut selected = [f32::NEG_INFINITY; TOPK];
            for expert in 0..experts {
                let softplus = router_softplus(logits[start + expert], score_arm);
                let candidate_raw = if score_arm != 0 {
                    router_accurate_sqrt(softplus)
                } else {
                    sqrt_newton(softplus)
                };
                if trace {
                    unsafe {
                        *trace_softplus.as_mut_ptr().add(start + expert) = softplus;
                        *trace_post_scores.as_mut_ptr().add(start + expert) = candidate_raw;
                    }
                }
                let candidate = candidate_raw + bias[expert];
                let mut slot = 0;
                while slot < TOPK && candidate <= selected[slot] {
                    slot += 1;
                }
                if slot < TOPK {
                    let mut tail = TOPK - 1;
                    while tail > slot {
                        selected[tail] = selected[tail - 1];
                        ids[tail] = ids[tail - 1];
                        raw[tail] = raw[tail - 1];
                        tail -= 1;
                    }
                    selected[slot] = candidate;
                    ids[slot] = expert as i32;
                    raw[slot] = candidate_raw;
                }
            }
        }
        // Pinned official route denominator tree, not a generic left fold.
        let left_04 = raw[0] + raw[4];
        let left = left_04 + raw[2];
        let right_15 = raw[1] + raw[5];
        let right = right_15 + raw[3];
        let sum = left + right;
        if trace {
            let tree = [left_04, left, right_15, right, sum, sum];
            for slot in 0..TOPK {
                unsafe {
                    *trace_selected_scores.as_mut_ptr().add(output_start + slot) = raw[slot];
                    *trace_denom_steps.as_mut_ptr().add(output_start + slot) = tree[slot];
                }
            }
        }
        for slot in 0..TOPK {
            // SAFETY: the output bounds above prove both row-local indices.
            unsafe {
                *output_ids.as_mut_ptr().add(output_start + slot) = ids[slot];
                *output_weights.as_mut_ptr().add(output_start + slot) =
                    raw[slot] / sum * route_scale;
            }
        }
    }

    /// Parity-only router score dump.  This never feeds routing or model state.
    #[kernel]
    pub fn router_post_score_v4(logits: &[f32], mut scores: DisjointSlice<f32>, score_arm: u32) {
        let index = thread::index_1d().get() as usize;
        if index >= logits.len() || scores.len() != logits.len() {
            return;
        }
        unsafe { *scores.as_mut_ptr().add(index) = router_sqrtsoftplus(logits[index], score_arm) }
    }

    /// Parity-only selected-score trace in the already committed route order.
    #[kernel]
    pub fn router_selected_score_denom_v4(
        scores: &[f32],
        ids: &[i32],
        mut selected_scores: DisjointSlice<f32>,
        mut denoms: DisjointSlice<f32>,
        experts: u32,
    ) {
        const TOPK: usize = 6;
        let experts = experts as usize;
        let row = thread::index_1d().get() as usize;
        let start = row * experts;
        let output_start = row * TOPK;
        if experts == 0
            || start + experts > scores.len()
            || output_start + TOPK > ids.len()
            || output_start + TOPK > selected_scores.len()
            || row >= denoms.len()
        {
            return;
        }
        let mut denom = 0.0_f32;
        for slot in 0..TOPK {
            let id = ids[output_start + slot];
            if id < 0 || id as usize >= experts {
                return;
            }
            let score = scores[start + id as usize];
            denom += score;
            unsafe { *selected_scores.as_mut_ptr().add(output_start + slot) = score }
        }
        unsafe { *denoms.as_mut_ptr().add(row) = denom }
    }

    /// GPU verification kernel for register-only `decode_fp4_nibble` (16 entries)
    /// and `decode_e4m3fn` (256 entries) bit-exactness checks in unit tests.
    #[kernel]
    pub fn test_decode_fp4_e4m3_luts(
        mut fp4_out: DisjointSlice<u32>,
        mut e4m3_out: DisjointSlice<u32>,
    ) {
        let tid = thread::index_1d().get() as usize;
        if tid < 16 && tid < fp4_out.len() {
            unsafe {
                *fp4_out.as_mut_ptr().add(tid) = decode_fp4_nibble(tid as u8).to_bits();
            }
        }
        if tid < 256 && tid < e4m3_out.len() {
            unsafe {
                *e4m3_out.as_mut_ptr().add(tid) = decode_e4m3fn(tid as u8).to_bits();
            }
        }
    }

    /// Block-parallel bit-exact variant of `mhc_sinkhorn_v4_bf16`:
    /// Launch with `grid_dim = (rows, 1, 1)` and `block_dim = (256, 1, 1)`.
    /// Thread 0 executes the exact same 4x4 pre/post/20-step Sinkhorn loop,
    /// then all 256 threads collapse the `h` hidden columns in parallel with
    /// identical per-column `mul_rn_f32`/`add_rn_f32`/`f32_to_bf16_rne` ops.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_sinkhorn_block_v4_bf16(
        input: &[u16],
        mixes: &[f32],
        hc_scale: &[f32],
        hc_base: &[f32],
        mut pre: DisjointSlice<f32>,
        mut post: DisjointSlice<f32>,
        mut comb: DisjointSlice<f32>,
        mut collapsed: DisjointSlice<u16>,
        mut trace: DisjointSlice<f32>,
    ) {
        const HC: usize = 4;
        const MIX: usize = 24;
        const EPS: f32 = 1e-6;
        static mut SHARED_PRE: SharedArray<f32, 4> = SharedArray::UNINIT;

        let row = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        if !mixes.len().is_multiple_of(MIX) {
            return;
        }
        let rows = mixes.len() / MIX;
        if rows == 0 || !input.len().is_multiple_of(rows * HC) {
            return;
        }
        let h = input.len() / (rows * HC);
        let write_trace = trace.len() == rows * 41 * HC * HC;
        if row >= rows
            || tid >= 256
            || hc_scale.len() != 3
            || hc_base.len() != MIX
            || pre.len() != input.len() / h
            || post.len() != input.len() / h
            || comb.len() != rows * HC * HC
            || collapsed.len() != input.len() / HC
            || !(trace.is_empty() || write_trace)
        {
            return;
        }
        let start = row * HC * h;
        if tid == 0 {
            let mix = row * MIX;
            let base = row * HC * HC;
            let trace_base = row * 41 * HC * HC;
            let mut local_pre = [0.0_f32; HC];
            for i in 0..HC {
                local_pre[i] =
                    1.0 / (1.0 + libm::expf(-(mixes[mix + i] * hc_scale[0] + hc_base[i]))) + EPS;
                unsafe {
                    SHARED_PRE[i] = local_pre[i];
                    *pre.as_mut_ptr().add(row * HC + i) = local_pre[i];
                    *post.as_mut_ptr().add(row * HC + i) = 2.0
                        / (1.0
                            + libm::expf(-(mixes[mix + HC + i] * hc_scale[1] + hc_base[HC + i])));
                }
            }
            for i in 0..HC {
                let mut max = f32::NEG_INFINITY;
                for j in 0..HC {
                    let value = mixes[mix + 2 * HC + i * HC + j] * hc_scale[2]
                        + hc_base[2 * HC + i * HC + j];
                    unsafe { *comb.as_mut_ptr().add(base + i * HC + j) = value }
                    max = max.max(value);
                }
                if write_trace {
                    for j in 0..HC {
                        unsafe {
                            *trace.as_mut_ptr().add(trace_base + i * HC + j) =
                                *comb.as_mut_ptr().add(base + i * HC + j)
                        }
                    }
                }
                let mut values = [0.0_f32; HC];
                for (j, slot) in values.iter_mut().enumerate() {
                    let value =
                        libm::expf(unsafe { *comb.as_mut_ptr().add(base + i * HC + j) } - max);
                    unsafe { *comb.as_mut_ptr().add(base + i * HC + j) = value }
                    *slot = value;
                }
                let sum = tilelang_sum4!(values[0], values[1], values[2], values[3]);
                for j in 0..HC {
                    unsafe {
                        let value = comb.as_mut_ptr().add(base + i * HC + j);
                        *value = *value / sum + EPS;
                        if write_trace {
                            *trace.as_mut_ptr().add(trace_base + HC * HC + i * HC + j) = *value;
                        }
                    }
                }
            }
            for step in 0..20 {
                for j in 0..HC {
                    let mut values = [0.0_f32; HC];
                    for (i, slot) in values.iter_mut().enumerate() {
                        *slot = unsafe { *comb.as_mut_ptr().add(base + i * HC + j) };
                    }
                    let sum = tilelang_sum4!(values[0], values[1], values[2], values[3]);
                    for i in 0..HC {
                        unsafe {
                            let value = comb.as_mut_ptr().add(base + i * HC + j);
                            *value /= sum + EPS;
                        }
                    }
                }
                if write_trace {
                    for i in 0..HC {
                        for j in 0..HC {
                            unsafe {
                                *trace
                                    .as_mut_ptr()
                                    .add(trace_base + (2 + step * 2) * HC * HC + i * HC + j) =
                                    *comb.as_mut_ptr().add(base + i * HC + j)
                            }
                        }
                    }
                }
                if step != 19 {
                    for i in 0..HC {
                        let mut values = [0.0_f32; HC];
                        for (j, slot) in values.iter_mut().enumerate() {
                            *slot = unsafe { *comb.as_mut_ptr().add(base + i * HC + j) };
                        }
                        let sum = tilelang_sum4!(values[0], values[1], values[2], values[3]);
                        for j in 0..HC {
                            unsafe {
                                let value = comb.as_mut_ptr().add(base + i * HC + j);
                                *value /= sum + EPS;
                            }
                        }
                    }
                    if write_trace {
                        for i in 0..HC {
                            for j in 0..HC {
                                unsafe {
                                    *trace
                                        .as_mut_ptr()
                                        .add(trace_base + (3 + step * 2) * HC * HC + i * HC + j) =
                                        *comb.as_mut_ptr().add(base + i * HC + j)
                                }
                            }
                        }
                    }
                }
            }
        }
        thread::sync_threads();
        let pre0 = unsafe { SHARED_PRE[0] };
        let pre1 = unsafe { SHARED_PRE[1] };
        let pre2 = unsafe { SHARED_PRE[2] };
        let pre3 = unsafe { SHARED_PRE[3] };
        let mut col = tid;
        while col < h {
            let p0 = cuda_device::float::mul_rn_f32(pre0, bf16_to_f32(input[start + col]));
            let p1 = cuda_device::float::mul_rn_f32(pre1, bf16_to_f32(input[start + h + col]));
            let p2 = cuda_device::float::mul_rn_f32(pre2, bf16_to_f32(input[start + 2 * h + col]));
            let p3 = cuda_device::float::mul_rn_f32(pre3, bf16_to_f32(input[start + 3 * h + col]));
            let p01 = cuda_device::float::add_rn_f32(p0, p1);
            let p012 = cuda_device::float::add_rn_f32(p01, p2);
            let value = cuda_device::float::add_rn_f32(p012, p3);
            unsafe { *collapsed.as_mut_ptr().add(row * h + col) = f32_to_bf16_rne(value) };
            col += 256;
        }
    }

    /// Module C lightweight cross-layer lookahead stage 1:
    /// Single 512-thread block computes ONLY `pre[0..4]` (skipping 20-step Sinkhorn),
    /// collapses `[4, 4096]` BF16 -> `[4096]`, and applies `ffn_norm` into `ffn_out` (F32).
    /// Purely speculative prefetch hint; never mutates model state.
    #[kernel]
    pub fn predict_v4_mhc_pre_collapse_rmsnorm_4096(
        input: &[u16],
        hc_fn: &[f32],
        hc_scale: &[f32],
        hc_base: &[f32],
        ffn_norm: &[u16],
        mut ffn_out: DisjointSlice<f32>,
    ) {
        const HIDDEN: usize = 4_096;
        const FULL_IN: usize = 16_384;
        const EPS: f32 = 1e-6;
        static mut WARP_RED: SharedArray<f32, 80> = SharedArray::UNINIT;

        let tid = thread::threadIdx_x() as usize;
        let lane = warp::lane_id() as usize;
        let warp_id = tid >> 5;
        if tid >= 512
            || input.len() != FULL_IN
            || hc_fn.len() < 4 * FULL_IN
            || hc_scale.is_empty()
            || hc_base.len() < 4
            || ffn_norm.len() != HIDDEN
            || ffn_out.len() != HIDDEN
        {
            return;
        }

        // 1. Fused input RMS square-sum + 4-row dot product for pre[0..4].
        let mut sq = 0.0_f32;
        let mut d0 = 0.0_f32;
        let mut d1 = 0.0_f32;
        let mut d2 = 0.0_f32;
        let mut d3 = 0.0_f32;
        let mut idx = tid;
        while idx < FULL_IN {
            let x = bf16_to_f32(input[idx]);
            sq = cuda_device::float::fma_rn_f32(x, x, sq);
            d0 = cuda_device::float::fma_rn_f32(x, hc_fn[idx], d0);
            d1 = cuda_device::float::fma_rn_f32(x, hc_fn[FULL_IN + idx], d1);
            d2 = cuda_device::float::fma_rn_f32(x, hc_fn[2 * FULL_IN + idx], d2);
            d3 = cuda_device::float::fma_rn_f32(x, hc_fn[3 * FULL_IN + idx], d3);
            idx += 512;
        }
        for offset in [16_u32, 8, 4, 2, 1] {
            sq += warp::shuffle_down_f32(sq, offset);
            d0 += warp::shuffle_down_f32(d0, offset);
            d1 += warp::shuffle_down_f32(d1, offset);
            d2 += warp::shuffle_down_f32(d2, offset);
            d3 += warp::shuffle_down_f32(d3, offset);
        }
        if lane == 0 {
            unsafe {
                WARP_RED[warp_id] = sq;
                WARP_RED[16 + warp_id] = d0;
                WARP_RED[32 + warp_id] = d1;
                WARP_RED[48 + warp_id] = d2;
                WARP_RED[64 + warp_id] = d3;
            }
        }
        thread::sync_threads();
        if warp_id == 0 {
            let mut s_sq = if lane < 16 { unsafe { WARP_RED[lane] } } else { 0.0_f32 };
            let mut s_d0 = if lane < 16 { unsafe { WARP_RED[16 + lane] } } else { 0.0_f32 };
            let mut s_d1 = if lane < 16 { unsafe { WARP_RED[32 + lane] } } else { 0.0_f32 };
            let mut s_d2 = if lane < 16 { unsafe { WARP_RED[48 + lane] } } else { 0.0_f32 };
            let mut s_d3 = if lane < 16 { unsafe { WARP_RED[64 + lane] } } else { 0.0_f32 };
            for offset in [16_u32, 8, 4, 2, 1] {
                s_sq += warp::shuffle_down_f32(s_sq, offset);
                s_d0 += warp::shuffle_down_f32(s_d0, offset);
                s_d1 += warp::shuffle_down_f32(s_d1, offset);
                s_d2 += warp::shuffle_down_f32(s_d2, offset);
                s_d3 += warp::shuffle_down_f32(s_d3, offset);
            }
            if lane == 0 {
                let inv = mhc_committed_rsqrt(s_sq * (1.0_f32 / FULL_IN as f32) + EPS);
                let scale = hc_scale[0];
                let p0 = 1.0_f32 / (1.0_f32 + unsafe { __nv_expf(-(s_d0 * inv * scale + hc_base[0])) }) + EPS;
                let p1 = 1.0_f32 / (1.0_f32 + unsafe { __nv_expf(-(s_d1 * inv * scale + hc_base[1])) }) + EPS;
                let p2 = 1.0_f32 / (1.0_f32 + unsafe { __nv_expf(-(s_d2 * inv * scale + hc_base[2])) }) + EPS;
                let p3 = 1.0_f32 / (1.0_f32 + unsafe { __nv_expf(-(s_d3 * inv * scale + hc_base[3])) }) + EPS;
                unsafe {
                    WARP_RED[0] = p0;
                    WARP_RED[1] = p1;
                    WARP_RED[2] = p2;
                    WARP_RED[3] = p3;
                }
            }
        }
        thread::sync_threads();

        // 2. Parallel 4-lane collapse + RMSNorm square sum.
        let pre0 = unsafe { WARP_RED[0] };
        let pre1 = unsafe { WARP_RED[1] };
        let pre2 = unsafe { WARP_RED[2] };
        let pre3 = unsafe { WARP_RED[3] };
        let mut norm_sq = 0.0_f32;
        let mut col = tid;
        while col < HIDDEN {
            let p0 = pre0 * bf16_to_f32(input[col]);
            let p1 = pre1 * bf16_to_f32(input[HIDDEN + col]);
            let p2 = pre2 * bf16_to_f32(input[2 * HIDDEN + col]);
            let p3 = pre3 * bf16_to_f32(input[3 * HIDDEN + col]);
            let collapsed = bf16_to_f32(f32_to_bf16_rne(((p0 + p1) + p2) + p3));
            unsafe { *ffn_out.as_mut_ptr().add(col) = collapsed };
            norm_sq = cuda_device::float::fma_rn_f32(collapsed, collapsed, norm_sq);
            col += 512;
        }
        for offset in [16_u32, 8, 4, 2, 1] {
            norm_sq += warp::shuffle_down_f32(norm_sq, offset);
        }
        if lane == 0 {
            unsafe { WARP_RED[warp_id] = norm_sq };
        }
        thread::sync_threads();
        if warp_id == 0 {
            let mut s = if lane < 16 { unsafe { WARP_RED[lane] } } else { 0.0_f32 };
            for offset in [16_u32, 8, 4, 2, 1] {
                s += warp::shuffle_down_f32(s, offset);
            }
            if lane == 0 {
                let inv_rms = mhc_committed_rsqrt(s * (1.0_f32 / HIDDEN as f32) + EPS);
                unsafe { WARP_RED[0] = inv_rms };
            }
        }
        thread::sync_threads();

        // 3. Apply ffn_norm and round to BF16-precision F32.
        let inv_rms = unsafe { WARP_RED[0] };
        let mut col = tid;
        while col < HIDDEN {
            let v = unsafe { *ffn_out.as_mut_ptr().add(col) } * inv_rms * bf16_to_f32(ffn_norm[col]);
            unsafe { *ffn_out.as_mut_ptr().add(col) = bf16_to_f32(f32_to_bf16_rne(v)) };
            col += 512;
        }
    }

    /// Module C lightweight cross-layer lookahead stage 2:
    /// One warp per expert computes `dot(ffn_in, gate[expert])` over 4096 BF16 weights
    /// with coalesced u32 (2x BF16) loads, then `sqrtsoftplus + router_bias`.
    #[kernel]
    pub fn predict_v4_router_scores_bf16_4096(
        ffn_in: &[f32],
        gate: &[u16],
        bias: &[f32],
        mut scores: DisjointSlice<f32>,
        experts: u32,
        score_arm: u32,
    ) {
        const HIDDEN: usize = 4_096;
        let experts = experts as usize;
        let tid = thread::index_1d().get() as usize;
        let expert = tid >> 5;
        let lane = warp::lane_id() as usize;
        if expert >= experts
            || ffn_in.len() != HIDDEN
            || gate.len() != experts * HIDDEN
            || bias.len() != experts
            || scores.len() != experts
        {
            return;
        }
        let row_base = expert * HIDDEN;
        let mut acc = 0.0_f32;
        let mut k = lane * 2;
        while k < HIDDEN {
            // SAFETY: HIDDEN=4096 is even, k is even, and CUDA allocations are 256B aligned.
            let pair = unsafe { *(gate.as_ptr().add(row_base + k) as *const u32) };
            let w0 = f32::from_bits((pair & 0xffff) << 16);
            let w1 = f32::from_bits(pair & 0xffff_0000);
            acc = cuda_device::float::fma_rn_f32(ffn_in[k], w0, acc);
            acc = cuda_device::float::fma_rn_f32(ffn_in[k + 1], w1, acc);
            k += 64;
        }
        acc += warp::shuffle_xor_f32(acc, 16);
        acc += warp::shuffle_xor_f32(acc, 8);
        acc += warp::shuffle_xor_f32(acc, 4);
        acc += warp::shuffle_xor_f32(acc, 2);
        acc += warp::shuffle_xor_f32(acc, 1);
        if lane == 0 {
            let score = router_sqrtsoftplus(acc, score_arm) + bias[expert];
            unsafe { *scores.as_mut_ptr().add(expert) = score };
        }
    }

    /// Module C lightweight cross-layer lookahead stage 3:
    /// Single-thread exact Top-6 selection over `scores[0..experts]` into 6 `u16` IDs.
    #[kernel]
    pub fn predict_v4_select_top6_u16(
        scores: &[f32],
        mut out_ids: DisjointSlice<u16>,
        experts: u32,
    ) {
        const TOPK: usize = 6;
        if thread::index_1d().get() != 0 {
            return;
        }
        let experts = experts as usize;
        if experts < TOPK || scores.len() < experts || out_ids.len() < TOPK {
            return;
        }
        let mut best_scores = [f32::NEG_INFINITY; TOPK];
        let mut best_ids = [0_u16; TOPK];
        for (expert, &candidate) in scores.iter().enumerate().take(experts) {
            let mut slot = 0;
            while slot < TOPK && candidate <= best_scores[slot] {
                slot += 1;
            }
            if slot < TOPK {
                let mut tail = TOPK - 1;
                while tail > slot {
                    best_scores[tail] = best_scores[tail - 1];
                    best_ids[tail] = best_ids[tail - 1];
                    tail -= 1;
                }
                best_scores[slot] = candidate;
                best_ids[slot] = expert as u16;
            }
        }
        for (slot, &best_id) in best_ids.iter().enumerate() {
            unsafe { *out_ids.as_mut_ptr().add(slot) = best_id };
        }
    }
}
