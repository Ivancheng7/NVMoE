use super::phase_profiles::*;
use super::*;

fn first_f32_bits_mismatch(expected: &[f32], actual: &[f32]) -> Option<usize> {
    expected
        .iter()
        .zip(actual)
        .position(|(left, right)| left.to_bits() != right.to_bits())
        .or_else(|| (expected.len() != actual.len()).then_some(expected.len().min(actual.len())))
}

fn f32_ulp_distance(left: f32, right: f32) -> u32 {
    let ordered = |value: f32| {
        let bits = value.to_bits();
        if bits & 0x8000_0000 == 0 {
            bits | 0x8000_0000
        } else {
            !bits
        }
    };
    ordered(left).abs_diff(ordered(right))
}

fn final_head_comparison(actual: &[f32], expected: &[f32]) -> (usize, f32, f32, u32) {
    let mut mismatches = 0;
    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    let mut max_ulp = 0_u32;
    for (&actual, &expected) in actual.iter().zip(expected) {
        if !actual.is_finite() || !expected.is_finite() {
            mismatches += 1;
            max_abs = f32::INFINITY;
            max_rel = f32::INFINITY;
            max_ulp = u32::MAX;
            continue;
        }
        let difference = (actual - expected).abs();
        max_abs = max_abs.max(difference);
        max_rel = max_rel.max(difference / expected.abs().max(f32::MIN_POSITIVE));
        max_ulp = max_ulp.max(f32_ulp_distance(actual, expected));
        mismatches += usize::from(difference > 2e-4 * expected.abs().max(1.0));
    }
    (mismatches, max_abs, max_rel, max_ulp)
}

#[test]
fn final_head_capture_bytes_are_little_endian() {
    assert_eq!(
        final_head_u16_bytes(&[0x1234, 0xabcd]),
        [0x34, 0x12, 0xcd, 0xab]
    );
    assert_eq!(
        final_head_f32_bytes(&[1.0]),
        1.0_f32.to_bits().to_le_bytes()
    );
}

#[test]
fn flash_final_head_arm_is_flash_only_and_defaults_to_gpu_bf16() {
    assert_eq!(
        flash_final_head_arm_for(&v4_spec::FLASH_0731, None).unwrap(),
        FlashFinalHeadArm::GpuBf16
    );
    assert_eq!(
        flash_final_head_arm_for(&v4_spec::FLASH_0731, Some(std::ffi::OsStr::new("cpu")),).unwrap(),
        FlashFinalHeadArm::Cpu
    );
    assert_eq!(
        flash_final_head_arm_for(&v4_spec::FLASH_0731, Some(std::ffi::OsStr::new("gpu_bf16")),)
            .unwrap(),
        FlashFinalHeadArm::GpuBf16
    );
    assert_eq!(
        flash_final_head_arm_for(
            &v4_spec::FLASH_0731,
            Some(std::ffi::OsStr::new("gpu_exact")),
        )
        .unwrap(),
        FlashFinalHeadArm::GpuExact
    );
    assert!(
        flash_final_head_arm_for(&v4_spec::PRO, Some(std::ffi::OsStr::new("gpu_exact")),).is_err()
    );
    assert!(
        flash_final_head_arm_for(&v4_spec::PRO, Some(std::ffi::OsStr::new("gpu_bf16")),).is_err()
    );
}

#[test]
fn flash_cublas_runtime_requires_the_strict_compressor_including_serve() {
    assert!(flash_runtime_strict_compressor_enabled(true, true, false));
    assert!(flash_runtime_strict_compressor_enabled(true, false, true));
    assert!(!flash_runtime_strict_compressor_enabled(true, false, false));
    assert!(!flash_runtime_strict_compressor_enabled(false, true, true));
}

#[test]
fn mhc_sum4_matches_tilelang_xor_tree_not_left_fold() {
    let large = f32::from_bits(0x4c80_0000); // 2^26
    let tree = tilelang_sum4!(large, -large, 1.0_f32, 1.0_f32);
    let left_fold = ((large + -large) + 1.0_f32) + 1.0_f32;
    assert_eq!(tree.to_bits(), 0, "TileLang xor2/xor1 reduction");
    assert_eq!(left_fold.to_bits(), 2.0_f32.to_bits());
    assert_ne!(tree.to_bits(), left_fold.to_bits());
}

#[test]
fn b2_generate_flag_enables_strict_compressor_without_global_env_mutation() {
    assert!(!strict_compressor_enabled_with(|_| false));
    assert!(strict_compressor_enabled_with(
        |name| name == "COLIBRI_V4_B2_GENERATE"
    ));
    assert!(strict_compressor_enabled_with(
        |name| name == "COLIBRI_V4_B4_GENERATE"
    ));
}

#[test]
fn flash_exact_runtime_cublas_arm_enables_strict_compressor_selector() {
    assert!(!flash_exact_runtime_requires_strict_compressor(
        false, true, true
    ));
    assert!(!flash_exact_runtime_requires_strict_compressor(
        true, false, false
    ));
    assert!(flash_exact_runtime_requires_strict_compressor(
        true, true, false
    ));
    assert!(flash_exact_runtime_requires_strict_compressor(
        true, false, true
    ));
}

#[test]
fn official_cublas_compressor_geometry_accepts_flash_and_pro_hidden_widths() {
    for hidden in [4_096, 7_168] {
        assert_eq!(
            official_cublas_compressor_geometry(
                hidden,
                1_024 * hidden,
                1_024 * hidden,
                4 * 1_024,
                1_024,
                4,
            ),
            Some((hidden, 1)),
        );
    }
    assert_eq!(
        official_cublas_compressor_geometry(4_097, 1_024 * 4_096, 1_024 * 4_096, 4_096, 1_024, 4),
        None,
    );
}

#[test]
fn b2_generate_env_and_context_validation_require_two_bounded_prompts() {
    let prompts = parse_b2_generate_token_ids::<2>("0, 1; 2", "COLIBRI_V4_B2_TOKEN_IDS").unwrap();
    assert_eq!(prompts, [vec![0, 1], vec![2]]);
    assert_eq!(
        validate_b2_generate_inputs_with_max_context::<2>(&prompts, 1, DEFAULT_V4_MAX_CONTEXT)
            .unwrap(),
        [2, 1]
    );
    assert!(parse_b2_generate_token_ids::<2>("0;", "COLIBRI_V4_B2_TOKEN_IDS").is_err());
    assert!(parse_b2_generate_token_ids::<2>("0;1;2", "COLIBRI_V4_B2_TOKEN_IDS").is_err());
    assert!(parse_b2_generate_token_ids::<2>("0, nope;1", "COLIBRI_V4_B2_TOKEN_IDS").is_err());
    assert!(
        validate_b2_generate_inputs_with_max_context::<2>(&prompts, 0, DEFAULT_V4_MAX_CONTEXT)
            .is_err()
    );
    let at_window = [vec![0; v4_state::KV_WINDOW], vec![1]];
    assert!(
        validate_b2_generate_inputs_with_max_context::<2>(&at_window, 2, v4_state::KV_WINDOW)
            .is_err()
    );
    // Default unified max context (8192) allows >128 forward tokens and rejects >max_context.
    assert_eq!(
        validate_b2_generate_inputs_with_max_context::<2>(&at_window, 2, DEFAULT_V4_MAX_CONTEXT)
            .unwrap(),
        [v4_state::KV_WINDOW + 1, 2]
    );
    let over_default = [vec![0; DEFAULT_V4_MAX_CONTEXT], vec![1]];
    assert!(
        validate_b2_generate_inputs_with_max_context::<2>(&over_default, 2, DEFAULT_V4_MAX_CONTEXT)
            .is_err()
    );
}

#[test]
fn flash_0731_base_input_is_one_bounded_profile_checked_prompt() {
    let prompts = parse_b2_generate_token_ids_for::<1>(
        &v4_spec::FLASH_0731,
        "0, 128799",
        "COLIBRI_V4_FLASH_TOKEN_IDS",
    )
    .unwrap();
    assert_eq!(prompts, [vec![0, 128_799]]);
    assert_eq!(
        validate_b2_generate_inputs_with_max_context::<1>(&prompts, 1, DEFAULT_V4_MAX_CONTEXT)
            .unwrap(),
        [2]
    );
    assert!(
        parse_b2_generate_token_ids_for::<1>(
            &v4_spec::FLASH_0731,
            "129280",
            "COLIBRI_V4_FLASH_TOKEN_IDS",
        )
        .is_err()
    );
    assert!(v4_spec::FLASH_0731.base_only_no_speculation);
    assert_eq!(v4_spec::FLASH_0731.layers, 43);
}

#[test]
fn flash_mhc_cublas_arm_is_flash_scoped_and_opt_in() {
    let cublas = std::ffi::OsStr::new("cublas");
    assert_eq!(
        flash_mhc_linear_arm_for(&v4_spec::FLASH_0731, None).unwrap(),
        FlashMhcLinearArm::Canonical
    );
    assert_eq!(
        flash_mhc_linear_arm_for(&v4_spec::FLASH_0731, Some(cublas)).unwrap(),
        FlashMhcLinearArm::Cublas
    );
    assert_eq!(
        flash_mhc_linear_arm_for(&v4_spec::PRO, Some(cublas)).unwrap(),
        FlashMhcLinearArm::Canonical
    );
    assert!(
        flash_mhc_linear_arm_for(&v4_spec::FLASH_0731, Some(std::ffi::OsStr::new("other")))
            .is_err()
    );
}

#[test]
fn flash_router_cublas_arm_is_flash_scoped_and_opt_in() {
    let cublas = std::ffi::OsStr::new("cublas");
    assert_eq!(
        flash_router_linear_arm_for(&v4_spec::FLASH_0731, None).unwrap(),
        FlashMhcLinearArm::Canonical
    );
    assert_eq!(
        flash_router_linear_arm_for(&v4_spec::FLASH_0731, Some(cublas)).unwrap(),
        FlashMhcLinearArm::Cublas
    );
    assert_eq!(
        flash_router_linear_arm_for(&v4_spec::PRO, Some(cublas)).unwrap(),
        FlashMhcLinearArm::Canonical
    );
    assert!(
        flash_router_linear_arm_for(&v4_spec::FLASH_0731, Some(std::ffi::OsStr::new("other")))
            .is_err()
    );
}

#[test]
fn flash_fp4_accum_arms_are_flash_scoped_with_reproducible_default() {
    let block32 = std::ffi::OsStr::new("block32");
    let fp8_mma = std::ffi::OsStr::new("fp8_mma");
    assert_eq!(
        flash_fp4_accum_arm_for(&v4_spec::FLASH_0731, None).unwrap(),
        FlashFp4AccumArm::Block32
    );
    assert_eq!(
        flash_fp4_accum_arm_for(&v4_spec::FLASH_0731, Some(block32)).unwrap(),
        FlashFp4AccumArm::Block32
    );
    assert_eq!(
        flash_fp4_accum_arm_for(&v4_spec::PRO, Some(block32)).unwrap(),
        FlashFp4AccumArm::Current
    );
    assert_eq!(
        flash_fp4_accum_arm_for(&v4_spec::FLASH_0731, Some(fp8_mma)).unwrap(),
        FlashFp4AccumArm::Fp8Mma
    );
    assert_eq!(
        flash_fp4_accum_arm_for(&v4_spec::PRO, Some(fp8_mma)).unwrap(),
        FlashFp4AccumArm::Current
    );
    assert!(
        flash_fp4_accum_arm_for(
            &v4_spec::FLASH_0731,
            Some(std::ffi::OsStr::new("tilelang_ref"))
        )
        .is_err()
    );
    assert!(
        flash_fp4_accum_arm_for(&v4_spec::FLASH_0731, Some(std::ffi::OsStr::new("other"))).is_err()
    );
}

#[test]
fn flash_fp4_block32_shape_matches_all_three_expert_gemms() {
    let spec = &v4_spec::FLASH_0731;
    assert_eq!((spec.hidden, spec.moe_intermediate), (4_096, 2_048));
    for (name, out_features, in_features) in [
        ("w1", spec.moe_intermediate, spec.hidden),
        ("w3", spec.moe_intermediate, spec.hidden),
        ("w2", spec.hidden, spec.moe_intermediate),
    ] {
        assert_eq!(in_features % v4_state::FP8_BLOCK, 0, "{name}");
        assert_eq!(in_features % 32, 0, "{name}");
        assert_eq!(
            out_features * in_features / 2,
            out_features * (in_features / 2),
            "{name} packed FP4"
        );
        assert_eq!(
            out_features * in_features / 32,
            out_features * (in_features / 32),
            "{name} E8M0 scales"
        );
    }
}

#[test]
fn flash_fp4_mma_lut_is_exact_e2m1_to_e4m3() {
    let expected = [
        0x00, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c, 0x80, 0xb0, 0xb8, 0xbc, 0xc0, 0xc4, 0xc8,
        0xcc,
    ];
    for (nibble, expected) in expected.into_iter().enumerate() {
        assert_eq!(v4_fp4_nibble_to_e4m3(nibble as u8), expected);
    }
    assert_eq!(v4_fp4_pair_to_e4m3x2(0x81), 0x8030);
}

#[test]
fn flash_hc_post_serial_source_tree_preserves_ffn_boundary() {
    // L0 FFN flat index 3390.  These are the four already-rounded FP32
    // residual products and branch product from the pinned Flash-0731
    // oracle input.  The serial source-order tree lands exactly on the
    // BF16 tie and RNE selects 0xc210.
    let products = [
        f32::from_bits(0xc20f_788d),
        f32::from_bits(0xbba0_18a8),
        f32::from_bits(0xb782_1796),
        f32::from_bits(0xbc7e_fa8a),
    ];
    let branch = f32::from_bits(0x3c58_21c6);
    let serial = flash_test_add_rn_f32(
        flash_test_add_rn_f32(flash_test_add_rn_f32(products[0], products[1]), products[2]),
        products[3],
    );
    let adjacent = (products[0] + products[1]) + (products[2] + products[3]);
    let cross = (products[0] + products[2]) + (products[1] + products[3]);
    let serial_total = flash_test_add_rn_f32(branch, serial);
    let adjacent_total = branch + adjacent;
    let cross_total = branch + cross;
    let rne = |value: f32| {
        let bits = value.to_bits();
        ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16
    };
    assert_eq!(serial.to_bits(), 0xc20f_8d82);
    assert_eq!(adjacent.to_bits(), 0xc20f_8d82);
    assert_eq!(cross.to_bits(), 0xc20f_8d81);
    assert_eq!(serial_total.to_bits(), 0xc20f_8000);
    assert_eq!(adjacent_total.to_bits(), 0xc20f_8000);
    assert_eq!(cross_total.to_bits(), 0xc20f_7fff);
    assert_eq!(rne(serial_total), 0xc210);
    assert_eq!(rne(adjacent_total), 0xc210);
    assert_eq!(rne(cross_total), 0xc20f);
}

#[test]
fn flash_l17_attention_hc_post_uses_serial_source_tree_at_bf16_boundary() {
    // L17 post-attention flat index 7441 (output lane 1, hidden column
    // 3345).  Pairwise addition crosses the BF16 tie by one FP32 ULP;
    // the pinned torch kernel's serial source fold lands on the tie.
    let products = [
        f32::from_bits(0xc18e_836c),
        f32::from_bits(0x4494_20f3),
        f32::from_bits(0x432d_176c),
        f32::from_bits(0x3e61_4bf9),
    ];
    let branch = f32::from_bits(0x4377_7922);
    let sum01 = flash_test_add_rn_f32(products[0], products[1]);
    let sum012 = flash_test_add_rn_f32(sum01, products[2]);
    let serial = flash_test_add_rn_f32(sum012, products[3]);
    let pairwise = flash_test_add_rn_f32(sum01, flash_test_add_rn_f32(products[2], products[3]));
    let serial_total = flash_test_add_rn_f32(branch, serial);
    let pairwise_total = flash_test_add_rn_f32(branch, pairwise);

    assert_eq!(serial.to_bits(), 0x44a7_90dc);
    assert_eq!(pairwise.to_bits(), 0x44a7_90dd);
    assert_eq!(serial_total.to_bits(), 0x44c6_8000);
    assert_eq!(pairwise_total.to_bits(), 0x44c6_8001);
    assert_eq!(v4_router::f32_to_bf16_rne(serial_total), 0x44c6);
    assert_eq!(v4_router::f32_to_bf16_rne(pairwise_total), 0x44c7);
}

#[test]
fn flash_router_l1_uses_pinned_six_score_denominator_tree() {
    // L1 official selected post-score words in final route slot order.
    let raw = [
        f32::from_bits(0x3f51_0172),
        f32::from_bits(0x3f82_1af9),
        f32::from_bits(0x3f5b_eea7),
        f32::from_bits(0x3f2a_684f),
        f32::from_bits(0x3f13_cbc4),
        f32::from_bits(0x3f1e_c433),
    ];
    let left_04 = raw[0] + raw[4];
    let left = left_04 + raw[2];
    let right_15 = raw[1] + raw[5];
    let right = right_15 + raw[3];
    let total = left + right;
    assert_eq!(left_04.to_bits(), 0x3fb2_669b);
    assert_eq!(left.to_bits(), 0x4010_2ef7);
    assert_eq!(right_15.to_bits(), 0x3fd1_7d12);
    assert_eq!(right.to_bits(), 0x4013_589d);
    assert_eq!(total.to_bits(), 0x4091_c3ca);
}

#[test]
fn flash_fp4_mma_launch_shape_matches_all_three_expert_gemms() {
    let spec = &v4_spec::FLASH_0731;
    for (name, out_features, in_features) in [
        ("w1", spec.moe_intermediate, spec.hidden),
        ("w3", spec.moe_intermediate, spec.hidden),
        ("w2", spec.hidden, spec.moe_intermediate),
    ] {
        assert_eq!(in_features % 128, 0, "{name}");
        assert_eq!(out_features % 8, 0, "{name}");
        assert_eq!(
            out_features * in_features / 2,
            out_features * (in_features / 2)
        );
        assert_eq!(
            out_features * in_features / 32,
            out_features * (in_features / 32)
        );
        assert_eq!(
            (out_features / 8) * 32,
            out_features * 4,
            "{name} threads/row"
        );
    }
}

#[test]
fn flash_fp4_block32_scales_after_each_raw_dot() {
    let mut raw_products = [0.0_f32; 32];
    raw_products[0] = 1.0e20;
    raw_products[1] = -1.0e20;
    raw_products[2] = 1.0;
    let scale = 0.5_f32;

    let block32 = raw_products.iter().copied().sum::<f32>() * scale;
    let mut lanes = raw_products.map(|value| value * scale);
    for offset in [16, 8, 4, 2, 1] {
        let prior = lanes;
        for lane in 0..32 {
            lanes[lane] += prior[lane ^ offset];
        }
    }
    assert_eq!(block32, 0.5);
    assert_eq!(lanes[0], 0.0);
}

#[test]
fn flash_parity_stop_is_base_scoped_and_accepts_in_range_layers() {
    let dump = std::ffi::OsStr::new("/tmp/flash-parity");
    let zero = std::ffi::OsStr::new("0");
    let stop =
        flash_parity_stop_after_layer_for(&v4_spec::FLASH_0731, true, Some(dump), Some(zero))
            .unwrap()
            .unwrap();
    assert_eq!(stop.layer, 0);
    assert_eq!(stop.dir, std::path::PathBuf::from(dump));
    assert!(
        flash_parity_stop_after_layer_for(&v4_spec::FLASH_0731, false, Some(dump), Some(zero))
            .is_err()
    );
    assert!(
        flash_parity_stop_after_layer_for(&v4_spec::PRO, true, Some(dump), Some(zero)).is_err()
    );
    let one = std::ffi::OsStr::new("1");
    assert_eq!(
        flash_parity_stop_after_layer_for(&v4_spec::FLASH_0731, true, Some(dump), Some(one))
            .unwrap()
            .unwrap()
            .layer,
        1
    );
}

#[test]
fn flash_parity_stop_rejects_missing_dump_and_out_of_range_values() {
    assert!(
        flash_parity_stop_after_layer_for(
            &v4_spec::FLASH_0731,
            true,
            None,
            Some(std::ffi::OsStr::new("0"))
        )
        .is_err()
    );
    assert!(
        flash_parity_stop_after_layer_for(
            &v4_spec::FLASH_0731,
            true,
            Some(std::ffi::OsStr::new("/tmp/flash-parity")),
            Some(std::ffi::OsStr::new("43"))
        )
        .is_err()
    );
}

#[test]
fn flash_router_cublas_layout_is_rows_by_256_by_4096() {
    let rows = 1;
    let m = v4_spec::FLASH_0731.routed_experts;
    let k = v4_spec::FLASH_0731.hidden;
    assert_eq!((m, k), (256, 4_096));
    assert_eq!(rows * m, 256);
    assert_eq!(m * k, 1_048_576);
    let weight = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let input = [2.0_f32, 3.0];
    let output = (0..3)
        .map(|row| {
            (0..2)
                .map(|col| weight[row * 2 + col] * input[col])
                .sum::<f32>()
        })
        .collect::<Vec<_>>();
    assert_eq!(output, [8.0, 18.0, 28.0]);
}

#[test]
fn flash_router_libdevice_score_arm_is_flash_scoped_and_opt_in() {
    let libdevice = std::ffi::OsStr::new("libdevice");
    assert_eq!(
        flash_router_score_arm_for(&v4_spec::FLASH_0731, None).unwrap(),
        FlashRouterScoreArm::Canonical
    );
    assert_eq!(
        flash_router_score_arm_for(&v4_spec::FLASH_0731, Some(libdevice)).unwrap(),
        FlashRouterScoreArm::Libdevice
    );
    assert_eq!(
        flash_router_score_arm_for(&v4_spec::PRO, Some(libdevice)).unwrap(),
        FlashRouterScoreArm::Canonical
    );
    assert!(
        flash_router_score_arm_for(&v4_spec::FLASH_0731, Some(std::ffi::OsStr::new("other")))
            .is_err()
    );
}

#[test]
fn flash_router_libdevice_score_reference_has_official_threshold_bits() {
    let cases = [
        (0xbf80_0000, 0x3f0f_485c),
        (0x0000_0000, 0x3f55_224d),
        (0x3f80_0000, 0x3f92_af5a),
        (0x41a0_0000, 0x408f_1bbd),
        (0x41a0_0001, 0x408f_1bbd),
    ];
    for (input, expected) in cases {
        assert_eq!(
            flash_router_libdevice_score_host_reference(f32::from_bits(input)).to_bits(),
            expected,
            "input=0x{input:08x}"
        );
    }
}

#[test]
fn flash_mhc_cublas_layout_is_24_by_16384_row_major_dot() {
    let m = v4_state::MIX;
    let k = v4_state::HC * v4_spec::FLASH_0731.hidden;
    assert_eq!((m, k), (24, 16_384));
    let weight = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let input = [2.0_f32, 3.0];
    let output = (0..3)
        .map(|row| {
            (0..2)
                .map(|col| weight[row * 2 + col] * input[col])
                .sum::<f32>()
        })
        .collect::<Vec<_>>();
    assert_eq!(output, [8.0, 18.0, 28.0]);
}

#[test]
fn flash_mhc_rsqrt_debug_layout_records_input_and_committed_candidate() {
    assert_eq!(FLASH_MHC_RSQRT_DEBUG_FIELDS, 5);
    assert_eq!(
        flash_mhc_rsqrt_debug_fields(),
        [
            "square_sum_f32_bits",
            "mean_square_plus_eps_f32_bits",
            "newton_candidate_f32_bits",
            "libdevice_sqrt_f32_bits",
            "libdevice_rsqrt_f32_bits",
        ]
    );
    assert_eq!(
        flash_mhc_rsqrt_debug_fields()[FLASH_MHC_RSQRT_COMMITTED_CANDIDATE],
        FLASH_MHC_RSQRT_COMMITTED_FIELD
    );
}

#[test]
fn flash_l1_rmsnorm_direct_rsqrt_preserves_raw_bits() {
    const L1_CUTPOINT: &str =
        "results/flash-0731-l1-full-cutpoints-20260802T054500Z/official-cutpoints";
    const LANES: [(usize, u16); 3] = [(468, 0xbe75), (558, 0x3d75), (2290, 0x3d75)];

    let cutpoint = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(L1_CUTPOINT);
    let input = std::fs::read(cutpoint.join("ffn_hc_collapsed_bf16.bin"))
        .expect("read locked L1 FFN RMSNorm input");
    let input = input
        .chunks_exact(2)
        .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
        .collect::<Vec<_>>();
    assert_eq!(input.len(), v4_spec::FLASH_0731.hidden);

    let model_dir = v4_model_dir_for(&v4_spec::FLASH_0731).expect("pinned Flash model");
    let shard = safetensors::ShardFile::open(
        model_dir.join(v4_spec::FLASH_0731.shard_name(3).expect("L1 shard name")),
    )
    .expect("open pinned L1 shard");
    let norm = read_v4_bf16(&shard, "layers.1.ffn_norm.weight", &[4_096])
        .expect("read pinned L1 FFN norm");

    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let input_device = DeviceBuffer::from_host(&stream, &input).expect("upload L1 RMSNorm input");
    let norm_device = DeviceBuffer::from_host(&stream, &norm).expect("upload L1 RMSNorm weight");
    let mut debug = DeviceBuffer::<u32>::zeroed(&stream, FLASH_MHC_RSQRT_DEBUG_FIELDS)
        .expect("allocate rsqrt probe");
    unsafe {
        module
            .mhc_rsqrt_debug_v4(
                &stream,
                LaunchConfig::for_num_elems(1),
                &input_device,
                &mut debug,
            )
            .expect("launch direct rsqrt probe");
    }
    let debug = debug.to_host_vec(&stream).expect("copy rsqrt probe");
    assert_eq!(debug[0], 42_009_416.0_f32.to_bits());
    assert_eq!(debug[FLASH_MHC_RSQRT_COMMITTED_CANDIDATE], 0x3c21_c7d9);

    let output = step_l0_rmsnorm(
        &module,
        &stream,
        &input,
        &norm_device,
        v4_spec::FLASH_0731.hidden,
    )
    .expect("run L1 learned-weight RMSNorm");
    for (lane, expected) in LANES {
        assert_eq!(output[lane], expected, "lane {lane}");
    }
}

fn flash_pytorch_210_rmsnorm_tree(input: &[u16]) -> (f32, f32, f32) {
    assert_eq!(input.len(), 4_096);
    let squares = input
        .iter()
        .map(|&bits| {
            let value = v4_router::bf16_to_f32(bits);
            value * value
        })
        .collect::<Vec<_>>();
    let mut reduced = [0.0_f32; 512];
    for (thread, slot) in reduced.iter_mut().enumerate() {
        let base = thread * 4;
        let upper = base + 2_048;
        let a0 = squares[base] + squares[upper];
        let a1 = squares[base + 1] + squares[upper + 1];
        let a2 = squares[base + 2] + squares[upper + 2];
        let a3 = squares[base + 3] + squares[upper + 3];
        *slot = ((a0 + a1) + a2) + a3;
    }
    for offset in [256, 128, 64, 32] {
        for thread in 0..offset {
            reduced[thread] += reduced[thread + offset];
        }
    }
    for offset in [16, 8, 4, 2, 1] {
        for lane in 0..32 - offset {
            reduced[lane] += reduced[lane + offset];
        }
    }
    let sum = reduced[0];
    let mean = sum * (1.0 / 4_096.0);
    (sum, mean, 1.0 / (mean + 1e-6).sqrt())
}

fn flash_rmsnorm_test_input() -> Vec<u16> {
    (0..4_096)
        .map(|index| v4_router::f32_to_bf16_rne((index % 257) as f32 * 0.03125 - 4.0))
        .collect()
}

#[test]
fn flash_rmsnorm_host_tree_preserves_pinned_raw_bits() {
    let (sum, mean, _) = flash_pytorch_210_rmsnorm_tree(&flash_rmsnorm_test_input());
    assert_eq!(sum.to_bits(), 0x46aa_e594);
    assert_eq!(mean.to_bits(), 0x40aa_e594);
}

#[test]
fn flash_rmsnorm_oxide_preserves_pinned_raw_bits() {
    let input = flash_rmsnorm_test_input();
    let norm = vec![v4_router::f32_to_bf16_rne(1.0); 4_096];

    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let input = DeviceBuffer::from_host(&stream, &input).expect("upload RMSNorm input");
    let norm = DeviceBuffer::from_host(&stream, &norm).expect("upload RMSNorm norm");
    let mut squares = DeviceBuffer::<f32>::zeroed(&stream, 4_096).expect("allocate squares");
    let mut output = DeviceBuffer::<u16>::zeroed(&stream, 4_096).expect("allocate output");
    let mut trace = DeviceBuffer::<f32>::zeroed(&stream, 3).expect("allocate raw trace");
    unsafe {
        module
            .rmsnorm_flash_square_bf16(
                &stream,
                LaunchConfig::for_num_elems(4_096),
                &input,
                &mut squares,
            )
            .expect("launch rounded square materialization");
        module
            .rmsnorm_flash_learned_4096_bf16(
                &stream,
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                },
                &input,
                &norm,
                &squares,
                &mut output,
                &mut trace,
            )
            .expect("launch pinned Flash RMSNorm reduction");
    }
    let trace = trace.to_host_vec(&stream).expect("copy raw trace");
    for (actual, file) in [
        (trace[0], 0x46aa_e594),
        (trace[1], 0x40aa_e594),
        (trace[2], 0x3edd_8d9c),
    ] {
        assert_eq!(actual.to_bits(), file);
    }
    let output = output.to_host_vec(&stream).expect("copy normalized output");
    for (lane, expected) in [
        (0, 0xbfde),
        (1, 0xbfdc),
        (127, 0xbc5e),
        (128, 0),
        (256, 0x3fde),
        (4095, 0x3fc2),
    ] {
        assert_eq!(output[lane], expected, "lane {lane}");
    }
}

fn flash_l17_attention_rmsnorm_fixture() -> (Vec<u16>, Vec<u16>, [f32; 4]) {
    const CUTPOINT: &str =
        "results/flash-0731-l17-full-router-trace-20260802T051640Z/official-cutpoints";
    let cutpoint = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(CUTPOINT);
    let input = std::fs::read(cutpoint.join("input_hidden_bf16.bin"))
        .expect("read locked L17 mHC input")
        .chunks_exact(2)
        .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
        .collect::<Vec<_>>();
    let pre = std::fs::read(cutpoint.join("attn_hc_pre_tilelang_f32.bin"))
        .expect("read locked L17 mHC pre")
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect::<Vec<_>>();
    assert_eq!(input.len(), v4_state::HC * v4_spec::FLASH_0731.hidden);
    let pre: [f32; 4] = pre.try_into().expect("L17 mHC pre has four lanes");
    let collapsed = (0..v4_spec::FLASH_0731.hidden)
        .map(|column| {
            let lanes = [
                input[column],
                input[v4_spec::FLASH_0731.hidden + column],
                input[2 * v4_spec::FLASH_0731.hidden + column],
                input[3 * v4_spec::FLASH_0731.hidden + column],
            ];
            v4_router::f32_to_bf16_rne(flash_hc_serial_sum4(pre, lanes).3)
        })
        .collect::<Vec<_>>();
    let model_dir = v4_model_dir_for(&v4_spec::FLASH_0731).expect("pinned Flash model");
    let shard = safetensors::ShardFile::open(
        model_dir.join(v4_spec::FLASH_0731.shard_name(19).expect("L17 shard name")),
    )
    .expect("open pinned L17 shard");
    let norm = read_v4_bf16(&shard, "layers.17.attn_norm.weight", &[4_096])
        .expect("read pinned L17 attention norm");
    (collapsed, norm, pre)
}

#[inline(never)]
fn flash_test_mul_rn_f32(left: f32, right: f32) -> f32 {
    let left = std::hint::black_box(left);
    let right = std::hint::black_box(right);
    let value = left * right;
    unsafe { core::ptr::read_volatile(&value) }
}

#[inline(never)]
fn flash_test_add_rn_f32(left: f32, right: f32) -> f32 {
    let left = std::hint::black_box(left);
    let right = std::hint::black_box(right);
    let value = left + right;
    unsafe { core::ptr::read_volatile(&value) }
}

#[test]
fn flash_l17_attention_rmsnorm_preserves_raw_bits() {
    let (input, norm, pre) = flash_l17_attention_rmsnorm_fixture();
    let (sum, mean, inv) = flash_pytorch_210_rmsnorm_tree(&input);
    assert_eq!(sum.to_bits(), 0x51ad_0f12);
    assert_eq!((mean + 1e-6).to_bits(), 0x4bad_0f12);
    assert_eq!(inv.to_bits(), 0x395c_2a34);

    let squares = input
        .iter()
        .map(|&bits| {
            let value = v4_router::bf16_to_f32(bits);
            value * value
        })
        .collect::<Vec<_>>();
    let legacy_sum = v4_router::pytorch_contiguous_sum_f32(&squares);
    let legacy_mean = legacy_sum * (1.0 / 4_096.0) + 1e-6;
    let legacy_inv = 1.0 / legacy_mean.sqrt();
    assert_eq!(legacy_sum.to_bits(), 0x51ad_0f14);
    assert_eq!(legacy_mean.to_bits(), 0x4bad_0f14);
    assert_eq!(legacy_inv.to_bits(), 0x395c_2a33);

    let lane = 741;
    assert_eq!(
        pre.map(f32::to_bits),
        [0x3f0e_e430, 0x3f50_e4a5, 0x3e8a_94a8, 0x3c09_abf2]
    );
    assert_eq!(input[lane], 0x449c);
    assert_eq!(norm[lane], 0x3d87);
    let official_value = flash_test_mul_rn_f32(
        flash_test_mul_rn_f32(v4_router::bf16_to_f32(input[lane]), inv),
        v4_router::bf16_to_f32(norm[lane]),
    );
    let legacy_value = flash_test_mul_rn_f32(
        flash_test_mul_rn_f32(v4_router::bf16_to_f32(input[lane]), legacy_inv),
        v4_router::bf16_to_f32(norm[lane]),
    );
    assert_eq!(official_value.to_bits(), 0x3c8d_8000);
    assert_eq!(legacy_value.to_bits(), 0x3c8d_7fff);
    assert_eq!(v4_router::f32_to_bf16_rne(official_value), 0x3c8e);
    assert_eq!(v4_router::f32_to_bf16_rne(legacy_value), 0x3c8d);

    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let input = DeviceBuffer::from_host(&stream, &input).expect("upload L17 RMSNorm input");
    let norm = DeviceBuffer::from_host(&stream, &norm).expect("upload L17 RMSNorm weight");
    let mut output = DeviceBuffer::<u16>::zeroed(&stream, 4_096).expect("allocate output");
    let mut trace = DeviceBuffer::<f32>::zeroed(&stream, 3).expect("allocate raw trace");
    let squares = step_flash_learned_rmsnorm_4096_device_into(
        &module,
        &stream,
        &input,
        &norm,
        &mut output,
        &mut trace,
    )
    .expect("run pinned L17 attention RMSNorm");
    assert_eq!(squares[741].to_bits(), 0x49be_2000);
    let trace = trace.to_host_vec(&stream).expect("copy raw trace");
    assert_eq!(
        trace.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
        [0x51ad_0f12, 0x4bad_0f12, 0x395c_2a34]
    );
    assert_eq!(
        output
            .to_host_vec(&stream)
            .expect("copy L17 RMSNorm output")[741],
        0x3c8e
    );
}

fn flash_pytorch_210_mhc_tree(input: &[u16]) -> (f32, f32) {
    assert_eq!(input.len(), 16_384);
    let squares = input
        .iter()
        .map(|&bits| {
            let value = v4_router::bf16_to_f32(bits);
            value * value
        })
        .collect::<Vec<_>>();
    let mut reduced = [0.0_f32; 512];
    for (thread, slot) in reduced.iter_mut().enumerate() {
        let base = thread * 4;
        let mut lanes = [
            squares[base],
            squares[base + 1],
            squares[base + 2],
            squares[base + 3],
        ];
        for k in 1..8 {
            let offset = 2_048 * k;
            for lane in 0..4 {
                lanes[lane] += squares[base + offset + lane];
            }
        }
        *slot = ((lanes[0] + lanes[1]) + lanes[2]) + lanes[3];
    }
    for offset in [256, 128, 64, 32] {
        for thread in 0..offset {
            reduced[thread] += reduced[thread + offset];
        }
    }
    for offset in [16, 8, 4, 2, 1] {
        for lane in 0..32 - offset {
            reduced[lane] += reduced[lane + offset];
        }
    }
    let sum = reduced[0];
    (sum, sum * (1.0 / 16_384.0) + 1e-6)
}

fn flash_l6_mhc_input() -> Vec<u16> {
    const L6_CUTPOINT: &str =
        "results/flash-0731-l6-full-router-trace-20260802T044543Z/official-cutpoints";
    std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(L6_CUTPOINT)
            .join("input_hidden_bf16.bin"),
    )
    .expect("read locked L6 mHC input")
    .chunks_exact(2)
    .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
    .collect()
}

#[test]
fn flash_mhc_16384_host_tree_preserves_l6_raw_bits() {
    let (sum, mean_eps) = flash_pytorch_210_mhc_tree(&flash_l6_mhc_input());
    assert_eq!(sum.to_bits(), 0x5208_aec4);
    assert_eq!(mean_eps.to_bits(), 0x4b08_aec4);
}

#[test]
fn flash_mhc_16384_oxide_preserves_l6_raw_bits() {
    let input = flash_l6_mhc_input();
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let input = DeviceBuffer::from_host(&stream, &input).expect("upload L6 mHC input");
    let mut squares = DeviceBuffer::<f32>::zeroed(&stream, 16_384).expect("allocate squares");
    let mut rsqrt = DeviceBuffer::<f32>::zeroed(&stream, 1).expect("allocate rsqrt");
    let mut debug = DeviceBuffer::<u32>::zeroed(&stream, FLASH_MHC_RSQRT_DEBUG_FIELDS)
        .expect("allocate mHC trace");
    unsafe {
        module
            .rmsnorm_flash_square_bf16(
                &stream,
                LaunchConfig::for_num_elems(16_384),
                &input,
                &mut squares,
            )
            .expect("launch mHC square materialization");
        module
            .mhc_flash_reduce_rsqrt_16384(
                &stream,
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                },
                &squares,
                &mut rsqrt,
                &mut debug,
            )
            .expect("launch fixed mHC reduction");
    }
    let debug = debug.to_host_vec(&stream).expect("copy mHC trace");
    assert_eq!(debug[0], 0x5208_aec4);
    assert_eq!(debug[1], 0x4b08_aec4);
    assert_eq!(debug[FLASH_MHC_RSQRT_COMMITTED_CANDIDATE], 0x39af_2ce9);
    assert_eq!(
        rsqrt.to_host_vec(&stream).expect("copy mHC rsqrt")[0].to_bits(),
        0x39af_2ce9
    );
}

fn flash_hc_serial_sum4(coefficients: [f32; 4], inputs: [u16; 4]) -> ([f32; 4], f32, f32, f32) {
    let product = |coefficient: f32, input: u16| {
        let value = coefficient * f32::from_bits((input as u32) << 16);
        // Keep the CPU regression's products observably rounded before
        // the following add, matching the explicit device intrinsics.
        unsafe { core::ptr::read_volatile(&value) }
    };
    let products = [
        product(coefficients[0], inputs[0]),
        product(coefficients[1], inputs[1]),
        product(coefficients[2], inputs[2]),
        product(coefficients[3], inputs[3]),
    ];
    let p01 = unsafe { core::ptr::read_volatile(&(products[0] + products[1])) };
    let p012 = unsafe { core::ptr::read_volatile(&(p01 + products[2])) };
    let value = unsafe { core::ptr::read_volatile(&(p012 + products[3])) };
    (products, p01, p012, value)
}

#[test]
fn flash_ffn_hc_index124_uses_official_serial_raw_bits() {
    // L3/token0 single-index certificate: the four BF16 source lanes
    // and actual official TileLang pre coefficients.  The final cast is
    // the official `ffn_hc_collapsed_bf16[124]` bit pattern.
    let coefficients = [
        f32::from_bits(0x3d83_6612),
        f32::from_bits(0x3b27_6525),
        f32::from_bits(0x3d69_48b1),
        f32::from_bits(0x3f71_20ff),
    ];
    let (products, p01, p012, value) =
        flash_hc_serial_sum4(coefficients, [0xc529, 0xc349, 0xc56e, 0x4348]);
    assert_eq!(
        products.map(f32::to_bits),
        [0xc32d_7cc4, 0xbf03_6e6a, 0xc358_e195, 0x433c_61c7]
    );
    assert_eq!(p01.to_bits(), 0xc32e_0032);
    assert_eq!(p012.to_bits(), 0xc3c3_70e4);
    assert_eq!(value.to_bits(), 0xc34a_8001);
    assert_eq!(v4_router::f32_to_bf16_rne(value), 0xc34b);
}

#[test]
fn flash_parity_manifest_records_row_major_little_endian_bf16_shape() {
    let manifest = flash_parity_manifest(
        "input_hidden_bf16",
        FlashParityDtype::Bf16,
        &[1, 4, 8],
        64,
        "a".repeat(64).as_str(),
    )
    .unwrap();
    assert_eq!(manifest["dtype"], "BF16");
    assert_eq!(manifest["shape"], serde_json::json!([1, 4, 8]));
    assert_eq!(manifest["layout"], "row_major");
    assert_eq!(manifest["endianness"], "little");
    assert_eq!(manifest["byte_len"], 64);
}

#[test]
fn flash_parity_manifest_records_raw_u32_trace_words() {
    let manifest = flash_parity_manifest(
        "attn_hc_post_index16102_u32",
        FlashParityDtype::U32,
        &[21],
        84,
        "b".repeat(64).as_str(),
    )
    .unwrap();
    assert_eq!(manifest["dtype"], "U32");
    assert_eq!(manifest["shape"], serde_json::json!([21]));
    assert_eq!(manifest["byte_len"], 84);
}

#[test]
fn flash_parity_manifest_records_route_slot_fp8_shapes() {
    let spec = &v4_spec::FLASH_0731;
    let input = flash_parity_manifest(
        "expert_input_fp8_e4m3",
        FlashParityDtype::U8,
        &[1, spec.experts_per_token, spec.hidden],
        spec.experts_per_token * spec.hidden,
        "f".repeat(64).as_str(),
    )
    .unwrap();
    let scale = flash_parity_manifest(
        "expert_input_scale_e8m0",
        FlashParityDtype::U8,
        &[1, spec.experts_per_token, spec.hidden / v4_state::FP8_BLOCK],
        spec.experts_per_token * spec.hidden / v4_state::FP8_BLOCK,
        "0".repeat(64).as_str(),
    )
    .unwrap();
    assert_eq!(input["shape"], serde_json::json!([1, 6, 4096]));
    assert_eq!(scale["shape"], serde_json::json!([1, 6, 32]));
    assert_eq!(input["dtype"], "U8");
    assert_eq!(scale["dtype"], "U8");
}

#[test]
fn flash_parity_router_debug_manifest_shapes_are_explicit() {
    let logits = flash_parity_manifest(
        "router_gate_logits_f32",
        FlashParityDtype::F32,
        &[1, v4_spec::FLASH_0731.routed_experts],
        v4_spec::FLASH_0731.routed_experts * std::mem::size_of::<f32>(),
        "c".repeat(64).as_str(),
    )
    .unwrap();
    let selected = flash_parity_manifest(
        "selected_scores_f32",
        FlashParityDtype::F32,
        &[1, v4_spec::FLASH_0731.experts_per_token],
        v4_spec::FLASH_0731.experts_per_token * std::mem::size_of::<f32>(),
        "d".repeat(64).as_str(),
    )
    .unwrap();
    let denom = flash_parity_manifest(
        "route_denom_f32",
        FlashParityDtype::F32,
        &[1],
        std::mem::size_of::<f32>(),
        "e".repeat(64).as_str(),
    )
    .unwrap();
    assert_eq!(logits["shape"], serde_json::json!([1, 256]));
    assert_eq!(selected["shape"], serde_json::json!([1, 6]));
    assert_eq!(denom["shape"], serde_json::json!([1]));
}

#[test]
fn flash_b1_phase_profile_closes_without_double_counting_nested_work() {
    let fixed = FixedLoadTelemetry {
        fixed_read_alloc_ns: 5,
        fixed_decode_ns: 7,
        fixed_h2d_ns: 8,
        fixed_h2d_bytes: 40,
        fixed_source_bytes: 40,
        cache_status: "miss",
        ..FixedLoadTelemetry::default()
    };
    let stage = LayerStageTelemetry {
        attention_ns: 10,
        commit_ns: 2,
        router_ns: 15,
        shared_ns: 8,
        routed_ns: 20,
        routed_read_ns: 3,
        routed_h2d_ns: 4,
        routed_kernel_ns: 5,
        ..LayerStageTelemetry::default()
    };
    let layer = flash_b1_layer_phase_profile_json(0, 100, 20, &fixed, 10, &stage, 0).unwrap();
    assert_eq!(layer["top_level_attributed_ns"], 85);
    assert_eq!(layer["unattributed_gap_ns"], 15);
    let timing = FlashB1PhaseTiming {
        layers: vec![layer],
        layer_outer_ns: 100,
        final_heads: vec![serde_json::json!({"outer":{"wall_ns":20}})],
        final_head_outer_ns: 20,
    };
    let request = flash_b1_request_phase_profile_json(&timing, 140).unwrap();
    assert_eq!(request["top_level_attributed_ns"], 120);
    assert_eq!(request["unattributed_gap_ns"], 20);
    assert!(request["closure"]["exact"].as_bool().unwrap());
}

#[test]
fn flash_b1_phase_profile_marks_background_host_work_without_charging_it_twice() {
    let fixed = FixedLoadTelemetry {
        fixed_read_alloc_ns: 50,
        fixed_decode_ns: 20,
        fixed_h2d_ns: 10,
        fixed_h2d_bytes: 40,
        fixed_source_bytes: 40,
        cache_status: "prefetched_host",
        ..FixedLoadTelemetry::default()
    };
    let stage = LayerStageTelemetry {
        routed_prefetched: true,
        routed_ns: 10,
        routed_read_ns: 50,
        ..LayerStageTelemetry::default()
    };
    let layer = flash_b1_layer_phase_profile_json(1, 30, 5, &fixed, 5, &stage, 0).unwrap();
    assert!(
        layer["top_level"]["fixed"]["host_prefetched"]
            .as_bool()
            .unwrap()
    );
    assert!(
        layer["top_level"]["routed"]["host_prefetched"]
            .as_bool()
            .unwrap()
    );
    assert_eq!(layer["top_level_attributed_ns"], 20);
}

#[test]
fn b2_generate_active_set_keeps_the_survivor_after_peer_eos() {
    let mut active = [true, true];
    assert_eq!(b2_generate_active_indices(&active), vec![0, 1]);
    assert_eq!(
        greedy_argmax_decision(1, 0, 0, 2, V4_EOS_TOKEN_ID),
        GreedyDecision::EmitAndStop(GreedyStopReason::Eos)
    );
    active[0] = false;
    assert_eq!(b2_generate_active_indices(&active), vec![1]);
    assert_eq!(
        greedy_argmax_decision(1, 0, 0, 2, 42),
        GreedyDecision::EmitAndContinue
    );
    assert_eq!(b2_generate_active_indices(&active), vec![1]);
}

#[test]
fn b4_generate_survivors_keep_active_row_metadata_and_conserve_ledgers() {
    let prompts =
        parse_b2_generate_token_ids::<4>("10;20;30;40", "COLIBRI_V4_B4_TOKEN_IDS").unwrap();
    assert_eq!(
        validate_b2_generate_inputs_with_max_context::<4>(&prompts, 1, DEFAULT_V4_MAX_CONTEXT)
            .unwrap(),
        [1, 1, 1, 1]
    );
    let active = [false, true, false, true];
    assert_eq!(b2_generate_active_indices(&active), vec![1, 3]);
    let rows = [
        [101_i64, 102, 103, 104, 105, 106],
        [301, 302, 303, 304, 305, 306],
    ]
    .concat();
    let mut total = B2Physical::default();
    let mut requests: [B2RequestPhysical; 4] =
        std::array::from_fn(|_| B2RequestPhysical::default());
    for (row, request) in b2_generate_active_indices(&active).into_iter().enumerate() {
        let metadata = b2_router_metadata_row(true, &rows, row, 2).unwrap();
        total
            .record_request_router_metadata(true, metadata)
            .unwrap();
        requests[request]
            .record_initial_state_source_bytes((request + 1) * 10)
            .unwrap();
        requests[request]
            .record_final_head_source_bytes((request + 1) * 100)
            .unwrap();
        total
            .record_initial_state_source_bytes((request + 1) * 10)
            .unwrap();
        total
            .record_final_head_source_bytes((request + 1) * 100)
            .unwrap();
    }
    assert_eq!(
        b2_router_metadata_row(true, &rows, 0, 2).unwrap(),
        &[101, 102, 103, 104, 105, 106]
    );
    assert_eq!(
        b2_router_metadata_row(true, &rows, 1, 2).unwrap(),
        &[301, 302, 303, 304, 305, 306]
    );
    assert_eq!(
        total.request_router_metadata_source_bytes,
        2 * v4_router::V4_TOPK * std::mem::size_of::<i64>()
    );
    assert_eq!(
        total.initial_state_source_bytes,
        requests
            .iter()
            .map(|request| request.initial_state_source_bytes)
            .sum::<usize>()
    );
    assert_eq!(
        total.final_head_source_bytes,
        requests
            .iter()
            .map(|request| request.final_head_source_bytes)
            .sum::<usize>()
    );
}

#[test]
fn b2_raw_runtime_ledger_and_ordered_layer_digest_sensitivity() {
    let (source, h2d) = b2_raw_runtime_ledger(64, 128, 64).unwrap();
    assert_eq!((source, h2d), (64, 192));

    let digest = B2LayerDigest {
        layer: 0,
        route_ids: vec![1, 2],
        route_weight_bits: vec![3, 4],
        attention_topk_digest: 5,
        hidden_digest: 6,
        kv_digest: 7,
        main_kv_state_digest: 8,
        main_score_state_digest: 9,
        indexer_kv_state_digest: Some(10),
        indexer_score_state_digest: Some(11),
    };
    let baseline = B2LayerDigest::ordered_chain_sha256(&[digest.clone()]).unwrap();
    let mut variants = Vec::new();
    let mut changed = digest.clone();
    changed.layer = 1;
    variants.push(changed);
    let mut changed = digest.clone();
    changed.route_ids.push(12);
    variants.push(changed);
    let mut changed = digest.clone();
    changed.route_weight_bits.push(13);
    variants.push(changed);
    let mut changed = digest.clone();
    changed.attention_topk_digest = 14;
    variants.push(changed);
    let mut changed = digest.clone();
    changed.hidden_digest = 15;
    variants.push(changed);
    let mut changed = digest.clone();
    changed.kv_digest = 16;
    variants.push(changed);
    let mut changed = digest.clone();
    changed.main_kv_state_digest = 17;
    variants.push(changed);
    let mut changed = digest.clone();
    changed.main_score_state_digest = 18;
    variants.push(changed);
    let mut changed = digest.clone();
    changed.indexer_kv_state_digest = None;
    variants.push(changed);
    let mut changed = digest.clone();
    changed.indexer_score_state_digest = None;
    variants.push(changed);
    for changed in variants {
        assert_ne!(
            B2LayerDigest::ordered_chain_sha256(&[changed]).unwrap(),
            baseline
        );
    }
    let second = B2LayerDigest {
        layer: 1,
        ..digest.clone()
    };
    assert_ne!(
        B2LayerDigest::ordered_chain_sha256(&[digest.clone(), second.clone()]).unwrap(),
        B2LayerDigest::ordered_chain_sha256(&[second, digest]).unwrap()
    );
}

#[test]
fn b2_generate_result_includes_final_digest_and_request_ledgers() {
    let request = B2GenerateRequest {
        prompt_ids: vec![7],
        input_ids: vec![7, 42],
        position: 1,
        persistent: v4_state::V4SerialPersistentState::new(1).unwrap(),
        hidden: Vec::new(),
        generated_ids: vec![42],
        stop_reason: Some(GreedyStopReason::MaxNewTokens),
        tokens: vec![serde_json::json!({"token_position": 0, "input_id": 7})],
        finals: vec![serde_json::json!({
            "argmax": 42,
            "logits_f32_digest": "000000000000002a",
        })],
        physical: B2RequestPhysical {
            initial_state_source_bytes: 14,
            final_head_source_bytes: 28,
        },
        flash_b1_phase: FlashB1PhaseTiming::default(),
    };
    let request_json = b2_generate_request_json(1, &request);
    assert_eq!(request_json["request"], 1);
    assert_eq!(request_json["generated_ids"], serde_json::json!([42]));
    assert_eq!(request_json["stop_reason"], "max_new_tokens");
    assert_eq!(
        request_json["finals"][0]["logits_f32_digest"],
        "000000000000002a"
    );
    assert_eq!(request_json["physical"]["initial_state_source_bytes"], 14);
    assert_eq!(request_json["physical"]["final_head_source_bytes"], 28);

    let mut physical = B2Physical {
        fixed_source_bytes: 101,
        fixed_h2d_bytes: 202,
        routed_source_bytes: 606,
        routed_h2d_bytes: 606,
        ..B2Physical::default()
    };
    physical
        .record_request_router_metadata(true, &[1, 2, 3, 4, 5, 6])
        .unwrap();
    physical.record_initial_state_source_bytes(14).unwrap();
    physical.record_final_head_source_bytes(28).unwrap();
    let ledger = physical.json_with_prefetch(None);
    assert_eq!(ledger["fixed_source_bytes"], 101);
    assert_eq!(ledger["request_router_metadata_source_bytes"], 48);
    assert_eq!(ledger["routed_h2d_bytes"], 606);
    assert_eq!(ledger["initial_state_source_bytes"], 14);
    assert_eq!(ledger["final_head_source_bytes"], 28);
}

#[test]
fn b2_generation_source_ledgers_conserve_request_decisions() {
    let mut total = B2Physical::default();
    let mut first = B2RequestPhysical::default();
    let mut second = B2RequestPhysical::default();
    for (request, initial_state, final_head) in [(&mut first, 14, 100), (&mut second, 28, 200)] {
        request
            .record_initial_state_source_bytes(initial_state)
            .unwrap();
        request.record_final_head_source_bytes(final_head).unwrap();
        total
            .record_initial_state_source_bytes(initial_state)
            .unwrap();
        total.record_final_head_source_bytes(final_head).unwrap();
    }
    assert_eq!(
        total.initial_state_source_bytes,
        first.initial_state_source_bytes + second.initial_state_source_bytes
    );
    assert_eq!(
        total.final_head_source_bytes,
        first.final_head_source_bytes + second.final_head_source_bytes
    );
}

#[test]
fn b2_row_set_keeps_router_metadata_request_local_and_conserves_ledgers() {
    let hash_rows = [[11_i64, 12, 13, 14, 15, 16], [21_i64, 22, 23, 24, 25, 26]].concat();
    let first = b2_router_metadata_row(true, &hash_rows, 0, 2).unwrap();
    let second = b2_router_metadata_row(true, &hash_rows, 1, 2).unwrap();
    assert_eq!(first, &[11, 12, 13, 14, 15, 16]);
    assert_eq!(second, &[21, 22, 23, 24, 25, 26]);
    assert_ne!(first, second, "request metadata crossed row-set ownership");
    assert_eq!(
        b2_router_metadata_row(false, &[] as &[i64], 0, 2).unwrap(),
        &[] as &[i64]
    );
    assert!(b2_router_metadata_row(false, &hash_rows, 0, 2).is_err());

    let mut serial = B2Physical {
        fixed_source_bytes: 101,
        fixed_h2d_bytes: 202,
        routed_source_bytes: 606,
        routed_h2d_bytes: 606,
        ..B2Physical::default()
    };
    serial.record_request_router_metadata(true, first).unwrap();
    serial.fixed_source_bytes += 101;
    serial.fixed_h2d_bytes += 202;
    serial.record_request_router_metadata(true, second).unwrap();

    let mut stationary = B2Physical {
        fixed_source_bytes: 101,
        fixed_h2d_bytes: 202,
        routed_source_bytes: 606,
        routed_h2d_bytes: 606,
        ..B2Physical::default()
    };
    stationary
        .record_request_router_metadata(true, first)
        .unwrap();
    stationary
        .record_request_router_metadata(true, second)
        .unwrap();

    assert_eq!(stationary.fixed_source_bytes * 2, serial.fixed_source_bytes);
    assert_eq!(stationary.fixed_h2d_bytes * 2, serial.fixed_h2d_bytes);
    assert_eq!(
        stationary.request_router_metadata_source_bytes,
        serial.request_router_metadata_source_bytes
    );
    assert_eq!(
        stationary.request_router_metadata_h2d_bytes,
        serial.request_router_metadata_h2d_bytes
    );
    assert_eq!(stationary.routed_source_bytes, serial.routed_source_bytes);
    assert_eq!(stationary.routed_h2d_bytes, serial.routed_h2d_bytes);
}

#[test]
fn greedy_id_schedule_stops_on_eos_or_max_new_tokens() {
    assert_eq!(greedy_forward_tokens(1, 0).unwrap(), 1);
    assert_eq!(greedy_forward_tokens(1, 1).unwrap(), 1);
    assert_eq!(greedy_forward_tokens(1, 2).unwrap(), 2);
    assert_eq!(greedy_forward_tokens(2, 2).unwrap(), 3);
    assert!(greedy_forward_tokens(0, 1).is_err());

    assert_eq!(
        greedy_argmax_decision(1, 0, 0, 2, V4_EOS_TOKEN_ID),
        GreedyDecision::EmitAndStop(GreedyStopReason::Eos),
        "an EOS after a one-token prompt consumes one forward and is not fed back"
    );
    assert_eq!(
        greedy_argmax_decision(1, 0, 0, 2, 42),
        GreedyDecision::EmitAndContinue,
        "a non-EOS first argmax is fed into the second forward"
    );
    assert_eq!(
        greedy_argmax_decision(1, 1, 1, 2, V4_EOS_TOKEN_ID),
        GreedyDecision::EmitAndStop(GreedyStopReason::Eos),
        "the second argmax EOS is emitted after exactly two forwards"
    );
    assert_eq!(
        greedy_argmax_decision(1, 1, 1, 2, 42),
        GreedyDecision::EmitAndStop(GreedyStopReason::MaxNewTokens),
        "a non-EOS sequence stops only after the requested new-token count"
    );

    assert_eq!(greedy_forward_tokens(5, 1).unwrap(), 5);
    assert!(
        (0..4).all(|position| !b1_needs_final_head(5, position)),
        "intermediate chat prompt positions do not invoke the final head"
    );
    assert!(b1_needs_final_head(5, 4));
    assert!(b1_needs_final_head(5, 5));
    assert_eq!(
        greedy_argmax_decision(5, 4, 0, 1, 42),
        GreedyDecision::EmitAndStop(GreedyStopReason::MaxNewTokens),
        "five prompt positions plus one new token requires five forwards"
    );
}

#[test]
fn compressed_boundary_stage_comparator_attributes_prepared_and_old_prefix_failures() {
    let expected_row = [0x3f80_u16, 0x4000, 0x4040, 0x4080];
    let mut prepared_row = expected_row;
    prepared_row[2] = 0x40a0;
    assert_eq!(
        check_compressed_boundary_bf16(
            "prepared_compressed_row",
            9,
            27,
            6,
            4,
            &expected_row,
            &prepared_row,
        )
        .unwrap_err()
        .to_string(),
        "stage=prepared_compressed_row layer=9 position=27 row=6 index=2 old=0x4040 new=0x40a0"
    );

    let expected_prefix = [1_u16, 2, 3, 4, 5, 6, 7, 8];
    let mut committed_prefix = expected_prefix;
    committed_prefix[1] = 20;
    assert_eq!(
        check_compressed_boundary_bf16(
            "post_commit_compressed_prefix",
            9,
            27,
            0,
            4,
            &expected_prefix,
            &committed_prefix,
        )
        .unwrap_err()
        .to_string(),
        "stage=post_commit_compressed_prefix layer=9 position=27 row=0 index=1 old=0x0002 new=0x0014"
    );
}

#[test]
fn generic_stationary_shared_scratch_table_covers_hca_csa_and_copy_ranges() {
    let scratch = GenericStationaryScratchGeometry::max();
    let plan = v4_state::LayerStationaryRequestPlan::new(129, 17).unwrap();
    let shared_topk_rows = GenericStationaryPath::Hca128
        .max_topk_rows(plan)
        .max(GenericStationaryPath::Csa4.max_topk_rows(plan));
    let shared_attention_elements = shared_topk_rows * v4_state::Q_HEAD_DIM;

    for (path, expected_width, expected_ratio, expected_tail_rows) in [
        (GenericStationaryPath::Hca128, 512, 128, 128),
        (GenericStationaryPath::Csa4, 1_024, 4, 8),
    ] {
        let main = scratch.main_elements(path);
        let tail = scratch.tail_elements(path);
        let compressed_rows = path.compressed_rows(plan);
        let composite_rows = path.topk_rows(compressed_rows);
        assert_eq!(path.compressor_width(), expected_width);
        assert_eq!(path.ratio(), expected_ratio);
        assert_eq!(path.tail_rows(), expected_tail_rows);
        assert_eq!(main, expected_width);
        assert_eq!(tail, expected_tail_rows * expected_width);
        assert!(compressor_workspace_contract_matches(
            v4_state::HIDDEN,
            main * v4_state::HIDDEN,
            main * v4_state::HIDDEN,
            expected_ratio * main,
            main,
            main,
            main,
            main,
            expected_ratio,
        ));
        assert!(generic_stationary_range_fits(tail, 0, tail, 0, tail));
        assert!(generic_stationary_range_fits(
            tail,
            path.compressor_slot(expected_ratio - 1) * main,
            main,
            0,
            main,
        ));
        assert!(generic_stationary_range_fits(
            tail,
            0,
            v4_state::Q_HEAD_DIM,
            0,
            v4_state::Q_HEAD_DIM,
        ));
        assert!(generic_stationary_range_fits(
            v4_state::Q_HEAD_DIM,
            0,
            compressed_rows * v4_state::Q_HEAD_DIM,
            (compressed_rows - 1) * v4_state::Q_HEAD_DIM,
            v4_state::Q_HEAD_DIM,
        ));
        assert!(generic_stationary_range_fits(
            v4_state::KV_WINDOW * v4_state::Q_HEAD_DIM,
            0,
            shared_attention_elements,
            0,
            v4_state::KV_WINDOW * v4_state::Q_HEAD_DIM,
        ));
        assert!(generic_stationary_range_fits(
            compressed_rows * v4_state::Q_HEAD_DIM,
            0,
            shared_attention_elements,
            v4_state::KV_WINDOW * v4_state::Q_HEAD_DIM,
            compressed_rows * v4_state::Q_HEAD_DIM,
        ));
        assert!(generic_stationary_range_fits(
            v4_state::Q_HEAD_DIM,
            0,
            shared_attention_elements,
            (v4_state::KV_WINDOW + compressed_rows - 1) * v4_state::Q_HEAD_DIM,
            v4_state::Q_HEAD_DIM,
        ));
        assert!(generic_stationary_range_fits(
            composite_rows,
            0,
            shared_topk_rows,
            0,
            composite_rows,
        ));
        assert!(shared_topk_rows >= composite_rows);
    }

    assert!(
        !generic_stationary_range_fits(
            scratch.tail_elements(GenericStationaryPath::Hca128),
            0,
            scratch.tail_elements(GenericStationaryPath::Csa4),
            0,
            scratch.tail_elements(GenericStationaryPath::Hca128),
        ),
        "v2's HCA persistent-tail to CSA-candidate-tail copy must be rejected"
    );

    let indexer = scratch.csa_indexer_elements;
    let indexer_tail = 8 * indexer;
    let indexer_cache = plan.csa_compressed_rows * 128;
    assert_eq!(indexer, 256);
    assert!(generic_stationary_range_fits(
        indexer_tail,
        0,
        indexer_tail,
        0,
        indexer_tail,
    ));
    assert!(generic_stationary_range_fits(
        indexer_cache,
        0,
        indexer_cache,
        0,
        indexer_cache,
    ));
    assert!(generic_stationary_range_fits(
        indexer_tail,
        4 * indexer,
        indexer,
        0,
        indexer,
    ));
    assert!(compressor_workspace_contract_matches(
        v4_state::HIDDEN,
        indexer * v4_state::HIDDEN,
        indexer * v4_state::HIDDEN,
        4 * indexer,
        indexer,
        indexer,
        indexer,
        indexer,
        4,
    ));
    assert!(generic_stationary_range_fits(indexer_tail, 0, 128, 0, 128,));
    assert!(generic_stationary_range_fits(
        64 * 128,
        0,
        64 * 128,
        0,
        64 * 128,
    ));
    assert_eq!(
        v4_state::HC * v4_state::HIDDEN,
        4 * v4_state::HIDDEN,
        "the only generic terminal D2H row remains geometry-invariant"
    );

    for (path, position, expected_active_topk) in [
        (GenericStationaryPath::Hca128, 0, 128),
        (GenericStationaryPath::Hca128, 3, 128),
        (GenericStationaryPath::Hca128, 127, 129),
        (GenericStationaryPath::Hca128, 128, 129),
        (GenericStationaryPath::Csa4, 0, 128),
        (GenericStationaryPath::Csa4, 3, 129),
        (GenericStationaryPath::Csa4, 127, 160),
        (GenericStationaryPath::Csa4, 128, 160),
    ] {
        let active_topk = path.composite_capacity_rows(position);
        let compressed_rows = (position + 1) / path.ratio();
        assert_eq!(active_topk, expected_active_topk);
        assert!(generic_stationary_range_fits(
            active_topk,
            0,
            shared_topk_rows,
            0,
            active_topk,
        ));
        assert!(generic_stationary_range_fits(
            v4_state::KV_WINDOW * v4_state::Q_HEAD_DIM,
            0,
            shared_attention_elements,
            0,
            v4_state::KV_WINDOW * v4_state::Q_HEAD_DIM,
        ));
        if compressed_rows != 0 {
            assert!(generic_stationary_range_fits(
                compressed_rows * v4_state::Q_HEAD_DIM,
                0,
                shared_attention_elements,
                v4_state::KV_WINDOW * v4_state::Q_HEAD_DIM,
                compressed_rows * v4_state::Q_HEAD_DIM,
            ));
        }
        assert!(sparse_attention_score_reuse_workspace_matches(
            v4_state::Q_HEADS * v4_state::Q_HEAD_DIM,
            shared_attention_elements,
            v4_state::Q_HEADS,
            shared_topk_rows,
            v4_state::Q_HEADS * v4_state::Q_HEAD_DIM,
            v4_state::Q_HEADS * shared_topk_rows,
            v4_state::Q_HEADS * shared_topk_rows,
            v4_state::Q_HEADS,
            v4_state::Q_HEADS,
            active_topk,
            v4_state::Q_HEADS,
        ));
        assert!(
            !sparse_attention_score_reuse_workspace_matches(
                v4_state::Q_HEADS * v4_state::Q_HEAD_DIM,
                shared_attention_elements,
                v4_state::Q_HEADS,
                active_topk - 1,
                v4_state::Q_HEADS * v4_state::Q_HEAD_DIM,
                v4_state::Q_HEADS * shared_topk_rows,
                v4_state::Q_HEADS * shared_topk_rows,
                v4_state::Q_HEADS,
                v4_state::Q_HEADS,
                active_topk,
                v4_state::Q_HEADS,
            ),
            "physical top-k capacity must cover the active geometry"
        );
    }

    let v3_physical_topk = 129;
    assert!(sparse_attention_score_reuse_workspace_matches(
        v4_state::Q_HEADS * v4_state::Q_HEAD_DIM,
        v3_physical_topk * v4_state::Q_HEAD_DIM,
        v4_state::Q_HEADS,
        v3_physical_topk,
        v4_state::Q_HEADS * v4_state::Q_HEAD_DIM,
        v4_state::Q_HEADS * v3_physical_topk,
        v4_state::Q_HEADS * v3_physical_topk,
        v4_state::Q_HEADS,
        v4_state::Q_HEADS,
        128,
        v4_state::Q_HEADS,
    ));
}

#[test]
fn generic_stationary_causal_attention_geometry_matches_serial_topk() {
    for (path, position, raw_width, raw_valid, compressed, selected, capacity) in [
        (GenericStationaryPath::Hca128, 0, 1, 1, 0, 0, 128),
        (GenericStationaryPath::Hca128, 3, 128, 4, 0, 0, 128),
        (GenericStationaryPath::Hca128, 4, 128, 5, 0, 0, 128),
        (GenericStationaryPath::Hca128, 127, 128, 128, 1, 1, 129),
        (GenericStationaryPath::Hca128, 128, 128, 128, 1, 1, 129),
        (GenericStationaryPath::Hca128, 256, 128, 128, 2, 2, 130),
        (GenericStationaryPath::Csa4, 0, 1, 1, 0, 0, 128),
        (GenericStationaryPath::Csa4, 3, 128, 4, 1, 1, 129),
        (GenericStationaryPath::Csa4, 4, 128, 5, 1, 1, 129),
        (GenericStationaryPath::Csa4, 127, 128, 128, 32, 32, 160),
        (GenericStationaryPath::Csa4, 128, 128, 128, 32, 32, 160),
        (GenericStationaryPath::Csa4, 256, 128, 128, 64, 64, 192),
    ] {
        let (raw, observed_raw_width) =
            v4_state::window_topk_cpu(1, position, v4_state::KV_WINDOW).unwrap();
        let raw_indices = raw
            .iter()
            .copied()
            .filter(|&index| index >= 0)
            .collect::<Vec<_>>();
        let expected_raw = (position + 1 - raw_valid..=position)
            .map(|index| (index % v4_state::KV_WINDOW) as i32)
            .collect::<Vec<_>>();
        assert_eq!(
            observed_raw_width, raw_width,
            "{path:?} p{position} raw width"
        );
        assert_eq!(
            raw_indices, expected_raw,
            "{path:?} p{position} raw ring order"
        );
        assert_eq!(compressed, (position + 1) / path.ratio());
        assert_eq!(
            selected,
            match path {
                GenericStationaryPath::Hca128 => compressed,
                GenericStationaryPath::Csa4 => compressed.min(v4_state::INDEX_TOPK),
            }
        );
        assert_eq!(path.composite_capacity_rows(position), capacity);

        let topk = match path {
            GenericStationaryPath::Hca128 => {
                v4_state::build_hca_sparse_topk(1, position, v4_state::KV_WINDOW, path.ratio())
                    .unwrap()
            }
            GenericStationaryPath::Csa4 if compressed == 0 => v4_state::SparseTopk {
                indices: raw.clone(),
                rows: 1,
                per_row: raw_width,
                window_per_row: raw_width,
                compressed_per_row: 0,
            },
            GenericStationaryPath::Csa4 => v4_state::build_csa_sparse_topk(
                &(0..compressed)
                    .map(|index| index as f32)
                    .collect::<Vec<_>>(),
                1,
                compressed,
                &[compressed],
                position,
                v4_state::KV_WINDOW,
                v4_state::INDEX_TOPK,
            )
            .unwrap(),
        };
        assert_eq!(
            topk.per_row,
            raw_width + selected,
            "{path:?} p{position} top-k width"
        );
        assert_eq!(&topk.indices[..raw_width], raw.as_slice());
        assert!(
            topk.indices[raw_width..]
                .iter()
                .all(|&index| index >= v4_state::KV_WINDOW as i32)
        );
    }
}

#[test]
fn sparse_attention_p0_ignores_physical_topk_and_kv_suffix_at_logical_width_one() {
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let one = v4_router::f32_to_bf16_rne(1.0);
    let two = v4_router::f32_to_bf16_rne(2.0);
    let q = DeviceBuffer::from_host(&stream, &vec![0; v4_state::Q_HEADS * v4_state::Q_HEAD_DIM])
        .expect("upload query");
    let kv_a = vec![one; v4_state::KV_WINDOW * v4_state::Q_HEAD_DIM];
    let mut kv_b = kv_a.clone();
    kv_b[v4_state::Q_HEAD_DIM..].fill(two);
    let kv_a = DeviceBuffer::from_host(&stream, &kv_a).expect("upload zero suffix KV");
    let kv_b = DeviceBuffer::from_host(&stream, &kv_b).expect("upload changed suffix KV");
    let sink = DeviceBuffer::from_host(&stream, &vec![0.0_f32; v4_state::Q_HEADS])
        .expect("upload attention sink");
    let zero_suffix = vec![0_i32; v4_state::KV_WINDOW];
    let mut valid_suffix = zero_suffix.clone();
    let mut invalid_suffix = zero_suffix.clone();
    valid_suffix[1..].fill(1);
    invalid_suffix[1..].fill(-1);
    let zero_suffix =
        DeviceBuffer::from_host(&stream, &zero_suffix).expect("upload zero suffix top-k");
    let valid_suffix =
        DeviceBuffer::from_host(&stream, &valid_suffix).expect("upload valid suffix top-k");
    let invalid_suffix =
        DeviceBuffer::from_host(&stream, &invalid_suffix).expect("upload invalid suffix top-k");
    let run = |kv: &DeviceBuffer<u16>, topk: &DeviceBuffer<i32>, topk_per_row| {
        let mut output = DeviceBuffer::<u16>::zeroed(&stream, q.len()).expect("allocate output");
        let mut scratch = SparseAttentionScoreReuseScratch::new(&stream, 1, v4_state::KV_WINDOW)
            .expect("allocate score-reuse scratch");
        step_sparse_attention_score_reuse_device_into(
            &module,
            &stream,
            &q,
            kv,
            &sink,
            topk,
            &mut output,
            &mut scratch,
            topk_per_row,
        )
        .expect("run sparse attention canary");
        output.to_host_vec(&stream).expect("download output")
    };

    let logical_zero = run(&kv_a, &zero_suffix, 1);
    let logical_valid = run(&kv_b, &valid_suffix, 1);
    let logical_invalid = run(&kv_b, &invalid_suffix, 1);
    assert_eq!(
        logical_zero, logical_valid,
        "logical p0 observed a physical suffix"
    );
    assert_eq!(
        logical_zero, logical_invalid,
        "logical p0 observed an invalid suffix"
    );

    let legacy_zero = run(&kv_a, &zero_suffix, v4_state::KV_WINDOW);
    let legacy_invalid = run(&kv_a, &invalid_suffix, v4_state::KV_WINDOW);
    assert_ne!(
        legacy_zero, legacy_invalid,
        "legacy p0 capacity width must expose the bug"
    );
}

#[test]
fn device_attention_h2d_accounting_uses_constructed_rope_lut_bytes() {
    let dispatches = V4_REQUEST_ROPE_LUT_ROWS * v4_state::V4_LAYER_COUNT;
    let hidden_bytes = dispatches * v4_state::HC * v4_state::HIDDEN * std::mem::size_of::<u16>();
    assert_eq!(
        device_attention_expected_h2d_bytes(V4_REQUEST_ROPE_LUT_BYTES, dispatches).unwrap(),
        V4_REQUEST_ROPE_LUT_BYTES + hidden_bytes
    );
    let nine_row_bytes =
        2 * V4_SHORT_DEVICE_DECODE_MAX_ROWS * v4_state::Q_ROPE_DIM * std::mem::size_of::<f32>();
    assert_eq!(
        device_attention_expected_h2d_bytes(nine_row_bytes, dispatches).unwrap(),
        nine_row_bytes + hidden_bytes
    );
}

#[test]
fn flash_b1_prefetch_schedule_loads_each_future_layer_once_in_order() {
    let scheduled = (0..4)
        .map(|layer| flash_b1_prefetch_next_layer(layer, 4).unwrap())
        .flatten()
        .collect::<Vec<_>>();
    assert_eq!(scheduled, vec![1, 2, 3]);
    assert_eq!(flash_b1_prefetch_next_layer(3, 4).unwrap(), None);
    assert!(flash_b1_prefetch_next_layer(4, 4).is_err());
}

#[test]
fn flash_b1_prefetch_worker_propagates_failure_and_rejects_reorder() {
    assert_eq!(flash_b1_prefetch_worker_result(2, 2, Ok(7)).unwrap(), 7);
    assert!(flash_b1_prefetch_worker_result::<()>(2, 2, Err("read failed".into())).is_err());
    assert!(flash_b1_prefetch_worker_result(2, 3, Ok(())).is_err());
}

#[test]
fn stationary_phase_profile_keeps_nested_diagnostics_out_of_top_level_sum() {
    let fixed = FixedLoadTelemetry {
        fixed_read_alloc_ns: 10,
        fixed_decode_ns: 20,
        fixed_h2d_ns: 30,
        fixed_source_bytes: 7,
        fixed_h2d_bytes: 10,
        raw_h2d_ns: 9,
        raw_h2d_bytes: 10,
        cache_status: "miss",
        ..FixedLoadTelemetry::default()
    };
    let stage = LayerStageTelemetry {
        layer_prepare_ns: 70,
        layer_prepare_count: 1,
        attention_ns: 40,
        device_state_setup_ns: 7,
        device_state_setup_count: 1,
        attention_hidden_h2d_count: 1,
        attention_hidden_h2d_bytes: v4_state::HC * v4_state::HIDDEN * 2,
        attention_rope_lut_d2d_count: 2,
        attention_rope_lut_d2d_bytes: 2 * v4_state::Q_ROPE_DIM * 4,
        attention_terminal_d2h_count: 1,
        attention_terminal_d2h_bytes: v4_state::HC * v4_state::HIDDEN * 2,
        commit_ns: 5,
        router_ns: 50,
        router_mhc_ns: 20,
        router_kernel_select_sync_ns: 10,
        router_kernel_select_gpu_ns: 8,
        shared_ns: 20,
        routed_ns: 100,
        routed_read_ns: 10,
        routed_alloc_ns: 9,
        routed_setup_ns: 40,
        routed_h2d_ns: 30,
        routed_kernel_ns: 20,
        routed_source_bytes: 11,
        routed_h2d_bytes: 12,
        ..LayerStageTelemetry::default()
    };
    let (profile, attributed, outer) =
        stationary_layer_phase_profile_json(100, 400, Some(&fixed), &stage, 4, false).unwrap();
    assert_eq!(outer, 300);
    assert_eq!(attributed, 292);
    assert_eq!(profile["unattributed_gap_ns"], 8);
    assert_eq!(profile["schema"], "colibri-v4-stationary-phase-profile-v5");
    assert_eq!(profile["top_level"]["layer_prepare"]["wall_ns"], 70);
    assert_eq!(
        profile["top_level"]["layer_prepare"]["fixed_load"]["service"]["work_sum_ns"],
        60
    );
    assert_eq!(
        profile["top_level"]["layer_prepare"]["fixed_load"]["nested"]["raw_h2d_ns"],
        9
    );
    assert_eq!(
        profile["top_level"]["attention"]["device_state_setup"]["wall_ns"],
        7
    );
    assert_eq!(
        profile["top_level"]["attention"]["transfers"]["request_rope_lut_d2d"]["count"],
        2
    );
    assert_eq!(
        profile["top_level"]["attention"]["temporary"]["steady_device_alloc_count"],
        0
    );
    let (a, b, c, q) = (10, 20, 30, 0);
    let host_hit = FixedLoadTelemetry {
        fixed_h2d_ns: a + b,
        fixed_decode_ns: c,
        fixed_h2d_bytes: 1,
        cache_status: "stationary_raw_host_hit",
        ..FixedLoadTelemetry::default()
    };
    let host_stage = LayerStageTelemetry {
        layer_prepare_ns: a + b + c + q,
        layer_prepare_count: 1,
        ..LayerStageTelemetry::default()
    };
    assert!(
        stationary_layer_phase_profile_json(0, 60, Some(&host_hit), &host_stage, 0, false).is_ok()
    );
    for (main_exposed, exposed, credit, overhead) in [
        (40_u64, 40_u64, 20_u64, 0_u64),
        (60, 60, 0, 0),
        (80, 60, 0, 20),
    ] {
        let accounting = fixed_prepare_dual_accounting(&host_hit, main_exposed).unwrap();
        assert_eq!(accounting["critical"]["exposed_service_bound_ns"], exposed);
        assert_eq!(accounting["critical"]["derived_overlap_credit_ns"], credit);
        assert_eq!(accounting["critical"]["queue_or_overhead_ns"], overhead);
    }
    assert!(profile["closure"]["exact"].as_bool().unwrap());
    assert_eq!(profile["top_level"]["routed"]["wall_ns"], 100);
    assert_eq!(
        profile["top_level"]["routed"]["diagnostics"]["setup_ns"],
        40
    );
    assert!(stationary_layer_phase_profile_json(401, 400, Some(&fixed), &stage, 4, false).is_err());
    let (final_profile, final_attributed) =
        stationary_final_phase_profile_json(400, 500, 10, 80, 40, false).unwrap();
    assert_eq!(final_attributed, 90);
    assert_eq!(final_profile["unattributed_gap_ns"], 10);
    assert_eq!(
        final_profile["top_level"]["cpu_final"]["diagnostics"]["streamed_weight_read_ns"],
        40
    );
    assert_eq!(
        stationary_phase_profile_outer_accounting(300, 100, 450).unwrap(),
        (400, 50),
        "layer outer is deliberately distinct from final outer"
    );
    assert!(stationary_phase_profile_outer_accounting(300, 151, 450).is_err());
}

#[test]
fn generic_decode_phase_profile_closure_uses_only_exclusive_outer_scopes() {
    let (prefill_outer, decode_outer, profiled_outer, request_gap) =
        stationary_one_token_phase_profile_outer_accounting(300, 100, 220, 80, 800).unwrap();
    assert_eq!(
        (prefill_outer, decode_outer, profiled_outer, request_gap),
        (400, 300, 700, 100)
    );
    assert_eq!(prefill_outer + decode_outer + request_gap, 800);
    assert_eq!((5 + 2) * v4_state::V4_LAYER_COUNT, 427);
    assert_eq!(1 + 2, 3);
    assert!(stationary_one_token_phase_profile_outer_accounting(300, 100, 220, 81, 700).is_err());
}

#[test]
fn stationary_parallel_profile_uses_disjoint_commit_and_routed_scopes() {
    let parallel = LayerStageTelemetry {
        attention_ns: 40,
        commit_ns: 5,
        router_ns: 50,
        router_mhc_ns: 20,
        router_kernel_select_sync_ns: 10,
        router_kernel_select_gpu_ns: 8,
        shared_ns: 20,
        routed_ns: 100,
        routed_read_ns: 80,
        routed_alloc_ns: 9,
        routed_setup_ns: 40,
        routed_h2d_ns: 160,
        routed_kernel_ns: 140,
        routed_parallel_batch_wall_ns: Some(90),
        routed_parallel_read_horizon_ns: Some(80),
        routed_source_bytes: 11,
        routed_h2d_bytes: 12,
        ..LayerStageTelemetry::default()
    };
    let (profile, attributed, outer) =
        stationary_layer_phase_profile_json(100, 315, None, &parallel, 4, true).unwrap();
    assert_eq!(outer, 215);
    assert_eq!(attributed, 215);
    assert_eq!(profile["unattributed_gap_ns"], 0);
    assert!(profile["closure"]["exact"].as_bool().unwrap());
    assert_eq!(profile["schema"], "colibri-v4-stationary-phase-profile-v5");
    let lanes = &profile["top_level"]["routed"]["parallel_lanes"];
    assert_eq!(lanes["lane_count"], V4_QD4_LANES);
    assert_eq!(lanes["route_job_count"], v4_router::V4_TOPK);
    assert_eq!(lanes["batch_wall_ns"], 90);
    assert_eq!(lanes["read_completion_horizon_ns"], 80);
    assert_eq!(lanes["h2d_event_work_sum_ns"], 160);
    assert_eq!(lanes["kernel_event_work_sum_ns"], 140);
    assert!(
        profile["top_level"]["routed"]["diagnostics"]
            .get("h2d_ns")
            .is_none()
    );

    let serial_with_parallel_work = LayerStageTelemetry {
        routed_ns: parallel.routed_ns,
        routed_h2d_ns: 101,
        ..LayerStageTelemetry::default()
    };
    assert!(
        stationary_layer_phase_profile_json(100, 400, None, &serial_with_parallel_work, 4, false,)
            .is_err()
    );
    let commit_overlapped_routed = LayerStageTelemetry {
        routed_ns: 105,
        ..parallel
    };
    assert!(
        stationary_layer_phase_profile_json(100, 315, None, &commit_overlapped_routed, 4, true,)
            .is_err()
    );
}

#[test]
fn normalized_config_fingerprint_is_order_independent_and_self_describing() {
    let first = normalized_config_fingerprint(serde_json::json!({"z": true, "a": 1})).unwrap();
    let second = normalized_config_fingerprint(serde_json::json!({"a": 1, "z": true})).unwrap();
    assert_eq!(first["algorithm"], "fnv1a64");
    assert_eq!(first["digest"], second["digest"]);
    assert_eq!(first["canonical_json"], second["canonical_json"]);
    assert_eq!(first["normalized"]["a"], 1);
    assert!(normalized_config_fingerprint(serde_json::json!([])).is_err());
}

#[test]
fn five_token_device_attention_transfer_contract_has_frozen_geometry() {
    let manifests = v4_state::serial_layer_manifests(0).unwrap();
    let dispatches = 5 * manifests.len();
    let csa_boundaries = manifests
        .iter()
        .filter(|manifest| manifest.compression_ratio == v4_state::CompressionRatio::Csa4)
        .count();
    let hidden_row_bytes = v4_state::HC * v4_state::HIDDEN * std::mem::size_of::<u16>();
    let rope_row_bytes = v4_state::Q_ROPE_DIM * std::mem::size_of::<f32>();
    assert_eq!(dispatches, 305);
    assert_eq!(dispatches * hidden_row_bytes, 17_489_920);
    assert_eq!(V4_REQUEST_ROPE_LUT_BYTES, 2_560);
    assert_eq!(csa_boundaries, 30);
    assert_eq!(2 * dispatches + csa_boundaries, 640);
    assert_eq!((2 * dispatches + csa_boundaries) * rope_row_bytes, 163_840);
}

#[test]
fn layer_expert_retention_stops_at_the_laptop_cap() {
    assert!(should_retain_layer_expert(31));
    assert!(!should_retain_layer_expert(32));
}

#[test]
fn pending_result_file_is_exclusive_and_transactional() {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = |case: &str| {
        std::env::temp_dir().join(format!(
            "colibri-result-{case}-{}-{unique}.jsonl",
            std::process::id()
        ))
    };

    let existing = path("existing");
    std::fs::write(&existing, b"keep").unwrap();
    assert!(PendingResultFile::reserve(existing.clone()).is_err());
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep");
    std::fs::remove_file(existing).unwrap();

    let aborted = path("aborted");
    let aborted_temp;
    {
        let mut result = PendingResultFile::reserve(aborted.clone()).unwrap();
        let temp = result.temp_path.clone();
        assert!(temp.exists());
        writeln!(result.file_mut(), "partial").unwrap();
        aborted_temp = temp;
    }
    assert!(!aborted.exists());
    assert!(!aborted_temp.exists());

    let committed = path("committed");
    {
        let mut result = PendingResultFile::reserve(committed.clone()).unwrap();
        let temp = result.temp_path.clone();
        writeln!(result.file_mut(), "complete").unwrap();
        result.commit().unwrap();
        assert!(!temp.exists());
    }
    assert_eq!(std::fs::read_to_string(&committed).unwrap(), "complete\n");
    std::fs::remove_file(committed).unwrap();

    let publish_collision = path("publish-collision");
    let mut result = PendingResultFile::reserve(publish_collision.clone()).unwrap();
    let temp = result.temp_path.clone();
    writeln!(result.file_mut(), "pending").unwrap();
    std::fs::write(&publish_collision, b"keep").unwrap();
    let error = result.commit().unwrap_err().to_string();
    assert!(error.contains("final path exists"));
    drop(result);
    assert_eq!(std::fs::read(&publish_collision).unwrap(), b"keep");
    assert!(!temp.exists());
    std::fs::remove_file(publish_collision).unwrap();
}

#[test]
#[ignore = "requires pinned DeepSeek-V4-Pro snapshot"]
fn official_single_user_chat_hi_encodes_to_pinned_ids() {
    let root = v4_model_dir().expect("pinned model directory");
    let tokenizer = v4_tokenizer::V4Tokenizer::open(&root).expect("pinned V4 tokenizer");
    let prompt = v4_chat::format_single_user("hi", v4_chat::ThinkingMode::Chat);
    assert_eq!(
        tokenizer
            .encode_raw(&prompt)
            .expect("encode official chat prompt"),
        [0, 128_803, 6_366, 128_804, 128_822]
    );
}

#[test]
fn router_telemetry_schema_closes_exclusive_wall_time() {
    let stage = LayerStageTelemetry {
        router_ns: 100,
        router_mhc_ns: 40,
        router_host_prep_ns: 3,
        router_alloc_h2d_sync_ns: 12,
        router_workspace_alloc_ns: 5,
        router_kernel_select_sync_ns: 30,
        router_d2h_sync_ns: 8,
        router_other_ns: 2,
        router_kernel_select_gpu_ns: 17,
        ..LayerStageTelemetry::default()
    };
    assert_eq!(stage.router_accounted_ns(), stage.router_ns);
    assert!(stage.router_kernel_select_gpu_ns <= stage.router_kernel_select_sync_ns);
}

#[test]
fn mhc_telemetry_schema_closes_exclusive_wall_time() {
    let telemetry = MhcTelemetry {
        wall_ns: 100,
        input_alloc_h2d_sync_ns: 12,
        workspace_alloc_sync_ns: 8,
        workspace_init_gpu_ns: 6,
        mixing_linear_sync_ns: 25,
        mixing_linear_gpu_ns: 23,
        sinkhorn_normalize_collapse_sync_ns: 40,
        sinkhorn_normalize_collapse_gpu_ns: 38,
        output_d2h_sync_ns: 10,
        other_ns: 5,
    };
    assert_eq!(telemetry.accounted_wall_ns(), telemetry.wall_ns);
    assert_ne!(telemetry.mixing_linear_gpu_ns, 0);
    assert_ne!(telemetry.sinkhorn_normalize_collapse_gpu_ns, 0);
}

#[test]
fn source_identity_rechecks_manifest_and_sources() {
    let root = std::env::temp_dir().join(format!(
        "colibri-source-identity-{}-{}",
        std::process::id(),
        std::thread::current().name().unwrap_or("test")
    ));
    std::fs::create_dir_all(&root).unwrap();
    let source = root.join("source.rs");
    let binary = root.join("binary");
    std::fs::write(&source, "fn main() {}\n").unwrap();
    std::fs::write(&binary, "binary\n").unwrap();
    let manifest = root.join("manifest");
    std::fs::write(
        &manifest,
        format!("{}  source.rs\n", sha256_file(&source).unwrap()),
    )
    .unwrap();
    let identity = sha256_file(&manifest).unwrap();
    let provenance = validate_source_identity(&identity, &manifest, &binary).unwrap();
    assert_eq!(provenance["source_identity_sha256"], identity);

    std::fs::write(&source, "changed\n").unwrap();
    assert!(validate_source_identity(&identity, &manifest, &binary).is_err());
    assert!(validate_source_identity("missing", &manifest, &binary).is_err());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn e4m3fn_gpu_decode_matches_all_codepoints() {
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let input = (0_u16..=255).map(|bits| bits as u8).collect::<Vec<_>>();
    let expected = input
        .iter()
        .map(|&bits| v4_router::f32_to_bf16_rne(v4_state::E4M3Fn(bits).decode()))
        .collect::<Vec<_>>();
    let input = DeviceBuffer::from_host(&stream, &input).expect("upload E4M3FN codepoints");
    let mut output = DeviceBuffer::<u16>::zeroed(&stream, 256).expect("allocate BF16 output");
    launch_e4m3fn_to_bf16(&module, &stream, &input, &mut output).expect("launch E4M3FN decode");
    assert_eq!(
        output.to_host_vec(&stream).expect("download BF16 output"),
        expected
    );
}

#[test]
fn canonical_compressor_pool_gpu_matches_host_bits_for_csa_main_indexer_and_hca() {
    fn run_case(
        module: &kernels::LoadedModule,
        stream: &CudaStream,
        label: &str,
        ratio: usize,
        width: usize,
    ) -> Result<(Vec<f32>, Vec<u16>), Box<dyn Error>> {
        const TINY_SCORE_GAP: f32 = f32::from_bits(0x3380_0000);
        let overlap = ratio == 4;
        let value_width = width * (1 + usize::from(overlap));
        let slots = ratio * (1 + usize::from(overlap));
        let mut fixture_kv = vec![0.0_f32; slots * value_width];
        let mut fixture_score = vec![f32::NEG_INFINITY; slots * value_width];
        let mut host = v4_state::V4CompressorState::new_decode(ratio, width)?;
        let mut expected = None;
        for position in 0..ratio {
            let mut kv = vec![0.0_f32; value_width];
            let mut score = vec![0.0_f32; value_width];
            for element in 0..value_width {
                let dimension = element % width;
                kv[element] = ((position * 17 + element * 7) % 97) as f32 * 0.015_625 - 0.75;
                score[element] = if element / width == usize::from(overlap) && dimension == 0 {
                    match position {
                        0 => 0.0,
                        1 => -TINY_SCORE_GAP,
                        2 => -1.0,
                        _ => f32::from_bits(0xc015_93f8),
                    }
                } else {
                    ((position * 11 + element * 3) % 61) as f32 * 0.031_25 - 0.5
                };
            }
            let slot = if overlap {
                ratio + position % ratio
            } else {
                position % ratio
            };
            let start = slot * value_width;
            fixture_kv[start..start + value_width].copy_from_slice(&kv);
            fixture_score[start..start + value_width].copy_from_slice(&score);
            let (next, pooled) = host.prepare_decode_row_and_pool(
                &v4_state::CompressorPrepared {
                    kv_f32: kv,
                    score_f32: score.clone(),
                    score_plus_ape_f32: score,
                },
                position,
            )?;
            host = next;
            if position + 1 == ratio {
                expected = pooled;
            }
        }
        if overlap
            && !fixture_score[..ratio * value_width]
                .iter()
                .all(|value| *value == f32::NEG_INFINITY)
        {
            return Err(format!("{label} fixture lost its unwritten -inf slots").into());
        }
        let expected = expected.ok_or_else(|| format!("{label} boundary did not pool"))?;
        let kv = DeviceBuffer::from_host(stream, &fixture_kv)?;
        let score = DeviceBuffer::from_host(stream, &fixture_score)?;
        let mut actual = DeviceBuffer::<f32>::zeroed(stream, width)?;
        if overlap {
            step_compressor_pool_ratio4_device_into(
                module,
                stream,
                &kv,
                &score,
                &mut actual,
                width,
            )?;
        } else {
            step_compressor_pool_ratio128_device_into(module, stream, &kv, &score, &mut actual)?;
        }
        let actual = actual.to_host_vec(stream)?;
        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "{label} canonical FP32 pool bits"
        );
        let expected_bf16 = expected
            .iter()
            .copied()
            .map(v4_router::f32_to_bf16_rne)
            .collect::<Vec<_>>();
        let actual = DeviceBuffer::from_host(stream, &actual)?;
        let mut actual_bf16 = DeviceBuffer::<u16>::zeroed(stream, width)?;
        run_f32_to_bf16_device_into(module, stream, &actual, &mut actual_bf16)?;
        assert_eq!(
            actual_bf16.to_host_vec(stream)?,
            expected_bf16,
            "{label} prepared BF16 row bits"
        );
        Ok((expected, expected_bf16))
    }

    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let mut all_f32 = Vec::new();
    let mut all_bf16 = Vec::new();
    for (label, ratio, width) in [
        ("CSA main", 4, v4_state::Q_HEAD_DIM),
        ("CSA indexer", 4, 128),
        ("HCA", 128, v4_state::Q_HEAD_DIM),
    ] {
        let (f32, bf16) =
            run_case(&module, &stream, label, ratio, width).expect("canonical pool case");
        all_f32.extend(f32);
        all_bf16.extend(bf16);
    }
    assert_eq!(fnv1a_f32(&all_f32), 0x36e1_2dd9_0d23_eeb7);
    assert_eq!(fnv1a_u16(&all_bf16), 0x9e01_5e04_a47c_4838);
}

#[test]
fn generic_strict_compressor_projection_tail_matches_pinned_cublas_at_csa_p3_and_hca_p127() {
    fn run_case(
        module: &kernels::LoadedModule,
        stream: &CudaStream,
        ratio: usize,
        width: usize,
        boundary: usize,
    ) -> Result<(), Box<dyn Error>> {
        let weights = width
            .checked_mul(v4_state::HIDDEN)
            .ok_or("synthetic Compressor weight size overflow")?;
        let synthetic_bf16 = |seed: usize, exponent_base: u16| {
            let hash = (seed as u32)
                .wrapping_mul(0x9e37_79b9)
                .rotate_left(13)
                .wrapping_mul(0x85eb_ca6b);
            let sign = ((hash >> 31) as u16) << 15;
            let exponent = exponent_base + ((hash >> 17) as u16 & 0x0f);
            sign | (exponent << 7) | (hash as u16 & 0x007f)
        };
        let input_for = |position: usize| {
            (0..v4_state::HIDDEN)
                .map(|index| synthetic_bf16(index + position * 7_199, 118))
                .collect::<Vec<_>>()
        };
        let wkv_host = (0..weights)
            .map(|index| synthetic_bf16(index + 0x1_0000, 114))
            .collect::<Vec<_>>();
        let wgate_host = (0..weights)
            .map(|index| synthetic_bf16(index + 0x2_0000, 114))
            .collect::<Vec<_>>();
        let ape_host = (0..ratio * width)
            .map(|index| ((index * 17 % 113) as f32 - 56.0) * 0.002_929_687_5)
            .collect::<Vec<_>>();
        let wkv = DeviceBuffer::from_host(stream, &wkv_host)?;
        let wgate = DeviceBuffer::from_host(stream, &wgate_host)?;
        let ape = DeviceBuffer::from_host(stream, &ape_host)?;
        let mut input = DeviceBuffer::<u16>::zeroed(stream, v4_state::HIDDEN)?;
        let mut kv = DeviceBuffer::<f32>::zeroed(stream, width)?;
        let mut score = DeviceBuffer::<f32>::zeroed(stream, width)?;
        let mut score_plus_ape = DeviceBuffer::<f32>::zeroed(stream, width)?;
        let cublas = cublas_exact::CublasExact::load()?;
        let workspace = DeviceBuffer::<u8>::zeroed(stream, cublas_exact::WORKSPACE_BYTES)?;
        let mut input_f32 = DeviceBuffer::<f32>::zeroed(stream, v4_state::HIDDEN)?;
        let mut wkv_f32 = DeviceBuffer::<f32>::zeroed(stream, weights)?;
        let mut wgate_f32 = DeviceBuffer::<f32>::zeroed(stream, weights)?;
        let tail_kv =
            DeviceBuffer::<f32>::zeroed(stream, ratio * (1 + usize::from(ratio == 4)) * width)?;
        let tail_score = DeviceBuffer::from_host(
            stream,
            &vec![f32::NEG_INFINITY; ratio * (1 + usize::from(ratio == 4)) * width],
        )?;
        let mut pool = DeviceBuffer::<f32>::zeroed(stream, v4_state::Q_HEAD_DIM)?;
        let mut pool_bf16 = DeviceBuffer::<u16>::zeroed(stream, v4_state::Q_HEAD_DIM)?;
        let mut host = v4_state::V4CompressorState::new_decode(ratio, v4_state::Q_HEAD_DIM)?;
        let mut host_oracle = StrictCompressorArena::new(stream, v4_state::HIDDEN, width, ratio)?;

        for position in 0..=boundary {
            let host_input = input_for(position);
            input.copy_from_host(stream, &host_input)?;
            let expected = host_oracle.run_from_device(
                &cublas,
                stream,
                &host_input,
                &wkv,
                &wgate,
                &ape,
                width,
                ratio,
                position,
            )?;
            step_exact_compressor_buffers_device_into(
                module,
                stream,
                &input,
                &wkv,
                &wgate,
                &ape,
                &mut kv,
                &mut score,
                &mut score_plus_ape,
                &cublas,
                &workspace,
                &mut input_f32,
                &mut wkv_f32,
                &mut wgate_f32,
                ratio,
                position,
                position == 0,
            )?;
            if position == 0 {
                let mut custom_kv = DeviceBuffer::<f32>::zeroed(stream, width)?;
                let mut custom_score = DeviceBuffer::<f32>::zeroed(stream, width)?;
                let mut custom_score_plus_ape = DeviceBuffer::<f32>::zeroed(stream, width)?;
                step_compressor_device_into(
                    module,
                    stream,
                    &input,
                    &wkv,
                    &wgate,
                    &ape,
                    &mut custom_kv,
                    &mut custom_score,
                    &mut custom_score_plus_ape,
                    width,
                    ratio,
                    position,
                )?;
                if first_f32_bits_mismatch(&custom_kv.to_host_vec(stream)?, &expected.kv_f32)
                    .is_none()
                    && first_f32_bits_mismatch(
                        &custom_score_plus_ape.to_host_vec(stream)?,
                        &expected.score_plus_ape_f32,
                    )
                    .is_none()
                {
                    return Err(
                        "synthetic Compressor fixture no longer distinguishes custom and pinned cuBLAS reductions".into(),
                    );
                }
            }
            let (next, expected_pool) = host.prepare_decode_row_and_pool(&expected, position)?;
            host = next;
            let slot = if ratio == 4 {
                4 + position % 4
            } else {
                position % ratio
            };
            // This is the generic persistent-tail update: projection row
            // followed by the shared physical slot mapping.
            unsafe {
                copy_device_row(stream, &tail_kv, slot, &kv)?;
                copy_device_row(stream, &tail_score, slot, &score_plus_ape)?;
            }
            if let Some(expected_pool) = expected_pool {
                if ratio == 4 {
                    step_compressor_pool_ratio4_device_into(
                        module,
                        stream,
                        &tail_kv,
                        &tail_score,
                        &mut pool,
                        v4_state::Q_HEAD_DIM,
                    )?;
                    // Match the generic CSA post-boundary overlap copy
                    // after the pool has consumed slots 0..3 and 4..7.
                    unsafe {
                        copy_device_range(stream, &tail_kv, 0, &tail_kv, 4 * width, 4 * width)?;
                        copy_device_range(
                            stream,
                            &tail_score,
                            0,
                            &tail_score,
                            4 * width,
                            4 * width,
                        )?;
                    }
                } else {
                    step_compressor_pool_ratio128_device_into(
                        module,
                        stream,
                        &tail_kv,
                        &tail_score,
                        &mut pool,
                    )?;
                }
                let actual_pool = pool.to_host_vec(stream)?;
                let (mismatches, max_abs, max_rel, max_ulp) =
                    final_head_comparison(&actual_pool, &expected_pool);
                if mismatches != 0 {
                    return Err(format!(
                        "strict generic ratio-{ratio} boundary p{position} pool drift: max_abs={max_abs:e} max_rel={max_rel:e} max_ulp={max_ulp}"
                    )
                    .into());
                }
                run_f32_to_bf16_device_into(module, stream, &pool, &mut pool_bf16)?;
                let expected_bf16 = expected_pool
                    .iter()
                    .copied()
                    .map(v4_router::f32_to_bf16_rne)
                    .collect::<Vec<_>>();
                if pool_bf16.to_host_vec(stream)? != expected_bf16 {
                    return Err(format!(
                        "strict generic ratio-{ratio} boundary p{position} BF16 compressed state drifted"
                    )
                    .into());
                }
            }
        }
        if first_f32_bits_mismatch(&host.kv(), &tail_kv.to_host_vec(stream)?).is_some()
            || first_f32_bits_mismatch(&host.score(), &tail_score.to_host_vec(stream)?).is_some()
        {
            return Err(format!(
                "strict generic ratio-{ratio} persistent Compressor tail differs from the pinned cuBLAS host oracle"
            )
            .into());
        }
        Ok(())
    }

    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let generic_exact =
        GenericExactCompressorScratch::new(&stream).expect("allocate shared strict scratch");
    assert_eq!(
        generic_exact.hca_wkv.len(),
        v4_state::Q_HEAD_DIM * v4_state::HIDDEN
    );
    assert_eq!(generic_exact.csa_wkv.len(), 1_024 * v4_state::HIDDEN);
    assert_eq!(generic_exact.csa_indexer_wkv.len(), 256 * v4_state::HIDDEN);
    run_case(&module, &stream, 4, 1_024, 3).expect("CSA p3 strict generic Compressor");
    run_case(&module, &stream, 128, v4_state::Q_HEAD_DIM, 127)
        .expect("HCA p127 strict generic Compressor");
}

#[test]
fn generic_strict_compressor_owner_refreshes_across_hca_csa_and_indexer_layers() {
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let mut strict =
        GenericExactCompressorScratch::new(&stream).expect("allocate generic strict scratch");
    let bits = |seed: usize| {
        let hash = (seed as u32)
            .wrapping_mul(0x9e37_79b9)
            .rotate_left(13)
            .wrapping_mul(0x85eb_ca6b);
        (((hash >> 31) as u16) << 15)
            | ((114 + ((hash >> 17) as u16 & 0x0f)) << 7)
            | (hash as u16 & 0x007f)
    };
    let input_for = |position: usize| {
        (0..v4_state::HIDDEN)
            .map(|index| bits(index + position * 7_199 + 0x30000))
            .collect::<Vec<_>>()
    };
    let make_weights = |width: usize, ratio: usize, seed: usize| {
        let elements = width * v4_state::HIDDEN;
        let wkv = (0..elements)
            .map(|index| bits(index + seed))
            .collect::<Vec<_>>();
        let wgate = (0..elements)
            .map(|index| bits(index + seed + 0x10000))
            .collect::<Vec<_>>();
        let ape = (0..ratio * width)
            .map(|index| ((index * 17 + seed) % 113) as f32 * 0.003_906_25 - 0.21875)
            .collect::<Vec<_>>();
        (wkv, wgate, ape)
    };
    let (a_wkv_host, a_wgate_host, a_ape_host) = make_weights(v4_state::Q_HEAD_DIM, 128, 0x40000);
    let (b_wkv_host, b_wgate_host, b_ape_host) = make_weights(1_024, 4, 0x50000);
    let (i_wkv_host, i_wgate_host, i_ape_host) = make_weights(256, 4, 0x60000);
    let a_wkv = DeviceBuffer::from_host(&stream, &a_wkv_host).expect("upload HCA wkv");
    let a_wgate = DeviceBuffer::from_host(&stream, &a_wgate_host).expect("upload HCA gate");
    let a_ape = DeviceBuffer::from_host(&stream, &a_ape_host).expect("upload HCA APE");
    let b_wkv = DeviceBuffer::from_host(&stream, &b_wkv_host).expect("upload CSA wkv");
    let b_wgate = DeviceBuffer::from_host(&stream, &b_wgate_host).expect("upload CSA gate");
    let b_ape = DeviceBuffer::from_host(&stream, &b_ape_host).expect("upload CSA APE");
    let i_wkv = DeviceBuffer::from_host(&stream, &i_wkv_host).expect("upload indexer wkv");
    let i_wgate = DeviceBuffer::from_host(&stream, &i_wgate_host).expect("upload indexer gate");
    let i_ape = DeviceBuffer::from_host(&stream, &i_ape_host).expect("upload indexer APE");
    let mut input = DeviceBuffer::<u16>::zeroed(&stream, v4_state::HIDDEN).expect("input");
    let mut hca_kv = DeviceBuffer::<f32>::zeroed(&stream, v4_state::Q_HEAD_DIM).expect("HCA KV");
    let mut hca_score =
        DeviceBuffer::<f32>::zeroed(&stream, v4_state::Q_HEAD_DIM).expect("HCA score");
    let mut hca_ape =
        DeviceBuffer::<f32>::zeroed(&stream, v4_state::Q_HEAD_DIM).expect("HCA score APE");
    let mut csa_kv = DeviceBuffer::<f32>::zeroed(&stream, 1_024).expect("CSA KV");
    let mut csa_score = DeviceBuffer::<f32>::zeroed(&stream, 1_024).expect("CSA score");
    let mut csa_ape = DeviceBuffer::<f32>::zeroed(&stream, 1_024).expect("CSA score APE");
    let mut index_kv = DeviceBuffer::<f32>::zeroed(&stream, 256).expect("indexer KV");
    let mut index_score = DeviceBuffer::<f32>::zeroed(&stream, 256).expect("indexer score");
    let mut index_ape = DeviceBuffer::<f32>::zeroed(&stream, 256).expect("indexer score APE");

    macro_rules! run_main {
        ($path:expr, $layer:expr, $position:expr, $width:expr, $ratio:expr, $wkv_host:expr, $wgate_host:expr, $ape_host:expr, $wkv:expr, $wgate:expr, $ape:expr, $kv:expr, $score:expr, $score_ape:expr, $converted_wkv:ident, $converted_wgate:ident) => {{
            let host_input = input_for($position);
            let expected = run_compressor_official_cublas_host(
                &strict.cublas,
                &stream,
                &host_input,
                $wkv_host,
                $wgate_host,
                $ape_host,
                $width,
                $ratio,
                $position,
            )
            .expect("fresh pinned cuBLAS reference");
            input
                .copy_from_host(&stream, &host_input)
                .expect("upload input");
            let refresh = strict.begin_main_refresh($path, $layer);
            step_exact_compressor_buffers_device_into(
                &module,
                &stream,
                &input,
                $wkv,
                $wgate,
                $ape,
                $kv,
                $score,
                $score_ape,
                &strict.cublas,
                &strict.workspace,
                &mut strict.input,
                &mut strict.$converted_wkv,
                &mut strict.$converted_wgate,
                $ratio,
                $position,
                refresh,
            )
            .expect("generic strict projection");
            strict.finish_main_refresh($path, $layer, refresh);
            assert!(
                first_f32_bits_mismatch(
                    &$kv.to_host_vec(&stream).expect("download KV"),
                    &expected.kv_f32
                )
                .is_none()
            );
            assert!(
                first_f32_bits_mismatch(
                    &$score_ape.to_host_vec(&stream).expect("download score APE"),
                    &expected.score_plus_ape_f32
                )
                .is_none()
            );
            refresh
        }};
    }

    assert!(run_main!(
        GenericStationaryPath::Hca128,
        10,
        0,
        v4_state::Q_HEAD_DIM,
        128,
        &a_wkv_host,
        &a_wgate_host,
        &a_ape_host,
        &a_wkv,
        &a_wgate,
        &a_ape,
        &mut hca_kv,
        &mut hca_score,
        &mut hca_ape,
        hca_wkv,
        hca_wgate
    ));
    assert!(!run_main!(
        GenericStationaryPath::Hca128,
        10,
        1,
        v4_state::Q_HEAD_DIM,
        128,
        &a_wkv_host,
        &a_wgate_host,
        &a_ape_host,
        &a_wkv,
        &a_wgate,
        &a_ape,
        &mut hca_kv,
        &mut hca_score,
        &mut hca_ape,
        hca_wkv,
        hca_wgate
    ));
    assert!(run_main!(
        GenericStationaryPath::Csa4,
        11,
        2,
        1_024,
        4,
        &b_wkv_host,
        &b_wgate_host,
        &b_ape_host,
        &b_wkv,
        &b_wgate,
        &b_ape,
        &mut csa_kv,
        &mut csa_score,
        &mut csa_ape,
        csa_wkv,
        csa_wgate
    ));
    assert!(!run_main!(
        GenericStationaryPath::Csa4,
        11,
        3,
        1_024,
        4,
        &b_wkv_host,
        &b_wgate_host,
        &b_ape_host,
        &b_wkv,
        &b_wgate,
        &b_ape,
        &mut csa_kv,
        &mut csa_score,
        &mut csa_ape,
        csa_wkv,
        csa_wgate
    ));

    for position in [2, 3] {
        let host_input = input_for(position);
        let expected = run_compressor_official_cublas_host(
            &strict.cublas,
            &stream,
            &host_input,
            &i_wkv_host,
            &i_wgate_host,
            &i_ape_host,
            256,
            4,
            position,
        )
        .expect("fresh pinned indexer reference");
        input
            .copy_from_host(&stream, &host_input)
            .expect("upload indexer input");
        let refresh = strict.begin_indexer_refresh(11);
        step_exact_compressor_buffers_device_into(
            &module,
            &stream,
            &input,
            &i_wkv,
            &i_wgate,
            &i_ape,
            &mut index_kv,
            &mut index_score,
            &mut index_ape,
            &strict.cublas,
            &strict.workspace,
            &mut strict.input,
            &mut strict.csa_indexer_wkv,
            &mut strict.csa_indexer_wgate,
            4,
            position,
            refresh,
        )
        .expect("generic strict indexer projection");
        strict.finish_indexer_refresh(11, refresh);
        assert_eq!(refresh, position == 2);
        assert!(
            first_f32_bits_mismatch(
                &index_kv.to_host_vec(&stream).expect("download indexer KV"),
                &expected.kv_f32
            )
            .is_none()
        );
    }

    let refresh_a_p5 = run_main!(
        GenericStationaryPath::Hca128,
        10,
        5,
        v4_state::Q_HEAD_DIM,
        128,
        &a_wkv_host,
        &a_wgate_host,
        &a_ape_host,
        &a_wkv,
        &a_wgate,
        &a_ape,
        &mut hca_kv,
        &mut hca_score,
        &mut hca_ape,
        hca_wkv,
        hca_wgate
    );
    assert!(refresh_a_p5, "A p5 must refresh after B's layer transition");
    assert_ne!(
        5, 0,
        "the old start_pos gate would have skipped this required refresh"
    );
    assert_eq!(strict.main_weight_conversions, 3);
    assert_eq!(strict.indexer_weight_conversions, 1);
    assert_eq!(strict.hca_owner, Some(10));
    assert_eq!(strict.csa_owner, None);
    assert_eq!(strict.csa_indexer_owner, None);
}

#[test]
fn streamed_bf16_head_warp_matches_small_cpu_slice() {
    const INPUTS: usize = 64;
    const OUTPUTS: usize = 17;
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let input = (0..INPUTS)
        .map(|index| v4_router::f32_to_bf16_rne(((index % 13) as f32 - 6.0) * 0.03125))
        .collect::<Vec<_>>();
    let weight = (0..OUTPUTS * INPUTS)
        .map(|index| v4_router::f32_to_bf16_rne(((index % 29) as f32 - 14.0) * 0.015625))
        .collect::<Vec<_>>();
    let expected = weight
        .chunks_exact(INPUTS)
        .map(|row| {
            input
                .iter()
                .zip(row)
                .fold(0.0_f32, |sum, (&input, &weight)| {
                    sum + v4_router::bf16_to_f32(input) * v4_router::bf16_to_f32(weight)
                })
        })
        .collect::<Vec<_>>();
    let expected_sumabs = weight
        .chunks_exact(INPUTS)
        .map(|row| {
            input
                .iter()
                .zip(row)
                .map(|(&input, &weight)| {
                    v4_router::bf16_to_f32(input).abs() * v4_router::bf16_to_f32(weight).abs()
                })
                .sum()
        })
        .collect::<Vec<f32>>();
    let input = DeviceBuffer::from_host(&stream, &input).unwrap();
    let weight = DeviceBuffer::from_host(&stream, &weight).unwrap();
    let mut output = DeviceBuffer::<f32>::zeroed(&stream, OUTPUTS).unwrap();
    let mut sumabs = DeviceBuffer::<f32>::zeroed(&stream, OUTPUTS).unwrap();
    let mut status = DeviceBuffer::<u32>::zeroed(&stream, OUTPUTS).unwrap();
    // SAFETY: one complete warp owns each fully initialized output row.
    unsafe {
        module
            .matvec_bf16_streamed(
                &stream,
                LaunchConfig::for_num_elems((OUTPUTS * 32) as u32),
                &input,
                &weight,
                &mut output,
                &mut sumabs,
                &mut status,
                INPUTS as u32,
                OUTPUTS as u32,
            )
            .unwrap();
    }
    let actual = output.to_host_vec(&stream).unwrap();
    let actual_sumabs = sumabs.to_host_vec(&stream).unwrap();
    let actual_status = status.to_host_vec(&stream).unwrap();
    assert_close("streamed BF16 head slice", &actual, &expected);
    assert_close(
        "streamed BF16 head sumabs",
        &actual_sumabs,
        &expected_sumabs,
    );
    assert_eq!(actual_status, vec![0; OUTPUTS]);
    let argmax = |values: &[f32]| {
        (0..values.len())
            .max_by(|&left, &right| values[left].total_cmp(&values[right]))
            .unwrap()
    };
    assert_eq!(argmax(&actual), argmax(&expected));
}

#[test]
fn compressor_gpu_matches_cpu_for_hca_csa_and_indexer_geometries() {
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let input_host = [
        v4_router::f32_to_bf16_rne(1.0),
        v4_router::f32_to_bf16_rne(2.0),
        v4_router::f32_to_bf16_rne(3.0),
        v4_router::f32_to_bf16_rne(4.0),
    ];

    for (outputs, ratio, start_pos) in [
        (512_usize, 128_usize, 127_usize),
        (1_024, 4, 3),
        (256, 4, 3),
    ] {
        let mut ape_host = vec![0.0_f32; ratio * outputs];
        for phase in 0..ratio {
            ape_host[phase * outputs..(phase + 1) * outputs].fill(phase as f32);
        }
        let weights = v4_state::CompressorWeights {
            wkv_bf16: [
                v4_router::f32_to_bf16_rne(1.0),
                v4_router::f32_to_bf16_rne(2.0),
            ]
            .repeat(outputs),
            wgate_bf16: [
                v4_router::f32_to_bf16_rne(2.0),
                v4_router::f32_to_bf16_rne(-1.0),
            ]
            .repeat(outputs),
            ape_f32: ape_host,
            range_bytes: 0,
        };
        let expected = v4_state::prepare_compressor_cpu_with_geometry(
            &input_host,
            &weights,
            2,
            outputs,
            ratio,
            start_pos,
        )
        .expect("prepare generic compressor CPU oracle");
        let input = DeviceBuffer::from_host(&stream, &input_host).expect("upload input");
        let wkv = DeviceBuffer::from_host(&stream, &weights.wkv_bf16).expect("upload wkv weights");
        let wgate =
            DeviceBuffer::from_host(&stream, &weights.wgate_bf16).expect("upload gate weights");
        let ape = DeviceBuffer::from_host(&stream, &weights.ape_f32).expect("upload APE");
        let mut kv =
            DeviceBuffer::<f32>::zeroed(&stream, 2 * outputs).expect("allocate compressor KV");
        let mut score =
            DeviceBuffer::<f32>::zeroed(&stream, 2 * outputs).expect("allocate compressor score");
        let mut score_plus_ape = DeviceBuffer::<f32>::zeroed(&stream, 2 * outputs)
            .expect("allocate compressor score+APE");
        unsafe {
            module
                .compressor_v4_bf16_f32(
                    &stream,
                    LaunchConfig::for_num_elems(u32::try_from(2 * outputs).unwrap()),
                    &input,
                    &wkv,
                    &wgate,
                    &ape,
                    &mut kv,
                    &mut score,
                    &mut score_plus_ape,
                    start_pos as u32,
                    2,
                    outputs as u32,
                    ratio as u32,
                )
                .expect("launch generic compressor");
        }
        assert_eq!(
            kv.to_host_vec(&stream).unwrap(),
            expected.kv_f32,
            "KV projection outputs={outputs} ratio={ratio}"
        );
        assert_eq!(
            score.to_host_vec(&stream).unwrap(),
            expected.score_f32,
            "score projection outputs={outputs} ratio={ratio}"
        );
        assert_eq!(
            score_plus_ape.to_host_vec(&stream).unwrap(),
            expected.score_plus_ape_f32,
            "score+APE outputs={outputs} ratio={ratio}"
        );
    }
}

#[test]
fn sparse_attention_consumes_concatenated_local_and_compressed_indices() {
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let q_host = vec![v4_router::f32_to_bf16_rne(0.0); 128 * 512];
    let mut kv_host = vec![v4_router::f32_to_bf16_rne(0.0); 2 * 512];
    kv_host[512..].fill(v4_router::f32_to_bf16_rne(2.0));
    let q = DeviceBuffer::from_host(&stream, &q_host).unwrap();
    let kv = DeviceBuffer::from_host(&stream, &kv_host).unwrap();
    let sink = DeviceBuffer::from_host(&stream, &vec![-100.0_f32; 128]).unwrap();
    let topk = DeviceBuffer::from_host(&stream, &[0_i32, 1_i32]).unwrap();
    let mut output = DeviceBuffer::<u16>::zeroed(&stream, q_host.len()).unwrap();
    unsafe {
        module
            .sparse_attn_v4_bf16(
                &stream,
                LaunchConfig::for_num_elems(u32::try_from(output.len()).unwrap()),
                &q,
                &kv,
                &sink,
                &topk,
                &mut output,
                2,
                u32::try_from(v4_state::Q_HEADS).unwrap(),
                u32::try_from(v4_state::Q_HEAD_DIM).unwrap(),
            )
            .expect("launch sparse attention with compressed KV");
    }
    assert_eq!(
        output.to_host_vec(&stream).unwrap(),
        vec![v4_router::f32_to_bf16_rne(1.0); q_host.len()]
    );
}

#[test]
fn sparse_attention_score_reuse_is_bit_exact_at_l3_l4_boundaries_and_faster_locally() {
    const HEADS: usize = v4_state::Q_HEADS;
    const DIM: usize = v4_state::Q_HEAD_DIM;

    fn assert_f32_bits(label: &str, actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len(), "{label}: length");
        if let Some((index, (actual, expected))) = actual
            .iter()
            .zip(expected)
            .enumerate()
            .find(|(_, (actual, expected))| actual.to_bits() != expected.to_bits())
        {
            panic!(
                "{label}: f32 bit mismatch at {index}: {:08x} != {:08x}",
                actual.to_bits(),
                expected.to_bits()
            );
        }
    }

    let pos0 = v4_state::SparseTopk {
        indices: vec![0],
        rows: 1,
        per_row: 1,
        window_per_row: 1,
        compressed_per_row: 0,
    };
    let pos1_indices = v4_state::window_topk_cpu(1, 1, v4_state::KV_WINDOW)
        .unwrap()
        .0;
    assert_eq!(&pos1_indices[..2], &[0, 1]);
    let pos1 = v4_state::SparseTopk {
        indices: pos1_indices,
        rows: 1,
        per_row: v4_state::KV_WINDOW,
        window_per_row: v4_state::KV_WINDOW,
        compressed_per_row: 0,
    };
    let csa_scores = vec![1.0_f32];
    let l4_3 = v4_state::build_csa_sparse_topk(
        &csa_scores,
        1,
        1,
        &[1],
        3,
        v4_state::KV_WINDOW,
        v4_state::INDEX_TOPK,
    )
    .unwrap();
    let l4_4 = v4_state::build_csa_sparse_topk(
        &csa_scores,
        1,
        1,
        &[1],
        4,
        v4_state::KV_WINDOW,
        v4_state::INDEX_TOPK,
    )
    .unwrap();
    let l3_127 = v4_state::build_hca_sparse_topk(1, 127, v4_state::KV_WINDOW, 128).unwrap();
    let l3_128 = v4_state::build_hca_sparse_topk(1, 128, v4_state::KV_WINDOW, 128).unwrap();
    for topk in [&l4_3, &l4_4, &l3_127, &l3_128] {
        assert_eq!(topk.per_row, v4_state::KV_WINDOW + 1);
        assert_eq!(topk.indices[v4_state::KV_WINDOW], 128);
    }

    let q_host = (0..HEADS * DIM)
        .map(|index| v4_router::f32_to_bf16_rne(((index % 29) as f32 - 14.0) * 0.007_812_5))
        .collect::<Vec<_>>();
    let kv_host = (0..(v4_state::KV_WINDOW + 1) * DIM)
        .map(|index| v4_router::f32_to_bf16_rne(((index % 31) as f32 - 15.0) * 0.003_906_25))
        .collect::<Vec<_>>();
    let sink_host = (0..HEADS)
        .map(|head| -1.0_f32 - (head % 7) as f32 * 0.03125)
        .collect::<Vec<_>>();
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let q = DeviceBuffer::from_host(&stream, &q_host).expect("upload q");
    let kv = DeviceBuffer::from_host(&stream, &kv_host).expect("upload kv");
    let sink = DeviceBuffer::from_host(&stream, &sink_host).expect("upload sink");

    for (name, topk) in [
        ("pos0", &pos0),
        ("pos1", &pos1),
        ("l4_3_to_4_before", &l4_3),
        ("l4_3_to_4_after", &l4_4),
        ("l3_127_to_128_before", &l3_127),
        ("l3_127_to_128_after", &l3_128),
    ] {
        let topk_device = DeviceBuffer::from_host(&stream, &topk.indices).expect("upload topk");
        let mut reference = DeviceBuffer::<u16>::zeroed(&stream, q_host.len()).unwrap();
        let mut candidate = DeviceBuffer::<u16>::zeroed(&stream, q_host.len()).unwrap();
        let mut reference_state =
            SparseAttentionScoreReuseScratch::new(&stream, 1, topk.per_row).unwrap();
        let mut candidate_state =
            SparseAttentionScoreReuseScratch::new(&stream, 1, topk.per_row).unwrap();
        step_sparse_attention_device_into(
            &module,
            &stream,
            &q,
            &kv,
            &sink,
            &topk_device,
            &mut reference,
            topk.per_row,
        )
        .unwrap();
        run_sparse_attention_reference_state_device_into(
            &module,
            &stream,
            &q,
            &kv,
            &sink,
            &topk_device,
            &mut reference_state,
            topk.per_row,
        )
        .unwrap();
        step_sparse_attention_score_reuse_device_into(
            &module,
            &stream,
            &q,
            &kv,
            &sink,
            &topk_device,
            &mut candidate,
            &mut candidate_state,
            topk.per_row,
        )
        .unwrap();
        let reference_bits = reference.to_host_vec(&stream).unwrap();
        assert_eq!(
            candidate.to_host_vec(&stream).unwrap(),
            reference_bits,
            "{name}: score-reuse BF16 bits against scalar reference"
        );
        assert_f32_bits(
            &format!("{name}: scores"),
            &candidate_state.scores.to_host_vec(&stream).unwrap(),
            &reference_state.scores.to_host_vec(&stream).unwrap(),
        );
        assert_f32_bits(
            &format!("{name}: probabilities"),
            &candidate_state.probabilities.to_host_vec(&stream).unwrap(),
            &reference_state.probabilities.to_host_vec(&stream).unwrap(),
        );
        assert_f32_bits(
            &format!("{name}: denominators"),
            &candidate_state.denominators.to_host_vec(&stream).unwrap(),
            &reference_state.denominators.to_host_vec(&stream).unwrap(),
        );
        assert_eq!(
            candidate_state.valid_counts.to_host_vec(&stream).unwrap(),
            reference_state.valid_counts.to_host_vec(&stream).unwrap(),
            "{name}: valid counts"
        );
    }

    let topk = DeviceBuffer::from_host(&stream, &l3_128.indices).unwrap();
    let mut reference = DeviceBuffer::<u16>::zeroed(&stream, q_host.len()).unwrap();
    let mut candidate = DeviceBuffer::<u16>::zeroed(&stream, q_host.len()).unwrap();
    let mut scratch = SparseAttentionScoreReuseScratch::new(&stream, 1, l3_128.per_row).unwrap();
    let start = context
        .new_event(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))
        .unwrap();
    let end = context
        .new_event(Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT))
        .unwrap();
    for _ in 0..2 {
        step_sparse_attention_device_into(
            &module,
            &stream,
            &q,
            &kv,
            &sink,
            &topk,
            &mut reference,
            l3_128.per_row,
        )
        .unwrap();
        step_sparse_attention_score_reuse_device_into(
            &module,
            &stream,
            &q,
            &kv,
            &sink,
            &topk,
            &mut candidate,
            &mut scratch,
            l3_128.per_row,
        )
        .unwrap();
    }
    end.record(&stream).unwrap();
    end.synchronize().unwrap();
    let mut reference_ns = Vec::new();
    let mut candidate_ns = Vec::new();
    for _ in 0..7 {
        start.record(&stream).unwrap();
        step_sparse_attention_device_into(
            &module,
            &stream,
            &q,
            &kv,
            &sink,
            &topk,
            &mut reference,
            l3_128.per_row,
        )
        .unwrap();
        end.record(&stream).unwrap();
        end.synchronize().unwrap();
        reference_ns.push((start.elapsed_ms(&end).unwrap() as f64 * 1_000_000.0) as u64);
        start.record(&stream).unwrap();
        step_sparse_attention_score_reuse_device_into(
            &module,
            &stream,
            &q,
            &kv,
            &sink,
            &topk,
            &mut candidate,
            &mut scratch,
            l3_128.per_row,
        )
        .unwrap();
        end.record(&stream).unwrap();
        end.synchronize().unwrap();
        candidate_ns.push((start.elapsed_ms(&end).unwrap() as f64 * 1_000_000.0) as u64);
    }
    let reference_p50 = median_u64(&reference_ns);
    let candidate_p50 = median_u64(&candidate_ns);
    println!(
        "SPARSE_SCORE_REUSE exact=1 shape=B1x128x512 topk={} l3_127_to_128 reference_p50_ms={:.3} candidate_p50_ms={:.3}",
        l3_128.per_row,
        reference_p50 as f64 / 1_000_000.0,
        candidate_p50 as f64 / 1_000_000.0,
    );
    assert!(
        candidate_p50 < reference_p50,
        "score reuse did not accelerate the isolated L3 127->128 fixture"
    );
}

fn ref_decode_e4m3fn(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 {
        -1.0_f32
    } else {
        1.0_f32
    };
    let exp = (bits >> 3) & 0x0f;
    let mant = bits & 0x07;
    if exp == 0 {
        sign * (mant as f32) * (1.0_f32 / 512.0_f32)
    } else if exp == 15 && mant == 7 {
        f32::NAN
    } else {
        let scale = f32::from_bits((exp as u32 + 120) << 23);
        sign * (1.0_f32 + (mant as f32) * 0.125_f32) * scale
    }
}

fn ref_quantize_e4m3fn_exhaustive(value: f32) -> u8 {
    let sign = if value.to_bits() >> 31 != 0 {
        0x80_u8
    } else {
        0_u8
    };
    if value.is_nan() {
        // Matches original exhaustive 0..=126 loop: NaN distance never beats INFINITY.
        return sign;
    }
    let magnitude = value.abs();
    if magnitude == 0.0 {
        return sign;
    }
    if magnitude >= 448.0 {
        return sign | 0x7e;
    }
    let mut best_bits = 0_u8;
    let mut best_diff = f32::INFINITY;
    for bits in 0_u8..=126 {
        let candidate = ref_decode_e4m3fn(bits);
        let diff = (magnitude - candidate).abs();
        if diff < best_diff || (diff == best_diff && (bits & 1) == 0 && (best_bits & 1) != 0) {
            best_diff = diff;
            best_bits = bits;
        }
    }
    sign | best_bits
}

fn ref_pow2_ceil_scale(max_abs: f32) -> (u8, f32) {
    let scaled = max_abs.max(1e-4_f32) / 448.0_f32;
    let bits = scaled.to_bits();
    let mut exp = (bits >> 23) & 0xff;
    if (bits & 0x007f_ffff) != 0 && exp < 254 {
        exp += 1;
    }
    let e8m0 = exp as u8;
    (e8m0, f32::from_bits((e8m0 as u32) << 23))
}

#[test]
fn boost_fp8_quantize_warp_parallel_matches_cpu_reference_bit_exact() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let module = kernels::load(&context).unwrap();

    // Cover subnormals, RNE midpoints, exact zero, -0.0, huge scales, tiny scales, mixed signs.
    let rows = 8_usize;
    let cols = 256_usize;
    let mut input = vec![0_u16; rows * cols];
    let special = [
        0.0_f32,
        -0.0,
        1e-6,
        -1e-6,
        0.0009765625,
        0.001953125,
        0.0029296875,
        0.0048828125,
        0.015625,
        17.0 / 1024.0,
        0.017578125,
        0.5,
        0.53125,
        0.5625,
        0.59375,
        1.0,
        1.0625,
        1.125,
        1.1875,
        1.9375,
        2.0,
        -3.5,
        7.25,
        15.5,
        224.0,
        448.0,
        -448.0,
        1000.0,
    ];
    for (idx, dst) in input.iter_mut().enumerate() {
        let block = idx / 128;
        let lane = idx % 128;
        let val = if block == 0 {
            0.0_f32 // all-zero block
        } else if block == 1 {
            special[lane % special.len()]
        } else if block == 2 {
            // Exact subnormal / midpoint probing with block max == 448.0 so scale == 1.0
            if lane == 0 {
                448.0_f32
            } else {
                special[lane % special.len()]
            }
        } else {
            let signed = ((idx.wrapping_mul(37).wrapping_add(block * 13) % 251) as f32) - 125.0;
            let amp = if block % 2 == 0 { 0.003_f32 } else { 7.75_f32 };
            signed * amp
        };
        *dst = v4_router::f32_to_bf16_rne(val);
    }

    let in_dev = DeviceBuffer::from_host(&stream, &input).unwrap();
    let mut out_q = DeviceBuffer::<u8>::zeroed(&stream, input.len()).unwrap();
    let mut out_s = DeviceBuffer::<u8>::zeroed(&stream, input.len() / 128).unwrap();
    launch_v4_activation_quantize_raw(&module, &stream, &in_dev, &mut out_q, &mut out_s).unwrap();
    let gpu_q = out_q.to_host_vec(&stream).unwrap();
    let gpu_s = out_s.to_host_vec(&stream).unwrap();

    // Also test `quantize_v4_fp8_bf16` with dequantized output enabled.
    let mut out_q2 = DeviceBuffer::<u8>::zeroed(&stream, input.len()).unwrap();
    let mut out_s2 = DeviceBuffer::<u8>::zeroed(&stream, input.len() / 128).unwrap();
    let mut out_dq = DeviceBuffer::<u16>::zeroed(&stream, input.len()).unwrap();
    unsafe {
        module
            .quantize_v4_fp8_bf16(
                &stream,
                LaunchConfig::for_num_elems((out_s2.len() * 32) as u32),
                &in_dev,
                &mut out_q2,
                &mut out_s2,
                &mut out_dq,
                cols as u32,
                cols as u32,
                128,
            )
            .unwrap();
    }
    let gpu_q2 = out_q2.to_host_vec(&stream).unwrap();
    let gpu_s2 = out_s2.to_host_vec(&stream).unwrap();
    let gpu_dq = out_dq.to_host_vec(&stream).unwrap();

    for (blk, chunk) in input.chunks_exact(128).enumerate() {
        let max_abs = chunk
            .iter()
            .fold(0.0_f32, |m, &b| m.max(v4_router::bf16_to_f32(b).abs()));
        let (exp_s, scale) = ref_pow2_ceil_scale(max_abs);
        assert_eq!(gpu_s[blk], exp_s, "raw scale mismatch at block {blk}");
        assert_eq!(gpu_s2[blk], exp_s, "fp8_bf16 scale mismatch at block {blk}");
        for (i, &bf) in chunk.iter().enumerate() {
            let idx = blk * 128 + i;
            let v = v4_router::bf16_to_f32(bf);
            let exp_q = ref_quantize_e4m3fn_exhaustive(v / scale);
            assert_eq!(
                gpu_q[idx],
                exp_q,
                "raw quant mismatch at blk={blk} i={i} v={v} scale={scale} div={}",
                v / scale
            );
            assert_eq!(gpu_q2[idx], exp_q, "fp8_bf16 quant mismatch at idx={idx}");
            let exp_dq = v4_router::f32_to_bf16_rne(ref_decode_e4m3fn(exp_q) * scale);
            assert_eq!(
                gpu_dq[idx], exp_dq,
                "fp8_bf16 dequant mismatch at idx={idx}"
            );
        }
    }
}

#[test]
fn boost_fp4_block32_vectorized_and_batched_matches_single_row_bit_exact() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let module = kernels::load(&context).unwrap();

    let in_features = 256_usize;
    let out_features = 64_usize;
    let act_blocks = in_features / 128;
    let max_rows = 8_usize;

    let input_bf16: Vec<u16> = (0..max_rows * in_features)
        .map(|i| {
            let v = (((i.wrapping_mul(29).wrapping_add(7) % 199) as f32) - 99.0) * 0.03125;
            v4_router::f32_to_bf16_rne(v)
        })
        .collect();
    let packed: Vec<u8> = (0..out_features * in_features / 2)
        .map(|i| ((i.wrapping_mul(73).wrapping_add(19)) & 0xff) as u8)
        .collect();
    let w_scales: Vec<u8> = (0..out_features * in_features / 32)
        .map(|i| 122 + (i % 11) as u8)
        .collect();

    let in_dev = DeviceBuffer::from_host(&stream, &input_bf16).unwrap();
    let mut fp8_all = DeviceBuffer::<u8>::zeroed(&stream, input_bf16.len()).unwrap();
    let mut scales_all = DeviceBuffer::<u8>::zeroed(&stream, max_rows * act_blocks).unwrap();
    launch_v4_activation_quantize_raw(&module, &stream, &in_dev, &mut fp8_all, &mut scales_all)
        .unwrap();
    let fp8_host = fp8_all.to_host_vec(&stream).unwrap();
    let scales_host = scales_all.to_host_vec(&stream).unwrap();

    let packed_dev = DeviceBuffer::from_host(&stream, &packed).unwrap();
    let w_scales_dev = DeviceBuffer::from_host(&stream, &w_scales).unwrap();

    // Compute per-row single-row ground truth via `launch_v4_fp4_matvec_block32`.
    let mut expected_rows = Vec::with_capacity(max_rows * out_features);
    for row in 0..max_rows {
        let r_fp8 = DeviceBuffer::from_host(
            &stream,
            &fp8_host[row * in_features..(row + 1) * in_features],
        )
        .unwrap();
        let r_sc = DeviceBuffer::from_host(
            &stream,
            &scales_host[row * act_blocks..(row + 1) * act_blocks],
        )
        .unwrap();
        let mut r_out = DeviceBuffer::<u16>::zeroed(&stream, out_features).unwrap();
        launch_v4_fp4_matvec_block32(
            &module,
            &stream,
            &r_fp8,
            &r_sc,
            &packed_dev,
            &w_scales_dev,
            &mut r_out,
            1,
            out_features,
            in_features,
        )
        .unwrap();
        expected_rows.extend(r_out.to_host_vec(&stream).unwrap());
    }

    // Verify batched `matvec_v4_fp4_block32` and capacity-aware `matvec_v4_fp4_block32_rows`
    // for rows = 1, 2, 4, 5, 8 (exact bit match on every element).
    let mut cap_out = DeviceBuffer::<u16>::zeroed(&stream, max_rows * out_features).unwrap();
    for rows in [1_usize, 2, 4, 5, 8] {
        let b_fp8 = DeviceBuffer::from_host(&stream, &fp8_host[..rows * in_features]).unwrap();
        let b_sc = DeviceBuffer::from_host(&stream, &scales_host[..rows * act_blocks]).unwrap();
        let mut b_out = DeviceBuffer::<u16>::zeroed(&stream, rows * out_features).unwrap();
        launch_v4_fp4_matvec_block32_batched(
            &module,
            &stream,
            &b_fp8,
            &b_sc,
            &packed_dev,
            &w_scales_dev,
            &mut b_out,
            rows,
            out_features,
            in_features,
        )
        .unwrap();
        let got = b_out.to_host_vec(&stream).unwrap();
        assert_eq!(
            got,
            expected_rows[..rows * out_features],
            "batched matvec_v4_fp4_block32 drifted at rows={rows}"
        );

        let threads = (rows.div_ceil(4) * out_features * 32) as u32;
        unsafe {
            module
                .matvec_v4_fp4_block32_rows(
                    &stream,
                    LaunchConfig::for_num_elems(threads),
                    &fp8_all,
                    &scales_all,
                    &packed_dev,
                    &w_scales_dev,
                    &mut cap_out,
                    rows as u32,
                    in_features as u32,
                    out_features as u32,
                )
                .unwrap();
        }
        let cap_got = cap_out.to_host_vec(&stream).unwrap();
        assert_eq!(
            &cap_got[..rows * out_features],
            &expected_rows[..rows * out_features],
            "capacity-aware matvec_v4_fp4_block32_rows drifted at rows={rows}"
        );
    }
}

#[test]
fn boost_fp8_mma_batched_matches_single_row_bit_exact() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let module = kernels::load(&context).unwrap();

    let in_features = 256_usize;
    let out_features = 128_usize;
    let act_blocks = in_features / 128;
    let max_rows = 19_usize;

    let input_bf16: Vec<u16> = (0..max_rows * in_features)
        .map(|i| {
            let v = (((i.wrapping_mul(41).wrapping_add(11) % 173) as f32) - 86.0) * 0.0625;
            v4_router::f32_to_bf16_rne(v)
        })
        .collect();
    let weight_fp8: Vec<u8> = (0..out_features * in_features)
        .map(|i| {
            let raw = (i.wrapping_mul(53).wrapping_add(3) % 126) as u8;
            if i % 3 == 0 { raw | 0x80 } else { raw }
        })
        .collect();
    let weight_scales: Vec<u8> = (0..(out_features / 128) * act_blocks)
        .map(|i| 125 + (i % 5) as u8)
        .collect();

    let in_dev = DeviceBuffer::from_host(&stream, &input_bf16).unwrap();
    let mut fp8_all = DeviceBuffer::<u8>::zeroed(&stream, input_bf16.len()).unwrap();
    let mut scales_all = DeviceBuffer::<u8>::zeroed(&stream, max_rows * act_blocks).unwrap();
    launch_v4_activation_quantize_raw(&module, &stream, &in_dev, &mut fp8_all, &mut scales_all)
        .unwrap();
    let fp8_host = fp8_all.to_host_vec(&stream).unwrap();
    let scales_host = scales_all.to_host_vec(&stream).unwrap();

    let w_dev = DeviceBuffer::from_host(&stream, &weight_fp8).unwrap();
    let ws_dev = DeviceBuffer::from_host(&stream, &weight_scales).unwrap();

    let mut expected_f32 = Vec::with_capacity(max_rows * out_features);
    let mut expected_bf16 = Vec::with_capacity(max_rows * out_features);
    for row in 0..max_rows {
        let r_fp8 = DeviceBuffer::from_host(
            &stream,
            &fp8_host[row * in_features..(row + 1) * in_features],
        )
        .unwrap();
        let r_sc = DeviceBuffer::from_host(
            &stream,
            &scales_host[row * act_blocks..(row + 1) * act_blocks],
        )
        .unwrap();
        let mut r_f32 = DeviceBuffer::<f32>::zeroed(&stream, out_features).unwrap();
        let mut r_bf16 = DeviceBuffer::<u16>::zeroed(&stream, out_features).unwrap();
        unsafe {
            launch_v4_fp8_matvec(
                &module,
                &stream,
                &r_fp8,
                &r_sc,
                &w_dev,
                &ws_dev,
                &mut r_f32,
                &mut r_bf16,
                in_features,
                out_features,
                false,
            )
            .unwrap();
        }
        expected_f32.extend(r_f32.to_host_vec(&stream).unwrap());
        expected_bf16.extend(r_bf16.to_host_vec(&stream).unwrap());
    }

    for rows in [1_usize, 5, 16, 19] {
        let b_fp8 = DeviceBuffer::from_host(&stream, &fp8_host[..rows * in_features]).unwrap();
        let b_sc = DeviceBuffer::from_host(&stream, &scales_host[..rows * act_blocks]).unwrap();
        let mut b_f32 = DeviceBuffer::<f32>::zeroed(&stream, rows * out_features).unwrap();
        let mut b_bf16 = DeviceBuffer::<u16>::zeroed(&stream, rows * out_features).unwrap();
        unsafe {
            launch_v4_fp8_matvec(
                &module,
                &stream,
                &b_fp8,
                &b_sc,
                &w_dev,
                &ws_dev,
                &mut b_f32,
                &mut b_bf16,
                in_features,
                out_features,
                false,
            )
            .unwrap();
        }
        let got_f32 = b_f32.to_host_vec(&stream).unwrap();
        let got_bf16 = b_bf16.to_host_vec(&stream).unwrap();
        for i in 0..rows * out_features {
            assert_eq!(
                got_f32[i].to_bits(),
                expected_f32[i].to_bits(),
                "batched FP8 MMA f32 mismatch at rows={rows} idx={i}"
            );
            assert_eq!(
                got_bf16[i], expected_bf16[i],
                "batched FP8 MMA bf16 mismatch at rows={rows} idx={i}"
            );
        }
    }
}

#[test]
fn boost_csa_indexer_gpu_kernels_match_cpu_bit_exact() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let module = kernels::load(&context).unwrap();

    let heads = 64_usize;
    let dim = 128_usize;
    let keys = 7_usize;
    let q_bf16: Vec<u16> = (0..heads * dim)
        .map(|i| {
            let v = (((i.wrapping_mul(31).wrapping_add(5) % 131) as f32) - 65.0) * 0.0625;
            v4_router::f32_to_bf16_rne(v)
        })
        .collect();
    let k_bf16: Vec<u16> = (0..keys * dim)
        .map(|i| {
            let v = (((i.wrapping_mul(17).wrapping_add(23) % 107) as f32) - 53.0) * 0.0625;
            v4_router::f32_to_bf16_rne(v)
        })
        .collect();
    let weights: Vec<f32> = (0..heads).map(|h| (h as f32 + 1.0) * 0.015625).collect();

    let cpu_q = v4_state::rotate_fp4_sim_bf16(&q_bf16, heads, dim).unwrap();
    let cpu_k_f32 = v4_state::rotate_fp4_sim_bf16(&k_bf16, keys, dim).unwrap();
    let cpu_k_bf16: Vec<u16> = cpu_k_f32
        .iter()
        .map(|&v| v4_router::f32_to_bf16_rne(v))
        .collect();
    let cpu_k_from_bf16: Vec<f32> = cpu_k_bf16
        .iter()
        .map(|&b| v4_router::bf16_to_f32(b))
        .collect();
    let cpu_scores =
        v4_state::indexer_scores_cpu(&cpu_q, &cpu_k_from_bf16, &weights, 1, heads, dim, keys)
            .unwrap();

    let q_dev = DeviceBuffer::from_host(&stream, &q_bf16).unwrap();
    let k_dev = DeviceBuffer::from_host(&stream, &k_bf16).unwrap();
    let w_dev = DeviceBuffer::from_host(&stream, &weights).unwrap();
    let mut gpu_q_dev = DeviceBuffer::<f32>::zeroed(&stream, heads * dim).unwrap();
    let mut gpu_k_dev = DeviceBuffer::<u16>::zeroed(&stream, keys * dim).unwrap();
    let mut gpu_scores_dev = DeviceBuffer::<f32>::zeroed(&stream, keys).unwrap();
    unsafe {
        module
            .indexer_fp4_sim_v4_f32(
                &stream,
                LaunchConfig::for_num_elems(heads as u32),
                &q_dev,
                &mut gpu_q_dev,
            )
            .unwrap();
        module
            .indexer_fp4_sim_v4_bf16(
                &stream,
                LaunchConfig::for_num_elems(keys as u32),
                &k_dev,
                &mut gpu_k_dev,
            )
            .unwrap();
        module
            .indexer_scores_v4_bf16_kv(
                &stream,
                LaunchConfig::for_num_elems(keys as u32),
                &gpu_q_dev,
                &gpu_k_dev,
                &w_dev,
                &mut gpu_scores_dev,
                1,
                heads as u32,
                dim as u32,
                keys as u32,
            )
            .unwrap();
    }
    let gpu_q = gpu_q_dev.to_host_vec(&stream).unwrap();
    let gpu_k = gpu_k_dev.to_host_vec(&stream).unwrap();
    let gpu_scores = gpu_scores_dev.to_host_vec(&stream).unwrap();

    for i in 0..cpu_q.len() {
        assert_eq!(
            gpu_q[i].to_bits(),
            cpu_q[i].to_bits(),
            "indexer_fp4_sim_v4_f32 mismatch at {i}"
        );
    }
    assert_eq!(gpu_k, cpu_k_bf16, "indexer_fp4_sim_v4_bf16 mismatch");
    for i in 0..keys {
        assert_eq!(
            gpu_scores[i].to_bits(),
            cpu_scores[i].to_bits(),
            "indexer_scores_v4_bf16_kv mismatch at key {i}"
        );
    }
}

#[test]
fn boost_moe_canonical_reduce_single_and_chunk_match_cpu_bit_exact() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let module = kernels::load(&context).unwrap();

    let spec = &v4_spec::FLASH_0731;
    let hidden = spec.hidden;
    let ept = spec.experts_per_token;
    let chunk = 5_usize;

    let mut contrib = vec![0.0_f32; chunk * ept * hidden];
    for (idx, val) in contrib.iter_mut().enumerate() {
        *val = (((idx.wrapping_mul(19).wrapping_add(7) % 257) as f32) - 128.0) * 0.015625;
    }
    let shared_bf16: Vec<u16> = (0..chunk * hidden)
        .map(|idx| {
            let v = (((idx.wrapping_mul(13).wrapping_add(3) % 149) as f32) - 74.0) * 0.03125;
            v4_router::f32_to_bf16_rne(v)
        })
        .collect();
    // Unsorted expert_ids per row so sorting order genuinely matters for FP32 non-associativity.
    let route_ids: [[u16; 6]; 5] = [
        [99, 12, 45, 3, 127, 64],
        [5, 4, 3, 2, 1, 0],
        [10, 20, 30, 40, 50, 60],
        [120, 11, 88, 7, 55, 22],
        [63, 62, 61, 60, 59, 58],
    ];
    let mut sorted_slots = vec![0_i32; chunk * ept];
    let mut cpu_expected = Vec::with_capacity(chunk * hidden);
    for row in 0..chunk {
        let mut pairs: [(u16, usize); 6] = std::array::from_fn(|s| (route_ids[row][s], s));
        pairs.sort_unstable_by_key(|(eid, _)| *eid);
        for (rank, &(_, slot)) in pairs.iter().enumerate() {
            sorted_slots[row * ept + rank] = slot as i32;
        }
        let routed_refs: Vec<(u16, &[f32])> = (0..ept)
            .map(|s| {
                let start = (row * ept + s) * hidden;
                (route_ids[row][s], &contrib[start..start + hidden])
            })
            .collect();
        let shared_f32: Vec<f32> = shared_bf16[row * hidden..(row + 1) * hidden]
            .iter()
            .map(|&b| v4_router::bf16_to_f32(b))
            .collect();
        cpu_expected
            .extend(v4_expert::reduce_moe_canonical_for(spec, &routed_refs, &shared_f32).unwrap());
    }

    // 1. Test single-row `reduce_moe_canonical_v4_bf16` on row 0.
    let row0_sorted_bufs: Vec<DeviceBuffer<f32>> = (0..ept)
        .map(|rank| {
            let slot = sorted_slots[rank] as usize;
            DeviceBuffer::from_host(&stream, &contrib[slot * hidden..(slot + 1) * hidden]).unwrap()
        })
        .collect();
    let row0_shared = DeviceBuffer::from_host(&stream, &shared_bf16[..hidden]).unwrap();
    let mut row0_out = DeviceBuffer::<u16>::zeroed(&stream, hidden).unwrap();
    unsafe {
        module
            .reduce_moe_canonical_v4_bf16(
                &stream,
                LaunchConfig::for_num_elems(hidden as u32),
                &row0_sorted_bufs[0],
                &row0_sorted_bufs[1],
                &row0_sorted_bufs[2],
                &row0_sorted_bufs[3],
                &row0_sorted_bufs[4],
                &row0_sorted_bufs[5],
                &row0_shared,
                &mut row0_out,
            )
            .unwrap();
    }
    assert_eq!(
        row0_out.to_host_vec(&stream).unwrap(),
        cpu_expected[..hidden],
        "single-row reduce_moe_canonical_v4_bf16 drifted"
    );

    // 2. Test batched `reduce_moe_canonical_chunk_v4_bf16` across all 5 rows.
    let contrib_dev = DeviceBuffer::from_host(&stream, &contrib).unwrap();
    let slots_dev = DeviceBuffer::from_host(&stream, &sorted_slots).unwrap();
    let shared_dev = DeviceBuffer::from_host(&stream, &shared_bf16).unwrap();
    let mut chunk_out = DeviceBuffer::<u16>::zeroed(&stream, chunk * hidden).unwrap();
    unsafe {
        module
            .reduce_moe_canonical_chunk_v4_bf16(
                &stream,
                LaunchConfig::for_num_elems((chunk * hidden) as u32),
                &contrib_dev,
                &slots_dev,
                &shared_dev,
                &mut chunk_out,
                chunk as u32,
                hidden as u32,
                ept as u32,
            )
            .unwrap();
    }
    assert_eq!(
        chunk_out.to_host_vec(&stream).unwrap(),
        cpu_expected,
        "chunk reduce_moe_canonical_chunk_v4_bf16 drifted"
    );
}

#[test]
fn boost_final_head_bf16_canonical_kernel_matches_cpu_bit_exact() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let module = kernels::load(&context).unwrap();

    let in_features = 4_096_usize;
    let out_features = 300_usize; // 2 full 128-row blocks + partial 44-row tail
    let input: Vec<u16> = (0..in_features)
        .map(|i| {
            let v = (((i.wrapping_mul(23).wrapping_add(5) % 211) as f32) - 105.0) * 0.03125;
            v4_router::f32_to_bf16_rne(v)
        })
        .collect();
    let weight: Vec<u16> = (0..out_features * in_features)
        .map(|i| {
            let v = (((i.wrapping_mul(37).wrapping_add(17) % 197) as f32) - 98.0) * 0.015625;
            v4_router::f32_to_bf16_rne(v)
        })
        .collect();

    let in_dev = DeviceBuffer::from_host(&stream, &input).unwrap();
    let w_dev = DeviceBuffer::from_host(&stream, &weight).unwrap();
    let mut out_dev = DeviceBuffer::<f32>::zeroed(&stream, out_features).unwrap();
    let grid_x = out_features.div_ceil(128) as u32;
    unsafe {
        module
            .matvec_bf16_canonical_v4(
                &stream,
                LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                },
                &in_dev,
                &w_dev,
                &mut out_dev,
                in_features as u32,
                out_features as u32,
            )
            .unwrap();
    }
    let got = out_dev.to_host_vec(&stream).unwrap();
    for row in 0..out_features {
        let expected = v4_state::canonical_final_head_row_dot(
            &input,
            &weight[row * in_features..(row + 1) * in_features],
        );
        assert_eq!(
            got[row].to_bits(),
            expected.to_bits(),
            "matvec_bf16_canonical_v4 bit mismatch at row {row}: got={} expected={}",
            got[row],
            expected
        );
    }
}

#[test]
fn boost_routed_worker_pool_dispatches_and_recovers_from_worker_panic() {
    let context = CudaContext::new(0).unwrap();
    let pool = RoutedWorkerPool::new(&context, 6).unwrap();
    assert_eq!(pool.width(), 6);

    // Normal multi-round dispatch mutating disjoint caller stack buffers.
    for round in 0..3 {
        let mut results = [0_usize; 6];
        let tasks: Vec<Box<dyn FnOnce() + Send + '_>> = results
            .iter_mut()
            .enumerate()
            .map(|(slot, out)| -> Box<dyn FnOnce() + Send + '_> {
                Box::new(move || {
                    *out = round * 100 + slot + 1;
                })
            })
            .collect();
        let main_val = pool.scope_dispatch(tasks, || round + 42).unwrap();
        assert_eq!(main_val, round + 42);
        for (slot, &val) in results.iter().enumerate() {
            assert_eq!(val, round * 100 + slot + 1);
        }
    }

    // Panic inside a worker must be surfaced as Err (never silently swallowed),
    // sibling tasks must still finish before return, and subsequent rounds must still work.
    let mut flag = 0_usize;
    let tasks: Vec<Box<dyn FnOnce() + Send + '_>> = vec![
        Box::new(|| panic!("intentional worker panic test")),
        Box::new(|| {
            flag = 77;
        }),
    ];
    let err = pool
        .scope_dispatch(tasks, || ())
        .expect_err("worker panic must return Err instead of silently succeeding");
    assert!(
        err.contains("intentional worker panic test"),
        "unexpected worker panic message: {err}"
    );
    assert_eq!(flag, 77);

    let mut after = 0_usize;
    pool.scope_dispatch(
        vec![Box::new(|| {
            after = 99;
        })],
        || (),
    )
    .unwrap();
    assert_eq!(after, 99);
}

#[test]
fn boost_prefix_kv_cache_and_expand_for_context_edge_cases() {
    let spec = &v4_spec::FLASH_0731;
    let mut state = v4_state::V4SerialPersistentState::new_for_spec(spec, 6, 1).unwrap();
    let row0 = vec![0x3c00_u16; v4_state::Q_HEAD_DIM];
    let row1 = vec![0x4000_u16; v4_state::Q_HEAD_DIM];
    // Touch WindowOnly (layer 0), Csa4 (layer 2), and Hca128 (layer 3).
    for layer in [0_usize, 2, 3] {
        state
            .transaction(layer, |layer_state| {
                layer_state.append_kv_row(0, &row0)?;
                layer_state.append_kv_row(1, &row1)?;
                Ok(())
            })
            .unwrap();
    }
    // No-op expand when required <= current.
    state.expand_for_context(4).unwrap();
    assert_eq!(state.max_context(), 6);
    // Expand to larger context window and verify committed rows preserved + new appends succeed.
    state.expand_for_context(20).unwrap();
    assert_eq!(state.max_context(), 20);
    for layer in [0_usize, 2, 3] {
        state
            .transaction(layer, |layer_state| {
                assert_eq!(layer_state.committed_kv_rows(), 2);
                assert_eq!(
                    &layer_state.active_kv_bf16()[..v4_state::Q_HEAD_DIM],
                    &row0[..]
                );
                assert_eq!(
                    &layer_state.active_kv_bf16()[v4_state::Q_HEAD_DIM..2 * v4_state::Q_HEAD_DIM],
                    &row1[..]
                );
                for pos in 2..10 {
                    layer_state.append_kv_row(pos, &row0)?;
                }
                assert_eq!(layer_state.committed_kv_rows(), 10);
                Ok(())
            })
            .unwrap();
    }

    // PrefixKvCache: capacity 0 disabled, longest-prefix selection, exact match, LRU eviction.
    let mut disabled = PrefixKvCache::new(0);
    disabled.insert(vec![1, 2], state.clone(), vec![1_u16; 4]);
    assert!(disabled.lookup(&[1, 2, 3]).is_none());
    assert_eq!(disabled.len(), 0);

    let mut cache = PrefixKvCache::new(2);
    assert!(cache.lookup(&[]).is_none());
    cache.insert(vec![10, 20], state.clone(), vec![0x1111_u16; 4]);
    cache.insert(vec![10, 20, 30, 40], state.clone(), vec![0x2222_u16; 4]);
    assert_eq!(cache.len(), 2);

    // Longest prefix wins over shorter prefix.
    let hit = cache.lookup(&[10, 20, 30, 40, 50]).unwrap();
    assert_eq!(hit.prefix_len, 4);
    assert_eq!(hit.last_hidden, vec![0x2222_u16; 4]);
    assert_eq!(cache.hits(), 1);
    assert_eq!(cache.skipped_tokens_total(), 4);

    // Exact match works and returns cached last_hidden.
    let exact = cache.lookup(&[10, 20]).unwrap();
    assert_eq!(exact.prefix_len, 2);
    assert_eq!(exact.last_hidden, vec![0x1111_u16; 4]);

    // `[10, 20]` is now MRU, `[10, 20, 30, 40]` is LRU -> inserting a 3rd evicts `[10, 20, 30, 40]`.
    cache.insert(vec![99, 100], state.clone(), vec![0x3333_u16; 4]);
    assert_eq!(cache.len(), 2);
    let after_evict = cache.lookup(&[10, 20, 30, 40, 50]).unwrap();
    assert_eq!(after_evict.prefix_len, 2);
}

#[test]
fn boost_fp8_quantize_exhaustive_all_bf16_patterns_and_odd_final_head_matvec() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let module = kernels::load(&context).unwrap();

    // Test every single finite 16-bit BF16 pattern at unit scale (scale=1.0 via 448.0
    // sentinel in lane 0 of each 128-wide block for values with |v| <= 448.0) AND all
    // 65,536 BF16 patterns including subnormals, +/-0, +/-Inf, +/-NaN in natural blocks.
    let mut unit_scale_blocks = Vec::new();
    let sentinel_448 = v4_router::f32_to_bf16_rne(448.0);
    let mut current_block = vec![sentinel_448];
    for raw in 0..=u16::MAX {
        let v = v4_router::bf16_to_f32(raw);
        if v.is_finite() && v.abs() <= 448.0 {
            current_block.push(raw);
            if current_block.len() == 128 {
                unit_scale_blocks.extend_from_slice(&current_block);
                current_block.clear();
                current_block.push(sentinel_448);
            }
        }
    }
    if current_block.len() > 1 {
        current_block.resize(128, 0);
        unit_scale_blocks.extend_from_slice(&current_block);
    }
    let unit_in_dev = DeviceBuffer::from_host(&stream, &unit_scale_blocks).unwrap();
    let mut unit_q = DeviceBuffer::<u8>::zeroed(&stream, unit_scale_blocks.len()).unwrap();
    let mut unit_s = DeviceBuffer::<u8>::zeroed(&stream, unit_scale_blocks.len() / 128).unwrap();
    launch_v4_activation_quantize_raw(&module, &stream, &unit_in_dev, &mut unit_q, &mut unit_s)
        .unwrap();
    let unit_gpu_q = unit_q.to_host_vec(&stream).unwrap();
    let unit_gpu_s = unit_s.to_host_vec(&stream).unwrap();
    for (blk, chunk) in unit_scale_blocks.chunks_exact(128).enumerate() {
        assert_eq!(
            unit_gpu_s[blk], 127,
            "unit-scale sentinel block scale != 1.0"
        );
        for (i, &bf) in chunk.iter().enumerate() {
            let idx = blk * 128 + i;
            let expected = ref_quantize_e4m3fn_exhaustive(v4_router::bf16_to_f32(bf));
            assert_eq!(
                unit_gpu_q[idx], expected,
                "unit-scale exhaustive bf16 quant mismatch at bf16=0x{bf:04x}"
            );
        }
    }

    let all_bf16: Vec<u16> = (0..=u16::MAX).collect();
    let in_dev = DeviceBuffer::from_host(&stream, &all_bf16).unwrap();
    let mut out_q = DeviceBuffer::<u8>::zeroed(&stream, all_bf16.len()).unwrap();
    let mut out_s = DeviceBuffer::<u8>::zeroed(&stream, all_bf16.len() / 128).unwrap();
    launch_v4_activation_quantize_raw(&module, &stream, &in_dev, &mut out_q, &mut out_s).unwrap();
    let gpu_q = out_q.to_host_vec(&stream).unwrap();
    let gpu_s = out_s.to_host_vec(&stream).unwrap();

    for (blk, chunk) in all_bf16.chunks_exact(128).enumerate() {
        let max_abs = chunk
            .iter()
            .fold(0.0_f32, |m, &b| m.max(v4_router::bf16_to_f32(b).abs()));
        let (exp_s, scale) = ref_pow2_ceil_scale(max_abs);
        assert_eq!(
            gpu_s[blk], exp_s,
            "exhaustive bf16 scale mismatch at blk {blk}"
        );
        for (i, &bf) in chunk.iter().enumerate() {
            let idx = blk * 128 + i;
            let quot = v4_router::bf16_to_f32(bf) / scale;
            if quot.is_nan() {
                // IEEE allows either sign bit on Inf/Inf NaN across x86 vs PTX;
                // magnitude bits must be 0 (matching the original 0..=126 loop).
                assert_eq!(
                    gpu_q[idx] & 0x7f,
                    0,
                    "NaN bf16=0x{bf:04x} scale={scale} produced non-zero magnitude"
                );
            } else {
                let expected = ref_quantize_e4m3fn_exhaustive(quot);
                assert_eq!(
                    gpu_q[idx], expected,
                    "exhaustive bf16 quant mismatch at bf16=0x{bf:04x} scale={scale}"
                );
            }
        }
    }

    // Also probe odd `in_features` (65, 129) and `out_features = 1` on `matvec_bf16_canonical_v4`
    // to exercise the unaligned scalar fallback path in the kernel.
    for (in_features, out_features) in [(65_usize, 1_usize), (129, 130)] {
        let input: Vec<u16> = (0..in_features)
            .map(|i| v4_router::f32_to_bf16_rne((((i * 19 + 3) % 97) as f32 - 48.0) * 0.0625))
            .collect();
        let weight: Vec<u16> = (0..out_features * in_features)
            .map(|i| v4_router::f32_to_bf16_rne((((i * 31 + 7) % 89) as f32 - 44.0) * 0.03125))
            .collect();
        let in_d = DeviceBuffer::from_host(&stream, &input).unwrap();
        let w_d = DeviceBuffer::from_host(&stream, &weight).unwrap();
        let mut out_d = DeviceBuffer::<f32>::zeroed(&stream, out_features).unwrap();
        unsafe {
            module
                .matvec_bf16_canonical_v4(
                    &stream,
                    LaunchConfig {
                        grid_dim: (out_features.div_ceil(128) as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    &in_d,
                    &w_d,
                    &mut out_d,
                    in_features as u32,
                    out_features as u32,
                )
                .unwrap();
        }
        let got = out_d.to_host_vec(&stream).unwrap();
        for row in 0..out_features {
            let expected = v4_state::canonical_final_head_row_dot(
                &input,
                &weight[row * in_features..(row + 1) * in_features],
            );
            assert_eq!(
                got[row].to_bits(),
                expected.to_bits(),
                "odd matvec_bf16_canonical_v4 mismatch ({in_features}x{out_features}) row {row}"
            );
        }
    }
}

#[test]
fn boost_routed_expert_cache_checked_give_back_prevents_poisoning() {
    let context = CudaContext::new(0).unwrap();
    let spec = &v4_spec::FLASH_0731;
    let mut cache = RoutedExpertCache::new(&context, spec, 4).unwrap();
    let route_ids = [10_i32, 20];
    let (lanes, hits) = cache.take_lanes(0, &route_ids).unwrap();
    assert_eq!(hits, vec![false, false]);
    // Lane 0 read succeeded (valid=true), lane 1 failed (valid=false).
    cache.give_back_checked(0, &route_ids, lanes, &[true, false]);

    let (lanes2, hits2) = cache.take_lanes(0, &route_ids).unwrap();
    assert_eq!(
        hits2,
        vec![true, false],
        "failed lane must never be cached as a valid hit"
    );
    cache.give_back_checked(0, &route_ids, lanes2, &[true, true]);

    // Also verify `clamp_resident_budget_with_existing` respects explicit cap across requests.
    let gib = 1024 * 1024 * 1024;
    let cap = 3 * gib;
    let after_warmup = 3_094_834_656_usize; // ~2.88 GiB already resident
    let total = clamp_resident_budget_with_existing(cap, after_warmup, 10 * gib);
    assert_eq!(
        total, cap,
        "total budget must stay capped at requested 3 GiB instead of adding another 3 GiB"
    );
    // When existing already meets/exceeds requested, no extra bytes are granted.
    assert_eq!(clamp_resident_budget_with_existing(cap, cap, 10 * gib), cap);
    // When available VRAM is tight, additional budget is clamped to available - headroom.
    let tight = clamp_resident_budget_with_existing(
        10 * gib,
        2 * gib,
        V4_DEVICE_CAPACITY_HEADROOM_BYTES + gib,
    );
    assert_eq!(tight, 3 * gib);
}

#[test]
fn boost_device_layer_kv_cache_growth_and_fanout_pool_preserve_state() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let module = kernels::load(&context).unwrap();
    let spec = &v4_spec::FLASH_0731;

    // 1. Trigger buffer growth in both `append_compressed_kv_row_from_device`
    //    and `append_indexer_kv_row_from_device` on a CSA4 layer and confirm
    //    prior rows + grown rows survive intact after the synchronized D2D copy.
    let csa4_layer = (0..spec.layers)
        .find(|&layer| {
            v4_state::compression_ratio_for_spec_layer(spec, layer).unwrap()
                == v4_state::CompressionRatio::Csa4
        })
        .expect("FLASH_0731 must have at least one CSA4 layer");
    let mut kv_cache = DeviceLayerKvCache::new(&stream, spec, csa4_layer).unwrap();
    let initial_cache_len = kv_cache.cache.len();
    let initial_idx_len = kv_cache.indexer_kv_bf16.len();
    let initial_comp_rows = initial_cache_len / v4_state::Q_HEAD_DIM - v4_state::KV_WINDOW;
    let total_comp_rows = initial_comp_rows + 4;

    let raw_row: Vec<u16> = (0..v4_state::Q_HEAD_DIM)
        .map(|i| 0x3c00_u16.wrapping_add(i as u16))
        .collect();
    let raw_row_dev = DeviceBuffer::from_host(&stream, &raw_row).unwrap();
    kv_cache
        .append_kv_row_from_device(&stream, 0, &raw_row_dev)
        .unwrap();

    let mut expected_comp: Vec<Vec<u16>> = Vec::with_capacity(total_comp_rows);
    let mut expected_idx: Vec<Vec<u16>> = Vec::with_capacity(total_comp_rows);
    for comp_idx in 0..total_comp_rows {
        let comp_row: Vec<u16> = (0..v4_state::Q_HEAD_DIM)
            .map(|i| ((comp_idx as u16).wrapping_mul(31)).wrapping_add(i as u16))
            .collect();
        let idx_row: Vec<u16> = (0..128)
            .map(|i| ((comp_idx as u16).wrapping_mul(17)).wrapping_add(i as u16))
            .collect();
        let comp_dev = DeviceBuffer::from_host(&stream, &comp_row).unwrap();
        let idx_dev = DeviceBuffer::from_host(&stream, &idx_row).unwrap();
        kv_cache
            .append_compressed_kv_row_from_device(&stream, comp_idx, &comp_dev)
            .unwrap();
        kv_cache
            .append_indexer_kv_row_from_device(&stream, comp_idx, &idx_dev)
            .unwrap();
        stream.synchronize().unwrap();
        expected_comp.push(comp_row);
        expected_idx.push(idx_row);
    }
    assert!(
        kv_cache.cache.len() > initial_cache_len,
        "compressed KV cache should have grown beyond initial capacity"
    );
    assert!(
        kv_cache.indexer_kv_bf16.len() > initial_idx_len,
        "indexer KV cache should have grown beyond initial capacity"
    );
    let cache_host = kv_cache.cache.to_host_vec(&stream).unwrap();
    let idx_host = kv_cache.indexer_kv_bf16.to_host_vec(&stream).unwrap();
    assert_eq!(&cache_host[..v4_state::Q_HEAD_DIM], &raw_row[..]);
    for (comp_idx, expected) in expected_comp.iter().enumerate() {
        let start = (v4_state::KV_WINDOW + comp_idx) * v4_state::Q_HEAD_DIM;
        assert_eq!(
            &cache_host[start..start + v4_state::Q_HEAD_DIM],
            &expected[..],
            "compressed KV row {comp_idx} corrupted across buffer growth"
        );
    }
    for (comp_idx, expected) in expected_idx.iter().enumerate() {
        let start = comp_idx * 128;
        assert_eq!(
            &idx_host[start..start + 128],
            &expected[..],
            "indexer KV row {comp_idx} corrupted across buffer growth"
        );
    }

    // 2. Verify `RoutedSlotScratch::put_fanout_lanes` preserves un-taken lanes
    //    when a caller takes fewer lanes than currently pooled.
    let mut scratch = RoutedSlotScratch::new();
    let slots3 = scratch
        .take_fanout_lanes(3, spec, &context, &module)
        .unwrap();
    let mut initial_ptrs: Vec<u64> = slots3
        .iter()
        .map(|slot| slot.w1_device.cu_deviceptr())
        .collect();
    initial_ptrs.sort_unstable();
    scratch.put_fanout_lanes(slots3);

    let slots1 = scratch
        .take_fanout_lanes(1, spec, &context, &module)
        .unwrap();
    scratch.put_fanout_lanes(slots1);

    let slots3_again = scratch
        .take_fanout_lanes(3, spec, &context, &module)
        .unwrap();
    let mut reused_ptrs: Vec<u64> = slots3_again
        .iter()
        .map(|slot| slot.w1_device.cu_deviceptr())
        .collect();
    reused_ptrs.sort_unstable();
    scratch.put_fanout_lanes(slots3_again);
    assert_eq!(
        reused_ptrs, initial_ptrs,
        "partial take + put_fanout_lanes must preserve un-taken lanes instead of dropping them"
    );
}

#[test]
fn boost_device_kv_resync_and_empty_slot_scatter_safety() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let module = kernels::load(&context).unwrap();
    let spec = &v4_spec::FLASH_0731;

    // 1. `DeviceLayerKvCache::ensure_synced_before_row` must clear stale
    //    `indexer_kv_bf16` when resyncing to a shorter prefix (`expected_kv > 0`,
    //    `expected_idx == 0`) AND grow both buffers safely when resyncing to a
    //    longer state exceeding initial capacity.
    let csa4_layer = (0..spec.layers)
        .find(|&layer| {
            v4_state::compression_ratio_for_spec_layer(spec, layer).unwrap()
                == v4_state::CompressionRatio::Csa4
        })
        .expect("FLASH_0731 must have at least one CSA4 layer");
    let mut kv_cache = DeviceLayerKvCache::new(&stream, spec, csa4_layer).unwrap();
    let initial_cache_len = kv_cache.cache.len();
    let initial_idx_len = kv_cache.indexer_kv_bf16.len();
    let initial_comp_rows = initial_idx_len / 128;

    // Seed non-zero indexer row 0 on GPU.
    let dirty_idx = vec![0x3c00_u16; 128];
    let dirty_idx_dev = DeviceBuffer::from_host(&stream, &dirty_idx).unwrap();
    kv_cache
        .append_indexer_kv_row_from_device(&stream, 0, &dirty_idx_dev)
        .unwrap();
    stream.synchronize().unwrap();

    // Resync to a short prefix (2 raw KV rows, 0 compressed/indexer rows).
    let mut short_serial = v4_state::V4SerialPersistentState::new_for_spec(spec, 8, 1).unwrap();
    let row0 = vec![0x3f80_u16; v4_state::Q_HEAD_DIM];
    let row1 = vec![0x4000_u16; v4_state::Q_HEAD_DIM];
    short_serial
        .transaction(csa4_layer, |st| {
            st.append_kv_row(0, &row0)?;
            st.append_kv_row(1, &row1)?;
            Ok(())
        })
        .unwrap();
    kv_cache.reset();
    kv_cache
        .ensure_synced_before_row(&stream, short_serial.layer(csa4_layer).unwrap())
        .unwrap();
    let idx_after_short = kv_cache.indexer_kv_bf16.to_host_vec(&stream).unwrap();
    assert!(
        idx_after_short.iter().all(|&bits| bits == 0),
        "short-prefix resync must zero stale prior-request indexer KV rows"
    );

    // Resync to a long state exceeding initial compressed/indexer capacity.
    let long_comp_rows = initial_comp_rows + 3;
    let long_context = long_comp_rows * 4 + 4;
    let mut long_serial =
        v4_state::V4SerialPersistentState::new_for_spec(spec, long_context, 1).unwrap();
    long_serial
        .transaction(csa4_layer, |st| {
            for pos in 0..long_comp_rows * 4 {
                st.append_kv_row(pos, &row0)?;
            }
            for comp_idx in 0..long_comp_rows {
                let comp_row = vec![0x3c00_u16.wrapping_add(comp_idx as u16); v4_state::Q_HEAD_DIM];
                let idx_row = vec![0x3800_u16.wrapping_add(comp_idx as u16); 128];
                st.append_compressed_kv_row(comp_idx, &comp_row)?;
                st.append_indexer_kv_row(comp_idx, &idx_row)?;
            }
            Ok(())
        })
        .unwrap();
    kv_cache.reset();
    kv_cache
        .ensure_synced_before_row(&stream, long_serial.layer(csa4_layer).unwrap())
        .unwrap();
    assert!(kv_cache.cache.len() > initial_cache_len);
    assert!(kv_cache.indexer_kv_bf16.len() > initial_idx_len);
    let idx_after_long = kv_cache.indexer_kv_bf16.to_host_vec(&stream).unwrap();
    let last_start = (long_comp_rows - 1) * 128;
    assert_eq!(
        &idx_after_long[last_start..last_start + 128],
        &vec![0x3800_u16.wrapping_add((long_comp_rows - 1) as u16); 128][..]
    );

    // 2. `ExpertSlot::new_empty_for` must record initial weight timing events so
    //    `execute_batched_prequantized_scatter` works directly without prior upload.
    let lane_stream = context.new_stream().unwrap();
    let mut slot = ExpertSlot::new_empty_for(spec, &context, &module, &lane_stream).unwrap();
    let chunk_fp8 = DeviceBuffer::<u8>::zeroed(&stream, 2 * spec.hidden).unwrap();
    let chunk_scales =
        DeviceBuffer::<u8>::zeroed(&stream, 2 * spec.hidden / v4_state::FP8_BLOCK).unwrap();
    let dest = DeviceBuffer::<f32>::zeroed(&stream, 2 * spec.hidden).unwrap();
    let ready = context.new_event(None).unwrap();
    ready.record(&stream).unwrap();
    let row_bytes = (spec.hidden * std::mem::size_of::<f32>()) as u64;
    let (_kernel_ns, h2d_ms) = slot
        .execute_batched_prequantized_scatter(
            &chunk_fp8,
            &chunk_scales,
            &ready,
            &[0, 1],
            &[0.5, 0.5],
            &[dest.cu_deviceptr(), dest.cu_deviceptr() + row_bytes],
        )
        .unwrap();
    assert!(h2d_ms >= 0.0 && h2d_ms.is_finite());
}

#[test]
fn module_a_env_flags_and_flash_vram_budget_planning() {
    use std::ffi::OsStr;

    assert_eq!(parse_v4_max_context(None), DEFAULT_V4_MAX_CONTEXT);
    assert_eq!(
        parse_v4_max_context(Some(OsStr::new("16"))),
        v4_state::KV_WINDOW
    );
    assert_eq!(parse_v4_max_context(Some(OsStr::new("32768"))), 32_768);
    assert_eq!(
        parse_v4_max_context(Some(OsStr::new("99999999"))),
        MAX_V4_MAX_CONTEXT
    );
    assert_eq!(
        parse_v4_max_context(Some(OsStr::new("invalid"))),
        DEFAULT_V4_MAX_CONTEXT
    );

    assert_eq!(parse_v4_prefix_cache_mib(None), DEFAULT_V4_PREFIX_CACHE_MIB);
    assert_eq!(parse_v4_prefix_cache_mib(Some(OsStr::new("0"))), 0);
    assert_eq!(parse_v4_prefix_cache_mib(Some(OsStr::new("1024"))), 1_024);

    assert_eq!(
        parse_v4_vram_headroom_mib(None),
        DEFAULT_V4_VRAM_HEADROOM_MIB
    );
    assert_eq!(parse_v4_vram_headroom_mib(Some(OsStr::new("512"))), 512);

    assert_eq!(parse_v4_vram_expert_cache_slots(None), None);
    assert_eq!(
        parse_v4_vram_expert_cache_slots(Some(OsStr::new("auto"))),
        None
    );
    assert_eq!(
        parse_v4_vram_expert_cache_slots(Some(OsStr::new("0"))),
        Some(0)
    );
    assert_eq!(
        parse_v4_vram_expert_cache_slots(Some(OsStr::new("256"))),
        Some(256)
    );

    let spec = &v4_spec::FLASH_0731;
    assert_eq!(
        FlashVramBudget::kv_bytes_per_token(spec),
        FLASH_KV_BYTES_PER_TOKEN
    );
    assert_eq!(FLASH_KV_BYTES_PER_TOKEN, 6_880);

    // 16 GiB GPU with 7 GiB fixed + 1 GiB final head + 256 MiB runtime + 1 GiB headroom:
    // 8192 context fits easily with >5 GiB left for Module B expert cache.
    let gib = 1024 * 1024 * 1024;
    let mib = 1024 * 1024;
    let budget = FlashVramBudget::plan(
        spec,
        16 * gib,
        7 * gib,
        FlashVramBudget::estimate_final_head_bytes(spec, FlashFinalHeadArm::GpuBf16),
        256 * mib,
        1024 * mib,
        8_192,
        None,
    )
    .unwrap();
    assert_eq!(budget.effective_max_context, 8_192);
    assert!(
        budget.available_for_vram_expert_cache_bytes > 5 * gib,
        "expected >5 GiB left for Module B, got {}",
        budget.available_for_vram_expert_cache_bytes
    );
    let slot_bytes = 12 * mib;
    let auto_slots = budget.vram_expert_cache_slots(slot_bytes);
    assert_eq!(
        auto_slots,
        budget.available_for_vram_expert_cache_bytes / slot_bytes
    );

    // Explicit 0 disables expert cache slots; explicit n caps at min(n, auto).
    let disabled = FlashVramBudget::plan(
        spec,
        16 * gib,
        7 * gib,
        gib,
        256 * mib,
        1024 * mib,
        8_192,
        Some(0),
    )
    .unwrap();
    assert_eq!(disabled.vram_expert_cache_slots(slot_bytes), 0);
    let capped = FlashVramBudget::plan(
        spec,
        16 * gib,
        7 * gib,
        gib,
        256 * mib,
        1024 * mib,
        8_192,
        Some(10),
    )
    .unwrap();
    assert_eq!(capped.vram_expert_cache_slots(slot_bytes), 10);

    // Constrained VRAM with huge requested context (524_288) clamps downward safely >= 128.
    let tight_avail = 7 * gib + gib + 256 * mib + 1024 * mib + 128 * mib;
    let clamped = FlashVramBudget::plan(
        spec,
        tight_avail,
        7 * gib,
        gib,
        256 * mib,
        1024 * mib,
        524_288,
        None,
    )
    .unwrap();
    assert!(clamped.effective_max_context >= v4_state::KV_WINDOW);
    assert!(clamped.effective_max_context < 524_288);
    assert!(
        clamped.kv_cache_bytes + clamped.attention_scratch_bytes <= 128 * mib,
        "clamped KV+scratch must fit inside remaining 128 MiB budget"
    );

    // Extremely tight VRAM still clamps to minimum KV_WINDOW = 128.
    let floor = FlashVramBudget::plan(
        spec,
        8 * gib,
        7 * gib,
        gib,
        256 * mib,
        1024 * mib,
        32_768,
        None,
    )
    .unwrap();
    assert_eq!(floor.effective_max_context, v4_state::KV_WINDOW);
    assert_eq!(floor.available_for_vram_expert_cache_bytes, 0);
}

#[test]
fn module_a_long_context_device_kv_scratch_estimates_and_ring_wrap() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let spec = &v4_spec::FLASH_0731;

    // 1. Exact byte estimates match real GPU allocations at 8192 context.
    let ctx = 8_192_usize;
    let kv_est = DeviceModelKvCache::estimate_bytes(spec, ctx).unwrap();
    let scratch_est =
        AttentionDeviceScratch::estimate_bytes(spec, ATTENTION_DEVICE_CHAIN_MAX_ROWS, ctx).unwrap();
    let mut model_kv = DeviceModelKvCache::new_for_context(&stream, spec, ctx).unwrap();
    let attn_scratch = AttentionDeviceScratch::new_for_context(
        &stream,
        spec,
        ATTENTION_DEVICE_CHAIN_MAX_ROWS,
        ctx,
    )
    .unwrap();
    assert_eq!(model_kv.num_bytes(), kv_est);
    assert_eq!(attn_scratch.num_bytes(), scratch_est);

    // 2. Ring wrap past KV_WINDOW=128 (300 rows) + CSA4 compressed rows (75) with zero growth.
    let csa4_layer = 2_usize;
    let mut dev_layer =
        DeviceLayerKvCache::new_for_context(&stream, spec, csa4_layer, 512).unwrap();
    let cap_before = dev_layer.cache.len();
    let idx_cap_before = dev_layer.indexer_kv_bf16.len();

    let mut host_serial = v4_state::V4SerialPersistentState::new_for_spec(spec, 300, 1).unwrap();
    // Verify `with_layer_mut` error message reports spec layer count (43), not Pro's 61.
    let oob_err = host_serial
        .with_layer_mut(spec.layers, |_| Ok(()))
        .unwrap_err()
        .to_string();
    assert!(
        oob_err.contains("0..43"),
        "expected layer range 0..43, got {oob_err}"
    );
    let tx_oob_err = host_serial
        .transaction(spec.layers, |_| Ok(()))
        .unwrap_err()
        .to_string();
    assert!(
        tx_oob_err.contains("0..43"),
        "expected transaction layer range 0..43, got {tx_oob_err}"
    );

    for pos in 0..300_usize {
        let row: Vec<u16> = (0..v4_state::Q_HEAD_DIM)
            .map(|c| 0x3c00_u16.wrapping_add(((pos * 7 + c) & 0x00ff) as u16))
            .collect();
        let row_dev = DeviceBuffer::from_host(&stream, &row).unwrap();
        dev_layer
            .append_kv_row_from_device(&stream, pos, &row_dev)
            .unwrap();
        host_serial
            .with_layer_mut(csa4_layer, |st| st.append_kv_row(pos, &row))
            .unwrap();
        if (pos + 1) % 4 == 0 {
            let comp_idx = pos / 4;
            let comp_row: Vec<u16> = (0..v4_state::Q_HEAD_DIM)
                .map(|c| 0x4000_u16.wrapping_add(((comp_idx * 13 + c) & 0x00ff) as u16))
                .collect();
            let idx_row: Vec<u16> = (0..128)
                .map(|c| 0x3800_u16.wrapping_add(((comp_idx * 5 + c) & 0x00ff) as u16))
                .collect();
            let comp_dev = DeviceBuffer::from_host(&stream, &comp_row).unwrap();
            let idx_dev = DeviceBuffer::from_host(&stream, &idx_row).unwrap();
            dev_layer
                .append_compressed_kv_row_from_device(&stream, comp_idx, &comp_dev)
                .unwrap();
            dev_layer
                .append_indexer_kv_row_from_device(&stream, comp_idx, &idx_dev)
                .unwrap();
            host_serial
                .with_layer_mut(csa4_layer, |st| {
                    st.append_compressed_kv_row(comp_idx, &comp_row)?;
                    st.append_indexer_kv_row(comp_idx, &idx_row)
                })
                .unwrap();
        }
    }
    stream.synchronize().unwrap();
    assert_eq!(
        dev_layer.cache.len(),
        cap_before,
        "preallocated 512-ctx cache must not grow during 300-token run"
    );
    assert_eq!(dev_layer.indexer_kv_bf16.len(), idx_cap_before);

    let host_expected = host_serial
        .layer(csa4_layer)
        .unwrap()
        .attention_cache_bf16();
    let gpu_actual = dev_layer.cache.to_host_vec(&stream).unwrap();
    assert_eq!(
        &gpu_actual[..host_expected.len()],
        &host_expected[..],
        "GPU ring-wrapped KV + CSA4 compressed KV diverged from host state at 300 tokens"
    );

    // 3. `DeviceModelKvCache` resident prefix match / dirty invalidation checks.
    let mut full_serial = v4_state::V4SerialPersistentState::new_for_spec(spec, 8, 1).unwrap();
    let row = vec![0x3c00_u16; v4_state::Q_HEAD_DIM];
    let row_dev = DeviceBuffer::from_host(&stream, &row).unwrap();
    for layer in 0..spec.layers {
        full_serial
            .with_layer_mut(layer, |st| {
                st.append_kv_row(0, &row)?;
                st.append_kv_row(1, &row)
            })
            .unwrap();
        let dl = model_kv.layer_mut(layer).unwrap();
        dl.append_kv_row_from_device(&stream, 0, &row_dev).unwrap();
        dl.append_kv_row_from_device(&stream, 1, &row_dev).unwrap();
    }
    stream.synchronize().unwrap();
    assert!(!model_kv.is_clean());
    assert!(!model_kv.matches_resident_prefix(&[10, 20], &full_serial));
    model_kv.mark_resident_clean(vec![10, 20]);
    assert!(model_kv.is_clean());
    assert_eq!(model_kv.resident_tokens(), &[10, 20]);
    assert!(model_kv.matches_resident_prefix(&[10, 20], &full_serial));
    assert!(!model_kv.matches_resident_prefix(&[10, 21], &full_serial));
    model_kv.mark_dirty();
    assert!(!model_kv.matches_resident_prefix(&[10, 20], &full_serial));
}

#[test]
fn module_a_prefix_kv_cache_byte_budget_eviction() {
    let spec = &v4_spec::FLASH_0731;
    let build_state = |rows: usize| {
        let mut st = v4_state::V4SerialPersistentState::new_for_spec(spec, rows.max(8), 1).unwrap();
        let row = vec![0x3c00_u16; v4_state::Q_HEAD_DIM];
        for layer in [0_usize, 2, 3] {
            st.with_layer_mut(layer, |l| {
                for pos in 0..rows {
                    l.append_kv_row(pos, &row)?;
                }
                Ok(())
            })
            .unwrap();
        }
        st
    };

    let s1 = build_state(4);
    let s2 = build_state(8);
    assert!(s1.heap_bytes() > 0);
    let entry_approx = s1.clone().heap_bytes() + 2 * std::mem::size_of::<i64>() + 4 * 2;

    // Disabled when max_bytes == 0.
    let mut disabled = PrefixKvCache::new_with_budget(0, 64);
    assert!(!disabled.is_enabled());
    disabled.insert(vec![1, 2], s1.clone(), vec![1_u16; 4]);
    assert_eq!(disabled.len(), 0);
    assert_eq!(disabled.used_bytes(), 0);

    // Oversized single entry (> max_bytes) is ignored without panicking.
    let mut tiny = PrefixKvCache::new_with_budget(entry_approx / 2, 64);
    tiny.insert(vec![1, 2], s1.clone(), vec![1_u16; 4]);
    assert_eq!(tiny.len(), 0);
    assert_eq!(tiny.used_bytes(), 0);

    // Budget sized for exactly 2 entries: inserting 3rd evicts LRU and keeps used_bytes <= max_bytes.
    let max_bytes = entry_approx * 2 + 128;
    let mut cache = PrefixKvCache::new_with_budget(max_bytes, 64);
    assert_eq!(cache.max_bytes(), max_bytes);
    cache.insert(vec![1, 2], s1.clone(), vec![0x1111_u16; 4]);
    let after_one = cache.used_bytes();
    assert!(after_one > 0 && after_one <= max_bytes);
    cache.insert(vec![3, 4], s2.clone(), vec![0x2222_u16; 4]);
    assert_eq!(cache.len(), 2);
    assert!(cache.used_bytes() <= max_bytes);

    // Touch `[1, 2]` so `[3, 4]` becomes LRU.
    let hit = cache.lookup(&[1, 2, 99]).unwrap();
    assert_eq!(hit.token_ids, vec![1, 2]);
    assert_eq!(hit.prefix_len, 2);
    assert_eq!(cache.hits(), 1);
    assert_eq!(cache.skipped_tokens_total(), 2);

    // Inserting `[5, 6]` must evict `[3, 4]` while retaining `[1, 2]`.
    cache.insert(vec![5, 6], s1.clone(), vec![0x3333_u16; 4]);
    assert_eq!(cache.len(), 2);
    assert!(cache.used_bytes() <= max_bytes);
    assert!(cache.lookup(&[3, 4]).is_none());
    assert!(cache.lookup(&[1, 2]).is_some());
    assert!(cache.lookup(&[5, 6]).is_some());

    // Replacing an existing key updates `used_bytes` cleanly without leaking.
    let before_replace = cache.used_bytes();
    cache.insert(vec![5, 6], s1.clone(), vec![0x4444_u16; 4]);
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.used_bytes(), before_replace);
}

#[test]
fn module_a_indexer_topk_parallel_bit_exact_and_fast() {
    fn reference_topk_all_cases(
        scores: &[f32],
        rows: usize,
        keys: usize,
        topk: usize,
        valid_keys: &[u32],
        offset: u32,
    ) -> Vec<i32> {
        let mut out = vec![-1_i32; rows * topk];
        for row in 0..rows {
            let valid = valid_keys[row] as usize;
            if valid == 0 || valid > keys {
                continue;
            }
            let row_scores = &scores[row * keys..row * keys + valid];
            if row_scores.iter().any(|s| !s.is_finite()) {
                continue;
            }
            let mut pairs: Vec<(f32, usize)> = row_scores
                .iter()
                .copied()
                .enumerate()
                .map(|(k, s)| (s, k))
                .collect();
            pairs.sort_by(|&(sa, ka), &(sb, kb)| {
                if sa > sb {
                    std::cmp::Ordering::Less
                } else if sa < sb {
                    std::cmp::Ordering::Greater
                } else {
                    ka.cmp(&kb)
                }
            });
            for (rank, &(_, key)) in pairs.iter().take(topk).enumerate() {
                out[row * topk + rank] = (offset as usize + key) as i32;
            }
        }
        out
    }

    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let module = kernels::load(&context).unwrap();

    let run_case = |label: &str,
                    scores_host: &[f32],
                    rows: usize,
                    keys: usize,
                    topk: usize,
                    valid_keys: &[u32],
                    offset: u32| {
        let expected = reference_topk_all_cases(scores_host, rows, keys, topk, valid_keys, offset);
        if valid_keys
            .iter()
            .all(|&v| (v as usize) >= topk && (v as usize) <= keys)
            && scores_host.iter().all(|s| s.is_finite())
        {
            let valid_usize: Vec<usize> = valid_keys.iter().map(|&v| v as usize).collect();
            let cpu_ref = v4_state::indexer_topk_cpu(
                scores_host,
                rows,
                keys,
                topk,
                &valid_usize,
                offset as i32,
            )
            .unwrap();
            assert_eq!(
                expected, cpu_ref,
                "local reference disagrees with indexer_topk_cpu on {label}"
            );
        }
        let scores_dev = DeviceBuffer::from_host(&stream, scores_host).unwrap();
        let valid_dev = DeviceBuffer::from_host(&stream, valid_keys).unwrap();
        let mut out_dev = DeviceBuffer::<i32>::zeroed(&stream, rows * topk).unwrap();
        unsafe {
            module
                .indexer_topk_v4_f32(
                    &stream,
                    indexer_topk_launch_config(rows).unwrap(),
                    &scores_dev,
                    &valid_dev,
                    &mut out_dev,
                    rows as u32,
                    keys as u32,
                    topk as u32,
                    offset,
                )
                .unwrap();
        }
        let actual = out_dev.to_host_vec(&stream).unwrap();
        assert_eq!(
            actual, expected,
            "GPU indexer_topk_v4_f32 mismatch on {label}"
        );
    };

    // Deterministic PRNG helper (xorshift64).
    let make_scores = |len: usize, seed: u64, mode: usize| -> Vec<f32> {
        let mut x = seed;
        (0..len)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                match mode {
                    0 => ((x as i32) as f32) * 1e-6, // pseudo-random
                    1 => i as f32 * 0.25, // strictly ascending (worst-case streaming merges)
                    2 => -(i as f32) * 0.25, // strictly descending
                    3 => {
                        if i % 2 == 0 {
                            -0.0_f32
                        } else {
                            0.0_f32
                        }
                    } // all +/-0.0 ties
                    4 => ((x % 7) as i32 - 3) as f32, // heavy duplicate ties
                    _ => 42.0_f32,        // all identical
                }
            })
            .collect()
    };

    // Single-row sweep across small, boundary, and large streaming key counts.
    for &(valid, keys, topk, mode) in &[
        (0_usize, 32_usize, 32_usize, 0_usize),
        (1, 32, 32, 0),
        (3, 32, 32, 3),
        (32, 32, 32, 4),
        (511, 512, 512, 0),
        (512, 512, 512, 4),
        (513, 513, 512, 1),
        (1_024, 1_024, 512, 3),
        (1_024, 1_024, 1_024, 4),
        (1_025, 1_025, 512, 1),
        (2_048, 2_048, 512, 0),
        (2_048, 2_048, 1_024, 1),
        (8_192, 8_192, 512, 0),
        (8_192, 8_192, 512, 1),
        (8_192, 8_192, 512, 3),
        (8_192, 8_192, 512, 4),
        (8_192, 8_192, 1_024, 0),
    ] {
        let scores = make_scores(
            keys,
            0x9e37_79b9_7f4a_7c15 ^ (keys as u64 + mode as u64),
            mode,
        );
        run_case(
            &format!("valid={valid} keys={keys} topk={topk} mode={mode}"),
            &scores,
            1,
            keys,
            topk,
            &[valid as u32],
            128,
        );
    }

    // Multi-row (rows = 3) with mixed valid counts, ties, and +/-0.0.
    let keys = 2_050;
    let mut multi_scores = Vec::with_capacity(3 * keys);
    multi_scores.extend(make_scores(keys, 11, 0));
    multi_scores.extend(make_scores(keys, 22, 1));
    multi_scores.extend(make_scores(keys, 33, 3));
    run_case(
        "multi_row_3_mixed",
        &multi_scores,
        3,
        keys,
        512,
        &[512, 2_049, 300],
        128,
    );

    // Non-finite handling: NaN, +inf, -inf in both <=1024 and >1024 paths must fill row with -1.
    for &(valid, keys, bad_idx, bad_val) in &[
        (32_usize, 32_usize, 17_usize, f32::NAN),
        (32, 32, 0, f32::NEG_INFINITY),
        (2_048, 2_048, 1_500, f32::INFINITY),
        (2_048, 2_048, 10, f32::NAN),
        (2_048, 2_048, 2_047, f32::NEG_INFINITY),
    ] {
        let mut s = make_scores(keys, 99, 0);
        s[bad_idx] = bad_val;
        run_case(
            &format!("nonfinite valid={valid} bad_idx={bad_idx}"),
            &s,
            1,
            keys,
            32,
            &[valid as u32],
            128,
        );
    }

    // valid > keys must fill with -1.
    let s = make_scores(64, 7, 0);
    run_case("valid_gt_keys", &s, 1, 64, 32, &[65], 128);

    // Performance check: keys=8192, topk=512 (32K context CSA/4) should run in sub-millisecond microseconds.
    let bench_keys = 8_192_usize;
    let bench_topk = 512_usize;
    let bench_scores = DeviceBuffer::from_host(&stream, &make_scores(bench_keys, 777, 0)).unwrap();
    let bench_valid = DeviceBuffer::from_host(&stream, &[bench_keys as u32]).unwrap();
    let mut bench_out = DeviceBuffer::<i32>::zeroed(&stream, bench_topk).unwrap();
    let cfg = indexer_topk_launch_config(1).unwrap();
    // Warmup
    for _ in 0..5 {
        unsafe {
            module
                .indexer_topk_v4_f32(
                    &stream,
                    cfg,
                    &bench_scores,
                    &bench_valid,
                    &mut bench_out,
                    1,
                    bench_keys as u32,
                    bench_topk as u32,
                    128,
                )
                .unwrap();
        }
    }
    stream.synchronize().unwrap();
    let iters = 100;
    let started = std::time::Instant::now();
    for _ in 0..iters {
        unsafe {
            module
                .indexer_topk_v4_f32(
                    &stream,
                    cfg,
                    &bench_scores,
                    &bench_valid,
                    &mut bench_out,
                    1,
                    bench_keys as u32,
                    bench_topk as u32,
                    128,
                )
                .unwrap();
        }
    }
    stream.synchronize().unwrap();
    let avg_us = started.elapsed().as_secs_f64() * 1e6 / iters as f64;
    eprintln!(
        "BENCH indexer_topk_v4_f32(keys={bench_keys}, topk={bench_topk}): avg={avg_us:.2} us/call"
    );
    assert!(
        avg_us < 2_000.0,
        "indexer_topk_v4_f32(8192, 512) too slow: {avg_us:.2} us"
    );
}

#[test]
fn module_c_p0_decode_fp4_nibble_and_e4m3fn_gpu_bit_exact() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let module = kernels::load(&context).unwrap();

    let mut fp4_dev = DeviceBuffer::<u32>::zeroed(&stream, 16).unwrap();
    let mut e4m3_dev = DeviceBuffer::<u32>::zeroed(&stream, 256).unwrap();
    unsafe {
        module
            .test_decode_fp4_e4m3_luts(
                &stream,
                LaunchConfig::for_num_elems(256),
                &mut fp4_dev,
                &mut e4m3_dev,
            )
            .unwrap();
    }
    let fp4_actual = fp4_dev.to_host_vec(&stream).unwrap();
    let e4m3_actual = e4m3_dev.to_host_vec(&stream).unwrap();

    // Exhaustive 16/16 bit-exact check against the original FP4 LUT (including nibble 8 == +0.0).
    const ORIG_FP4_LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    for nibble in 0..16_usize {
        assert_eq!(
            fp4_actual[nibble],
            ORIG_FP4_LUT[nibble].to_bits(),
            "decode_fp4_nibble mismatch at nibble={nibble}: got 0x{:08x}, expected 0x{:08x}",
            fp4_actual[nibble],
            ORIG_FP4_LUT[nibble].to_bits()
        );
    }
    assert_eq!(fp4_actual[0], 0x0000_0000);
    assert_eq!(fp4_actual[8], 0x0000_0000);

    // Exhaustive 256/256 bit-exact check against the original E4M3FN SUBNORMAL_BITS decoder.
    const ORIG_SUBNORMAL_BITS: [u32; 8] = [
        0x0000_0000,
        0x3b00_0000,
        0x3b80_0000,
        0x3bc0_0000,
        0x3c00_0000,
        0x3c20_0000,
        0x3c40_0000,
        0x3c60_0000,
    ];
    for bits in 0..256_u32 {
        let b = bits as u8;
        let sign = ((b & 0x80) as u32) << 24;
        let mag = b & 0x7f;
        if mag == 0x7f {
            assert!(
                f32::from_bits(e4m3_actual[bits as usize]).is_nan(),
                "decode_e4m3fn(0x{b:02x}) must be NaN"
            );
            continue;
        }
        let exp = (mag >> 3) as u32;
        let mant = (mag & 7) as u32;
        let expected_bits = if exp == 0 {
            sign | ORIG_SUBNORMAL_BITS[mant as usize]
        } else {
            sign | ((exp + 120) << 23) | (mant << 20)
        };
        assert_eq!(
            e4m3_actual[bits as usize], expected_bits,
            "decode_e4m3fn mismatch at bits=0x{b:02x}: got 0x{:08x}, expected 0x{expected_bits:08x}",
            e4m3_actual[bits as usize]
        );
    }
    assert_eq!(e4m3_actual[0x00], 0x0000_0000);
    assert_eq!(e4m3_actual[0x80], 0x8000_0000);
}

#[test]
fn module_c_p2_mhc_sinkhorn_block_parallel_matches_scalar_bit_exact() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let module = kernels::load(&context).unwrap();

    let rows = 2_usize;
    let h = 4_096_usize;
    let mut seed = 0x55aa_1234_9876_fedc_u64;
    let mut next_f32 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed as i32) as f32) * 1e-9
    };
    let input_host: Vec<u16> = (0..rows * v4_state::HC * h)
        .map(|_| v4_router::f32_to_bf16_rne(next_f32()))
        .collect();
    let mixes_host: Vec<f32> = (0..rows * v4_state::MIX).map(|_| next_f32()).collect();
    let scale_host = vec![0.15_f32, 0.25, 0.35];
    let base_host: Vec<f32> = (0..v4_state::MIX)
        .map(|i| (i as f32) * 0.03 - 0.3)
        .collect();

    let input_dev = DeviceBuffer::from_host(&stream, &input_host).unwrap();
    let mixes_dev = DeviceBuffer::from_host(&stream, &mixes_host).unwrap();
    let scale_dev = DeviceBuffer::from_host(&stream, &scale_host).unwrap();
    let base_dev = DeviceBuffer::from_host(&stream, &base_host).unwrap();

    let mut pre_a = DeviceBuffer::<f32>::zeroed(&stream, rows * v4_state::HC).unwrap();
    let mut post_a = DeviceBuffer::<f32>::zeroed(&stream, rows * v4_state::HC).unwrap();
    let mut comb_a =
        DeviceBuffer::<f32>::zeroed(&stream, rows * v4_state::HC * v4_state::HC).unwrap();
    let mut col_a = DeviceBuffer::<u16>::zeroed(&stream, rows * h).unwrap();
    let mut trace_a =
        DeviceBuffer::<f32>::zeroed(&stream, rows * 41 * v4_state::HC * v4_state::HC).unwrap();

    let mut pre_b = DeviceBuffer::<f32>::zeroed(&stream, rows * v4_state::HC).unwrap();
    let mut post_b = DeviceBuffer::<f32>::zeroed(&stream, rows * v4_state::HC).unwrap();
    let mut comb_b =
        DeviceBuffer::<f32>::zeroed(&stream, rows * v4_state::HC * v4_state::HC).unwrap();
    let mut col_b = DeviceBuffer::<u16>::zeroed(&stream, rows * h).unwrap();
    let mut trace_b =
        DeviceBuffer::<f32>::zeroed(&stream, rows * 41 * v4_state::HC * v4_state::HC).unwrap();

    unsafe {
        module
            .mhc_sinkhorn_v4_bf16(
                &stream,
                LaunchConfig::for_num_elems(rows as u32),
                &input_dev,
                &mixes_dev,
                &scale_dev,
                &base_dev,
                &mut pre_a,
                &mut post_a,
                &mut comb_a,
                &mut col_a,
                &mut trace_a,
            )
            .unwrap();
        module
            .mhc_sinkhorn_block_v4_bf16(
                &stream,
                LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                &input_dev,
                &mixes_dev,
                &scale_dev,
                &base_dev,
                &mut pre_b,
                &mut post_b,
                &mut comb_b,
                &mut col_b,
                &mut trace_b,
            )
            .unwrap();
    }

    assert_eq!(
        pre_a
            .to_host_vec(&stream)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        pre_b
            .to_host_vec(&stream)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
    );
    assert_eq!(
        post_a
            .to_host_vec(&stream)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        post_b
            .to_host_vec(&stream)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
    );
    assert_eq!(
        comb_a
            .to_host_vec(&stream)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        comb_b
            .to_host_vec(&stream)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
    );
    assert_eq!(
        col_a.to_host_vec(&stream).unwrap(),
        col_b.to_host_vec(&stream).unwrap()
    );
    assert_eq!(
        trace_a
            .to_host_vec(&stream)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        trace_b
            .to_host_vec(&stream)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
    );
}

#[test]
fn p0_incremental_token_decoder_multibyte_utf8_emoji_and_o1_window() {
    // Byte-level BPE style mock tokenizer where tokens map to raw UTF-8 byte fragments.
    let vocab: Vec<&[u8]> = vec![
        b"Hello",            // 0
        b" ",                // 1
        b"world",            // 2
        b"!",                // 3
        &[0xE4],             // 4: byte 1/3 of '你' (E4 BD A0)
        &[0xBD, 0xA0],       // 5: bytes 2..3 of '你'
        &[0xE5, 0xA5],       // 6: bytes 1..2 of '好' (E5 A5 BD)
        &[0xBD],             // 7: byte 3/3 of '好'
        &[0xE4, 0xB8, 0x96], // 8: full '世'
        &[0xE7],             // 9: byte 1/3 of '界' (E7 95 8C)
        &[0x95],             // 10: byte 2/3 of '界'
        &[0x8C],             // 11: byte 3/3 of '界'
        &[0xF0, 0x9F],       // 12: bytes 1..2 of '🚀' (F0 9F 9A 80)
        &[0x9A],             // 13: byte 3/4 of '🚀'
        &[0x80, 0xF0],       // 14: byte 4/4 of '🚀' + byte 1/4 of '🎉' (F0 9F 8E 89)
        &[0x9F, 0x8E],       // 15: bytes 2..3 of '🎉'
        &[0x89],             // 16: byte 4/4 of '🎉'
        &[0xFF],             // 17: stray invalid UTF-8 byte
    ];
    let decode_bytes = |ids: &[i64]| -> Result<String, &'static str> {
        let mut raw = Vec::new();
        for &id in ids {
            raw.extend_from_slice(vocab[id as usize]);
        }
        Ok(String::from_utf8_lossy(&raw).into_owned())
    };

    // 1. Multi-byte Chinese + 4-byte overlapping emoji split across 2..4 tokens.
    let seq = [0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 3];
    let mut dec = IncrementalTokenDecoder::new();
    let mut chunks = Vec::new();
    for &id in &seq {
        let delta = dec.push(id, decode_bytes).unwrap();
        assert!(
            !delta.contains('\u{FFFD}'),
            "incomplete UTF-8 must be held until valid codepoint completes; got {delta:?}"
        );
        chunks.push(delta);
    }
    let tail = dec.flush(decode_bytes).unwrap();
    assert!(tail.is_empty());
    let streamed: String = chunks.concat();
    let full = decode_bytes(&seq).unwrap();
    assert_eq!(streamed, "Hello 你好世界🚀🎉!");
    assert_eq!(streamed, full);

    // 2. Truncated multi-byte sequence flushed at EOS / max_tokens boundary.
    let truncated = [0, 1, 4, 5, 6]; // "Hello 你" + incomplete first 2 bytes of '好'
    let mut dec_trunc = IncrementalTokenDecoder::new();
    let mut streamed_trunc = String::new();
    for &id in &truncated {
        streamed_trunc.push_str(&dec_trunc.push(id, decode_bytes).unwrap());
    }
    assert_eq!(streamed_trunc, "Hello 你");
    streamed_trunc.push_str(&dec_trunc.flush(decode_bytes).unwrap());
    assert_eq!(streamed_trunc, decode_bytes(&truncated).unwrap());

    // 3. Stray invalid byte mid-stream does not duplicate history or stall subsequent text.
    let with_stray = [0, 17, 3];
    let mut dec_stray = IncrementalTokenDecoder::new();
    let mut streamed_stray = String::new();
    for &id in &with_stray {
        streamed_stray.push_str(&dec_stray.push(id, decode_bytes).unwrap());
    }
    streamed_stray.push_str(&dec_stray.flush(decode_bytes).unwrap());
    assert_eq!(streamed_stray, "Hello\u{FFFD}!");
    assert_eq!(streamed_stray, decode_bytes(&with_stray).unwrap());

    // 4. Context-sensitive SentencePiece-like tokenizer (strips leading space at index 0).
    let sp_vocab = ["▁Hello", "▁world", "▁again"];
    let decode_sp = |ids: &[i64]| -> Result<String, &'static str> {
        let mut s = String::new();
        for &id in ids {
            s.push_str(sp_vocab[id as usize]);
        }
        let s = s.replace('▁', " ");
        Ok(s.strip_prefix(' ').unwrap_or(&s).to_owned())
    };
    let mut dec_sp = IncrementalTokenDecoder::new();
    let mut out_sp = String::new();
    for id in [0, 1, 2] {
        out_sp.push_str(&dec_sp.push(id, decode_sp).unwrap());
    }
    out_sp.push_str(&dec_sp.flush(decode_sp).unwrap());
    assert_eq!(out_sp, "Hello world again");

    // 5. O(1) bounded sliding window over 1,000 mixed ASCII + split-Chinese tokens.
    let pattern = [0_i64, 1, 4, 5, 12, 13, 14, 15, 16, 2];
    let mut long_ids = Vec::with_capacity(1_000);
    let mut dec_long = IncrementalTokenDecoder::new();
    let mut out_long = String::new();
    let mut max_window = 0_usize;
    for i in 0..1_000 {
        let id = pattern[i % pattern.len()];
        long_ids.push(id);
        out_long.push_str(&dec_long.push(id, decode_bytes).unwrap());
        max_window = max_window.max(dec_long.window_len());
    }
    out_long.push_str(&dec_long.flush(decode_bytes).unwrap());
    assert_eq!(out_long, decode_bytes(&long_ids).unwrap());
    assert!(
        max_window <= 8,
        "sliding window must remain O(1) bounded, saw max_window={max_window}"
    );
}

#[test]
fn p0_batched_ffn_scratch_reserve_accounts_for_small_chunks() {
    let spec = &v4_spec::FLASH_0731;
    let mib = 1024 * 1024;

    // When ineligible, no batched FFN reserve is required.
    assert_eq!(batched_ffn_remaining_reserve_bytes(spec, None, false), 0);
    assert_eq!(batched_ffn_remaining_reserve_bytes(spec, Some(2), false), 0);

    // Unallocated scratch reserves the full 80 MiB peak.
    let unallocated = batched_ffn_remaining_reserve_bytes(spec, None, true);
    assert_eq!(unallocated, BATCHED_FFN_RESERVE_BYTES);

    // Regression: a small chunk (chunk = 2, ~5 MiB) MUST NOT zero out the reserve!
    let after_chunk2 = batched_ffn_remaining_reserve_bytes(spec, Some(2), true);
    assert!(
        after_chunk2 > 70 * mib,
        "chunk=2 must retain >70 MiB reserve for future chunk=128 growth, got {after_chunk2}"
    );
    let after_chunk32 = batched_ffn_remaining_reserve_bytes(spec, Some(32), true);
    let after_chunk64 = batched_ffn_remaining_reserve_bytes(spec, Some(64), true);
    let after_chunk128 =
        batched_ffn_remaining_reserve_bytes(spec, Some(MAX_BATCHED_PREFILL_CHUNK), true);
    assert!(unallocated > after_chunk2);
    assert!(after_chunk2 > after_chunk32);
    assert!(after_chunk32 > after_chunk64);
    assert!(after_chunk64 > after_chunk128);
    assert_eq!(after_chunk128, 0);
}

#[test]
fn p0_flash_vram_budget_unifies_headroom_and_enforces_min_kv_window() {
    use std::ffi::OsStr;

    let spec = &v4_spec::FLASH_0731;
    let mib = 1024 * 1024;
    let gib = 1024 * mib;

    // Runtime scratch estimate must reflect real post-plan GPU allocations (>= 384 MiB).
    assert!(
        FLASH_RUNTIME_SCRATCH_ESTIMATE_BYTES >= 384 * mib,
        "FLASH_RUNTIME_SCRATCH_ESTIMATE_BYTES too small: {FLASH_RUNTIME_SCRATCH_ESTIMATE_BYTES}"
    );

    // Changing COLIBRI_V4_VRAM_HEADROOM_MIB consistently changes BOTH
    // `FlashVramBudget::plan` and `clamp_resident_budget_with_existing_and_headroom`.
    let h_512 = parse_v4_vram_headroom_mib(Some(OsStr::new("512"))) * mib;
    let h_2048 = parse_v4_vram_headroom_mib(Some(OsStr::new("2048"))) * mib;
    assert_eq!(h_512, 512 * mib);
    assert_eq!(h_2048, 2 * gib);

    let budget_512 = FlashVramBudget::plan(
        spec,
        16 * gib,
        7 * gib,
        gib,
        FLASH_RUNTIME_SCRATCH_ESTIMATE_BYTES,
        h_512,
        8_192,
        None,
    )
    .unwrap();
    let budget_2048 = FlashVramBudget::plan(
        spec,
        16 * gib,
        7 * gib,
        gib,
        FLASH_RUNTIME_SCRATCH_ESTIMATE_BYTES,
        h_2048,
        8_192,
        None,
    )
    .unwrap();
    assert_eq!(
        budget_512.available_for_vram_expert_cache_bytes
            - budget_2048.available_for_vram_expert_cache_bytes,
        h_2048 - h_512
    );

    // Fixed-weight residency clamping honors the exact same headroom value.
    let res_512 = clamp_resident_budget_with_existing_and_headroom(10 * gib, 0, 6 * gib, h_512);
    let res_2048 = clamp_resident_budget_with_existing_and_headroom(10 * gib, 0, 6 * gib, h_2048);
    assert_eq!(res_512, 6 * gib - h_512);
    assert_eq!(res_2048, 6 * gib - h_2048);
    assert_eq!(res_512 - res_2048, h_2048 - h_512);

    // Hard floor: when raw available VRAM cannot even fit runtime_scratch + min KV_WINDOW=128,
    // `FlashVramBudget::plan` returns a clear error instead of silently proceeding to OOM.
    let oom_err = FlashVramBudget::plan(
        spec,
        128 * mib,
        0,
        0,
        FLASH_RUNTIME_SCRATCH_ESTIMATE_BYTES,
        0,
        8_192,
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(
        oom_err.contains("insufficient VRAM") && oom_err.contains("KV_WINDOW=128"),
        "expected clear KV_WINDOW VRAM error, got: {oom_err}"
    );
}

#[test]
fn p0_honest_physical_nvme_routed_read_accounting() {
    let expert_bytes = 13_369_344_usize;
    // 4 logical VRAM misses consumed: 2 from prefetch hits + 2 direct disk reads.
    // Prefetcher physically read 3 experts (2 hits + 1 wasted).
    let physical = B2Physical {
        routed_source_bytes: 4 * expert_bytes,
        ..B2Physical::default()
    };
    let prefetch_delta = ExpertPrefetchStats {
        issued: 3,
        completed: 3,
        hits: 2,
        wasted: 1,
        bytes_saved: 2 * expert_bytes,
        physical_read_bytes: (3 * expert_bytes) as u64,
        ..ExpertPrefetchStats::default()
    };
    // True physical NVMe reads = 2 direct + 3 prefetch = 5 experts (no double-counting hits!).
    assert_eq!(
        physical.total_physical_routed_read_bytes(Some(prefetch_delta)),
        (5 * expert_bytes) as u64
    );
    let json = physical.json_with_prefetch(Some(prefetch_delta));
    assert_eq!(json["routed_source_bytes"], 4 * expert_bytes);
    assert_eq!(json["prefetch_physical_read_bytes"], 3 * expert_bytes);
    assert_eq!(json["total_physical_routed_read_bytes"], 5 * expert_bytes);
    // With prefetch off (None), physical equals logical.
    assert_eq!(
        physical.total_physical_routed_read_bytes(None),
        (4 * expert_bytes) as u64
    );
}

// =========================================================================
// P0 Guardrails: 5-Class Adversarial Numerical Inputs + PAGE_POISON Slot Tests
// =========================================================================

const PAGE_POISON_F32: f32 = 100.0;
const PAGE_POISON_BF16: u16 = 0x42c8; // exact BF16 encoding of +100.0f32

#[derive(Clone, Copy, Debug)]
enum AdversarialClass {
    NearMax,
    NearZero,
    MixedScale,
    AllZeros,
    AllSame,
}

impl AdversarialClass {
    const ALL: [Self; 5] = [
        Self::NearMax,
        Self::NearZero,
        Self::MixedScale,
        Self::AllZeros,
        Self::AllSame,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::NearMax => "near_max",
            Self::NearZero => "near_zero",
            Self::MixedScale => "mixed_scale",
            Self::AllZeros => "all_zeros",
            Self::AllSame => "all_same",
        }
    }
}

fn adversarial_base_unit(seed: u64, index: usize) -> f32 {
    let mut x = seed.wrapping_add((index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        ^ 0xbf58_476d_1ce4_e5b9;
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    // Map deterministically into [-1.0, 1.0] avoiding exact 0 so scaling is non-trivial.
    let bucket = ((x % 250) as i32) - 125;
    let nonzero = if bucket == 0 { 1 } else { bucket };
    (nonzero as f32) / 125.0_f32
}

fn adversarial_value_f32(class: AdversarialClass, near_max_scale: f32, seed: u64, i: usize) -> f32 {
    let base = adversarial_base_unit(seed, i);
    match class {
        AdversarialClass::NearMax => base * near_max_scale,
        AdversarialClass::NearZero => base * 1e-6_f32,
        AdversarialClass::MixedScale => {
            let scale = if (i ^ (i >> 3) ^ (seed as usize)) & 1 == 0 {
                1e3_f32
            } else {
                1e-3_f32
            };
            base * scale
        }
        AdversarialClass::AllZeros => 0.0_f32,
        AdversarialClass::AllSame => 0.5_f32,
    }
}

fn adversarial_vec_f32(
    class: AdversarialClass,
    len: usize,
    near_max_scale: f32,
    seed: u64,
) -> Vec<f32> {
    (0..len)
        .map(|i| adversarial_value_f32(class, near_max_scale, seed, i))
        .collect()
}

fn adversarial_vec_bf16(
    class: AdversarialClass,
    len: usize,
    near_max_scale: f32,
    seed: u64,
) -> Vec<u16> {
    (0..len)
        .map(|i| v4_router::f32_to_bf16_rne(adversarial_value_f32(class, near_max_scale, seed, i)))
        .collect()
}

fn bf16_ulp_distance(left: u16, right: u16) -> u16 {
    let ordered = |bits: u16| -> u16 {
        let mag = bits & 0x7fff;
        if (bits & 0x8000) == 0 {
            0x8000_u16.wrapping_add(mag)
        } else {
            0x8000_u16.wrapping_sub(mag)
        }
    };
    ordered(left).abs_diff(ordered(right))
}

fn ref_decode_e8m0fnu(bits: u8) -> f32 {
    match bits {
        0 => f32::from_bits(1 << 22),
        255 => f32::NAN,
        exponent => f32::from_bits((exponent as u32) << 23),
    }
}

fn ref_decode_fp4_nibble(nibble: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nibble & 0x0f) as usize]
}

fn ref_fp4_block32_row(
    fp8_row: &[u8],
    act_scales_row: &[u8],
    packed_weights: &[u8],
    w_scales: &[u8],
    in_features: usize,
    out_features: usize,
) -> Vec<u16> {
    let act_blocks = in_features / 128;
    let mut out = vec![0_u16; out_features];
    for output_row in 0..out_features {
        let packed_row = output_row * (in_features / 2);
        let scale_row = output_row * (in_features / 32);
        let mut acc = 0.0_f32;
        for act_block in 0..act_blocks {
            let act_scale = ref_decode_e8m0fnu(act_scales_row[act_block]);
            for sub in 0..4_usize {
                // Match the 8-lane butterfly tree in `reduce_fp4_block32_x4`:
                // 8 lanes own 4 contiguous elements each; xor 4/2/1 then (p0+p2)+(p1+p3).
                let mut lanes = [[0.0_f32; 4]; 8];
                for lane in 0..8_usize {
                    let col_base = act_block * 128 + sub * 32 + lane * 4;
                    let pk_base = packed_row + act_block * 64 + sub * 16 + lane * 2;
                    let b0 = packed_weights[pk_base];
                    let b1 = packed_weights[pk_base + 1];
                    let ws = [
                        ref_decode_fp4_nibble(b0 & 0x0f),
                        ref_decode_fp4_nibble(b0 >> 4),
                        ref_decode_fp4_nibble(b1 & 0x0f),
                        ref_decode_fp4_nibble(b1 >> 4),
                    ];
                    for c in 0..4_usize {
                        lanes[lane][c] = ref_decode_e4m3fn(fp8_row[col_base + c]) * ws[c];
                    }
                }
                let mut p = [0.0_f32; 4];
                for c in 0..4_usize {
                    let a0 = lanes[0][c] + lanes[4][c];
                    let a1 = lanes[1][c] + lanes[5][c];
                    let a2 = lanes[2][c] + lanes[6][c];
                    let a3 = lanes[3][c] + lanes[7][c];
                    p[c] = (a0 + a2) + (a1 + a3);
                }
                let block_dot = (p[0] + p[2]) + (p[1] + p[3]);
                let w_scale = ref_decode_e8m0fnu(w_scales[scale_row + act_block * 4 + sub]);
                acc += block_dot * act_scale * w_scale;
            }
        }
        out[output_row] = v4_router::f32_to_bf16_rne(acc);
    }
    out
}

fn ref_mhc_sinkhorn_row(
    input: &[u16],
    mixes: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    h: usize,
) -> ([f32; 4], [f32; 4], [f32; 16], Vec<u16>) {
    const EPS: f32 = 1e-6;
    let mut pre = [0.0_f32; 4];
    let mut post = [0.0_f32; 4];
    for i in 0..4 {
        pre[i] = 1.0 / (1.0 + libm::expf(-(mixes[i] * hc_scale[0] + hc_base[i]))) + EPS;
        post[i] = 2.0 / (1.0 + libm::expf(-(mixes[4 + i] * hc_scale[1] + hc_base[4 + i])));
    }
    let mut comb = [0.0_f32; 16];
    for i in 0..4 {
        let mut max = f32::NEG_INFINITY;
        for j in 0..4 {
            let v = mixes[8 + i * 4 + j] * hc_scale[2] + hc_base[8 + i * 4 + j];
            comb[i * 4 + j] = v;
            max = max.max(v);
        }
        let mut vals = [0.0_f32; 4];
        for j in 0..4 {
            let e = libm::expf(comb[i * 4 + j] - max);
            comb[i * 4 + j] = e;
            vals[j] = e;
        }
        let sum = tilelang_sum4!(vals[0], vals[1], vals[2], vals[3]);
        for j in 0..4 {
            comb[i * 4 + j] = comb[i * 4 + j] / sum + EPS;
        }
    }
    for step in 0..20 {
        for j in 0..4 {
            let sum = tilelang_sum4!(comb[j], comb[4 + j], comb[8 + j], comb[12 + j]);
            for i in 0..4 {
                comb[i * 4 + j] /= sum + EPS;
            }
        }
        if step != 19 {
            for i in 0..4 {
                let sum = tilelang_sum4!(
                    comb[i * 4],
                    comb[i * 4 + 1],
                    comb[i * 4 + 2],
                    comb[i * 4 + 3]
                );
                for j in 0..4 {
                    comb[i * 4 + j] /= sum + EPS;
                }
            }
        }
    }
    let mut collapsed = vec![0_u16; h];
    for col in 0..h {
        let lanes = [
            input[col],
            input[h + col],
            input[2 * h + col],
            input[3 * h + col],
        ];
        let (_, _, _, val) = flash_hc_serial_sum4(pre, lanes);
        collapsed[col] = v4_router::f32_to_bf16_rne(val);
    }
    (pre, post, comb, collapsed)
}

#[test]
fn p0_adversarial_fp4_block32_five_classes() {
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");

    let in_features = 256_usize;
    let out_features = 32_usize;
    let act_blocks = in_features / 128;
    let active_rows = 5_usize; // crosses 4-row tile + 1-row tail
    let cap_rows = 8_usize; // trailing rows 5..8 will hold PAGE_POISON

    let packed: Vec<u8> = (0..out_features * in_features / 2)
        .map(|i| ((i.wrapping_mul(73).wrapping_add(19)) & 0xff) as u8)
        .collect();
    let w_scales: Vec<u8> = (0..out_features * in_features / 32)
        .map(|i| 122 + (i % 9) as u8) // 2^-5 .. 2^3, keeps 1e30 activations finite in FP32/BF16
        .collect();
    let packed_dev = DeviceBuffer::from_host(&stream, &packed).unwrap();
    let w_scales_dev = DeviceBuffer::from_host(&stream, &w_scales).unwrap();

    for class in AdversarialClass::ALL {
        // Use 1e30 for near_max (matching autokernel Stage 3 for BF16); with w_scale <= 8,
        // outputs stay strictly finite in BF16 (~1e33 < 3.39e38).
        let input_active = adversarial_vec_bf16(
            class,
            active_rows * in_features,
            1e30_f32,
            0x101 ^ (class as u64),
        );
        let in_dev = DeviceBuffer::from_host(&stream, &input_active).unwrap();
        let mut fp8_dev = DeviceBuffer::<u8>::zeroed(&stream, input_active.len()).unwrap();
        let mut sc_dev = DeviceBuffer::<u8>::zeroed(&stream, active_rows * act_blocks).unwrap();
        launch_v4_activation_quantize_raw(&module, &stream, &in_dev, &mut fp8_dev, &mut sc_dev)
            .unwrap();
        let fp8_host = fp8_dev.to_host_vec(&stream).unwrap();
        let sc_host = sc_dev.to_host_vec(&stream).unwrap();

        // Activation quantizer must never emit E4M3FN NaN (0x7f/0xff) or E8M0 NaN (0xff).
        assert!(
            fp8_host.iter().all(|&b| (b & 0x7f) != 0x7f),
            "fp4 quantizer emitted E4M3FN NaN on class={}",
            class.name()
        );
        assert!(
            sc_host.iter().all(|&s| s != 0xff),
            "fp4 quantizer emitted E8M0 NaN scale on class={}",
            class.name()
        );

        // Single-row GPU truth + CPU reference comparison.
        let mut single_all = Vec::with_capacity(active_rows * out_features);
        for row in 0..active_rows {
            let row_fp8 = &fp8_host[row * in_features..(row + 1) * in_features];
            let row_sc = &sc_host[row * act_blocks..(row + 1) * act_blocks];
            let cpu_ref = ref_fp4_block32_row(
                row_fp8,
                row_sc,
                &packed,
                &w_scales,
                in_features,
                out_features,
            );
            let r_fp8 = DeviceBuffer::from_host(&stream, row_fp8).unwrap();
            let r_sc = DeviceBuffer::from_host(&stream, row_sc).unwrap();
            let mut r_out = DeviceBuffer::<u16>::zeroed(&stream, out_features).unwrap();
            launch_v4_fp4_matvec_block32(
                &module,
                &stream,
                &r_fp8,
                &r_sc,
                &packed_dev,
                &w_scales_dev,
                &mut r_out,
                1,
                out_features,
                in_features,
            )
            .unwrap();
            let gpu_row = r_out.to_host_vec(&stream).unwrap();
            for col in 0..out_features {
                let got_f = v4_router::bf16_to_f32(gpu_row[col]);
                let exp_f = v4_router::bf16_to_f32(cpu_ref[col]);
                assert!(
                    got_f.is_finite(),
                    "FP4 block32 produced non-finite {got_f} on class={} row={row} col={col}",
                    class.name()
                );
                if matches!(class, AdversarialClass::AllZeros) {
                    assert_eq!(
                        gpu_row[col] & 0x7fff,
                        0,
                        "FP4 block32 all_zeros produced non-zero 0x{:04x} at row={row} col={col}",
                        gpu_row[col]
                    );
                } else {
                    let ulp = bf16_ulp_distance(gpu_row[col], cpu_ref[col]);
                    assert!(
                        ulp <= 1,
                        "FP4 block32 drift on class={} row={row} col={col}: got={got_f} (0x{:04x}) exp={exp_f} (0x{:04x}) ulp={ulp}",
                        class.name(),
                        gpu_row[col],
                        cpu_ref[col]
                    );
                }
            }
            single_all.extend(gpu_row);
        }

        // Batched `matvec_v4_fp4_block32` must match single-row 100% bit-exact.
        let mut batched_out =
            DeviceBuffer::<u16>::zeroed(&stream, active_rows * out_features).unwrap();
        launch_v4_fp4_matvec_block32_batched(
            &module,
            &stream,
            &fp8_dev,
            &sc_dev,
            &packed_dev,
            &w_scales_dev,
            &mut batched_out,
            active_rows,
            out_features,
            in_features,
        )
        .unwrap();
        assert_eq!(
            batched_out.to_host_vec(&stream).unwrap(),
            single_all,
            "batched FP4 block32 drifted from single-row on class={}",
            class.name()
        );

        // Capacity-aware `matvec_v4_fp4_block32_rows`: park finite poison in rows 5..8
        // and verify active rows 0..5 match single-row bit-exact while trailing output slots stay untouched.
        let mut cap_fp8 = vec![0x7e_u8; cap_rows * in_features]; // +448.0 E4M3FN poison
        cap_fp8[..fp8_host.len()].copy_from_slice(&fp8_host);
        let mut cap_sc = vec![140_u8; cap_rows * act_blocks]; // 2^13 scale poison
        cap_sc[..sc_host.len()].copy_from_slice(&sc_host);
        let cap_fp8_dev = DeviceBuffer::from_host(&stream, &cap_fp8).unwrap();
        let cap_sc_dev = DeviceBuffer::from_host(&stream, &cap_sc).unwrap();
        let sentinel_out = vec![PAGE_POISON_BF16; cap_rows * out_features];
        let mut cap_out_dev = DeviceBuffer::from_host(&stream, &sentinel_out).unwrap();
        let threads = (active_rows.div_ceil(4) * out_features * 32) as u32;
        unsafe {
            module
                .matvec_v4_fp4_block32_rows(
                    &stream,
                    LaunchConfig::for_num_elems(threads),
                    &cap_fp8_dev,
                    &cap_sc_dev,
                    &packed_dev,
                    &w_scales_dev,
                    &mut cap_out_dev,
                    active_rows as u32,
                    in_features as u32,
                    out_features as u32,
                )
                .unwrap();
        }
        let cap_got = cap_out_dev.to_host_vec(&stream).unwrap();
        assert_eq!(
            &cap_got[..active_rows * out_features],
            &single_all[..],
            "capacity-aware FP4 block32_rows drifted on class={}",
            class.name()
        );
        assert!(
            cap_got[active_rows * out_features..]
                .iter()
                .all(|&b| b == PAGE_POISON_BF16),
            "matvec_v4_fp4_block32_rows wrote past active_rows on class={}",
            class.name()
        );
    }
}

#[test]
fn p0_adversarial_rmsnorm_learned_five_classes() {
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");

    let width = 4_096_usize;
    let norm_host: Vec<u16> = (0..width)
        .map(|i| v4_router::f32_to_bf16_rne(0.5 + ((i % 19) as f32) * 0.0625))
        .collect();
    let norm_dev = DeviceBuffer::from_host(&stream, &norm_host).unwrap();

    // Test all 5 adversarial classes with finite-square near_max (1e16 so x^2 * 4096 < f32::MAX)
    // PLUS extreme near_max (1e30 where x^2 overflows to +Inf and __nv_rsqrtf(+Inf) == 0.0).
    for (label, input_host) in AdversarialClass::ALL
        .into_iter()
        .map(|class| {
            (
                class.name().to_owned(),
                adversarial_vec_bf16(class, width, 1e16_f32, 0x202 ^ (class as u64)),
            )
        })
        .chain(std::iter::once((
            "near_max_1e30_inf_square".to_owned(),
            adversarial_vec_bf16(AdversarialClass::NearMax, width, 1e30_f32, 0x299),
        )))
    {
        // 1. Generic learned `rmsnorm_v4_bf16` vs CPU `rmsnorm_bf16_width`.
        let cpu_generic = v4_router::rmsnorm_bf16_width(&input_host, &norm_host, width).unwrap();
        let gpu_generic = step_l0_rmsnorm(&module, &stream, &input_host, &norm_dev, width).unwrap();

        // 2. Production Flash-0731 4096-wide `rmsnorm_flash_learned_4096_bf16` vs host tree.
        let in_dev = DeviceBuffer::from_host(&stream, &input_host).unwrap();
        let mut flash_out = DeviceBuffer::<u16>::zeroed(&stream, width).unwrap();
        let mut trace_dev = DeviceBuffer::<f32>::zeroed(&stream, 3).unwrap();
        step_flash_learned_rmsnorm_4096_device_into(
            &module,
            &stream,
            &in_dev,
            &norm_dev,
            &mut flash_out,
            &mut trace_dev,
        )
        .unwrap();
        let gpu_flash = flash_out.to_host_vec(&stream).unwrap();
        let trace = trace_dev.to_host_vec(&stream).unwrap();
        let (_, _, cpu_flash_inv) = flash_pytorch_210_rmsnorm_tree(&input_host);
        let cpu_flash: Vec<u16> = input_host
            .iter()
            .zip(&norm_host)
            .map(|(&x, &w)| {
                v4_router::f32_to_bf16_rne(
                    v4_router::bf16_to_f32(x) * cpu_flash_inv * v4_router::bf16_to_f32(w),
                )
            })
            .collect();

        assert!(
            !trace.iter().any(|v| v.is_nan()),
            "Flash RMSNorm trace emitted NaN on {label}: {trace:?}"
        );
        assert!(
            trace[2].is_finite(),
            "Flash RMSNorm inv_rms must stay finite on {label}, got {}",
            trace[2]
        );

        for i in 0..width {
            let g_val = v4_router::bf16_to_f32(gpu_generic[i]);
            let f_val = v4_router::bf16_to_f32(gpu_flash[i]);
            assert!(
                g_val.is_finite(),
                "rmsnorm_v4_bf16 emitted non-finite {g_val} (0x{:04x}) on {label} col={i}",
                gpu_generic[i]
            );
            assert!(
                f_val.is_finite(),
                "rmsnorm_flash_learned_4096_bf16 emitted non-finite {f_val} (0x{:04x}) on {label} col={i}",
                gpu_flash[i]
            );
            if label == "all_zeros" || label == "near_max_1e30_inf_square" {
                assert_eq!(
                    gpu_generic[i] & 0x7fff,
                    0,
                    "rmsnorm_v4_bf16 expected clean 0 on {label} col={i}, got 0x{:04x}",
                    gpu_generic[i]
                );
                assert_eq!(
                    gpu_flash[i] & 0x7fff,
                    0,
                    "rmsnorm_flash_learned_4096_bf16 expected clean 0 on {label} col={i}, got 0x{:04x}",
                    gpu_flash[i]
                );
            } else {
                assert!(
                    bf16_ulp_distance(gpu_generic[i], cpu_generic[i]) <= 1,
                    "rmsnorm_v4_bf16 drift on {label} col={i}: got=0x{:04x} exp=0x{:04x}",
                    gpu_generic[i],
                    cpu_generic[i]
                );
                assert!(
                    bf16_ulp_distance(gpu_flash[i], cpu_flash[i]) <= 1,
                    "rmsnorm_flash_learned_4096_bf16 drift on {label} col={i}: got=0x{:04x} exp=0x{:04x}",
                    gpu_flash[i],
                    cpu_flash[i]
                );
            }
        }
    }
}

#[test]
fn p0_adversarial_rmsnorm_unit_rms_five_classes() {
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");

    let width = v4_state::Q_HEAD_DIM; // 512, matching production q_norm
    let empty_norm = DeviceBuffer::<u16>::zeroed(&stream, 0).unwrap();

    // True BF16 unit-RMS reference (exact sqrt, not 16-iteration Newton).
    let ref_unit_rms = |input: &[u16]| -> Vec<u16> {
        let mut sq_sum = 0.0_f32;
        for &bits in input {
            let v = v4_router::bf16_to_f32(bits);
            sq_sum += v4_router::bf16_to_f32(v4_router::f32_to_bf16_rne(v * v));
        }
        let mean = v4_router::bf16_to_f32(v4_router::f32_to_bf16_rne(sq_sum / width as f32));
        let mean_eps = v4_router::bf16_to_f32(v4_router::f32_to_bf16_rne(mean + 1e-6_f32));
        let inv = v4_router::bf16_to_f32(v4_router::f32_to_bf16_rne(1.0_f32 / mean_eps.sqrt()));
        input
            .iter()
            .map(|&bits| v4_router::f32_to_bf16_rne(v4_router::bf16_to_f32(bits) * inv))
            .collect()
    };

    for class in AdversarialClass::ALL {
        // 60000.0 (FP16 near_max): square = 3.6e9, strictly finite in BF16/FP32.
        let input_host = adversarial_vec_bf16(class, width, 60_000.0_f32, 0x303 ^ (class as u64));
        let expected = ref_unit_rms(&input_host);
        let actual = step_l0_rmsnorm(&module, &stream, &input_host, &empty_norm, width).unwrap();
        for i in 0..width {
            let got_f = v4_router::bf16_to_f32(actual[i]);
            let exp_f = v4_router::bf16_to_f32(expected[i]);
            assert!(
                got_f.is_finite(),
                "unit_rms rmsnorm_v4_bf16 emitted non-finite {got_f} on class={} col={i}",
                class.name()
            );
            let ulp = bf16_ulp_distance(actual[i], expected[i]);
            assert!(
                ulp <= 2,
                "unit_rms rmsnorm_v4_bf16 drift on class={} col={i}: got={got_f} (0x{:04x}) exp={exp_f} (0x{:04x}) ulp={ulp}",
                class.name(),
                actual[i],
                expected[i]
            );
        }
    }

    // Extreme finite-square (1e16 -> sq=1e32) and +Inf-square (1e30 -> sq=+Inf,
    // 1.0 / __nv_sqrtf(+Inf) == 0.0) must match exact IEEE sqrt with zero NaN.
    for (label, scale) in [
        ("near_max_1e16", 1e16_f32),
        ("near_max_1e30_inf_sq", 1e30_f32),
    ] {
        let input_host = adversarial_vec_bf16(
            AdversarialClass::NearMax,
            width,
            scale,
            0x303 ^ (scale.to_bits() as u64),
        );
        let expected = ref_unit_rms(&input_host);
        let actual = step_l0_rmsnorm(&module, &stream, &input_host, &empty_norm, width).unwrap();
        for i in 0..width {
            let got_f = v4_router::bf16_to_f32(actual[i]);
            let exp_f = v4_router::bf16_to_f32(expected[i]);
            assert!(
                got_f.is_finite(),
                "unit_rms rmsnorm_v4_bf16 emitted non-finite {got_f} on {label} col={i}"
            );
            if scale >= 1e30_f32 {
                assert_eq!(
                    got_f, 0.0,
                    "unit_rms rmsnorm_v4_bf16 +Inf square must yield clean 0.0 on {label} col={i}, got {got_f}"
                );
            } else {
                let ulp = bf16_ulp_distance(actual[i], expected[i]);
                assert!(
                    ulp <= 2,
                    "unit_rms rmsnorm_v4_bf16 drift on {label} col={i}: got={got_f} (0x{:04x}) exp={exp_f} (0x{:04x}) ulp={ulp}",
                    actual[i],
                    expected[i]
                );
            }
        }
    }
}

#[test]
fn p0_adversarial_indexer_topk_five_classes() {
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");

    let ref_topk = |scores: &[f32], valid: usize, topk: usize, offset: u32| -> Vec<i32> {
        let mut pairs: Vec<(f32, usize)> = scores[..valid]
            .iter()
            .copied()
            .enumerate()
            .map(|(k, s)| (s, k))
            .collect();
        pairs.sort_by(|&(sa, ka), &(sb, kb)| {
            if sa > sb {
                std::cmp::Ordering::Less
            } else if sa < sb {
                std::cmp::Ordering::Greater
            } else {
                ka.cmp(&kb)
            }
        });
        pairs
            .into_iter()
            .take(topk)
            .map(|(_, k)| (offset as usize + k) as i32)
            .collect()
    };

    // Exercise BOTH <=1024 shared-memory bitonic path and >1024 streaming Batcher-merge path,
    // with poisoned tail entries beyond `valid` (`PAGE_POISON_F32`, `f32::MAX`, `f32::NAN`).
    for &(path_label, valid, keys, topk) in &[
        ("bitonic_le1024", 400_usize, 512_usize, 128_usize),
        ("streaming_gt1024", 2_048_usize, 2_500_usize, 512_usize),
    ] {
        for class in AdversarialClass::ALL {
            let mut scores =
                adversarial_vec_f32(class, keys, 1e30_f32, 0x404 ^ (class as u64) ^ keys as u64);
            // Inject extreme exact boundaries inside valid span for NearMax / NearZero / AllZeros.
            match class {
                AdversarialClass::NearMax => {
                    scores[valid - 1] = f32::MAX;
                    scores[valid / 2] = -f32::MAX;
                    scores[7] = f32::MAX; // tie at f32::MAX must prefer key 7 before valid-1
                }
                AdversarialClass::NearZero => {
                    scores[0] = f32::MIN_POSITIVE;
                    scores[1] = -f32::MIN_POSITIVE;
                    scores[valid - 1] = f32::from_bits(1); // smallest positive subnormal
                }
                AdversarialClass::AllZeros => {
                    for (idx, s) in scores[..valid].iter_mut().enumerate() {
                        *s = if idx % 2 == 0 { -0.0_f32 } else { 0.0_f32 };
                    }
                }
                _ => {}
            }
            // Park PAGE_POISON, f32::MAX, and f32::NAN strictly past `valid` to prove out-of-range
            // keys are never read, never selected, and never trigger spurious NONFINITE abort.
            for (tail_off, slot) in scores[valid..keys].iter_mut().enumerate() {
                *slot = match tail_off % 3 {
                    0 => PAGE_POISON_F32,
                    1 => f32::MAX,
                    _ => f32::NAN,
                };
            }

            let expected = ref_topk(&scores, valid, topk, 128);
            let scores_dev = DeviceBuffer::from_host(&stream, &scores).unwrap();
            let valid_dev = DeviceBuffer::from_host(&stream, &[valid as u32]).unwrap();
            let mut out_dev = DeviceBuffer::<i32>::zeroed(&stream, topk).unwrap();
            unsafe {
                module
                    .indexer_topk_v4_f32(
                        &stream,
                        indexer_topk_launch_config(1).unwrap(),
                        &scores_dev,
                        &valid_dev,
                        &mut out_dev,
                        1,
                        keys as u32,
                        topk as u32,
                        128,
                    )
                    .unwrap();
            }
            let actual = out_dev.to_host_vec(&stream).unwrap();
            assert_eq!(
                actual,
                expected,
                "indexer_topk_v4_f32 mismatch on {path_label} class={}",
                class.name()
            );
            assert!(
                actual
                    .iter()
                    .all(|&id| id >= 128 && (id as usize) < 128 + valid),
                "indexer_topk_v4_f32 selected out-of-range/poisoned key on {path_label} class={}",
                class.name()
            );
            if matches!(
                class,
                AdversarialClass::AllZeros | AdversarialClass::AllSame
            ) {
                let deterministic_low: Vec<i32> = (0..topk).map(|k| (128 + k) as i32).collect();
                assert_eq!(
                    actual,
                    deterministic_low,
                    "tie-break failed on {path_label} class={}",
                    class.name()
                );
            }
        }
    }
}

#[test]
fn p0_adversarial_mhc_sinkhorn_five_classes() {
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");

    let rows = 2_usize;
    let h = v4_spec::FLASH_0731.hidden; // 4096
    let scale_host = vec![0.15_f32, 0.25, 0.35];
    let base_host: Vec<f32> = (0..v4_state::MIX)
        .map(|i| (i as f32) * 0.03 - 0.3)
        .collect();
    let scale_dev = DeviceBuffer::from_host(&stream, &scale_host).unwrap();
    let base_dev = DeviceBuffer::from_host(&stream, &base_host).unwrap();

    for class in AdversarialClass::ALL {
        let input_host = adversarial_vec_bf16(
            class,
            rows * v4_state::HC * h,
            1e16_f32,
            0x505 ^ (class as u64),
        );
        let mixes_host = adversarial_vec_f32(
            class,
            rows * v4_state::MIX,
            1e30_f32,
            0x606 ^ (class as u64),
        );

        let input_dev = DeviceBuffer::from_host(&stream, &input_host).unwrap();
        let mixes_dev = DeviceBuffer::from_host(&stream, &mixes_host).unwrap();

        let mut pre_s = DeviceBuffer::<f32>::zeroed(&stream, rows * v4_state::HC).unwrap();
        let mut post_s = DeviceBuffer::<f32>::zeroed(&stream, rows * v4_state::HC).unwrap();
        let mut comb_s =
            DeviceBuffer::<f32>::zeroed(&stream, rows * v4_state::HC * v4_state::HC).unwrap();
        let mut col_s = DeviceBuffer::<u16>::zeroed(&stream, rows * h).unwrap();
        let mut trace_s =
            DeviceBuffer::<f32>::zeroed(&stream, rows * 41 * v4_state::HC * v4_state::HC).unwrap();

        let mut pre_b = DeviceBuffer::<f32>::zeroed(&stream, rows * v4_state::HC).unwrap();
        let mut post_b = DeviceBuffer::<f32>::zeroed(&stream, rows * v4_state::HC).unwrap();
        let mut comb_b =
            DeviceBuffer::<f32>::zeroed(&stream, rows * v4_state::HC * v4_state::HC).unwrap();
        let mut col_b = DeviceBuffer::<u16>::zeroed(&stream, rows * h).unwrap();
        let mut trace_b =
            DeviceBuffer::<f32>::zeroed(&stream, rows * 41 * v4_state::HC * v4_state::HC).unwrap();

        unsafe {
            module
                .mhc_sinkhorn_v4_bf16(
                    &stream,
                    LaunchConfig::for_num_elems(rows as u32),
                    &input_dev,
                    &mixes_dev,
                    &scale_dev,
                    &base_dev,
                    &mut pre_s,
                    &mut post_s,
                    &mut comb_s,
                    &mut col_s,
                    &mut trace_s,
                )
                .unwrap();
            module
                .mhc_sinkhorn_block_v4_bf16(
                    &stream,
                    LaunchConfig {
                        grid_dim: (rows as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    &input_dev,
                    &mixes_dev,
                    &scale_dev,
                    &base_dev,
                    &mut pre_b,
                    &mut post_b,
                    &mut comb_b,
                    &mut col_b,
                    &mut trace_b,
                )
                .unwrap();
        }

        let pre_s = pre_s.to_host_vec(&stream).unwrap();
        let post_s = post_s.to_host_vec(&stream).unwrap();
        let comb_s = comb_s.to_host_vec(&stream).unwrap();
        let col_s = col_s.to_host_vec(&stream).unwrap();
        let trace_s = trace_s.to_host_vec(&stream).unwrap();

        let pre_b = pre_b.to_host_vec(&stream).unwrap();
        let post_b = post_b.to_host_vec(&stream).unwrap();
        let comb_b = comb_b.to_host_vec(&stream).unwrap();
        let col_b = col_b.to_host_vec(&stream).unwrap();
        let trace_b = trace_b.to_host_vec(&stream).unwrap();

        // 1. Block-parallel kernel must match scalar kernel 100% bit-exact.
        assert!(
            first_f32_bits_mismatch(&pre_s, &pre_b).is_none(),
            "mhc_sinkhorn pre mismatch on class={}",
            class.name()
        );
        assert!(
            first_f32_bits_mismatch(&post_s, &post_b).is_none(),
            "mhc_sinkhorn post mismatch on class={}",
            class.name()
        );
        assert!(
            first_f32_bits_mismatch(&comb_s, &comb_b).is_none(),
            "mhc_sinkhorn comb mismatch on class={}",
            class.name()
        );
        assert_eq!(
            col_s,
            col_b,
            "mhc_sinkhorn collapsed mismatch on class={}",
            class.name()
        );
        assert!(
            first_f32_bits_mismatch(&trace_s, &trace_b).is_none(),
            "mhc_sinkhorn trace mismatch on class={}",
            class.name()
        );

        // 2. Strict finiteness + Sinkhorn invariants + CPU reference agreement.
        assert!(
            pre_b
                .iter()
                .chain(&post_b)
                .chain(&comb_b)
                .chain(&trace_b)
                .all(|v| v.is_finite()),
            "mhc_sinkhorn emitted NaN/Inf on class={}",
            class.name()
        );
        assert!(
            col_b.iter().all(|&b| v4_router::bf16_to_f32(b).is_finite()),
            "mhc_sinkhorn collapsed emitted NaN/Inf on class={}",
            class.name()
        );

        for row in 0..rows {
            let (exp_pre, exp_post, exp_comb, exp_col) = ref_mhc_sinkhorn_row(
                &input_host[row * v4_state::HC * h..(row + 1) * v4_state::HC * h],
                &mixes_host[row * v4_state::MIX..(row + 1) * v4_state::MIX],
                &scale_host,
                &base_host,
                h,
            );
            for i in 0..4 {
                let got_pre = pre_b[row * 4 + i];
                let got_post = post_b[row * 4 + i];
                assert!(
                    got_pre > 0.0 && got_pre <= 1.0 + 2e-6,
                    "pre out of bounds on class={}: {got_pre}",
                    class.name()
                );
                assert!(
                    (0.0..=2.0).contains(&got_post),
                    "post out of bounds on class={}: {got_post}",
                    class.name()
                );
                assert!(
                    (got_pre - exp_pre[i]).abs() <= 1e-5,
                    "pre drift on class={} row={row} i={i}: got={got_pre} exp={}",
                    class.name(),
                    exp_pre[i]
                );
                assert!(
                    (got_post - exp_post[i]).abs() <= 1e-5,
                    "post drift on class={} row={row} i={i}: got={got_post} exp={}",
                    class.name(),
                    exp_post[i]
                );
            }
            for j in 0..4 {
                let col_sum: f32 = (0..4).map(|i| comb_b[row * 16 + i * 4 + j]).sum();
                assert!(
                    (0.99..=1.001).contains(&col_sum),
                    "Sinkhorn column {j} sum drifted on class={}: {col_sum}",
                    class.name()
                );
            }
            for k in 0..16 {
                let got = comb_b[row * 16 + k];
                assert!(
                    (0.0..=1.0).contains(&got),
                    "Sinkhorn comb entry out of [0,1] on class={}: {got}",
                    class.name()
                );
                assert!(
                    (got - exp_comb[k]).abs() <= 1e-5,
                    "Sinkhorn comb drift on class={} row={row} k={k}: got={got} exp={}",
                    class.name(),
                    exp_comb[k]
                );
            }
            let got_col = &col_b[row * h..(row + 1) * h];
            if matches!(class, AdversarialClass::AllZeros) {
                assert!(
                    got_col.iter().all(|&b| (b & 0x7fff) == 0),
                    "mhc_sinkhorn all_zeros collapsed non-zero"
                );
            } else {
                for c in 0..h {
                    assert!(
                        bf16_ulp_distance(got_col[c], exp_col[c]) <= 1,
                        "mhc_sinkhorn collapsed drift on class={} row={row} col={c}: got=0x{:04x} exp=0x{:04x}",
                        class.name(),
                        got_col[c],
                        exp_col[c]
                    );
                }
            }
        }
    }
}

#[test]
fn p0_adversarial_final_head_matvec_five_classes() {
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");

    let in_features = 256_usize;
    let out_features = 135_usize; // crosses 128-row shared-memory tile + 7-row partial tail
    let grid_x = out_features.div_ceil(128) as u32;

    for (label, input, weight, expect_finite) in AdversarialClass::ALL
        .into_iter()
        .map(|class| {
            // For finite near_max, use 60000.0 * 60000.0 * 256 = 9.2e11 (strictly finite in FP32).
            let inp =
                adversarial_vec_bf16(class, in_features, 60_000.0_f32, 0x707 ^ (class as u64));
            let wgt = adversarial_vec_bf16(
                class,
                out_features * in_features,
                60_000.0_f32,
                0x808 ^ (class as u64),
            );
            (class.name().to_owned(), inp, wgt, true)
        })
        .chain(std::iter::once((
            "near_max_1e30_overflow".to_owned(),
            adversarial_vec_bf16(AdversarialClass::NearMax, in_features, 1e30_f32, 0x799),
            adversarial_vec_bf16(
                AdversarialClass::NearMax,
                out_features * in_features,
                1e30_f32,
                0x899,
            ),
            false,
        )))
    {
        let in_dev = DeviceBuffer::from_host(&stream, &input).unwrap();
        let w_dev = DeviceBuffer::from_host(&stream, &weight).unwrap();
        let mut out_dev = DeviceBuffer::<f32>::zeroed(&stream, out_features).unwrap();
        unsafe {
            module
                .matvec_bf16_canonical_v4(
                    &stream,
                    LaunchConfig {
                        grid_dim: (grid_x, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    &in_dev,
                    &w_dev,
                    &mut out_dev,
                    in_features as u32,
                    out_features as u32,
                )
                .unwrap();
        }
        let got = out_dev.to_host_vec(&stream).unwrap();
        for row in 0..out_features {
            let expected = v4_state::canonical_final_head_row_dot(
                &input,
                &weight[row * in_features..(row + 1) * in_features],
            );
            if expect_finite {
                assert!(
                    got[row].is_finite(),
                    "matvec_bf16_canonical_v4 emitted non-finite {} on {label} row={row}",
                    got[row]
                );
            }
            if expected.is_nan() {
                assert!(
                    got[row].is_nan(),
                    "matvec_bf16_canonical_v4 masked NaN to {} on {label} row={row}",
                    got[row]
                );
            } else {
                assert_eq!(
                    got[row].to_bits(),
                    expected.to_bits(),
                    "matvec_bf16_canonical_v4 bit mismatch on {label} row={row}: got={} exp={}",
                    got[row],
                    expected
                );
            }
            if label == "all_zeros" {
                assert_eq!(got[row].to_bits(), 0, "all_zeros logit must be +0.0");
            }
        }
    }

    // Certified streamed head status flags: verify NaN and overflow rows raise explicit flags
    // while clean finite rows stay 0.
    let small_in = 64_usize;
    let small_out = 4_usize;
    let inp = vec![v4_router::f32_to_bf16_rne(1.0); small_in];
    let mut w = vec![v4_router::f32_to_bf16_rne(0.25); small_out * small_in];
    // Row 0: clean finite.
    // Row 1: qNaN BF16 weight (0x7fc0).
    w[small_in] = 0x7fc0;
    // Row 2: overflow to +Inf via BF16 max (0x7f7f ~ 3.3895e38) summed twice.
    w[2 * small_in] = 0x7f7f;
    w[2 * small_in + 1] = 0x7f7f;
    // Row 3: negative finite.
    for col in 0..small_in {
        w[3 * small_in + col] = v4_router::f32_to_bf16_rne(-0.5);
    }
    let in_d = DeviceBuffer::from_host(&stream, &inp).unwrap();
    let w_d = DeviceBuffer::from_host(&stream, &w).unwrap();
    let mut out_d = DeviceBuffer::<f32>::zeroed(&stream, small_out).unwrap();
    let mut sumabs_d = DeviceBuffer::<f32>::zeroed(&stream, small_out).unwrap();
    let mut status_d = DeviceBuffer::<u32>::zeroed(&stream, small_out).unwrap();
    unsafe {
        module
            .matvec_bf16_streamed(
                &stream,
                LaunchConfig::for_num_elems((small_out * 32) as u32),
                &in_d,
                &w_d,
                &mut out_d,
                &mut sumabs_d,
                &mut status_d,
                small_in as u32,
                small_out as u32,
            )
            .unwrap();
    }
    let logits = out_d.to_host_vec(&stream).unwrap();
    let status = status_d.to_host_vec(&stream).unwrap();
    assert_eq!(status[0], 0, "clean row 0 raised status");
    assert_ne!(
        status[1] & CERTIFIED_HEAD_NONFINITE,
        0,
        "NaN row 1 failed to raise CERTIFIED_HEAD_NONFINITE"
    );
    assert!(logits[1].is_nan(), "NaN row 1 must stay NaN");
    assert_ne!(
        status[2] & (CERTIFIED_HEAD_NONFINITE | CERTIFIED_HEAD_OVERFLOW),
        0,
        "overflow row 2 failed to raise NONFINITE/OVERFLOW"
    );
    assert!(logits[2].is_infinite(), "overflow row 2 must be infinite");
    assert_eq!(status[3], 0, "clean negative row 3 raised status");
}

#[test]
fn p0_adversarial_final_head_argmax_nan_and_extreme_boundaries() {
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");

    // 1. GPU `matvec_bf16_canonical_v4` boundary rows:
    //    row 0 = qNaN weight, row 1 = (+Inf)+(-Inf)=NaN from finite BF16,
    //    row 2 & row 3 = exact huge finite tie, row 4 = large negative finite.
    let in_features = 64_usize;
    let out_features = 5_usize;
    let mut input = vec![v4_router::f32_to_bf16_rne(1.0); in_features];
    input[0] = v4_router::f32_to_bf16_rne(1e30_f32);
    input[1] = v4_router::f32_to_bf16_rne(-1e30_f32);
    let mut weight = vec![0_u16; out_features * in_features];
    // Row 0: explicit BF16 qNaN at col 2.
    weight[2] = 0x7fc0;
    // Row 1: finite BF16 weights -> (+1e30 * 1e30) + (-1e30 * 1e30) = (+Inf) + (-Inf) = NaN.
    weight[in_features] = v4_router::f32_to_bf16_rne(1e30_f32);
    weight[in_features + 1] = v4_router::f32_to_bf16_rne(1e30_f32);
    // Row 2 & Row 3: exact tie at +1e34 (finite).
    weight[2 * in_features + 2] = v4_router::f32_to_bf16_rne(1e34_f32);
    weight[3 * in_features + 2] = v4_router::f32_to_bf16_rne(1e34_f32);
    // Row 4: large negative finite (-1e34).
    weight[4 * in_features + 2] = v4_router::f32_to_bf16_rne(-1e34_f32);

    let in_d = DeviceBuffer::from_host(&stream, &input).unwrap();
    let w_d = DeviceBuffer::from_host(&stream, &weight).unwrap();
    let mut logits_d = DeviceBuffer::<f32>::zeroed(&stream, out_features).unwrap();
    unsafe {
        module
            .matvec_bf16_canonical_v4(
                &stream,
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                },
                &in_d,
                &w_d,
                &mut logits_d,
                in_features as u32,
                out_features as u32,
            )
            .unwrap();
    }
    let gpu_logits = logits_d.to_host_vec(&stream).unwrap();
    assert!(gpu_logits[0].is_nan(), "row 0 qNaN must propagate as NaN");
    assert!(
        gpu_logits[1].is_nan(),
        "row 1 (+Inf)+(-Inf) must propagate as NaN, got {}",
        gpu_logits[1]
    );
    assert!(gpu_logits[2].is_finite() && gpu_logits[2] > 1e33);
    assert_eq!(gpu_logits[2].to_bits(), gpu_logits[3].to_bits());
    assert!(gpu_logits[4].is_finite() && gpu_logits[4] < -1e33);

    // 2. `v4_state::final_hc_head_cpu` input guard + tie + negative-only + NaN-at-token-0 check.
    let hc = v4_state::HC;
    let dim = 4_usize;
    let one_bf16 = v4_router::f32_to_bf16_rne(1.0);
    let pre = [0.25_f32; v4_state::HC];
    let norm = vec![1.0_f32; dim];

    // Non-finite input must be rejected immediately with Err.
    let mut nan_hidden = vec![one_bf16; hc * dim];
    nan_hidden[0] = 0x7fc0;
    assert!(
        v4_state::final_hc_head_cpu(&nan_hidden, 1, hc, dim, &pre, &norm, &vec![1.0; dim], 1)
            .is_err()
    );

    // All-same / all-zero ties must break deterministically to lowest token ID (0).
    let zero_hidden = vec![0_u16; hc * dim];
    let zero_out = v4_state::final_hc_head_cpu(
        &zero_hidden,
        1,
        hc,
        dim,
        &pre,
        &norm,
        &vec![0.5; 4 * dim],
        4,
    )
    .unwrap();
    assert_eq!(zero_out.argmax, vec![0]);

    // Negative-only finite logits must select the least-negative token (token 2).
    let pos_hidden = vec![one_bf16; hc * dim];
    let neg_head = [
        -10.0_f32, -10.0, -10.0, -10.0, // token 0: -40
        -5.0, -5.0, -5.0, -5.0, // token 1: -20
        -0.25, -0.25, -0.25, -0.25, // token 2: -1 (winner)
        -8.0, -8.0, -8.0, -8.0, // token 3: -32
    ];
    let neg_out =
        v4_state::final_hc_head_cpu(&pos_hidden, 1, hc, dim, &pre, &norm, &neg_head, 4).unwrap();
    assert_eq!(neg_out.argmax, vec![2]);

    // Finite inputs whose dot product overflows (+Inf)+(-Inf)=NaN at token 0 while token 1 is
    // finite positive (+4.0): final head MUST NOT silently emit argmax=0 pointing to a NaN logit!
    let mut opposite_hidden = vec![0_u16; hc * dim];
    for copy in 0..hc {
        opposite_hidden[copy * dim] = v4_router::f32_to_bf16_rne(2.0);
        opposite_hidden[copy * dim + 1] = v4_router::f32_to_bf16_rne(-2.0);
    }
    let overflow_head = [
        3.0e38_f32, 3.0e38, 0.0, 0.0, // token 0: (+Inf) + (-Inf) = NaN
        1.0, -1.0, 0.0, 0.0, // token 1: finite positive (~+2.83)
    ];
    let out =
        v4_state::final_hc_head_cpu(&opposite_hidden, 1, hc, dim, &pre, &norm, &overflow_head, 2)
            .expect("final_hc_head_cpu should select finite token 1 when token 0 is NaN");
    assert!(out.logits_f32[0].is_nan());
    assert!(
        out.logits_f32[out.argmax[0]].is_finite(),
        "final_hc_head_cpu silently selected non-finite token {} (logit={}) when finite token 1 (logit={}) existed",
        out.argmax[0],
        out.logits_f32[out.argmax[0]],
        out.logits_f32[1]
    );
    assert_eq!(out.argmax, vec![1]);

    // When every vocab row overflows to NaN, final_hc_head_cpu must fail closed with Err.
    let all_nan_head = [
        3.0e38_f32, 3.0e38, 0.0, 0.0, // token 0: (+Inf) + (-Inf) = NaN
        3.0e38_f32, 3.0e38, 0.0, 0.0, // token 1: (+Inf) + (-Inf) = NaN
    ];
    assert!(
        v4_state::final_hc_head_cpu(&opposite_hidden, 1, hc, dim, &pre, &norm, &all_nan_head, 2)
            .is_err(),
        "final_hc_head_cpu must reject rows with no finite logits"
    );

    // 3. Shared `v4_state::argmax_finite_f32` (used by all 5 CPU/GPU final-head paths)
    //    on the GPU boundary logits [qNaN, (+Inf)+(-Inf), +1e34, +1e34, -1e34].
    assert_eq!(
        v4_state::argmax_finite_f32(&gpu_logits, "gpu boundary").unwrap(),
        2,
        "argmax_finite_f32 must skip leading NaNs and break finite ties to lowest id"
    );
    assert_eq!(
        v4_state::argmax_finite_f32(&[f32::INFINITY, f32::NAN, -10.0, f32::NEG_INFINITY], "inf")
            .unwrap(),
        2
    );
    assert!(
        v4_state::argmax_finite_f32(
            &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            "all non-finite"
        )
        .is_err()
    );
    assert!(v4_state::argmax_finite_f32(&[], "empty").is_err());
}

#[test]
fn p0_page_poison_device_kv_cache_window_csa4_hca128() {
    assert_eq!(v4_router::bf16_to_f32(PAGE_POISON_BF16), PAGE_POISON_F32);
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let spec = &v4_spec::FLASH_0731;
    let heads = spec.q_heads; // 64
    let dim = v4_state::Q_HEAD_DIM; // 512

    // Peaked positive-biased query (scale ~4.0, matching autokernel/bench.py) so any accidental
    // read of +100.0 poisoned KV slots produces huge softmax scores and drastic output drift.
    let q_host: Vec<u16> = (0..heads * dim)
        .map(|i| {
            let v = 0.5 + (((i * 17 + 3) % 13) as f32) * 0.25;
            v4_router::f32_to_bf16_rne(v)
        })
        .collect();
    let sink_host: Vec<f32> = (0..heads).map(|h| -1.0 - (h % 5) as f32 * 0.125).collect();
    let q_dev = DeviceBuffer::from_host(&stream, &q_host).unwrap();
    let sink_dev = DeviceBuffer::from_host(&stream, &sink_host).unwrap();

    let make_kv_row = |pos: usize, salt: usize| -> Vec<u16> {
        (0..dim)
            .map(|c| {
                let v = (((pos * 31 + c * 7 + salt) % 29) as f32 - 14.0) * 0.031_25;
                v4_router::f32_to_bf16_rne(v)
            })
            .collect()
    };
    let make_idx_row = |comp: usize| -> Vec<u16> {
        (0..128)
            .map(|c| {
                let v = (((comp * 19 + c * 5) % 23) as f32 - 11.0) * 0.0625;
                v4_router::f32_to_bf16_rne(v)
            })
            .collect()
    };

    let run_both_attn =
        |kv_buf: &DeviceBuffer<u16>, topk: &[i32], per_row: usize| -> (Vec<u16>, Vec<u16>) {
            let topk_dev = DeviceBuffer::from_host(&stream, topk).unwrap();
            let mut out_ref = DeviceBuffer::<u16>::zeroed(&stream, q_host.len()).unwrap();
            let mut out_reuse = DeviceBuffer::<u16>::zeroed(&stream, q_host.len()).unwrap();
            let mut scratch =
                SparseAttentionScoreReuseScratch::new_for_heads(&stream, 1, heads, per_row)
                    .unwrap();
            step_sparse_attention_device_into(
                &module,
                &stream,
                &q_dev,
                kv_buf,
                &sink_dev,
                &topk_dev,
                &mut out_ref,
                per_row,
            )
            .unwrap();
            step_sparse_attention_score_reuse_device_into(
                &module,
                &stream,
                &q_dev,
                kv_buf,
                &sink_dev,
                &topk_dev,
                &mut out_reuse,
                &mut scratch,
                per_row,
            )
            .unwrap();
            (
                out_ref.to_host_vec(&stream).unwrap(),
                out_reuse.to_host_vec(&stream).unwrap(),
            )
        };

    // 1. Pre-wrap unwritten raw slots (6..128) + unused compressed & indexer tail slots filled
    //    with PAGE_POISON_BF16 (+100.0) across WindowOnly (L0), Csa4 (L2), and Hca128 (L3).
    for (label, layer, ratio) in [
        ("WindowOnly_L0", 0_usize, 0_usize),
        ("Csa4_L2", 2_usize, 4_usize),
        ("Hca128_L3", 3_usize, 128_usize),
    ] {
        let mut clean = DeviceLayerKvCache::new_for_context(&stream, spec, layer, 512).unwrap();
        let mut poisoned = DeviceLayerKvCache::new_for_context(&stream, spec, layer, 512).unwrap();
        let poison_cache = vec![PAGE_POISON_BF16; poisoned.cache.len()];
        poisoned
            .cache
            .copy_from_host(&stream, &poison_cache)
            .unwrap();
        if !poisoned.indexer_kv_bf16.is_empty() {
            let poison_idx = vec![PAGE_POISON_BF16; poisoned.indexer_kv_bf16.len()];
            poisoned
                .indexer_kv_bf16
                .copy_from_host(&stream, &poison_idx)
                .unwrap();
        }

        // Write 6 real raw rows (pos 0..6), leaving raw slots 6..128 poisoned.
        for pos in 0..6_usize {
            let row_dev = DeviceBuffer::from_host(&stream, &make_kv_row(pos, layer)).unwrap();
            clean
                .append_kv_row_from_device(&stream, pos, &row_dev)
                .unwrap();
            poisoned
                .append_kv_row_from_device(&stream, pos, &row_dev)
                .unwrap();
        }
        if ratio == 4 {
            // At pos=5, 1 compressed row (comp_idx=0) exists; slots 1.. remain poisoned.
            let comp_dev = DeviceBuffer::from_host(&stream, &make_kv_row(0, 99)).unwrap();
            let idx_dev = DeviceBuffer::from_host(&stream, &make_idx_row(0)).unwrap();
            clean
                .append_compressed_kv_row_from_device(&stream, 0, &comp_dev)
                .unwrap();
            poisoned
                .append_compressed_kv_row_from_device(&stream, 0, &comp_dev)
                .unwrap();
            clean
                .append_indexer_kv_row_from_device(&stream, 0, &idx_dev)
                .unwrap();
            poisoned
                .append_indexer_kv_row_from_device(&stream, 0, &idx_dev)
                .unwrap();
        }
        stream.synchronize().unwrap();

        let topk = match ratio {
            0 => {
                let (indices, per_row) =
                    v4_state::window_topk_cpu(1, 5, v4_state::KV_WINDOW).unwrap();
                v4_state::SparseTopk {
                    indices,
                    rows: 1,
                    per_row,
                    window_per_row: per_row,
                    compressed_per_row: 0,
                }
            }
            4 => v4_state::build_csa_sparse_topk(
                &[1.0_f32],
                1,
                1,
                &[1],
                5,
                v4_state::KV_WINDOW,
                v4_state::INDEX_TOPK,
            )
            .unwrap(),
            128 => v4_state::build_hca_sparse_topk(1, 5, v4_state::KV_WINDOW, 128).unwrap(),
            _ => unreachable!(),
        };
        let (clean_ref, clean_reuse) = run_both_attn(&clean.cache, &topk.indices, topk.per_row);
        let (pois_ref, pois_reuse) = run_both_attn(&poisoned.cache, &topk.indices, topk.per_row);
        assert_eq!(clean_ref, clean_reuse, "{label}: clean ref vs score-reuse");
        assert_eq!(
            pois_ref, clean_ref,
            "{label}: PAGE_POISON in unwritten slots polluted sparse_attn_v4_bf16"
        );
        assert_eq!(
            pois_reuse, clean_reuse,
            "{label}: PAGE_POISON in unwritten slots polluted score-reuse sparse attention"
        );

        // Falsification canary: an off-by-one topk touching unwritten raw slot 6 MUST explode
        // on the poisoned cache, proving the poison sits in live physical GPU memory.
        let mut buggy_topk = topk.indices.clone();
        buggy_topk[6] = 6; // replace -1 sentinel with poisoned raw slot 6
        let (_, buggy_out) = run_both_attn(&poisoned.cache, &buggy_topk, topk.per_row);
        let max_poison_val = buggy_out
            .iter()
            .map(|&b| v4_router::bf16_to_f32(b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            buggy_out != clean_reuse && max_poison_val > 50.0,
            "{label}: falsification canary failed — poisoned slot 6 did not explode attention output (max={max_poison_val})"
        );
    }

    // 2. Post-wrap ring overwrite + CSA4/HCA128 compressed & indexer tails + GPU indexer path.
    let csa4_layer = 2_usize;
    let mut csa_clean =
        DeviceLayerKvCache::new_for_context(&stream, spec, csa4_layer, 512).unwrap();
    let mut csa_pois = DeviceLayerKvCache::new_for_context(&stream, spec, csa4_layer, 512).unwrap();
    csa_pois
        .cache
        .copy_from_host(&stream, &vec![PAGE_POISON_BF16; csa_pois.cache.len()])
        .unwrap();
    csa_pois
        .indexer_kv_bf16
        .copy_from_host(
            &stream,
            &vec![PAGE_POISON_BF16; csa_pois.indexer_kv_bf16.len()],
        )
        .unwrap();
    let csa_pos = 140_usize; // wraps raw ring (141 rows > 128), 35 compressed rows (0..35), tail 35.. poisoned
    for pos in 0..=csa_pos {
        let row_dev = DeviceBuffer::from_host(&stream, &make_kv_row(pos, 200)).unwrap();
        csa_clean
            .append_kv_row_from_device(&stream, pos, &row_dev)
            .unwrap();
        csa_pois
            .append_kv_row_from_device(&stream, pos, &row_dev)
            .unwrap();
        if (pos + 1) % 4 == 0 {
            let comp_idx = pos / 4;
            let comp_dev = DeviceBuffer::from_host(&stream, &make_kv_row(comp_idx, 300)).unwrap();
            let idx_dev = DeviceBuffer::from_host(&stream, &make_idx_row(comp_idx)).unwrap();
            csa_clean
                .append_compressed_kv_row_from_device(&stream, comp_idx, &comp_dev)
                .unwrap();
            csa_pois
                .append_compressed_kv_row_from_device(&stream, comp_idx, &comp_dev)
                .unwrap();
            csa_clean
                .append_indexer_kv_row_from_device(&stream, comp_idx, &idx_dev)
                .unwrap();
            csa_pois
                .append_indexer_kv_row_from_device(&stream, comp_idx, &idx_dev)
                .unwrap();
        }
    }
    stream.synchronize().unwrap();

    let valid_comp = (csa_pos + 1) / 4; // 35
    let idx_q_host = vec![1.0_f32; 64 * 128];
    let idx_w_host = vec![0.1_f32; 64];
    let idx_q_dev = DeviceBuffer::from_host(&stream, &idx_q_host).unwrap();
    let idx_w_dev = DeviceBuffer::from_host(&stream, &idx_w_host).unwrap();
    let mut scores_clean_dev = DeviceBuffer::<f32>::zeroed(&stream, valid_comp).unwrap();
    let mut scores_pois_dev = DeviceBuffer::<f32>::zeroed(&stream, valid_comp).unwrap();
    unsafe {
        module
            .indexer_scores_v4_bf16_kv(
                &stream,
                LaunchConfig::for_num_elems(valid_comp as u32),
                &idx_q_dev,
                &csa_clean.indexer_kv_bf16,
                &idx_w_dev,
                &mut scores_clean_dev,
                1,
                64,
                128,
                valid_comp as u32,
            )
            .unwrap();
        module
            .indexer_scores_v4_bf16_kv(
                &stream,
                LaunchConfig::for_num_elems(valid_comp as u32),
                &idx_q_dev,
                &csa_pois.indexer_kv_bf16,
                &idx_w_dev,
                &mut scores_pois_dev,
                1,
                64,
                128,
                valid_comp as u32,
            )
            .unwrap();
    }
    let scores_clean = scores_clean_dev.to_host_vec(&stream).unwrap();
    let scores_pois = scores_pois_dev.to_host_vec(&stream).unwrap();
    assert!(
        first_f32_bits_mismatch(&scores_clean, &scores_pois).is_none(),
        "poisoned indexer tail polluted indexer_scores_v4_bf16_kv"
    );

    // Falsification canary on indexer tail: reading `valid_comp + 1` keys hits poisoned row 35.
    let mut buggy_idx_scores = DeviceBuffer::<f32>::zeroed(&stream, valid_comp + 1).unwrap();
    unsafe {
        module
            .indexer_scores_v4_bf16_kv(
                &stream,
                LaunchConfig::for_num_elems((valid_comp + 1) as u32),
                &idx_q_dev,
                &csa_pois.indexer_kv_bf16,
                &idx_w_dev,
                &mut buggy_idx_scores,
                1,
                64,
                128,
                (valid_comp + 1) as u32,
            )
            .unwrap();
    }
    let buggy_scores_host = buggy_idx_scores.to_host_vec(&stream).unwrap();
    assert!(
        buggy_scores_host[valid_comp] > 10_000.0,
        "indexer tail falsification canary failed: score[35]={}",
        buggy_scores_host[valid_comp]
    );

    let csa_topk = v4_state::build_csa_sparse_topk(
        &scores_pois,
        1,
        valid_comp,
        &[valid_comp],
        csa_pos,
        v4_state::KV_WINDOW,
        v4_state::INDEX_TOPK,
    )
    .unwrap();
    let (_, csa_clean_out) = run_both_attn(&csa_clean.cache, &csa_topk.indices, csa_topk.per_row);
    let (_, csa_pois_out) = run_both_attn(&csa_pois.cache, &csa_topk.indices, csa_topk.per_row);
    assert_eq!(
        csa_pois_out, csa_clean_out,
        "post-wrap CSA4 sparse attention observed poisoned compressed tail"
    );

    // HCA128 at pos=260: 2 compressed rows (0, 1), compressed tail 2.. poisoned.
    let hca_layer = 3_usize;
    let mut hca_clean = DeviceLayerKvCache::new_for_context(&stream, spec, hca_layer, 512).unwrap();
    let mut hca_pois = DeviceLayerKvCache::new_for_context(&stream, spec, hca_layer, 512).unwrap();
    hca_pois
        .cache
        .copy_from_host(&stream, &vec![PAGE_POISON_BF16; hca_pois.cache.len()])
        .unwrap();
    let hca_pos = 260_usize;
    for pos in 0..=hca_pos {
        let row_dev = DeviceBuffer::from_host(&stream, &make_kv_row(pos, 400)).unwrap();
        hca_clean
            .append_kv_row_from_device(&stream, pos, &row_dev)
            .unwrap();
        hca_pois
            .append_kv_row_from_device(&stream, pos, &row_dev)
            .unwrap();
        if (pos + 1) % 128 == 0 {
            let comp_idx = pos / 128;
            let comp_dev = DeviceBuffer::from_host(&stream, &make_kv_row(comp_idx, 500)).unwrap();
            hca_clean
                .append_compressed_kv_row_from_device(&stream, comp_idx, &comp_dev)
                .unwrap();
            hca_pois
                .append_compressed_kv_row_from_device(&stream, comp_idx, &comp_dev)
                .unwrap();
        }
    }
    stream.synchronize().unwrap();
    let hca_topk = v4_state::build_hca_sparse_topk(1, hca_pos, v4_state::KV_WINDOW, 128).unwrap();
    let (_, hca_clean_out) = run_both_attn(&hca_clean.cache, &hca_topk.indices, hca_topk.per_row);
    let (_, hca_pois_out) = run_both_attn(&hca_pois.cache, &hca_topk.indices, hca_topk.per_row);
    assert_eq!(
        hca_pois_out, hca_clean_out,
        "post-wrap HCA128 sparse attention observed poisoned compressed tail"
    );

    // 3. `DeviceModelKvCache` full-model reset + resync must scrub all poisoned unwritten/tail slots.
    let mut model_kv = DeviceModelKvCache::new_for_context(&stream, spec, 256).unwrap();
    let mut short_host = v4_state::V4SerialPersistentState::new_for_spec(spec, 8, 1).unwrap();
    for layer in [0_usize, 2, 3] {
        let dl = model_kv.layer_mut(layer).unwrap();
        dl.cache
            .copy_from_host(&stream, &vec![PAGE_POISON_BF16; dl.cache.len()])
            .unwrap();
        if !dl.indexer_kv_bf16.is_empty() {
            dl.indexer_kv_bf16
                .copy_from_host(&stream, &vec![PAGE_POISON_BF16; dl.indexer_kv_bf16.len()])
                .unwrap();
        }
        short_host
            .with_layer_mut(layer, |st| {
                for pos in 0..3_usize {
                    st.append_kv_row(pos, &make_kv_row(pos, layer + 10))?;
                }
                Ok(())
            })
            .unwrap();
    }
    model_kv.reset();
    for layer in [0_usize, 2, 3] {
        let dl = model_kv.layer_mut(layer).unwrap();
        dl.ensure_synced_before_row(&stream, short_host.layer(layer).unwrap())
            .unwrap();
        let cache_after = dl.cache.to_host_vec(&stream).unwrap();
        assert!(
            cache_after[3 * dim..].iter().all(|&b| b == 0),
            "DeviceModelKvCache layer {layer} left residual PAGE_POISON after reset+resync"
        );
        if !dl.indexer_kv_bf16.is_empty() {
            let idx_after = dl.indexer_kv_bf16.to_host_vec(&stream).unwrap();
            assert!(
                idx_after.iter().all(|&b| b == 0),
                "DeviceModelKvCache layer {layer} left residual indexer PAGE_POISON after reset+resync"
            );
        }
    }
}

#[test]
fn p0_page_poison_prefix_kv_cache_tail_and_isolation() {
    let context = CudaContext::new(0).expect("create CUDA context");
    let stream = context.default_stream();
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let spec = &v4_spec::FLASH_0731;
    let dim = v4_state::Q_HEAD_DIM;
    let heads = spec.q_heads;
    let csa4_layer = 2_usize;

    let clean_row = |pos: usize| -> Vec<u16> {
        (0..dim)
            .map(|c| {
                v4_router::f32_to_bf16_rne((((pos * 23 + c * 7) % 31) as f32 - 15.0) * 0.03125)
            })
            .collect()
    };
    let clean_idx = |comp: usize| -> Vec<u16> {
        (0..128)
            .map(|c| v4_router::f32_to_bf16_rne((((comp * 13 + c * 3) % 19) as f32 - 9.0) * 0.0625))
            .collect()
    };
    let poison_row = vec![PAGE_POISON_BF16; dim];
    let poison_idx = vec![PAGE_POISON_BF16; 128];

    // Prefix A: clean 4-token prefix [10, 20, 30, 40] (with 1 CSA4 compressed + indexer row).
    let mut state_a = v4_state::V4SerialPersistentState::new_for_spec(spec, 8, 1).unwrap();
    for layer in [0_usize, csa4_layer, 3] {
        state_a
            .with_layer_mut(layer, |st| {
                for pos in 0..4_usize {
                    st.append_kv_row(pos, &clean_row(pos))?;
                }
                if layer == csa4_layer {
                    st.append_compressed_kv_row(0, &clean_row(100))?;
                    st.append_indexer_kv_row(0, &clean_idx(0))?;
                }
                Ok(())
            })
            .unwrap();
    }
    let digest_a = state_a.semantic_digest();
    let hidden_a = vec![v4_router::f32_to_bf16_rne(0.25); 16];

    // Sibling prefix B: diverges at token 4 ([10, 20, 30, 99]), filled with PAGE_POISON.
    let mut state_b = v4_state::V4SerialPersistentState::new_for_spec(spec, 8, 1).unwrap();
    for layer in [0_usize, csa4_layer, 3] {
        state_b
            .with_layer_mut(layer, |st| {
                for pos in 0..4_usize {
                    st.append_kv_row(pos, &poison_row)?;
                }
                if layer == csa4_layer {
                    st.append_compressed_kv_row(0, &poison_row)?;
                    st.append_indexer_kv_row(0, &poison_idx)?;
                }
                Ok(())
            })
            .unwrap();
    }
    let hidden_b = vec![PAGE_POISON_BF16; 16];

    // Longer extension C: [10, 20, 30, 40, 50, 60, 70, 80] with PAGE_POISON appended at pos 4..8
    // and compressed/indexer slot 1 poisoned!
    let mut state_c = state_a.clone();
    state_c.expand_for_context(16).unwrap();
    for layer in [0_usize, csa4_layer, 3] {
        state_c
            .with_layer_mut(layer, |st| {
                for pos in 4..8_usize {
                    st.append_kv_row(pos, &poison_row)?;
                }
                if layer == csa4_layer {
                    st.append_compressed_kv_row(1, &poison_row)?;
                    st.append_indexer_kv_row(1, &poison_idx)?;
                }
                Ok(())
            })
            .unwrap();
    }
    let hidden_c = vec![PAGE_POISON_BF16; 16];

    let mut cache = PrefixKvCache::new(8);
    cache.insert(vec![10, 20, 30, 40], state_a.clone(), hidden_a.clone());
    cache.insert(vec![10, 20, 30, 99], state_b, hidden_b);
    cache.insert(
        vec![10, 20, 30, 40, 50, 60, 70, 80],
        state_c.clone(),
        hidden_c,
    );

    // 1. Lookup for `[10, 20, 30, 40, 77]` must hit clean A, never sibling B or extension C.
    let mut hit_a = cache.lookup(&[10, 20, 30, 40, 77]).unwrap();
    assert_eq!(hit_a.prefix_len, 4);
    assert_eq!(hit_a.token_ids, vec![10, 20, 30, 40]);
    assert_eq!(hit_a.last_hidden, hidden_a);
    assert_eq!(hit_a.persistent.semantic_digest(), digest_a);
    for layer in [0_usize, csa4_layer, 3] {
        assert!(
            hit_a
                .persistent
                .layer(layer)
                .unwrap()
                .bits_equal(state_a.layer(layer).unwrap())
        );
    }

    // 2. Caller mutates & expands returned snapshot with PAGE_POISON -> cached A stays pristine.
    hit_a.persistent.expand_for_context(256).unwrap();
    hit_a
        .persistent
        .with_layer_mut(csa4_layer, |st| {
            for pos in 4..8_usize {
                st.append_kv_row(pos, &poison_row)?;
            }
            st.append_compressed_kv_row(1, &poison_row)?;
            st.append_indexer_kv_row(1, &poison_idx)?;
            Ok(())
        })
        .unwrap();
    let hit_a_again = cache.lookup(&[10, 20, 30, 40, 88]).unwrap();
    assert_eq!(hit_a_again.persistent.semantic_digest(), digest_a);
    assert_eq!(
        hit_a_again
            .persistent
            .layer(csa4_layer)
            .unwrap()
            .committed_kv_rows(),
        4
    );
    assert!(
        !hit_a_again
            .persistent
            .layer(csa4_layer)
            .unwrap()
            .attention_cache_bf16()
            .contains(&PAGE_POISON_BF16),
        "cached PrefixKvCache entry was polluted by caller mutation or sibling poison"
    );

    // 3. Rewind/truncation on GPU `DeviceLayerKvCache`:
    //    First sync GPU to longer poisoned request C (8 tokens, rows 4..8 & comp/idx slot 1 = 100.0),
    //    verify poison is live on GPU, then rewind via `reset() + ensure_synced_before_row()` to
    //    shorter hit A (4 tokens) and assert bit-exact attention + indexer parity with fresh clean GPU cache.
    let mut reused_gpu =
        DeviceLayerKvCache::new_for_context(&stream, spec, csa4_layer, 256).unwrap();
    reused_gpu
        .ensure_synced_before_row(&stream, state_c.layer(csa4_layer).unwrap())
        .unwrap();

    // Falsification canary: confirm poison IS present on GPU during request C before rewind.
    let q_host = vec![v4_router::f32_to_bf16_rne(1.0); heads * dim];
    let sink_host = vec![-1.0_f32; heads];
    let q_dev = DeviceBuffer::from_host(&stream, &q_host).unwrap();
    let sink_dev = DeviceBuffer::from_host(&stream, &sink_host).unwrap();
    let topk_c = v4_state::build_csa_sparse_topk(
        &[1.0_f32, 2.0],
        1,
        2,
        &[2],
        7,
        v4_state::KV_WINDOW,
        v4_state::INDEX_TOPK,
    )
    .unwrap();
    let topk_c_dev = DeviceBuffer::from_host(&stream, &topk_c.indices).unwrap();
    let mut out_c = DeviceBuffer::<u16>::zeroed(&stream, q_host.len()).unwrap();
    let mut scratch_c =
        SparseAttentionScoreReuseScratch::new_for_heads(&stream, 1, heads, topk_c.per_row).unwrap();
    step_sparse_attention_score_reuse_device_into(
        &module,
        &stream,
        &q_dev,
        &reused_gpu.cache,
        &sink_dev,
        &topk_c_dev,
        &mut out_c,
        &mut scratch_c,
        topk_c.per_row,
    )
    .unwrap();
    let max_c = out_c
        .to_host_vec(&stream)
        .unwrap()
        .into_iter()
        .map(|b| v4_router::bf16_to_f32(b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_c > 50.0,
        "pre-rewind falsification canary failed: poisoned request C output max={max_c}"
    );

    // Now rewind `reused_gpu` to shorter clean prefix hit A.
    reused_gpu.reset();
    reused_gpu
        .ensure_synced_before_row(&stream, hit_a_again.persistent.layer(csa4_layer).unwrap())
        .unwrap();
    let mut fresh_gpu =
        DeviceLayerKvCache::new_for_context(&stream, spec, csa4_layer, 256).unwrap();
    fresh_gpu
        .ensure_synced_before_row(&stream, state_a.layer(csa4_layer).unwrap())
        .unwrap();

    // Verify all tail slots past A's 4 raw rows and 1 compressed/indexer row were scrubbed to 0.
    let reused_cache_host = reused_gpu.cache.to_host_vec(&stream).unwrap();
    let reused_idx_host = reused_gpu.indexer_kv_bf16.to_host_vec(&stream).unwrap();
    assert!(
        reused_cache_host[4 * dim..v4_state::KV_WINDOW * dim]
            .iter()
            .all(|&b| b == 0),
        "rewind to shorter prefix hit left raw tail poison"
    );
    assert!(
        reused_cache_host[(v4_state::KV_WINDOW + 1) * dim..]
            .iter()
            .all(|&b| b == 0),
        "rewind to shorter prefix hit left compressed tail poison"
    );
    assert!(
        reused_idx_host[128..].iter().all(|&b| b == 0),
        "rewind to shorter prefix hit left indexer tail poison"
    );

    // Sparse attention on rewound GPU cache must be 100% bit-exact with fresh clean GPU cache.
    let topk_a = v4_state::build_csa_sparse_topk(
        &[1.0_f32],
        1,
        1,
        &[1],
        3,
        v4_state::KV_WINDOW,
        v4_state::INDEX_TOPK,
    )
    .unwrap();
    let topk_a_dev = DeviceBuffer::from_host(&stream, &topk_a.indices).unwrap();
    let mut out_reused = DeviceBuffer::<u16>::zeroed(&stream, q_host.len()).unwrap();
    let mut out_fresh = DeviceBuffer::<u16>::zeroed(&stream, q_host.len()).unwrap();
    let mut scratch_a =
        SparseAttentionScoreReuseScratch::new_for_heads(&stream, 1, heads, topk_a.per_row).unwrap();
    step_sparse_attention_score_reuse_device_into(
        &module,
        &stream,
        &q_dev,
        &reused_gpu.cache,
        &sink_dev,
        &topk_a_dev,
        &mut out_reused,
        &mut scratch_a,
        topk_a.per_row,
    )
    .unwrap();
    step_sparse_attention_score_reuse_device_into(
        &module,
        &stream,
        &q_dev,
        &fresh_gpu.cache,
        &sink_dev,
        &topk_a_dev,
        &mut out_fresh,
        &mut scratch_a,
        topk_a.per_row,
    )
    .unwrap();
    assert_eq!(
        out_reused.to_host_vec(&stream).unwrap(),
        out_fresh.to_host_vec(&stream).unwrap(),
        "rewound PrefixKvCache GPU attention drifted from fresh clean baseline"
    );
}

#[test]
fn p0_page_poison_vram_l1_expert_cache_unused_evicted_and_adjacent_slots() {
    let context = CudaContext::new(0).expect("create CUDA context");
    let main_stream = context.default_stream();
    let stream_a = context.new_stream().expect("create stream A");
    let stream_b = context.new_stream().expect("create stream B");
    let module = kernels::load(&context).expect("load embedded Rust PTX");
    let spec = &v4_spec::FLASH_0731;
    let [w1_b, w1s_b, w2_b, w2s_b, w3_b, w3s_b] = routed_lane_bytes(spec);

    let make_clean_lane = |seed: u8| -> RoutedReadLane {
        let mut lane = RoutedReadLane::new(&context, spec).expect("alloc pinned lane");
        let gen_w = |len: usize, salt: u8| -> Vec<u8> {
            (0..len)
                .map(|i| {
                    let h = i.wrapping_mul(31).wrapping_add(i >> 7)
                        ^ (usize::from(seed) * 17)
                        ^ (usize::from(salt) * 13);
                    (h & 0xff) as u8
                })
                .collect()
        };
        let gen_s = |len: usize, salt: u8| -> Vec<u8> {
            (0..len)
                .map(|i| {
                    124_u8 + ((i.wrapping_add(usize::from(seed) + usize::from(salt))) % 5) as u8
                })
                .collect()
        };
        lane.fill_from_parts_for_test(
            &gen_w(w1_b, 1),
            &gen_s(w1s_b, 2),
            &gen_w(w2_b, 3),
            &gen_s(w2s_b, 4),
            &gen_w(w3_b, 5),
            &gen_s(w3s_b, 6),
        );
        lane
    };

    // Finite PAGE_POISON expert weights: FP4 nibbles 0x77 (+6.0, +6.0) with E8M0 scale 134 (2^7 = 128.0)
    // -> effective +768.0 per weight (large finite poison, neither 0.0 nor NaN).
    let make_poison_lane = || -> RoutedReadLane {
        let mut lane = RoutedReadLane::new(&context, spec).expect("alloc poison lane");
        lane.fill_from_parts_for_test(
            &vec![0x77_u8; w1_b],
            &vec![134_u8; w1s_b],
            &vec![0x77_u8; w2_b],
            &vec![134_u8; w2s_b],
            &vec![0x77_u8; w3_b],
            &vec![134_u8; w3s_b],
        );
        lane
    };

    let lane_a = make_clean_lane(1);
    let lane_poison = make_poison_lane();
    let lane_b = make_clean_lane(2);
    let lane_d = make_clean_lane(4);
    let lane_e = make_clean_lane(5);

    // Prepare quantized FP8 activation input (positive-biased so poison lane produces huge finite output).
    let row_bf16: Vec<u16> = (0..spec.hidden)
        .map(|col| v4_router::f32_to_bf16_rne(0.25 + ((col % 17) as f32) * 0.031_25))
        .collect();
    let row_bf16_dev = DeviceBuffer::from_host(&main_stream, &row_bf16).unwrap();
    let mut row_fp8 = DeviceBuffer::<u8>::zeroed(&main_stream, spec.hidden).unwrap();
    let mut row_scales =
        DeviceBuffer::<u8>::zeroed(&main_stream, spec.hidden / v4_state::FP8_BLOCK).unwrap();
    launch_v4_activation_quantize_raw(
        &module,
        &main_stream,
        &row_bf16_dev,
        &mut row_fp8,
        &mut row_scales,
    )
    .unwrap();
    let input_ready = context.new_event(None).unwrap();
    input_ready.record(&main_stream).unwrap();

    let mut slot_ref = ExpertSlot::new_empty_for(spec, &context, &module, &stream_a).unwrap();
    let mut slot_a = ExpertSlot::new_empty_for(spec, &context, &module, &stream_a).unwrap();
    let mut slot_b = ExpertSlot::new_empty_for(spec, &context, &module, &stream_b).unwrap();
    let route_weight = 0.75_f32;

    let run_baseline = |slot: &mut ExpertSlot<'_>, lane: &RoutedReadLane| -> Vec<u32> {
        slot.upload_lane_async(lane).unwrap();
        slot.execute_prequantized_device_no_d2h(&row_fp8, &row_scales, &input_ready, route_weight)
            .unwrap();
        slot.complete.synchronize().unwrap();
        slot.output
            .to_host_vec(&slot.stream)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    };

    let ref_a = run_baseline(&mut slot_ref, &lane_a);
    let ref_b = run_baseline(&mut slot_ref, &lane_b);
    let ref_d = run_baseline(&mut slot_ref, &lane_d);
    let ref_e = run_baseline(&mut slot_ref, &lane_e);
    assert_ne!(ref_a, ref_b);
    assert_ne!(ref_b, ref_d);
    assert_ne!(ref_d, ref_e);

    let run_with_weights =
        |slot: &mut ExpertSlot<'_>, weights: ExpertDeviceWeightsRef<'_>| -> Vec<u32> {
            slot.execute_prequantized_device_no_d2h_with_weights(
                &row_fp8,
                &row_scales,
                &input_ready,
                route_weight,
                weights,
            )
            .unwrap();
            slot.complete.synchronize().unwrap();
            slot.output
                .to_host_vec(&slot.stream)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };

    // 3-slot real GPU VRAM L1 cache (max_slots=3 -> probation_reserve=1, protected_cap=2).
    let mut cache = VramRoutedExpertCache::new(&context, spec, 3, 0, 0, Some(3));

    // 1. Fill slot 0 = clean A, slot 1 = POISON P, slot 2 = clean B.
    let mut fill_a = match cache.prepare_access(0, 0, VramAccessMode::Decode, &stream_a) {
        VramPreparedAccess::AdmitFill(l) => l,
        _ => panic!("expected AdmitFill for expert A"),
    };
    slot_a.stream.wait(fill_a.last_use_event()).unwrap();
    slot_a
        .upload_lane_async_into(&lane_a, fill_a.slot_mut())
        .unwrap();
    assert_eq!(run_with_weights(&mut slot_a, fill_a.weights_ref()), ref_a);
    cache.commit_fill(fill_a, &slot_a.stream).unwrap();

    let mut fill_p = match cache.prepare_access(0, 1, VramAccessMode::Decode, &stream_b) {
        VramPreparedAccess::AdmitFill(l) => l,
        _ => panic!("expected AdmitFill for poison expert P"),
    };
    slot_b.stream.wait(fill_p.last_use_event()).unwrap();
    slot_b
        .upload_lane_async_into(&lane_poison, fill_p.slot_mut())
        .unwrap();
    let poison_out_bits = run_with_weights(&mut slot_b, fill_p.weights_ref());
    cache.commit_fill(fill_p, &slot_b.stream).unwrap();

    // Falsification canary: poison expert P in slot 1 MUST diverge drastically from clean experts.
    let poison_max = poison_out_bits
        .iter()
        .map(|&bits| f32::from_bits(bits).abs())
        .fold(0.0_f32, f32::max);
    let clean_max = ref_a
        .iter()
        .map(|&bits| f32::from_bits(bits).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        poison_out_bits != ref_a && poison_max > clean_max * 10.0 + 100.0,
        "VRAM L1 poison canary failed: poison_max={poison_max} clean_max={clean_max}"
    );

    let mut fill_b = match cache.prepare_access(0, 2, VramAccessMode::Decode, &stream_a) {
        VramPreparedAccess::AdmitFill(l) => l,
        _ => panic!("expected AdmitFill for expert B"),
    };
    slot_a.stream.wait(fill_b.last_use_event()).unwrap();
    slot_a
        .upload_lane_async_into(&lane_b, fill_b.slot_mut())
        .unwrap();
    assert_eq!(run_with_weights(&mut slot_a, fill_b.weights_ref()), ref_b);
    cache.commit_fill(fill_b, &slot_a.stream).unwrap();

    // Hit A and B while adjacent slot 1 holds live poison -> promotes A and B to Protected
    // and confirms 100% bit-exact isolation from adjacent slot 1.
    for &(eid, expected) in &[(0_u16, &ref_a), (2_u16, &ref_b)] {
        let hit = match cache.prepare_access(0, eid, VramAccessMode::Decode, &stream_b) {
            VramPreparedAccess::Hit(l) => l,
            _ => panic!("expected Hit for clean expert {eid}"),
        };
        slot_b.stream.wait(hit.last_use_event()).unwrap();
        assert_eq!(
            &run_with_weights(&mut slot_b, hit.weights_ref()),
            expected,
            "adjacent poisoned slot contaminated Hit for expert {eid}"
        );
        cache.release_hit(hit, &slot_b.stream).unwrap();
    }

    // 2. Evict Probation poison slot 1 for expert C (eid=3), write partial poison bytes directly
    //    into the slot, then abort_fill: neither evicted P nor aborted C may become resident,
    //    and adjacent slots A & B must stay bit-exact.
    let mut fill_c = match cache.prepare_access(0, 3, VramAccessMode::Decode, &stream_a) {
        VramPreparedAccess::AdmitFill(l) => l,
        _ => panic!("expected AdmitFill evicting Probation poison slot 1"),
    };
    slot_a.stream.wait(fill_c.last_use_event()).unwrap();
    fill_c
        .slot_mut()
        .w1
        .copy_from_host(&slot_a.stream, &vec![0x77_u8; w1_b])
        .unwrap();
    fill_c
        .slot_mut()
        .w1_scale
        .copy_from_host(&slot_a.stream, &vec![134_u8; w1s_b])
        .unwrap();
    cache.abort_fill(fill_c, &slot_a.stream).unwrap();
    assert!(
        !cache.is_resident(0, 1),
        "evicted poison expert P still resident"
    );
    assert!(
        !cache.is_resident(0, 3),
        "aborted expert C exposed as resident"
    );
    assert_eq!(cache.allocated_slots(), 3);
    assert_eq!(cache.stats().aborted_fills, 1);

    // 3. Reclaim the poisoned free slot 1 for expert D (eid=4): full upload must overwrite all
    //    prior poison bytes and match `ref_d` 100% bit-exact on both Fill and cross-stream Hit.
    let mut fill_d = match cache.prepare_access(0, 4, VramAccessMode::Decode, &stream_a) {
        VramPreparedAccess::AdmitFill(l) => l,
        _ => panic!("expected AdmitFill reclaiming poisoned free slot 1"),
    };
    assert_eq!(
        cache.allocated_slots(),
        3,
        "must reuse free slot 1 rather than allocating a 4th slot"
    );
    slot_a.stream.wait(fill_d.last_use_event()).unwrap();
    slot_a
        .upload_lane_async_into(&lane_d, fill_d.slot_mut())
        .unwrap();
    assert_eq!(
        run_with_weights(&mut slot_a, fill_d.weights_ref()),
        ref_d,
        "residual poison contaminated reclaimed slot during Fill"
    );
    cache.commit_fill(fill_d, &slot_a.stream).unwrap();

    let hit_d = match cache.prepare_access(0, 4, VramAccessMode::Decode, &stream_b) {
        VramPreparedAccess::Hit(l) => l,
        _ => panic!("expected Hit for reclaimed expert D"),
    };
    slot_b.stream.wait(hit_d.last_use_event()).unwrap();
    assert_eq!(
        run_with_weights(&mut slot_b, hit_d.weights_ref()),
        ref_d,
        "residual poison contaminated cross-stream Hit on reclaimed slot"
    );
    cache.release_hit(hit_d, &slot_b.stream).unwrap();

    // 4. Bypass (miss) path when all 3 slots are pinned: pre-poison temporary bypass `ExpertSlot`
    //    buffers before uploading `lane_e`, verify Bypass output matches `ref_e` bit-exact and
    //    leaves pinned resident slots A, B, D completely untouched.
    let pin_a = match cache.prepare_access(0, 0, VramAccessMode::Decode, &stream_a) {
        VramPreparedAccess::Hit(l) => l,
        _ => panic!("expected pin Hit A"),
    };
    let pin_b = match cache.prepare_access(0, 2, VramAccessMode::Decode, &stream_a) {
        VramPreparedAccess::Hit(l) => l,
        _ => panic!("expected pin Hit B"),
    };
    let pin_d = match cache.prepare_access(0, 4, VramAccessMode::Decode, &stream_a) {
        VramPreparedAccess::Hit(l) => l,
        _ => panic!("expected pin Hit D"),
    };
    assert!(matches!(
        cache.prepare_access(0, 5, VramAccessMode::Decode, &stream_b),
        VramPreparedAccess::Bypass
    ));
    // Pre-poison bypass slot's own device buffers before uploading clean `lane_e`.
    slot_b.upload_lane_async(&lane_poison).unwrap();
    slot_b.stream.synchronize().unwrap();
    let bypass_got = run_baseline(&mut slot_b, &lane_e);
    assert_eq!(
        bypass_got, ref_e,
        "Bypass path retained residual poison bytes"
    );

    // Pinned resident slots must still evaluate 100% bit-exact after Bypass.
    slot_a.stream.wait(pin_a.last_use_event()).unwrap();
    assert_eq!(run_with_weights(&mut slot_a, pin_a.weights_ref()), ref_a);
    slot_a.stream.wait(pin_b.last_use_event()).unwrap();
    assert_eq!(run_with_weights(&mut slot_a, pin_b.weights_ref()), ref_b);
    slot_a.stream.wait(pin_d.last_use_event()).unwrap();
    assert_eq!(run_with_weights(&mut slot_a, pin_d.weights_ref()), ref_d);
    cache.release_hit(pin_a, &slot_a.stream).unwrap();
    cache.release_hit(pin_b, &slot_a.stream).unwrap();
    cache.release_hit(pin_d, &slot_a.stream).unwrap();
}
