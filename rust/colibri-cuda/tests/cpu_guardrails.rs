#[allow(dead_code)]
#[path = "../src/arch_preflight.rs"]
mod arch_preflight;
#[allow(dead_code)]
#[path = "../src/cublas_exact.rs"]
mod cublas_exact;
#[allow(dead_code)]
#[path = "../src/safetensors.rs"]
mod safetensors;
#[allow(dead_code)]
#[path = "../src/v4_expert.rs"]
mod v4_expert;
#[allow(dead_code)]
#[path = "../src/v4_fp4.rs"]
mod v4_fp4;
#[allow(dead_code)]
#[path = "../src/v4_router.rs"]
mod v4_router;
#[allow(dead_code)]
#[path = "../src/v4_serve.rs"]
mod v4_serve;
#[allow(dead_code)]
#[path = "../src/v4_spec.rs"]
mod v4_spec;
#[allow(dead_code)]
#[path = "../src/v4_state.rs"]
mod v4_state;

use std::ffi::OsStr;
use std::io::{BufReader, Cursor};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn flash_0731_config_json() -> serde_json::Value {
    serde_json::json!({
        "model_type": "deepseek_v4",
        "hidden_size": 4096,
        "vocab_size": 129280,
        "num_hidden_layers": 43,
        "num_attention_heads": 64,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 1024,
        "o_groups": 8,
        "o_lora_rank": 1024,
        "n_routed_experts": 256,
        "num_experts_per_tok": 6,
        "moe_intermediate_size": 2048,
        "num_hash_layers": 3,
        "index_topk": 512,
        "routed_scaling_factor": 1.5,
        "compress_ratios": [
            0, 0, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128,
            4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128,
            4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 0, 0, 0
        ],
        "dspark_block_size": 5,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [40, 41, 42],
        "dspark_markov_rank": 256
    })
}

fn unique_temp_parent(prefix: &str) -> PathBuf {
    let seq = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock after epoch")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "colibri-cpu-guardrails-{prefix}-{}-{nanos}-{seq}",
        std::process::id()
    ))
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn create_fake_flash_model_dir(prefix: &str) -> (TempDirGuard, PathBuf) {
    let parent = unique_temp_parent(prefix);
    let guard = TempDirGuard(parent.clone());
    let root = parent.join(v4_spec::FLASH_0731.model_dir_name());
    std::fs::create_dir_all(&root).expect("create fake Flash model dir");
    std::fs::write(root.join("model.safetensors.index.json"), b"{}").expect("write index");
    for number in 1..=v4_spec::FLASH_0731.shard_count {
        let name = v4_spec::FLASH_0731
            .shard_name(number)
            .expect("valid shard name");
        std::fs::write(root.join(name), [u8::try_from(number).unwrap()]).expect("write shard");
    }
    (guard, root)
}

#[test]
fn guardrail_v4_spec_flash_0731_geometry_and_config_validation() {
    let spec = &v4_spec::FLASH_0731;
    assert_eq!(spec.revision, "9e165c30e2704aec5d9d593cce3eebd58bbef1cb");
    assert_eq!(spec.shard_count, 48);
    assert_eq!(spec.layers, 43);
    assert_eq!(spec.hidden, 4_096);
    assert!(spec.base_only_no_speculation);
    assert_eq!(spec.route_scale(), 1.5_f32);
    assert_eq!(
        spec.model_dir_name(),
        "deepseek-v4-flash-0731-9e165c30e2704aec5d9d593cce3eebd58bbef1cb"
    );

    let valid = flash_0731_config_json();
    spec.validate_config(&valid).expect("valid Flash config");
    assert_eq!(
        v4_spec::profile_from_config_bytes(valid.to_string().as_bytes()).unwrap(),
        spec
    );

    // Reject wrong model_type, hidden_size, routed_scaling_factor, compress_ratios, and DSpark fields.
    for (field, bad_value) in [
        ("model_type", serde_json::json!("deepseek_v3")),
        ("hidden_size", serde_json::json!(7168)),
        ("num_hidden_layers", serde_json::json!(42)),
        ("n_routed_experts", serde_json::json!(384)),
        ("routed_scaling_factor", serde_json::json!(2.5)),
        ("dspark_block_size", serde_json::json!(4)),
        ("dspark_target_layer_ids", serde_json::json!([40, 41])),
    ] {
        let mut mutated = valid.clone();
        mutated[field] = bad_value;
        assert!(
            spec.validate_config(&mutated).is_err(),
            "Flash-0731 must reject mutated {field}"
        );
    }

    let mut bad_ratios = valid.clone();
    bad_ratios["compress_ratios"][2] = serde_json::json!(128);
    assert!(spec.validate_config(&bad_ratios).is_err());

    assert!(spec.shard_name(0).is_err());
    assert!(spec.shard_name(spec.shard_count + 1).is_err());
    assert!(
        spec.compression_ratio(spec.compression_ratios.len())
            .is_err()
    );
}

#[test]
fn guardrail_v4_fp4_nibble_decode_and_layout_bounds() {
    let table = [
        0.0_f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    for lo in 0_u8..16 {
        let hi = (lo + 5) & 0x0f;
        let packed = v4_fp4::PackedFp4E2M1x2(lo | (hi << 4));
        assert_eq!(v4_fp4::decode_fp4(packed, 0), table[lo as usize]);
        assert_eq!(v4_fp4::decode_fp4(packed, 1), table[hi as usize]);
    }
    assert_eq!(v4_fp4::decode_e8m0(126), 0.5);
    assert_eq!(v4_fp4::decode_e8m0(127), 1.0);
    assert_eq!(v4_fp4::decode_e8m0(128), 2.0);
    assert_eq!(v4_fp4::decode_e8m0(129), 4.0);

    // 2 rows x 64 cols => 64 packed bytes, 4 E8M0 scales.
    let packed: Vec<u8> = (0_u8..64)
        .map(|i| ((i % 16) << 4) | ((i + 1) % 16))
        .collect();
    let scales = [126_u8, 127, 128, 129];
    let layout = v4_fp4::Fp4E2M1x2Layout::new(&packed, &scales, 2, 64).expect("valid FP4 layout");
    assert_eq!(layout.logical_cols(), 64);
    assert_eq!(layout.element_len(), 128);
    assert_eq!(layout.packed_len(), 64);
    assert_eq!(layout.scale_len(), 4);

    let mut block_out = [0.0_f32; v4_fp4::FP4_BLOCK_ELEMENTS];
    layout
        .decode_block(1, 1, &mut block_out)
        .expect("decode row 1 block 1");
    let scale = v4_fp4::decode_e8m0(129);
    for (idx, &actual) in block_out.iter().enumerate() {
        let byte = v4_fp4::PackedFp4E2M1x2(packed[48 + idx / 2]);
        let expected = v4_fp4::decode_fp4(byte, idx % 2) * scale;
        assert_eq!(actual.to_bits(), expected.to_bits());
    }

    assert_eq!(
        layout.decode_block(2, 0, &mut block_out).unwrap_err(),
        v4_fp4::Fp4LayoutError::RowOutOfBounds { row: 2, rows: 2 }
    );
    assert_eq!(
        layout.decode_block(0, 2, &mut block_out).unwrap_err(),
        v4_fp4::Fp4LayoutError::BlockOutOfBounds {
            block: 2,
            blocks: 2,
        }
    );
    let mut short_out = [0.0_f32; 16];
    assert_eq!(
        layout.decode_block(0, 0, &mut short_out).unwrap_err(),
        v4_fp4::Fp4LayoutError::OutputLength {
            expected: 32,
            actual: 16,
        }
    );
    assert_eq!(
        v4_fp4::Fp4E2M1x2Layout::new(&[], &[], usize::MAX, 32).unwrap_err(),
        v4_fp4::Fp4LayoutError::ElementCountOverflow
    );
    assert_eq!(
        v4_fp4::Fp4E2M1x2Layout::new(&[0; 16], &[127, 127], 1, 32).unwrap_err(),
        v4_fp4::Fp4LayoutError::ScaleLength {
            expected: 1,
            actual: 2,
        }
    );
}

#[test]
fn guardrail_cublas_exact_abi_version_sha_and_path_checks() {
    assert_eq!(cublas_exact::EXPECTED_VERSION, 120_805);
    assert_eq!(cublas_exact::WORKSPACE_BYTES, 8_519_680);
    assert_eq!(cublas_exact::LIBRARY_SHA256.len(), 64);
    assert!(
        cublas_exact::LIBRARY_SHA256
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
    );

    assert!(cublas_exact::require_absolute_path(Path::new("/usr/lib/libcublas.so.12")).is_ok());
    assert!(cublas_exact::require_absolute_path(Path::new("libcublas.so.12")).is_err());
    assert!(cublas_exact::require_absolute_path(Path::new("./libcublas.so.12")).is_err());

    assert!(cublas_exact::validate_library_sha256(cublas_exact::LIBRARY_SHA256).is_ok());
    assert!(
        cublas_exact::validate_library_sha256(
            "0000000000000000000000000000000000000000000000000000000000000000"
        )
        .unwrap_err()
        .to_string()
        .contains("SHA-256 drift")
    );

    assert!(cublas_exact::validate_library_version(cublas_exact::EXPECTED_VERSION).is_ok());
    assert!(
        cublas_exact::validate_library_version(120_600)
            .unwrap_err()
            .to_string()
            .contains("version drift")
    );

    let pinned = Path::new("/opt/cuda/lib64/libcublas.so.12.8.4.1");
    let other = Path::new("/usr/lib/x86_64-linux-gnu/libcublas.so.12");
    assert!(cublas_exact::validate_resolved_paths(pinned, pinned, pinned).is_ok());
    assert!(cublas_exact::validate_resolved_paths(pinned, other, pinned).is_err());
    assert!(cublas_exact::validate_resolved_paths(pinned, pinned, other).is_err());

    assert_eq!(
        cublas_exact::validate_sgemm_mn1_geometry(cublas_exact::WORKSPACE_BYTES, 256, 4_096)
            .unwrap(),
        (256, 4_096)
    );
    assert!(
        cublas_exact::validate_sgemm_mn1_geometry(cublas_exact::WORKSPACE_BYTES - 1, 256, 4_096)
            .is_err()
    );
    assert!(
        cublas_exact::validate_sgemm_mn1_geometry(cublas_exact::WORKSPACE_BYTES, 0, 4_096).is_err()
    );
    assert!(
        cublas_exact::validate_sgemm_mn1_geometry(cublas_exact::WORKSPACE_BYTES, 256, 0).is_err()
    );
    assert!(
        cublas_exact::validate_sgemm_mn1_geometry(cublas_exact::WORKSPACE_BYTES, usize::MAX, 4_096)
            .is_err()
    );
}

#[test]
fn guardrail_v4_serve_submit_validation_and_framing() {
    let base = v4_serve::Submit {
        request_id: "req-1".into(),
        cache_slot: 0,
        payload: "[]".into(),
        max_tokens: 16,
        temperature: 0.0,
        top_p: 1.0,
        grammar_bytes: 0,
    };
    assert!(v4_serve::validate_submit_with_max_context(&base, 1, 16).is_ok());
    assert_eq!(
        v4_serve::validate_submit_with_max_context(&base, 2, 16).unwrap_err(),
        "CONTEXT_EXCEEDED 17 16"
    );
    assert_eq!(
        v4_serve::validate_submit_with_max_context(&base, usize::MAX, 8_192).unwrap_err(),
        format!("CONTEXT_EXCEEDED {} 8192", usize::MAX)
    );

    let mut bad_slot = v4_serve::Submit {
        cache_slot: 1,
        request_id: base.request_id.clone(),
        payload: base.payload.clone(),
        ..base
    };
    assert_eq!(
        v4_serve::validate_submit_with_max_context(&bad_slot, 4, 128).unwrap_err(),
        "KV_SLOTS_1_REQUIRED"
    );
    bad_slot.cache_slot = 0;

    bad_slot.temperature = f32::NAN;
    assert_eq!(
        v4_serve::validate_submit_with_max_context(&bad_slot, 4, 128).unwrap_err(),
        "TEMPERATURE_MUST_BE_0"
    );
    bad_slot.temperature = 0.0;

    for bad_top_p in [-0.01_f32, 1.01, f32::NAN, f32::INFINITY] {
        bad_slot.top_p = bad_top_p;
        assert_eq!(
            v4_serve::validate_submit_with_max_context(&bad_slot, 4, 128).unwrap_err(),
            "TOP_P_OUT_OF_RANGE"
        );
    }
    bad_slot.top_p = 0.5;

    bad_slot.grammar_bytes = 4;
    assert_eq!(
        v4_serve::validate_submit_with_max_context(&bad_slot, 4, 128).unwrap_err(),
        "DSPARK_AND_GRAMMAR_DEFERRED"
    );
    bad_slot.grammar_bytes = 0;

    bad_slot.max_tokens = 0;
    assert_eq!(
        v4_serve::validate_submit_with_max_context(&bad_slot, 4, 128).unwrap_err(),
        "MAX_TOKENS_MUST_BE_POSITIVE"
    );

    // Oversized frame (> 16 MiB) and missing newline terminator are rejected by read_command.
    let huge = format!("SUBMIT r1 0 {} 1 0 1\n", v4_serve::MAX_PAYLOAD_BYTES + 1);
    let mut reader = BufReader::new(Cursor::new(huge.as_bytes()));
    assert!(v4_serve::read_command(&mut reader).is_err());

    let mut no_newline = BufReader::new(Cursor::new(b"SUBMIT r2 0 2 1 0 1\n[]X".as_slice()));
    assert!(v4_serve::read_command(&mut no_newline).is_err());

    let mut error_wire = Vec::new();
    v4_serve::write_error(&mut error_wire, "r3", "line1\r\nline2").expect("write error");
    assert_eq!(error_wire, b"ERROR r3 line1  line2\n");
}

#[test]
fn guardrail_v4_state_validate_model_dir_with_storage_and_shards() {
    let flash_spec = &v4_spec::FLASH_0731;

    // DrvFS paths under /mnt/c and /mnt/d are rejected before any filesystem metadata access.
    for forbidden in [
        "/mnt/c/models/deepseek-v4-flash-0731-9e165c30e2704aec5d9d593cce3eebd58bbef1cb",
        "/mnt/d/deepseek-v4-flash-0731-9e165c30e2704aec5d9d593cce3eebd58bbef1cb",
    ] {
        let err = v4_state::validate_model_dir_with(flash_spec, Path::new(forbidden), "")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("DrvFS"),
            "expected DrvFS rejection for {forbidden}: {err}"
        );
    }

    let (parent_guard, root) = create_fake_flash_model_dir("flash-ok");
    let parent = &parent_guard.0;
    let fake_flash_spec = v4_spec::V4Spec {
        shard_bytes: 48,
        ..v4_spec::FLASH_0731
    };

    // Longest-prefix mountpoint match chooses the ext4 mount over a root tmpfs entry.
    let mountinfo = format!(
        "10 1 0:1 / / rw - tmpfs tmpfs rw\n\
         20 10 8:16 / {} rw - ext4 /dev/sdb rw\n",
        parent.display()
    );
    let source = v4_state::validate_model_dir_with(&fake_flash_spec, &root, &mountinfo)
        .expect("ext4 block-backed mount must pass");
    assert_eq!(source, "/dev/sdb");

    // Exact pinned shard byte count check catches truncated/fake shards.
    let byte_err = v4_state::validate_model_dir_with(flash_spec, &root, &mountinfo)
        .unwrap_err()
        .to_string();
    assert!(
        byte_err.contains("V4 pinned shard bytes 48 != 166886535336"),
        "unexpected byte error: {byte_err}"
    );

    // Non-ext4 or non-/dev/ mounts are rejected.
    for bad_mount in [
        format!("20 10 0:2 / {} rw - 9p drvfs rw\n", parent.display()),
        format!("20 10 0:2 / {} rw - tmpfs tmpfs rw\n", parent.display()),
        format!("20 10 0:2 / {} rw - ext4 overlay rw\n", parent.display()),
    ] {
        let err = v4_state::validate_model_dir_with(&fake_flash_spec, &root, &bad_mount)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("block-backed ext4"),
            "expected ext4 rejection for {bad_mount:?}: {err}"
        );
    }
    assert!(
        v4_state::validate_model_dir_with(&fake_flash_spec, &root, "")
            .unwrap_err()
            .to_string()
            .contains("mount identity is unavailable")
    );

    // Symlinked model root directory is rejected.
    let symlink_root = parent.join("symlink-root");
    std::os::unix::fs::symlink(&root, &symlink_root).expect("create symlink root");
    assert!(
        v4_state::validate_model_dir_with(&fake_flash_spec, &symlink_root, &mountinfo)
            .unwrap_err()
            .to_string()
            .contains("not a symlink")
    );

    // Wrong directory name (unpinned revision) is rejected.
    let wrong_dir = parent.join("deepseek-v4-flash-0731-wrongrev");
    std::fs::create_dir_all(&wrong_dir).expect("create wrong rev dir");
    assert!(
        v4_state::validate_model_dir_with(&fake_flash_spec, &wrong_dir, &mountinfo)
            .unwrap_err()
            .to_string()
            .contains("not the pinned revision")
    );

    // Symlinked shard is rejected.
    let last_shard = root.join(flash_spec.shard_name(48).unwrap());
    let prev_shard = root.join(flash_spec.shard_name(47).unwrap());
    std::fs::remove_file(&last_shard).expect("remove last shard");
    std::os::unix::fs::symlink(&prev_shard, &last_shard).expect("symlink shard");
    assert!(
        v4_state::validate_model_dir_with(&fake_flash_spec, &root, &mountinfo)
            .unwrap_err()
            .to_string()
            .contains("non-symlink")
    );

    // Missing shard is rejected.
    std::fs::remove_file(&last_shard).expect("remove symlink shard");
    assert!(
        v4_state::validate_model_dir_with(&fake_flash_spec, &root, &mountinfo)
            .unwrap_err()
            .to_string()
            .contains("missing pinned source")
    );
}

#[test]
fn guardrail_compute_capability_sm120_preflight() {
    // Supported architectures (>= sm_120) pass without override.
    assert!(arch_preflight::validate_compute_capability(12, 0, false).is_ok());
    assert!(arch_preflight::validate_compute_capability(12, 1, false).is_ok());
    assert!(arch_preflight::validate_compute_capability(13, 0, false).is_ok());

    // Pre-Blackwell architectures fail with actionable diagnostics unless overridden.
    for (major, minor, arch) in [
        (8, 6, "sm_86"),
        (8, 9, "sm_89"),
        (9, 0, "sm_90"),
        (11, 9, "sm_119"),
    ] {
        let err = arch_preflight::validate_compute_capability(major, minor, false)
            .expect_err("pre-sm_120 must fail without override");
        assert!(err.contains(arch), "error must name {arch}: {err}");
        assert!(err.contains("sm_120"), "error must name sm_120: {err}");
        assert!(
            err.contains("Blackwell"),
            "error must mention Blackwell: {err}"
        );
        assert!(
            err.contains("12.8+"),
            "error must mention CUDA 12.8+: {err}"
        );
        assert!(
            err.contains(&format!(
                "--arch {arch}` and set COLIBRI_ALLOW_UNVERIFIED_ARCH=1"
            )),
            "error must suggest rebuilding with --arch and setting override env: {err}"
        );

        assert!(
            arch_preflight::validate_compute_capability(major, minor, true).is_ok(),
            "{arch} must pass when allow_unverified=true"
        );
    }

    // Env parser accepts 1 / true (case-insensitive, trimmed) and rejects others.
    for truthy in ["1", " 1 ", "true", "TRUE", " True "] {
        assert!(
            arch_preflight::allow_unverified_arch_from_os(Some(OsStr::new(truthy))),
            "expected {truthy:?} to enable override"
        );
    }
    assert!(!arch_preflight::allow_unverified_arch_from_os(None));
    for falsy in ["", "0", "false", "FALSE", "yes", "2"] {
        assert!(
            !arch_preflight::allow_unverified_arch_from_os(Some(OsStr::new(falsy))),
            "expected {falsy:?} not to enable override"
        );
    }
}
