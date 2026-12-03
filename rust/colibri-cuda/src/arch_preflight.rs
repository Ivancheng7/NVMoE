//! Pure-CPU CUDA compute capability preflight rules.
//!
//! Kept free of `cuda_core` imports so zero-GPU integration tests can include
//! and verify the exact same runtime check logic directly.

pub const MIN_VERIFIED_COMPUTE_CAPABILITY: (i32, i32) = (12, 0);
pub const ALLOW_UNVERIFIED_ARCH_ENV: &str = "COLIBRI_ALLOW_UNVERIFIED_ARCH";

pub fn allow_unverified_arch_from_os(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|raw| {
        let text = raw.to_string_lossy();
        let trimmed = text.trim();
        trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
    })
}

pub fn validate_compute_capability(
    major: i32,
    minor: i32,
    allow_unverified: bool,
) -> Result<(), String> {
    if (major, minor) >= MIN_VERIFIED_COMPUTE_CAPABILITY || allow_unverified {
        return Ok(());
    }
    Err(format!(
        "unsupported GPU compute capability sm_{major}{minor}: default build target is \
         sm_120 (Blackwell) + CUDA 12.8+. Rebuild with `--arch sm_{major}{minor}` and set \
         {ALLOW_UNVERIFIED_ARCH_ENV}=1 to skip this check."
    ))
}
