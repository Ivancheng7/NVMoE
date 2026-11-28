use super::*;

pub(crate) fn parse_optional_one_flag(
    name: &str,
    value: Option<&std::ffi::OsStr>,
) -> Result<bool, Box<dyn Error>> {
    match value {
        None => Ok(false),
        Some(value) if value == "1" => Ok(true),
        Some(_) => Err(format!("{name} must be exactly 1 when set").into()),
    }
}

pub(crate) fn optional_one_flag(name: &str) -> Result<bool, Box<dyn Error>> {
    let value = std::env::var_os(name);
    parse_optional_one_flag(name, value.as_deref())
}

pub(crate) fn validate_flash_parity_stop_mode() -> Result<(), Box<dyn Error>> {
    if std::env::var_os("COLIBRI_V4_FLASH_PARITY_STOP_AFTER_LAYER").is_none() {
        return Ok(());
    }
    let base = optional_one_flag("COLIBRI_V4_FLASH_BASE")?;
    let serve = optional_one_flag("COLIBRI_V4_FLASH_SERVE")?;
    if !base || serve {
        return Err(
            "COLIBRI_V4_FLASH_PARITY_STOP_AFTER_LAYER is only valid when Flash base mode is the selected execution"
                .into(),
        );
    }
    Ok(())
}

/// Fan-out GPU-phase window: how many lanes may be inside their upload +
/// kernel section at the same time. Unset or 0 means unlimited, which is the
/// shipped shape; 1-6 bounds the six lanes. Reads are never gated by this.
pub(crate) fn fanout_gpu_window() -> Result<usize, Box<dyn Error>> {
    match std::env::var("COLIBRI_V4_FLASH_FANOUT_GPU_WINDOW") {
        Ok(value) => {
            let window = value.parse::<usize>()?;
            if window > 6 {
                return Err("COLIBRI_V4_FLASH_FANOUT_GPU_WINDOW must be at most 6 when set".into());
            }
            Ok(window)
        }
        Err(std::env::VarError::NotPresent) => Ok(0),
        Err(error) => Err(error.into()),
    }
}

pub(crate) fn parse_default_true_zero_one_flag(
    name: &str,
    value: Option<&std::ffi::OsStr>,
) -> Result<bool, Box<dyn Error>> {
    match value {
        None => Ok(true),
        Some(value) if value == "1" => Ok(true),
        Some(value) if value == "0" => Ok(false),
        Some(_) => Err(format!("{name} must be exactly 0 or 1 when set").into()),
    }
}
