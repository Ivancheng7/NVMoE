## Summary

Describe the problem and the smallest change that solves it.

## Validation

### Rust (`colibri-cuda`, main execution path)

- [ ] `cd rust && cargo fmt --check`
- [ ] `cd rust && RUSTC_WRAPPER="$PWD/rustc-human-wrapper.sh" cargo check --locked -p colibri-cuda --all-targets`
- [ ] `cd rust && RUSTC_WRAPPER="$PWD/rustc-human-wrapper.sh" cargo test --locked -p colibri-cuda --no-default-features --test v4_chat --test cpu_guardrails`
- [ ] `cd rust && RUSTC_WRAPPER="$PWD/rustc-human-wrapper.sh" cargo clippy --locked -p colibri-cuda --all-targets`
- [ ] `python3 -m unittest discover -s rust/colibri-cuda/tools -p 'test_*.py' -v`
- [ ] `python3 docs/assets/readme/generate_sm120_figures.py --check`
- [ ] Inference kernel / runtime changes verified on real `sm_120` hardware with `verify_baseline.py` and `outputs_match.py` (if applicable)

### Upstream C (`c/`)

- [ ] `make -C c check`
- [ ] CUDA changes were tested with `make -C c cuda-test` (if applicable)
- [ ] Performance claims include hardware, commands, and repeatable measurements

## Compatibility

- [ ] The default CPU build remains dependency-free
- [ ] No model files, generated binaries, or benchmark artifacts are included
