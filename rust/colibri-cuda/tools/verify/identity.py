#!/usr/bin/env python3
"""Structured experiment identity capture and anti-drift comparison for NVMoE.

Pure standard-library tool inspired by autokernel/engine/identity.py:
- Captures git state, binary SHA-256, GPU hardware/driver, model dir, arm mode,
  and real Colibri/NVMoE runtime environment knobs into a deterministic JSON file.
- Compares baseline vs candidate identities across every flattened leaf
  (including extension fields and strict bool vs int type checks), rejecting
  parent/wildcard/unknown --arm-delta keys (exit 2) and failing closed on any
  undeclared drift (exit 4) with a single grep-friendly `VERDICT:` line.

Usage:
  python3 identity.py capture --out <identity.json> [options]
  python3 identity.py compare <baseline.json> <candidate.json> [--arm-delta k1,k2]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


SCHEMA_VERSION = "colibri-nvmoe-identity-v1"
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_DRIFT = 4

REQUIRED_STRING_FIELDS = (
    "schema",
    "git.commit",
    "hardware.gpu_name",
    "hardware.driver",
    "model.dir",
    "arm.mode",
    "arm.label",
)
OPTIONAL_STRING_FIELDS = (
    "git.source_manifest_sha256",
    "binary.path",
    "binary.sha256",
    "arm.var",
    "arm.order",
    "arm.arms",
)

# Real runtime performance/numerics knobs read by colibri-cuda & harness scripts.
# Per-run output paths (e.g. COLIBRI_V4_RESULT_JSONL) are intentionally excluded
# so two identical runs written to different tags produce zero false drift.
TRACKED_ENV_VARS = (
    "COLIBRI_ALLOW_UNVERIFIED_ARCH",
    "COLIBRI_CUBLAS_EXACT_LIB",
    "COLIBRI_V4_BATCHED_PREFILL",
    "COLIBRI_V4_BENCH_TELEMETRY",
    "COLIBRI_V4_CROSS_LAYER_PREFETCH",
    "COLIBRI_V4_FINAL_HEAD_THREADS",
    "COLIBRI_V4_FIXED_HOST_RESIDENT_GIB",
    "COLIBRI_V4_FIXED_RESIDENT_GIB",
    "COLIBRI_V4_FLASH_COMPRESSOR_ARENA",
    "COLIBRI_V4_FLASH_FANOUT_GPU_WINDOW",
    "COLIBRI_V4_FLASH_FINAL_HEAD_ARM",
    "COLIBRI_V4_FLASH_FIXED_SLOT",
    "COLIBRI_V4_FLASH_FP4_ACCUM_ARM",
    "COLIBRI_V4_FLASH_MHC_LINEAR_ARM",
    "COLIBRI_V4_FLASH_PREFETCH",
    "COLIBRI_V4_FLASH_PROMPT_CHUNK",
    "COLIBRI_V4_FLASH_ROUTED_FANOUT",
    "COLIBRI_V4_FLASH_ROUTER_LINEAR_ARM",
    "COLIBRI_V4_FLASH_ROUTER_SCORE_ARM",
    "COLIBRI_V4_GREEDY_STEPS",
    "COLIBRI_V4_MAX_CONTEXT",
    "COLIBRI_V4_PREFETCH_CAP",
    "COLIBRI_V4_PREFIX_CACHE",
    "COLIBRI_V4_PREFIX_CACHE_MIB",
    "COLIBRI_V4_ROUTED_EXPERT_CACHE",
    "COLIBRI_V4_ROUTED_READ_THREADS",
    "COLIBRI_V4_SPARSE_ATTN_ARM",
    "COLIBRI_V4_STREAM_READ_MODE",
    "COLIBRI_V4_VRAM_EXPERT_CACHE_SLOTS",
    "COLIBRI_V4_VRAM_HEADROOM_MIB",
)

_WILDCARD_CHARS = frozenset("*?[]")
_MISSING = object()


def _reject_json_constant(token: str):
    raise ValueError(f"non-finite JSON constant not allowed: {token}")


def flatten_identity(identity: dict, prefix: str = "") -> dict:
    """Flatten nested JSON objects to dotted leaf keys, preserving empty objects."""
    if not isinstance(identity, dict):
        raise ValueError("identity must be a JSON object")
    flat = {}
    for key, value in identity.items():
        if not isinstance(key, str) or not key or "." in key or "," in key:
            raise ValueError(
                "identity keys must be nonempty strings containing no dots or commas"
            )
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict) and value:
            flat.update(flatten_identity(value, path))
        else:
            flat[path] = value
    return flat


def validate_identity(identity: object) -> dict:
    """Validate structure, finiteness, and strict leaf types of an identity object."""
    if not isinstance(identity, dict):
        raise ValueError("identity must be a JSON object")
    try:
        json.dumps(identity, allow_nan=False)
    except (ValueError, TypeError):
        raise ValueError("identity must contain finite JSON values") from None
    flat = flatten_identity(identity)
    bad = [
        key
        for key in REQUIRED_STRING_FIELDS
        if not isinstance(flat.get(key), str) or not flat[key].strip()
    ]
    if type(flat.get("git.dirty")) is not bool:
        bad.append("git.dirty")
    for key in OPTIONAL_STRING_FIELDS:
        if key not in flat:
            bad.append(key)
        else:
            val = flat[key]
            if val is not None and (not isinstance(val, str) or not val.strip()):
                bad.append(key)
    if "arm.rounds" in flat:
        rounds = flat["arm.rounds"]
        if rounds is not None and (type(rounds) is not int or rounds < 1):
            bad.append("arm.rounds")
    if not isinstance(identity.get("env"), dict):
        bad.append("env")
    if bad:
        raise ValueError("missing or invalid identity keys: " + ", ".join(sorted(bad)))
    return identity


def load_identity(path: str | Path) -> dict:
    """Read and strictly validate an identity JSON file (rejecting NaN/Infinity)."""
    raw = Path(path).read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from None
    return validate_identity(parsed)


def _canonical_leaf(value: object) -> str:
    # json.dumps distinguishes bool vs int ('true' vs '1'), int vs float ('1' vs '1.0'),
    # and null vs string, while rejecting NaN/Infinity.
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def identity_differences(baseline: dict, candidate: dict) -> list[str]:
    """Return sorted dotted leaf keys that differ (value, type, addition, or removal)."""
    left, right = flatten_identity(baseline), flatten_identity(candidate)
    return sorted(
        key
        for key in left.keys() | right.keys()
        if key not in left
        or key not in right
        or _canonical_leaf(left[key]) != _canonical_leaf(right[key])
    )


def parse_arm_delta(raw: str | None) -> list[str]:
    """Parse a comma-separated --arm-delta leaf list, rejecting blanks and wildcards."""
    if raw is None or not raw.strip():
        return []
    keys = []
    seen = set()
    for part in raw.split(","):
        key = part.strip()
        if not key:
            raise ValueError("empty key in --arm-delta")
        if any(ch in _WILDCARD_CHARS for ch in key):
            raise ValueError(f"wildcards are not allowed in --arm-delta: {key!r}")
        if key not in seen:
            seen.add(key)
            keys.append(key)
    return keys


def validate_arm_delta(
    delta_keys: list[str], baseline: dict, candidate: dict
) -> None:
    """Require every --arm-delta entry to name an exact existing leaf key."""
    left = flatten_identity(baseline)
    right = flatten_identity(candidate)
    valid_leaves = set(left.keys()) | set(right.keys())
    for key in delta_keys:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("empty key in --arm-delta")
        if any(ch in _WILDCARD_CHARS for ch in key):
            raise ValueError(f"wildcards are not allowed in --arm-delta: {key!r}")
        if key not in valid_leaves:
            if any(leaf.startswith(key + ".") for leaf in valid_leaves):
                raise ValueError(
                    f"arm-delta key {key!r} is a parent object, not an exact leaf key"
                )
            raise ValueError(f"unknown arm-delta leaf key: {key!r}")


def compare_identities(
    baseline: dict, candidate: dict, arm_delta: list[str] | None = None
) -> dict:
    """Validate and compare two identities with an optional exact-leaf arm-delta allowlist."""
    validate_identity(baseline)
    validate_identity(candidate)
    deltas = list(arm_delta or [])
    validate_arm_delta(deltas, baseline, candidate)
    delta_set = set(deltas)
    left = flatten_identity(baseline)
    right = flatten_identity(candidate)
    all_diffs = identity_differences(baseline, candidate)
    allowed = [key for key in all_diffs if key in delta_set]
    drift = [key for key in all_diffs if key not in delta_set]
    details = {
        key: {
            "baseline": left.get(key, _MISSING),
            "candidate": right.get(key, _MISSING),
        }
        for key in all_diffs
    }
    return {
        "ok": len(drift) == 0,
        "all_diffs": all_diffs,
        "allowed_diffs": allowed,
        "drift_diffs": drift,
        "details": details,
    }


def sha256_file(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _run_cmd(args: list[str], cwd: Path | None = None) -> str | None:
    try:
        proc = subprocess.run(
            args,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def probe_git(repo: Path) -> tuple[str, bool | None]:
    commit_out = _run_cmd(["git", "-C", str(repo), "rev-parse", "HEAD"])
    commit = commit_out.strip() if commit_out and commit_out.strip() else "unknown"
    status_out = _run_cmd(["git", "-C", str(repo), "status", "--porcelain"])
    if status_out is None:
        return commit, None
    return commit, bool(status_out.strip())


def probe_gpu() -> tuple[str, str]:
    out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ]
    )
    if not out:
        return "unknown", "unknown"
    first = next((line.strip() for line in out.splitlines() if line.strip()), "")
    if not first or "," not in first:
        return "unknown", "unknown"
    name, driver = (part.strip() for part in first.split(",", 1))
    return (name or "unknown"), (driver or "unknown")


def capture_identity(
    *,
    repo: str | Path | None = None,
    binary: str | Path | None = None,
    model_dir: str | None = None,
    mode: str = "manual",
    label: str = "default",
    arm_var: str | None = None,
    order: str | None = None,
    arms: str | None = None,
    rounds: int | None = None,
    gpu_name: str | None = None,
    gpu_driver: str | None = None,
    probe_gpu_hw: bool = True,
    git_commit: str | None = None,
    git_dirty: bool | None = None,
    source_manifest: str | Path | None = None,
    extra_env: list[str] | None = None,
    environ: dict[str, str] | None = None,
) -> dict:
    """Collect a structured, deterministic identity snapshot for the current run."""
    env_src = os.environ if environ is None else environ
    repo_path = Path(repo).resolve() if repo is not None else Path(__file__).resolve().parents[4]

    if git_commit is None or git_dirty is None:
        probed_commit, probed_dirty = probe_git(repo_path)
        commit = probed_commit if git_commit is None else git_commit
        dirty = probed_dirty if git_dirty is None else git_dirty
    else:
        commit = git_commit
        dirty = git_dirty

    if dirty is None:
        raise ValueError(
            f"failed to determine git.dirty: git status --porcelain failed in {repo_path}"
        )
    if type(dirty) is not bool:
        raise ValueError("git.dirty must be a boolean")

    manifest_sha = None
    manifest_path = (
        Path(source_manifest)
        if source_manifest is not None
        else repo_path / "rust" / ".source-identity.manifest"
    )
    if manifest_path.is_file():
        manifest_sha = sha256_file(manifest_path)
    elif env_src.get("COLIBRI_SOURCE_IDENTITY"):
        manifest_sha = env_src["COLIBRI_SOURCE_IDENTITY"].strip() or None

    binary_path_str = None
    binary_sha = None
    if binary is not None:
        bin_path = Path(binary)
        if not bin_path.is_file():
            raise ValueError(f"binary does not exist: {binary}")
        binary_path_str = str(bin_path)
        binary_sha = sha256_file(bin_path)

    if gpu_name is None or gpu_driver is None:
        probed_name, probed_driver = probe_gpu() if probe_gpu_hw else ("unknown", "unknown")
        hw_name = probed_name if gpu_name is None else gpu_name
        hw_driver = probed_driver if gpu_driver is None else gpu_driver
    else:
        hw_name = gpu_name
        hw_driver = gpu_driver

    resolved_model = (
        model_dir
        if model_dir is not None and model_dir.strip()
        else (env_src.get("COLIBRI_DSV4_MODEL_DIR") or "unset")
    )

    env_names = set(TRACKED_ENV_VARS)
    if arm_var and arm_var.strip():
        env_names.add(arm_var.strip())
    for name in extra_env or ():
        cleaned = name.strip()
        if cleaned:
            env_names.add(cleaned)
    env_snapshot = {name: env_src.get(name) for name in sorted(env_names)}

    identity = {
        "schema": SCHEMA_VERSION,
        "git": {
            "commit": commit,
            "dirty": dirty,
            "source_manifest_sha256": manifest_sha,
        },
        "binary": {
            "path": binary_path_str,
            "sha256": binary_sha,
        },
        "hardware": {
            "gpu_name": hw_name,
            "driver": hw_driver,
        },
        "model": {
            "dir": resolved_model,
        },
        "arm": {
            "mode": mode,
            "label": label,
            "var": arm_var.strip() if arm_var and arm_var.strip() else None,
            "order": order.strip() if order and order.strip() else None,
            "arms": arms.strip() if arms and arms.strip() else None,
            "rounds": rounds,
        },
        "env": env_snapshot,
    }
    return validate_identity(identity)


def _format_value(value: object) -> str:
    if value is _MISSING:
        return "<missing>"
    return _canonical_leaf(value)


def _parse_optional_bool(raw: str | None) -> bool | None:
    if raw is None:
        return None
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes"):
        return True
    if lowered in ("0", "false", "no"):
        return False
    raise ValueError(f"invalid boolean value: {raw!r}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capture and anti-drift compare NVMoE experiment identities."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cap = sub.add_parser("capture", help="Capture current experiment identity JSON.")
    cap.add_argument("--out", default=None, help="Output identity JSON path (stdout if omitted).")
    cap.add_argument("--repo", default=None, help="Git repository root.")
    cap.add_argument("--binary", default=None, help="Built colibri-cuda binary path.")
    cap.add_argument("--model-dir", default=None, help="Model directory path.")
    cap.add_argument("--mode", default="manual", help="Harness mode (e.g. delivery_arm, serve_arm).")
    cap.add_argument("--label", default="default", help="Arm label.")
    cap.add_argument("--arm-var", default=None, help="Arm toggle env var name.")
    cap.add_argument("--order", default=None, help="Execution order (e.g. on-first, off-first).")
    cap.add_argument("--arms", default=None, help="Serve arm list (e.g. 'off on').")
    cap.add_argument("--rounds", type=int, default=None, help="Serve round count.")
    cap.add_argument("--gpu-name", default=None, help="Override GPU name.")
    cap.add_argument("--gpu-driver", default=None, help="Override GPU driver version.")
    cap.add_argument(
        "--no-probe-gpu",
        action="store_true",
        help="Skip invoking nvidia-smi when GPU overrides are omitted.",
    )
    cap.add_argument("--git-commit", default=None, help="Override git commit.")
    cap.add_argument("--git-dirty", default=None, help="Override git dirty flag (true/false).")
    cap.add_argument("--source-manifest", default=None, help="Override .source-identity.manifest path.")
    cap.add_argument(
        "--extra-env",
        default=None,
        help="Comma-separated extra env var names to include in env snapshot.",
    )

    cmp_p = sub.add_parser("compare", help="Compare baseline and candidate identity JSON files.")
    cmp_p.add_argument("baseline", help="Baseline identity.json path.")
    cmp_p.add_argument("candidate", help="Candidate identity.json path.")
    cmp_p.add_argument(
        "--arm-delta",
        default=None,
        help="Comma-separated exact dotted leaf keys explicitly allowed to differ.",
    )
    return parser


def main(argv: list[str] | None = None, stream=None) -> int:
    out = sys.stdout if stream is None else stream
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_USAGE

    if args.command == "capture":
        try:
            extra_env = (
                [p.strip() for p in args.extra_env.split(",") if p.strip()]
                if args.extra_env
                else None
            )
            identity = capture_identity(
                repo=args.repo,
                binary=args.binary,
                model_dir=args.model_dir,
                mode=args.mode,
                label=args.label,
                arm_var=args.arm_var,
                order=args.order,
                arms=args.arms,
                rounds=args.rounds,
                gpu_name=args.gpu_name,
                gpu_driver=args.gpu_driver,
                probe_gpu_hw=not args.no_probe_gpu,
                git_commit=args.git_commit,
                git_dirty=_parse_optional_bool(args.git_dirty),
                source_manifest=args.source_manifest,
                extra_env=extra_env,
            )
        except ValueError as exc:
            print(f"VERDICT: FAIL invalid {exc}", file=out)
            return EXIT_USAGE

        payload = json.dumps(identity, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.out:
            target = Path(args.out)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(payload, encoding="utf-8")
            print(f"identity captured: {target}", file=out)
        else:
            out.write(payload)
        return EXIT_OK

    if args.command == "compare":
        try:
            baseline = load_identity(args.baseline)
            candidate = load_identity(args.candidate)
            delta_keys = parse_arm_delta(args.arm_delta)
            result = compare_identities(baseline, candidate, arm_delta=delta_keys)
        except (OSError, ValueError) as exc:
            print(f"VERDICT: FAIL invalid {exc}", file=out)
            return EXIT_USAGE

        for key in result["allowed_diffs"]:
            pair = result["details"][key]
            print(
                f"DELTA {key}: baseline={_format_value(pair['baseline'])} "
                f"candidate={_format_value(pair['candidate'])}",
                file=out,
            )
        for key in result["drift_diffs"]:
            pair = result["details"][key]
            print(
                f"DRIFT {key}: baseline={_format_value(pair['baseline'])} "
                f"candidate={_format_value(pair['candidate'])}",
                file=out,
            )
        if not result["ok"]:
            keys_csv = ",".join(result["drift_diffs"])
            print(
                f"VERDICT: FAIL drift count={len(result['drift_diffs'])} keys={keys_csv}",
                file=out,
            )
            return EXIT_DRIFT
        if result["allowed_diffs"]:
            allowed_csv = ",".join(result["allowed_diffs"])
            print(f"VERDICT: PASS identical (arm_delta={allowed_csv})", file=out)
        else:
            print("VERDICT: PASS identical", file=out)
        return EXIT_OK

    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
