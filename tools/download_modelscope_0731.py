#!/usr/bin/env python3
"""从魔搭下载并校验 DeepSeek-V4-Flash-0731 权重。

下载在 WSL 原生 ext4 目录中完成，使用逐文件临时名和同文件系统改名。
脚本不会删除旧模型；调用者可在新模型校验完成后再清理旧目录。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import shutil
import subprocess
import urllib.parse
import urllib.request


MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"
UPSTREAM_REVISION = "9e165c30e2704aec5d9d593cce3eebd58bbef1cb"
MODELSCOPE_REVISION = "master"
API = (
    "https://www.modelscope.cn/api/v1/models/"
    f"{MODEL}/repo/files?Revision={MODELSCOPE_REVISION}&Recursive=true"
)
RESOLVE = f"https://www.modelscope.cn/api/v1/models/{MODEL}/resolve/{MODELSCOPE_REVISION}/"
MIN_TARGET_FREE_BYTES = 80 * 1024**3
MIN_HOST_C_FREE_BYTES = 80 * 1024**3
HOST_C_PATH = Path("/mnt/c")
MOUNTINFO_PATH = Path("/proc/self/mountinfo")
FORBIDDEN_DRVFS_DRIVES = frozenset({"c", "d"})


def _unescape_mountinfo_path(raw: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), raw)


def _normalize_posix_path(path_str: str) -> str:
    # 先折叠重复斜杠（含 POSIX 保留的双前导斜杠 //mnt/c/...），再做词法归一化。
    collapsed = re.sub(r"/+", "/", str(path_str))
    return posixpath.normpath(collapsed)


def _is_forbidden_drvfs_path(path: Path | str) -> bool:
    normalized = _normalize_posix_path(str(path))
    parts = PurePosixPath(normalized).parts
    return (
        len(parts) >= 3
        and parts[0] == "/"
        and parts[1].lower() == "mnt"
        and parts[2].lower() in FORBIDDEN_DRVFS_DRIVES
    )


def _path_is_under(path: PurePosixPath, mountpoint: PurePosixPath) -> bool:
    if mountpoint == PurePosixPath("/"):
        return path.is_absolute()
    return path == mountpoint or mountpoint in path.parents


def find_mount_info(
    path: Path | str,
    mountinfo_text: str,
) -> tuple[str, str, str] | None:
    """Parse /proc/self/mountinfo and return (mountpoint, fstype, source) for longest match."""
    target = PurePosixPath(_normalize_posix_path(str(path)))
    best: tuple[tuple[int, int], str, str, str] | None = None
    for line in mountinfo_text.splitlines():
        if " - " not in line:
            continue
        mount_part, fs_part = line.split(" - ", 1)
        mount_fields = mount_part.split()
        fs_fields = fs_part.split()
        if len(mount_fields) < 5 or len(fs_fields) < 2:
            continue
        mountpoint_str = _normalize_posix_path(_unescape_mountinfo_path(mount_fields[4]))
        mountpoint = PurePosixPath(mountpoint_str)
        if not _path_is_under(target, mountpoint):
            continue
        rank = (len(mountpoint.parts), len(mountpoint_str))
        if best is None or rank >= best[0]:
            best = (rank, mountpoint_str, fs_fields[0], fs_fields[1])
    if best is None:
        return None
    return (best[1], best[2], best[3])


def validate_directory_name(directory: str) -> str:
    """Validate --directory is a non-empty single-segment relative directory name."""
    if (
        not isinstance(directory, str)
        or not directory
        or not directory.strip()
        or directory in {".", ".."}
        or "/" in directory
        or "\\" in directory
        or "\x00" in directory
    ):
        raise ValueError(f"非法目标目录名（必须为单段相对目录名）: {directory!r}")
    return directory


def validate_relative_file_path(relative: str) -> Path:
    """Validate remote file record Path is a safe relative path without traversal."""
    if (
        not isinstance(relative, str)
        or not relative
        or "\x00" in relative
        or "\\" in relative
    ):
        raise ValueError(f"非法远端文件路径: {relative!r}")
    posix = PurePosixPath(relative)
    if posix.is_absolute():
        raise ValueError(f"拒绝绝对远端文件路径: {relative!r}")
    raw_parts = relative.split("/")
    if any(part in {"", ".", ".."} for part in raw_parts):
        raise ValueError(f"拒绝包含非法路径分量的远端文件路径: {relative!r}")
    return Path(*raw_parts)


def validate_download_root(
    root: Path | str,
    mountinfo_text: str | None = None,
) -> Path:
    """Validate download root matches Rust v4_state block-backed ext4 rules."""
    root_path = Path(root)
    if _is_forbidden_drvfs_path(root_path):
        raise ValueError(f"拒绝 Windows 挂载路径 (DrvFS): {root_path}")
    if root_path.is_symlink():
        raise ValueError(f"拒绝符号链接下载根目录: {root_path}")

    canonical = root_path.resolve(strict=False)
    if _is_forbidden_drvfs_path(canonical):
        raise ValueError(f"拒绝 Windows 挂载路径 (DrvFS): {canonical}")
    if canonical.exists() and not canonical.is_dir():
        raise ValueError(f"下载根目录必须是目录: {canonical}")

    if mountinfo_text is None:
        mountinfo_text = MOUNTINFO_PATH.read_text(encoding="utf-8")

    mount = find_mount_info(canonical, mountinfo_text)
    if mount is None:
        raise ValueError(f"无法确定下载根目录的挂载信息: {canonical}")
    mountpoint, fstype, source = mount
    if fstype != "ext4" or not source.startswith("/dev/"):
        raise ValueError(
            f"下载根目录必须位于块设备 ext4 上: {canonical} "
            f"(mount={mountpoint}, fstype={fstype}, source={source})"
        )
    return canonical


def nearest_existing_dir(path: Path) -> Path:
    current = path
    while not current.exists():
        parent = current.parent
        if parent == current:
            break
        current = parent
    return current


def check_disk_space(
    target_root: Path,
    *,
    min_target_free_bytes: int = MIN_TARGET_FREE_BYTES,
    host_c_path: Path | None = HOST_C_PATH,
    min_host_c_free_bytes: int = MIN_HOST_C_FREE_BYTES,
    disk_usage_fn=shutil.disk_usage,
) -> None:
    target_probe = nearest_existing_dir(Path(target_root))
    target_free = disk_usage_fn(target_probe).free
    if target_free < min_target_free_bytes:
        raise RuntimeError(
            f"目标目录余量不足 ({target_probe}): "
            f"{target_free} bytes < {min_target_free_bytes} bytes"
        )
    if host_c_path is not None and host_c_path.exists():
        host_free = disk_usage_fn(host_c_path).free
        if host_free < min_host_c_free_bytes:
            raise RuntimeError(
                f"宿主 C 盘余量低于 {min_host_c_free_bytes // 1024**3} GiB: {host_free} bytes"
            )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_one(file_record: dict[str, object], partial: Path) -> int:
    relative = str(file_record["Path"])
    safe_rel = validate_relative_file_path(relative)
    expected_size = int(file_record.get("Size") or 0)
    expected_sha256 = str(file_record.get("Sha256") or "")
    partial_resolved = partial.resolve(strict=False)
    output = (partial_resolved / safe_rel).resolve(strict=False)
    if partial_resolved not in output.parents:
        raise ValueError(f"远端文件路径越界到目标目录之外: {relative!r}")
    temporary = output.with_name(output.name + ".part")

    if not (output.exists() and output.stat().st_size == expected_size):
        check_disk_space(
            partial,
            min_target_free_bytes=max(expected_size, MIN_TARGET_FREE_BYTES),
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        url = RESOLVE + urllib.parse.quote(safe_rel.as_posix(), safe="/")
        subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--retry",
                "8",
                "--retry-delay",
                "5",
                "--continue-at",
                "-",
                "--output",
                str(temporary),
                url,
            ],
            check=True,
        )
        actual_size = temporary.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(f"{relative}: 大小 {actual_size} != {expected_size}")
        os.replace(temporary, output)

    if output.stat().st_size != expected_size:
        raise RuntimeError(f"{relative}: 完成后大小不匹配")
    if expected_sha256:
        actual_sha256 = sha256_file(output)
        if actual_sha256 != expected_sha256:
            raise RuntimeError(f"{relative}: SHA256 {actual_sha256} != {expected_sha256}")
    print(f"校验通过 {relative} {expected_size} B", flush=True)
    return expected_size


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/mnt/colibri-native"))
    parser.add_argument(
        "--directory",
        default=f"deepseek-v4-flash-0731-{UPSTREAM_REVISION}",
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    try:
        directory = validate_directory_name(args.directory)
        root = validate_download_root(args.root)
        check_disk_space(root)
        partial = root / f".{directory}.partial"
        final = root / directory
        if final.exists():
            raise RuntimeError(f"目标目录已存在，不覆盖: {final}")
        partial.mkdir(parents=True, exist_ok=True)

        request = urllib.request.Request(API, headers={"User-Agent": "nvmoe-model-fetch/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            records = json.load(response)["Data"]["Files"]
        records = sorted((record for record in records if record.get("Type") == "blob"), key=lambda x: x["Path"])
        weight_bytes = sum(int(record.get("Size") or 0) for record in records if str(record["Path"]).endswith(".safetensors"))
        print(f"文件数={len(records)} 权重字节数={weight_bytes}", flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(fetch_one, record, partial) for record in records]
            total = sum(future.result() for future in concurrent.futures.as_completed(futures))
        print(f"全部文件校验通过，总字节数={total}", flush=True)

        provenance = {
            "source": "modelscope.cn",
            "model": MODEL,
            "modelscope_revision": MODELSCOPE_REVISION,
            "modelscope_commit": "f981a343464c25f82b901e5882716b3b2fa514de",
            "upstream_revision": UPSTREAM_REVISION,
            "files": len(records),
            "weight_bytes": weight_bytes,
        }
        (partial / ".modelscope-source.json").write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2) + "\n"
        )
        os.replace(partial, final)
        print(f"已发布 {final}", flush=True)
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
