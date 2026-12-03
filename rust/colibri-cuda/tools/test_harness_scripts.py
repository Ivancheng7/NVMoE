#!/usr/bin/env python3
"""Unit tests for verification and weight-download harness scripts."""

from collections import namedtuple
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[2]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VERIFY_BASELINE = _load_module(
    "verify_baseline", TOOLS_DIR / "verify" / "verify_baseline.py"
)
OUTPUTS_MATCH = _load_module(
    "outputs_match", TOOLS_DIR / "verify" / "outputs_match.py"
)
IDENTITY = _load_module(
    "identity", TOOLS_DIR / "verify" / "identity.py"
)
DOWNLOAD_MODELSCOPE = _load_module(
    "download_modelscope_0731", REPO_ROOT / "tools" / "download_modelscope_0731.py"
)
SERVE_ARM_SUM = _load_module(
    "serve_arm_sum", TOOLS_DIR / "serve_arm_sum.py"
)

DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])
GIB = 1024**3


def make_baseline_record(**overrides):
    rec = {
        "model_revision": "9e165c30e2704aec5d9d593cce3eebd58bbef1cb",
        "layers": 43,
        "fp4_accum": "block32",
        "final_head": "gpu_bf16_resident",
        "peak_device_used_bytes": 9_123_456_789,
        "request_e2e_ns": 1_234_567_890,
        "requests": [
            {
                "stop_reason": "max_new_tokens",
                "generated_ids": [55222],
                "finals": [{"argmax": 55222}],
                "tokens": [
                    {
                        "hidden_bf16_digest": "5ed8bf88beae3cfe",
                        "ordered_layer_digest_sha256": "a" * 64,
                        "layers": list(range(43)),
                    }
                ],
            }
        ],
    }
    rec.update(overrides)
    return rec


def write_jsonl(path: Path, records) -> Path:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return path


class VerifyBaselineTest(unittest.TestCase):
    def test_default_accepts_gpu_and_canonical_cpu_final_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            for head in ("gpu_bf16_resident", "canonical_cpu_streamed_bf16"):
                with self.subTest(final_head=head):
                    rec = make_baseline_record(final_head=head)
                    ok, checks = VERIFY_BASELINE.evaluate_record(rec)
                    self.assertTrue(ok)
                    self.assertTrue(all(item[3] for item in checks))

                    path = write_jsonl(Path(tmp) / f"{head}.jsonl", [rec])
                    buf = io.StringIO()
                    rc = VERIFY_BASELINE.main([str(path)], stream=buf)
                    self.assertEqual(rc, 0)
                    output = buf.getvalue()
                    self.assertIn("VERDICT: baseline reproduces", output)
                    # Callers pipe verify_baseline.py through `tail -12`.
                    tail12 = "\n".join(output.splitlines()[-12:])
                    self.assertIn("argmax", tail12)
                    self.assertIn("final_head", tail12)
                    self.assertIn("VERDICT: baseline reproduces", tail12)

    def test_default_rejects_unknown_final_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = make_baseline_record(final_head="experimental_fp8_head")
            ok, checks = VERIFY_BASELINE.evaluate_record(rec)
            self.assertFalse(ok)
            head_check = next(item for item in checks if item[0] == "final_head")
            self.assertFalse(head_check[3])

            path = write_jsonl(Path(tmp) / "unknown.jsonl", [rec])
            buf = io.StringIO()
            rc = VERIFY_BASELINE.main([str(path)], stream=buf)
            self.assertEqual(rc, 1)
            self.assertIn("MISMATCH", buf.getvalue())
            self.assertIn("VERDICT: BASELINE BROKEN", buf.getvalue())

    def test_final_head_flag_enforces_exact_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            gpu_path = write_jsonl(
                Path(tmp) / "gpu.jsonl",
                [make_baseline_record(final_head="gpu_bf16_resident")],
            )
            cpu_path = write_jsonl(
                Path(tmp) / "cpu.jsonl",
                [make_baseline_record(final_head="canonical_cpu_streamed_bf16")],
            )

            self.assertEqual(
                VERIFY_BASELINE.main(
                    ["--final-head", "gpu_bf16_resident", str(gpu_path)],
                    stream=io.StringIO(),
                ),
                0,
            )
            self.assertEqual(
                VERIFY_BASELINE.main(
                    ["--final-head", "canonical_cpu_streamed_bf16", str(gpu_path)],
                    stream=io.StringIO(),
                ),
                1,
            )
            self.assertEqual(
                VERIFY_BASELINE.main(
                    [str(cpu_path), "--final-head", "canonical_cpu_streamed_bf16"],
                    stream=io.StringIO(),
                ),
                0,
            )
            self.assertEqual(
                VERIFY_BASELINE.main(
                    [str(cpu_path), "--final-head", "gpu_bf16_resident"],
                    stream=io.StringIO(),
                ),
                1,
            )

    def test_rejects_drift_in_pinned_fields(self):
        mutations = [
            ("argmax", lambda r: r["requests"][0]["finals"][0].__setitem__("argmax", 12345)),
            ("generated_ids[0]", lambda r: r["requests"][0]["generated_ids"].__setitem__(0, 12345)),
            (
                "hidden digest",
                lambda r: r["requests"][0]["tokens"][0].__setitem__(
                    "hidden_bf16_digest", "0000000000000000"
                ),
            ),
            ("executed layers", lambda r: r.__setitem__("layers", 42)),
            ("fp4_accum", lambda r: r.__setitem__("fp4_accum", "naive")),
            ("stop_reason", lambda r: r["requests"][0].__setitem__("stop_reason", "eos")),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for expected_label, mutate in mutations:
                with self.subTest(field=expected_label):
                    rec = copy.deepcopy(make_baseline_record())
                    mutate(rec)
                    ok, checks = VERIFY_BASELINE.evaluate_record(rec)
                    self.assertFalse(ok)
                    failed = [label for label, _, _, good in checks if not good]
                    self.assertEqual(failed, [expected_label])

                    path = write_jsonl(Path(tmp) / f"drift_{expected_label}.jsonl", [rec])
                    buf = io.StringIO()
                    self.assertEqual(VERIFY_BASELINE.main([str(path)], stream=buf), 1)
                    self.assertIn("VERDICT: BASELINE BROKEN", buf.getvalue())


class OutputsMatchTest(unittest.TestCase):
    @staticmethod
    def _make_run(peak_bytes=8_000_000_000, argmax=55222, digest="5ed8bf88beae3cfe", chain="a" * 64, layers=43):
        return {
            "peak_device_used_bytes": peak_bytes,
            "requests": [
                {
                    "finals": [{"argmax": argmax}, {"argmax": 100}],
                    "tokens": [
                        {
                            "hidden_bf16_digest": digest,
                            "ordered_layer_digest_sha256": chain,
                            "layers": list(range(layers)),
                        },
                        {
                            "hidden_bf16_digest": "1111222233334444",
                            "ordered_layer_digest_sha256": "b" * 64,
                            "layers": list(range(layers)),
                        },
                    ],
                }
            ],
        }

    def test_identical_outputs_and_peak_memory_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = write_jsonl(Path(tmp) / "ref.jsonl", [self._make_run()])
            cand = write_jsonl(Path(tmp) / "cand.jsonl", [self._make_run()])
            buf = io.StringIO()
            rc = OUTPUTS_MATCH.main([str(ref), str(cand)], stream=buf)
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("IDENTICAL", out)
            self.assertNotIn("DIFFERS", out)
            self.assertNotIn("delta=", out)

    def test_identical_outputs_with_different_peak_memory_succeeds_and_prints_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref_bytes = 8 * GIB
            cand_bytes = ref_bytes + 512 * 1024 * 1024
            ref = write_jsonl(Path(tmp) / "ref.jsonl", [self._make_run(peak_bytes=ref_bytes)])
            cand = write_jsonl(Path(tmp) / "cand.jsonl", [self._make_run(peak_bytes=cand_bytes)])

            comparison = OUTPUTS_MATCH.compare_outputs(
                OUTPUTS_MATCH.outputs(str(ref)),
                OUTPUTS_MATCH.outputs(str(cand)),
            )
            self.assertTrue(comparison["numeric_match"])
            self.assertEqual(comparison["mismatched_keys"], [])
            self.assertFalse(comparison["peak_match"])
            self.assertEqual(comparison["peak_delta_bytes"], 512 * 1024 * 1024)

            buf = io.StringIO()
            rc = OUTPUTS_MATCH.main([str(ref), str(cand)], stream=buf)
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("IDENTICAL", out)
            self.assertNotIn("DIFFERS", out)
            self.assertIn("peak device bytes:", out)
            self.assertIn(f"ref={ref_bytes}", out)
            self.assertIn(f"cand={cand_bytes}", out)
            self.assertIn(f"delta=+{512 * 1024 * 1024} B (+512.00 MiB)", out)

    def test_numeric_difference_returns_nonzero_and_reports_keys(self):
        cases = [
            ("hidden digests", {"digest": "deadbeefdeadbeef"}),
            ("layer chain", {"chain": "f" * 64}),
            ("argmax", {"argmax": 99999}),
            ("layers", {"layers": 42}),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ref = write_jsonl(Path(tmp) / "ref.jsonl", [self._make_run()])
            for key, kwargs in cases:
                with self.subTest(mismatched_key=key):
                    cand = write_jsonl(
                        Path(tmp) / f"cand_{key.replace(' ', '_')}.jsonl",
                        [self._make_run(peak_bytes=9 * GIB, **kwargs)],
                    )
                    buf = io.StringIO()
                    rc = OUTPUTS_MATCH.main([str(ref), str(cand)], stream=buf)
                    self.assertEqual(rc, 1)
                    out = buf.getvalue()
                    self.assertIn(f"DIFFERS: {key}", out)
                    self.assertNotIn("DIFFERS: peak device bytes", out)
                    self.assertIn("peak device bytes:", out)

    def test_empty_record_and_empty_tokens_rejected_not_identical(self):
        degenerate_records = [
            ("empty_object", {}),
            ("empty_requests", {"requests": []}),
            ("empty_tokens", {"requests": [{"tokens": [], "finals": []}]}),
            ("blank_token_dict", {"requests": [{"tokens": [{}], "finals": []}]}),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            valid = write_jsonl(Path(tmp) / "valid.jsonl", [self._make_run()])
            for name, rec in degenerate_records:
                with self.subTest(case=name):
                    bad = write_jsonl(Path(tmp) / f"{name}.jsonl", [rec])
                    # Both degenerate: must NOT report IDENTICAL.
                    buf_both = io.StringIO()
                    rc_both = OUTPUTS_MATCH.main([str(bad), str(bad)], stream=buf_both)
                    self.assertNotEqual(rc_both, 0)
                    self.assertNotIn("IDENTICAL", buf_both.getvalue())
                    self.assertIn("ERROR:", buf_both.getvalue())

                    # Valid ref vs degenerate candidate: must fail non-zero.
                    buf_cand = io.StringIO()
                    rc_cand = OUTPUTS_MATCH.main([str(valid), str(bad)], stream=buf_cand)
                    self.assertNotEqual(rc_cand, 0)
                    self.assertNotIn("IDENTICAL", buf_cand.getvalue())
                    self.assertIn("ERROR:", buf_cand.getvalue())

        empty_out = {
            "hidden digests": [],
            "layer chain": [],
            "argmax": [],
            "peak device bytes": 0,
            "layers": [],
        }
        with self.assertRaises(ValueError):
            OUTPUTS_MATCH.compare_outputs(empty_out, empty_out)

    def test_compare_outputs_excludes_bool_peak_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref_path = write_jsonl(Path(tmp) / "ref.jsonl", [self._make_run(peak_bytes=1)])
            ref_out = OUTPUTS_MATCH.outputs(str(ref_path))

            cand_bool = copy.deepcopy(ref_out)
            cand_bool["peak device bytes"] = True
            res = OUTPUTS_MATCH.compare_outputs(ref_out, cand_bool)
            self.assertTrue(res["numeric_match"])
            self.assertIsNone(res["peak_delta_bytes"])
            self.assertFalse(res["peak_match"])

            both_bool = copy.deepcopy(cand_bool)
            res_both_bool = OUTPUTS_MATCH.compare_outputs(cand_bool, both_bool)
            self.assertTrue(res_both_bool["numeric_match"])
            self.assertIsNone(res_both_bool["peak_delta_bytes"])
            self.assertFalse(res_both_bool["peak_match"])


SAMPLE_MOUNTINFO = "\n".join(
    [
        "80 65 8:48 / / rw,relatime - ext4 /dev/sdd rw,discard,errors=remount-ro,data=ordered",
        "76 80 0:32 / /mnt/wsl rw,relatime shared:1 - tmpfs none rw",
        "129 80 0:67 / /mnt/c rw,noatime - 9p C:\\134 rw,aname=drvfs",
        "130 80 0:68 / /mnt/e rw,noatime - drvfs E:\\134 rw",
        "131 80 0:69 / /mnt/share9p rw,noatime - 9p share rw",
        "138 80 0:72 / /tmp rw,nosuid,nodev - tmpfs tmpfs rw",
        "139 80 0:73 / /mnt/no-dev rw,relatime - ext4 none rw",
    ]
)


class DownloadModelscopeValidationTest(unittest.TestCase):
    def test_rejects_mnt_c_and_mnt_d_case_insensitively(self):
        bad_paths = [
            "/mnt/c",
            "/mnt/c/models",
            "/mnt/C/Users/test",
            "/mnt/d",
            "/mnt/d/models",
            "/mnt/D/weights",
            "/mnt/colibri-native/../c/escape",
            "/mnt/colibri-native/../D/escape",
        ]
        for raw in bad_paths:
            with self.subTest(path=raw):
                with self.assertRaisesRegex(ValueError, "DrvFS"):
                    DOWNLOAD_MODELSCOPE.validate_download_root(
                        Path(raw), mountinfo_text=SAMPLE_MOUNTINFO
                    )

    def test_rejects_9p_drvfs_tmpfs_and_non_block_ext4(self):
        bad_paths = [
            ("/mnt/e/models", "drvfs"),
            ("/mnt/share9p/models", "9p"),
            ("/tmp/models", "tmpfs"),
            ("/mnt/wsl/models", "tmpfs"),
            ("/mnt/no-dev/models", "none"),
        ]
        for raw, expected_token in bad_paths:
            with self.subTest(path=raw):
                with self.assertRaisesRegex(ValueError, expected_token):
                    DOWNLOAD_MODELSCOPE.validate_download_root(
                        Path(raw), mountinfo_text=SAMPLE_MOUNTINFO
                    )

    def test_allows_block_ext4_colibri_native(self):
        resolved = DOWNLOAD_MODELSCOPE.validate_download_root(
            Path("/mnt/colibri-native"), mountinfo_text=SAMPLE_MOUNTINFO
        )
        self.assertEqual(resolved, Path("/mnt/colibri-native"))

        dedicated_mountinfo = (
            SAMPLE_MOUNTINFO
            + "\n200 80 8:64 / /mnt/colibri-native rw,relatime - ext4 /dev/sde rw"
        )
        resolved_dedicated = DOWNLOAD_MODELSCOPE.validate_download_root(
            Path("/mnt/colibri-native/subdir"), mountinfo_text=dedicated_mountinfo
        )
        self.assertEqual(resolved_dedicated, Path("/mnt/colibri-native/subdir"))

        # Component boundary: /mnt/wsl2 must NOT match /mnt/wsl (tmpfs).
        resolved_sibling = DOWNLOAD_MODELSCOPE.validate_download_root(
            Path("/mnt/wsl2/models"), mountinfo_text=SAMPLE_MOUNTINFO
        )
        self.assertEqual(resolved_sibling, Path("/mnt/wsl2/models"))

    def test_rejects_symlink_root_and_parent_symlink_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            real_dir = tmp_path / "real"
            real_dir.mkdir()
            root_link = tmp_path / "root_link"
            root_link.symlink_to(real_dir)

            with self.assertRaisesRegex(ValueError, "符号链接"):
                DOWNLOAD_MODELSCOPE.validate_download_root(
                    root_link, mountinfo_text=SAMPLE_MOUNTINFO
                )

            escape_link = tmp_path / "escape_link"
            escape_link.symlink_to("/mnt/c/escape-target")
            with self.assertRaisesRegex(ValueError, "DrvFS"):
                DOWNLOAD_MODELSCOPE.validate_download_root(
                    escape_link / "nested", mountinfo_text=SAMPLE_MOUNTINFO
                )

    def test_disk_space_check_works_on_pure_linux_without_mnt_c(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            missing_target = tmp_path / "does" / "not" / "exist"
            missing_mnt_c = tmp_path / "no-such-mnt-c"
            probed = []

            def fake_usage(path):
                probed.append(Path(path))
                return DiskUsage(500 * GIB, 100 * GIB, 400 * GIB)

            DOWNLOAD_MODELSCOPE.check_disk_space(
                missing_target,
                host_c_path=missing_mnt_c,
                disk_usage_fn=fake_usage,
            )
            self.assertEqual(probed, [tmp_path])

            def low_usage(path):
                return DiskUsage(500 * GIB, 450 * GIB, 50 * GIB)

            with self.assertRaisesRegex(RuntimeError, "目标目录余量不足"):
                DOWNLOAD_MODELSCOPE.check_disk_space(
                    missing_target,
                    host_c_path=missing_mnt_c,
                    disk_usage_fn=low_usage,
                )

    def test_disk_space_check_guards_host_c_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            target_dir = tmp_path / "target"
            target_dir.mkdir()
            fake_mnt_c = tmp_path / "fake_mnt_c"
            fake_mnt_c.mkdir()

            def host_low_usage(path):
                if Path(path) == fake_mnt_c:
                    return DiskUsage(500 * GIB, 450 * GIB, 50 * GIB)
                return DiskUsage(1000 * GIB, 200 * GIB, 800 * GIB)

            with self.assertRaisesRegex(RuntimeError, "宿主 C 盘余量低于 80 GiB"):
                DOWNLOAD_MODELSCOPE.check_disk_space(
                    target_dir,
                    host_c_path=fake_mnt_c,
                    disk_usage_fn=host_low_usage,
                )

            def plenty_usage(path):
                return DiskUsage(1000 * GIB, 200 * GIB, 800 * GIB)

            DOWNLOAD_MODELSCOPE.check_disk_space(
                target_dir,
                host_c_path=fake_mnt_c,
                disk_usage_fn=plenty_usage,
            )

    def test_rejects_double_leading_slash_drvfs_paths(self):
        for raw in (
            "//mnt/c/models",
            "//mnt/C/models",
            "//mnt/d/weights",
            "///mnt//c///models",
            "//mnt/colibri-native/../c/escape",
        ):
            with self.subTest(path=raw):
                self.assertTrue(DOWNLOAD_MODELSCOPE._is_forbidden_drvfs_path(raw))
                with self.assertRaisesRegex(ValueError, "DrvFS"):
                    DOWNLOAD_MODELSCOPE.validate_download_root(
                        raw, mountinfo_text=SAMPLE_MOUNTINFO
                    )
        mount = DOWNLOAD_MODELSCOPE.find_mount_info("//mnt/c/models", SAMPLE_MOUNTINFO)
        self.assertEqual(mount, ("/mnt/c", "9p", "C:\\134"))

    def test_validate_directory_name_and_relative_file_path(self):
        valid_dir = f"deepseek-v4-flash-0731-{DOWNLOAD_MODELSCOPE.UPSTREAM_REVISION}"
        self.assertEqual(DOWNLOAD_MODELSCOPE.validate_directory_name(valid_dir), valid_dir)
        for bad_dir in ("/mnt/c/escape", "../escape", ".", "..", "", "   ", "a/b", "a\\b"):
            with self.subTest(directory=bad_dir):
                with self.assertRaises(ValueError):
                    DOWNLOAD_MODELSCOPE.validate_directory_name(bad_dir)

        self.assertEqual(
            DOWNLOAD_MODELSCOPE.validate_relative_file_path("model-00001-of-00048.safetensors"),
            Path("model-00001-of-00048.safetensors"),
        )
        self.assertEqual(
            DOWNLOAD_MODELSCOPE.validate_relative_file_path("subdir/config.json"),
            Path("subdir") / "config.json",
        )
        for bad_rel in (
            "../evil",
            "/etc/passwd",
            "//etc/passwd",
            "subdir/../evil",
            "subdir\\evil",
            ".",
            "..",
            "",
            "a//b",
        ):
            with self.subTest(relative=bad_rel):
                with self.assertRaises(ValueError):
                    DOWNLOAD_MODELSCOPE.validate_relative_file_path(bad_rel)

    def test_fetch_one_blocks_traversal_and_skips_disk_check_for_existing_complete_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            partial = Path(tmp) / ".model.partial"
            partial.mkdir()

            for bad_path in ("../evil", "/etc/passwd"):
                with self.subTest(bad_path=bad_path):
                    with self.assertRaises(ValueError):
                        DOWNLOAD_MODELSCOPE.fetch_one(
                            {"Path": bad_path, "Size": 4, "Sha256": ""},
                            partial,
                        )

            existing = partial / "config.json"
            payload = b'{"ok":true}\n'
            existing.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()

            def fail_disk_check(*_args, **_kwargs):
                raise AssertionError("check_disk_space must not run for complete existing file")

            with mock.patch.object(DOWNLOAD_MODELSCOPE, "check_disk_space", side_effect=fail_disk_check):
                size = DOWNLOAD_MODELSCOPE.fetch_one(
                    {"Path": "config.json", "Size": len(payload), "Sha256": digest},
                    partial,
                )
            self.assertEqual(size, len(payload))


class IdentityTest(unittest.TestCase):
    @staticmethod
    def _make_identity(**overrides):
        ident = IDENTITY.capture_identity(
            repo=REPO_ROOT,
            model_dir="/mnt/colibri-native/flash-0731",
            mode="delivery_arm",
            label="slot",
            arm_var="COLIBRI_V4_FLASH_FIXED_SLOT",
            order="on-first",
            gpu_name="NVIDIA GeForce RTX 5060 Ti",
            gpu_driver="570.124.06",
            probe_gpu_hw=False,
            git_commit="6634a7156d565f56e79bbda30e0527acf3484e1b",
            git_dirty=False,
            source_manifest=Path("/nonexistent/source.manifest"),
            environ={
                "COLIBRI_CUBLAS_EXACT_LIB": "/usr/local/cuda-12.8/libcublas.so",
                "COLIBRI_V4_FLASH_FIXED_SLOT": "1",
                "COLIBRI_V4_STREAM_READ_MODE": "buffered",
            },
        )
        ident.update(overrides)
        return ident

    @staticmethod
    def _write_json(path: Path, obj) -> Path:
        path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def test_capture_writes_deterministic_identity_and_hashes_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_bin = tmp_path / "colibri-cuda"
            fake_bin.write_bytes(b"ELF-fake-binary-payload")
            fake_manifest = tmp_path / ".source-identity.manifest"
            fake_manifest.write_text("deadbeef  colibri-cuda/src/main.rs\n", encoding="utf-8")
            out1 = tmp_path / "run1" / "identity.json"
            out2 = tmp_path / "run2" / "identity.json"

            args = [
                "capture",
                "--repo", str(REPO_ROOT),
                "--binary", str(fake_bin),
                "--model-dir", "/mnt/colibri-native/flash-0731",
                "--mode", "serve_arm",
                "--label", "fanout",
                "--arm-var", "COLIBRI_V4_FLASH_ROUTED_FANOUT",
                "--arms", "off on",
                "--rounds", "3",
                "--gpu-name", "NVIDIA GeForce RTX 5060 Ti",
                "--gpu-driver", "570.124.06",
                "--no-probe-gpu",
                "--git-commit", "6634a7156d565f56e79bbda30e0527acf3484e1b",
                "--git-dirty", "false",
                "--source-manifest", str(fake_manifest),
            ]
            buf1, buf2 = io.StringIO(), io.StringIO()
            self.assertEqual(IDENTITY.main(args + ["--out", str(out1)], stream=buf1), 0)
            self.assertEqual(IDENTITY.main(args + ["--out", str(out2)], stream=buf2), 0)
            self.assertEqual(out1.read_text(encoding="utf-8"), out2.read_text(encoding="utf-8"))

            loaded = IDENTITY.load_identity(out1)
            self.assertEqual(loaded["schema"], IDENTITY.SCHEMA_VERSION)
            self.assertEqual(loaded["binary"]["sha256"], IDENTITY.sha256_file(fake_bin))
            self.assertEqual(
                loaded["git"]["source_manifest_sha256"],
                IDENTITY.sha256_file(fake_manifest),
            )
            self.assertEqual(loaded["arm"]["rounds"], 3)
            self.assertIn("COLIBRI_V4_FLASH_ROUTED_FANOUT", loaded["env"])
            self.assertIn("COLIBRI_V4_VRAM_HEADROOM_MIB", loaded["env"])

            # Non-existent binary must fail with exit 2.
            bad_buf = io.StringIO()
            rc_bad = IDENTITY.main(
                ["capture", "--binary", str(tmp_path / "missing-bin"), "--no-probe-gpu"],
                stream=bad_buf,
            )
            self.assertEqual(rc_bad, IDENTITY.EXIT_USAGE)
            self.assertIn("VERDICT: FAIL invalid", bad_buf.getvalue())

    def test_compare_exact_match_and_declared_arm_delta_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base = self._make_identity()
            cand_same = copy.deepcopy(base)
            p_base = self._write_json(tmp_path / "base.json", base)
            p_same = self._write_json(tmp_path / "same.json", cand_same)

            buf = io.StringIO()
            rc = IDENTITY.main(["compare", str(p_base), str(p_same)], stream=buf)
            self.assertEqual(rc, 0)
            self.assertEqual(buf.getvalue().strip().splitlines()[-1], "VERDICT: PASS identical")

            cand_arm = copy.deepcopy(base)
            cand_arm["arm"]["label"] = "slot-off"
            cand_arm["env"]["COLIBRI_V4_FLASH_FIXED_SLOT"] = "0"
            p_arm = self._write_json(tmp_path / "arm.json", cand_arm)

            buf_arm = io.StringIO()
            rc_arm = IDENTITY.main(
                [
                    "compare",
                    str(p_base),
                    str(p_arm),
                    "--arm-delta",
                    "arm.label,env.COLIBRI_V4_FLASH_FIXED_SLOT",
                ],
                stream=buf_arm,
            )
            self.assertEqual(rc_arm, 0)
            out_arm = buf_arm.getvalue()
            self.assertIn("DELTA arm.label:", out_arm)
            self.assertIn("DELTA env.COLIBRI_V4_FLASH_FIXED_SLOT:", out_arm)
            self.assertIn(
                "VERDICT: PASS identical (arm_delta=arm.label,env.COLIBRI_V4_FLASH_FIXED_SLOT)",
                out_arm,
            )

    def test_compare_undeclared_drift_fails_with_exit_4(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base = self._make_identity()
            cand = copy.deepcopy(base)
            cand["env"]["COLIBRI_V4_FLASH_FIXED_SLOT"] = "0"
            cand["hardware"]["driver"] = "575.00.00"
            cand["extra"] = {"note": "untracked"}
            p_base = self._write_json(tmp_path / "base.json", base)
            p_cand = self._write_json(tmp_path / "cand.json", cand)

            buf = io.StringIO()
            rc = IDENTITY.main(
                [
                    "compare",
                    str(p_base),
                    str(p_cand),
                    "--arm-delta",
                    "env.COLIBRI_V4_FLASH_FIXED_SLOT",
                ],
                stream=buf,
            )
            self.assertEqual(rc, IDENTITY.EXIT_DRIFT)
            out = buf.getvalue()
            self.assertIn("DELTA env.COLIBRI_V4_FLASH_FIXED_SLOT:", out)
            self.assertIn("DRIFT hardware.driver:", out)
            self.assertIn("DRIFT extra.note:", out)
            self.assertEqual(
                out.strip().splitlines()[-1],
                "VERDICT: FAIL drift count=2 keys=extra.note,hardware.driver",
            )

    def test_compare_rejects_parent_wildcard_and_unknown_arm_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base = self._make_identity()
            p_base = self._write_json(tmp_path / "base.json", base)
            p_cand = self._write_json(tmp_path / "cand.json", base)

            bad_cases = [
                ("env", "parent object"),
                ("git", "parent object"),
                ("hardware", "parent object"),
                ("env.*", "wildcards"),
                ("git.?", "wildcards"),
                ("env.NOT_A_REAL_KEY", "unknown"),
                ("arm.label,", "empty key"),
            ]
            for delta, expected_msg in bad_cases:
                with self.subTest(arm_delta=delta):
                    buf = io.StringIO()
                    rc = IDENTITY.main(
                        ["compare", str(p_base), str(p_cand), "--arm-delta", delta],
                        stream=buf,
                    )
                    self.assertEqual(rc, IDENTITY.EXIT_USAGE)
                    out = buf.getvalue()
                    self.assertIn("VERDICT: FAIL invalid", out)
                    self.assertIn(expected_msg, out)

    def test_compare_distinguishes_bool_vs_int_and_rejects_nan_or_bad_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base = self._make_identity(extra={"flag": True})
            cand_int = self._make_identity(extra={"flag": 1})
            p_base = self._write_json(tmp_path / "base.json", base)
            p_int = self._write_json(tmp_path / "int.json", cand_int)

            # bool True != int 1
            buf = io.StringIO()
            rc = IDENTITY.main(["compare", str(p_base), str(p_int)], stream=buf)
            self.assertEqual(rc, IDENTITY.EXIT_DRIFT)
            self.assertIn("VERDICT: FAIL drift count=1 keys=extra.flag", buf.getvalue())

            # Non-bool git.dirty rejected (1 is int, not bool)
            bad_dirty = self._make_identity()
            bad_dirty["git"]["dirty"] = 1
            p_bad_dirty = self._write_json(tmp_path / "bad_dirty.json", bad_dirty)
            buf_dirty = io.StringIO()
            self.assertEqual(
                IDENTITY.main(["compare", str(p_base), str(p_bad_dirty)], stream=buf_dirty),
                IDENTITY.EXIT_USAGE,
            )
            self.assertIn("git.dirty", buf_dirty.getvalue())

            # NaN & Infinity in JSON rejected
            for bad_const in ("NaN", "Infinity", "-Infinity"):
                with self.subTest(const=bad_const):
                    p_nan = tmp_path / f"{bad_const}.json"
                    raw = p_base.read_text(encoding="utf-8").replace(
                        '"flag": true', f'"flag": {bad_const}'
                    )
                    p_nan.write_text(raw, encoding="utf-8")
                    buf_nan = io.StringIO()
                    self.assertEqual(
                        IDENTITY.main(["compare", str(p_base), str(p_nan)], stream=buf_nan),
                        IDENTITY.EXIT_USAGE,
                    )
                    self.assertIn("VERDICT: FAIL invalid", buf_nan.getvalue())

            # Malformed JSON rejected
            p_broken = tmp_path / "broken.json"
            p_broken.write_text("{not-json", encoding="utf-8")
            buf_broken = io.StringIO()
            self.assertEqual(
                IDENTITY.main(["compare", str(p_base), str(p_broken)], stream=buf_broken),
                IDENTITY.EXIT_USAGE,
            )

            # Dotted or comma-containing keys rejected
            for bad_key in ("bad.key", "bad,key"):
                with self.subTest(bad_key=bad_key):
                    bad_obj = self._make_identity(extra={bad_key: "x"})
                    p_bad_key = self._write_json(tmp_path / "bad_key.json", bad_obj)
                    buf_key = io.StringIO()
                    self.assertEqual(
                        IDENTITY.main(["compare", str(p_base), str(p_bad_key)], stream=buf_key),
                        IDENTITY.EXIT_USAGE,
                    )
                    self.assertIn("no dots or commas", buf_key.getvalue())

    def test_probe_git_failure_fails_closed_instead_of_reporting_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            non_git = Path(tmp)
            commit, dirty = IDENTITY.probe_git(non_git)
            self.assertEqual(commit, "unknown")
            self.assertIsNone(dirty)

            with mock.patch.object(IDENTITY, "_run_cmd", return_value=None):
                m_commit, m_dirty = IDENTITY.probe_git(REPO_ROOT)
            self.assertEqual(m_commit, "unknown")
            self.assertIsNone(m_dirty)

            with self.assertRaisesRegex(ValueError, "git.dirty"):
                IDENTITY.capture_identity(
                    repo=non_git,
                    model_dir="/mnt/colibri-native/flash-0731",
                    probe_gpu_hw=False,
                )

            buf = io.StringIO()
            rc = IDENTITY.main(
                ["capture", "--repo", str(non_git), "--no-probe-gpu"],
                stream=buf,
            )
            self.assertEqual(rc, IDENTITY.EXIT_USAGE)
            self.assertIn("VERDICT: FAIL invalid", buf.getvalue())
            self.assertIn("git.dirty", buf.getvalue())

    def test_serve_arm_sum_rejects_empty_and_incomplete_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)

            # Empty directory must report INCOMPLETE, never IDENTICAL.
            buf_empty = io.StringIO()
            with contextlib.redirect_stdout(buf_empty):
                SERVE_ARM_SUM.main([str(out_dir)])
            self.assertIn("id strings: INCOMPLETE", buf_empty.getvalue())
            self.assertNotIn("id strings: IDENTICAL", buf_empty.getvalue())

            # One valid log + one empty log must report INCOMPLETE.
            (out_dir / "serve-off-r1.log").write_text(
                "stats: ids=10,20,30 1200.0 350.0\n", encoding="utf-8"
            )
            (out_dir / "serve-on-r1.log").write_text("", encoding="utf-8")
            buf_partial = io.StringIO()
            with contextlib.redirect_stdout(buf_partial):
                SERVE_ARM_SUM.main([str(out_dir)])
            self.assertIn("(no stats line)", buf_partial.getvalue())
            self.assertIn("id strings: INCOMPLETE", buf_partial.getvalue())
            self.assertNotIn("id strings: IDENTICAL", buf_partial.getvalue())

            # Both valid and matching -> IDENTICAL across 2 runs.
            (out_dir / "serve-on-r1.log").write_text(
                "stats: ids=10,20,30 1100.0 320.0\n", encoding="utf-8"
            )
            buf_ok = io.StringIO()
            with contextlib.redirect_stdout(buf_ok):
                SERVE_ARM_SUM.main([str(out_dir)])
            self.assertIn("id strings: IDENTICAL across 2 runs", buf_ok.getvalue())

    def test_shell_harnesses_integrate_identity_and_single_line_verdict(self):
        for name, mode in (
            ("verify_delivery_arm.sh", "delivery_arm"),
            ("serve_arm.sh", "serve_arm"),
        ):
            with self.subTest(script=name):
                raw_bytes = (TOOLS_DIR / name).read_bytes()
                self.assertNotIn(b"\r", raw_bytes, f"{name} must keep Unix LF endings")
                text = raw_bytes.decode("utf-8")
                self.assertIn('identity.py" capture', text)
                self.assertIn('identity.py" compare', text)
                self.assertIn('env -u "$ARM"', text)
                self.assertIn("BASELINE_IDENTITY", text)
                self.assertIn("ARM_DELTA", text)
                self.assertIn(f"VERDICT: PASS {mode}", text)
                self.assertIn(f"VERDICT: FAIL {mode}", text)
                self.assertIn(f"VERDICT: FAIL {mode} identity_drift", text)
                if name == "serve_arm.sh":
                    self.assertIn("expected_runs", text)
                    self.assertIn("IDENTICAL across ${expected_runs} runs$", text)


if __name__ == "__main__":
    unittest.main()
