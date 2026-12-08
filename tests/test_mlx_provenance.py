"""Tests for the installed-binary provenance gate (mlx_provenance.py).

Stdlib unittest only, no network, no mlx import: the hash-comparison
core runs against a fake install tree built in a temp directory.
"""

import hashlib
import io
import json
import sys
import unittest
import zipfile
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import mlx_provenance as prov  # noqa: E402


def maps_lines(*paths):
    return "\n".join(
        f"7f0000000000-7f0000001000 r-xp 00000000 00:00 1 {path}"
        for path in paths
    ) + "\n"


def patch_proc_maps(text):
    real_read_text = Path.read_text

    def fake_read_text(path_self, *args, **kwargs):
        if str(path_self) == "/proc/self/maps":
            return text
        return real_read_text(path_self, *args, **kwargs)

    return patch.object(Path, "read_text", autospec=True, side_effect=fake_read_text)


class ProvenanceSelfTest(unittest.TestCase):
    def test_self_test_covers_the_comparison_core(self):
        # _self_test builds a fake site-packages and proves: matching
        # tree verifies clean, swapped binary refuses, compiled-vs-dist
        # version disagreement refuses, positive control detects a
        # foreign library, --expect-wheel compares members, and a RECORD
        # mismatch survives a later binary with no RECORD entry.
        self.assertIsNone(prov._self_test())


class ProvenanceLineTests(unittest.TestCase):
    def test_line_carries_version_and_hashes(self):
        line = prov.provenance_line({
            "dist": "mlx-omarchy", "dist_version": "1.0",
            "mx_version": "1.0", "verified": "match",
            "files": [{"path": "mlx/lib/libmlx.so",
                       "sha256": "a" * 64}],
        })
        self.assertIn("mlx-omarchy 1.0", line)
        self.assertIn("verified=match", line)
        self.assertIn("libmlx.so=sha256:" + "a" * 16, line)

    def test_control_string_is_the_baked_in_literal(self):
        self.assertEqual(prov.CONTROL_STRING, b"MLX_DISABLE_COMPILE")


class RecordMismatchPrecedenceTests(unittest.TestCase):
    def test_unhashed_binary_does_not_clear_an_earlier_record_mismatch(self):
        core_rel = "mlx/core/core.cpython-311-x86_64-linux-gnu.so"
        with TemporaryDirectory() as tmp:
            site = Path(tmp) / "site"
            (site / "mlx" / "lib").mkdir(parents=True)
            (site / "mlx" / "core").mkdir()
            (site / core_rel).write_bytes(b"core")
            (site / "mlx" / "lib" / "libmlx.so").write_bytes(b"lib")
            wheel = Path(tmp) / "claimed.whl"
            with zipfile.ZipFile(wheel, "w") as zf:
                zf.writestr(core_rel, b"core")
                zf.writestr("mlx/lib/libmlx.so", b"lib")
            # The extension's RECORD hash is stale; libmlx.so has no entry.
            records = {core_rel: hashlib.sha256(b"stale-core").hexdigest()}
            mlx = SimpleNamespace(core=SimpleNamespace(
                __version__="1.0",
                __spec__=SimpleNamespace(origin=str(site / core_rel)),
            ))
            maps = maps_lines((site / core_rel).resolve(),
                              (site / "mlx" / "lib" / "libmlx.so").resolve())
            dist = SimpleNamespace(version="1.0",
                                   locate_file=lambda rel: site / rel)
            for argv in ([], ["--expect-wheel", str(wheel)]):
                out = io.StringIO()
                with self.subTest(argv=argv):
                    with (
                        patch.dict(sys.modules,
                                   {"mlx": mlx, "mlx.core": mlx.core}),
                        patch.object(prov.platform, "system", return_value="Linux"),
                        patch_proc_maps(maps),
                        patch.object(prov.importlib.metadata, "distribution",
                                     return_value=dist),
                        patch.object(prov, "_record_hashes",
                                     return_value=records),
                        patch.object(sys, "argv",
                                     ["mlx_provenance.py", *argv]),
                        redirect_stdout(out),
                        self.assertRaises(SystemExit) as exit_,
                    ):
                        prov.main()
                    self.assertEqual(exit_.exception.code, 3)
                    report = json.loads(out.getvalue())
                    self.assertEqual([f["match"] for f in report["files"]],
                                     [False, None])
                    self.assertEqual(report["verified"], "mismatch")
                    self.assertIn("RECORD says", report["mismatch"])


class InstalledProvenanceLoadedBinaryTests(unittest.TestCase):
    """installed_provenance hashes the binaries this process mapped, not the files
    a glob finds in the installed package."""

    def _install(self, tmp):
        pkg = Path(tmp) / "site" / "mlx"
        (pkg / "lib").mkdir(parents=True)
        core = pkg / "core.cpython-311-x86_64-linux-gnu.so"
        lib = pkg / "lib" / "libmlx.so"
        core.write_bytes(b"binding")
        lib.write_bytes(b"library")
        record = {"mlx/" + core.name: prov.sha256_file(core),
                  "mlx/lib/libmlx.so": prov.sha256_file(lib)}
        return pkg, core, lib, record

    def _provenance(self, pkg, record, origin, maps):
        mlx = SimpleNamespace(core=SimpleNamespace(
            __version__="1.0", __spec__=SimpleNamespace(origin=str(origin))))
        dist = SimpleNamespace(version="1.0", locate_file=lambda rel: pkg.parent / rel)
        with (
            patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mlx.core}),
            patch.object(prov.platform, "system", return_value="Linux"),
            patch_proc_maps(maps),
            patch.object(prov.importlib.metadata, "distribution", return_value=dist),
            patch.object(prov, "_record_hashes", return_value=record),
        ):
            return prov.installed_provenance()

    def test_a_foreign_loaded_extension_is_a_mismatch(self):
        with TemporaryDirectory() as tmp:
            pkg, core, lib, record = self._install(tmp)
            result = self._provenance(pkg, record, core,
                                      maps_lines(core.resolve(), lib.resolve()))
            self.assertEqual(result["verified"], "match")
            self.assertEqual([f["match"] for f in result["files"]], [True, True])
            # A same-version extension from outside the installed package is the
            # loaded one; the installed copy still matches its RECORD.
            elsewhere = Path(tmp) / "elsewhere"
            elsewhere.mkdir()
            foreign = elsewhere / core.name
            foreign.write_bytes(b"other binding")
            result = self._provenance(pkg, record, foreign,
                                      maps_lines(foreign.resolve(), lib.resolve()))
            self.assertEqual(result["verified"], "mismatch")
            self.assertIn("not in the installed package", result["mismatch"])

    def test_no_resolved_binary_is_never_a_match(self):
        with TemporaryDirectory() as tmp:
            pkg, core, lib, record = self._install(tmp)
            none = prov.verify_paths(pkg, record, binaries=[])
            self.assertEqual(none["verified"], "unverified")
            self.assertIn("nothing was verified", none["mismatch"])
            lib.unlink()
            result = self._provenance(pkg, record, core,
                                      maps_lines(core.resolve(), f"{lib.resolve()} (deleted)"))
            self.assertEqual(result["verified"], "mismatch")

    def test_require_match_exits_3_unless_match(self):
        base = {"dist": "mlx-omarchy", "dist_version": "1.0", "mx_version": "1.0",
                "files": [], "mismatch": "reason"}
        for verified in ("mismatch", "unverified", "no-metadata", "no-mlx"):
            with self.subTest(verified=verified), \
                    patch.object(prov, "installed_provenance",
                                 return_value=dict(base, verified=verified)), \
                    self.assertRaises(SystemExit) as exit_:
                prov.require_match()
            self.assertEqual(exit_.exception.code, 3)
        with patch.object(prov, "installed_provenance",
                          return_value=dict(base, verified="match")):
            self.assertIn("verified=match", prov.require_match())


class UpstreamCpuProvenanceTests(unittest.TestCase):
    def test_split_wheel_records_must_own_the_loaded_binaries(self):
        with TemporaryDirectory() as tmp:
            core, lib = Path(tmp) / "core.so", Path(tmp) / "libmlx.so"
            core.write_bytes(b"binding")
            lib.write_bytes(b"library")
            mlx = SimpleNamespace(core=SimpleNamespace(
                __version__="1.0",
                __spec__=SimpleNamespace(origin=str(core)),
            ))
            dists = {
                name: SimpleNamespace(version="1.0", read_text=lambda _: "present",
                                      locate_file=lambda rel: Path(tmp) / rel)
                for name in ("mlx", "mlx-cpu")
            }
            hashes = {
                "mlx": {core.name: prov.sha256_file(core)},
                "mlx-cpu": {lib.name: prov.sha256_file(lib)},
            }
            maps = maps_lines(core.resolve(), lib.resolve())
            with (
                patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mlx.core}),
                patch_proc_maps(maps),
                patch.object(prov.importlib.metadata, "distribution", side_effect=dists.__getitem__),
                patch.object(prov, "_record_hashes", side_effect=lambda dist: hashes[
                    "mlx" if dist is dists["mlx"] else "mlx-cpu"]),
            ):
                result = prov.native_provenance(upstream_cpu=True)
                self.assertEqual(result["verified"], "match")
                self.assertEqual([f["match"] for f in result["files"]], [True, True])
                hashes["mlx"][lib.name] = hashes["mlx-cpu"].pop(lib.name)
                self.assertEqual(prov.native_provenance(upstream_cpu=True)["verified"], "unverified")
                hashes["mlx-cpu"][lib.name] = "0" * 64
                self.assertEqual(prov.native_provenance(upstream_cpu=True)["verified"], "mismatch")

    def test_linux_binaries_refuses_unmapped_or_replaced_core_extension(self):
        with TemporaryDirectory() as tmp:
            core, lib = Path(tmp) / "core.so", Path(tmp) / "libmlx.so"
            other_dir = Path(tmp) / "other"
            other_dir.mkdir()
            other_core = other_dir / "core.so"
            for f, payload in ((core, b"binding"), (other_core, b"other"), (lib, b"library")):
                f.write_bytes(payload)
            mlx = SimpleNamespace(core=SimpleNamespace(
                __version__="1.0",
                __spec__=SimpleNamespace(origin=str(core)),
            ))
            with patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mlx.core}):
                with patch_proc_maps(maps_lines(core.resolve(), lib.resolve())):
                    self.assertEqual(
                        prov._loaded_linux_binaries(),
                        (core.resolve(), lib.resolve()),
                    )
                for case, maps in (
                    ("unmapped core", maps_lines(lib.resolve())),
                    ("different core path", maps_lines(other_core.resolve(), lib.resolve())),
                    ("replaced core", maps_lines(f"{core.resolve()} (deleted)", lib.resolve())),
                    ("replaced libmlx", maps_lines(core.resolve(), f"{lib.resolve()} (deleted)")),
                ):
                    with self.subTest(case=case), patch_proc_maps(maps):
                        with self.assertRaises(prov.ProvenanceRefusal):
                            prov._loaded_linux_binaries()


if __name__ == "__main__":
    unittest.main()
