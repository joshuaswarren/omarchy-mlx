"""Tests for scripts/wheel_symbol_closure.py.

A wheel built from a reused CMake build dir whose cache predated the
wheel's CMAKE_ARGS compiled the omarchy backend out while the patched
python-facing sources still referenced it: pip exited 0 and import
mlx.core died on an undefined symbol (2026-12-01, the dist-1418 wheels
on the 13-inch).

The gate must refuse that shape and pass a correct wheel. These tests
build stub wheels: a tiny C++ shared object per case, so they need no
mlx build and no GPU.
"""

import runpy
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

MODULE = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/wheel_symbol_closure.py"),
    run_name="wheel_symbol_closure_under_test",
)

shipped_elfs = MODULE["shipped_elfs"]
main = MODULE["main"]

VTABLE = "_ZTVN3mlx4core4fast18GdnConvDeltaUpdateE"
LIBMLX = "mlx/lib/libmlx.so"
CORE = "mlx/core.cpython-314-aarch64-linux-gnu.so"


def compile_so(source: str, name: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"{name}.cpp"
        src.write_text(source)
        out = Path(tmp) / f"{name}.so"
        subprocess.run(
            ["c++", "-shared", "-fPIC", "-o", str(out), str(src)],
            check=True)
        return out.read_bytes()


def write_wheel(path: Path, entries: dict[str, bytes]) -> str:
    with zipfile.ZipFile(path, "w") as zf:
        for name, blob in entries.items():
            zf.writestr(name, blob)
    return str(path)


class BackendPresenceGate(unittest.TestCase):
    def test_refuses_a_backend_less_libmlx(self):
        """The stale-cache shape: libmlx.so without the backend.

        The extension module references the gdn vtable (undefined, as it
        would be with the backend compiled out) and libmlx.so carries
        neither the vtable definition nor the backend literals.
        """
        libmlx = compile_so(
            "extern const char* mlx_probe;\n"
            "const char* mlx_probe = \"not the backend\";\n",
            "libmlx")
        core = compile_so(
            "extern void* _ZTVN3mlx4core4fast18GdnConvDeltaUpdateE;\n"
            "extern void* probe(void) { return &_ZTVN3mlx4core4fast18GdnConvDeltaUpdateE; }\n",
            "core")
        with tempfile.TemporaryDirectory() as tmp:
            wheel = write_wheel(
                Path(tmp) / "stub.whl", {LIBMLX: libmlx, CORE: core})
            rc = main(["wheel_symbol_closure.py", wheel])
        self.assertEqual(rc, 1, "the gate must refuse a backend-less wheel")

    def test_refuses_the_undefined_vtable_in_the_extension_module(self):
        """Check 1 must catch the undefined vtable in core.cpython-*.so.

        The extension module sits outside mlx/lib/, so a filter that only
        looks at /lib/ paths skips the file that holds the real undefined
        reference.
        """
        libmlx = compile_so(
            "extern const char* mlx_probe;\n"
            "const char* mlx_probe = \"not the backend\";\n",
            "libmlx")
        core = compile_so(
            "extern void* _ZTVN3mlx4core4fast18GdnConvDeltaUpdateE;\n"
            "extern void* probe(void) { return &_ZTVN3mlx4core4fast18GdnConvDeltaUpdateE; }\n",
            "core")
        with tempfile.TemporaryDirectory() as tmp:
            wheel = write_wheel(
                Path(tmp) / "stub.whl", {LIBMLX: libmlx, CORE: core})
            elfs = shipped_elfs(wheel)
            self.assertIn(CORE, elfs, "the extension module must be scanned")
            rc = main(["wheel_symbol_closure.py", wheel])
        self.assertEqual(rc, 1)

    def test_passes_a_wheel_carrying_the_backend(self):
        """A libmlx.so that defines the vtable and the backend literals."""
        libmlx = compile_so(
            "namespace mlx { namespace core { namespace fast {\n"
            "class GdnConvDeltaUpdate { public: virtual ~GdnConvDeltaUpdate(); };\n"
            "GdnConvDeltaUpdate::~GdnConvDeltaUpdate() = default;\n"
            "} } }\n"
            "extern const char* omarchy_prefix;\n"
            "const char* omarchy_prefix = \"/usr/lib/omarchy-mlx Honeykrisp\";\n",
            "libmlx")
        core = compile_so(
            "extern void* probe(void) { return nullptr; }\n",
            "core")
        with tempfile.TemporaryDirectory() as tmp:
            wheel = write_wheel(
                Path(tmp) / "stub.whl", {LIBMLX: libmlx, CORE: core})
            rc = main(["wheel_symbol_closure.py", wheel])
        self.assertEqual(rc, 0, "the gate must pass a backend-carrying wheel")

    def test_a_weak_undefined_mlx_symbol_does_not_fail_the_gate(self):
        """A weak undefined symbol is tolerated by the dynamic linker.

        The shipped libmlx.so carries weak undefined typeinfo symbols
        (the tracing counters). Treating those as failures would refuse
        every correct wheel.
        """
        libmlx = compile_so(
            "namespace mlx { namespace core { namespace fast {\n"
            "class GdnConvDeltaUpdate { public: virtual ~GdnConvDeltaUpdate(); };\n"
            "GdnConvDeltaUpdate::~GdnConvDeltaUpdate() = default;\n"
            "} } }\n"
            "extern const char* omarchy_prefix;\n"
            "const char* omarchy_prefix = \"/usr/lib/omarchy-mlx Honeykrisp\";\n",
            "libmlx")
        core = compile_so(
            "extern void* weak_undefined\n"
            "  __asm__(\"_ZN3mlx4core6detail11RetainGraph15tracing_counterE\")\n"
            "  __attribute__((weak));\n"
            "extern void* probe(void) { return &weak_undefined; }\n",
            "core")
        with tempfile.TemporaryDirectory() as tmp:
            wheel = write_wheel(
                Path(tmp) / "stub.whl", {LIBMLX: libmlx, CORE: core})
            rc = main(["wheel_symbol_closure.py", wheel])
        self.assertEqual(rc, 0, "a weak undefined symbol must not fail the gate")

    def test_the_namespace_mark_matches_the_mangled_names(self):
        """The mangled form carries the namespace as mlx4core, not 4mlx."""
        self.assertEqual(MODULE["NAMESPACE_MARK"], "mlx4")
        self.assertIn("mlx4core", VTABLE)


if __name__ == "__main__":
    unittest.main()
