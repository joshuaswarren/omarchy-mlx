#!/usr/bin/env python3
"""Refuse a wheel that ships a backend-less libmlx.so.

A wheel built from a reused CMake build dir whose cache predates the
wheel's CMAKE_ARGS compiles the omarchy backend out while the patched
python-facing sources still reference it: pip exits 0 and import
mlx.core dies on the first undefined symbol (2026-12-01, the dist-1418
wheels on the 13-inch: `undefined symbol:
_ZTVN3mlx4core4fast18GdnConvDeltaUpdateE` at import, build rc 0).

Three assertions on the shipped wheel:

1. No undefined dynamic symbol in the mlx namespace, across every
   shipped ELF (the extension module core.cpython-*.so and the shipped
   libraries). A mangled C++ name carries the namespace as `mlx4core`
   (`_ZTVN3mlx4core4fast18GdnConvDeltaUpdateE`), so the mark is `mlx4`.
   mlx's own symbols must resolve inside the shipped files; an
   undefined `mlx4core...` ref is exactly the stale-cache shape.
2. The fast::GdnConvDeltaUpdate vtable appears as a defined symbol in
   the static symtab of libmlx.so (the backend's primitives.cpp defines
   it).
3. The backend's literals are present: OMARCHY_MLX_SYSTEM_PREFIX
   ("/usr/lib/omarchy-mlx") and the Honeykrisp driver name.

A backend-less wheel fails 1 and 2; a correct wheel passes all three
(measured on the 2026-12-01 dist-1418 wheels).
"""
import argparse
import subprocess
import sys
import tempfile
import zipfile

NAMESPACE_MARK = "mlx4"
VTABLE_MARK = "_ZTVN3mlx4core4fast18GdnConvDeltaUpdateE"
STRING_MARKS = ("/usr/lib/omarchy-mlx", "Honeykrisp")


def _tool(so_bytes: bytes, *argv: str) -> str:
    with tempfile.NamedTemporaryFile(suffix=".so") as t:
        t.write(so_bytes)
        t.flush()
        return subprocess.run(
            [argv[0], *argv[1:], t.name], capture_output=True, text=True,
            check=False).stdout


def shipped_elfs(wheel: str) -> dict[str, bytes]:
    """Every ELF in the wheel: the extension module and the libraries."""
    out: dict[str, bytes] = {}
    with zipfile.ZipFile(wheel) as zf:
        for name in zf.namelist():
            if not name.endswith(".so"):
                continue
            blob = zf.read(name)
            if blob[:4] != b"\x7fELF":
                continue
            out[name] = blob
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("wheel")
    args = ap.parse_args(argv[1:])

    libs = shipped_elfs(args.wheel)
    libmlx = next((n for n in libs if n.endswith("libmlx.so")), None)
    if libmlx is None:
        print("backend-presence: no libmlx.so in the wheel", file=sys.stderr)
        return 1

    problems = []

    # 1: closure of the mlx-namespace symbols across every shipped ELF.
    # Only strong undefined symbols (nm kind U) are a load-time failure;
    # weak undefined ones (nm kind w) are tolerated by the dynamic linker
    # (the typeinfo of a tracing counter, for instance).
    provided: set[str] = set()
    undefined: dict[str, set[str]] = {}
    for name, blob in libs.items():
        dyn = _tool(blob, "nm", "-D").splitlines()
        for line in dyn:
            parts = line.split()
            if len(parts) < 2:
                continue
            sym = parts[-1]
            if parts[0] == "U":
                if NAMESPACE_MARK in sym:
                    undefined.setdefault(name, set()).add(sym)
            elif NAMESPACE_MARK in sym:
                provided.add(sym)
        static = _tool(blob, "nm").splitlines()
        for line in static:
            parts = line.split()
            if len(parts) >= 3 and parts[1] in ("T", "W", "D", "B", "R", "V"):
                if NAMESPACE_MARK in parts[-1]:
                    provided.add(parts[-1])
    for name in sorted(undefined):
        for sym in sorted(undefined[name] - provided)[:4]:
            problems.append(f"{name}: undefined mlx symbol {sym}")

    # 2: the gdn vtable defined in the static symtab of libmlx.
    table = _tool(libs[libmlx], "nm").splitlines()
    vtable_defined = any(
        VTABLE_MARK in line
        and len(line.split()) >= 3
        and line.split()[1] not in ("U", "w")
        for line in table
    )
    if not vtable_defined:
        problems.append(
            f"{libmlx}: {VTABLE_MARK} is not a defined symbol "
            "(the omarchy backend did not link in)")

    # 3: the backend's literals.
    blob = _tool(libs[libmlx], "strings")
    for mark in STRING_MARKS:
        if mark not in blob:
            problems.append(
                f"{libmlx}: the literal {mark!r} is absent "
                "(the omarchy backend did not link in)")

    if problems:
        print("backend-presence: FAIL", file=sys.stderr)
        for p in problems[:12]:
            print(" ", p, file=sys.stderr)
        return 1
    print("backend-presence: OK (closure, vtable, literals)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
