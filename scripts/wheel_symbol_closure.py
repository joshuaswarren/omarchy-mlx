#!/usr/bin/env python3
"""Refuse a wheel that ships a backend-less libmlx.so.

A wheel built from a reused CMake build dir whose cache predates the
wheel's CMAKE_ARGS compiles the omarchy backend out while the patched
python-facing sources still reference it: pip exits 0 and import
mlx.core dies on the first undefined symbol (2026-12-01, the dist-1418
wheels on the 13-inch: `undefined symbol:
_ZTVN3mlx4core4fast18GdnConvDeltaUpdateE` at import, build rc 0).

Three assertions on the shipped libmlx.so:

1. No undefined dynamic symbol in the mlx4core namespace. mlx's own C++
   symbols must resolve inside the shipped libraries; an undefined
   `mlx4core...` ref is exactly the stale-cache failure shape.
2. The fast::GdnConvDeltaUpdate vtable appears as a defined symbol in
   the static symtab (the backend's primitives.cpp defines it).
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

NAMESPACE_MARK = "4mlx"
VTABLE_MARK = "_ZTVN3mlx4core4fast18GdnConvDeltaUpdateE"
STRING_MARKS = ("/usr/lib/omarchy-mlx", "Honeykrisp")


def _tool(so_bytes: bytes, *argv: str) -> str:
    with tempfile.NamedTemporaryFile(suffix=".so") as t:
        t.write(so_bytes)
        t.flush()
        return subprocess.run(
            [argv[0], *argv[1:], t.name], capture_output=True, text=True,
            check=False).stdout


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("wheel")
    args = ap.parse_args(argv[1:])

    with zipfile.ZipFile(args.wheel) as zf:
        libs = {
            name: zf.read(name)
            for name in zf.namelist()
            if name.endswith(".so") and "/lib/" in name
        }
    libmlx = next((n for n in libs if n.endswith("libmlx.so")), None)
    if libmlx is None:
        print("backend-presence: no libmlx.so in the wheel", file=sys.stderr)
        return 1

    problems = []

    # 1: closure of mlx-namespace symbols across the shipped libraries.
    provided: set[str] = set()
    undefined: dict[str, set[str]] = {}
    for name, blob in libs.items():
        dyn = _tool(blob, "nm", "-D").splitlines()
        for line in dyn:
            parts = line.split()
            if len(parts) < 3 or parts[0] in ("U", "w"):
                sym = parts[-1] if parts else ""
                if NAMESPACE_MARK in sym:
                    undefined.setdefault(name, set()).add(sym)
            elif NAMESPACE_MARK in parts[-1]:
                provided.add(parts[-1])
    stray = {
        name: syms - provided
        for name, syms in undefined.items()
        if syms - provided
    }
    for name, syms in sorted(stray.items()):
        for sym in sorted(syms)[:4]:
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
