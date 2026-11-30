#!/usr/bin/env python3
"""Rename a bundled OpenBLAS in an installed venv to a hashed soname.

torch's aarch64 wheel bundles ``torch/lib/libopenblas.so.0`` under the
stock soname and resolves it through ``$ORIGIN`` RUNPATH. Any
``libopenblas.so.0`` the loader saw first wins that soname: a system
copy reached through ``LD_LIBRARY_PATH``/``LD_PRELOAD`` satisfies
libtorch_cpu.so's DT_NEEDED, lacks torch's ``sbgemm_`` and the import
dies with ``libtorch_cpu.so: undefined symbol: sbgemm_``. The same goes
for any other vendored wheel that ships a BLAS under a stock soname.

The fix is the auditwheel-style one ``openblas_isolation.py`` applies
to the mlx wheel, done on the installed tree: rename each bundled
``libopenblas.so.0`` to ``libopenblas-<sha8>.so.0`` (the standard
content-hashed name numpy's ``libscipy_openblas64_-<hash>.so`` uses),
set that soname on the file, and repoint the NEEDED entry of every
shared object inside the same top-level package. Needers outside the
provider's package are left alone: a venv member that wants the system
OpenBLAS (the PKGBUILD's from-source libmlx links it on purpose) keeps
binding it.

Usage: isolate-venv-blas.py VENV [--patchelf PATH] [--check]
  Detection is pure ELF parsing; patchelf is needed only to rewrite.
  --check verifies without changing anything: nonzero when any object
  in the venv provides or needs the bare ``libopenblas.so.0`` soname.
"""
import argparse
import hashlib
import os
import struct
import subprocess
import sys

BARE_SONAME = "libopenblas.so.0"
_DT_NEEDED, _DT_RPATH, _DT_RUNPATH, _DT_SONAME = 1, 15, 29, 14


def _elf_dynamics(path):
    """Return (soname or None, needed list, rpath list) or None if not ELF."""
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    if len(data) < 64 or data[:4] != b"\x7fELF":
        return None
    is64 = data[4] == 2
    little = data[5] == 1
    if not is64 or data[5] not in (1, 2):
        return None
    end = "<" if little else ">"
    (shoff,) = struct.unpack_from(end + "Q", data, 0x28)
    (shentsize, shnum, shstrndx) = struct.unpack_from(end + "HHH", data, 0x3A)
    if shstrndx >= shnum:
        return None

    secs = [
        struct.unpack_from(end + "IIQQQQIIQQ", data, shoff + i * shentsize)
        for i in range(shnum)
    ]
    dyn = strtab = None
    str_sh = secs[shstrndx]
    shstr = data[str_sh[4]:str_sh[4] + str_sh[5]]
    for sh in secs:
        if sh[1] == 6:  # SHT_DYNAMIC
            dyn = data[sh[4]:sh[4] + sh[5]]
        nend = shstr.find(b"\x00", sh[0])
        if shstr[sh[0]:nend] == b".dynstr":
            strtab = data[sh[4]:sh[4] + sh[5]]
    if dyn is None or strtab is None:
        return None

    def sstr(off):
        end_i = strtab.find(b"\x00", off)
        return strtab[off:end_i].decode("utf-8", "replace")

    soname, needed, rpath = None, [], []
    for i in range(0, len(dyn), 16):
        tag, val = struct.unpack_from(end + "qQ", dyn, i)
        if tag == 0:
            break
        if tag == _DT_NEEDED:
            needed.append(sstr(val))
        elif tag == _DT_SONAME:
            soname = sstr(val)
        elif tag in (_DT_RPATH, _DT_RUNPATH):
            rpath += sstr(val).split(":")
    return soname, needed, rpath


def _shared_objects(root):
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            path = os.path.join(dirpath, name)
            if ".so" in name and _elf_dynamics(path) is not None:
                yield path


def _run(patchelf, args, what):
    res = subprocess.run([patchelf] + args, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"error: patchelf failed to {what}: {res.stderr.strip()}")


def scan(site_packages):
    """Return (providers, needers) binding the bare libopenblas.so.0 soname."""
    providers, needers = [], []
    for path in _shared_objects(site_packages):
        soname, needed, _ = _elf_dynamics(path)
        if soname == BARE_SONAME:
            providers.append(path)
        if BARE_SONAME in needed:
            needers.append(path)
    return providers, needers


def isolate(site_packages, patchelf):
    providers, _ = scan(site_packages)
    changed = []
    for provider in providers:
        digest = hashlib.sha256(open(provider, "rb").read()).hexdigest()[:8]
        new_name = f"libopenblas-{digest}.so.0"
        new_path = os.path.join(os.path.dirname(provider), new_name)
        # Repoint every needer inside the provider's top-level package;
        # other packages keep whatever binding they were built with.
        package_root = os.path.relpath(provider, site_packages).split(os.sep, 1)[0]
        package_dir = os.path.join(site_packages, package_root)
        needers = [
            p for p in _shared_objects(package_dir)
            if p != provider and BARE_SONAME in _elf_dynamics(p)[1]
        ]
        for needer in needers:
            # The needer must reach the renamed file without an external
            # search: give it an $ORIGIN-relative rpath to the provider's
            # directory. The hashed soname exists in no other directory,
            # so neither LD_LIBRARY_PATH nor a same-sonamed preload can
            # satisfy it — the bundled copy is the only candidate.
            rel = os.path.relpath(os.path.dirname(provider), os.path.dirname(needer))
            entry = "$ORIGIN" if rel == "." else f"$ORIGIN/{rel}"
            _soname, _needed, rpath = _elf_dynamics(needer)
            if entry not in rpath:
                _run(patchelf, ["--set-rpath", ":".join([entry, *rpath]), needer],
                     f"add {entry} to {needer}")
            _run(patchelf, ["--replace-needed", BARE_SONAME, new_name, needer],
                 f"repoint {needer} to {new_name}")
        _run(patchelf, ["--set-soname", new_name, provider],
             f"set soname {new_name} on {provider}")
        os.rename(provider, new_path)
        changed.append((provider, new_path, needers))
    return changed


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("venv", help="the venv to fix (has bin/ and lib/)")
    ap.add_argument("--patchelf", default="patchelf")
    ap.add_argument("--check", action="store_true",
                    help="verify only; nonzero if any object binds the bare soname")
    args = ap.parse_args()

    sp_root = os.path.join(args.venv, "lib")
    sites = [
        os.path.join(sp_root, d, "site-packages")
        for d in sorted(os.listdir(sp_root))
        if d.startswith("python")
        and os.path.isdir(os.path.join(sp_root, d, "site-packages"))
    ] if os.path.isdir(sp_root) else []
    if not sites:
        sys.exit(f"error: no site-packages under {sp_root}")

    if args.check:
        bad = []
        for site in sites:
            providers, needers = scan(site)
            bad += providers + needers
        for p in bad:
            print(f"bad: {p} still binds the bare {BARE_SONAME} soname",
                  file=sys.stderr)
        sys.exit(1 if bad else 0)

    changed = []
    for site in sites:
        providers, _needers = scan(site)
        if providers and subprocess.run([args.patchelf, "--version"],
                                        capture_output=True).returncode != 0:
            sys.exit(f"error: {len(providers)} bundled {BARE_SONAME} "
                     f"provider(s) need isolation but patchelf is missing "
                     f"({args.patchelf})")
        changed += isolate(site, args.patchelf)

    for old, new, needers in changed:
        rel_old = os.path.relpath(old, args.venv)
        print(f"==> isolated {rel_old} -> {os.path.basename(new)} "
              f"({len(needers)} needer(s) repointed)")
    if not changed:
        print(f"ok: no bundled {BARE_SONAME} provider found; nothing to isolate")


if __name__ == "__main__":
    main()
