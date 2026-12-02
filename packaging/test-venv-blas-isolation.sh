#!/usr/bin/env bash
# Prove isolate-venv-blas.py makes a bundled OpenBLAS shadow-proof:
# a fake "torch" package whose lib needs the stock libopenblas.so.0
# soname must keep binding its own copy after the rename, even with an
# impostor libopenblas.so.0 in LD_LIBRARY_PATH or preloaded — the exact
# sbgemm_ failure mode seen on the lab hosts.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
py=python3
command -v gcc >/dev/null || { echo "SKIP: gcc missing"; exit 0; }

sp="$tmp/venv/lib/python3.14/site-packages"
mkdir -p "$sp/torch/lib" "$tmp/venv/bin" "$tmp/shadow"

# bundled provider: stock soname, one torch-only symbol
printf 'int omx_bundled_marker(void){return 7;}\n' > "$tmp/p.c"
gcc -shared -fPIC -Wl,-soname,libopenblas.so.0 -o "$sp/torch/lib/libopenblas.so.0" "$tmp/p.c"
# impostor: same soname, without the marker (the system-BLAS role)
printf 'int other(void){return 0;}\n' > "$tmp/i.c"
gcc -shared -fPIC -Wl,-soname,libopenblas.so.0 -o "$tmp/shadow/libopenblas.so.0" "$tmp/i.c"
# needer: links the stock soname, calls the marker
printf 'extern int omx_bundled_marker(void); int callit(void){return omx_bundled_marker();}\n' > "$tmp/n.c"
gcc -shared -fPIC -Wl,-rpath,'$ORIGIN' -o "$sp/torch/lib/libtorch_cpu.so" "$tmp/n.c" \
  -Wl,--no-as-needed -L"$sp/torch/lib" -l:libopenblas.so.0

# a provider with no patchelf to rewrite it: the named error, not a traceback
if out=$("$py" "$root/packaging/isolate-venv-blas.py" "$tmp/venv" --patchelf "$tmp/no-patchelf" 2>&1); then
  echo "error: isolation without patchelf exited 0" >&2
  exit 1
fi
grep -q "patchelf is missing" <<<"$out" ||
  { echo "error: no 'patchelf is missing' message: $out" >&2; exit 1; }
echo "==> a missing patchelf fails with the named error"
command -v patchelf >/dev/null || { echo "SKIP: patchelf missing"; exit 0; }

check_load() {  # fails when the marker is absent (impostor bound)
  "$py" - "$sp/torch/lib/libtorch_cpu.so" <<'PY'
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
assert lib.callit() == 7, "impostor BLAS bound"
PY
}

# unpatched: the impostor in LD_LIBRARY_PATH shadows the bundled copy
if LD_LIBRARY_PATH="$tmp/shadow" check_load 2>/dev/null; then
  echo "error: unpatched fixture did not reproduce the shadowing bug" >&2
  exit 1
fi
echo "==> fixture reproduces: LD_LIBRARY_PATH shadow breaks the unpatched lib"

"$py" "$root/packaging/isolate-venv-blas.py" "$tmp/venv"
"$py" "$root/packaging/isolate-venv-blas.py" "$tmp/venv" --check

# after the rename neither shadow can bind: hashed soname + $ORIGIN rpath
LD_LIBRARY_PATH="$tmp/shadow" check_load
LD_PRELOAD="$tmp/shadow/libopenblas.so.0" check_load
check_load
echo "==> isolation holds: clean, LD_LIBRARY_PATH and LD_PRELOAD all bind the bundled copy"
