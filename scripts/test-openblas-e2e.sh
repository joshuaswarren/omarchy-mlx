#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 -m venv "$tmp/venv"
py="$tmp/venv/bin/python"
if ! command -v patchelf >/dev/null 2>&1; then
  "$py" -m pip -q install patchelf
fi
if command -v patchelf >/dev/null 2>&1; then
  patchelf_bin=$(command -v patchelf)
else
  patchelf_bin="$tmp/venv/bin/patchelf"
fi
work="$tmp/chain"
mkdir -p "$work/licences"
printf 'synthetic test fixture: GPL-3.0 text\n' > "$work/licences/COPYING3"
printf 'synthetic test fixture: GCC Runtime Library Exception\n' > "$work/licences/COPYING.RUNTIME"
printf 'synthetic test fixture: LGPL-2.1 text\n' > "$work/licences/COPYING.LIB"
printf 'void fixture(void) {}\n' > "$work/f.c"
build_lib() { gcc -shared -fPIC -Wl,-soname,"$1" -o "$work/$1" "$work/f.c" "${@:2}"; }
build_lib libquadmath-e2e.so.0
build_lib libgfortran-e2e.so.5 -Wl,--no-as-needed -L"$work" -l:libquadmath-e2e.so.0
build_lib libgomp-e2e.so.1
build_lib libopenblas.so.0 -Wl,--no-as-needed -L"$work" -l:libgfortran-e2e.so.5 -l:libgomp-e2e.so.1
build_lib libmlx.so -Wl,--no-as-needed -L"$work" -l:libopenblas.so.0
wheel="$work/mlx-0.1-cp312-cp312-linux_x86_64.whl"
python3 - "$wheel" "$work/libmlx.so" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1], 'w') as z:
    z.write(sys.argv[2], 'mlx/lib/libmlx.so')
    z.writestr('mlx-0.1.dist-info/RECORD', 'mlx-0.1.dist-info/RECORD,,\n')
PY
"$py" "$root/scripts/openblas_isolation.py" vendor "$wheel" --openblas "$work/libopenblas.so.0" --patchelf "$patchelf_bin"
"$py" "$root/scripts/openblas_isolation.py" check "$wheel"
mkdir -p "$work/install/mlx/lib"
python3 - "$wheel" "$work/install/mlx/lib" <<'PY'
import sys, zipfile, pathlib
with zipfile.ZipFile(sys.argv[1]) as z:
  for n in z.namelist():
    if n.startswith('mlx/lib/') and not n.endswith('/'):
      (pathlib.Path(sys.argv[2])/pathlib.Path(n).name).write_bytes(z.read(n))
PY
blas=$(find "$work/install/mlx/lib" -name 'libopenblas-*.so.0' -print -quit)
"$patchelf_bin" --remove-rpath "$blas"
if "$py" - "$work/install/mlx/lib/libmlx.so" <<'PY'
import ctypes, sys
ctypes.CDLL(sys.argv[1])
PY
then
  echo 'FAIL: import unexpectedly succeeded without OpenBLAS RUNPATH' >&2
  exit 1
fi
"$patchelf_bin" --add-rpath '$ORIGIN' "$blas"
"$py" - "$work/install/mlx/lib/libmlx.so" <<'PY'
import ctypes, sys
ctypes.CDLL(sys.argv[1])
PY
echo 'PASS: missing RUNPATH reproduced; vendor/check and repaired transitive chain load successfully'

# Import-order e2e: the vendored wheel must coexist with a same-soname
# bundled OpenBLAS in another package (torch's libtorch_cpu.so role).
# Build a fake torch tree whose stock-soname OpenBLAS exports a marker
# the impostor lacks, plus an impostor libopenblas.so.0 playing the
# system-BLAS role (Arch's copy lacks torch's sbgemm_).
tlib="$work/install/torch/lib"
mkdir -p "$tlib" "$work/shadow"
printf 'int sbgemm_(void){return 11;}\n' > "$work/t.c"
gcc -shared -fPIC -Wl,-soname,libopenblas.so.0 -o "$tlib/libopenblas.so.0" "$work/t.c"
printf 'extern int sbgemm_(void); int torch_needs(void){return sbgemm_();}\n' > "$work/tn.c"
gcc -shared -fPIC -Wl,-rpath,'$ORIGIN' -o "$tlib/libtorch_cpu.so" "$work/tn.c" \
  -Wl,--no-as-needed -L"$tlib" -l:libopenblas.so.0
printf 'int other(void){return 0;}\n' > "$work/i.c"
gcc -shared -fPIC -Wl,-soname,libopenblas.so.0 -o "$work/shadow/libopenblas.so.0" "$work/i.c"

# Control: the unvendored libmlx.so ($work/libmlx.so, kept from before the
# vendor step) binds the impostor stock soname; torch's needer then fails
# to resolve its marker -- the exact jw16 sbgemm_ ImportError.
if LD_LIBRARY_PATH="$work/shadow" "$py" - "$work/libmlx.so" "$tlib/libtorch_cpu.so" <<'PY'
import ctypes, sys
ctypes.CDLL(sys.argv[1])           # mlx-first import: impostor takes the soname
ctypes.CDLL(sys.argv[2])           # torch: RTLD_NOW resolves against the impostor
PY
then
  echo 'FAIL: unvendored control unexpectedly imported torch' >&2
  exit 1
fi
echo '==> unvendored control reproduces: mlx-first import breaks torch'

# Vendored: libmlx.so needs the hashed soname, so torch keeps its own
# bundled OpenBLAS -- 'import mlx.core; import torch' works in both
# orders with no LD_PRELOAD.
"$py" - "$work/install/mlx/lib/libmlx.so" "$tlib/libtorch_cpu.so" <<'PY'
import ctypes, sys
mlx = ctypes.CDLL(sys.argv[1])
torch = ctypes.CDLL(sys.argv[2])
assert torch.torch_needs() == 11, "impostor BLAS bound to torch"
PY
"$py" - "$work/install/mlx/lib/libmlx.so" "$tlib/libtorch_cpu.so" <<'PY'
import ctypes, sys
torch = ctypes.CDLL(sys.argv[2])
ctypes.CDLL(sys.argv[1])
assert torch.torch_needs() == 11, "impostor BLAS bound to torch"
PY
echo 'PASS: import order e2e - mlx-then-torch and torch-then-mlx both bind their own OpenBLAS'
