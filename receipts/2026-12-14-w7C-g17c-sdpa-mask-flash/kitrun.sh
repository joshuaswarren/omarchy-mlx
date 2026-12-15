#!/bin/bash
# On the M5: unpack /tmp/w7c-kit/kit.whl (uploaded first) into /tmp/w7c-kit/site, then run /tmp/w7c-kit/<script> with
# that mlx first on PYTHONPATH and the qwen4-mlx unit's environment. Nothing is installed; removes /tmp/w7c-kit after
# unless the first argument is --keep (the next run reuses the unpacked wheel).
export XDG_RUNTIME_DIR=/run/user/$(id -u)
D=/tmp/w7c-kit
KEEP=0; [ "$1" = --keep ] && { KEEP=1; shift; }
S=${1:?script name}; shift
[ -f "$D/$S" ] || { echo "$S not uploaded"; exit 1; }
if [ ! -d "$D/site/mlx" ]; then
  [ -f "$D/kit.whl" ] || { echo "kit.whl not uploaded"; exit 1; }
  python3 - "$D" <<'PY' || exit 1
import sys, zipfile
d = sys.argv[1]
with zipfile.ZipFile(f"{d}/kit.whl") as z:
    names = [n for n in z.namelist() if n.startswith("mlx/") and not n.startswith("mlx/include/")]
    z.extractall(f"{d}/site", names)
print("unpacked", len(names), "files")
PY
  chmod +x "$D"/site/mlx/bin/* 2>/dev/null
fi
eval "$(systemctl --user show qwen4-mlx.service -p Environment --value | tr ' ' '\n' | grep -E '^[A-Z_][A-Z0-9_]*=' | sed 's/^/export /')"
free -g | sed -n 2p
cd "$D" && PYTHONPATH="$D/site" timeout 1200 /usr/lib/omarchy-mlx/venv/bin/python "$S" "$@" 2>&1 | grep -v -E '^\[omarchy\] the packaged|Fetching|it/s\]'
free -g | sed -n 2p
[ "$KEEP" = 1 ] || python3 -c 'import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)' "$D"
