#!/usr/bin/env bash
# step-shootout queued build+bench driver. GPU legs run ONLY under the
# per-host queue lock. Usage: run-m1.sh [build|smoke|ab] on the target host.
set -euo pipefail
cd "$(dirname "$0")"

VENV=${MLX_VENV:-$HOME/.local/share/mlx-omarchy/venv}
MLX_INC=$VENV/lib/python3.14/site-packages/mlx/include
MLX_LIB=$VENV/lib/python3.14/site-packages/mlx/lib
LOCK=/tmp/m1-gpu.lock
PY=$VENV/bin/python

stamp() { $PY ../../scripts/mlx_provenance.py 2>/dev/null || true; }

build() {
  mkdir -p out
  c++ -O2 -std=c++20 -fPIC -shared ffi/mlx_step.cpp -o out/libmlxstep.so \
      -I"$MLX_INC" -Iffi -L"$MLX_LIB" -lmlx -Wl,-rpath,"$MLX_LIB"
  c++ -O2 -std=c++20 runner.cpp -o out/step_cpp \
      -I"$MLX_INC" -L"$MLX_LIB" -lmlx -Wl,-rpath,"$MLX_LIB"
  zig build-exe runner.zig -O ReleaseFast -lc -lmlxstep -Lout -Iffi \
      -femit-bin=out/step_zig -rpath "$PWD/out" -rpath "$MLX_LIB"
  rustc -O runner.rs -L out -lmlxstep -o out/step_rs \
      -C link-args=-Wl,-rpath,"$PWD/out:$MLX_LIB"
}

smoke() {
  flock -w 2400 "$LOCK" bash -c '
    set -e
    '"$PY"' ../../scripts/mlx_provenance.py 2>/dev/null || true
    '"$PY"' python_step.py smoke-export out/smoke.mlxfn
    '"$PY"' python_step.py smoke-run out/smoke.mlxfn 64 out/python-smoke.ndjson
    LD_LIBRARY_PATH="'"$MLX_LIB"'" out/step_cpp out/smoke.mlxfn 64 out/cpp-smoke.ndjson
    out/step_zig out/smoke.mlxfn 64 /dev/null 2>out/zig-smoke.ndjson
    out/step_rs out/smoke.mlxfn 64 out/rust-smoke.ndjson
  '
  # bitwise token-id agreement across all four legs
  "$PY" - <<'PYEOF'
import json
ids = {}
for r in ("python", "cpp", "zig", "rust"):
    ids[r] = [json.loads(l)["id"] for l in open(f"out/{r}-smoke.ndjson")]
base = ids["python"]
for r in ("cpp", "zig", "rust"):
    assert ids[r] == base, f"{r} diverges: {ids[r][:8]} vs {base[:8]}"
print("SMOKE-OK: all four legs produced bitwise-identical token ids")
PYEOF
}

case "${1:-smoke}" in
  build) build ;;
  smoke) build; smoke ;;
  ab) echo "M3: four-leg A/B on real model" >&2; exit 2 ;;
esac
