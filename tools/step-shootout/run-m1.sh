#!/usr/bin/env bash
# step-shootout queued build+bench driver. GPU legs run ONLY under the
# per-host queue lock. Usage: run-m1.sh [build|smoke|ab <model_dir>] on host.
set -euo pipefail
cd "$(dirname "$0")"

VENV=${MLX_VENV:-$HOME/.local/share/mlx-omarchy/venv}
MLX_INC=$VENV/lib/python3.14/site-packages/mlx/include
MLX_LIB=$VENV/lib/python3.14/site-packages/mlx/lib
LOCK=/tmp/m1-gpu.lock
PY=$VENV/bin/python
MODEL=${MODEL:-$HOME/.cache/huggingface/hub/models--SiddhJagani--Qwen3.8-2B-mlx-4Bit/snapshots}

build() {
  mkdir -p out
  c++ -O2 -std=c++20 -fPIC -shared ffi/mlx_step.cpp -o out/libmlxstep.so \
      -I"$MLX_INC" -Iffi -L"$MLX_LIB" -lmlx -Wl,-rpath,"$MLX_LIB" 2> >(grep -v deprecated >&2 || true)
  c++ -O2 -std=c++20 runner.cpp -o out/step_cpp \
      -I"$MLX_INC" -L"$MLX_LIB" -lmlx -Wl,-rpath,"$MLX_LIB" 2>/dev/null
  zig build-exe runner.zig -O ReleaseFast -lc -lmlxstep -Lout \
      -femit-bin=out/step_zig -rpath "$PWD/out" -rpath "$MLX_LIB"
  rustc -O runner.rs -L out -lmlxstep -o out/step_rs \
      -C link-args=-Wl,-rpath,"$PWD/out:$MLX_LIB"
}

smoke() {
  flock -w 2400 "$LOCK" bash -c "
    set -e
    $PY ../../scripts/mlx_provenance.py 2>/dev/null || true
    $PY python_step.py smoke-export out/smoke.mlxfn
    $PY python_step.py smoke-run out/smoke.mlxfn 64 out/python-smoke.ndjson
    LD_LIBRARY_PATH=$MLX_LIB out/step_cpp out/smoke.mlxfn 64 out/cpp-smoke.ndjson
  "
  "$PY" - <<'PYEOF'
import json
ids = {}
for r in ("python", "cpp"):
    ids[r] = [json.loads(l)["id"] for l in open(f"out/{r}-smoke.ndjson")]
assert ids["cpp"] == ids["python"]
print("SMOKE-OK: cpp == python token ids")
PYEOF
}

ab() {
  # M2/M3: real-model export + 4-leg comparison, all under the GPU lock.
  local model_snap
  model_snap=$(ls -d "$MODEL"/*/ | head -1)
  flock -w 2400 "$LOCK" bash -c "
    set -e
    $PY ../../scripts/mlx_provenance.py 2>/dev/null || true
    if [ ! -f out/step.mlxfn ]; then
      $PY python_step.py export '$model_snap' out/prefill.mlxfn out/step.mlxfn out/prompt_ids.txt
    fi
    $PY python_step.py verify out/prefill.mlxfn out/step.mlxfn out/prompt_ids.txt 32 > out/verify-ids.txt
    $PY python_step.py run '$model_snap' 32 out/python.ndjson out/prompt_ids.txt
    LD_LIBRARY_PATH=$MLX_LIB out/step_cpp out/prefill.mlxfn out/step.mlxfn out/prompt_ids.txt 32 out/cpp.ndjson
    out/step_zig out/prefill.mlxfn out/step.mlxfn out/prompt_ids.txt 32 2>out/zig.ndjson
    out/step_rs out/prefill.mlxfn out/step.mlxfn out/prompt_ids.txt 32 out/rust.ndjson
  "
  "$PY" - <<'PYEOF'
import json, re
ref = [int(x) for x in open("out/verify-ids.txt").read().split()]
for r in ("python", "cpp", "zig", "rust"):
    ids = []
    for l in open(f"out/{r}.ndjson"):
        m = re.search(r'"id":\s*(\d+)', l)
        if m:
            ids.append(int(m.group(1)))
    ids = ids[:len(ref)]
    status = "BITWISE-MATCH" if ids == ref else f"DIVERGES at i={next((i for i,(a,b) in enumerate(zip(ids,ref)) if a!=b), '?')}"
    print(f"{r:8s} {status}  ({len(ids)} ids)")
PYEOF
}

case "${1:-smoke}" in
  build) build ;;
  smoke) build; smoke ;;
  ab) build; ab ;;
esac
