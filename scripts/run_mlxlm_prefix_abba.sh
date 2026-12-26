#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python=$1
model=$2
output=$3
mkdir -p "$output"/{A,B}
output=$(realpath "$output")
site=$("$python" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("mlx_lm").origin).parent)')
"$python" -c 'from mlx_lm import __version__; assert __version__ == "0.31.3", __version__'
for arm in A B; do
    cp -a "$site" "$output/$arm/mlx_lm"
done
p="$(pwd)/patches/mlx-lm-bounded-prefix-cache.patch"
if grep -q 'batch_full = (' "$output/A/mlx_lm/server.py"; then
    patch -d "$output/A" --fuzz=0 -R -p1 -i "$p"
else
    patch -d "$output/B" --fuzz=0 -p1 -i "$p"
fi
if cmp -s "$output/A/mlx_lm/server.py" "$output/B/mlx_lm/server.py"; then
    echo "A and B load identical server sources" >&2
    exit 1
fi
uname -r
(cd "$model" && sha256sum config.json tokenizer.json ./*.safetensors)
for item in 1A 2B 3B 4A; do
    arm=${item:1}
    printf 'leg %s\n' "$item"
    env PYTHONPATH="$output/$arm:$PWD" HF_HUB_OFFLINE=1 \
        timeout 300 "$python" scripts/bench_mlxlm_prefix.py "$model" "$arm" | tee "$output/$item.log"
done
python3 - "$output" <<'PY'
import json
import pathlib
import statistics
import sys
p = pathlib.Path(sys.argv[1])
rows = {leg: json.loads((p / f"{leg}.log").read_text().splitlines()[-1])
        for leg in ("1A", "2B", "3B", "4A")}
assert all(len(row["rows"]) == 24 for row in rows.values())
assert len({row["transcript_sha256"] for row in rows.values()}) == 1, "greedy transcript mismatch"
for metric in ("tokens_s", "ttft_p95_s"):
    a = statistics.mean(rows[arm][metric] for arm in ("1A", "4A"))
    b = statistics.mean(rows[arm][metric] for arm in ("2B", "3B"))
    print(f"{metric}: A={a:.6f} B={b:.6f} B/A={b/a:.6f}")
PY
"$python" -c 'import mlx.core as m; m.set_default_device(m.gpu); assert m.arange(16).sum().item() == 120; print("Vulkan reopen: pass")'
