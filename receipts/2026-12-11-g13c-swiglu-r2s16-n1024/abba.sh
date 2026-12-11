#!/bin/bash
# w94 RSI-1 built-lib ABBA: stock libmlx.so (A) vs patched (B)
set -u
export VK_ICD_FILENAMES=/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json
PY=~/venvs/w7t-bench/bin/python
MLIB=~/venvs/w7t-bench/lib/python3.14/site-packages/mlx/lib/libmlx.so
STOCK=~/scratch/w94-rsi1/libmlx-stock.so
PATCH=~/scratch/w94-rsi1/build/libmlx.so
MODEL=~/models/Qwen3.8-9B-mlx-4Bit
PROMPT="What is the capital of France?"
cd ~/src/omarchy-mlx

cp -n "$MLIB" "$STOCK"
sha256sum "$STOCK" "$PATCH"

run() {
  cp "$1" "$MLIB"
  $PY scripts/bench_decode.py --model $MODEL --prompt "$PROMPT" \
    --raw-prompt --tokens 96 --temp 0 2>/dev/null | tail -1
}

echo "== provenance stock =="
cp "$STOCK" "$MLIB"; $PY scripts/mlx_provenance.py | grep -E "verified|match" | head -3
echo "== provenance patched =="
cp "$PATCH" "$MLIB"; $PY scripts/mlx_provenance.py | grep -E "verified|match|mismatch" | head -3
echo "== route check patched (expect R2S16W2Fast) =="
MLX_OMARCHY_GPU_PROFILE=/tmp/w94-abba-route.jsonl $PY scripts/bench_decode.py --model $MODEL --prompt "$PROMPT" --raw-prompt --tokens 8 --temp 0 2>/dev/null | tail -1
python3 - <<'EOF'
import json
names=[]
for line in open("/tmp/w94-abba-route.jsonl"):
    r=json.loads(line)
    if r.get("k")=="kn": names=r["names"]
    if r.get("k")=="d":
        nm=names[r["e"]] if isinstance(r.get("e"),int) else r.get("e")
        if "Swiglu" in str(nm):
            print("swiglu route:", nm); break
EOF

echo "== ABBA =="
for arm in A B B A B A A B; do
  if [ $arm = A ]; then run "$STOCK" | sed "s/^/A /"; else run "$PATCH" | sed "s/^/B /"; fi
done
cp "$STOCK" "$MLIB"
echo "== restored stock libmlx.so =="
