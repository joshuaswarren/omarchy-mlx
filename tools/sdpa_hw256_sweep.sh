#!/bin/bash
# One-paste G13D/G14D head-width-256 SDPA sweep driver (issue #482).
# Run on the Ultra Mac itself, from any directory. Produces a dated receipt directory:
#   <RECEIPT>/identity.txt   device, OS, driver, wheel/python pins
#   <RECEIPT>/sweeps/*.tee   the three arms' SDPA256 lines
#   <RECEIPT>/numerics/      greedy-generation compare, fused vs split vs float32 reference
#   <RECEIPT>/threshold.txt  smallest key length where split beats fused in BOTH shapes
#   <RECEIPT>/SHA256SUMS     manifest of everything captured
# Prereqs: the release wheel installed (mlx-lm with the patch-venv series), a model path in
# $MODEL (Qwen3-4B-4bit-class, 32 query heads over 8 KV heads of width 256), schedutil
# governor, no other GPU work. Everything else is in this script.
set -euo pipefail

RECEIPT="${RECEIPT:-$HOME/scratch/hw256-sweep-$(date -u +%Y%m%dT%H%MZ)}"
MODEL="${MODEL:?set MODEL to the model path before pasting}"
REPEATS="${REPEATS:-7}"
BENCH="${BENCH:-$HOME/scratch/sdpa_bench_hw256.py}"
BENCH_URL="${BENCH_URL:-https://raw.githubusercontent.com/joshuaswarren/omarchy-mlx/main/tools/sdpa_bench_hw256.py}"
mkdir -p "$RECEIPT/sweeps" "$RECEIPT/numerics" "$(dirname "$BENCH")"

echo "== identity"
{
  uname -a
  sw_vers 2>/dev/null || cat /etc/os-release
  echo "vulkan:"; vulkaninfo --summary 2>/dev/null | grep -iE "deviceName|driverInfo|apiVersion" | head -6 || true
  echo "mlx:"; python3 -c "import mlx.core as mx; print(mx.__version__, mx.default_device())"
  echo "python:"; python3 -V
  echo "mlx_lm:"; python3 -c "import mlx_lm; print(getattr(mlx_lm, '__version__', 'unknown'))" 2>/dev/null || true
  echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
} | tee "$RECEIPT/identity.txt"

if [ ! -f "$BENCH" ]; then
  command -v curl >/dev/null || { echo "FATAL: $BENCH missing and curl absent"; exit 1; }
  curl -fsSL -o "$BENCH" "$BENCH_URL"
fi
python3 -m py_compile "$BENCH"

echo "== sweeps (three arms)"
for arm in default split pv; do
  case $arm in
    default) unset MLX_OMARCHY_SDPA_DECODE_SPLIT MLX_OMARCHY_SDPA_SPLIT_PV || true ;;
    split)   export MLX_OMARCHY_SDPA_DECODE_SPLIT=1; unset MLX_OMARCHY_SDPA_SPLIT_PV || true ;;
    pv)      export MLX_OMARCHY_SDPA_DECODE_SPLIT=1 MLX_OMARCHY_SDPA_SPLIT_PV=1 ;;
  esac
  echo "-- arm $arm"
  python3 "$BENCH" "$REPEATS" 2>&1 | tee "$RECEIPT/sweeps/hw256-$arm.tee"
done
unset MLX_OMARCHY_SDPA_DECODE_SPLIT MLX_OMARCHY_SDPA_SPLIT_PV || true

echo "== numerics gate (greedy 64 tokens + top-2 logprob gaps, fused vs split vs float32 reference)"
cat > "$RECEIPT/numerics/gen.py" <<'PYGEN'
"""Greedy generation, token ids and the top-2 log-probability gap per step, JSON out.
usage: gen.py MODEL OUT.json [float32]   (vendored pattern from
receipts/2026-10-23-sdpa-split-decode/scripts/gen_tokens.py)"""
import json, sys
import mlx.core as mx
from mlx_lm import load, stream_generate

model_dir, out = sys.argv[1], sys.argv[2]
model, tok = load(model_dir)
if len(sys.argv) > 3 and sys.argv[3] == "float32":
    model.set_dtype(mx.float32)
text = "Repeat after me: the head width is two hundred fifty six and the"
ids = tok.encode(text)
for _ in stream_generate(model, tok, tok.encode("Warm up the GPU."), max_tokens=8):
    pass
tokens, gaps = [], []
for r in stream_generate(model, tok, ids, max_tokens=64):
    tokens.append(int(r.token))
    top = sorted(mx.topk(r.logprobs.astype(mx.float32), 2).tolist())
    gaps.append(top[1] - top[0])
with open(out, "w") as f:
    json.dump({"prompt_tokens": len(ids), "tokens": tokens, "top2_gap": gaps}, f)
print("GEN done", len(ids), len(tokens), flush=True)
PYGEN
for arm in fused split ref32; do
  case $arm in
    fused) export MLX_OMARCHY_SDPA_DECODE_SPLIT=0; unset MLX_OMARCHY_SDPA_SPLIT_PV || true ;;
    split) export MLX_OMARCHY_SDPA_DECODE_SPLIT=1; unset MLX_OMARCHY_SDPA_SPLIT_PV || true ;;
    ref32) export MLX_OMARCHY_SDPA_DECODE_SPLIT=0; unset MLX_OMARCHY_SDPA_SPLIT_PV || true ;;
  esac
  EXTRA=""
  if [ "$arm" = ref32 ]; then EXTRA=float32; fi
  python3 "$RECEIPT/numerics/gen.py" "$MODEL" "$RECEIPT/numerics/$arm.json" $EXTRA 2>&1 | tail -2
done
unset MLX_OMARCHY_SDPA_DECODE_SPLIT MLX_OMARCHY_SDPA_SPLIT_PV || true
python3 - "$RECEIPT/numerics" <<'PYCMP' 2>&1 | tee "$RECEIPT/numerics/gencmp.out"
import json, sys
d = sys.argv[1]
def div(a, b):
    ta, tb = a["tokens"], b["tokens"]
    return next((i for i in range(min(len(ta), len(tb))) if ta[i] != tb[i]), None)
fused = json.load(open(d + "/fused.json"))
split = json.load(open(d + "/split.json"))
ref32 = json.load(open(d + "/ref32.json"))
fs = div(fused, split)
print("GENCMP fused vs split: first divergence at token", fs if fs is not None else "none (identical)")
print("GENCMP fused vs ref32: first divergence at token", div(fused, ref32))
print("GENCMP split vs ref32: first divergence at token", div(split, ref32))
print("GATE fused-vs-split:", "PASS" if fs is None else "FAIL")
PYCMP

echo "== threshold (smallest kv where split beats default in BOTH shapes of work)"
python3 - "$RECEIPT/sweeps" <<'PYTH' | tee "$RECEIPT/threshold.txt"
import re, sys
ROW = re.compile(r"kv (\d+): independent ([\d.]+) us per call .*; chain ([\d.]+) us per call")
def collect(path):
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = ROW.search(line)
        if m:
            out[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    return out
base = collect(sys.argv[1] + "/hw256-default.tee")
splt = collect(sys.argv[1] + "/hw256-split.tee")
pv = collect(sys.argv[1] + "/hw256-pv.tee")
thresh = None
for kv in sorted(set(base) & set(splt)):
    fi, fc = base[kv]
    si, sc = splt[kv]
    ok = si <= fi and sc <= fc
    extra = ""
    if kv in pv:
        pi, pc = pv[kv]
        extra = f" pv {pi}/{pc}"
    print(f"kv {kv}: fused {fi}/{fc} us, split {si}/{sc} us{extra} -> {'WIN' if ok else 'loss'}")
    if ok and thresh is None:
        thresh = kv
print("THRESHOLD (smallest kv where split <= fused on independent AND chain):", thresh)
PYTH

echo "== manifest"
( cd "$RECEIPT" && find . -type f ! -name SHA256SUMS -print0 | xargs -0 \
    sh -c 'if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi' _ \
    > SHA256SUMS )
echo "receipt: $RECEIPT"
