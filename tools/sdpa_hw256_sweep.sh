#!/bin/bash
# One-paste G13D/G14D head-width-256 SDPA sweep driver (issue #482).
# Run on the Ultra Mac itself, from any directory. Produces a dated receipt directory:
#   <RECEIPT>/identity.txt   device, OS, driver, wheel/python pins
#   <RECEIPT>/sweeps/*.tee   the three arms' SDPA256 lines
#   <RECEIPT>/numerics/      greedy-generation compare, fused vs split vs float32 reference
#   <RECEIPT>/SHA256SUMS     manifest of everything captured
# Prereqs: the release wheel installed (mlx-lm with the patch-venv series), a model path in
# $MODEL (Qwen3-4B-4bit-class, 32 query heads over 8 KV heads of width 256), schedutil
# governor, no other GPU work. Everything else is in this script.
set -euo pipefail

RECEIPT="${RECEIPT:-$HOME/scratch/hw256-sweep-$(date -u +%Y%m%dT%H%MZ)}"
MODEL="${MODEL:?set MODEL to the model path before pasting}"
REPEATS="${REPEATS:-7}"
BENCH="${BENCH:-$HOME/scratch/sdpa_bench_hw256.py}"
mkdir -p "$RECEIPT/sweeps" "$RECEIPT/numerics"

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

command -v curl >/dev/null || true
[ -f "$BENCH" ] || curl -sSL -o "$BENCH" "${BENCH_URL:-https://raw.githubusercontent.com/joshuaswarren/omarchy-mlx/W7K-BRANCH/tools/sdpa_bench_hw256.py}"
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

echo "== numerics gate (greedy 64 tokens, fused vs split vs float32 reference)"
NUMERICS="${NUMERICS:-}"
if [ -z "$NUMERICS" ]; then
  cat > "$RECEIPT/numerics/gen.py" <<'PYGEN'
import json, sys
from mlx_lm import load, generate
model_path, out_path = sys.argv[1], sys.argv[2]
ref32 = out_path.endswith("ref32.json")
model, tokenizer = load(model_path)
if ref32:
    import mlx.core as mx
    model = model.astype(mx.float32)
text, toks = generate(model, tokenizer, prompt="Repeat after me: the head width is two hundred fifty six and the", max_tokens=64, verbose=False)
json.dump({"model_path": model_path, "tokens": list(toks), "top2_gap": [], "text": text}, open(out_path, "w"))
print("generated", len(toks), "tokens ref32=", ref32)
PYGEN
  NUMERICS="$RECEIPT/numerics/gen.py"
fi
for arm in default split ref32; do
  case $arm in
    default) unset MLX_OMARCHY_SDPA_DECODE_SPLIT || true ;;
    split)   export MLX_OMARCHY_SDPA_DECODE_SPLIT=0 || true ;;
    ref32)   unset MLX_OMARCHY_SDPA_DECODE_SPLIT || true ;;
  esac
  REF=""
  [ "$arm" = ref32 ] && REF=".ref32"
  python3 "$NUMERICS" "$MODEL" "$RECEIPT/numerics/$arm$REF.json" 2>&1 | tail -2
done
python3 - <<'PYCMP' 2>&1 | tee "$RECEIPT/numerics/gencmp.out"
import json, sys
d = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
first = next((i for i in range(min(len(d["tokens"]), len(b["tokens"]))) if d["tokens"][i] != b["tokens"][i]), None)
print("GENCMP first divergence:", first if first is not None else "none (default vs split identical)")
PYCMP
echo numerics-done

echo "== manifest"
( cd "$RECEIPT" && find . -type f ! -name SHA256SUMS -exec sha256sum {} \; > SHA256SUMS )
echo "receipt: $RECEIPT"
