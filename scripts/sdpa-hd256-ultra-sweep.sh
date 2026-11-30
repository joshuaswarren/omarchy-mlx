#!/bin/bash
# Ultra sweep for head-width-256 split-K decode (omarchy-mlx issue #482).
# One paste on the Ultra (G13D = M1 Ultra, G14D = M2 Ultra), Omarchy Linux.
#
# Measures the split vs default (fused) routes over key lengths at the
# head-width-256 shapes, gated by exactness, and prints the threshold per
# the rule in receipts/2026-10-23-sdpa-split-decode (the smallest measured
# length where the split route is faster, held across chain and
# independent). Pins: mlx version, libmlx shas, device identity, and the
# route knobs, all printed into the logs.
#
# Usage: bash sdpa-hd256-ultra-sweep.sh [LABEL]
#   LABEL defaults to the hostname. Logs land in
#   receipts/sweeps/<label>-hd256-ultra-<ts>/ (created if the receipts tree
#   exists, else ./ultra-sweep-<ts>/).
set -euo pipefail
LABEL=${1:-$(hostname -s)}
TS=$(date -u +%Y%m%dT%H%M%SZ)

if [ -d receipts ]; then OUT="receipts/sweeps/${LABEL}-hd256-ultra-${TS}"; else OUT="ultra-sweep-${TS}"; fi
mkdir -p "$OUT"

BENCH=receipts/2026-10-28-sdpa-split-hd256/scripts/sdpa-decode-bench.py
NLL=receipts/2026-10-28-sdpa-split-hd256/scripts/nll-compare.py
EXACT=scripts/check-sdpa-decode-exact.py
[ -f "$BENCH" ] || BENCH=receipts/2026-10-23-sdpa-split-decode/scripts/sdpa_bench_fine.py

{
  echo "== Ultra HD-256 sweep: $LABEL  started $(date -u +%FT%TZ)"
  echo "== pins"
  python3 - <<'PY'
import mlx.core as mx
print("mlx", mx.__version__, "default device", mx.default_device())
try:
    dev = mx.metal.device_info() if hasattr(mx, "metal") else None
    print("device info", dev)
except Exception as e:
    print("device info unavailable:", e)
PY
  python3 - <<'PY'
import glob, hashlib, os
base = os.path.dirname(__import__("mlx.core").__file__)
for p in sorted(glob.glob(os.path.join(base, "lib", "libmlx*"))):
    if os.path.isfile(p):
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        print("libmlx", os.path.basename(p), h[:32])
PY
  uname -a
  echo "MLX_OMARCHY_SDPA_DECODE_SPLIT=${MLX_OMARCHY_SDPA_DECODE_SPLIT-unset}"
} | tee "$OUT/pins.txt"

echo "== micro-bench: default arm (split off)" | tee -a "$OUT/pins.txt"
MLX_OMARCHY_SDPA_DECODE_SPLIT=0 python3 "$BENCH" 128 256 384 512 768 1024 2048 4096 \
  | tee "$OUT/bench-default.tee"
# The split arm must FORCE the route (=1), not leave the knob unset: unset
# follows sdpa_split_default, so on a part whose shipped min_keys is N the
# lengths below N would still run fused — the arm would measure fused-vs-fused
# and the threshold below would be noise, and a real crossover under N could
# never be observed (w7Z CHANGES on #1363).
echo "== micro-bench: split arm (forced =1)" | tee -a "$OUT/pins.txt"
MLX_OMARCHY_SDPA_DECODE_SPLIT=1 python3 "$BENCH" 128 256 384 512 768 1024 2048 4096 \
  | tee "$OUT/bench-split.tee"

if [ -f "$EXACT" ]; then
  echo "== exactness: split vs reference" | tee -a "$OUT/pins.txt"
  python3 "$EXACT" | tee "$OUT/exact.tee"
fi
if [ -f "$NLL" ]; then
  echo "== nll comparison (default vs split)" | tee -a "$OUT/pins.txt"
  python3 "$NLL" | tee "$OUT/nll.tee"
fi

echo "== threshold per arm (smallest L where split <= fused for every shape, single AND chain)"
python3 - "$OUT" <<'PY' | tee "$OUT/threshold.txt"
import re, sys
out = sys.argv[1]

# Each bench line is one (shape, length): "SDPA bf16 <name> H.. Hkv.. D.. L<n>:
# single <s> us ...; 8 chained <c> us each ...". The prereg rule needs the split
# win held across every measured shape and across BOTH the single and the
# 8-chained medians — the previous extractor kept the first shape's row per
# length and read "single" only (w7Z CHANGES on #1363).
ROW = re.compile(
    r"(\w+) H(\d+) Hkv(\d+) D(\d+) L(\d+): single (\d+) us .*?8 chained (\d+) us each")

def collect(path):
    d = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = ROW.search(line)
        if m:
            d[(m.group(1), int(m.group(5)))] = (int(m.group(6)), int(m.group(7)))
    return d

d_def = collect(out + "/bench-default.tee")
d_spl = collect(out + "/bench-split.tee")
common = sorted({l for _, l in d_def} & {l for _, l in d_spl})
thresh = None
for length in common:
    shapes = sorted({s for s, l in d_def if l == length} & {s for s, l in d_spl if l == length})
    wins = []
    for s in shapes:
        fs, fc = d_def[(s, length)]
        ss, sc = d_spl[(s, length)]
        ok = ss <= fs and sc <= fc
        wins.append(ok)
        print(f"L{length} {s}: single fused {fs} split {ss} ({'<=' if ss <= fs else '>'}), "
              f"chain fused {fc} split {sc} ({'<=' if sc <= fc else '>'}) -> {'WIN' if ok else 'loss'}")
    if shapes and all(wins) and thresh is None:
        thresh = length
print("THRESHOLD (smallest L where split <= fused on every shape, single and chain):", thresh)
PY

echo "== done $(date -u +%FT%TZ); commit $OUT with SHA256SUMS" | tee -a "$OUT/pins.txt"
