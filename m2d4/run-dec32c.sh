#!/usr/bin/env bash
# DEC-32 stage 3: formal 5-pair ABBA (A,B,B,A per pair) of
# HK_CDM_BARRIER_MASK=0x140 (minimal coherent set {unk_6,unk_8} found by
# stages 1+2) vs the 0x1FF baseline. CTX is $1 (one ticket per depth).
# The guard's gpu-turn wrapper already owns /tmp/m2-gpu.lock.
set -euo pipefail
test "$(hostname)" = jwm2-linux
CTX="${1:?ctx}"

V=/home/joshuawarren/scratch/wB1-m2d4/venv
DRIVER=/home/joshuawarren/scratch/sc11-m2/sc11-driver.py
M4=/home/joshuawarren/.cache/huggingface/hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b
M2=$(ls -d /home/joshuawarren/.cache/huggingface/hub/models--SiddhJagani--Qwen3.8-2B-mlx-4Bit/snapshots/*/ | tail -1)
D=/home/joshuawarren/scratch/wB1-dec32/abba-c${CTX}
mkdir -p "$D"
rm -f "$D"/win-*.ndjson "$D"/err-*.log

echo "== dec32 stage3 abba ctx=$CTX $(date -u +%FT%TZ)"
test -x "$V/bin/python" && test -f "$DRIVER" && test -d "$M2"

export HF_HUB_OFFLINE=1 MLX_OMARCHY_NO_MLXLM_WARNING=1 \
  VK_ICD_FILENAMES=/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json

leg() { # tag model mask
  HK_CDM_BARRIER_MASK="$3" "$V/bin/python" "$DRIVER" \
    --model "$2" --prompt-tokens "$CTX" --warmup-tokens 8 --tokens 64 \
    --out "$D/win-$1.ndjson" 2>"$D/err-$1.log" || echo "LEG-FAIL $1"
}

for model in 4b 2b; do
  [ "$model" = 4b ] && M="$M4" || M="$M2"
  for pair in 1 2 3 4 5; do
    leg "${model}-p${pair}-m1FF"  "$M" 0x1FF
    leg "${model}-p${pair}-m140"  "$M" 0x140
    leg "${model}-p${pair}-m140r" "$M" 0x140
    leg "${model}-p${pair}-m1FFr" "$M" 0x1FF
  done
done

python3 - "$D" <<'PY'
import json, sys, hashlib, statistics, glob, re
d = sys.argv[1]
def legstat(f):
    rows = [json.loads(l) for l in open(f)][1:]
    if not rows: return None, ""
    h = hashlib.sha256()
    for r in rows: h.update(str(r["tok"]).encode())
    ms = statistics.median((r["t1"]-r["t0"])/1e6 for r in rows)
    return ms, h.hexdigest()[:16]
for model in ("4b", "2b"):
    base_ms = []; test_ms = []; shas = set()
    for f in sorted(glob.glob(f"{d}/win-{model}-*.ndjson")):
        mask = re.search(r"-m(1FF|140)r?\.ndjson$", f).group(1)
        ms, sha = legstat(f)
        if ms is None: print(f"  FAIL {f}"); continue
        shas.add(sha)
        (base_ms if mask == "1FF" else test_ms).append(ms)
    b = statistics.median(base_ms); t = statistics.median(test_ms)
    coh = "IDS-MATCH" if len(shas) == 1 else f"DIVERGED ({len(shas)} shas)"
    print(f"DEC32-3 {model.upper()}: 0x1FF={b:.3f} 0x140={t:.3f} ms/tok"
          f" delta={100*(b-t)/b:+.2f}% {coh} (n1FF={len(base_ms)} n140={len(test_ms)})")
print("DEC32C_DONE")
PY
