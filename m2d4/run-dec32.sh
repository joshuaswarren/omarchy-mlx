#!/usr/bin/env bash
# DEC-32: HK_CDM_BARRIER_MASK single-bit bisect on jwm2-linux (G14C).
# Screens each flag bit of the default 0x1FF CDM compute-barrier mask plus
# the 0x160 known-winner and the 0x000 incoherent ceiling on stock wheels,
# greedy 64-token legs. Coherency gate: a mask is coherent only if its
# greedy token ids sha256 equals the 0x1FF baseline's. The guard's gpu-turn
# wrapper already owns /tmp/m2-gpu.lock — no inner turn.
set -euo pipefail
test "$(hostname)" = jwm2-linux

V=/home/joshuawarren/scratch/wB1-m2d4/venv
DRIVER=/home/joshuawarren/scratch/sc11-m2/sc11-driver.py
M4=/home/joshuawarren/.cache/huggingface/hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b
M2=$(ls -d /home/joshuawarren/.cache/huggingface/hub/models--SiddhJagani--Qwen3.8-2B-mlx-4Bit/snapshots/*/ | tail -1)
D=/home/joshuawarren/scratch/wB1-dec32/out
mkdir -p "$D"
rm -f "$D"/win-*.ndjson "$D"/err-*.log

echo "== dec32 bisect $(date -u +%FT%TZ)"
test -x "$V/bin/python" && test -f "$DRIVER" && test -d "$M2"

export HF_HUB_OFFLINE=1 MLX_OMARCHY_NO_MLXLM_WARNING=1 \
  VK_ICD_FILENAMES=/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json

MASKS="0x1FF 0x160 0x001 0x002 0x004 0x008 0x010 0x020 0x040 0x080 0x100 0x000"

leg() { # tag model ctx mask
  HK_CDM_BARRIER_MASK="$4" "$V/bin/python" "$DRIVER" \
    --model "$2" --prompt-tokens "$3" --warmup-tokens 8 --tokens 64 \
    --out "$D/win-$1.ndjson" 2>"$D/err-$1.log" || echo "LEG-FAIL $1"
}

for ctx in 512 2048; do
  for m in $MASKS; do
    [ "$ctx" = 2048 ] && case "$m" in 0x1FF|0x160|0x000) ;; *) continue;; esac
    leg "4b-c${ctx}-m${m#0x}" "$M4" "$ctx" "$m"
    leg "2b-c${ctx}-m${m#0x}" "$M2" "$ctx" "$m"
  done
done

python3 - "$D" <<'PY'
import json, sys, hashlib, statistics, glob
d = sys.argv[1]
def legstat(f):
    rows = [json.loads(l) for l in open(f)][1:]
    if not rows: return None, ""
    h = hashlib.sha256()
    for r in rows: h.update(str(r["tok"]).encode())
    ms = statistics.median((r["t1"]-r["t0"])/1e6 for r in rows)
    return ms, h.hexdigest()[:16]
for model in ("4b", "2b"):
    for ctx in (512, 2048):
        base_ms = base_sha = None
        print(f"DEC32 {model.upper()} CTX {ctx}:")
        for f in sorted(glob.glob(f"{d}/win-{model}-c{ctx}-*.ndjson")):
            mask = f.rsplit("-m", 1)[1].split(".")[0]
            ms, sha = legstat(f)
            if mask == "1FF": base_ms, base_sha = ms, sha
            if ms is None:
                print(f"  mask 0x{mask:>3s}: FAIL")
                continue
            tag = "baseline" if mask == "1FF" else ("COHERENT" if sha == base_sha else "DIVERGED")
            delta = "" if mask == "1FF" else f" delta={100*(base_ms-ms)/base_ms:+.2f}%"
            print(f"  mask 0x{mask:>3s}: {ms:.3f} ms/tok ids={sha} {tag}{delta}")
print("DEC32_DONE")
PY
