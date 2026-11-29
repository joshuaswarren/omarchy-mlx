#!/usr/bin/env bash
# DEC-32 stage 2: minimal coherent HK_CDM_BARRIER_MASK inside bits {5,6,8}.
# Stage 1 found only 0x160 (bits 5+6+8) and 0x000 coherent vs the 0x1FF
# baseline; every single bit diverged. This stage probes the three 2-bit
# subsets, two supersets (does a 4th bit buy perf), and repeats 0x1FF /
# 0x160 / 0x000 for run-to-run stability. Greedy-ids sha vs the 0x1FF
# baseline of the same model+ctx is the coherency gate. The guard's
# gpu-turn wrapper already owns /tmp/m2-gpu.lock.
set -euo pipefail
test "$(hostname)" = jwm2-linux

V=/home/joshuawarren/scratch/wB1-m2d4/venv
DRIVER=/home/joshuawarren/scratch/sc11-m2/sc11-driver.py
M4=/home/joshuawarren/.cache/huggingface/hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b
M2=$(ls -d /home/joshuawarren/.cache/huggingface/hub/models--SiddhJagani--Qwen3.8-2B-mlx-4Bit/snapshots/*/ | tail -1)
D=/home/joshuawarren/scratch/wB1-dec32/out2
mkdir -p "$D"
rm -f "$D"/win-*.ndjson "$D"/err-*.log

echo "== dec32 stage2 $(date -u +%FT%TZ)"
test -x "$V/bin/python" && test -f "$DRIVER" && test -d "$M2"

export HF_HUB_OFFLINE=1 MLX_OMARCHY_NO_MLXLM_WARNING=1 \
  VK_ICD_FILENAMES=/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json

# tag = r<N>-m<mask>: rep index keeps repeat legs distinct in filenames.
LEGS="
r1-m1FF r1-m160 r2-m160 r3-m160
r1-m060 r1-m120 r1-m140
r1-m170 r1-m1E0
r1-m000 r2-m000
"

leg() { # tag model ctx mask
  HK_CDM_BARRIER_MASK="$4" "$V/bin/python" "$DRIVER" \
    --model "$2" --prompt-tokens "$3" --warmup-tokens 8 --tokens 64 \
    --out "$D/win-$1.ndjson" 2>"$D/err-$1.log" || echo "LEG-FAIL $1"
}

for ctx in 512 2048; do
  for t in $LEGS; do
    m="0x${t##*-m}"
    [ "$ctx" = 2048 ] && case "$m" in 0x1FF|0x160|0x140|0x060|0x120) ;; *) continue;; esac
    leg "4b-c${ctx}-${t}" "$M4" "$ctx" "$m"
    leg "2b-c${ctx}-${t}" "$M2" "$ctx" "$m"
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
    for ctx in (512, 2048):
        base_ms, base_sha = legstat(f"{d}/win-{model}-c{ctx}-r1-m1FF.ndjson")
        print(f"DEC32-2 {model.upper()} CTX {ctx} (base {base_ms and round(base_ms,3)} ids {base_sha}):")
        rows_out = []
        for f in sorted(glob.glob(f"{d}/win-{model}-c{ctx}-*.ndjson")):
            tag = re.search(r"-(r\d+-m[0-9A-Fa-f]+)\.ndjson$", f).group(1)
            ms, sha = legstat(f)
            if ms is None:
                rows_out.append(f"  {tag}: FAIL"); continue
            coh = "baseline" if tag == "r1-m1FF" else ("COHERENT" if sha == base_sha else "DIVERGED")
            delta = "" if tag == "r1-m1FF" else f" delta={100*(base_ms-ms)/base_ms:+.2f}%"
            rows_out.append(f"  {tag}: {ms:.3f} ms/tok ids={sha} {coh}{delta}")
        print("\n".join(rows_out))
print("DEC32B_DONE")
PY
