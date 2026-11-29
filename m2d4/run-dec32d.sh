#!/usr/bin/env bash
# DEC-32 stage 4 (coherency stress): 3-pair ABBA of HK_CDM_BARRIER_MASK=0x140
# vs 0x1FF at 256-token generation, ctx 2048 and 4096. Widens the proven
# window past the 64-token ABBA before the mask ships. The guard's gpu-turn
# wrapper already owns /tmp/m2-gpu.lock.
set -euo pipefail
test "$(hostname)" = jwm2-linux

V=/home/joshuawarren/scratch/wB1-m2d4/venv
DRIVER=/home/joshuawarren/scratch/sc11-m2/sc11-driver.py
M4=/home/joshuawarren/.cache/huggingface/hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b
M2=$(ls -d /home/joshuawarren/.cache/huggingface/hub/models--SiddhJagani--Qwen3.8-2B-mlx-4Bit/snapshots/*/ | tail -1)
D=/home/joshuawarren/scratch/wB1-dec32/stress
mkdir -p "$D"

echo "== dec32 stage4 stress $(date -u +%FT%TZ)"
test -x "$V/bin/python" && test -f "$DRIVER" && test -d "$M2" && test -d "$M4"

export HF_HUB_OFFLINE=1 MLX_OMARCHY_NO_MLXLM_WARNING=1 \
  VK_ICD_FILENAMES=/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json

leg() { # tag model ctx mask
  rm -f "$D/win-$1.ndjson"
  HK_CDM_BARRIER_MASK="$4" "$V/bin/python" "$DRIVER" \
    --model "$2" --prompt-tokens "$3" --warmup-tokens 8 --tokens 256 \
    --out "$D/win-$1.ndjson" 2>"$D/err-$1.log" || echo "LEG-FAIL $1"
}

for ctx in 2048 4096; do
  for model in 4b 2b; do
    [ "$model" = 4b ] && M="$M4" || M="$M2"
    for pair in 1 2 3; do
      leg "${model}-c${ctx}-p${pair}-m1FF"  "$M" "$ctx" 0x1FF
      leg "${model}-c${ctx}-p${pair}-m140"  "$M" "$ctx" 0x140
      leg "${model}-c${ctx}-p${pair}-m140r" "$M" "$ctx" 0x140
      leg "${model}-c${ctx}-p${pair}-m1FFr" "$M" "$ctx" 0x1FF
    done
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
for ctx in ("2048", "4096"):
    for model in ("4b", "2b"):
        base_ms = []; test_ms = []; shas = set()
        for f in sorted(glob.glob(f"{d}/win-{model}-c{ctx}-*.ndjson")):
            mask = re.search(r"-m(1FF|140)r?\.ndjson$", f).group(1)
            ms, sha = legstat(f)
            if ms is None: print(f"  FAIL {f}"); continue
            shas.add(sha)
            (base_ms if mask == "1FF" else test_ms).append(ms)
        if not base_ms or not test_ms: print(f"DEC32-4 {model.upper()}-c{ctx}: NO DATA"); continue
        b = statistics.median(base_ms); t = statistics.median(test_ms)
        coh = "IDS-MATCH" if len(shas) == 1 else f"DIVERGED ({len(shas)} shas)"
        print(f"DEC32-4 {model.upper()}-c{ctx}: 0x1FF={b:.3f} 0x140={t:.3f} ms/tok delta={100*(t-b)/b:+.2f}% {coh}")
PY
echo "== GPU-TIMEOUTS delta:" $(($(journalctl -k --since '1 hour ago' -o cat 2>/dev/null | grep -c 'GPU timeout') ))
echo "== DEC32D_DONE"
