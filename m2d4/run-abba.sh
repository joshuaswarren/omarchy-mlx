#!/usr/bin/env bash
# M2D-4 respin ABBA: staged-Q QROPE fold (env=1) vs unfused (env=0),
# same wheel both arms, 5 alternating pairs, ctx512 + ctx2048, Qwen3-4B.
set -euo pipefail
test "$(hostname)" = jwm2-linux
# The ticket preflight already pins the boot id; duplicating it here only
# adds a second stale-pin failure point across reboots.

SHA=58c0697dfcdd19ab7064623f6ecd5685bb1b8960
BASE=/home/joshuawarren/scratch/wB1-m2d4
SRC=$BASE/omarchy-mlx
V=$BASE/venv
M=/home/joshuawarren/.cache/huggingface/hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b
DRIVER=/home/joshuawarren/scratch/sc11-m2/sc11-driver.py
D=$BASE/out
mkdir -p "$D"
rm -f "$D"/win-*.ndjson "$D"/err-*.log

echo "== m2d4 build $(date -u +%FT%TZ) sha=$SHA"
# A prior attempt's work dir already has the overlay patches applied;
# prepare-mlx re-patches, so start it clean.
rm -rf "$BASE/work"
if [ ! -d "$SRC/.git" ]; then
  git clone --filter=blob:none https://github.com/joshuaswarren/omarchy-mlx.git "$SRC"
fi
git -C "$SRC" fetch origin "$SHA" 2>/dev/null || git -C "$SRC" fetch origin
git -C "$SRC" checkout --detach "$SHA"
env -u MLX_OMARCHY_SOURCE_COMMIT -u MLX_OMARCHY_LOCAL_VERSION -u CMAKE_ARGS \
  DEV_RELEASE=1 CMAKE_BUILD_PARALLEL_LEVEL=6 \
  MLX_OMARCHY_WORK_DIR=$BASE/work \
  MLX_OMARCHY_WHOLE_BUNDLE_DIR=/usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages/mlx/share/mlx-omarchy/parakeet-1/bundles/parakeet-encoder-whole \
  nice -n 19 ionice -c3 bash "$SRC/scripts/build-wheel.sh" > "$BASE/build.log" 2>&1
WHL=$(ls "$SRC"/dist/mlx_omarchy-*.whl | tail -1)
echo "== wheel $WHL $(sha256sum "$WHL" | cut -c1-16)"

if [ ! -x "$V/bin/python" ]; then
  python3.14 -m venv "$V"
fi
# The driver needs only mlx_lm + mlx.core; the stock venv's full freeze
# drags in PyPI-absent packages (en_core_web_sm ships via spacy URLs, so
# pip can never resolve it). Pin the stock mlx-lm version instead.
nice -n 19 ionice -c3 "$V/bin/python" -m pip install -q 'mlx-lm==0.31.3'
nice -n 19 ionice -c3 "$V/bin/python" -m pip install -q --no-deps --force-reinstall "$WHL"
"$V/bin/python" -c 'import mlx.core as mx; print("wheel", mx.__version__)'

# ONLINE=0 keeps ctx512 off the online-rope route so both ctx values ride
# split+bk64 where the fold can engage (same forcing as the recorded run);
# identical for both arms.
export HF_HUB_OFFLINE=1 MLX_OMARCHY_NO_MLXLM_WARNING=1 MLX_OMARCHY_SDPA_ONLINE=0 \
  VK_ICD_FILENAMES=/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json

leg() { # label flag ctx
  MLX_OMARCHY_SDPA_SPLIT_QROPE="$2" "$V/bin/python" "$DRIVER" \
    --model "$M" --prompt-tokens "$3" --warmup-tokens 8 --tokens 64 \
    --out "$D/win-$1.ndjson" 2>"$D/err-$1.log" || echo "ARM-FAIL $1"
}
sum() {
  python3 - "$D" "$1" <<'PY'
import json, sys, hashlib, statistics, glob, os
d, ctx = sys.argv[1], sys.argv[2]
arms = {}
for arm in ("0", "1"):
    rows, h = [], hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(d, f"win-c{ctx}-f{arm}-*.ndjson"))):
        rs = [json.loads(l) for l in open(f)]
        rows += [(r["t1"]-r["t0"])/1e6 for r in rs[1:]]
        for r in rs[1:]:
            h.update(str(r["tok"]).encode())
    arms[arm] = (statistics.median(rows) if rows else float("nan"), h.hexdigest()[:16])
a, b = arms["0"], arms["1"]
match = "IDS-MATCH" if a[1] == b[1] else "IDS-DIFFER"
delta = (b[0]-a[0])/a[0]*100 if a[0] == a[0] else float("nan")
print(f"CTX {ctx}: unfused {a[0]:.3f} ms/tok folded {b[0]:.3f} ms/tok delta {delta:+.2f}% {match} {a[1]}")
PY
}

for ctx in 512 2048; do
  leg "c$ctx-warm" 0 "$ctx"
  # 5 alternating pairs: A B | B A | A B | B A | A B  (A=unfused 0, B=folded 1)
  leg "c$ctx-f0-1" 0 "$ctx"; leg "c$ctx-f1-1" 1 "$ctx"
  leg "c$ctx-f1-2" 1 "$ctx"; leg "c$ctx-f0-2" 0 "$ctx"
  leg "c$ctx-f0-3" 0 "$ctx"; leg "c$ctx-f1-3" 1 "$ctx"
  leg "c$ctx-f1-4" 1 "$ctx"; leg "c$ctx-f0-4" 0 "$ctx"
  leg "c$ctx-f0-5" 0 "$ctx"; leg "c$ctx-f1-5" 1 "$ctx"
  sum "$ctx"
done
echo "M2D4_ABBA_DONE"
