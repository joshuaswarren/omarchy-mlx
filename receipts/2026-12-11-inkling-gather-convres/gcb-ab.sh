#!/usr/bin/env bash
# Inkling-2-Mini decode on the 16-inch M1 Max with the expert output GEMM conv-res fold (GC_SHA): GC_SHA's release
# wheel (built on the 13-inch M1) in gca/venv-<short SHA> with mlx-lm 0.32.0 and GC_SHA's patch series. Arms in that one
# venv: f (default, the expert output GEMM runs the post-MLP combine and conv-res split pass) and o
# (MLX_OMARCHY_INKLING_GATHER_CONVRES=0, the gather and the combine conv-res split as on main).
# usage: gcb-ab.sh 1|2
# Phase 1: identity and provenance; waves and dispatches per decode token for f and o (wave_count.py); logits of f
# and o in one process along mlx-lm's prefill split, 3 prompts, 64 decode steps (probe_flag3.py), which must be
# bit-equal; decode processes 1-8 in the order f,o,o,f,f,o,o,f. Phase 2: identity and provenance; decode processes
# 9-16 in the order o,f,f,o,o,f,f,o; check_digests.py across all sixteen. Each decode process is decode_steady.py
# (3 prompts, 8 warm tokens, 3 rounds of 64 tokens); before each one the run waits up to 240 s for the SoC die to
# cool to 80 C. Both phases end with a Vulkan device reopen. Exit 1 when a step fails. System Vulkan ICD. The guard
# row holds the Apple GPU lock.
set -uo pipefail
: "${WORK:=$HOME/scratch/work}"
PHASE=${1:?usage: gcb-ab.sh 1|2}
B=$WORK/gca
GC_SHA=527587bb5a7ad936622cf0547c0342df37a9ddb6
ARM=MLX_OMARCHY_INKLING_GATHER_CONVRES=0
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
V=$B/venv-${GC_SHA:0:7}
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py mlx_provenance.py probe_flag3.py wave_count.py \
  rbw/*+"${GC_SHA:0:7}"-*.whl || exit 1
echo "phase $PHASE kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
for f in os-fw-version system-fw-version m1n1-stage2-version; do
  echo "firmware $f: $(tr -d '\0' < "/proc/device-tree/chosen/asahi,$f")"
done
pacman -Q vulkan-aurora linux-aurora
vulkaninfo --summary 2>/dev/null |
  grep -E '^\s*(apiVersion|driverVersion|deviceName|driverID|driverName|driverInfo|conformanceVersion)\s*='
SMC=$(dirname "$(grep -l '^macsmc_hwmon$' /sys/class/hwmon/hwmon*/name | head -1)")

# die_mc: the SoC die temperature in millidegrees C
die_mc() {
  local l
  for l in "$SMC"/temp*_label; do
    if [ "$(cat "$l")" = "SoC Die Temperature" ]; then
      cat "${l%_label}_input"
      return
    fi
  done
  echo 0
}

# temps: the SoC die temperature and the hottest readable SMC sensor, in degrees C
temps() {
  local die=0 max=0 v l
  for l in "$SMC"/temp*_label; do
    v=$(cat "${l%_label}_input" 2>/dev/null) || continue
    [ "$(cat "$l")" = "SoC Die Temperature" ] && die=$v
    [ "$v" -gt "$max" ] && max=$v
  done
  printf 'soc_die %s.%s C, max sensor %s.%s C' "$((die / 1000))" "$((die % 1000 / 100))" "$((max / 1000))" \
    "$((max % 1000 / 100))"
}

# cool: wait until the SoC die reads 80 C or less, at most 240 s
cool() {
  local t=0
  while [ "$t" -lt 240 ] && [ "$(die_mc)" -gt 80000 ]; do
    sleep 10
    t=$((t + 10))
  done
  echo "waited ${t} s"
}

# decode: one decode_steady.py process per arm letter, numbered from $1
decode() {
  local n=$1 arm log rc
  shift
  for arm in "$@"; do
    log=$WORK/gcb-i-$n-$arm.log
    if [ "$arm" = o ]; then envs=("$ARM"); else envs=(); fi
    echo "== decode $n arm $arm load $(cut -d' ' -f1-3 /proc/loadavg); cool: $(cool); before: $(temps)"
    env "${envs[@]}" timeout 600 "$V/bin/python" -u decode_steady.py --rounds 3 --tokens 64 --warm 8 \
      --provenance "$WORK/mlx_provenance.py" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]' > "$log"
    rc=${PIPESTATUS[0]}
    echo "decode exit $rc" >> "$log"
    echo "after: $(temps)"
    grep -E '^provenance:|^(chat|code|eng) \| A ' "$log"
    echo "decode exit $rc"
    [ "$rc" = 0 ] || exit 1
    n=$((n + 1))
  done
}

reopen() {
  vulkaninfo --summary > "$B/gcb-reopen-$PHASE.log" 2>&1
  echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/gcb-reopen-$PHASE.log")"
  echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
}

mkdir -p "$B"
tree=$B/tree-gc
w=$(ls rbw/mlx_omarchy-*+"${GC_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
s=$(ls rbw/mlx-*+"${GC_SHA:0:7}"-py3-none-any.whl)
if [ "$PHASE" = 1 ]; then
  [ -d "$tree/.git" ] || git init -q "$tree"
  git -C "$tree" fetch -q --depth 1 "$REPO" "$GC_SHA" || exit 1
  git -C "$tree" checkout -q --detach "$GC_SHA" || exit 1
  if [ ! -e "$V" ]; then
    python3 -m venv --system-site-packages "$V" || exit 1
    printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
      > "$V/lib/python3.14/site-packages/omarchy-system-deps.pth"
    "$V/bin/python" -m pip install -q --no-deps "$w" "$s" "$LMWHL" 2>&1 | grep -v '^\[notice\]'
    (cd "$tree" && bash scripts/apply-mlx-lm-patches.sh "$V") > "$B/gcb-apply.log" 2>&1
    tail -1 "$B/gcb-apply.log"
    if grep -q "does not apply" "$B/gcb-apply.log"; then
      echo "refuse: patch series did not apply"
      exit 1
    fi
  fi
fi
test "$(git -C "$tree" rev-parse HEAD)" = "$GC_SHA" || { echo "refuse: $tree is not at $GC_SHA"; exit 1; }
grep -q "global-relmask-norm" "$B/gcb-apply.log" || { echo "refuse: venv-gc lacks main's patch series"; exit 1; }
out=$("$V/bin/python" mlx_provenance.py --expect-wheel "$w")
echo "venv-gc: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+${GC_SHA:0:7}"; then
  echo "provenance failed"
  exit 1
fi

if [ "$PHASE" = 2 ]; then
  decode 9 o f f o o f f o
  echo "== arms f and o across"
  python3 check_digests.py --across "$WORK"/gcb-i-*-?.log || exit 1
  reopen
  exit 0
fi

kid() {
  python3 - "$tree/overlay/mlx/backend/omarchy/compute.h" "$1" <<'PY'
import re, sys
body = re.search(r"enum class ComputeKernel : uint16_t \{(.*?)\n\};", open(sys.argv[1]).read(), re.S).group(1)
print(re.findall(r"^\s*([A-Za-z][A-Za-z0-9]*)\s*(?:=[^,]+)?,", body, re.M).index(sys.argv[2]))
PY
}
names=(GatherQmmNvfp4L8S8R2BF16 GatherQmmNvfp4L8S8R2ConvResEpiBF16 InklingPostMlpConvResSplitCombineSg32BF16
  InklingPostAttnConvNormSplitSumSqSg32BF16 DepthAttentionVec4ApplyFoldSg32F32 DepthAttentionNormVec4ApplyFoldSg32BF16
  DepthAttentionVec4ApplyFoldRecomputeSg32F32 DepthAttentionNormVec4ApplyFoldRecomputeSg32BF16)
kargs=()
echo "== waves (kernel ids)"
for k in "${names[@]}"; do
  id=$(kid "$k") || exit 1
  echo "$k $id"
  kargs+=(--kernel "$id")
done
for arm in f o; do
  if [ "$arm" = o ]; then envs=("$ARM"); else envs=(); fi
  env "${envs[@]}" timeout 900 "$V/bin/python" -u wave_count.py --tokens 16 "${kargs[@]}" \
    > "$WORK/gcb-waves-$arm.log" 2>&1
  rc=$?
  echo "$arm: $(grep -E '^\{' "$WORK/gcb-waves-$arm.log") exit $rc"
  [ "$rc" = 0 ] || { tail -5 "$WORK/gcb-waves-$arm.log"; exit 1; }
done

echo "== bits f against o along the prefill split"
timeout 900 "$V/bin/python" -u probe_flag3.py "$ARM" 64 2>&1 |
  grep -vE '^\[notice\]|^\[transformers\]' > "$WORK/gcb-flag3.log"
rc=${PIPESTATUS[0]}
cat "$WORK/gcb-flag3.log"
echo "flag3 exit $rc"
[ "$rc" = 0 ] || exit 1

decode 1 f o o f f o o f
reopen
