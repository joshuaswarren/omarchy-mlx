#!/usr/bin/env bash
# Inkling-2-Mini decode on the 16-inch M1 Max: the conv-res epilogue gather with the next iteration's x words loaded
# one iteration ahead (E_SHA) against the epilogue gather as in #2141 (P_SHA, the same C++ and the same shaders
# otherwise). Each SHA's release wheel (built on the 13-inch M1) in its own venv, gca/venv-<short SHA>, with mlx-lm
# 0.32.0 and that SHA's patch series. Arms: p (venv-P, default), e (venv-E, default); o (venv-E,
# MLX_OMARCHY_INKLING_GATHER_CONVRES=0, the gather and the combine conv-res split as on main) for waves and bits only.
# usage: gx-ab.sh 1|2
# Phase 1: identity and provenance of both venvs (each must verify against its own wheel, and their stamps must
# differ); waves and dispatches per decode token for p, e and o (wave_count.py); logits of e and o in one process
# along mlx-lm's prefill split, 3 prompts, 64 decode steps (probe_flag3.py), which must be bit-equal; decode processes
# 1-8 in the order p,e,e,p,p,e,e,p. Phase 2: identity and provenance; decode processes 9-16 in the order
# e,p,p,e,e,p,p,e; check_digests.py across all sixteen. Each decode process is decode_steady.py (3 prompts, 8 warm
# tokens, 3 rounds of 64 tokens); before each one the run waits up to 240 s for the SoC die to cool to 80 C. Both
# phases end with a Vulkan device reopen. Exit 1 when a step fails. System Vulkan ICD. The guard row holds the whole
# host (quiet-host).
set -uo pipefail
: "${WORK:=$HOME/scratch/work}"
PHASE=${1:?usage: gx-ab.sh 1|2}
B=$WORK/gca
P_SHA=30ccebd3be0d3a13927124521cbea27bdd984c68
E_SHA=c3a3f90320c5fbec9f5e7970d1a027a45c47fa76
ARM=MLX_OMARCHY_INKLING_GATHER_CONVRES=0
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
VP=$B/venv-${P_SHA:0:7}
VE=$B/venv-${E_SHA:0:7}
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py mlx_provenance.py probe_flag3.py wave_count.py \
  rbw/*+"${P_SHA:0:7}"-*.whl rbw/*+"${E_SHA:0:7}"-*.whl || exit 1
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

# decode: one decode_steady.py process per arm letter (p: venv-P, e: venv-E), numbered from $1
decode() {
  local n=$1 arm log rc v
  shift
  for arm in "$@"; do
    log=$WORK/gx-i-$n-$arm.log
    if [ "$arm" = p ]; then v=$VP; else v=$VE; fi
    echo "== decode $n arm $arm load $(cut -d' ' -f1-3 /proc/loadavg); cool: $(cool); before: $(temps)"
    timeout 600 "$v/bin/python" -u decode_steady.py --rounds 3 --tokens 64 --warm 8 \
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
  vulkaninfo --summary > "$B/gx-reopen-$PHASE.log" 2>&1
  echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/gx-reopen-$PHASE.log")"
  echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
}

# verify: the venv's loaded libmlx.so matches its wheel's RECORD and carries the SHA's stamp
verify() {
  local v=$1 sha=$2 w out
  w=$(ls rbw/mlx_omarchy-*+"${sha:0:7}"-cp314-cp314-linux_aarch64.whl)
  out=$("$v/bin/python" mlx_provenance.py --expect-wheel "$w")
  echo "${v##*/}: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+${sha:0:7}"; then
    echo "provenance failed"
    exit 1
  fi
}

mkdir -p "$B"
tree=$B/tree-gx
if [ "$PHASE" = 1 ]; then
  [ -d "$tree/.git" ] || git init -q "$tree"
  git -C "$tree" fetch -q --depth 1 "$REPO" "$E_SHA" || exit 1
  git -C "$tree" checkout -q --detach "$E_SHA" || exit 1
  if [ ! -e "$VE" ]; then
    w=$(ls rbw/mlx_omarchy-*+"${E_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
    s=$(ls rbw/mlx-*+"${E_SHA:0:7}"-py3-none-any.whl)
    python3 -m venv --system-site-packages "$VE" || exit 1
    printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
      > "$VE/lib/python3.14/site-packages/omarchy-system-deps.pth"
    "$VE/bin/python" -m pip install -q --no-deps "$w" "$s" "$LMWHL" 2>&1 | grep -v '^\[notice\]'
    (cd "$tree" && bash scripts/apply-mlx-lm-patches.sh "$VE") > "$B/gx-apply.log" 2>&1
    tail -1 "$B/gx-apply.log"
    if grep -q "does not apply" "$B/gx-apply.log"; then
      echo "refuse: patch series did not apply"
      exit 1
    fi
  fi
fi
test "$(git -C "$tree" rev-parse HEAD)" = "$E_SHA" || { echo "refuse: $tree is not at $E_SHA"; exit 1; }
grep -q "global-relmask-norm" "$B/gx-apply.log" || { echo "refuse: venv-E lacks main's patch series"; exit 1; }
[ -x "$VP/bin/python" ] || { echo "refuse: no $VP"; exit 1; }
verify "$VP" "$P_SHA"
verify "$VE" "$E_SHA"

if [ "$PHASE" = 2 ]; then
  decode 9 e p p e e p p e
  echo "== arms p and e across"
  python3 check_digests.py --across "$WORK"/gx-i-*-?.log || exit 1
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
names=(GatherQmmNvfp4L8S8R2BF16 GatherQmmNvfp4L8S8R2ConvResEpiBF16 InklingPostMlpConvResSplitCombineSg32BF16)
kargs=()
echo "== waves (kernel ids)"
for k in "${names[@]}"; do
  id=$(kid "$k") || exit 1
  echo "$k $id"
  kargs+=(--kernel "$id")
done
for arm in p e o; do
  if [ "$arm" = o ]; then envs=("$ARM"); else envs=(); fi
  if [ "$arm" = p ]; then v=$VP; else v=$VE; fi
  env "${envs[@]}" timeout 900 "$v/bin/python" -u wave_count.py --tokens 16 "${kargs[@]}" \
    > "$WORK/gx-waves-$arm.log" 2>&1
  rc=$?
  echo "$arm: $(grep -E '^\{' "$WORK/gx-waves-$arm.log") exit $rc"
  [ "$rc" = 0 ] || { tail -5 "$WORK/gx-waves-$arm.log"; exit 1; }
done

echo "== bits e against o along the prefill split"
timeout 900 "$VE/bin/python" -u probe_flag3.py "$ARM" 64 2>&1 |
  grep -vE '^\[notice\]|^\[transformers\]' > "$WORK/gx-flag3.log"
rc=${PIPESTATUS[0]}
cat "$WORK/gx-flag3.log"
echo "flag3 exit $rc"
[ "$rc" = 0 ] || exit 1

decode 1 p e e p p e e p
reopen
