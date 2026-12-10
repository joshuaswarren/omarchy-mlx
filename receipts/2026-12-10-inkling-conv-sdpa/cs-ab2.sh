#!/usr/bin/env bash
# Inkling-2-Mini decode on the 16-inch M1 Max with #2114 at CS_SHA (the shared sum-of-squares order and unconditional
# cache and rel loads) against main MAIN_SHA. Release wheels built on the 13-inch M1, mlx-lm 0.32.0 with each tree's
# patch series. Arms: d (CS_SHA default, the fused decode attention), e (CS_SHA with MLX_OMARCHY_INKLING_CONV_SDPA=0,
# norm -> mask -> SDPA) and m (main). Identity and provenance; waves, nodes and dispatches per decode token for d and
# e (wave_count.py); logits of d and e in one process along mlx-lm's prefill split, 3 prompts, 64 decode steps
# (probe_flag3.py), which must be bit-equal; SDPA op bits and chat logits of e and d against m (probe_sbits.py), which
# must be bit-equal; the replay of the captured call that differed at 8b17dcf (cs_repro.py); then decode_steady.py,
# one process per arm in the order d,e,m,m,e,d (3 prompts, 8 warm tokens, 3 rounds of 64 tokens; before each process
# the run waits up to 240 s for the SoC die to cool to 80 C); check_digests.py across all six; a Vulkan device
# reopen. Exit 1 when a step fails. System Vulkan ICD. The guard row holds the Apple GPU lock.
set -uo pipefail
: "${WORK:=$HOME/scratch/work}"
B=$WORK/cra
CS_SHA=4c66f6a115475f7b729da4af612158ec199842b5
MAIN_SHA=66561d4d22769075616e8bb3fa4d3abd17c00018
ARM=MLX_OMARCHY_INKLING_CONV_SDPA=0
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py mlx_provenance.py probe_flag3.py probe_sbits.py wave_count.py \
  cs_repro.py cs-call.npz rbw/*+"${CS_SHA:0:7}"-*.whl rbw/*+"${MAIN_SHA:0:7}"-*.whl || exit 1
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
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

# venv_for ARM: the venv that runs the arm
venv_for() {
  if [ "$1" = m ]; then echo "$B/venv-c3m"; else echo "$B/venv-c3"; fi
}

# env_for ARM: the arm's environment assignments, one per line
env_for() {
  if [ "$1" = e ]; then echo "$ARM"; fi
}

for pair in "c3 $CS_SHA True" "c3m $MAIN_SHA False"; do
  read -r name sha want <<< "$pair"
  tree=$B/tree-$name
  [ -d "$tree/.git" ] || git init -q "$tree"
  git -C "$tree" fetch -q --depth 1 "$REPO" "$sha" || exit 1
  git -C "$tree" checkout -q --detach "$sha" || exit 1
  v=$B/venv-$name
  w=$(ls rbw/mlx_omarchy-*+"${sha:0:7}"-cp314-cp314-linux_aarch64.whl)
  s=$(ls rbw/mlx-*+"${sha:0:7}"-py3-none-any.whl)
  if [ ! -e "$v" ]; then
    python3 -m venv --system-site-packages "$v" || exit 1
    printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
      > "$v/lib/python3.14/site-packages/omarchy-system-deps.pth"
    "$v/bin/python" -m pip install -q --no-deps "$w" "$s" "$LMWHL" 2>&1 | grep -v '^\[notice\]'
    (cd "$tree" && bash scripts/apply-mlx-lm-patches.sh "$v") > "$B/$name-apply.log" 2>&1
    tail -1 "$B/$name-apply.log"
    if grep -q "does not apply" "$B/$name-apply.log"; then
      echo "refuse: patch series did not apply"
      exit 1
    fi
  fi
  out=$("$v/bin/python" mlx_provenance.py --expect-wheel "$w")
  echo "venv-$name: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+${sha:0:7}"; then
    echo "provenance failed"
    exit 1
  fi
  has=$("$v/bin/python" -c 'import mlx.core as mx; print(hasattr(mx.fast, "inkling_conv_sdpa_decode"))')
  echo "venv-$name: inkling_conv_sdpa_decode $has"
  [ "$has" = "$want" ] || { echo "refuse: venv-$name should report $want"; exit 1; }
done

kid() {
  python3 - "$B/tree-c3/overlay/mlx/backend/omarchy/compute.h" "$1" <<'PY'
import re, sys
body = re.search(r"enum class ComputeKernel : uint16_t \{(.*?)\n\};", open(sys.argv[1]).read(), re.S).group(1)
print(re.findall(r"^\s*([A-Za-z][A-Za-z0-9]*)\s*(?:=[^,]+)?,", body, re.M).index(sys.argv[2]))
PY
}
kself=$(kid SdpaDecodeSingleMsSelfNormBF16Hd128)
kog=$(kid SdpaDecodeSingleMsOutgateBF16Hd128)
kmask=$(kid InklingRelLogitsMask2DNormBF16)
knorm=$(kid InklingQkvrNormSg32KvConvBF16)
echo "== waves (kernel ids: SdpaDecodeSingleMsSelfNorm $kself, SdpaDecodeSingleMsOutgate $kog," \
  "InklingRelLogitsMask2DNorm $kmask, InklingQkvrNormSg32KvConv $knorm)"
for arm in d e; do
  mapfile -t envs < <(env_for "$arm")
  env "${envs[@]}" timeout 900 "$(venv_for "$arm")/bin/python" -u wave_count.py --tokens 16 --kernel "$kself" \
    --kernel "$kog" --kernel "$kmask" --kernel "$knorm" > "$WORK/c3-waves-$arm.log" 2>&1
  rc=$?
  echo "$arm: $(grep -E '^\{' "$WORK/c3-waves-$arm.log") exit $rc"
  [ "$rc" = 0 ] || { tail -5 "$WORK/c3-waves-$arm.log"; exit 1; }
done

echo "== bits d against e along the prefill split"
timeout 900 "$(venv_for d)/bin/python" -u probe_flag3.py "$ARM" 64 2>&1 |
  grep -vE '^\[notice\]|^\[transformers\]' > "$WORK/c3-flag3.log"
rc=${PIPESTATUS[0]}
cat "$WORK/c3-flag3.log"
echo "flag3 exit $rc"
[ "$rc" = 0 ] || exit 1

echo "== bits against main"
for arm in m e d; do
  mapfile -t envs < <(env_for "$arm")
  env "${envs[@]}" timeout 900 "$(venv_for "$arm")/bin/python" -u probe_sbits.py dump "$WORK/c3-bits-$arm.json" \
    2>&1 | grep -vE '^\[notice\]|^\[transformers\]' | tail -1
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "dump $arm failed"; exit 1; }
done
for arm in e d; do
  python3 probe_sbits.py compare "$WORK/c3-bits-m.json" "$WORK/c3-bits-$arm.json" > "$WORK/c3-bits-m$arm.log"
  rc=$?
  cat "$WORK/c3-bits-m$arm.log"
  echo "compare m vs $arm exit $rc"
  [ "$rc" = 0 ] || exit 1
done

echo "== replay of the captured call"
timeout 300 "$(venv_for d)/bin/python" -u cs_repro.py cs-call.npz 2>&1 | grep -vE '^\[notice\]' > "$WORK/c3-repro.log"
rc=${PIPESTATUS[0]}
cat "$WORK/c3-repro.log"
echo "replay exit $rc"
[ "$rc" = 0 ] || exit 1

n=0
for arm in d e m m e d; do
  n=$((n + 1))
  log=$WORK/c3-i-$n-$arm.log
  mapfile -t envs < <(env_for "$arm")
  echo "== decode $n arm $arm load $(cut -d' ' -f1-3 /proc/loadavg); cool: $(cool); before: $(temps)"
  env "${envs[@]}" timeout 600 "$(venv_for "$arm")/bin/python" -u decode_steady.py --rounds 3 --tokens 64 --warm 8 \
    --provenance "$WORK/mlx_provenance.py" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]' > "$log"
  rc=${PIPESTATUS[0]}
  echo "decode exit $rc" >> "$log"
  echo "after: $(temps)"
  grep -E '^provenance:|^(chat|code|eng) \| A ' "$log"
  echo "decode exit $rc"
  [ "$rc" = 0 ] || exit 1
done
echo "== arms d, e and m across"
python3 check_digests.py --across "$WORK"/c3-i-*-?.log || exit 1
echo "== reopen"
vulkaninfo --summary > "$B/c3-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/c3-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
