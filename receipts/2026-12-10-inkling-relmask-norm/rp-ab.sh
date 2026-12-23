#!/usr/bin/env bash
# Inkling-2-Mini decode on the 16-inch M1 Max for the rel-logits mask exactness fix. Release wheels built on the
# 13-inch M1: main MAIN_SHA (cra/venv-rpm, m, no inkling_rel_logits_mask_norm, so the mask follows the head norm),
# #2108 RN_SHA (cra/venv-rpn, n, mask on raw r, per-key recompute) and the fix FIX_SHA (cra/venv-rpf, f, each rel
# element rounded once per row). All carry mlx-lm 0.32.0 with the fix tree's patch series (cra/rpb). Identity and
# provenance; waves per decode token per build (wave_count.py); probe_sbits.py dumps per build, where f must equal
# m bit for bit (n vs m is logged); rn_diag.py with f (both masks of every sliding-attention call over 24 decode
# steps; FIRST must be null); decode_steady.py, one process per build in the order m,n,f,f,n,m (3 prompts, 8 warm
# tokens, 3 rounds of 64 tokens; before each process the run waits up to 240 s for the SoC die to cool to 80 C);
# check_digests.py --across; a Vulkan device reopen. Exit 1 when a step fails. System Vulkan ICD. The guard row
# holds the Apple GPU lock.
set -uo pipefail
: "${WORK:=$HOME/scratch/work}"
B=$WORK/cra
MAIN_SHA=cf9e151f358f99b3447aecc2aa9028538c4dd006
RN_SHA=041e06fb5f149193bbad118ff9945e18de35434a
FIX_SHA=8eba6d5b1896dbf11d55d31a863916a5c9609bde
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py mlx_provenance.py probe_sbits.py wave_count.py rn_diag.py \
  rbw/*+"${MAIN_SHA:0:7}"-*.whl rbw/*+"${RN_SHA:0:7}"-*.whl rbw/*+"${FIX_SHA:0:7}"-*.whl || exit 1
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

tree=$B/rpb
[ -d "$tree/.git" ] || git init -q "$tree"
git -C "$tree" fetch -q --depth 1 "$REPO" "$FIX_SHA" || exit 1
git -C "$tree" checkout -q --detach "$FIX_SHA" || exit 1
# sha ARM: the build of arm m, n or f
sha() { case "$1" in m) echo "$MAIN_SHA" ;; n) echo "$RN_SHA" ;; *) echo "$FIX_SHA" ;; esac; }
venv() { echo "$B/venv-rp$1"; }
for arm in m n f; do
  short=$(sha "$arm" | cut -c1-7)
  if [ "$arm" = m ]; then want=False; else want=True; fi
  v=$(venv "$arm")
  w=$(ls rbw/mlx_omarchy-*+"$short"-cp314-cp314-linux_aarch64.whl)
  s=$(ls rbw/mlx-*+"$short"-py3-none-any.whl)
  if [ ! -e "$v" ]; then
    python3 -m venv --system-site-packages "$v" || exit 1
    printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
      > "$v/lib/python3.14/site-packages/omarchy-system-deps.pth"
    "$v/bin/python" -m pip install -q --no-deps "$w" "$s" "$LMWHL" 2>&1 | grep -v '^\[notice\]'
    (cd "$tree" && bash scripts/apply-mlx-lm-patches.sh "$v") > "$B/rp-$arm-apply.log" 2>&1
    tail -1 "$B/rp-$arm-apply.log"
    if grep -q "does not apply" "$B/rp-$arm-apply.log"; then
      echo "refuse: patch series did not apply"
      exit 1
    fi
  fi
  out=$("$v/bin/python" mlx_provenance.py --expect-wheel "$w")
  echo "$(basename "$v"): $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+$short"; then
    echo "provenance failed"
    exit 1
  fi
  has=$("$v/bin/python" -c 'import mlx.core as mx; print(hasattr(mx.fast, "inkling_rel_logits_mask_norm"))')
  echo "$(basename "$v"): inkling_rel_logits_mask_norm $has"
  [ "$has" = "$want" ] || { echo "refuse: $(basename "$v") should report $want"; exit 1; }
done

kid() {
  python3 - "$tree/overlay/mlx/backend/omarchy/compute.h" "$1" <<'PY'
import re, sys
body = re.search(r"enum class ComputeKernel : uint16_t \{(.*?)\n\};", open(sys.argv[1]).read(), re.S).group(1)
print(re.findall(r"^\s*([A-Za-z][A-Za-z0-9]*)\s*(?:=[^,]+)?,", body, re.M).index(sys.argv[2]))
PY
}
k2d=$(kid InklingRelLogitsMask2DBF16)
knorm=$(kid InklingRelLogitsMask2DNormBF16)
echo "== waves (kernel ids: InklingRelLogitsMask2DBF16 $k2d, InklingRelLogitsMask2DNormBF16 $knorm)"
for arm in m n f; do
  timeout 900 "$(venv "$arm")/bin/python" -u wave_count.py --tokens 16 --kernel "$k2d" --kernel "$knorm" \
    > "$WORK/rp-waves-$arm.log" 2>&1
  rc=$?
  echo "$arm: $(grep -E '^\{' "$WORK/rp-waves-$arm.log") exit $rc"
  [ "$rc" = 0 ] || { tail -5 "$WORK/rp-waves-$arm.log"; exit 1; }
done

echo "== bits"
for arm in m n f; do
  timeout 900 "$(venv "$arm")/bin/python" -u probe_sbits.py dump "$WORK/rp-bits-$arm.json" 2>&1 |
    grep -vE '^\[notice\]|^\[transformers\]' | tail -1
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "dump $arm failed"; exit 1; }
done
python3 probe_sbits.py compare "$WORK/rp-bits-m.json" "$WORK/rp-bits-n.json" > "$WORK/rp-bits-mn.log"
echo "compare m vs n exit $? (logged, not gated)"
cat "$WORK/rp-bits-mn.log"
python3 probe_sbits.py compare "$WORK/rp-bits-m.json" "$WORK/rp-bits-f.json" > "$WORK/rp-bits-mf.log"
rc=$?
cat "$WORK/rp-bits-mf.log"
echo "compare m vs f exit $rc"
[ "$rc" = 0 ] || exit 1

echo "== diag (fix)"
timeout 900 "$(venv f)/bin/python" -u rn_diag.py "$WORK/rp-diag.npz" 2>&1 |
  grep -vE '^\[notice\]|^\[transformers\]' > "$WORK/rp-diag.log"
rc=${PIPESTATUS[0]}
tail -3 "$WORK/rp-diag.log"
echo "diag exit $rc"
[ "$rc" = 0 ] || exit 1
grep -qx 'FIRST null' "$WORK/rp-diag.log" || { echo "a sliding-attention mask call differs"; exit 1; }

n=0
for arm in m n f f n m; do
  n=$((n + 1))
  log=$WORK/rp-i-$n-$arm.log
  echo "== decode $n $(basename "$(venv "$arm")") load $(cut -d' ' -f1-3 /proc/loadavg); cool: $(cool); before: $(temps)"
  timeout 600 "$(venv "$arm")/bin/python" -u decode_steady.py --rounds 3 --tokens 64 --warm 8 \
    --provenance "$WORK/mlx_provenance.py" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]' > "$log"
  rc=${PIPESTATUS[0]}
  echo "decode exit $rc" >> "$log"
  echo "after: $(temps)"
  grep -E '^provenance:|^(chat|code|eng) \| A ' "$log"
  echo "decode exit $rc"
  [ "$rc" = 0 ] || exit 1
done
python3 check_digests.py --across "$WORK"/rp-i-*-?.log || exit 1
echo "== reopen"
vulkaninfo --summary > "$B/rp-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/rp-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
