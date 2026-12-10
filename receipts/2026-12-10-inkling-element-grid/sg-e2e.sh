#!/usr/bin/env bash
# Inkling-2-Mini on the 16-inch M1 Max after a long single-chunk prefill: main MAIN_SHA (cra/venv-fm) against the
# Inkling element-grid fix FIX_SHA (cra/venv-sg, made here from the release wheels built on the 13-inch M1, with
# mlx-lm 0.32.0 and the series in cra/fmb). sg_e2e.py prefills a 2048-token prompt in one chunk (the MoE SwiGLU
# needs 73728 workgroups) and an 8192-token prompt in one chunk (the gated mul and the MoE combine pass 65535 too),
# then decodes 8 greedy tokens. Main must refuse the 2048-token prefill; the fix must decode both.
# Exit 1 when a step fails. System Vulkan ICD. The guard row holds the Apple GPU lock.
set -uo pipefail
: "${WORK:=$HOME/scratch/work}"
B=$WORK/cra
MAIN_SHA=c27a9f9104d4471d2625f9bfebb22738a58b0c0c
FIX_SHA=9f8ea98acb56a553acd3c1204a6fd3d7d01dfdd8
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
grep -q "^$MAIN_SHA$" "$B/wc-venv-fm.done" || { echo "refuse: wc-venv-fm.done does not hold $MAIN_SHA"; exit 1; }
cd "$WORK" || exit 1
sha256sum sg_e2e.py provenance_gate.py mlx_provenance.py rbw/*+"${FIX_SHA:0:7}"-*.whl
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
vulkaninfo --summary 2>/dev/null | grep -E '^\s*(deviceName|driverName|driverInfo)\s*='
if [ ! -e "$B/venv-sg" ]; then
  git -C "$B/fmb" fetch -q --depth 2 "$REPO" "$FIX_SHA" || exit 1
  git -C "$B/fmb" diff --quiet "$MAIN_SHA" "$FIX_SHA" -- patches scripts/apply-mlx-lm-patches.sh ||
    { echo "refuse: the mlx-lm patch series differs between main and the fix"; exit 1; }
  w=$(ls rbw/mlx_omarchy-*+"${FIX_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
  s=$(ls rbw/mlx-*+"${FIX_SHA:0:7}"-py3-none-any.whl)
  python3 -m venv --system-site-packages "$B/venv-sg" || exit 1
  printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
    > "$B/venv-sg/lib/python3.14/site-packages/omarchy-system-deps.pth"
  "$B/venv-sg/bin/python" -m pip install -q --no-deps "$w" "$s" "$LMWHL" 2>&1 | grep -v '^\[notice\]'
  (cd "$B/fmb" && bash scripts/apply-mlx-lm-patches.sh "$B/venv-sg") > "$B/sg-apply.log" 2>&1
  tail -2 "$B/sg-apply.log"
  if grep -q "does not apply" "$B/sg-apply.log"; then
    echo "refuse: patch series did not apply"
    exit 1
  fi
fi
for side in fm sg; do
  if [ "$side" = fm ]; then tag=${MAIN_SHA:0:7}; else tag=${FIX_SHA:0:7}; fi
  w=$(ls rbw/mlx_omarchy-*+"$tag"-cp314-cp314-linux_aarch64.whl)
  out=$("$B/venv-$side/bin/python" mlx_provenance.py --expect-wheel "$w")
  echo "venv-$side: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+$tag"; then
    echo "provenance failed"
    exit 1
  fi
done
for side in fm sg; do
  for n in 2048 8192; do
    log=$WORK/sg-e2e-$side-$n.log
    echo "== venv-$side prompt $n load $(cut -d' ' -f1-3 /proc/loadavg)"
    timeout 900 "$B/venv-$side/bin/python" -u sg_e2e.py "$n" "$n" 2>&1 | grep -vE '^\[transformers\]' > "$log"
    echo "probe exit ${PIPESTATUS[0]}" >> "$log"
    grep -E '^provenance:|^JSON:|^probe exit' "$log" | cut -c1-400
  done
done
grep -q '"error": "ValueError: .*workgroups for a kernel that maps each workgroup to fixed work' \
  "$WORK/sg-e2e-fm-2048.log" || { echo "main did not refuse the 2048-token prefill"; exit 1; }
for n in 2048 8192; do
  grep -q '"error": null' "$WORK/sg-e2e-sg-$n.log" || { echo "the fix failed the $n-token prefill"; exit 1; }
done
echo "== done"
