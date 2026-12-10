#!/usr/bin/env bash
# Main MAIN_SHA's run of bb_models.py on the 13-inch M1 (G13G), to compare the encoder grid guard's tokens: RB/venv-egm
# from the release wheels in RB/rb-eg1/wheels, its provenance, the same three cached models (an 8192-token prefill and
# 16 greedy tokens each), and a device reopen. Exit 1 when a step fails. System Vulkan ICD.
set -uo pipefail
RB=${RB:?set RB to the work directory}
MAIN_SHA=3af3f7ffb3c0ec82f9b4f88156fb7f650491c837
TREE=$RB/bb-main/bbtree
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$RB" || exit 1
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
v=$RB/venv-egm2
[ -e "$v" ] && { echo "refuse: $v exists"; exit 1; }
python3 -m venv --system-site-packages "$v" || exit 1
printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
  > "$v/lib/python3.14/site-packages/omarchy-system-deps.pth"
"$v/bin/python" -m pip install -q --no-deps \
  rb-eg1/wheels/mlx_omarchy-*+"${MAIN_SHA:0:7}"-cp314-cp314-linux_aarch64.whl \
  rb-eg1/wheels/mlx-*+"${MAIN_SHA:0:7}"-py3-none-any.whl 2>&1 | grep -v '^\[notice\]'
[ "${PIPESTATUS[0]}" = 0 ] || { echo "venv-egm2 failed"; exit 1; }
sha256sum bb_models.py rb-eg1/wheels/*+"${MAIN_SHA:0:7}"-*.whl
w=$(ls rb-eg1/wheels/mlx_omarchy-*+"${MAIN_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
out=$("$v/bin/python" "$TREE/scripts/mlx_provenance.py" --expect-wheel "$w")
echo "venv-egm2: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+${MAIN_SHA:0:7}"; then
  echo "provenance failed"
  exit 1
fi
fail=0
timeout 1200 "$v/bin/python" -u bb_models.py mlx-community/Qwen3-4B-Instruct-2507-4bit \
  mlx-community/Llama-3.2-3B-Instruct-4bit mlx-community/Qwen3.5-4B-MLX-4bit > bbm-out.log 2>&1 || fail=1
grep -E '^(PASS|FAIL)' bbm-out.log
timeout 120 "$v/bin/python" -c \
  'import mlx.core as mx; a = mx.ones((4,)); mx.eval(a + 1); print("reopen ok", mx.default_device())' || fail=1
echo "== done main models fail=$fail"
exit "$fail"
