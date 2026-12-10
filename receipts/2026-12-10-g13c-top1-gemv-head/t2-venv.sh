#!/usr/bin/env bash
# Venvs for the G13C GEMV-route A/B from wheels built on another Omarchy host (rb-build.sh): cra/venv-t2xm (main
# MAIN_SHA) and cra/venv-t2xh (the change HEAD_SHA), each with mlx-lm 0.32.0 patched by the series in cra/base
# (checked out at HEAD_SHA; the change leaves patches/ untouched). A class=build row: no GPU work, no tree builds.
set -euo pipefail
: "${WORK:?set WORK to the work directory}"
MAIN_SHA=${1:?usage: t2-venv.sh MAIN_SHA HEAD_SHA}
HEAD_SHA=${2:?usage: t2-venv.sh MAIN_SHA HEAD_SHA}
B=$WORK/cra
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
[ "$(git -C "$B/base" rev-parse HEAD)" = "$HEAD_SHA" ] || { echo "refuse: cra/base is not $HEAD_SHA"; exit 1; }
git -C "$B/base" diff --quiet "$MAIN_SHA" "$HEAD_SHA" -- patches scripts/apply-mlx-lm-patches.sh 2>/dev/null ||
  git -C "$B/base" fetch -q --depth 1 https://github.com/joshuaswarren/omarchy-mlx.git "$MAIN_SHA"
git -C "$B/base" diff --quiet "$MAIN_SHA" "$HEAD_SHA" -- patches scripts/apply-mlx-lm-patches.sh ||
  { echo "refuse: the mlx-lm patch series differs between the sides"; exit 1; }
echo running > "$B/t2x-venv.done"
for side in m h; do
  if [ "$side" = m ]; then sha=$MAIN_SHA; venv=$B/venv-t2xm; else sha=$HEAD_SHA; venv=$B/venv-t2xh; fi
  [ ! -e "$venv" ] || { echo "refuse: $venv exists"; exit 1; }
  w=$(ls "$WORK"/rbw/mlx_omarchy-*+"${sha:0:7}"-cp314-cp314-linux_aarch64.whl)
  s=$(ls "$WORK"/rbw/mlx-*+"${sha:0:7}"-py3-none-any.whl)
  sha256sum "$w" "$s"
  python3 -m venv --system-site-packages "$venv"
  printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
    > "$venv/lib/python3.14/site-packages/omarchy-system-deps.pth"
  "$venv/bin/python" -m pip install -q --no-deps "$w" "$s" "$LMWHL" 2>&1 | grep -v '^\[notice\]' || true
  (cd "$B/base" && bash scripts/apply-mlx-lm-patches.sh "$venv") > "$B/t2x-$side-apply.log" 2>&1
  tail -2 "$B/t2x-$side-apply.log"
  if grep -q "does not apply" "$B/t2x-$side-apply.log"; then
    echo "refuse: patch series did not apply"
    exit 1
  fi
done
echo "$HEAD_SHA" > "$B/t2x-venv.done"
echo "== venvs done"
