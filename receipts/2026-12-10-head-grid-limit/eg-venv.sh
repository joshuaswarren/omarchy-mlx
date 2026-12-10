#!/usr/bin/env bash
# Venvs for the encoder grid-guard decode A/B from wheels built on the 13-inch M1 (rb-build.sh): cra/venv-egm (main
# MAIN_SHA) and cra/venv-egh (the guard HEAD_SHA), each with mlx-lm 0.32.0 patched by the series in cra/egb (a
# shallow checkout of HEAD_SHA; the guard leaves patches/ untouched). A class=build row: no GPU work, no tree builds.
set -euo pipefail
: "${WORK:=$HOME/scratch/work}"
MAIN_SHA=${1:?usage: eg-venv.sh MAIN_SHA HEAD_SHA}
HEAD_SHA=${2:?usage: eg-venv.sh MAIN_SHA HEAD_SHA}
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
B=$WORK/cra
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
tree=$B/egb
echo running > "$B/eg-venv.done"
[ -d "$tree/.git" ] || git init -q "$tree"
for sha in "$MAIN_SHA" "$HEAD_SHA"; do
  git -C "$tree" fetch -q --depth 1 "$REPO" "$sha"
done
git -C "$tree" checkout -q --detach "$HEAD_SHA"
test "$(git -C "$tree" rev-parse HEAD)" = "$HEAD_SHA"
git -C "$tree" diff --quiet "$MAIN_SHA" "$HEAD_SHA" -- patches scripts/apply-mlx-lm-patches.sh ||
  { echo "refuse: the mlx-lm patch series differs between the sides"; exit 1; }
for side in m h; do
  if [ "$side" = m ]; then sha=$MAIN_SHA; venv=$B/venv-egm; else sha=$HEAD_SHA; venv=$B/venv-egh; fi
  [ ! -e "$venv" ] || { echo "refuse: $venv exists"; exit 1; }
  w=$(ls "$WORK"/rbw/mlx_omarchy-*+"${sha:0:7}"-cp314-cp314-linux_aarch64.whl)
  s=$(ls "$WORK"/rbw/mlx-*+"${sha:0:7}"-py3-none-any.whl)
  sha256sum "$w" "$s"
  python3 -m venv --system-site-packages "$venv"
  printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
    > "$venv/lib/python3.14/site-packages/omarchy-system-deps.pth"
  "$venv/bin/python" -m pip install -q --no-deps "$w" "$s" "$LMWHL" 2>&1 | grep -v '^\[notice\]' || true
  (cd "$tree" && bash scripts/apply-mlx-lm-patches.sh "$venv") > "$B/eg-$side-apply.log" 2>&1
  tail -2 "$B/eg-$side-apply.log"
  if grep -q "does not apply" "$B/eg-$side-apply.log"; then
    echo "refuse: patch series did not apply"
    exit 1
  fi
done
echo "$HEAD_SHA" > "$B/eg-venv.done"
echo "== venvs done"
