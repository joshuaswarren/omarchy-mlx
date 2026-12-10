#!/usr/bin/env bash
# One venv cra/NAME from the rbw/ wheels of SHA (built on another Omarchy host), with mlx-lm 0.32.0 patched by the
# series in cra/base; refuses when SHA's series differs from cra/base's. A class=build row: pip install, no compile,
# no GPU work.
set -euo pipefail
: "${WORK:?set WORK to the work directory}"
SHA=${1:?usage: venv1.sh SHA NAME}
NAME=${2:?usage: venv1.sh SHA NAME}
B=$WORK/cra
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
venv=$B/$NAME
[ ! -e "$venv" ] || { echo "refuse: $venv exists"; exit 1; }
base=$(git -C "$B/base" rev-parse HEAD)
git -C "$B/base" cat-file -e "$SHA^{commit}" 2>/dev/null ||
  git -C "$B/base" fetch -q --depth 1 https://github.com/joshuaswarren/omarchy-mlx.git "$SHA"
git -C "$B/base" diff --quiet "$SHA" "$base" -- patches scripts/apply-mlx-lm-patches.sh ||
  { echo "refuse: the mlx-lm patch series of $SHA differs from cra/base ($base)"; exit 1; }
echo running > "$B/$NAME.done"
w=$(ls "$WORK"/rbw/mlx_omarchy-*+"${SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
s=$(ls "$WORK"/rbw/mlx-*+"${SHA:0:7}"-py3-none-any.whl)
sha256sum "$w" "$s"
python3 -m venv --system-site-packages "$venv"
printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
  > "$venv/lib/python3.14/site-packages/omarchy-system-deps.pth"
"$venv/bin/python" -m pip install -q --no-deps "$w" "$s" "$LMWHL" 2>&1 | grep -v '^\[notice\]' || true
(cd "$B/base" && bash scripts/apply-mlx-lm-patches.sh "$venv") > "$B/$NAME-apply.log" 2>&1
tail -2 "$B/$NAME-apply.log"
if grep -q "does not apply" "$B/$NAME-apply.log"; then
  echo "refuse: patch series did not apply"
  exit 1
fi
echo "$SHA" > "$B/$NAME.done"
echo "== venv done"
