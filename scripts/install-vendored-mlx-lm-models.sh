#!/usr/bin/env bash
# Install the vendored mlx-lm model packages (qwen4_exp, mistral_large5) into
# a venv's mlx_lm/models/, for model types the pinned mlx-lm lines predate.
#
#   scripts/install-vendored-mlx-lm-models.sh /path/to/venv
#
# Exit 0 also when nothing was installed: a base mlx_lm that already ships
# a module stays stock (upstream wins on upgrade), and a tree checked out
# without scripts/vendor/mlx_lm_qwen4_exp/models skips cleanly. Exits
# non-zero only when the venv has no mlx_lm at all.
set -euo pipefail

VENV="${1:?usage: install-vendored-mlx-lm-models.sh /path/to/venv}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDORED_MODELS="$ROOT/scripts/vendor/mlx_lm_qwen4_exp/models $ROOT/scripts/vendor/mlx_lm_mistral_large5/models"

SITE="$(dirname "$(ls -d "$VENV"/lib/python3.*/site-packages/mlx_lm 2>/dev/null | head -n 1 || true)")"
if [[ ! -d "$SITE/mlx_lm" ]]; then
  echo "error: mlx_lm not found under $VENV" >&2
  exit 3
fi

if ! ls -d $VENDORED_MODELS >/dev/null 2>&1; then
  echo "vendored models: none of $VENDORED_MODELS present; skipped"
  exit 0
fi

for vendored_root in $VENDORED_MODELS; do
  for vendored_pkg in "$vendored_root"/*/; do
    vendored_name="$(basename "$vendored_pkg")"
    if [[ -e "$SITE/mlx_lm/models/$vendored_name" ]]; then
      echo "vendored-model $vendored_name: base mlx_lm ships it; left stock"
    else
      cp -R "$vendored_pkg" "$SITE/mlx_lm/models/$vendored_name"
      echo "vendored-model $vendored_name: installed"
    fi
  done
done
