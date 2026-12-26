#!/usr/bin/env bash
set -euo pipefail
BASE=b8468cfe96043e0480e8e19248ddf52bfab8102f
ROWS=8dab3907d118607d138cfd7414f70dce914b47a5
URL=https://github.com/joshuaswarren/omarchy-mlx.git
P=${PK03_PY:-$HOME/.local/share/mlx-omarchy/venv/bin/python}
root=$(mktemp -d /var/tmp/picked-pk03-run.XXXXXX)
trap 'rm -rf "$root"' EXIT
cd "$root"
uname -a
printf 'ICD=%s\n' "${VK_ICD_FILENAMES:-default}"
vulkaninfo --summary
export PK03_GPU=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 USE_TORCH=0
whl=mlx_lm-0.32.0-py3-none-any.whl
curl --fail --silent --show-error --location --max-time 60 -o "$whl" https://files.pythonhosted.org/packages/88/ed/99cd7d36a1671851b41df06b59b73825bb95b8ab8b388ac871ddf9ae1523/mlx_lm-0.32.0-py3-none-any.whl
printf '9a0f3843135fd88d36ad791f0d82210cdc4130c5c1cb5416f5f0c4b56a135778  %s\n' "$whl" | sha256sum --check -
git init -q base
git -C base fetch -q --depth 2 "$URL" "$BASE" "$ROWS"
git -C base checkout -q --detach "$BASE"
test "$(git -C base rev-parse HEAD)" = "$BASE"
test "$(git -C base rev-parse "$ROWS^1")" = "$BASE"
site=lib/python3.12/site-packages
"$P" -m zipfile -e "$whl" "A/$site"
bash base/scripts/apply-mlx-lm-patches.sh "$root/A" >apply.log 2>&1 || { tail -40 apply.log; exit 1; }
cp -a A B
git -C base show "$ROWS:patches/mlx-lm-0.32/mlx-lm-batch-logprob-rows.patch" | patch -s -d "B/$site" -p1 --fuzz=0
sha256sum {A,B}/"$site"/mlx_lm/generate.py
! cmp -s {A,B}/"$site"/mlx_lm/generate.py
(cd base; "$P" scripts/mlx_provenance.py | tee "$root/provenance.json")
grep -Fq '"verified": "match"' provenance.json
echo "BASE=$BASE CANDIDATE=$ROWS"
nice -n 15 "$P" "$PK03_DRIVER" "A/$site" "B/$site"
vulkaninfo --summary
