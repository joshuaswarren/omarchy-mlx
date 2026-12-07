#!/bin/bash
# wFM: per-kernel dispatch census of Inkling-2-Mini-4bit decode on the 16-inch
# M1 Max, main at 2f08f3866 (w85's staged wheel, includes #1901-#1904):
# the G17C (M5 Max) admissions through MLX_OMARCHY_CAPS_SIM=m5-g17c, then the
# native G13C admissions. Counts only: a simulated run is no timing evidence.
set -u
here=$HOME/scratch/wFM-census
out=$here/out-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
wheel=${CENSUS_WHEEL:-$HOME/scratch/w85-m5/mlx_omarchy-0.32.4.dev202612071409+2f08f3866-cp314-cp314-linux_aarch64.whl}
commit=${CENSUS_COMMIT:-2f08f3866}
# The unpacked tree is keyed by the wheel's digest, so a reused tree is the
# bytes of this wheel and never a stale or foreign one.
wheel_sha=$(sha256sum "$wheel" | cut -d' ' -f1)
site=$here/site-${wheel_sha:0:16}
if [ ! -d "$site/mlx" ]; then
  mkdir -p "$site"
  unzip -q -o "$wheel" 'mlx/*' -d "$site"
fi
model=$HOME/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62
py=$HOME/scratch/wFM-census/venv/bin/python
# The module that loads is the one counted: its version must name the commit.
loaded=$(PYTHONPATH="$site" "$py" -c 'import mlx.core as mx; print(mx.__version__, mx.__file__)')
case "$loaded" in
  *"+$commit"*"$site/"*) ;;
  *) echo "refusing: loaded '$loaded', expected +$commit from $site" | tee "$out/meta.txt"; exit 3 ;;
esac
echo "start $(date -u +%FT%TZ) wheel $(basename "$wheel") sha256 $wheel_sha loaded '$loaded' boot_id $(cat /proc/sys/kernel/random/boot_id)" > "$out/meta.txt"
for arm in g17c-sim g13c; do
  sim=""
  [ "$arm" = g17c-sim ] && sim=m5-g17c
  echo "== $arm $(date -u +%T)" >> "$out/meta.txt"
  env PYTHONPATH="$site" MLX_OMARCHY_CAPS_SIM="$sim" MLX_OMARCHY_TRACE_DISPATCH=1 MLX_DISABLE_COMPILE=1 \
    MLX_OMARCHY_NO_MLXLM_WARNING=1 HK_SYSMEM=28000000000 \
    timeout 900 "$py" "$here/census.py" "$model" 4 2> "$out/$arm.stderr" | tee "$out/$arm.txt" > /dev/null
  echo "rc=${PIPESTATUS[0]} $(date -u +%T)" >> "$out/meta.txt"
  # The trace temp file is large; keep only the census.
  grep -o "trace=[^ ]*" "$out/$arm.txt" | cut -d= -f2 | xargs -r rm -f
  tail -c 4000 "$out/$arm.stderr" > "$out/$arm.stderr.tail" && rm -f "$out/$arm.stderr"
done
echo "end $(date -u +%FT%TZ)" >> "$out/meta.txt"
