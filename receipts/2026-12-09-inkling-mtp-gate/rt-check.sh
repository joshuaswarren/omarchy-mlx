#!/usr/bin/env bash
# wFK: NVFP4 MTP runtime check (tests/test_mlx_lm_mtp_stream_and_patch_drift.py --require-runtime) on the 16-inch
# M1 Max, diagnostics wheel of main ea2f98a. "main": main's test file and MTP patch with venv-diag's mlx_lm.
# "branch": the branch's test file and MTP patch, with venv-diag's mlx_lm whose generate.py carries the branch's
# guarded _greedy_head lines (PYTHONPATH overlay), then the same without the guard. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
B=$HOME/scratch/wfk-p2/mtpx
V=$B/venv-diag
O=$B/rt-mlxlm
SITE=$(ls -d "$V"/lib/python3*/site-packages)
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$HOME/scratch/wfk-p2" || exit 1
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
mkdir -p "$O"
rsync -a --delete --bwlimit=40000 "$SITE/mlx_lm/" "$O/mlx_lm/" || exit 1
"$V/bin/python" - "$O/mlx_lm/generate.py" <<'PY' || exit 1
import sys

path = sys.argv[1]
text = open(path).read()
for old, new in (
    ('emb = getattr(text.model, "embed_tokens", None)',
     'emb = getattr(getattr(text, "model", None), "embed_tokens", None)'),
    ('tied = bool(getattr(text.args, "tie_word_embeddings", False))',
     'tied = bool(getattr(getattr(text, "args", None), "tie_word_embeddings", False))'),
):
    assert text.count(old) == 1, old
    text = text.replace(old, new)
open(path, "w").write(text)
print("guarded", path)
PY
for side in main branch; do
  R=$B/rt-$side
  mkdir -p "$R/tests" "$R/scripts" "$R/patches"
  cp "rt-$side/test_mlx_lm_mtp_stream_and_patch_drift.py" "$R/tests/"
  cp mlx_provenance.py "$R/scripts/"
  cp "rt-$side/mlx-lm-inkling2-mtp.patch" "$R/patches/"
  sha256sum "$R/tests/test_mlx_lm_mtp_stream_and_patch_drift.py" "$R/patches/mlx-lm-inkling2-mtp.patch"
done
run() {
  echo "== $1"
  shift
  timeout 300 "$@" 2>&1 | grep -vE "^\[transformers\]"
  echo "== exit ${PIPESTATUS[0]}"
}
run "main test + main patch, venv mlx_lm" \
  "$V/bin/python" "$B/rt-main/tests/test_mlx_lm_mtp_stream_and_patch_drift.py" --require-runtime
run "branch test + branch patch, guarded generate.py" \
  env PYTHONPATH="$O" "$V/bin/python" "$B/rt-branch/tests/test_mlx_lm_mtp_stream_and_patch_drift.py" --require-runtime
run "branch test + branch patch, venv mlx_lm (unguarded generate.py)" \
  "$V/bin/python" "$B/rt-branch/tests/test_mlx_lm_mtp_stream_and_patch_drift.py" --require-runtime
echo "== done"
