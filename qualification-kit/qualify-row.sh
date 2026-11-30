#!/usr/bin/env bash
# One-command packaged-wheel qualification on a Linux Apple-Silicon host: fetch the sealed
# qualification kit for the pinned release, verify its SHA-256 against the release's own
# SHA256SUMS, run it, and print the Card row line to paste into the hardware card.
#
#   bash qualify-row.sh                          # fresh random machine-id, receipt in cwd
#   bash qualify-row.sh --machine-id HEX         # reuse the ID this box's macOS row used
#   bash qualify-row.sh --icd /path/icd.json     # Vulkan ICD the packaged layout does not carry
#   bash qualify-row.sh --benchmark-only         # rates and token IDs only
#
# Options after the first are passed to qualification-kit/qualify.py unchanged. The release's
# wheel and vendor archive download once into ~/.cache/omarchy-mlx-qualify-assets and are
# reused by later rows. Nothing runs as root and the system Python is untouched.
set -euo pipefail

TAG=qualification-r7
KIT_TAG=r7
REPO=joshuaswarren/omarchy-mlx
KIT_TAR="omarchy-mlx-qualification-kit-$KIT_TAG.tar"
BASE="https://github.com/$REPO/releases/download/$TAG"
ASSET_CACHE="${QUALIFY_ASSET_DIR:-$HOME/.cache/omarchy-mlx-qualify-assets}"

die() { printf 'qualify-row: %s\n' "$*" >&2; exit 2; }

usage() {
  sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

machine_id=
passthrough=()
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage ;;
    --machine-id) machine_id=${2:?--machine-id needs a value}; shift 2 ;;
    --machine-id=*) machine_id=${1#*=}; shift ;;
    *) passthrough+=("$1"); shift ;;
  esac
done

[ "$(uname -s)" = Linux ] || die "this script runs the Linux packaged-wheel arm; on macOS run qualify.py directly (kit README)"
command -v python3.14 >/dev/null || die "python3.14 is required on Linux (Omarchy ships it; the packaged wheel is cp314)"
for tool in curl sha256sum tar find openssl; do
  command -v "$tool" >/dev/null || die "$tool is required"
done
if [ -n "$machine_id" ] && ! printf '%s' "$machine_id" | grep -Eq '^[0-9a-f]{16,32}$'; then
  die "--machine-id must be 16-32 lowercase hex characters (openssl rand -hex 8)"
fi

work=$(mktemp -d -t omarchy-qualify-row-XXXXXXXX)
trap 'rm -rf "$work"' EXIT

printf 'Fetching the sealed %s kit.\n' "$TAG"
curl -fLsS --max-time 300 -o "$work/$KIT_TAR" "$BASE/$KIT_TAR" || die "kit download failed: $BASE/$KIT_TAR"
curl -fLsS --max-time 60 -o "$work/SHA256SUMS" "$BASE/SHA256SUMS" || die "SHA256SUMS download failed"
grep " $KIT_TAR\$" "$work/SHA256SUMS" > "$work/kit.sum" || die "SHA256SUMS names no $KIT_TAR line"
(cd "$work" && sha256sum -c kit.sum) || die "kit tar fails the release's own SHA256SUMS"
tar -xf "$work/$KIT_TAR" -C "$work" || die "kit tar did not extract"
qualify=$(find "$work" -type f -name qualify.py | head -1)
[ -n "$qualify" ] || die "the archive holds no qualify.py"

if [ -z "$machine_id" ]; then
  machine_id=$(openssl rand -hex 8 2>/dev/null || od -An -N8 -tx1 /dev/urandom | tr -d ' \n')
  printf 'machine-id: %s  (use the same ID for the macOS row on this box; record it, it is generated nowhere else)\n' "$machine_id"
fi

receipt="$PWD/qualification-linux-$machine_id.json"
i=2
while [ -e "$receipt" ]; do
  receipt="$PWD/qualification-linux-$machine_id-$i.json"
  i=$((i + 1))
done
mkdir -p "$ASSET_CACHE"

WHEEL='mlx_omarchy-0.32.4.dev202611221646+60ed498-cp314-cp314-linux_aarch64.whl'
VENDOR='omarchy-mlx-vendor-wheels-v0.7.47-cp314-aarch64.tar'
fetch_asset() {
  [ -f "$ASSET_CACHE/$1" ] && return 0
  curl -fLsS --max-time 600 -o "$ASSET_CACHE/$1.part" "https://github.com/$REPO/releases/download/$2/${1//+/%2B}" || die "asset download failed: $1"
  mv "$ASSET_CACHE/$1.part" "$ASSET_CACHE/$1"
}
fetch_asset "$WHEEL" "$TAG"
fetch_asset "$VENDOR" "v0.7.47"

printf 'Running qualification-kit/qualify.py (wheel + vendor assets cache to %s).\n' "$ASSET_CACHE"
set +e
python3.14 "$qualify" \
  --machine-id "$machine_id" \
  --out "$receipt" \
  --asset-dir "$ASSET_CACHE" \
  ${passthrough[@]+"${passthrough[@]}"}
rc=$?
set -e

printf 'Receipt: %s\n' "$receipt"
if [ -f "$receipt" ]; then
  printf 'Card row: '
  python3.14 "$qualify" --row "$receipt"
fi
exit $rc
