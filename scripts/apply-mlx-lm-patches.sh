#!/usr/bin/env bash
# Apply the vendored mlx-lm serve patches to a venv's mlx_lm package.
#
# GDN fast route and raw 9B decode route are ON by default. The backend
# serves Hk < Hv decode itself; MLX_OMARCHY_GDN_RAW_REPEAT=1 expands q/k in
# Python instead. The fast route sends
# gated-delta updates to mx.fast.gated_delta_update; the raw route adds T==1
# decode dispatch to mx.fast.gated_delta_update_raw. Both self-guard on
# hasattr, falling back to the upstream kernel when the entry point is absent.
# Greedy vocab prune: ON by default. Tied 4-bit/g64 lm_head decode steps
# go to mx.fast.greedy_quantized_argmax; the patch itself no-ops on any
# other head and MLX_OMARCHY_NO_GREEDY_PRUNE=1 restores the upstream step.
# GDN q/k scaled norm: ON by default (mx.fast.rms_norm_scaled, decode rows only).
# Conv-ring: OFF by default (decode-only experimental optimization);
# set MLX_OMARCHY_CONV_RING=1 to enable.
#
# Idempotent: an already-applied patch is reported and skipped.
set -euo pipefail
# The series applies with patch(1). A missing binary used to surface as a
# misleading "mlx-lm version mismatch" (patch's exit 127 fails every probe).
if ! command -v patch >/dev/null 2>&1; then
  echo "error: patch is not installed; install it (e.g. pacman -S patch) and rerun." >&2
  exit 6
fi
# Earlier patches can shift an exact hunk. Do not write an intermediate
# version to .orig or overwrite a backup the user already had. On macOS
# patch needs -V none to suppress backups.
if [[ "$(patch --version 2>&1)" == *"GNU patch"* ]]; then
  no_backup=(--no-backup-if-mismatch)
else
  no_backup=(-V none)
fi
VENV="${1:?usage: apply-mlx-lm-patches.sh /path/to/venv}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Layout 1 (installed by install.sh): script and patches/ in $PREFIX.
# Layout 2 (repo checkout): script in scripts/, patches/ one level up.
if [[ -d "$SCRIPT_DIR/patches" ]]; then
  ROOT="$SCRIPT_DIR"
elif [[ -d "$SCRIPT_DIR/../patches" ]]; then
  ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
else
  echo "error: patches/ not found beside $SCRIPT_DIR or in $SCRIPT_DIR/.." >&2
  exit 4
fi
SITE="$(dirname "$(ls -d "$VENV"/lib/python3.*/site-packages/mlx_lm 2>/dev/null | head -n 1 || true)")"
[[ -d "$SITE/mlx_lm" ]] || { echo "mlx_lm not found under $VENV" >&2; exit 3; }
# Completion record: removed now, written only after every step below succeeded (set -e), so a half-applied tree never has one.
RECORD_FILE="$SITE/mlx_lm/.omarchy-serve-patches"
# A provisioned venv may be root-owned while a runner or service agent only
# verifies the series. Removing the record needs write access to the package
# directory; without it, keep the record and rely on the per-patch probes
# below (every patch is skipped only when its reverse still matches).
rm -f "$RECORD_FILE" 2>/dev/null || [[ ! -e "$RECORD_FILE" ]] || {
  echo "note: $RECORD_FILE is not writable by $(id -un); keeping it and verifying per patch" >&2
}
# Two series: patches/ for mlx-lm 0.31.3 (every vendor lock), patches/mlx-lm-0.32/ for the 0.32 API
# line (mlx-lm 94cdcae, the commit oMLX pins). StopSequences is the 0.32 API marker.
SERIES="patches"
if grep -q "^class StopSequences" "$SITE/mlx_lm/generate.py"; then
  SERIES="patches/mlx-lm-0.32"
fi
echo "mlx-lm patch series: $SERIES"
if [[ ! -d "$ROOT/$SERIES" ]]; then
  # install.sh pins mlx-lm 0.31.3 and downloads only that series; a venv later moved to the 0.32 line needs a repo
  # checkout's copy of this script.
  echo "error: $SERIES is not in $ROOT; run scripts/apply-mlx-lm-patches.sh from a repo checkout" >&2
  exit 5
fi
if [[ "${MLX_OMARCHY_CONV_RING:-0}" == 1 && "$SERIES" != "patches" ]]; then
  echo "error: conv-ring has no mlx-lm 0.32 port (experimental, off by default); unset MLX_OMARCHY_CONV_RING" >&2
  exit 6
fi
# Copy a file into the venv only when the destination is missing or differs.
# A provisioned read-only venv (a runner that only verifies the series)
# already carries identical copies and must pass without write access; a
# missing or genuinely different file under an unwritable directory fails
# loudly instead of falling over mid-copy.
copy_as() { # copy_as SRC DST - DST may be renamed
  local src="$1" dst="$2"
  if [[ -e "$dst" ]] && cmp -s "$src" "$dst"; then
    return 0
  fi
  if ! cp "$src" "$dst" 2>/dev/null; then
    if [[ ! -w "$(dirname "$dst")" ]]; then
      echo "error: cannot write $dst (read-only venv directory $(dirname "$dst"); the file is missing or differs from $src)" >&2
      exit 1
    fi
    cp "$src" "$dst" # writable: surface the real error
  fi
}
copy_into_site() {
  local dst_dir="$1"; shift
  local src
  for src in "$@"; do
    copy_as "$src" "$dst_dir/$(basename "$src")"
  done
}
# A patch whose own reverse no longer matches can still be proven applied,
# file by file:
# - Any file NOT touched by a later patch in SERIES_PATCHES must still match
#   this patch directly (exact content for newly created files such as
#   mlx_lm/models/inkling2/mtp.py, or a clean single-file reverse dry-run for
#   modified files). That catches stale/drifted files in an existing venv
#   instead of letting an unrelated later patch mask them.
# - Any file touched by a later patch in SERIES_PATCHES may be accounted for
#   by a later patch touching that same file whose reverse dry-run matches
#   (later patches rewrite earlier hunks in the same region).
SERIES_PATCHES=(
  mlx-lm-tool-call-arguments.patch
  mlx-lm-qwen3-coder-untyped-args.patch
  mlx-lm-max-tokens-min-one.patch
  mlx-lm-server-skip-logprob-read.patch
  mlx-lm-batch-decode-history.patch
  mlx-lm-server-cache-sampler.patch
  mlx-lm-top-logprob-readback.patch
  mlx-lm-generation-failure.patch
  mlx-lm-exact-prompt.patch
  mlx-lm-release-finished.patch
  mlx-lm-skip-disabled-segment-kv.patch
  mlx-lm-batch-processor-slots.patch
  mlx-lm-gated-delta-fast-route.patch
  mlx-lm-gated-delta-fast-route-repeat.patch
  mlx-lm-gated-delta-raw.patch
  mlx-lm-gated-delta-ops-fallback.patch
  mlx-lm-gdn-lazy-gates.patch
  mlx-lm-qwen4-split-prefix.patch
  mlx-lm-greedy-prune.patch
  mlx-lm-qwen35-qk-scaled.patch
  mlx-lm-qwen35-gdn-conv.patch
  mlx-lm-conv-silu.patch
  mlx-lm-qwen35-gated-norm.patch
  mlx-lm-ttft-early-submit.patch
  mlx-lm-convring.patch
  mlx-lm-last-logits.patch
  mlx-lm-last-logits-qwen3.patch
  mlx-lm-prefill-step-memory.patch
  mlx-lm-fence-step-cap.patch
  mlx-lm-kv-presize.patch
  mlx-lm-speculative-verify.patch
  mlx-lm-dspark-serve-ids.patch
  mlx-lm-gdn-verify-seq.patch
  mlx-lm-spec-split-rows.patch
  mlx-lm-kv-host-offset.patch
  mlx-lm-kv-host-offset-default.patch
  mlx-lm-readback-chunk.patch
  mlx-lm-deferred-token-yield.patch
  mlx-lm-server-alias-key.patch
  mlx-lm-top-k-sparse-scatter.patch
  mlx-lm-interactive-priority.patch
  mlx-lm-cache-checkpoint.patch
  mlx-lm-cold-prefix-kv.patch
  mlx-lm-inkling2-loop.patch
  mlx-lm-load-global-scale.patch
  mlx-lm-inkling2-mtp.patch
  mlx-lm-inkling2-q8kv.patch
  mlx-lm-inkling2-q8kv-routing.patch
  mlx-lm-inkling2-q8kv-multitoken.patch
  mlx-lm-inkling2-relattn.patch
  mlx-lm-inkling2-qkvrg-tau.patch
  mlx-lm-inkling2-conv-4dim.patch
  mlx-lm-inkling2-loopahead.patch
  mlx-lm-inkling2-kv-conv-norm.patch
  mlx-lm-inkling2-relmask-norm.patch
  mlx-lm-inkling2-conv-sdpa.patch
  mlx-lm-inkling2-global-relmask-norm.patch
  mlx-lm-deferred-yield-timing.patch
  mlx-lm-q8-sdpa-decode.patch
  mlx-lm-q4-sdpa-decode.patch
  mlx-lm-kv8-qsa.patch
  mlx-lm-quantized-gqa-batch-mask.patch
  mlx-lm-inkling2-q4kv-decode.patch
  mlx-lm-kvarn-kv.patch
  mlx-lm-sealkv.patch
  mlx-lm-twoseg-kv.patch
  mlx-lm-twoseg-sealkv.patch
  mlx-lm-twoseg-affine-quant.patch
  mlx-lm-twoseg-kvarn.patch
  mlx-lm-prefill-sdpa-tiles.patch
  mlx-lm-prefill-keep-cache.patch
  mlx-lm-prefill-keep-cache-b60.patch
  mlx-lm-nested-cachelist-uniform-quant.patch
  mlx-lm-inkling2-prefill-tiling.patch
  mlx-lm-inkling2-dflash2.patch
  mlx-lm-dflash2-tree.patch
  mlx-lm-maya.patch
  mlx-lm-legacy-kv-prefill.patch
  mlx-lm-gpu-suffix.patch
  mlx-lm-sliding-verify.patch
  mlx-lm-spec-cache-replacements.patch
  mlx-lm-spec-kv-boundary.patch
  mlx-lm-processor-history.patch
  mlx-lm-trackk-kv.patch
  mlx-lm-rotating-quantized-state.patch
  mlx-lm-batch-kv-compress.patch
  mlx-lm-kv-precision-boundary.patch
  mlx-lm-immediate-kv.patch
  mlx-lm-sealkv-prokv.patch
  mlx-lm-batch-prefill-cap.patch
  mlx-lm-server-disconnect.patch
  mlx-lm-server-consumer-detokenize.patch
  mlx-lm-batch-rotating-kv.patch
  mlx-lm-affine-attention-mask.patch
  mlx-lm-request-admission.patch
  mlx-lm-window-reference.patch
  mlx-lm-moe-mixed-experts.patch
  mlx-lm-mixed-decode.patch
  mlx-lm-inkling2-parameter-views.patch
  mlx-lm-inkling2-looptopk.patch
  mlx-lm-moe-expert-banks.patch
)
series_already_applied() {
  local name="$1"
  python3 - "$ROOT/$SERIES" "$SITE" "$name" "${SERIES_PATCHES[@]}" <<'PY'
import pathlib, subprocess, sys

series_dir = pathlib.Path(sys.argv[1])
site_dir = pathlib.Path(sys.argv[2])
target_name = sys.argv[3]
series_patches = sys.argv[4:]

def parse_patch(patch_path: pathlib.Path):
    text = patch_path.read_text(encoding="utf-8", errors="surrogateescape")
    lines = text.splitlines(keepends=True)
    sections = []
    i = 0
    n = len(lines)
    while i < n:
        start = i
        if lines[i].startswith("diff --git "):
            i += 1
            while i < n and not lines[i].startswith("--- ") and not lines[i].startswith("diff --git "):
                i += 1
        if i + 1 < n and lines[i].startswith("--- ") and lines[i + 1].startswith("+++ "):
            a_path = lines[i][4:].split("\t", 1)[0].strip()
            b_path = lines[i + 1][4:].split("\t", 1)[0].strip()
            is_new = (a_path == "/dev/null")
            is_del = (b_path == "/dev/null")
            rel = a_path if is_del else b_path
            if rel.startswith(("a/", "b/")):
                rel = rel[2:]
            j = i + 2
            while j < n:
                if lines[j].startswith("diff --git "):
                    break
                if j + 1 < n and lines[j].startswith("--- ") and lines[j + 1].startswith("+++ "):
                    break
                j += 1
            sections.append((rel, is_new, is_del, "".join(lines[start:j])))
            i = j
        else:
            i += 1
    return sections

def new_file_content(section_text: str) -> str:
    out = []
    in_hunk = False
    for line in section_text.splitlines(keepends=True):
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith("+"):
            out.append(line[1:])
        elif line.startswith("\\ No newline at end of file"):
            if out and out[-1].endswith("\n"):
                out[-1] = out[-1][:-1]
    return "".join(out)

def reverse_dry_run(patch_text: str) -> bool:
    r = subprocess.run(
        [
            "patch",
            "--batch",
            "--force",
            "--dry-run",
            f"--directory={site_dir}",
            "--strip=1",
            "--reverse",
            "--fuzz=0",
        ],
        input=patch_text,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        encoding="utf-8",
        errors="surrogateescape",
    )
    return r.returncode == 0

try:
    target_idx = series_patches.index(target_name)
except ValueError:
    sys.exit(1)

target_sections = parse_patch(series_dir / target_name)
if not target_sections:
    sys.exit(1)

later_by_file: dict[str, list[str]] = {}
for later_name in series_patches[target_idx + 1 :]:
    later_path = series_dir / later_name
    if not later_path.is_file():
        continue
    for rel, _is_new, _is_del, sec_text in parse_patch(later_path):
        later_by_file.setdefault(rel, []).append(sec_text)

for rel, is_new, is_del, sec_text in target_sections:
    disk_path = site_dir / rel
    if is_new:
        file_ok = disk_path.is_file() and (
            disk_path.read_text(encoding="utf-8", errors="surrogateescape")
            == new_file_content(sec_text)
        )
    elif is_del:
        file_ok = not disk_path.exists()
    else:
        file_ok = reverse_dry_run(sec_text)
    if file_ok:
        continue

    later_touchers = later_by_file.get(rel, [])
    if later_touchers and any(reverse_dry_run(l_sec) for l_sec in later_touchers):
        continue

    if not later_touchers:
        sys.stderr.write(
            f"error: drifted or stale file in {target_name}: {rel} does not match "
            f"the current patch (reinstall mlx-lm cleanly and rerun apply-mlx-lm-patches.sh)\n"
        )
    sys.exit(1)

sys.exit(0)
PY
}
apply() {
  local name="$1" successor="${2:-}"
  if [[ ! -f "$ROOT/$SERIES/$name" ]]; then
    echo "error: patch file missing: $ROOT/$SERIES/$name" >&2
    exit 5
  fi
  local forward_rc=0
  patch --dry-run --directory="$SITE" --strip=1 --forward --fuzz=0 \
      < "$ROOT/$SERIES/$name" >/dev/null 2>&1 || forward_rc=$?
  if (( forward_rc == 127 )); then
    echo "error: patch(1) is not installed; install it (e.g. pacman -S patch) and rerun." >&2
    exit 6
  elif (( forward_rc == 0 )) && patch --dry-run --directory="$SITE" --strip=1 \
      --reverse --force --fuzz=0 < "$ROOT/$SERIES/$name" >/dev/null 2>&1; then
    # Applies forward AND reverses exactly: its hunks are already in place and
    # their context recurs, so applying again would duplicate them. The q4
    # sdpa-decode block repeats the q8 block's lines, so a second run used to
    # add a second def _q4_sdpa_decode_ok (#2562).
    echo "already applied: $name"
  elif (( forward_rc == 0 )); then
    patch --directory="$SITE" --strip=1 --forward --fuzz=0 "${no_backup[@]}" \
      < "$ROOT/$SERIES/$name"
    echo "applied: $name"
  elif patch --dry-run --directory="$SITE" --strip=1 --reverse \
      < "$ROOT/$SERIES/$name" >/dev/null 2>&1; then
    echo "already applied: $name"
  elif [[ -n "$successor" ]] && patch --dry-run --directory="$SITE" --strip=1 \
      --reverse --force --fuzz=0 < "$ROOT/$SERIES/$successor" >/dev/null 2>&1; then
    echo "already applied: $name (updated by $successor)"
  elif [[ $# == 1 ]] && series_already_applied "$name"; then
    echo "already applied: $name (hunks rewritten by later patches in this series)"
  else
    echo "patch does not apply (mlx-lm version mismatch?): $name" >&2
    return 1
  fi
}
apply mlx-lm-tool-call-arguments.patch
# Qwen3 Coder untyped tool arguments (upstream #1910): without a top-level
# "type", only JSON objects/arrays parse; text and scalars stay strings.
apply mlx-lm-qwen3-coder-untyped-args.patch
# max_tokens min_val 1 (upstream #1935): the handler answers 400 for a
# max_tokens: 0 request instead of 200-then-generator-reject.
apply mlx-lm-max-tokens-min-one.patch
# Server decode loops: both the batched (batch_results[uid] entry) and the
# single path read the sampled token's logprob off the device for EVERY
# token - a gather graph plus a blocking read (3.48 ms/token of the 19%
# serve-loop decode gap on a 13-inch M1) - even when the request asked for
# neither logprobs nor top_logprobs > 0; the handler reads Response.logprob
# only when logprobs is set and Response.top_tokens only when
# top_logprobs > 0. Skipped Responses carry logprob=None / top_tokens=None;
# generated token ids are unchanged. Kill switch
# MLX_OMARCHY_SERVER_LOGPROB_READ=1 forces the upstream always-read (read
# once at import); both series, each with its own patch variant.
if [[ "$SERIES" == "patches/mlx-lm-0.32" ]]; then
  apply mlx-lm-server-skip-logprob-read.patch
  apply mlx-lm-batch-decode-history.patch
  # Reuse sampler callables across concurrent requests with identical sampling
  # parameters (when XTC is inactive) so GenerationBatch._step's batched
  # `all(s is samplers[0])` fast path fires instead of B separate [1, vocab]
  # sampler graphs per token, and skip tokenizer.encode("\n") on non-XTC
  # requests. Kill switch: MLX_OMARCHY_SERVER_CACHE_SAMPLER=0. 0.32 series only.
  apply mlx-lm-server-cache-sampler.patch
  apply mlx-lm-top-logprob-readback.patch
else
  # The 0.31.3 port: the same request-level gate on the pinned batched path.
  apply mlx-lm-server-skip-logprob-read.patch
fi
# Generation worker failures (#240): generic waiter error, class-only log,
# released batch state, tolerant batch close; both series.
apply mlx-lm-generation-failure.patch
# Replay at least one input token on exact prompt-cache hits in both modes.
apply mlx-lm-exact-prompt.patch
# Finished-request KV (#245): drop the last responses before the worker idles,
# so the extracted KV is not held until the next request; both series.
apply mlx-lm-release-finished.patch
if [[ "$SERIES" == "patches" ]]; then
  apply mlx-lm-skip-disabled-segment-kv.patch
  # Keep sampler and logits processor slots aligned when plain requests leave
  # a batch. The 0.32 series already includes upstream MLX-LM #1772 and #1826.
  apply mlx-lm-batch-processor-slots.patch
fi
apply mlx-lm-gated-delta-fast-route.patch
# GDN fast-route Hk!=Hv repeat: Qwen3.5-9B (Hk=16, Hv=32) hit the composed
# per-token fallback without this; A/B 42 -> 317 tok/s prefill 512 on M2.
apply mlx-lm-gated-delta-fast-route-repeat.patch
apply mlx-lm-gated-delta-raw.patch
# Non-Metal composed fallback behind the fast route: the 0.31.3 fast-route
# patch dropped upstream's `not mx.metal.is_available()` guard, so a wheel
# without the fused op on a non-Metal part called the (None) Metal kernel
# instead of gated_delta_ops. The 0.32 twin carries the guard inside its own
# fast-route patch; a separate patch here so already-patched venvs get it.
if [[ "$SERIES" == "patches" ]]; then
  apply mlx-lm-gated-delta-ops-fallback.patch
fi
# Serve-path GDN prefill fallback fix: the batched route's ArraysCache sets
# left_padding=[0]*B even unpadded, so make_mask hands an all-True mask into
# gated_delta_update and the fused coopmat prefill loses its maskless gate
# (two-pass scan fallback, ~11x/layer on the 27B serve path). make_mask now
# returns None when the mask is provably all-valid (host-known mirror);
# padded batches keep the mask. Kill switch MLX_OMARCHY_SSM_MASKLESS=0.
python3 "$ROOT/scripts/patch-mlx-lm-ssm-maskless.py" "$VENV"
# Batched serve-path SDPA: BatchKVCache.make_mask returns an array even when no
# row is padded, which fails the native SDPA decode gate (no array mask), so
# every full-attention layer of a batched decode step composed. make_mask(1)
# now returns None when the host mirror proves the mask all-True; padded
# batches, prefill and outside writes keep the mask. Needs the ssm patch's
# `import os`. Kill switch MLX_OMARCHY_KV_MASKLESS=0.
if [[ "$SERIES" == "patches/mlx-lm-0.32" ]]; then
  python3 "$ROOT/scripts/patch-mlx-lm-kv-maskless.py" "$VENV"
  # Batched decode host joins: BatchKVCache.offset is a lazy device array, so the
  # omarchy RoPE gate synchronizes before every RoPE call to bound it. A host
  # mirror tracks every in-class update and the offset is stored as a host-built
  # array with the same values. Always on (PR #520 measured it strictly ahead of
  # the lazy device offset).
  python3 "$ROOT/scripts/patch-mlx-lm-kv-host-offset.py" "$VENV"
  # Batched sliding-window decode: BatchRotatingKVCache.make_mask returns an
  # all-True array while the window is not binding, so every sliding-window
  # layer (35 in gemma-4-E4B) misses the native SDPA decode kernel and composes
  # its attention (+568 dispatches and +5.18 ms per token on a 13-inch M1,
  # 2026-10-18 serve-loop census; token ids unchanged). make_mask(1) now
  # returns None when the host mirror proves the mask all-True (no padding,
  # no rotation, no right-padding lengths, window not binding); padded,
  # rotated, prefill and window-bound states keep the mask. Needs the ssm
  # patch's `import os`. Kill switch MLX_OMARCHY_ROTKV_MASKLESS=0.
  python3 "$ROOT/scripts/patch-mlx-lm-rotkv-maskless.py" "$VENV"
  # Batched sliding-window RoPE host joins: BatchRotatingKVCache kept its offset as
  # a lazy device add, and gemma4_text.py copied the batch offset with
  # mx.array(cache.offset), a Copy node with a primitive. The omarchy RoPE gate
  # reads only a host constant directly, so every own-cache layer (24 in
  # gemma-4-E4B) joined the stream and the evaluator committed: +24 host joins,
  # +20 submissions and +3.8 ms per token against bench_decode on a 13-inch M1
  # (2026-10-20 trace census; token ids unchanged). The rotating cache now
  # keeps the same host offset mirror as BatchKVCache and the gemma-4 layer
  # passes an array offset through. Needs kv-host-offset and rotkv-maskless.
  # The gemma-4 pass-through is value-identical either way (traced 2026-10-20).
  python3 "$ROOT/scripts/patch-mlx-lm-rotkv-host-offset.py" "$VENV"
  python3 "$ROOT/scripts/patch-mlx-lm-gemma4-rope-offset.py" "$VENV"
else
  # Keep the legacy array mask. The host offset mirror is unconditional: the
  # first patch lands the mirror (historically opt-in), the successor patch
  # strips the opt-in gate, which also upgrades venvs patched by earlier
  # releases (apply <old> <successor>, like the bitlinear pair below).
  apply mlx-lm-kv-host-offset.patch mlx-lm-kv-host-offset-default.patch
  apply mlx-lm-kv-host-offset-default.patch ""
  echo "kv-maskless/rotkv-maskless: 0.32 series only; skipped on $SERIES"
  echo "rotkv-host-offset/gemma4-rope-offset: 0.32 series only; skipped on $SERIES"
fi
apply mlx-lm-greedy-prune.patch
# Greedy GenerationBatch steps (BatchGenerator / oMLX) can take the pruned
# greedy head per row and leave logprobs lazy instead of projecting every row
# onto the full vocabulary. Opt-in (MLX_OMARCHY_BATCH_GREEDY=1): on a 16-inch M1 Max it
# cost B=1 and in-process B=4 time; only oMLX c4 gained. Sampled batches and
# logits processors always keep the full step. 0.32 line only.
if [[ "$SERIES" == "patches/mlx-lm-0.32" ]]; then
  python3 "$ROOT/scripts/patch-mlx-lm-batch-greedy-head.py" "$VENV"
else
  # GenerationBatch does not exist on the 0.31 line (the patcher self-guards
  # too); the gate keeps the series log honest about what shipped.
  echo "batch-greedy-head: 0.32 series only (no GenerationBatch); skipped on $SERIES"
fi
# GDN q/k rms_norm + scalar multiply -> mx.fast.rms_norm_scaled (decode-sized rows,
# bf16, self-guarded on hasattr; bit-identical to the composed pair on a 13-inch M1: 7fe6badf
# digest unchanged, decode +2.1%). The gated-norm site is NOT shipped: it diverges.
apply mlx-lm-qwen35-qk-scaled.patch
# GDN decode conv -> mx.fast.gdn_conv_update (state concat + carry folded into the conv
# kernel; decode S==1, bf16, self-guarded on hasattr): bit-identical on a 13-inch M1 (decode64/128/256
# digests 7fe6badf/da5568ee/7d0523ae unchanged), decode +1.5-2.0%.
apply mlx-lm-qwen35-gdn-conv.patch
# GDN conv + silu epilogue: the decode fast route's nn.silu folds into the
# gdn_conv_update dispatch (activate=True; the wheel's GdnConvDecode kernel
# rounds conv out, sigmoid, and the product exactly like the composed
# sigmoid -> multiply chain). Removes the standalone Silu dispatch per GDN
# layer (18/token). Requires the activate kwarg (landed with the same
# wheel); older wheels fail loudly at the first decode step.
apply mlx-lm-conv-silu.patch
# GDN gated norm -> mx.fast.rms_norm_gated (rms_norm + silu(gate) * x in one dispatch, decode-sized
# rows only, bf16, self-guarded on hasattr). Requires the wheel's bit-exact FastNormGatedOnly kernel
# (precise product associations; verified 0 mismatches vs the composed chain over an exhaustive bf16
# gate sweep). Measured on a 13-inch M1: decode64/128 +2.4%/+1.7% with identical digests.
apply mlx-lm-qwen35-gated-norm.patch
# Early first submit around prompt processing + the first token (sets
# MLX_OMARCHY_BATCH_FIRST=128 for those graphs only, cleared after the first token;
# backend ignores nothing else). Scheduling only: digests identical; 13-inch M1 TTFT -12%,
# pipelined decode unchanged. MLX_OMARCHY_NO_TTFT_EARLY_SUBMIT=1 disables at runtime.
apply mlx-lm-ttft-early-submit.patch
if [[ "${MLX_OMARCHY_CONV_RING:-0}" == 1 ]]; then
  apply mlx-lm-convring.patch
else
  echo "conv-ring: OFF (set MLX_OMARCHY_CONV_RING=1 to enable)"
fi
# Last-logits prefill: cached (incremental) calls compute the quantized head only
# for the final prompt position (448 ms of the T=2048 prefill on the M1 Max was
# the head over 2048 positions no consumer reads). Decode steps are untouched
# (greedy fast path never routes through this call). Whole-sequence calls
# (cache=None: scoring/training) and MLX_OMARCHY_FULL_LOGITS=1 keep full logits.
# Bit-exact: records digest and per-digest gates unchanged (PrefillGap3).
apply mlx-lm-last-logits.patch
# Same last-logits change for the dense qwen3 family (qwen3.py; the 4B is model_type qwen3):
# cached prefill computes the head for the final position only. 4B pf512 +9.0% on the base M1
# (T8103) (178.3 vs 163.5 tok/s, 3 interleaved pairs); token digests equal; last-position logits
# within one bf16 ULP and identical fp64-reference error (receipts/2026-10-08-qwen3-last-logits).
# MLX_OMARCHY_FULL_LOGITS=1 restores the full head; cache=None calls always keep it.
apply mlx-lm-last-logits-qwen3.patch
# Memory-aware prefill chunk for direct mlx-lm use: with no chunk given, generate_step picks the
# largest of 2048 and its halvings whose estimated scratch fits the Honeykrisp heap headroom (heap =
# HK_SYSMEM or half of MemTotal, minus live arrays). Qwen3.8-9B 4-bit on a 15.1 GiB host fails an 8k
# prompt at the 2048 default with VK_ERROR_OUT_OF_DEVICE_MEMORY; with a smaller chunk it completes.
# An explicit chunk always wins and the result never exceeds 2048, so a host with room is unchanged.
apply mlx-lm-prefill-step-memory.patch
# Fence-time cap for the Vulkan prefill chunk: the Linux drm_sched fence timeout is
# 1000 ms and measured submits on the 13-inch M1 cross it at every chunk size the
# memory ladder can pick (2.87 s at 512-token chunks, 1.30 s at 160), so the ladder
# result is capped at 64 tokens wherever the Honeykrisp heap applies; Metal keeps
# upstream behavior. Kill switch MLX_OMARCHY_FENCE_CAP=0.
apply mlx-lm-fence-step-cap.patch
# KV reserve for direct mlx-lm use: generate_step tells each KVCache how many tokens the call needs (prompt
# plus up to 1024 decode tokens), so the cache is allocated once instead of regrown, and copied, once per
# prefill chunk. A 16384-token Qwen3-4B 4-bit prompt failed twice at a growth step on a 13-inch M1 and
# completed with the cache allocated once. Quantized KV and other cache classes are unchanged.
# Kill switch MLX_OMARCHY_KV_PRESIZE=0.
apply mlx-lm-kv-presize.patch
# Batch serve path: the memory ladder and fence cap only reached generate_step;
# PromptProcessingBatch.prompt chunked each prefill eval by the raw
# --prefill-step-size (2048) and the server never passed None, so a bundled
# [B x 2048] prompt eval over a 32K context submitted past the 1000 ms
# drm_sched fence on G17C (cap 256) and generation_failed took down every
# queued chat. The batch loop now resolves the same auto step per prompt
# batch, the CLI default becomes None (explicit --prefill-step-size still
# wins), and segment slicing falls back to 2048 when unset. The auto step is
# divided across the batch's B rows (one eval submits B*n tokens), cache
# offsets resolve through a scalar helper (batch cache .offset is a
# per-request mx.array), and an unset step is stripped before
# speculative_generate_step, which needs an int. Off the omarchy build
# headroom is None and the resolved step is 2048 = upstream.
if [[ "$SERIES" == "patches" ]]; then
  apply mlx-lm-batch-prefill-cap.patch
fi
# Both pins carry the non-Metal BitLinear gate from ml-explore/mlx-lm #2088.
# Apply the precision correction separately so existing venvs get it too.
apply mlx-lm-bitlinear-cpu-fallback.patch mlx-lm-bitlinear-fp32.patch
apply mlx-lm-bitlinear-fp32.patch ""
# Attention q/k RMSNorm -> mx.fast.rope_rms_norm (the q_norm/k_norm + rope
# chain folds into one dispatch per tensor; the wheel's FastRopeNorm kernel
# reproduces the fast RMSNorm reduction and rounds to bf16 before the
# rotation, bit-identical to the composed chain). Default ON since the
# DecodeFuse4 combined land (kill switch =0). Python patcher:
# GNU patch 2.8 on this host fails byte-verified hunks (DecodeFuse3).
python3 "$ROOT/scripts/patch-mlx-lm-rope-norm.py" "$VENV"
# GDN q/k rms_norm_scaled -> gdn_conv_update epilogue (F4): the conv
# dispatch carries the per-head norm pair (fast_norm_gated mode-1
# semantics in the gdn_conv_decode kernel epilogue), bit-identical to the
# composed chain. Default ON since the DecodeFuse4 combined land
# (kill switch =0). Python patcher (GNU patch 2.8 on this host
# fails byte-verified hunks, DecodeFuse3).
python3 "$ROOT/scripts/patch-mlx-lm-qknorm.py" "$VENV"
# Qwen3 dense rope-norm fold (qwen3.py attention site; the F3 fold ported
# to the dense file code shape). Default ON since 2026-10-04: bit-exact,
# 4B decode +4.18..+4.86% across d64-d512 (receipts/
# the 2026-10-04 decode dispatch-fuse receipt). Kill switch
# MLX_OMARCHY_ROPE_NORM_FUSE=0.
python3 "$ROOT/scripts/patch-mlx-lm-qwen3-rope-norm.py" "$VENV"
# GDN raw-decode GQA (Hk<Hv models, e.g. Qwen3.5-9B): the backend runs the
# fused GatedDeltaUpdate decode kernel at Hk != Hv, so the composed per-token
# fallback (~700 small dispatches/token) is not taken and q/k are not expanded
# in Python. Set MLX_OMARCHY_GDN_RAW_REPEAT=1 to expand q/k here instead. The
# 9B route passes the updated bf16-ULP numerics gate; see docs/numerics-gate.md.
python3 "$ROOT/scripts/patch-mlx-lm-gdn-raw-repeat.py" "$VENV"
if [[ "$SERIES" == "patches/mlx-lm-0.32" ]]; then
  apply mlx-lm-gdn-lazy-gates.patch
fi
# GDN decode conv + delta (+ gated norm) as one dispatch, mx.fast.gdn_conv_delta_update
# (Qwen3.5 / Qwen3.8 qwen3_5.py). The backend decides per chip (13-inch M1: mode 2, the
# default since #352; every other chip keeps the stock route) and a wheel without the op
# or the C ABI symbol composes the old path, so applying it everywhere is safe. Apply it
# after the conv, norm and raw-gates patches above. MLX_OMARCHY_GDN_CONV_DELTA=0 turns it off.
python3 "$ROOT/scripts/patch-mlx-lm-qwen35-gdn-conv-delta.py" "$VENV"
# Vendored model packages (Qwen4-35B "qwen4_moe" and its qwen4_exp trunk):
# every mlx-lm line this script supports predates those modules, so
# `import mlx_lm.models.qwen4_moe` fails out of the box in a packaged venv
# (Darkhorse launch blocker, 2026-12-13). Own script: the packaged flow
# (install.sh --system / --patch-venv) can also call it directly. Installed
# here, before the Qwen4 patchers below. Installing the models later
# left qwen4_exp unpatched until a second run on a fresh venv (#2562).
bash "$ROOT/scripts/install-vendored-mlx-lm-models.sh" "$VENV"
# Qwen4-35B hyper-connection mixers + inject (qwen4_exp/layers.py): the
# GatedResidual chain (group RMSNorm + two Q4/Q8-g64 affine mixer GEMVs +
# silu/sigmoid combine) runs as two fused dispatches through
# mx.fast.hc_residual_mix on 1..8 row decode/verify geometry, and _inject
# runs as one fused dispatch through mx.fast.hc_inject. Every other shape/dtype
# keeps the composed ops, and a wheel without the ops or an mlx-lm without
# qwen4_exp is a no-op. Kill switch MLX_OMARCHY_HC_MIX=0.
python3 "$ROOT/scripts/patch-mlx-lm-qwen4-hc-mix.py" "$VENV"
# Qwen4-35B MoE expert combine + shared-expert residual (qwen4_exp/layers.py):
# (experts * weights).sum(-2).astype runs as one fused dispatch through
# mx.fast.inkling_moe_combine and out + sigmoid(gate) * shared_expert runs as
# one fused dispatch through mx.fast.moe_shared_residual, bit-identical to the
# composed ops. Kill switch MLX_OMARCHY_MOE_COMBINE=0.
python3 "$ROOT/scripts/patch-mlx-lm-qwen4-moe-combine.py" "$VENV"
# Restored 0.32 KVCache stores the prefix separately from subsequent writes.
# Patch the vendored indexer after HC/MoE so fresh installs and upgrades
# have the same layer source. Leave unrelated upstream implementations alone.
qwen4_layers="$SITE/mlx_lm/models/qwen4_exp/layers.py"
if [[ "$SERIES" == "patches/mlx-lm-0.32" && -f "$qwen4_layers" ]] &&
    grep -Fq 'cache._omarchy_indexer = True' "$qwen4_layers"; then
  apply mlx-lm-qwen4-split-prefix.patch
fi
# Qwen4-35B GatedDeltaNet fused Vulkan path (qwen4_exp/layers.py, 30/40 layers):
# wires normalize_qk -> mx.fast.rms_norm_scaled, silu RMSNormGated ->
# mx.fast.rms_norm_gated, single-sequence decode -> mx.fast.gdn_conv_delta_update,
# and batched decode (B >= 1) -> mx.fast.gdn_conv_update with F4 qk-norm epilogue.
# Kill switch MLX_OMARCHY_QWEN4_GDN_FAST=0.
python3 "$ROOT/scripts/patch-mlx-lm-qwen4-gdn-fast.py" "$VENV"
# Qwen4-35B looped-core sidecar (qwen4_exp/model.py + new loop.py): a model
# directory bundling loop_adapter_mlx.json + loop_adapter_mlx.safetensors
# (mlx_serve_looped_qwen4_exp_v1) replays its middle-layer core for extra
# latent passes; commit_p1 runs extra passes against read-only shadow views
# of the Pass-1 caches so cache count stays 1x. No bundled manifest means
# byte-for-byte stock behavior. MLX_OMARCHY_LOOP=N overrides pass count
# (1 disables); MLX_OMARCHY_NO_LOOP=1 skips attachment. Verified on the M2
# Max G14C: adapter attaches, syndrome early-exit engages (pass histogram
# 24/15/26 over 65 decode tokens), coherent output.
python3 "$ROOT/scripts/patch-mlx-lm-qwen4-loop.py" "$VENV"
# Sabi Noema-1.5 LoopRes (R=2) sidecar for qwen3_5: a model directory
# bundling loopres_adapter/ (adapter_config.json + adapter.safetensors,
# sabicap/sabi-noema-1.5 layout) replays its middle-layer core R=2 passes
# with SEPARATE per-pass KV + GDN state slots (A_FULL) and the FP32
# depth-wise router from the adapter. No bundled adapter means
# byte-for-byte stock behavior. MLX_OMARCHY_LOOPRES overrides the pass
# count (1 disables); MLX_OMARCHY_NO_LOOPRES=1 skips attachment.
python3 "$ROOT/scripts/patch-mlx-lm-qwen35-loopres.py" "$VENV"
# Qwen3-Next dense MLP, single-token rows: write silu(gate) * up as raw ops so
# the backend's GEMV store-epilogue fold fires (32 fewer dispatches per
# Qwen3.5-9B decode token). Same operands and bf16 rounding as the compiled
# swiglu; prefill keeps the compiled function. Kill switch
# MLX_OMARCHY_EAGER_SWIGLU=0.
python3 "$ROOT/scripts/patch-mlx-lm-qwen3-next-eager-swiglu.py" "$VENV"
# Qwen3 dense MLP (qwen3.py), same fold for single-token rows: 36 fewer
# dispatches per Qwen3-4B decode token, +1.65% decode on the Apple M2 Max and
# +1.24% on the Apple M1 Max (receipts/2026-10-24-qwen3-eager-swiglu), tokens
# bit-identical. Prefill keeps the compiled function. Kill switch
# MLX_OMARCHY_EAGER_SWIGLU=0.
python3 "$ROOT/scripts/patch-mlx-lm-qwen3-eager-swiglu.py" "$VENV"
# Speculative decoding (generate.py): every verify pass runs with full logits (the
# last-logits patches above trim a cached forward to one row, which broke the
# draft-model path) and with the short-pass GEMV route, whose rows match the
# single-token decode kernel, so greedy output equals plain greedy decode.
# Recurrent layers (Qwen3.5 GDN) roll back by replaying the accepted tokens, and
# no draft model means prompt lookup (MLX_OMARCHY_PROMPT_LOOKUP=K in
# stream_generate). Both series; the 0.32 file carries the same change on the
# newer generate.py API (direct cache imports, the stream parameter).
apply mlx-lm-speculative-verify.patch
# DSpark draft shim (serve/mlx_omarchy_ergo/mtp.py): its peaked vocab-wide
# logits are a -1e9 fill whose argmax is the id the shim already served, and
# the speculative loop discards draft logprobs. _prefill and _draft_generate
# take serve_token_id/serve_token_ids from the shim when present and no
# logits_processors are installed, skipping the fill and the full-vocab
# logsumexp per drafted token. Both series.
apply mlx-lm-dspark-serve-ids.patch
# Qwen3.5 GDN layers in a verify pass: the S > 1 route (conv1d over the window and the
# multi-token gated delta) does not give the S == 1 route's bits, so prompt lookup
# changed the greedy ids of a hybrid model (Qwen3.8-2B code prompt). Verify and replay
# passes (MLX_OMARCHY_GDN_SEQ_ROWS, set by _omarchy_verify_pass) feed GDN layers one
# token at a time through the S == 1 route. Both series.
apply mlx-lm-gdn-verify-seq.patch
# Attention rows in a verify pass: the default multi-row SDPA route drifts from plain
# greedy ids as the context grows; the split-K rows route (MLX_OMARCHY_SDPA_SPLIT_ROWS,
# q_len 2..16 only) is bit-equal to single-token decode. speculative_generate_step sets
# it once per process when unset (never per pass, #452). Both series.
apply mlx-lm-spec-split-rows.patch
# Opt-in chunked token readback (MLX_OMARCHY_READBACK_CHUNK=N): the sampled
# token arrays stay device-resident and one concatenated readback happens per
# N tokens, deepening the submission backlog so per-token host time and
# inter-submission gaps overlap GPU execution. M2 prod P22 ABBA (HOST-3):
# N=16 7.10 ms/tok vs 8.10 stock, greedy ids identical; N=4 is net-negative.
# EOS is checked at chunk boundaries, so a late EOS trims extra tokens.
# Default 16 (the measured win); =0/1 restores stock readback. 0.31.3 series
# only; the 0.32 line keeps upstream behavior until ported and measured.
if [[ "$SERIES" == "patches" ]]; then
  apply mlx-lm-readback-chunk.patch
else
  echo "readback-chunk: 0.31.3 series only; skipped on $SERIES"
fi

# Deferred token yield (MLX_OMARCHY_DEFER_TOKENS=K, default 8): the per-step
# y.item() join moves to a daemon reader thread so the eval thread keeps
# recording; the loop stays K steps ahead and yields tokens as the reader
# materializes them. RTX 5060 Ti decode-only A/B: ~139 vs ~103 tps stock
# (+34%); the same-thread readback-chunk it supersedes measured flat there.
# =0 restores the eager loop. 0.31.3 series only.
if [[ "$SERIES" == "patches" ]]; then
  apply mlx-lm-deferred-token-yield.patch
else
  echo "deferred-token-yield: 0.31.3 series only; skipped on $SERIES"
fi

# Optional mlx-audio series (applied only when mlx_audio is installed in the
# same venv; absent audio is a clean skip, an already-guarded module is
# detected and skipped, and a second run is idempotent). The 0.5.6 wheel
# ships the mossformer2 depthwise custom kernel without the Metal
# availability gate that upstream added later (4e429cfa); on this backend
# that selects the custom route with Metal unavailable. The patch is the
# upstream-identical one-conjunct backport.
if [[ -d "$SITE/mlx_audio/sts/models/mossformer2_se" ]]; then
  AUDIO_FILE="$SITE/mlx_audio/sts/models/mossformer2_se/depthwise_conv1d_kernel.py"
  AUDIO_PATCH="$ROOT/patches/mlx-audio-mossformer-depthwise-metal-gate.patch"
  # GNU patch's -R dry-run succeeds even on a file WITHOUT the hunk (it
  # falls back to the forward direction), so the discriminator is the
  # FORWARD dry-run: rc 0 means the module is unguarded and exactly
  # patchable (a comment mentioning the gate does not stop it); rc 1 means
  # the hunk is already there or the file drifted. Only then does the
  # reverse dry-run (with the gate text) certify "already guarded" - a
  # drifted patch fails both and aborts loudly before the completion
  # record is written.
  if patch --batch --forward -p1 --dry-run --fuzz=0 -d "$SITE" \
       < "$AUDIO_PATCH" >/dev/null 2>&1; then
    patch --batch --forward -p1 --fuzz=0 -d "$SITE" "${no_backup[@]}" < "$AUDIO_PATCH"
    echo "mlx-audio patch series: depthwise Metal gate applied"
  elif grep -q "mx.metal.is_available()" "$AUDIO_FILE" \
       && patch --batch -R -p1 --dry-run --fuzz=0 -d "$SITE" \
            < "$AUDIO_PATCH" >/dev/null 2>&1; then
    echo "mlx-audio patch series: depthwise gate already present (exact upstream hunk); skipped"
  else
    echo "error: mlx-audio depthwise gate patch did not apply exactly (marker without the exact hunk, or a drifted module); refusing to continue" >&2
    echo "error: the module is either already patched in a drifted form or not the pinned 0.5.6 shape; inspect $AUDIO_FILE" >&2
    exit 7
  fi
else
  echo "mlx-audio patch series: mlx_audio not installed; skipped"
fi
# omarchy-local-ai runtime contract (#932): --alias serves the recipe id at
# /v1/models and --api-key gates every route but /health. Both series carry
# the patch; it applies cleanly last on both pinned trees (verified 0.31.3
# wheel and the 94cdcae fork tree).

apply mlx-lm-server-alias-key.patch
# For small top-k on a single vocabulary row, write only the retained logits.
apply mlx-lm-top-k-sparse-scatter.patch

# This serving option is currently scoped to the packaged 0.31.3 API.
if [[ "$SERIES" == "patches" ]]; then
  apply mlx-lm-interactive-priority.patch
fi

# Save only the token prefix represented by every serial KV layer.
apply mlx-lm-cache-checkpoint.patch

# Watch Your Norms (EMNLP 2026) Eq. 4 MoE top-r rescaling for afmoe (Qwen4-35B-A3B):
# MLX_OMARCHY_MOE_TOP_K (or --moe-top-k on the patched generate/server CLI) serves
# MoE layers at a reduced top-r with alpha = sum(top_r(p))/sum(top_k_train(p)) so
# the renormalized routed weights keep the trained mass; shared experts untouched,
# and r == k_train leaves the trained path bit-exact. afmoe.py is absent on
# the 0.31 line, so the apply is gated on the file's presence and the gate
# keeps the series log honest about what shipped.
if [[ "$SERIES" == "patches/mlx-lm-0.32" && -f "$SITE/mlx_lm/models/afmoe.py" ]]; then
  apply mlx-lm-afmoe-eq4-topk.patch
else
  echo "afmoe-eq4-topk: skipped on $SERIES (no mlx_lm/models/afmoe.py in this tree)"
fi
# Vendored Inkling 2 Mini (mlx-lm PR 2086, upstream MIT): the inkling2
# package plus the post-restructure support modules it imports
# (mlx_lm/{kernels,layers}/), which neither pinned tree carries.
# shard_experts_inplace is inlined in model.py so muse_spark is not needed.
apply mlx-lm-inkling2-loop.patch
# Load NVFP4 weights that carry a global scale (Inkling-2-Mini-4bit's experts).
# load_model infers each quantized layer's group size, bits and mode from the
# saved tensors and builds a layer with a global scale when the checkpoint has
# one, as upstream mlx-lm does. The 0.31.3 series gains infer_quant_config.
apply mlx-lm-load-global-scale.patch
# DSpark MTP draft head for the vendored inkling2: mtp.py plus the
# residual-tap capture hooks in model.py and the conv-window stash in
# layers.py. Optional at runtime; plain generate paths are unchanged.
apply mlx-lm-inkling2-mtp.patch
# End-to-end q8 KV cache support for Inkling-2 (CacheList.to_quantized,
# RotatingQuantizedKVCache, and inkling2 Attention routing through single-dispatch
# mx.fast.quantized_sdpa_decode on L=1 decode).
apply mlx-lm-inkling2-q8kv.patch
# Q8 decode routing fix (follows mlx-lm-inkling2-q8kv.patch): the q8 decode
# route reads position_bias.shape, but the fused inkling_rel_logits_mask op
# leaves position_bias unset, so the first q8 decode step on an omarchy build
# raised AttributeError. The route projects relative_states itself when the
# fused op left it unset.
apply mlx-lm-inkling2-q8kv-routing.patch
# Q8 multi-token fix (follows mlx-lm-inkling2-loop.patch): the multi-token
# in-place cache write shortcut read cache.keys.shape on
# RotatingQuantizedKVCache's packed tuple, so a multi-token call on a q8
# rotating cache raised AttributeError. The shortcut now requires array keys;
# quantized caches go through update_and_fetch.
apply mlx-lm-inkling2-q8kv-multitoken.patch
# Inkling-2 prefill (L > 16) attention through mx.fast.inkling_relative_attention,
# the fused Vulkan twin of the Metal relative_attention kernel.
apply mlx-lm-inkling2-relattn.patch
# Inkling-2 Wave 10A structural dispatch collapse: zero-extra-RAM packed Q4
# QKVRGS single-dispatch projection at B=1, L=1 (6->1 on shared-input sliding
# layers, 4->1 on split-input layers; opt out MLX_OMARCHY_INKLING_FUSED_QKV=0)
# plus FullAttention tau=1.0 scalar fast path whenever offset + L <= n_floor.
apply mlx-lm-inkling2-qkvrg-tau.patch
# Inkling-2 conv dims fix (follows the inkling2 series): block_states is
# 4-dim [blocks, B, L, D] and reaches k_sconv/v_sconv, but _conv_input /
# _conv_state / ShortConvolution hardcoded 3-dim and axis=1, crashing
# prefill with "concatenate: arrays 3 vs 4 dims". Generalize to arbitrary
# leading dims (axis -2, leading-dims conv_state, flatten around conv1d).
apply mlx-lm-inkling2-conv-4dim.patch
# LoopAhead decoding for the looped inkling2 (loopahead.py): a token starts
# its next loop passes from an early-exit draft and is rolled back when the
# full model disagrees. model.py exposes the stage pieces of the loop
# (_run_layers, _loop_bank, _final_states, _logits) that the full forward and
# LoopAhead share. Optional at runtime; plain generate paths are unchanged.
apply mlx-lm-inkling2-loopahead.patch
# Inkling2 decode K/V short convs folded into the head norm: SlidingAttention
# calls mx.fast.inkling_qkvr_conv_norm for one bf16 token (one dispatch where
# the K conv, the V conv and the Q/K/V/Rel norm took three). The three
# projection branches share _conv_attend. Opt out:
# MLX_OMARCHY_INKLING_KV_CONV_NORM=0.
apply mlx-lm-inkling2-kv-conv-norm.patch
# The decode rel-logits mask after inkling_qkvr_conv_norm reads the raw r and
# normalizes it itself (mx.fast.inkling_rel_logits_mask_norm), so it does not
# wait for the head norm: one wave less per sliding layer and token.
apply mlx-lm-inkling2-relmask-norm.patch
# A sliding-attention decode token with at most 255 cached keys takes its
# attention from mx.fast.inkling_conv_sdpa_decode, which reads the raw
# projections and the cache rows before it, so it does not wait for
# inkling_qkvr_conv_norm; that norm still writes the token's cache row and the
# conv states. Opt out: MLX_OMARCHY_INKLING_CONV_SDPA=0.
apply mlx-lm-inkling2-conv-sdpa.patch
# The full-attention layers' decode rel-logits mask also reads the raw r and
# normalizes it with the head norm's scalar tau, so it does not wait for
# inkling_qkvr_norm: one wave less per full-attention layer and token.
# Opt out: MLX_OMARCHY_INKLING_GLOBAL_RELMASK_NORM=0.
apply mlx-lm-inkling2-global-relmask-norm.patch
# Honest rates under deferred token yield: generate_step stamps each token when the reader
# thread reads it back (token_ready_times), and stream_generate times prompt and generation
# from those stamps instead of its own loop. The yield schedule is unchanged. Without it the
# reported rates are shifted by MLX_OMARCHY_DEFER_TOKENS steps: Qwen3.8-2B ctx 512 on the base
# M1 read 99.26 tok/s over 16 tokens against 51 measured per token; with it, 53.39. Time to the
# last token over 6 interleaved pairs: median +0.35%, mixed signs. 0.31.3 series only, like the
# deferred-yield patch it times.
if [[ "$SERIES" == "patches" ]]; then
  apply mlx-lm-deferred-yield-timing.patch
else
  echo "deferred-yield-timing: 0.31.3 series only; skipped on $SERIES"
fi
# Generic quantized-cache decode attention: base.py's
# scaled_dot_product_attention sent every QuantizedKVCache step through two
# quantized_matmul calls plus a softmax; decode-shaped steps (L == 1,
# batch 1, bits 8, group_size 64, head_dim 128, bf16) now go to the fused
# mx.fast.quantized_sdpa_decode online-softmax kernel over the packed K/V.
# Every gate the C++ routed path checks is mirrored in Python so refused
# shapes keep the upstream quantized_matmul route. Opt out:
# MLX_OMARCHY_Q8_SDPA=0.
apply mlx-lm-q8-sdpa-decode.patch
# Same fused route for affine-q4 QuantizedKVCache (bits == 4): the C++
# kernel family gained the bits==4 sibling in #2278 (gs64 only - gs32
# stays on the reference path by design), and base.py kept sending q4
# decode steps through two quantized_matmul calls plus a softmax. Same
# mirrored-gate contract as the q8 patch. Opt out:
# MLX_OMARCHY_Q4_SDPA_DECODE=0.
apply mlx-lm-q4-sdpa-decode.patch
# Route HD256, eight queries per KV head, before the generic QMM path scales Q.
apply mlx-lm-kv8-qsa.patch
# 0.32 already inserts the grouped-query axis for batched masks.
if [[ "$SERIES" == "patches" ]]; then
  apply mlx-lm-quantized-gqa-batch-mask.patch
fi
# Admit affine-q4 KV caches (bits == 4) into the fused
# mx.fast.quantized_sdpa_decode decode block: the C++ kernel family gained
# the bits==4 sibling this cycle (SdpaDecodeOnlineQ4MaskSinksSg32BF16Hd128),
# and the multitoken block already passes bits through to the same entry.
apply mlx-lm-inkling2-q4kv-decode.patch
# KVarN K4V2 prototype (arXiv:2606.03458, Huawei CSL, Apache-2.0):
# calibration-free asymmetric KV quantization - Hadamard rotation +
# dual-axis log-domain variance normalization per 128-token tile, 4-bit
# keys in the per-channel orientation + 2-bit values in the per-token
# orientation, bit-packed with an fp residual tail. OFF by default; opt
# in with MLX_OMARCHY_KVARN=1 (tile override MLX_OMARCHY_KVARN_TILE=64).
# 0.32 series only; 0.31.3 keeps upstream behavior.
if [[ "$SERIES" == "patches/mlx-lm-0.32" ]]; then
  apply mlx-lm-kvarn-kv.patch
else
  echo "kvarn-kv: 0.32 series only; skipped on $SERIES"
fi
# SealKV (arXiv:2612.02036) phase 1: SealedQuantizedKVCache seals KV into
# 16-token blocks, stores a 4-bit-per-channel block-mean offset beside the
# affine-quantized residual, and reconstructs dense K/V (residual + offset +
# raw tail) so every attention path is unchanged. --seal-kv opt-in on
# --kv-bits runs; --kv-vbits gives the value width for asymmetric caches
# (K4V2 = --kv-bits 4 --kv-vbits 2). 0.32 series only.
if [[ "$SERIES" == "patches/mlx-lm-0.32" ]]; then
  apply mlx-lm-sealkv.patch
else
  echo "sealkv: 0.32 series only; skipped on $SERIES"
fi
# Two-segment shared-prefix + private-tail KV (ddalcu/mlx-serve#1692 port):
# KVCache.split_prefix arms on state restore so the restored buffer stays
# read-only and appends go to a private tail; base.py's shared sdpa helper
# calls mx.fast.scaled_dot_product_attention_two_segment on the
# mask/sinks-free path. 0.32 series only; 0.31.3 keeps upstream behavior.
# Applies after sealkv: its KVCache hunks anchor on the post-SealKV
# class layout (SealedQuantizedKVCache sits before KVCache).
if [[ "$SERIES" == "patches/mlx-lm-0.32" ]]; then
  apply mlx-lm-twoseg-kv.patch
  # Repair the SealKV conversion on fresh and already patched installs.
  apply mlx-lm-twoseg-sealkv.patch
  apply mlx-lm-twoseg-affine-quant.patch
  apply mlx-lm-twoseg-kvarn.patch
else
  echo "twoseg-kv: 0.32 series only; skipped on $SERIES"
fi
# Chunked prefill attention: base.py's dense scaled_dot_product_attention
# route materializes B*H*L*S f32 scores in one call (~64 GiB at 32Kx32K/16
# heads), so long prefill can exhaust memory. Opted-in dense serving calls
# can use mlx_lm.omarchy_prefill_sdpa: query x key tiles merged with
# an online softmax in f32, tile sizes from a per-device measured cache
# (MLX_OMARCHY_PREFILL_QTILE/KVTILE overrides,
# scripts/bench_prefill_sdpa_tiles.py --autotune populates it). Both
# series; the 0.32 hunks anchor on the post-sealkv hook, the 0.31.3 hunks
# on the bare else branch -- so this applies after twoseg-kv.
# MLX_OMARCHY_PREFILL_CHUNK=1 opts in; cacheless training stays upstream.
apply mlx-lm-prefill-sdpa-tiles.patch
# Prefill keeps the allocator cache between chunks: mx.clear_cache() after every
# chunk returned the chunk's scratch to the system (37 to 148 ms per call on
# Inkling-2-Mini, G17C), and the next chunk allocated it again. The last chunk
# still clears before decode. G17C on 0.31.3; B60 on 0.32.
# MLX_OMARCHY_PREFILL_KEEP_CACHE=1/0 forces it on/off on any part.
if [[ "$SERIES" == "patches" ]]; then
  # Undo #2578 on old installs: the qualifying B60 run used 0.32, not 0.31.3.
  legacy="$ROOT/$SERIES/mlx-lm-prefill-keep-cache-b60.patch"
  if patch --dry-run --reverse --force --fuzz=0 -p1 -d "$SITE" < "$legacy" >/dev/null 2>&1; then
    patch --reverse --force --fuzz=0 -p1 -d "$SITE" "${no_backup[@]}" < "$legacy"
  fi
  apply mlx-lm-prefill-keep-cache.patch
else
  apply mlx-lm-prefill-keep-cache-b60.patch
fi
apply mlx-lm-nested-cachelist-uniform-quant.patch
apply mlx-lm-inkling2-prefill-tiling.patch
# Vulkan-native DFlash2 block-diffusion speculative drafter for Inkling-2
# (mlx_lm/models/inkling2/dflash2.py): fused context K/V + QKV + gate/up,
# 3 Vulkan-compatible mx.fast.metal_kernel dispatches with pure-MLX fallback,
# common-script DraftVocabulary, and fixed-block binary plain-decode gate.
apply mlx-lm-inkling2-dflash2.patch
apply mlx-lm-dflash2-tree.patch
# Ling-3.3-flash uses the Bailing KDA model delivered on the 0.32 line.
# Register the in-tree text decoder under the release's model_type.
if [[ "$SERIES" == "patches/mlx-lm-0.32" && -f "$SITE/mlx_lm/models/bailing_moe_v3.py" &&
      ! -e "$SITE/mlx_lm/models/bailing_moe_v3_vl/__init__.py" ]]; then
  LING_MODEL="$SITE/mlx_lm/models/bailing_moe_v3_vl.py"
  if [[ ! -e "$LING_MODEL" ]] || grep -q 'inclusionAI/Ling-3.3-flash (Bailing MoE V3.3)' "$LING_MODEL"; then
    copy_as "$ROOT/omarchy_mlx/ling33_csa.py" "$SITE/mlx_lm/models/ling33_csa.py"
    copy_as "$ROOT/omarchy_mlx/ling33-csa-license.txt" "$SITE/mlx_lm/models/ling33_csa.LICENSE"
    copy_as "$ROOT/omarchy_mlx/ling33.py" "$LING_MODEL"
  fi
fi
# Keep request policies shared between the two generator APIs.
copy_into_site "$SITE/mlx_lm" \
  "$ROOT/scripts/omarchy_maya.py" "$ROOT/scripts/omarchy_shortlist.py" \
  "$ROOT/scripts/omarchy_drafter.py" "$ROOT/scripts/omarchy_prefill_sdpa.py"
apply mlx-lm-maya.patch
# Direct and speculative prefill on the pinned 0.31.3 generator.
if [[ "$SERIES" == "patches" ]]; then
  apply mlx-lm-legacy-kv-prefill.patch
fi
# Opt-in GPU-resident suffix corpus, using the existing single-sequence verifier.
if [[ "$SERIES" == "patches/mlx-lm-0.32" ]]; then
  copy_into_site "$SITE/mlx_lm" "$ROOT/scripts/omarchy_suffix.py"
  apply mlx-lm-gpu-suffix.patch
fi
# Restore rotating caches when a verification crosses the window.
apply mlx-lm-sliding-verify.patch
# Expose converted layers to the prompt owner and switch formats on committed rows.
apply mlx-lm-spec-cache-replacements.patch
apply mlx-lm-spec-kv-boundary.patch
# Keep penalties aligned with the prompt after a cache hit or draft rejection.
apply mlx-lm-processor-history.patch
# Later patches also touch server.py and generate.py. Their presence alone
# cannot establish that the processor history changes landed on both files.
if ! patch --dry-run --directory="$SITE" --strip=1 --reverse --force --fuzz=0 \
    < "$ROOT/$SERIES/mlx-lm-processor-history.patch" >/dev/null 2>&1; then
  echo "error: incomplete mlx-lm-processor-history.patch; reinstall mlx-lm cleanly and rerun apply-mlx-lm-patches.sh" >&2
  exit 1
fi
# Track K compact KV (robbiemu/sufficient-work, MIT): asymmetric K10/V6
# per-channel affine tile seals, 128-row tiles at ~52% of dense BF16 with
# per-32-row Euclidean error bounds. --trackk-kv converts KVCache leaves on
# layers --trackk-start-layer and beyond; earlier layers stay dense BF16.
# Both 0.31.3 and 0.32 series.
apply mlx-lm-trackk-kv.patch
# Long-context batched serving (32K/4 fix): adds BatchQuantizedKVCache (Q4/Q8
# continuous batching with Qwen4 _omarchy_indexer preservation), auto-tiled
# dense & quantized prefill SDPA below Vulkan's 2 GiB maxStorageBufferRange,
# batch-aware chunked prefill sizing, and memory/token-bounded admission in
# BatchGenerator so excess 32K requests queue gracefully instead of failing
# the batch with generation_failed. 0.32 series only.
if [[ "$SERIES" == "patches/mlx-lm-0.32" ]]; then
  # Include the window cursor and quantization settings in 0.32 checkpoints.
  apply mlx-lm-rotating-quantized-state.patch
  apply mlx-lm-batch-kv-compress.patch
  apply mlx-lm-kv-precision-boundary.patch
  apply mlx-lm-immediate-kv.patch
else
  echo "batch-kv-compress: 0.32 series only; skipped on $SERIES"
fi
# PRO-KV (arXiv:2603.11090) pre-RoPE mean removal on the SealKV cache,
# opt-in via MLX_OMARCHY_SEALKV_PROKV=1: the cache removes one per-channel
# mean c as the rotated offset o_j = R_j c before quantizing keys (values
# keep block-mean subtraction) and adds it back at decode -- the fused
# Split-K kernel takes the score correction q . o through its existing
# mask bias slot, so no new kernel or shader is needed. Its hunks anchor
# on the post-SealKV cache.py and rope_utils.py -- neither file is touched
# by parameter-views, which must stay the last apply.
if [[ "$SERIES" == "patches/mlx-lm-0.32" ]]; then
  apply mlx-lm-sealkv-prokv.patch
  # The 0.32 prompt loop already has score and precision limits. Apply
  # the per-submission fence budget on top of those limits. Its hunks
  # land past the SealKV/ProKV cache edits, so it applies after them.
  apply mlx-lm-batch-prefill-cap.patch
else
  echo "sealkv-prokv: 0.32 series only; skipped on $SERIES"
fi
# Decode batched responses on the request thread (0.32 server API).
if [[ "$SERIES" == "patches/mlx-lm-0.32" ]]; then
  apply mlx-lm-server-consumer-detokenize.patch
  # Serve compressed sliding windows through the single-request decoder.
  apply mlx-lm-batch-rotating-kv.patch
fi
# Keep hidden rows empty on the affine attention fallback.
apply mlx-lm-affine-attention-mask.patch
# Reject tokenless input and publish the context only after batch insertion.
# The 0.32 detokenizer patch above needs the original context publication.
apply mlx-lm-request-admission.patch
apply mlx-lm-window-reference.patch

# Per-expert mixed-precision MoE banks (G25): a switch_mlp bank whose config
# entry or saved weight_bits vector carries per-expert bit widths loads as a
# padded QuantizedSwitchLinear bank and decodes through one quantized gather
# per distinct width. Applies after load-global-scale (its utils.py hunk
# anchors on the inferred-params predicate); no patch between load-global-scale
# and here touches switch_layers.py or utils.py. Applies immediately before
# parameter-views, which stays last: its hunks anchor on the final inkling2
# layers.py and, with looptopk after it, neither touches this patch's files.
apply mlx-lm-moe-mixed-experts.patch
# STQ-4 layers share the affine loader's predicate on both API lines.
apply mlx-lm-mixed-decode.patch

# Parameter views built once: BlockAttentionResidual reshaped its query and
# MessageInput sliced and squeezed its query row on every decode token, four
# graph nodes per loop visit on a value that never changes. The view is now kept
# until the parameter is replaced; training keeps the live op. The identity
# StopGradient on the routed indices (Experts, and the fast router's output) is
# dropped outside training: two graph nodes per MoE visit. Outputs are
# bit-identical. Applies last: its hunks anchor on the final layers.py.
apply mlx-lm-inkling2-parameter-views.patch

# LoopSpec draft/verify expert scheduling for the looped inkling2 (layers.py,
# config.py, model.py): a loop pass named in loop_config["loopspec"]
# ["draft_passes"] (default: pass 0, the LoopSpec Pass-1 draft) routes
# draft_top_k experts instead of num_experts_per_tok while the verification
# passes keep the full k. The L1 renormalization still scales to route_scale
# (8.0 on Inkling-2), so the draft keeps the verify path's expert mass. The
# pass index comes from the visit a _run_layers call serves (_LOOP_PASS),
# never from a cached routing result: every router call recomputes under the
# serving pass's own top_k, the anti-freeze guard against a loop-1 draft
# selection carried into loops 2-3. Off without a loopspec section; the
# draft is a proposal only - committed tokens always come from full-k
# passes, so greedy decode stays lossless. Applies after parameter-views:
# its anchors sit on the final layers.py.
apply mlx-lm-inkling2-looptopk.patch

# VRAM/RAM expert placement for MoE checkpoints (omarchy_mlx.moe_expert_placement):
# a switched projection can load as two QuantizedSwitchLinear banks placed by
# load order, so the hot experts of every layer take the device-local heap and
# the rest stay in system memory. A banked checkpoint keeps the ram banks in its
# last shards; load_model loads such a checkpoint in shard-name order. Plain
# checkpoints are untouched. Applies after moe-mixed-experts (shared hunks in
# switch_layers.py and the quantization predicate).
apply mlx-lm-moe-expert-banks.patch

# In-place per-request LoRA/DoRA adapter switching for mlx_lm.server: keep base
# weights resident, hold each adapter's low-rank pairs beside them, bind the
# requested adapter per request without reloading base weights, and restore the
# original unwrapped base layers for no-adapter requests (bit-identical to
# unadapted base). Loads mlx-lm and Hugging Face PEFT adapter directories.
# Applies to both 0.31.3 and 0.32 series; kill switch
# MLX_OMARCHY_INPLACE_ADAPTER_SWITCH=0.
python3 "$ROOT/scripts/patch-mlx-lm-adapter-switch.py" "$VENV"
mkdir -p "$SITE/omarchy_mlx"
copy_into_site "$SITE/omarchy_mlx" \
  "$ROOT/omarchy_mlx/__init__.py" "$ROOT/omarchy_mlx/kv_hot_cold.py" \
  "$ROOT/omarchy_mlx/prefix_kv.py"
apply mlx-lm-cold-prefix-kv.patch
# Both lines, after the 0.32 consumer patch has extended GenerationContext.
apply mlx-lm-server-disconnect.patch
# Every step succeeded: record the series and the mlx-lm version it was applied to (mlx-omarchy serve and the
# diag profiling harnesses, through scripts/mlx_patch_stamp.py, read this).
DIST_DIR="$(basename "$(ls -d "$SITE"/mlx_lm-*.dist-info 2>/dev/null | head -n 1)" .dist-info)"
if ! printf 'series=%s\nmlx_lm=%s\n' "$SERIES" "${DIST_DIR#mlx_lm-}" > "$RECORD_FILE" 2>/dev/null; then
  # A missing record is only acceptable when the directory itself is not
  # writable (a runner that only verifies the series). Anything else - a
  # full disk, immutable bits - must fail: serve and scripts/mlx_patch_stamp.py
  # read this record.
  if [[ ! -w "$SITE/mlx_lm" ]]; then
    echo "note: could not write $RECORD_FILE (read-only venv); series verified without a record" >&2
  else
    echo "error: could not write $RECORD_FILE although $SITE/mlx_lm is writable" >&2
    exit 1
  fi
fi
