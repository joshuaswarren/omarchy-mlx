#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "$ROOT/mlx.lock"

WORK_DIR="${MLX_OMARCHY_WORK_DIR:-$ROOT/.work}"
ARCHIVE="$WORK_DIR/mlx-$MLX_VERSION-$MLX_COMMIT.tar.gz"
SOURCE_DIR="$WORK_DIR/mlx"
mkdir -p "$WORK_DIR"

if [[ ! -f "$ARCHIVE" ]]; then
  curl --fail --location --retry 3 --retry-all-errors \
    --output "$ARCHIVE" "$MLX_ARCHIVE_URL"
fi
printf '%s  %s\n' "$MLX_ARCHIVE_SHA256" "$ARCHIVE" | sha256sum --check --status

STAGING_DIR="$(mktemp -d "$WORK_DIR/.mlx.XXXXXX")"
# Per-run list file: a fixed /tmp name is shared by every concurrent run on
# the host (and by other users' leftovers), so one run truncated another's list.
OVERLAY_LIST="$STAGING_DIR.overlay-files"
cleanup() {
  rm -rf "$STAGING_DIR" "$OVERLAY_LIST"
}
trap cleanup EXIT

tar --extract --gzip --file "$ARCHIVE" --strip-components=1 \
  --directory "$STAGING_DIR"

find "$ROOT/overlay" -type f -print0 > "$OVERLAY_LIST"
while IFS= read -r -d '' file; do
  relative="${file#"$ROOT/overlay/"}"
  if [[ -e "$STAGING_DIR/$relative" ]]; then
    echo "overlay path already exists upstream: $relative" >&2
    exit 1
  fi
done < "$OVERLAY_LIST"
rm -f "$OVERLAY_LIST"

# Copy modes and contents but NOT timestamps. `cp -a` preserved overlay
# mtimes, which silently dropped edits from builds: a freshly edited
# overlay file could land in the staging tree older than an existing
# object file, so ninja considered the object up to date and never
# recompiled it. That produced green suites testing code that was not in
# the binary, and cost several hours of misattributed failures on
# 2026-09-02. Staged files must always look newer than prior build output.
cp -r --preserve=mode "$ROOT/overlay/." "$STAGING_DIR/"
find "$STAGING_DIR" -newermt '@0' -exec touch {} +
python3 - "$ROOT/tools/kernel_recheck/sources" "$STAGING_DIR" <<'PY'
import hashlib
import sys
from pathlib import Path

source, staging = map(Path, sys.argv[1:])
# These are the bodies reviewed for the bounded Vulkan port. A corpus update
# must not silently add or change a body that the port will execute.
approved = {
    "cbq_gather_mm": "cca4774325d1d8712c12e7573b61d0d21c0c757fe7b13aaa3b5e2e6937a15ba8",
    "cbq_gather_mm_v2": "3ebe0518b0c56cc89fa8d965cd4ee8c65a8933cce34a64b42679f4807f1f1866",
    "cbq_gather_mm_v3": "e11a132336ba95a2b3cd0e2b49917d8e1da38cf455fa4d08a2a4f423fe362392",
    "cbq_gather_mm_v4": "3c485fab0e3a69619ec864f5f3cc6d8b2572de8e65aafcfc51f5f16ceeed7e0c",
    "cbq_gather_mm_v3_situ": "ba67a289405a7c9429e901d1610a248427e8a3926a156cf13a26ecc631a7d2fa",
    "cbq_gather_mm_v4_situ": "eddfb4ca8b75afed2b58a4c3aca2c93d40c56a371b2707d2767211eb788086e6",
    "cbq_gather_mm_glu": "98a09fba2bb8b84ae27f478c044d4dd95ed0f496fc17ecca7cab85192158c3ed",
    "cbq_grad_d": "6862fc437daabeb3c8761e25651452ad966e2eabdb48a7634688f3e66ed81afa",
    "cbq_grad_x": "b45ab8c9cb585cd605b25cc99d6a936df21377112bf3f15f5fae6afd8a5d0cb5",
}
rows = []
for name, digest in approved.items():
    body = (source / f"{name}.msl").read_bytes()
    if hashlib.sha256(body).hexdigest() != digest:
        sys.exit(f"prepare-mlx: CBQ port body changed: {name}")
    rows.append(f'constexpr std::string_view {name} = R"CBQ({body.decode("utf-8")})CBQ";\n')
(staging / "mlx/backend/omarchy/cbq_msl.inc").write_bytes("".join(rows).encode("utf-8"))

approved_bm32 = {
    "nemotron_bm32_steel_linear_nt": "59b7390f7dd41d6d0f3be72c6bd413e5a2268ba29ef0284cc1a4d8fa567fdee1",
}
rows = []
for name, digest in approved_bm32.items():
    body = (source / f"{name}.msl").read_bytes()
    if hashlib.sha256(body).hexdigest() != digest:
        sys.exit(f"prepare-mlx: BM32 port body changed: {name}")
    rows.append(f'constexpr std::string_view {name} = R"BM32({body.decode("utf-8")})BM32";\n')
(staging / "mlx/backend/omarchy/bm32_msl.inc").write_bytes("".join(rows).encode("utf-8"))

approved_ssm = {
    "ssm_kernel": "1792b241523f2f797bed2983209bab6ec5b904f79f4ec3736c8be7a3369f8e3d",
}
rows = []
for name, digest in approved_ssm.items():
    body = (source / f"{name}.msl").read_bytes()
    if hashlib.sha256(body).hexdigest() != digest:
        sys.exit(f"prepare-mlx: SSM port body changed: {name}")
    rows.append(f'constexpr std::string_view {name} = R"SSM({body.decode("utf-8")})SSM";\n')
(staging / "mlx/backend/omarchy/ssm_msl.inc").write_bytes("".join(rows).encode("utf-8"))
PY
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-build.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-no-silent-cpu-fallback.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-eager-fusion.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-rope-settle-tape.patch"
# rope_rms_norm: the attention q/k RMSNorm folded into the rope dispatch
# (bit-identical; the omarchy backend reproduces the fast RMSNorm reduction
# inside the rope kernel).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-rope-rms-norm.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-python-package.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-io-device.patch"
# io read batches: 32 MiB batches left every sub-32 MiB weight tensor read
# serial (~2.3 GB/s vs ~9-10.5 GB/s batched on the shared pread pool);
# 2 MiB batches parallelize the per-layer materialization reads.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-io-read-batches.patch"
# desc_use_count: lets the fused planner refuse to fold away a node that
# is still held outside the graph (RMSNorm -> RoPE fold).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-array-desc-use-count.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-export-dense-constants.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-linalg-gpu.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-python-buffer.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-shadow-export.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-gated-delta-mask.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-omarchy-quantize-errors.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-bool-mask-floor.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-omarchy-metal-kernel.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-gated-delta-raw-gates.patch"
# B > 1 GDN prefill: run the batch row by row through the B = 1 fused route
# (a batched call used to take the per-token composed fallback).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-gated-delta-prefill-rows.patch"
# mlx-lm gated-delta route for pip installs: import the wheel's
# mlx._omarchy_gdn_route hook at mlx.core init (no mlx-lm files patched).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-omarchy-gdn-pyinit-route.patch"
# mlx-lm Mamba-2 / Nemotron-H ssm_update decode route for pip installs:
# import mlx._omarchy_ssm_route at mlx.core init (no mlx-lm files patched).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-omarchy-ssm-pyinit-route.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-version-time.patch"
# GDN decode chain: fused RMSNorm+SwiGLU-gate and RMSNorm+scalar-mul
# fast primitives (FastNormGatedBF16 backend kernel).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-rms-norm-gated.patch"
# GDN decode chain: conv1d with the state concatenation folded into
# the read (GdnConvDecodeBF16 backend kernel).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-gdn-conv-decode.patch"
# Greedy vocab head (QmmVecGreedyBF16 backend kernel). The hunk sits far
# from the other patches' edits, but their insertions shift its line
# numbers, so this one is applied with fuzz 3 (context still verified).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=3 \
  < "$ROOT/patches/mlx-fast-greedy-argmax.patch"
# Symmetric-int8 matmul with runtime-quantized activations
# (fast::Int8Matmul; the TensorFold MiniMax-H3 W8A8 path). Composed
# fallback in fast.cpp, Vulkan kernel via shaders/int8_matmul.comp.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-int8-matmul.patch"
# W8A8 prefill-only shadow quant primitives (fast::QuantizeInt8Act,
# fast::GatherInt8Matmul) paired with Int8MatmulF32CoopDirectOp.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-w8a8-prefill.patch"
# Explicit Rademacher sign vector for fast::QuantizeInt8Act (match any
# published random-Hadamard rotation exactly; new RHT shader binding 3).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-int8-rht-explicit-signs.patch"
# Bonsai 1-bit / 2-bit affine decode kernels
# (fast::BonsaiQ1AffineQmv, fast::BonsaiQmvWide, fast::BonsaiQ1Dequantize):
# omarchy-native Vulkan equivalents of oMLX custom_kernels/bonsai. The
# 1-bit uint8 Bonsai pack is not addressable through the qmm_vec.comp
# uint32 word reader, so these are dedicated shaders
# (shaders/bonsai_qmv_q1.comp, shaders/bonsai_qmv_wide.comp,
# shaders/bonsai_dequant_q1.comp). Composed fallback in fast.cpp.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-bonsai-qmv.patch"
# EXL3 trellis decode: fast::Exl3Decode (M3a option-b decode primitive,
# shaders/exl3_decode.comp) plus the composed fast::exl3_moe MoE surface
# that the sushi mlx_exl3_moe C ABI binds (M3b).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-exl3-decode.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-exl3-moe.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-exl3-gemv-mr.patch"

# Backend-generic upstream fixes, applied in upstream first-parent order.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-view-offset.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-eval-cleanup-deadlock.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-shared-buffer-reshape-contiguity.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-view-last-axis-stride.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-view-contiguity-flags.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-multioptimizer-empty-group.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-as-strided-contiguity.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-aligned-array-pointer.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-vmap-scatter-axis.patch"
# logcumsumexp: promote integer/bool inputs to a float dtype before the
# scan. The integer scan accumulated logaddexp in integer arithmetic (a
# cumulative maximum) and the GPU had no integer kernel; every other
# log-space op promotes.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-logcumsumexp-float-promote.patch"
# CPU reductions over large arrays: widen offsets and sizes to int64 so a
# reduction past 2^31 elements reads the right rows.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-reduce-large-offsets.patch"
# Sort/argsort on transposed GPU views picked rows from the wrong input
# row: collapse_contiguous_dims kept a leading size-1 axis as its own
# collapsed dim, so a transposed view never collapsed to the contiguous
# sort kernel and the sort ran over the wrong stride plan (upstream
# #4366; shared backend/common part).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-sort-collapse-unsorted-axes.patch"
# vmap of an inverse real FFT to an odd length: the output length is not
# recoverable from the input shape, so carry an odd_out flag through the
# FFT primitive's vmap (upstream #4637).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fft-vmap-odd-irfft.patch"
# CPU compile cache: build under a unique temp name and rename into
# place, so concurrent processes never load a partly written lib*
# (upstream #4638).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-cpu-compile-cache-race.patch"
# Dynamic-slice start arrays: read the indices contiguously (upstream
# #4599 CPU part; the cuda/metal hunks are out of scope).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-slice-noncontig-start-cpu.patch"
# clip_grad_norm: sum float16 squares in float32 and cast after scaling,
# so fp16 overflow zeroes every gradient (upstream #4626).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-clip-grad-norm-fp16.patch"
# CPU quantized matmul: accumulate the scalar (non-SIMD) full-row and
# k-outer kernels in float32 instead of the activation dtype. A bfloat16
# accumulator drifts several percent from the f64 dequant reference at
# K=16384 while each group dot stays correct; the SIMD variants already
# accumulate Simd<float, S>.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-cpu-qmm-fp32-accum.patch"
# Pickle of a bfloat16 array passed strides = nullptr, so a non-contiguous
# (e.g. F-contiguous transposed) array unpickled with wrong strides
# (upstream #4649).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-pickle-bf16-strides.patch"
# Python -> mlx conversion narrowed through float for int64/bool/float64
# list and scalar targets: 2**24+1 lost its odd bit going to int32/int64,
# 1e-50 became False for bool, and int lists to float64 cast via float32
# (upstream #4656).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-python-dtype-narrowing.patch"
# Compile scalar merging merged a scalar that is also a compiled output:
# the output_map lookup then threw std::out_of_range (unordered_map::at)
# and compiling a function returning both a value and a constant scalar
# crashed (upstream #4658).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-compile-scalar-output.patch"
# The .npy loader read the header shape without validation: a negative or
# overflowing dim from an untrusted file computed a wild total size
# (upstream #4657).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-npy-shape-validate.patch"
# Integer floor_divide became one FloorDivide primitive instead of a
# Divide/Remainder/Subtract subgraph (upstream #4642); the omarchy backend
# implements FloorDivide::eval_gpu. Drop at the first pin at or past 2654664a3.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-floor-divide.patch"
# CPU comm primitives (AllReduce, AllGather, Recv, ReduceScatter): the queued
# ring task writes the output through a raw pointer, so hold the output
# until that task ran. A Depends-dropped all_gather output was unmapped
# under it (lb10: SIGSEGV in RingGroup::all_gather_impl).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-cpu-distributed-hold-output.patch"

# Fused GDN decode conv + gated-delta step (fast::gdn_conv_delta_update,
# MLX_OMARCHY_GDN_CONV_DELTA, default off). Last in the series: it is written
# against the fully patched fast.h / fast.cpp.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-gdn-conv-delta.patch"
# Fused Inkling-2 decode glue primitives (Track A).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-inkling-glue.patch"
# Track A Wave 3: L=1..16 MTP verify SDPA+conv+mask, coalesced Sg32, depth_attention_norm.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-inkling-wave3.patch"
# Track A Wave 4: fused RelLogits+RelMask (-48) and MessageGate pre-norm+down_proj (-96).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-inkling-wave4.patch"
# Single-dispatch affine-q8 KV online decode SDPA with optional additive mask
# and attention sinks (fast::QuantizedSdpaDecode, shaders/sdpa_decode_online_q8.comp).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-quantized-sdpa-decode.patch"
# Scalar loads publish synchronously: the evaluator fences cross-stream
# consumers immediately after Load::eval_cpu returns, and a deferred I/O
# read leaves that fence lying about the bytes (issue 537: a scalar copy
# host-read the constant before the I/O worker wrote it).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-load-scalar-publish.patch"
# Focused regression test for the scalar-load publication contract (issue
# 537): a scalar constant import graph consumed on a GPU stream must read
# the loaded bytes, not a stale word, across repeated runs.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-scalar-load-publish-test.patch"
# Inkling-2 prefill attention with in-kernel relative bias and sinks
# (fast::inkling_relative_attention, shaders/inkling_rel_attention_prefill_coopmat16.comp).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-inkling-relattn.patch"
# Fused Ergo MoE expert-combine and DecoderLayer residual-norm primitives
# (fast::ergo_moe_combine, fast::ergo_post_res_norm).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-ergo-fusion.patch"
# Fused 2-pass zero-logits-write 4-bit/group-64 affine quantized GEMV + top-1 argmax
# (fast::qmm_q4_top1, shaders/qmm_vec_q4_top1.comp + qmm_vec_q4_top1_merge.comp).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-qmm-q4-top1.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-compile-passthrough-omarchy.patch"
# indexed_attention: decode attention over a selected K/V row list (Qwen4
# sparse attention); the omarchy backend reads the index list inside the
# decode shader (sdpa_decode_indexed.comp).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-indexed-attention.patch"
# indexer_scores + indexer_expand: Qwen4 sparse-attention indexer block
# scoring and top-k pick expansion; the omarchy backend runs
# indexer_score.comp and indexer_expand.comp.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-indexer-select.patch"
# M6 SME2 + LUTv2 bf16 q4 quantized matmul: try-gate inside
# _qmm_dispatch_transpose (bf16 + 4-bit + transposed, runtime HWCAP2 +
# SVL check) plus the cpu CMake source/march wiring. sme_qmm.cpp is the
# +nosve TU; the #else stub keeps non-SME builds linkable.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-cpu-sme-qmm.patch"
# quantize() idempotent on already-quantized modules: a quantization-config
# entry naming a module that is already quantized (e.g. a SwitchLinear that
# sanitize() pre-quantized into QuantizedSwitchLinear) no longer raises.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-quantize-idempotent.patch"
# Step-timeline diagnostic spans on the eval driver: tape build, fusion
# scope plan, and per-iteration cost. Env-gated, ~zero cost when off.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-omarchy-step-timeline-spans.patch"
# Greedy-argmax high-bits repack (fast::GreedyHighBits; one-dispatch
# packed-weight bit-plane build, shaders/greedy_high_bits.comp). Composed
# fallback in fast.cpp mirrors the chunked generate.py pack. Last in the
# series: its context lines span edits from the earlier fast.* patches.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-greedy-high-bits.patch"
# ring data sockets: MSG_NOSIGNAL writes (a dead peer returns EPIPE instead
# of killing the process with SIGPIPE), EINTR/EWOULDBLOCK no longer count as
# connection errors, idle waits poll the socket instead of spinning, and the
# sockets get keepalive plus larger kernel buffers for high-latency links.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-ring-peer-loss.patch"
# Fused non-greedy categorical sampling (fast::CategoricalGumbelArgmax;
# gumbel draw + add + argmax in one chunk kernel + ArgReduceCombine).
# Last: its fast.* context lines span edits from the earlier fast.* patches.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-categorical.patch"

# Fused Qwen4 hyper-connection mixer (fast::hc_residual_mix). Last in the
# series: written against the fully patched fast.h / fast.cpp /
# fast_primitives.h / python/src/fast.cpp. The omarchy eval and the two
# fused kernels live in overlay/.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-hc-residual-mix.patch"

# Fused hyper-connection inject (fast::hc_inject). Also last-in-series:
# written against the hc_residual_mix additions above; the omarchy eval
# and the kernel live in overlay/.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-hc-inject.patch"

# Composed GDN loops: order each token's output before the next update so
# one [B,H,Dv,Dk] state is live instead of T (G18G composes every GDN call;
# Qwen3.5 batch8 prefill held ~8 GiB per layer and failed GEM_CREATE).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-gated-delta-fallback-order.patch"
# GatedDeltaUpdate::use_fallback gains a raw_gates trailing arg so the
# raw-gates decode call site can be admitted on chips (G18G) whose fused
# forward family still composes. Other backends take the unused param.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-gated-delta-raw-fallback.patch"

# Fused shared-expert gated residual (fast::moe_shared_residual). Same
# last-in-series position: written against the hc_inject additions above;
# the omarchy eval and the kernel live in overlay/.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-moe-shared-residual.patch"

# InklingQkvrNorm with the decode K and V short convolutions folded in
# (fast::inkling_qkvr_conv_norm). Same last-in-series position: written
# against the additions above; the omarchy eval and the kernel live in overlay/.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-inkling-kv-conv-norm.patch"

# Per-group weight scales for the symmetric-int8 ops (fast::int8_matmul and
# fast::gather_int8_matmul take wscale [N] or [N, K / group], [E, N] or
# [E, N, K / group]; the same group splits weight and activation scales).
# Validation, the composed-fallback swiglu width fix, and the wscale_groups
# primitive state; the shaders ride the overlay. Last in the series: written
# against the tree after greedy_high_bits inserts ahead of Int8Matmul.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-int8-wscale-groups.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-export-omarchy-gdn.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-export-imported-fn-shapes.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-import-collapse-identity-broadcast.patch"
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-dsu-omarchy-eval.patch"
# import_replay: ImportedFunction::operator() consults the omarchy
# PendingNode replay cache (M4 Arm 2) before compile_replace.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-export-import-replay.patch"

# CUDA Quantize::eval_gpu materialized the input only when it was neither
# row- nor col-contiguous, so a transposed (col-contiguous) weight view
# passed through and the linear quantize kernel packed the underlying
# buffer instead of the view's elements. Match the dequantize branch and
# the Metal backend: require row-contiguous.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-cuda-quantize-strided-input.patch"

# InklingRelLogitsMask on raw relative states with the rel-head norm folded in
# (fast::inkling_rel_logits_mask_norm), so the mask does not wait for
# InklingQkvrConvNorm. Written against the tree above; the omarchy eval and
# the kernel live in overlay/.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-inkling-relmask-norm.patch"

# One Inkling sliding-attention decode token from its raw projections
# (fast::inkling_conv_sdpa_decode): the head norm, K/V conv, rel-logits mask,
# decode SDPA and gate in one dispatch that waits only for the projection.
# Last in the series; the omarchy eval and the kernel live in overlay/.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-inkling-conv-sdpa.patch"

# KVarN K4V2 decode SDPA (fast::KvarnSdpaDecode,
# shaders/sdpa_decode_kvarn_k4v2.comp): online-softmax attention over
# packed dual-axis-normalized tiles with in-kernel FWHT q-rotate and
# output un-rotate. Last in the series: written against the fully
# patched fast.h / fast.cpp / no_gpu primitives.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-kvarn-sdpa-decode.patch"

# SealKV Phase 2 (arXiv:2612.02036): fused quantized decode/verify SDPA
# with per-channel sealed-block mean offsets and inline raw BF16 tail.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-sealkv-sdpa-decode.patch"
# Per-stream GPU load balancing (upstream ml-explore/mlx#5133 APIs:
# set_stream_budget, clear_stream_budget, reset_stream_budget,
# get_stream_usage) backed natively by Omarchy Vulkan timestamp queries.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-stream-budget.patch"

# Two-segment decode SDPA (mx.fast.scaled_dot_product_attention_two_segment):
# shared-prefix + private-tail KV where each segment runs its own split-K
# pass-1 into one scratch and never materializes the concat. The SEG pass-1
# build, the two-segment eval dispatch and the tests live in overlay/.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-sdpa-twoseg.patch"
# SealKV Phase 3 (arXiv:2612.02036): fused GPU block sealing (block mean +
# 4-bit offset quant + residual sub + affine Q2/Q4/Q8 quantization).
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-sealkv-seal-blocks.patch"
# Wide second-chance reuse for the omarchy allocator: the strict
# 2x/2-page reuse window misses on tensors that grow a row per decode
# token, turning every miss into a vkAllocateMemory/vkFreeMemory ioctl
# pair (~25K ioctls/token measured on RTX 5060 Ti). Any covering block
# may serve instead. Method added to backend/common/buffer_cache.h, used
# only by the omarchy allocator.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-buffer-cache-wide-reuse.patch"
# Tape-walk hoists: cache the memory limit for the eval loop and skip the
# redundant open_streams set insert on single-stream tapes. Host-only; the
# loop body and per-node semantics are unchanged.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-tape-walk-hoist.patch"
# Inkling MessageGate pre-down on a prefill step (N >= 64 rows): a part that
# measures the fused kernel faster (G17C) keeps the op instead of the
# decomposed pre + GEMM. fast::InklingMessageGatePreDown::prefill_fused_part
# is the per-part switch; the omarchy backend defines it, no_gpu returns false.
patch --directory="$STAGING_DIR" --strip=1 --forward --fuzz=0 \
  < "$ROOT/patches/mlx-fast-inkling-predown-prefill.patch"

# Source stamp for test provenance lines: the staged tree is not a git
# checkout, so a direct CMake test build cannot name the commit it tests.
source_commit="$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
if [[ "$source_commit" != unknown ]] && ! git -C "$ROOT" diff --quiet HEAD -- 2>/dev/null; then
  source_commit+="-dirty"
fi
printf '#pragma once\n#define MLX_OMARCHY_SOURCE_COMMIT "%s"\n' "$source_commit" \
  > "$STAGING_DIR/tests/omarchy/source_commit.h"

rm -rf "$SOURCE_DIR"
mv "$STAGING_DIR" "$SOURCE_DIR"
trap - EXIT
printf '%s\n' "$SOURCE_DIR"

python3 - "$SOURCE_DIR" <<'PY'
import re
import sys
from pathlib import Path

source = Path(sys.argv[1])
header = (source / "mlx/fast.h").read_text()
bindings = (source / "python/src/fast.cpp").read_text()
refs = set(re.findall(r"&\s*(?:mx::)?fast::([A-Za-z_]\w*)|(?:mx::)?fast::([A-Za-z_]\w*)\s*\(", bindings))
names = {name for pair in refs for name in pair if name}
missing = sorted(name for name in names if not re.search(r"MLX_API\s+(?:array|std::vector<array>|CustomKernelFunction)\s+" + re.escape(name) + r"\s*\(", header))
if missing:
    print("prepare-mlx: missing mlx/fast.h declarations for: " + ", ".join(missing), file=sys.stderr)
    raise SystemExit(1)
print("prepare-mlx: Python fast bindings have matching mlx/fast.h declarations")
PY
