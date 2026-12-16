# Install mlx-omarchy

mlx-omarchy is MLX with the Omarchy Vulkan backend. The distribution name
is `mlx-omarchy`. The Python module is `mlx`.

## Supported target

Apple-silicon Honeykrisp GPUs are the supported target. The wheel builds on
Linux only.

The repository installer, `install.sh`, exposes `mlx-omarchy-info` in
`~/.local/bin`. It launches the native capability reporter from the
installed wheel. Uninstall removes the launcher. Command presence records
installation. It does not record a working GPU or qualified ANE support.
The reporter also prints ANE visibility: FDT `apple,*-ane` compatible,
`/dev/accel/accel0`, and the `ane` module. It also prints Core ML
frontend/cache presence. GPU smoke always runs. ANE smoke runs only when
`/dev/accel/accel0` exists. It refuses the install if that node is present
without a matching FDT node and loaded module. The installer does not
install `kmod-ane`.

Every wheel also installs `mlx-omarchy-coreml` and `mlx-omarchy-parakeet`
launchers beside it. The Core ML runtime modules sit under
`site-packages/mlx/coreml/`. aarch64 wheels also ship the Parakeet
ANE runtime. That is the standalone `mlx-omarchy-ane-worker` (fd-protocol
serve CLI) in `mlx/bin/`. It also covers the pinned island bundles, strict
`libane-strict.so`, and hash pin manifest under
`mlx/share/mlx-omarchy/parakeet-1/`. Other architectures install the CLIs
without the arm64 payloads. The Parakeet product surface (`download`,
`verify`, `transcribe`) is documented in
[docs/parakeet.md](parakeet.md#installed-product-wheel).

Two fixes shipped in v0.7.17 (`receipts/2026-10-02-parakeet-deps`,
`receipts/2026-10-02-libane-pin`; installs from v0.7.17 or later carry
both):

- `mlx-omarchy-parakeet transcribe` runs on an installed system without
  manual pip installs. The pre-fix launcher carried a source-tree shebang.
  It had no staged venv launcher. So it resolved the system `python3` and
  failed with missing `numpy` / `google.protobuf`. The venv contained both.
  On an installed 0.7.x system built before the fix, run the CLI through
  its owning interpreter:
  `/usr/lib/omarchy-mlx/venv/bin/python .../mlx/bin/mlx-omarchy-parakeet transcribe`.
  The packaging recipe's `check()` now imports the transcribe deps. A
  broken venv then fails at build time.
- The whole-encoder share tree is seal-verified. The v0.7.14 aarch64
  wheel's 11 pinned files (libane, pin json, bundles) match
  `parakeet-runtime-pin.json` with no mismatches. A seal mismatch now
  reports the parsed mismatch by name instead of a raw traceback
  (`scripts/verify_runtime_assets.py`).

## Development override

`MLX_OMARCHY_ALLOW_NON_APPLE=1` allows a desktop or software Vulkan driver
on a development machine. An example is llvmpipe. Do not set it on a
supported machine. Receipts from a development run must record that the
device is a development device, not Honeykrisp.

`mx.compile` passes through to the eager graph on this backend. A
Compiled tape replays through a recording interpreter with no codegen
fusion and blocks EagerFusionScope at its boundary, so the uncompiled
graph is faster on chained pointwise graphs (15.5 percent at 64 chained
calls per eval on an M5 Max); one isolated compiled call per eval is
about 20 percent slower. `MLX_OMARCHY_ENABLE_COMPILE=1` opts back into
tracing for diagnostics; imported or hand-built Compiled primitives
still evaluate through the interpreter. `MLX_DISABLE_COMPILE` changes
nothing here because passthrough is already the default.

Development builds use tiled quantized prefill by default. Set
`MLX_OMARCHY_QMM_TILE=0` to compare with the untiled path. Single-row
decode still uses GEMV. This change is not in the v0.3.5 wheels. The
experimental `MLX_OMARCHY_ROPE_BF16_DIRECT` flag remains off, and
`MLX_OMARCHY_SDPA_BF16_FAST` remains off on devices that advertise the
f32 cooperative-matrix shape (it defaults on elsewhere for prefill-shaped
calls, where no faster composed route exists; single-query decode keeps
its fused route). Both changed generated token
IDs on M1. The hardware gate receipt for that A/B is not in this checkout.

Elementwise chains in the eval graph, including exact eager SwiGLU
graphs (`gate * sigmoid(gate) * up`), fuse into one dispatch by default.
Chains inside an opted-in Compiled tape use the same machinery. The
eager path and compiled-tape chains support f32, f16, and bf16. Rounding
is per instruction, to the storage dtype. Results are bit-exact against
the per-node path (measured 2026-09-18). Set `MLX_OMARCHY_FUSED_CHAIN=0`
to use the per-node path for every dtype.

Eager single-row 4-bit/group-64 quantized projections read one x
(q/k/v, gate/up). They dispatch as one multi-weight GEMV. The bias or residual
`Add` that is a projection's only consumer folds into that GEMV's store. A
Qwen2 decode layer drops from 22 dispatches to 14. Every array stays
materialized. Every value stays bit-identical to the per-node path. Eager
dense BF16 decode projections that share one evaluated input (q/k/v or
gate/up) dispatch as one grouped GEMV. Each output accumulates on its own.
This is also bit-identical to the per-node path. Set
`MLX_OMARCHY_FUSED_GEMV=0` to keep either grouping on the per-node path.
`MLX_OMARCHY_FUSED_CHAIN=0` disables it too.

Dispatches record dependency-gated barriers by default. The encoder tracks
per open batch which buffer ranges were read or written since the last
barrier. It records one barrier only when a dispatch, copy, or fill
overlaps an unsynced range. `MLX_OMARCHY_GATED_BARRIERS=0` restores the
historic unconditional pre+post barriers. Each recorded submission ends
with a device-to-host visibility barrier before its completion signal.
Waiting and invalidating host caches do not replace that memory-domain
transfer. The mode became the default on 2026-09-29. The gate was an
8-pair interleaved battery of the full 10-prompt x 10-pass contract on the
M1 Max. It ran 16 runs on the dependency-tracked Honeykrisp driver. The
ordered records digest was identical (`dbf70497`), with +2.9% decode.
Other SoCs should re-run their own digest gate. Skip and emit counts appear
in the GPU profile and in the runtime-test trace counters.

Wave scheduling is scheduling only, and results are bit-identical.
`MLX_OMARCHY_WAVE_SCHED=1` buffers the open batch's dispatches, copies, and
fills. It does not record them in tape order. At submit it records them in
greedy earliest-wave order. Each wave takes one full dependency barrier.
Tape order is preserved within a wave. A node joins the current wave only
when it has no RAW/WAW/WAR overlap with any earlier node. Ranges are exact
byte ranges. The read/write split comes from SPIR-V reflection. Hazards stay
ordered exactly as in tape order, so outputs are unchanged. Hazard-free
nodes run concurrently. They no longer serialize behind barriers their
tape neighbors induced. Requires gated barriers. On by default on the
Apple M4 Pro (G16S). Off by default on other parts.
`MLX_OMARCHY_WAVE_SCHED=0` restores tape order on the M4 Pro; `=1`
forces it on any part. On the M4 Pro, with the Mesa changes in
aurora-silicon/mesa#353 and #343, Qwen3-8B decode is +1.4% (wave) and
+2.7% (both); tokens stay identical. See
receipts/2026-11-15-m4-pro-wave-sched.

Submit batching is scheduling only, and results are bit-identical. The open
batch is submitted at 4096 nodes or at the byte budget.
`MLX_OMARCHY_BATCH_NODES=<n>` overrides the node budget.
`MLX_OMARCHY_BATCH_FIRST=<n>` submits the first batch of each graph after n
nodes. The GPU then starts while the host is still recording the rest of a
long graph. Host record time is otherwise fully exposed in synchronous
paths. That is about 45 us per dispatch on the M1. The value is read at
every graph start. The mlx-lm patch `mlx-lm-ttft-early-submit.patch` sets
it to 128. That applies only around prompt processing and the first token
of `generate_step`. Pipelined decode keeps one submit per token. A constant
early first batch cost decode about 1%.
`MLX_OMARCHY_NO_TTFT_EARLY_SUBMIT=1` disables the patch's behavior.
Measured on a 13-inch M1 (T8103): Qwen3.8-2B protocol TTFT 0.1844 -> 0.1590 s (-13.8%),
decode64 41.48 tok/s, digests unchanged.

Chained replay (`ImportedFunction::call_chain`) uses the same budgets.
Replayed copies count toward the node and work budgets. `call_chain`
checks the open batch after each copy and submits it when a budget is
reached. The GPU then starts on the recorded copies while the host records
the rest. `MLX_OMARCHY_CHAIN_KICK=<n>` also submits after every n copies.
`MLX_OMARCHY_CHAIN_KICK=0` keeps all copies in one submission. A chain
whose patches read an index input shared by all copies is never split, at
any setting. Scheduling only: each submission waits on the previous one,
and the order proof is `kick_order` in `proofs/Replay.lean`.
Measured on a 14-inch M2 Max (G14C): Qwen3.8-2B-4bit, 8 copies per call,
7.484 -> 7.368 ms per chained token (-1.5%), token ids unchanged
(`receipts/2026-12-15-chain-kick-abba.md`).

Per-submission GPU-time cap (issue #19). One queue submission holds the GPU
until it finishes. The desktop compositor only gets the queue between
submissions. So a ~78 ms submission hitches the desktop for about nine
frames at 120 Hz. Submissions of 2-6 ms stay smooth, at the same GPU busy
fraction (reporter's OpenGL measurement). `MLX_OMARCHY_BATCH_WORK=<groups>`
bounds each submission to an estimated GPU cost. The open batch is submitted
once its summed dispatch work-group counts reach the budget. The default is
a per-board table (`receipts/2026-10-02-submission-cap-19`,
`receipts/2026-10-12-submission-cap-calibration`,
`receipts/2026-10-20-g13g-batch-work-8000`,
`receipts/2026-11-13-batch-work-g13s-g14g-g16s-g17p`,
`receipts/2026-11-13-g18g-batch-work`,
`receipts/2026-11-15-m4-pro-g16s-batch-work`): per-group GPU cost
differs by an order of magnitude across the M1 family, so one global count
cannot land every chip in the 2-6 ms band. A 4B decode step then splits
into ~2-6 ms submissions. A single dispatch larger than the budget still
runs whole. Splitting happens between dispatches. Copies/fills ride the
node and byte budgets. `MLX_OMARCHY_BATCH_WORK=0` disables the cap
(headless boxes). Boards with no calibrated row take 5000 (shortest
submissions measured to stay in the band). The M1 Pro (G13S), M2 (G14G)
and A18 Pro (G17P) rows
(`receipts/2026-11-13-batch-work-g13s-g14g-g16s-g17p`) are each the largest
swept budget that keeps the Qwen3-4B submission p50 in the 2-6 ms band and
its p99 at or under ~40 ms, half the ~78 ms stutter threshold, so the tail
stays clear of a desktop hitch and not only the median does. The older rows
were picked on p50 before that rule, and the M4 Pro row has its own tail
data (below). The 13-inch M1 row is 8000: on
that board 8000 gives p50 3.0 ms (Qwen3.8-2B) and 4.6 ms (Qwen3-4B) and
decodes 2.4 % faster than 5000. The M1 Pro row is 10000, the M2 row 8000
and the A18 Pro row 5000 (= the fallback). On the M1 Pro, 10000 against
the old 5000 default decodes Qwen3.8-2B at 71.7 tok/s against 61.0 and
Qwen3-4B at 37.5 against 31.1, with the same tokens, at 4B submission p99
36.2 ms and max 43.2 ms (a 20000 pick reached p99 72.3 ms, max 86.0, at
the stutter). On the M2, 8000 decodes +2.7 % on both models at 4B
submission p99 37.9 ms (10000 reached 48.3 ms). These three rows were
measured with the system Borealis Mesa (be147e3625 on the M1 Pro and M2,
c208afc352 on the A18 Pro) on a 16-core M1 Pro, an 8-core M2 and the
5-core A18 Pro. Per-group cost depends on the driver and the core count, so
another driver build or a smaller part of the same board can land
elsewhere in the band. The M4 Pro (G16S) row is 15000: with its 2x4 decode
Qmm geometry, 5000 split a Qwen3-8B token into about 48 submissions. 15000 decodes 8 to
18 % faster on three models with identical greedy ids, and its release-build submission
tail (DRM scheduler timestamps) matches 5000: Qwen3-4B p99 27.8 ms against 27.2 ms, no
submission near 78 ms (`receipts/2026-11-15-m4-pro-g16s-batch-work`). The M3 Pro
(G15S) row is 15000, measured on the 14-core GPU: decode +5 to +7 % on
Qwen3.8-2B and Qwen3-4B with identical greedy ids, Qwen3-4B decode submissions
p50 3.98 ms, and a Qwen3-4B tail that matches 5000 (p99 45.2 ms against 44.8 ms;
`receipts/2026-11-22-m3-pro-g15s-batch-work`). The M4 (G16G) row is 60000,
measured on a MacBook Pro M4 with the system Mesa: time per token is linear in
the submission count (19.52 ms + 0.238 ms per submission), so 60000 takes
Qwen3.5 2B from 34 to 4 submissions per token (+35 % decode, identical greedy
ids) while a decode submission stays near 4.9 ms of GPU time and no submission
reaches 18.5 ms (`receipts/2026-11-24-m4-g16g-batch-work`). Scheduling only: every submission
already waits on the stream's previous completion. Splitting preserves
order, and results are bit-identical (greedy ids digests identical in every
A/B pair; `receipts/2026-10-02-submission-cap-19`). Measured on the M2 Max
at 40000 (the table value before 2026-11-13; the G14C row is now 200000,
`receipts/2026-11-24-g14c-batch-work-200000`, which keeps a whole 9B decode
step in one submission; the 100000 row it replaced is
`receipts/2026-11-13-g14c-batch-work`: decode +0.5 % on 4B, +0.9 % on 2B, +1.4 %
on 9B against 40000): a 4B decode step drops from p50 20.9 ms to 5.6 ms per
submission (decode tok/s −0.15 %). The 9B drops from 49.6 ms to 4.4 ms
(+6 % decode).
Honest limit: frame pacing was not measured on a real logged-in compositor.
None was available. The evidence is submission-length histograms. There is
also a 60 Hz tiny-submit probe whose worst host latency was 2.7 ms even
with the cap off on the idle M2.

Queue priority (issue #19, where the driver supports it). Say the device
lists `VK_EXT_global_priority` and the compute queue family reports the
requested priority. The backend then chains `LOW` into the queue. Desktop
work wins arbitration between MLX submissions. Otherwise the default
priority is kept silently. `MLX_OMARCHY_QUEUE_PRIORITY=medium` requests
MEDIUM instead. `off`, `default`, or `0` keeps the unchained queue.
Measured exposure: Honeykrisp lists `VK_EXT_global_priority` rev 2 on the
M2 Max (T6021) and M1 Max (T6001).

GPU-memory heap default (`HK_SYSMEM`). Honeykrisp sizes its GPU heap at 50%
of MemTotal (mesa `heap_memory_percent` 0.5). It fails every allocation
past it. On 32 GB+ hosts this strands half the RAM. On the 62 GB M1 Max,
the stock heap (31.18 GiB) rejects Qwen3-32B-8bit's 34.8 GB of weights
outright. MLX processes therefore set the heap themselves before Vulkan
loads. The formula is `max(50% of MemTotal, MemTotal − 16 GiB)`. Round the
result down to 1 MiB. Clamp it to 62 GiB. The clamp follows the per-process GPU
virtual-address window (~64 GiB). The 2026-10-05 heap-budget probe
committed 63 GiB before the 64th allocation failed to map, so a larger heap
cannot be used. On the 14-inch M2 Max (96 GB) the 62 GiB heap loads
gpt-oss-120b-MXFP4-Q4 (58.05 GiB of weights) in 16.9 s and decodes 16 tokens
in 7.22 s (2026-11-11). The default MLX memory limit and gc ceiling both equal
the heap, whatever its source (the default above, `HK_SYSMEM` or a drirc
value), so a model whose resident weights and working set stay under the
heap does not have its buffer cache cleared or trimmed on every
allocation. On MemTotal ≤ 32 GiB the formula
never beats the 50% default. Those hosts, 16 GB machines included, keep
the stock heap byte-for-byte. An explicit `HK_SYSMEM` (absolute bytes, as before) still
wins. So does a `heap_memory_percent` set in a drirc file (`$DRIRC_CONFIGDIR`,
`drirc.d`, `/etc/drirc`, `~/.drirc`). The default is applied only when
neither is present. It applies only inside MLX processes. Every other
Vulkan application keeps the 50% heap.

Kernel limit. The `aurora` kernel driver refuses a GPU buffer once one process
holds its per-client limit. The `client_limit` line of the `gpu_memory` sysfs
file reports it, and MLX reads it from `/sys/class/drm/renderD*/device/gpu_memory`
before Vulkan loads. A heap above that limit promises memory the kernel does
not give: on the 14-inch M2 Max (96 GiB) with the kernel default of 50% of
RAM the limit is 47.1 GiB, and a heap above it made the allocation
fail near 47 GiB. The default heap is therefore the smaller of the formula
above and the kernel limit, rounded down to 1 MiB. A kernel that sets the
limit above the formula leaves the formula unchanged. A kernel without the
file, and a host whose limit is the stock 50% (16 GB machines), keep the
stock heap byte-for-byte. An explicit `HK_SYSMEM` or a drirc value still wins
even when it is above the kernel limit. In that case MLX prints one
`[omarchy] warning:` line at device creation. It names the heap and the kernel
limit, so the allocation failure that follows has a stated cause.

Serving placement (`MLX_OMARCHY_UCLAMP_MIN`, default 1024). The serve
raises `uclamp_min` on its startup thread. It uses an unprivileged
`sched_setattr` call. Every serving thread then inherits the scheduler's
P-cluster boost hint under the stock `schedutil` governor. First-token
latency recovers most of the performance-governor gain. No governor is
touched, and root is not needed. Mechanism: the submit thread otherwise
lands on the E cluster. It pays the frequency ramp at request start (see
`receipts/2026-10-02-perf-hold`). `MLX_OMARCHY_UCLAMP_MIN=0` disables. A
value from 1 to 1024 sets the clamp; any other value disables it. Some
kernels refuse the call (`EPERM`/`EINVAL`, for example hosts without
uclamp support). The serve
then logs one stderr line and serves unchanged. Measured A/B on both Macs
with the published v0.7.14 wheel. Prefill gained +1.0 to 2.3 % by route.
First-token rate gained +0.3 to 2.7 %.
Decode was unchanged for the 2B model in that A/B, and greedy digests were identical
everywhere. Decode depends on the model. On the 13-inch M1 under `schedutil`,
gemma-4-E4B decodes at 10.6 tok/s without the clamp and 15.3 tok/s with it.
Qwen3.5-9B was flat on the 13-inch and on the M2 Max. The clamp reaches decode
when the calling thread is clamped, before or after the imports (receipt:
`receipts/2026-10-17-uclamp-placement`). The
power-profiles-daemon route this replaces cannot work on Apple Silicon.
ppd 0.30 offers only placeholder profiles (no `performance`). Holds are
polkit-gated to seat-active sessions. A successful hold moves no governor.
So the in-process clamp is the supported route. A narrow sudoers+helper
governor flip remains the documented fallback for a kernel that refuses
`sched_setattr` (`receipts/2026-10-02-perf-hold`). The payoff is
conditional on the P cluster's idle state. An independent 13-inch M1 run against an idle-decayed cluster measured pf512 first-token 0.1424 to 0.1303 s (−8.7 %), first-token rate +10.5 %, exact digests (addendum in `receipts/2026-10-17-uclamp-placement`).

Library clamp (`MLX_OMARCHY_CPU_UCLAMP`, default on). The serve clamp above
covers only the threads the serve starts. A caller that does not clamp, such
as a plain Python script or `bench_decode.py` with `MLX_OMARCHY_UCLAMP_MIN=0`,
decoded on unclamped submit threads. The wheel now sets `uclamp_min` 1024 on
the threads that submit GPU work, once per thread, with the same unprivileged
`sched_setattr` call, and ignores a refusal. It reads the thread's clamp
first and leaves it alone when the caller already set a floor (`util_min`
above 0) or a cap (`util_max` below 1024), so `MLX_OMARCHY_UCLAMP_MIN=512`
stays 512. The clamp also lands on the first thread that reaches the backend
(for example an application's main thread at `import mlx.core`, through
device initialization), and every thread that thread creates afterwards
inherits it. `MLX_OMARCHY_UCLAMP_MIN=0` turns off only the serve and bench
clamp; `MLX_OMARCHY_CPU_UCLAMP=0` turns off the library's. Measured with `MLX_OMARCHY_UCLAMP_MIN=0` in both arms, so only
this switch differed (decode of 127 tokens, two runs per arm, digests
identical between arms, no GPU timeouts). Each thread's `util_min` was read
back to confirm the clamp. On an M6 Mac mini under `schedutil`, Qwen3.8-2B
4-bit decoded at 2.88 and 2.90 tok/s with the clamp and 2.02 and 2.01 without
(+43 %), and Qwen3-4B 4-bit at 4.46 and 4.52 against 3.45 and 3.45 (+30 %).
On the 13-inch M1, run under the `performance` governor here (the serve-clamp
A/B above ran it under `schedutil`), the 2B model gained 3.8 %
(29.52 and 29.34 against 28.41 and 28.30) and the 4B model measured -1.9 % on
the mean, within noise at two runs per arm (22.92 and 22.11 against 22.98 and
22.94). On the 14-inch M2 Max under `schedutil` both models were flat within
run noise (2B 76.14 and 75.08 against 76.21 and 75.23, 4B +0.9 % on the mean:
73.59 and 72.35 against 72.43 and 72.18). The clamp matters
where the cluster idles low between submits; it does not change results.

## Build the wheel

1. Install the build tools: Python 3.10 or newer with `venv`, `cmake` 3.25
   or newer, the Vulkan development headers, a C++ compiler, and the
   BLAS/LAPACK development packages the CPU backend links (`liblapack-dev libblas-dev
   liblapacke-dev` on Debian-family distributions).
   The Vulkan headers are `libvulkan-dev` on Debian-family distributions and
   `vulkan-headers` on Arch/Omarchy. Without them CMake stops with
   `Could NOT find Vulkan (missing: Vulkan_INCLUDE_DIR)`.
   On Arch/Omarchy, install `blas-openblas` and set
   `CMAKE_INCLUDE_PATH=/usr/include/openblas` for the build. Both BLAS and
   LAPACK headers live in that package-owned directory. No source or linker
   flag changes are needed. `build-wheel.sh` checks for `lapacke.h` first.
   It uses `/usr/include/openblas/lapacke.h` when no other copy exists. It
   stops with the package to install when there is none.
2. Point `MLX_OMARCHY_WHOLE_BUNDLE_DIR` at the whole-encoder bundle. The
   runtime pin declares this bundle, so `build-wheel.sh` refuses to run
   without it. The directory must hold `manifest.json` and `program-0.anec`.
   The script checks both sha256 values against the pin and stops on a
   mismatch. There is no opt-out. A release wheel installs a copy at
   `site-packages/mlx/share/mlx-omarchy/parakeet-1/bundles/parakeet-encoder-whole`.
   Use that copy when its bytes match the pin of the tree you build.
3. Run `MLX_OMARCHY_WHOLE_BUNDLE_DIR=/path/to/bundle ./scripts/build-wheel.sh`
4. Read the wheel path, size, and sha256 from the receipt lines.

The script prepares the pinned upstream tree. It builds with
`MLX_BUILD_OMARCHY=ON`, the CPU backend on, and the Metal and CUDA backends
off. It writes one wheel into `dist/`. Keep the selected BLAS/LAPACK
provider installed at runtime. On Debian-family distributions that is
`libblas`/`liblapack`. On Arch/Omarchy it is `openblas`.

## Install and smoke-test

1. Run `./tools/ci/run-clean-omarchy-install.sh`
2. Expect `clean install verified` as the last line.

The script creates a fresh venv. It runs an import check, an add, a matmul,
and a gradient check. It installs the newest wheel from `dist/` by default.
Set `MLX_OMARCHY_WHEEL` to an existing wheel path to test that exact build.
On a non-Apple development host, set `MLX_OMARCHY_ALLOW_NON_APPLE=1`
explicitly before running it. Do not set that override on a supported M1
host.

## Install by hand

1. `python3 -m venv ~/.venvs/mlx-omarchy`
2. `~/.venvs/mlx-omarchy/bin/pip install dist/mlx_omarchy-*.whl`
3. `~/.venvs/mlx-omarchy/bin/python -c 'import mlx.core as mx; print(mx.default_device())'`

Do not install the upstream `mlx` package beside this wheel. The module
name is the same, so the two distributions conflict. Remove upstream `mlx`
before you install `mlx-omarchy`.

## Honeykrisp driver

The supported driver is the system `vulkan-aurora` package (built with
`mesa-aurora`), which installs the Honeykrisp Vulkan ICD into the
standard loader path. The runtime selects it ahead of the legacy private
ICD; `omarchy-mlx-vulkan`, which installs a private Honeykrisp ICD under
`/usr/lib/omarchy-mlx/vulkan/`, is the fallback for a host with no
system Honeykrisp ICD and is being retired (JOSHUA #12780). The system
Mesa package stays installed for the desktop. `omarchy-mac-ml` pulls in
`omarchy-mlx` and the Aurora driver packages. It comes from the
`[omarchy]` pacman repository described in the README. The menu row that
installs it is proposed upstream and may not be in your build. A wheel
or an `install.sh` venv ships GPU kernels only.

The legacy Vulkan package builds the Honeykrisp Vulkan driver alone.
The driver
library and the ICD JSON live under `/usr/lib/omarchy-mlx/vulkan/`. That is
outside the loader's default ICD directories. GL, window-system, and
Gallium drivers stay with the system Mesa package. The package conflicts
with the retired `mesa-honeykrisp-omarchy`, which replaced the system Mesa
package.

### Package layout

Names are fixed in `serve/mlx_omarchy_paths.py` and
`overlay/mlx/backend/omarchy/honeykrisp_identity.h`:

| Path | Contents |
|---|---|
| `/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json` (or `borealis_icd.aarch64.json` after Aurora's rename) | ICD JSON. `library_path` is an absolute path to the driver library installed in the same directory. |
| `/usr/lib/omarchy-mlx/vulkan/mesa-git-sha` | One line: the hex string the driver reports after `git-` in `driverInfo`, then optionally the chip the package is for (`d4ad4a4dce G17C`). |

`OMARCHY_MLX_SYSTEM_PREFIX`, when set and non-empty, replaces the
`/usr/lib/omarchy-mlx` prefix. Tests and staged trees use that seam. The
ICD and SHA paths are then
`<prefix>/vulkan/honeykrisp_icd.aarch64.json` (or the Borealis name)
and
`<prefix>/vulkan/mesa-git-sha`.

### Selection

Before Vulkan loads, the backend selects the ICD for this process
(`configure_honeykrisp_icd` in `overlay/mlx/backend/omarchy/device.cpp`).
`is_honeykrisp_icd` in `honeykrisp_identity.h` accepts an ICD whose file name
(not a parent directory) contains `honeykrisp` or `borealis` (Aurora's rename;
both spellings work), in any case. It also accepts the stock system ICD
JSON and the driver library name. An explicit override of the system driver
therefore still resolves. The packaged file
`honeykrisp_icd.aarch64.json` matches.

1. A non-empty `VK_DRIVER_FILES` is the override. `VK_ICD_FILENAMES` is the
   override only when `VK_DRIVER_FILES` is unset or empty. A
   colon-separated value uses the first entry that is a Honeykrisp ICD.
   That file must exist. A later entry is not tried. An override does not
   fall through to the packaged ICD. It does not inherit the packaged SHA.
   `icd_source` is `override`.
2. Otherwise the backend searches `/etc/vulkan/icd.d`, then
   `/usr/local/share/vulkan/icd.d`, then `/usr/share/vulkan/icd.d`, then
   `/run/opengl-driver/share/vulkan/icd.d`. It selects the first
   Honeykrisp ICD JSON it finds (`icd_source` `search`). On Omarchy that
   is the `vulkan-aurora` system driver, which is the maintained line;
   the packaged private driver was the workaround from before Aurora
   shipped its own Mesa/Vulkan packages (JOSHUA #12780). No packaged SHA
   applies.
3. Otherwise, if the packaged ICD JSON exists, it is selected
   (`icd_source` `packaged`). This is the fallback for a host with no
   system Honeykrisp ICD at all, such as a minimal install that never
   pulled `vulkan-aurora`.

The packaged ICD can only be selected when the case-2 search found no
Honeykrisp ICD, so the packaged-to-system retry of earlier releases no
longer fires: `system_icd_fallback` looks for a system Honeykrisp ICD
that selection already proved absent. A system ICD that enumerates no
supported device fails initialization with its own reason; fix the
system driver package rather than expecting the private driver to
cover for it.

In cases 2 and 3 this process sets both `VK_DRIVER_FILES` and
`VK_ICD_FILENAMES` to the selected path. An override leaves those variables
as the caller set them.

A missing override file fails initialization with
`Honeykrisp ICD selection refused: user Vulkan ICD JSON does not exist: `
plus the path. A value that excludes Honeykrisp fails with
`Honeykrisp ICD selection refused: user Vulkan ICD value excludes Honeykrisp: `
plus the value. If no ICD is found, initialization fails with
`Honeykrisp Vulkan ICD JSON was not found`.

Leave `VK_DRIVER_FILES` and `VK_ICD_FILENAMES` unset on a packaged install.
The loader variables are set inside the MLX process. Other programs keep
the loader's normal ICD search and the system Mesa driver.

### Identity check

`mlx-omarchy-info` and `mx.device_info()` report `icd_path`, `icd_source`
(`packaged`, `override`, or `search`), `icd_fallback_from`, `driver`,
`driver_info`, `driver_sha`, `expected_sha`, and `expected_sha_source`.
`driver_sha` is the hex run after `git-` in driver info when that run is at
least 7 digits. Otherwise it is empty.

Expected SHA (`resolve_expected_sha_policy`):

- `MLX_OMARCHY_EXPECTED_HK_SHA`, when set and non-empty, is the expected
  value. `expected_sha_source` is `env`.
- When that variable is unset and the packaged ICD was selected, the
  expected value is the first field of `mesa-git-sha`. A second field
  is a chip name, and startup refuses a device whose name does not
  contain it as a whole word (`G17C` matches `(G17C B0)`, not `G17C0`).
  `expected_sha_source` is `packaged file`. A missing or unreadable file
  leaves the expectation empty.
- The check runs when the device's Vulkan driver id is the Honeykrisp id
  (`26`). A non-empty expectation that differs from `driver_sha` fails
  initialization with
  `Honeykrisp Mesa git SHA mismatch: expected <expected>, found <actual>`
  (`found unavailable` when `driver_sha` is empty).
- With no expectation, the runtime records identity and does not reject the
  driver.

On a host with no system Honeykrisp ICD but the legacy private package
still installed, `mlx-omarchy-info` reports `icd_source` `packaged` and
`icd_path`
`/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json`. It reports
`expected_sha` equal to `driver_sha`, with `expected_sha_source`
`packaged file`. On Omarchy with `vulkan-aurora` installed, `icd_source`
is `search` and `icd_path` names the system manifest instead.

When the selected driver is the stock system Mesa build, the backend can
print one warning per process. That covers `icd_source` `search`, or an
`override` that misses the known-good commit. The version must also be
older than 26.2.4. The warning goes to standard error and the run keeps
going: `[omarchy] warning: The system Vulkan driver is Mesa ...`. Mesa
older than 26.2.4 can return wrong results from int8 and other shift-heavy
kernels on Apple GPUs. Update `mesa-aurora` and `vulkan-aurora` to Mesa
26.2.4 or newer. A packaged ICD selection stays silent. So does a driver
whose `driver_sha` equals `expected_sha`. So do version strings the backend
cannot parse. `mlx-omarchy-info` and `mx.device_info()` report the same
text as `stock_driver_warning` (empty when silent). The warning never
changes any dispatch.

## Benchmark matrix

`scripts/bench_matrix.py` runs the declared workload matrix through
`scripts/bench_decode.py`. The matrix is models x prompts x pinned-length
decode. It never downloads models. A snapshot missing from the local
Hugging Face cache is reported `skipped`, never passing. Revisions are read
from the cache, never guessed.

On Linux, work inside the venv that holds the mlx-omarchy wheel. Add
`mlx-lm` to the same venv, then:

```sh
python3 scripts/bench_matrix.py --mode plan
python3 scripts/bench_matrix.py --mode run \
  --python ~/.venvs/mlx-omarchy/bin/python --wheel dist/mlx_omarchy-*.whl
```

`--wheel` hands the file to `bench_decode`'s provenance gate. That gate
refuses to emit numbers from a mismatched binary. On a development machine
without an Apple GPU, add `--allow-non-apple`. llvmpipe results are
correctness checks, never performance claims.

On macOS (16-inch M1 Max baseline), keep the benchmark in its own venv.
Never install into system Python, Homebrew, or an existing venv:

```sh
/opt/homebrew/bin/python3.12 -m venv ~/src/mlx-bench-$(date +%Y%m%d)
~/src/mlx-bench-<date>/bin/pip install "mlx" "mlx-lm==0.31.3"
python3 scripts/bench_matrix.py --mode metadata \
  --python ~/src/mlx-bench-<date>/bin/python
python3 scripts/bench_matrix.py --mode run \
  --python ~/src/mlx-bench-<date>/bin/python --host-label <label>
```

`metadata` records chip, core count, memory, OS version and build. It
records MLX and mlx-lm versions. It records Metal identity, source commit
and dirty state, power state, and any running model-serving processes.
Hostnames, user names, and
serial numbers are excluded. A run is labeled contended while `llama-server`,
`ollama`, or similar processes are serving. Contended timings are never
compared against clean numbers.

The matrix covers ~262, ~1024, and ~4096 prompt-token prefill plus
32/128-token pinned decode. Exact prompt token counts are recorded per leg.
They come from bench_decode's own measured generation response, never
assumed or probed separately. The ~4096 workload is explicit selection only,
to bound normal runs:

```sh
python3 scripts/bench_matrix.py --mode run --select longctx-4096-decode-32
```

Every run records a pins map. Each ready model appears with its exact
revision, labeled `pinned` (manifest SHA) or `resolved-from-cache`
(optional models). To compare two machines, pass machine A's pins map to
machine B with `--expect-pins MODEL_ID=REVISION`. A different resolved
revision refuses the run with exit 4 before anything executes. The same
model id with different weights is not a comparison.
