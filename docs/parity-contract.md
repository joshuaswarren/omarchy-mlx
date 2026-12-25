# Linux MLX parity contract and test plan

This contract defines correctness and throughput acceptance for MLX on the Apple GPU under Linux against native macOS MLX. It covers dense prefill, dense decode and sparse-MoE execution. A result qualifies only for the recorded model, device, software and workload.

## 1. Scope and authority

Keep `import mlx.core as mx` and `mx.gpu` unchanged. Release inference must execute tensor operations on Vulkan, with no CPU tensor fallback. CPU scheduling, tokenization and buffer transport remain allowed. Disable ANE placement for this GPU comparison; qualifying ANE regions requires the separate crossover contract.

Use this document for the engineering comparison below. It does not replace the [numerics gate](numerics-gate.md), the [token identity policy](parity-id-policy.md), or the standing chip qualification batteries in [AGENTS.md](../AGENTS.md).

The engineering comparison requires at least five independent runs per arm and cell. The existing release procedure still requires five warmup runs and 30 measured repetitions, plus the 100-request stability gate. A five-run engineering result cannot qualify a release by itself.

## 2. Source identities and comparison boundaries

Use these immutable source pins to identify each comparison. Freeze the actual parent, candidate and integration commits before capture.

| Work | Source pin | Change boundary | Required discriminator |
| --- | --- | --- | --- |
| Common implementation base | `94f5ac8ca685173e801ec1023df5de9a17465bc4` | Existing Vulkan backend and model routes | Same-head control and independent numerical oracle |
| Dense prefill, [PR #257](https://github.com/joshuaswarren/omarchy-mlx/pull/257) | `b07648943a19f8d00c6751ea853cd34b7c39f6b2` | Paired subgroup output drains in `qmm_coopmat.comp`; shared index helpers and shader dependencies | Real cooperative-matrix output, scratch ownership and barriers on the target driver |
| Dense decode baseline | `94f5ac8ca685173e801ec1023df5de9a17465bc4` | Quantized projections, attention and recurrent decode routes | Each decode candidate requires its own source pin, changed-route trace and baseline comparison |
| Sparse MoE, [PR #256](https://github.com/joshuaswarren/omarchy-mlx/pull/256) | `086b85104555bffa14b0e49ccd072c4455e3ab26` | Direct scales, biases and routing buffers for tiled gathered Q4 prefill | Actual `gather_qmm` dispatch, original-buffer offsets/lifetimes and removal of parameter staging |

The upstream MLX numerical reference is version 0.32.3 at `9c3d35571ac450a8ecf5c17b4d0e3fac52c08bc8`, matching [mlx.lock](../mlx.lock). Record a different reference as a new comparison, never as the same baseline. Pin the same mlx-lm source, model code and project patch set on both platforms, except backend selection. Freeze their digests before capture.

### 2.1 Linux qualification build

Use a CPU-disabled wheel for Linux model qualification and timing. Keep a separate CPU-enabled binary for CPU oracle and test work. A CPU-enabled oracle binary cannot supply qualification timings.

The standard `scripts/build-wheel.sh` sets `MLX_BUILD_CPU=ON` and replaces external `CMAKE_ARGS`. Build the qualification wheel directly from the prepared source instead. Use a clean checkout per arm, an unused work directory, and a provisioned build environment with pinned dependencies:

```sh
export MLX_OMARCHY_WORK_DIR="$PWD/.work/parity-nocpu-$(git rev-parse --short=7 HEAD)"
export MLX_OMARCHY_LOCAL_VERSION="nocpu.$(git rev-parse --short=7 HEAD)"
export DEV_RELEASE=1 CMAKE_BUILD_PARALLEL_LEVEL=2
scripts/prepare-mlx.sh
export CMAKE_ARGS="-DCMAKE_BUILD_TYPE=Release -DMLX_BUILD_OMARCHY=ON -DMLX_BUILD_CPU=OFF"
export CMAKE_ARGS="$CMAKE_ARGS -DMLX_BUILD_METAL=OFF -DMLX_BUILD_CUDA=OFF -DMLX_BUILD_TESTS=OFF"
export CMAKE_ARGS="$CMAKE_ARGS -DMLX_BUILD_EXAMPLES=OFF -DMLX_BUILD_BENCHMARKS=OFF"
export CMAKE_ARGS="$CMAKE_ARGS -DMLX_OMARCHY_GPU_PROFILING=OFF"
python3 -m pip wheel --no-build-isolation --no-deps \
  --wheel-dir "$MLX_OMARCHY_WORK_DIR/wheels" "$MLX_OMARCHY_WORK_DIR/mlx"
```

This recipe selects the pinned upstream `mlx/backend/no_cpu/` tensor implementations through `MLX_BUILD_CPU=OFF`. Preserve its CMake cache, configure/build log and compile commands. Require `no_cpu/primitives.cpp` and `no_cpu/device_info.cpp`, rather than the CPU tensor implementation sources. Host scheduling files such as `backend/cpu/eval.cpp` and `encoder.cpp` remain allowed. Match the built and loaded library hashes and wheel RECORD before running the controls.

Run controls in separate processes using that exact wheel. First, evaluate a nontrivial GPU addition and require the expected values and positive Vulkan dispatch counts. In the CPU negative control, create a new explicit CPU stream with `mx.new_stream(mx.cpu)`, then evaluate `mx.add(x, y, stream=cpu_stream)` on two-element float32 inputs. Require the pinned no-CPU error `Add has no CPU implementation.`; an import error, stream-index error, unrelated exception or successful result fails the control. Use a new stream rather than the default CPU stream, because the no-CPU backend reports zero CPU devices.

Record the CPU-disabled build identity, loaded library identity, exact control commands, output and exit status with P7. GPU-only counters cannot establish CPU exclusion. The implicit-default-device refusal patch cannot replace this explicit CPU control. Keep the GPU profiling build option off for timing; diagnostic captures and CPU-enabled oracle runs retain separate identities. Apply the full packaging gates separately before publishing a release wheel.

### 2.2 Model identities

| Model | Immutable snapshot | Required format |
| --- | --- | --- |
| `SiddhJagani/Qwen3.8-2B-mlx-4Bit` | `0867d98bfb174b042d88461c0e7c97b86b34b381` | Affine 4-bit, group 64 |
| `mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit` | `55ac8c89261109b36c04371cd3f479a4594208c8` | Affine 4-bit, group 64; 128 routed experts, six selected per token |

Record SHA-256 for every weight shard, configuration, tokenizer file and index file. Repository names, snapshot directory names and quantization labels alone do not establish identical tensors. Reject a mismatch instead of substituting another model or quantization.

Retain the original fixed 32-token Qwen compatibility gate separately. Its source plan names a GGUF artifact with SHA-256 `4aa0fb13c431514262f259d420ecc95a8714df58ac2a2384514e20b93983f0ff`. A safetensors snapshot is not that artifact. Bind the legacy oracle through an audited tensor/conversion manifest and its exact prompt IDs; do not replace its expected tokens with the engineering model's output.

## 3. Operation acceptance matrix

Record source, software-driver, physical-device and model checks separately. Qualification requires every mandatory check at its specified execution level.

| Required area | Source and existing test anchors | Required checks |
| --- | --- | --- |
| Dense quantized prefill | `overlay/mlx/backend/omarchy/shaders/qmm_coopmat.comp`; `overlay/tests/omarchy/test_matmul_family.cpp` cooperative-matrix and QMM tile cases; #257 `tests/qmm_drain_check.cpp` | Compile all 40 declared shader variants. Execute every variant admitted by the target's capabilities, including M16/M32, both subgroup scratch regions, partial rows/columns and repeated tiles. Unavailable capabilities must select their documented fallback or named refusal. A CPU index check cannot establish cooperative stores or GPU memory ordering. Verify actual kernel IDs. |
| Dense decode | `overlay/mlx/backend/omarchy/primitives.cpp` QMM and GDN selectors; `test_matmul_family.cpp`; GDN cases in `overlay/tests/omarchy/` | Capture the routes used by the pinned 2B model. Cover single-token quantized projections, normalization, recurrent state, convolution, attention/KV transitions and compiled/eager boundaries. Bind each improvement claim to a distinct candidate build. |
| Router and top-k | `primitives.cpp` `ArgPartition::eval_gpu`, `dispatch_sort`; mlx-lm `nemotron_h.py` `group_expert_select` | Test top-six selection from 128 scores, correction bias, normalization, ties, repeated selections and association between each expert ID and its score. The existing full-sort implementation does extra ordering work; measure its cost before choosing a selection optimization. |
| Quantized expert matrices | `dispatch_gather_qmm`, `GatherQMM::eval_gpu`; `gather_qmm_sub.comp`, `gather_qmm_tile.comp`; gathered-matmul cases in `test_matmul_family.cpp` | Cover both selected expert projections, K/N = 2688/1856 and 1856/2688, bf16/fp16 parameters, all selected expert IDs and captured model activations. Validate packed nibbles and scales/biases against independently dequantized operands. |
| Tile admission and fallback | #256 `primitives.cpp:3349-3420`; `test_gather_qmm_tile.py` and `test_gather_qmm_tile_standalone.cpp` | Exercise sorted/unsorted routes, non-identity and repeated input indices, absent experts, partial 32-row tiles and multiple experts in a tile. Use the isolated admission and offset matrix below. Confirm direct admission with seven bindings, per-row fallback below seven bindings and with `DIRECT=0`, and insufficient shared memory. |
| Unquantized expert gather | `GatherMM::eval_gpu` in `primitives.cpp` | Require its named refusal above 65,535 routed batches. Apply affine-Q4 expert qualification to `GatherQMM` separately. |
| Hybrid recurrent execution | mlx-lm `nemotron_h.py`, `ssm.py` and cache implementation; convolution, scan/reduction and compiled-tape tests | Establish convolution and SSM state oracles, prefill/chunk/decode equivalence, fresh-cache reset and state reuse across 128 decode steps. Sparse-matrix coverage alone cannot qualify this hybrid model. |
| Execution safety | Runtime, error-contract, copy-offset and capability-simulation suites; [differential tools](differential-harness.md) | Prove the trace detector is live, required routes executed, CPU tensor dispatch is impossible, and a new process can reopen the device. Refuse unsupported operations with operation/dtype/shape. |

For tile admission, fix affine Q4/group-64, transposed weights, `m=1`, sorted expert IDs, K/N multiples of 64, seven bindings, direct buffers enabled, and sufficient shared memory. Set each expert count from the leading weight dimensions; routed rows are synthetic gather entries, not token counts. Vary only the boundary under test:

| Expert count | Routed rows | Expected route |
| --- | --- | --- |
| 8 | 63 / 64 / 65 | Per-row / direct tile / direct tile |
| 128 | 63 / 64 / 65 | Per-row / per-row / per-row |
| 128 | 511 / 512 / 513 | Per-row / direct tile / direct tile |

Assert `GatherQmmTileF16` or `GatherQmmTileBF16` in each admitted cell and the selected per-row kernel in each fallback cell. Repeat across both storage dtypes, with repeated IDs and routing tails. The eight-expert cells isolate the minimum-64-row gate; the 128-expert 511/512/513 cells isolate the four-rows-per-expert gate.

For accepted offset views, use nonzero four-byte-aligned offsets for scales, biases and both index arrays. Verify the exact selected route and output bits. A two-byte scale or bias offset must return the existing compatibility error labeled `name() + " byte offset"` before direct or staged dispatch. Require the operation label, dtype and shape in that error. Record capability simulations separately from physical-device runs.

For the data-movement changes in #256 and #257, compare against their actual parent implementations, not a different arithmetic kernel. In #256, `MLX_OMARCHY_GATHER_QMM_DIRECT=0` also disables the tile. It therefore cannot isolate the old staged tile from the new direct tile. Use separate pinned builds for that comparison. Use `TILE=0` only as a separately labeled per-row correctness/performance control.

## 4. Correctness oracles and acceptance thresholds

### 4.1 Oracle capture

1. Capture native macOS MLX output on the same physical 14-inch M2 Max MacBook Pro for model throughput comparisons. Record chip, GPU core count, RAM, OS and native MLX identity. Another M1/M2 model cannot supply this denominator.
2. Store the exact input IDs, raw quantized operands, output tensors, logits, selected experts, cache state and recurrent state. Include shape, dtype, layout, offsets and byte digests. Select capture boundaries before looking at candidate errors.
3. Use independent fp64 contraction of the stored, dtype-rounded/dequantized operands for primitive checks. Keep this CPU oracle outside the release inference path. Comparing two Linux kernels alone cannot establish reference accuracy.
4. Capture baseline and candidate on the same teacher-forced token sequence. Validate the comparison instrument with an injected value/ID/state mismatch. It must identify the first divergent boundary and refuse acceptance.
5. Bind the oracle to a manifest containing exact numerical thresholds for each shape/dtype/state fixture. Missing oracle data, an absent threshold or a changed input is a failed qualification prerequisite, never a pass.

The [compiled/eager differential workflow](differential-harness.md) locates state and ordering defects. It does not replace the independent oracle when two implementations share the same numerical error.

### 4.2 Numerical gates

| Contract | Acceptance threshold |
| --- | --- |
| #256/#257 same-arithmetic data movement | Zero bit differences against the corresponding parent route for identical captured inputs, including output, logits and recurrent/cache state. Require the same routing sequence and raw generated IDs. No numerical tolerance or near-tie waiver applies to a new movement-induced difference. |
| Primitive oracle | Preserve every existing pinned bound. For gathered tile fixtures, existing relative-L2 limits are 0.01 for bf16 and 0.005 for fp16. These limits do not replace the zero-difference parent comparison above and must not be reused as blanket logit/state tolerances. Require finite values and report maximum absolute and relative-L2 error against the independent reference. |
| Dense QMM oracle | Retain the existing shape/dtype-specific host-reference bound in `test_matmul_family.cpp`. Do not relax it for the drain rewrite. Record actual storage rounding, K and worst error. |
| Arithmetic-changing candidates | Apply [numerics-gate.md](numerics-gate.md): per-op output/state error no worse than the deployed op against the same oracle; teacher-forced top-1 agreement at least baseline within the stated 95% binomial band; PPL deviation within baseline run-to-run noise. Freeze the sample count, interval method and noise calculation before comparison. Report counts, margins, PPL and mean absolute log-probability error. |
| Native token identity | Preserve every fixture already matching native. Apply [parity-id-policy.md](parity-id-policy.md) and its explicitly named amendments for other fixtures. Keep the legacy 32-token gate exact. |
| Safety | Zero NaN/Inf, out-of-bounds writes, CPU tensor dispatches, unexpected compatibility errors, GPU resets, device-loss errors or timeouts in required cells. A timeout is not a slow sample to discard. |

For arithmetic-changing candidates, the numerics gate treats a logit flip within two bf16 ULP of the top logit's magnitude as a near tie. Use the inclusive boundary and preserve the raw flip counts. Do not apply that exception to routing scores, state corruption, or the exact movement contracts. The existing one-ULP analyzer helpers require an explicit two-ULP comparator for this gate.

Use at least 5,120 predeclared teacher-forced positions per model for an arithmetic-change qualification. Report per-prompt results as well as the aggregate. For the existing 95% binomial-band rule, use the two-sided Wilson interval for baseline agreement and require candidate agreement at or above its lower bound. Count only the documented near-tie exceptions as additional accepted choices; retain raw exact-match counts separately.

Establish PPL noise from five identical-protocol baseline captures before examining candidate results. Define each deviation as `abs(log(PPL / PPL_reference))`; define the noise allowance as the maximum minus minimum baseline deviation. Require median candidate deviation no greater than median baseline deviation plus that fixed allowance. Record all five baseline values, candidate values and the calculation. These numerical gates do not waive exact native-matching or data-movement contracts.

## 5. Measurement manifest

Freeze the following before requesting the measurement window:

- Base/candidate source commits, upstream MLX pin, build options and wheel hashes; loaded `libmlx` hash, wheel RECORD agreement and distinct expected version stamps from [mlx_provenance.py](../scripts/mlx_provenance.py).
- Model and tokenizer manifest, mlx-lm source/patch hashes, prompt-ID files, teacher-forced corpus and expected output/correctness records.
- Physical device identity, kernel, firmware identity, private Honeykrisp ICD/library hash, driver/compiler versions and relevant environment overrides. Record shader cache policy, governor, power mode, clocks, thermal sensors and memory/swap state.
- Batch size, prompt lengths, output count, sampling, warmups, repetition schedule, phase timing definitions and deadlines. Record compilation, ANE, filler, model-serving and compositor states.
- Scheduler admission, lock ownership, start/end times, logging location and operator. Keep host addresses, serials and private service/topology details outside public records.

Verify that the two A/B arms are different builds and each matches its claimed commit. Different venv paths or filenames do not establish different binaries. Check provenance beside every result, not only during initial setup.

## 6. Five-run M2 window protocol

### 6.1 Admission and environment

A scheduler-issued measurement window must identify the physical M2 Max, allowed work, start/end times and recovery owner. A queued request, a plan or a previous window is not admission. The baseline owner maintains the native reference and coordinates the comparison record.

Before accelerator work, acquire the device admission lock and confirm competing GPU work is quiescent. Record the ANE/filler state and keep it identical across arms. Keep model servers off the measured device. Do not change the driver, governor, compilation policy, services or network between arms.

A schedule group is one OS visit; run its listed cells in displayed order. Each OS/model/length cell is a separate capture block. Keep every cell in a visit in the same boot session; do not reboot between them. A reboot predeclared for an OS switch between completed visits ends the old blocks but preserves their comparison run IDs. An unplanned reboot or interrupted block ends the comparison run. Any later capture starts a new run with a new manifest and new IDs, and recaptures both OS blocks. Each comparison run ID pairs Linux and native blocks for one cell; give each capture block a unique ID. Freeze comparison and block IDs, OS groups, cell order and required boot changes in the manifest. Keep both Linux arms for one cell in the same block and boot session.

| Order | OS | Cells |
| --- | --- | --- |
| 1 | Linux | Qwen 512; Nemotron 2,048 |
| 2 | Native macOS | Qwen 2,048; Nemotron 512 |
| 3 | Linux | Qwen 2,048; Nemotron 512 |
| 4 | Native macOS | Qwen 512; Nemotron 2,048 |

This schedule makes Linux first for two cells and native macOS first for two. Get scheduler approval for every OS switch. Do not change the schedule after capture starts.

Use AC power and a fixed power policy. Run the unscored settling process for each OS/model/length block. Then wait at least five minutes and record the settled thermal reference for that OS and cell. For native macOS pressure-only blocks, the reference is `Current pressure level: Nominal`.

Predeclare the native thermal probe and both gate branches in the frozen manifest. At the start of the authorized native window, probe `powermetrics --samplers thermal,smc` and record its output and exit status before measurement. If it returns temperature channels, use those channels with the 2-degree band. If it fails or returns no temperature channels, use the pressure-only gate and record `native thermal = pressure only`. For every native process, record the gate used and its sensor readings. The probe result is an entry record; it does not change the frozen gate.

On Linux, record the declared temperature sensors and require each sensor to be within 2 degrees Celsius of its settled reference at the start of every process. Native macOS with temperature channels uses the same band. Native macOS in pressure-only mode has no numeric temperature check; require `Current pressure level: Nominal` at the start of every process and record that process's pressure level. This is the declared asymmetry: native macOS uses pressure only, while Linux retains the 2-degree temperature band.

If a thermal gate fails, wait within the predeclared limit. If it remains out of band, mark the attempt technically invalid under the thermal-failure replacement rule in the frozen manifest, without inspecting throughput. For Linux, exclude both arms of the pair and use the next predeclared pair in its frozen A/B order. For native, use the next predeclared process of the same sample type. If no warm replacement remains, mark the warm block incomplete under section 6.4. If no cold replacement remains, mark the cold set incomplete under section 6.3. Retain all raw runs.

Every process receives a finite deadline within the grant. Stop launching work when the remaining window cannot cover the full process deadline. On a hang/reset, stop the comparison, preserve logs and return recovery to the scheduler. Do not reboot or change hardware as an automatic benchmark recovery step. A reboot not predeclared for an OS switch ends the comparison run; later capture uses a new manifest and run IDs for both OS blocks.

### 6.2 Fixed cells and token inputs

Run both pinned models at batch size one, with 512 and 2,048 input tokens and exactly 128 output tokens. Report prefill and decode separately for every model/length. Do not average the small model with the MoE to hide a failed cell.

For each tokenizer, encode the fixed seed text `Explain how a computer stores and retrieves information. ` once. Repeat its resulting IDs and truncate to the requested input length. Freeze those arrays for both operating systems. Do not apply a second chat template. Validate vocabulary bounds and length. Compute SHA-256 over a little-endian uint32 count followed by little-endian uint32 IDs. Preserve complete arrays; decoded text cannot establish identity.

Use an explicit greedy sampler, temperature zero and seed zero. Disable EOS-based termination without changing the logit distribution. Assert 128 returned IDs, even if EOS appears. A shorter generation, empty prompt, invalid count or non-finite logit produces no accepted throughput value.

### 6.3 Process and timing rules

Each warm outer repetition is a new process with a freshly loaded and materialized model and fresh prompt/recurrent caches. Loading is excluded from warm throughput and recorded separately. Perform two untimed prompt-plus-eight-token warmups with fresh caches. Synchronize their completion. Capture cold metrics in the separate processes specified below.

Measure the following with monotonic host time and the same synchronization boundaries on both platforms:

1. **Prefill forward:** start after input construction and synchronization; evaluate the model's fixed prompt output and resulting cache/state before stopping. Use the same output/logit materialization policy on both sides. Rate = input-token count / elapsed time.
2. **First token:** on a separate fresh cache, start before the generation iterator's first evaluation; stop after the first token is materialized. This is warm time-to-first-token, not pure prefill.
3. **Decode:** record the completion time of token one and token 128. Rate = `127 / (t128 - t1)`. Record all 128 raw IDs. Include required host scheduling and token synchronization consistently; exclude loading and the first-token interval.

One timed forward and one timed generation per warm process supply that outer repetition's metrics. Optional internal repeats must be declared beforehand and retained individually; five internal forwards in one process are not five independent runs. Do not count warmups as repetitions.

For each arm and model/length cell, collect five additional fresh-process cold samples after that cell's warm samples in the same OS/model/length block and boot session. These are separate attempts, not five warm process pairs. Run no warmup in a cold process. Record monotonic timestamps before importing MLX (`t_start`), after runtime/device initialization (`t_load`), after model loading and full parameter materialization plus synchronization (`t_ready`), and after the first generated token materializes on a fresh cache (`t_first`).
If fewer than five valid cold samples remain for an arm after its predeclared replacements, report that cold set as incomplete. A cold correctness or safety failure fails the comparison. Retain all raw samples.

Report initialization as `t_load - t_start`, cold model load as `t_ready - t_load`, cold time-to-first-token as `t_first - t_ready`, and total cold MLX start as `t_first - t_start`. Include file reads, dequantization/materialization and load-time compilation in model load. Include lazy forward compilation and pipeline creation in cold time-to-first-token. Record a fresh in-process pipeline/JIT cache and the declared driver disk-cache policy for every cold sample; keep that disk-cache policy identical across arms. Cold processes supply no warm throughput samples.

Keep dispatch tracing/profiling in separate correctness captures. Use the CPU-disabled qualification build from section 2.1 for Linux timing. Do not substitute the CPU-enabled oracle build, a diagnostic wheel or an instrumented driver.

### 6.4 Paired schedule and native comparison

For each model/length, predeclare five Linux pairs: `A1 B1`, `B2 A2`, `A3 B3`, `B4 A4`, `A5 B5`, where A is base and B is candidate. This supplies five independent processes per arm. Never run both arms concurrently on the device.

In each OS/model/length block, run one unscored settling process before measured samples. Use the block's first scheduled arm: A on Linux and the pinned native build on macOS. Run the same model, prompt and timed phases as a measured process; retain its output and timing, but exclude it from statistics. Perform two fresh-cache prompt-plus-eight-token warmups and synchronize completion. Each measured process still performs its own two untimed warmups.

Assign every settling, warm, excluded, replacement and cold attempt a global block position in execution order, starting at 1. Record each attempt's arm, replicate number, sample type and phase rates. Keep separate warm and cold ordinal sequences; never reuse an ordinal.

Within each OS/model/length block, run cold samples after that cell's warm samples without rebooting or starting another settling process. Predeclare cold Linux pairs and replacement pairs in the manifest, using the same alternating A/B order as warm pairs. Keep the four-group OS schedule and frozen pair orders.

If a cold Linux pair has a replaceable failure, exclude both arms from cold counts and ratios. Replace the pair with the next predeclared pair in its frozen A/B order. Replace a native cold process only for a replaceable failure, using the next predeclared cold sample. Environment, provenance or harness failures in cold samples do not invalidate warm results. Cold samples do not enter warm counts, spread, slopes or ratios.

For each arm and phase, compute the ordinary least-squares throughput slope against global block position, as percent of that arm/phase median per process. Use valid warm samples at their original global positions. Report slopes as diagnostics only; do not exclude samples or change the 5% threshold.

A sample is replaceable only for a provenance, environment or harness failure listed in the frozen manifest. Assess that failure without inspecting throughput. Any correctness or safety failure under sections 6.1–6.3 fails the comparison and cannot be replaced. Use every valid sample in the block; do not select a subset. A slow value, an outlier, a failed spread or a failed ratio does not make a sample invalid.

A completed warm block that fails a threshold is final for its comparison run and cannot be retried to obtain a passing result. Start a new comparison run only for a different candidate or a documented non-performance measurement cause approved before capture. Freeze a new run ID and recapture both OS blocks. Never pair blocks across run IDs or pool samples. Report every run separately.

If a technical abort leaves fewer than five valid warm samples per arm, retain the warm block as incomplete. Record the abort reason before starting a new run. Start that run with new blocks, IDs and settling processes.

If the manifest predeclares more than five samples, use all valid Linux pairs and native samples in the block. If either Linux arm in a pair has a replaceable provenance, environment or harness failure, exclude both arms from counts, spread and paired ratios; retain the valid partner as paired-out. Replace the whole pair with the next predeclared pair in its frozen A/B order. Replace a native process only for the same listed failures, using the next predeclared sample of that type. Preserve every raw attempt and exclusion reason.

Collect at least five valid independent native macOS processes per model/length on the same physical machine, with the identical manifest-controlled workload. The native capture may occur in a separate authorized window only when that window and the full OS order are frozen in the manifest. Record per-OS conditions and elapsed time between captures. Historical results from another chip, quantization, prompt, output length or harness cannot fill an empty native cell.

These changes to sections 6.1–6.5 and P1/P8 apply only to manifests frozen after this amendment merges. Do not re-score earlier captures. P1 same-head A/A controls use the same settling and ordinal rules.

Require matching raw free-run IDs before reporting a Linux/macOS free-run speed ratio. If numerical qualification permits a different stream, use a separate, explicitly labeled teacher-forced timing protocol on fixed native IDs. Never mix that rate with a free-run denominator.

### 6.5 Throughput acceptance

Apply these engineering decision thresholds to each required cell:

| Decision | Threshold |
| --- | --- |
| Valid cell | All correctness/provenance/safety gates pass; at least five valid independent processes per arm; within-arm spread `(max-min)/median` at most 5%, computed from all valid samples in its OS/model/length block. Each block passes separately. A noisier block is inconclusive. |
| Prefill candidate primary cells | Both 2B prefill lengths for #257, or both Nemotron prefill lengths for #256: median of paired `B_i/A_i` rates at least 1.03, with every valid pair above 1.00. |
| Regression controls | Median paired ratio at least 0.98 for every required non-primary model/phase/length cell; no correctness or safety regression. Declare the primary cells before execution. |
| Native throughput parity | The native block passes the valid-cell count and spread rule. Compare the Linux and native medians from the same run ID. Candidate Linux median / native macOS median is at least 1.00 separately for decode and prefill in every required model/length cell. All workload and output-identity rules apply. |
| Compatibility release performance | Retain the separate pinned `llama.cpp` Vulkan comparison: `pp512` and `tg128` each at least 0.80, with its original workload and release repetition policy. This is not the macOS-parity criterion. |

Publish all rates, paired ratios, medians, spread and sample counts. Use the median of paired ratios for a candidate decision and the ratio of platform medians for a native comparison; label them distinctly. A geometric mean may summarize the complete matrix only after every mandatory cell passes. Never use it to waive a failed cell.

## 7. Test plan and acceptance records

| ID | Required scenario | Observable pass condition |
| --- | --- | --- |
| P1 | Source/build identity and same-head A/A control | Correct wheel/RECORD/source hashes; expected stamps. Five same-head pairs have median paired ratio in [0.98, 1.02] and each arm meets the 5% spread bound. Apply the settling, ordinal and invalidity rules in section 6. No timer/control mismatch. |
| P2 | Independent oracle and detector negative controls | Captured operands and states resolve to the manifest; injected token/value/state mismatch is detected before an acceptance record is emitted. |
| P3 | Dense prefill drain matrix | All declared shader variants compile; CPU layout checks preserve one write per element; actual Apple cooperative-matrix output matches the parent bitwise across boundary/offset cases and repeated scratch reuse. Record actual kernel IDs. |
| P4 | Dense decode and recurrent transitions | Per-step logits, token IDs and recurrent/cache state meet the applicable exact/oracle contract across prefill, chunking, first decode, step 32 and step 128. Native-matching fixtures retain their IDs. |
| P5 | Sparse routing and expert boundaries | Top-six IDs/scores remain associated; Q4 packing/dequantization, sorted/shuffled routing, tails and both full expert dimensions pass captured-input checks. |
| P6 | MoE host dispatch, direct buffers and fallbacks | The section 3 matrix selects the expected kernel at every 8/128-expert boundary. MLX API dispatch preserves aligned parameter-offset/lifetime semantics and avoids parameter staging in direct cells. Misaligned scale/bias cases return the named error. Capability/flag fallbacks preserve reference accuracy. |
| P7 | Full hybrid model and no-CPU controls | Both models load pinned weights and produce validated outputs using the section 2.1 CPU-disabled wheel. Its GPU positive control and explicit CPU negative control pass in separate processes. Preserve the build-source and loaded-library records establishing CPU exclusion. |
| P8 | Five-run engineering matrix | All four model/length cells include one settling process in each OS/model/length block, at least five valid warm base, candidate and native macOS processes, and at least five valid cold samples for each base, candidate and native build. If any cold build has fewer than five valid samples, mark its cold set incomplete. Freeze the four-group OS schedule and run IDs before capture. Record warm and cold ordinals and warm arm/phase drift slopes. Keep phase metrics, cold samples, raw IDs and admission/environment data. Apply section 6.5 to each block. |
| P9 | Integration and release regression | Recheck a clean integration commit against the same base. Run the standing chip regression gates before release. One hundred repeated requests cause no resets/timeouts/device loss and pass the retained-memory checks below. |

### 7.1 Stability memory measurements

Run stability separately from timing, once per model/length cell. Keep the model, compiled functions and fixed prompt alive. Use the same 128-token greedy request and cache policy for five warmup requests and the 100 measured requests.

1. Give each request a fresh prompt/recurrent cache. After completion, release its iterator, output tensors and cache references. Preserve output digests in the log rather than retaining tensors or request histories. Run Python garbage collection, synchronize all streams, then sample memory. Keep allocator-cache limits fixed and retain allocator/compiled caches throughout the run; do not clear caches or trim the host allocator between samples.
2. Sample post-warmup baseline `i=0` and every measured request `i=1..100` at that same boundary. Record `active_i = mx.get_active_memory()`, `cache_i = mx.get_cache_memory()` and `M_i = active_i + cache_i`, all in bytes. Record Linux resident memory `R_i` from `/proc/self/statm` resident pages multiplied by the recorded page size. Backend peak memory and process high-water RSS are separate diagnostic fields, not substitutes for these retained-memory series.
3. For each series `X` in `{M, R}`, require `X_100 - X_0 <= max(X_0 // 50, 16777216)` using integer division. This preserves the 2 percent or 16 MiB final-growth bound for both retained backend memory and process RSS.
4. For each series, compute the final-window integer numerator `S = 50 * sum(i * X_i) - sum(i) * sum(X_i)` over requests `i=51..100`. Require `S <= 0`. This is the sign of the ordinary least-squares slope; the allowed positive-trend tolerance is zero bytes per request. Preserve every sample, both numerators and both final-growth calculations so two readers obtain the same decision.

### 7.2 Acceptance records

An acceptance record contains the manifest digest, exact commands, start/end times, exit statuses, per-case results, raw output/state paths and byte digests. It also contains traces, kernel/driver diagnostics before and after, thermal/load logs, exclusions, fresh-process device reopen result, and the decision for each gate. Preserve failing and null results alongside successful results.

Physical-device qualification requires physical-device execution records for every required route. Update compatibility status only when the linked record covers every named gate. Keep each candidate's hardware acceptance record separate from the other candidates' records.

## 8. Fused-kernel parity gate

`overlay/tests/omarchy/fused_parity.json` names every fused `ComputeKernel` (the enum names that match its `fused_kernel_pattern`) and the doctest cases that compare each one against its unfused or composed reference. `scripts/ci/fused_parity_gate.py` enforces it.

- A fused kernel is exact: bitwise equal to its reference. A kernel may carry a tolerance only when it changes the floating-point reduction order on purpose. Its `tolerances` entry states the bound, the reduction-order reason and an existing token-parity receipt.
- A new fused kernel lands with a gate. The `unverified` list holds the kernels that had no differential case when the gate started. It only shrinks: `unverified_cap` equals its length, so adding a name means raising the cap in the diff.
- `.github/workflows/kernel-numerics.yml` runs the gate, and the ruleset "main: kernel numerics spec" requires both of its jobs on `main`. A change that makes a gated fused kernel miss its reference cannot merge.
- The `numerics spec` job runs on every pull request and push to `main`, in seconds and with no GPU: `check`, and `check --negative-control`, which breaks copies of the table five ways (a fused kernel without a gate, a gate naming a kernel that is not a `ComputeKernel`, a gate naming a case that does not exist, a tolerance without its reason and receipt, a grown `unverified` list) and requires each break to be rejected.
- The `FP16 bit-parity` job runs every lavapipe gate within 150 s. It runs when the change touches a kernel input: `overlay/`, `patches/`, `tools/kernel_recheck/sources/`, `mlx.lock`, `scripts/prepare-mlx.sh`, the gate, its tests or the workflow (`scripts/ci/kernel_numerics_scope.py` decides, a test holds that list to every path `scripts/prepare-mlx.sh` reads, and a diff it cannot compute fails the job). A change that touches none of them cannot move a kernel's bits, so the job is skipped and reports success. The workflow has no `paths:` filter, because a required check from a path-filtered workflow is never reported for a pull request the filter skips.
- The `FP16 bit-parity` job then runs `run --negative-control`. Each bit-exact FP16 gate (an FP16 kernel, required or admitted with its base tile; a bit-exact case; no tolerance) runs with the low mantissa bit of the fused output flipped after the kernel dispatched (`overlay/tests/omarchy/parity_negative_control.h`), a step below one bit of the FP16 value, and the case must fail at an assertion. A pass, a skip, a crash, a timeout or a run without the dispatch is not a catch: any `gate_caught: false` fails the job. A gate that has never been broken is unverified.
- The lab Macs also run the full shape sweeps.
- A kernel that needs FP32 operands with `VK_KHR_cooperative_matrix` uses the `g14c-fp32-coopmat` runner. Stock lavapipe does not advertise that operand type. Run the case on a physical G14C B1 with `python3 scripts/ci/fused_parity_gate.py run --build .work/build --runner g14c-fp32-coopmat`. Commit a matching JSON record with the physical device, one passing case, assertion count, dispatched kernel names, and the SHA-256 of each registered source file. CI refuses a missing or stale record. The hardware run refuses skips, missing assertions, the wrong device, and missing dispatches.
- Lavapipe runs with `LP_NATIVE_VECTOR_WIDTH=1024`, so it reports 32-lane subgroups. At its default width of 8 lanes, the Apple kernels decline. A fused-versus-unfused case then compares the unfused path with itself and passes without testing the fused kernel.
- llvmpipe still executes compute at most 16 lanes wide (`cs_type.length = MIN2(lp_native_vector_width / 32, 16)` in `lp_state_cs.c`, Mesa 22.3.6 and the CI runner's Mesa 25.2.8). A 128-wide workgroup runs as eight 16-lane subgroups, so a 32-lane sum of 1..32 returns 392 (the sum of 17..32), not 528. A kernel that splits work by subgroup ID or lane, folds a fixed count of subgroup partials, or shuffles across 32 lanes computes wrong values there and stays on the `unverified` list. Examples are the online-softmax SDPA family and the subgroup Add+RMSNorm kernels. They leave the list when a device with full 32-lane subgroups runs their cases, or when they split work by invocation index and fold `gl_NumSubgroups` partials, as the single-ms and split-ms P1 decode SDPA kernels do. A gated case whose fused kernel and reference both reduce across subgroups still proves that the two agree, not that either is right.
- A case passes only when it ran exactly one test case with assertions and skipped nothing. Its `MLX_OMARCHY_STEP_TIMELINE` must also show a dispatch of every kernel the gate credits it with.


## 9a. Qwen4 and Llama-adjacent shaderstats regression anchors

The focused regression gate pins the two model-level shader paths this
program audits:

- Qwen4: `qwen4-router-fused-topk` runs
  `omarchy_fused_chain_tests` and must dispatch
  `Qwen4RouterFusedTopkRenormBF16` against its composed reference.
- Llama-adjacent attention projection path: `rope-norm-llama-projection`
  runs `omarchy_fast_ops_tests` at the D=128/T=9 projection cell, requires
  `FastRopeNormBF16W128`, and keeps fused `rope_rms_norm` bit-exact against
  the composed `rms_norm -> rope` chain. The gate does not claim a
  model-specific fixture.

`scripts/ci/shaderstats.py` parses AGX/Honeykrisp `shaderdb.log`, RADV
`RADV_DEBUG=shaderstats`, and Intel `INTEL_DEBUG=cs` captures. A required
field absent from a truncated record, or unparseable, makes `summary()`
refuse the record; there is no implicit zero. The unittest controls pin a
truncated record and a malformed field, so a shortened dump cannot be
summarized as a clean run.

## 10. Quantization dispatch parity gate

`overlay/tests/omarchy/quant_dispatch_parity.json` has one row per served weight format (affine Q4, affine Q8, dense BF16), weight layout and row class (decode: one row; prefill: many rows). Each row pairs the dispatch class the pinned Metal backend picks for that operand class with the `ComputeKernel` family the Omarchy backend must dispatch for the same operands. `scripts/ci/quant_dispatch_parity.py` enforces it.

- The rows are exactly the table's matrix. A format, layout or row class leaves the gate only through a visible diff.
- The classes agree. Metal's `dispatch_qmv` class (and `gemv` for dense weights) maps to `QmmVec*` on Vulkan, its `qmm` and `steel_matmul` classes to `QmmPrefill*` / `QmmTile*` and `Matmul*`. Every `require` regex must match a declared kernel of the row's class. An affine row forbids `^Matmul` and a dense row forbids `^Qmm`: a quantized matmul never becomes a dequantize-then-matmul pair, and a dense matmul never becomes a quantized kernel.
- `check` is static and needs no GPU. It validates the rows, the regexes, the class agreement and the affine admission sets (the `bits_` / `group_size_` gate in `QuantizedMatmul::eval_gpu` equals the table's sets). With the prepared tree it also re-derives the Metal side from the pinned sources: the route order in `dispatch_qmm_t`, the `M >= 4` / `K < 1024` ladder in `QuantizedMatmul::eval_gpu`, the `gemv` / `steel_matmul` split in `Matmul::eval_gpu`, and the affine admission sets in `ops.cpp`. An upstream bump that moves any of them fails the check until the table is reviewed. Without the tree the Metal side is reported as unverified; the syntax gate's `gate` job runs the check after `scripts/prepare-mlx.sh`, so CI never passes it unverified.
- `run` executes every row as its own doctest case in `omarchy_quant_dispatch_parity_tests` and reads the dispatch from its `MLX_OMARCHY_STEP_TIMELINE` file. A row passes only when exactly one case ran with assertions and nothing skipped, a dispatched `ComputeKernel` satisfies the row's `require`, none matches its `forbid`, and every kernel in an optional `pin` dispatched. It refuses under `MLX_OMARCHY_CAPS_SIM`: the gate records the real dispatch. CI runs it on lavapipe; the lab machines run `python3 scripts/ci/quant_dispatch_parity.py run --build .work/build` on hardware to add `pin` entries with the measured pick per part.
- `known_gaps` holds the Metal/Vulkan divergences measured when the gate was added, each with the dispatch it recorded, a date and a note. The run accepts a gap row only as that exact failure (a dispatch gap: the case passes and the recorded composition ran; a numerics gap: the case fails the bf16 bound and the recorded kernel ran) and reports it as a known gap. A gap row that passes outright fails the run, so the list only shrinks; `known_gaps_cap` bounds it and adding a gap means raising the cap in the same diff. The first five, measured on lavapipe (Mesa 22.3.6) on 2026-12-21: non-transposed affine weights at M = 64 dequantize and run the dense `MatmulBF16` where Metal runs a native `qmm` kernel (Q4 and Q8); `QmmVecSubgroupBF16` and `MatmulVecBF16` return values outside the bf16 envelope for one row against a non-transposed affine weight and a transposed dense weight.
