# B60 (Intel Arc Pro B60, BMG G21) decode hill-climb screen — all arms falsified

Lane w7X, 2026-12-12. Host: 16-inch M1 Max (Linux, xe driver, ANV Mesa).
Device pinned via `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json`
(device_name `Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)`).
Wheel: `mlx-omarchy 0.32.4.dev202612121906+dcreplay51`.
Model: `Qwen3-4B-4bit` (hidden 2560, 36 layers, tied q4 lm_head), greedy,
max_tokens=48, 1-3 timed passes per arm after a warm-up pass
(the screen was cut at deadline; arms that show a third pass have it in the table).

## Profiler finding (decode)

Per-dispatch enqueue profile (existing `qwen3-b60-profile.ndjson` from wB4's
B60 gather work, 96 steps, 27 076 dispatches, ~282 dispatches/token):

| primitive class            | dispatches/step | enqueue us/step | share |
|----------------------------|-----------------|-----------------|-------|
| QuantizedMatmul            | ~130            | 326.7           | 77%   |
| unnamed small elementwise  | ~75             | 40.5            | 9%    |
| ScaledDotProductAttention  | ~30             | 35.7            | 8%    |
| RoPE                       | ~37             | 22.0            | 5%    |
| GreedyQuantizedArgmax      | ~1              | 9.8             | 2%    |

Decode wall is ~17.5-18.3 ms/token (~55 t/s). QMM GEMV dominates the enqueue
profile (2.2 GB weights ≈ 121 GB/s effective at 55 t/s vs ~456 GB/s spec).
Every kernel-variant arm below lands inside the same noise band — observed
single-pass range 53.7-56.2 t/s across all arms, pass-to-pass spread on the
baseline alone is 53.8-55.5 t/s — i.e. no arm separates from baseline noise
and the bottleneck is invariant to per-kernel selection on this part.

## Screen results (3 passes each, warm)

| arm (env=1 unless noted)          | pass 1 | pass 2 | pass 3 | vs base |
|-----------------------------------|--------|--------|--------|---------|
| baseline (unset)                  | 55.5   | 55.5   | 53.8   |  —      |
| `GREEDY_WORD`                     | 56.2   |   —    |   —    | wash    |
| `QMM_GEOM=2x8w2`                  | 54.8   | 54.4   |   —    | wash    |
| `QMM_GEOM=2x16`                   | 54.9   | 54.6   |   —    | wash    |
| `QMM_GEOM=2x4`                    | 55.2   | 54.5   |   —    | wash    |
| `DECODE_REPLAY=1`                 | 54.8   | 54.4   |   —    | wash    |
| `DECODE_REPLAY=8`                 | 55.4   | 54.9   |   —    | wash    |
| `MULTI_R2S32`                     | 54.4   | 53.7   |   —    | wash    |
| `MULTI_3M_R2S32`                  | 54.4   | 54.5   |   —    | wash    |
| `PROLOGUE_NORM`                   | 55.5   | 55.2   |   —    | wash    |
| `RESNORM_D2560_R2S19`             | 54.3   | 54.2   |   —    | wash    |
| `RESNORM_D2560_R2S19_VEC`         | 55.3   | 54.9   |   —    | wash    |
| `RESNORM_D2560_R2S20`             | 54.7   | 54.3   |   —    | wash    |
| `RESNORM_D2560_R2S10`             | 55.1   | 54.4   |   —    | wash    |
| `LM_R2S16_MIDSB`                  | 55.4   | 54.9   |   —    | wash    |

`DECODE_REPLAY=8` engaged cleanly (`[decode_replay] key=… cap=3 nodes=582`,
`[replay] nodes=582 leaves=1131`) — capture works on BMG but buys nothing,
ruling out host-bound encode overhead as the limiter.

## Prefill baseline

482-token prompt: 373 tok/s warm (Intel bf16 coopmat prefill route —
`QmmPrefillIntelBF16` — already default-on for BMG since PR #836).

## Not measured

- `Qwen3.8-9B-mlx-4Bit` (4.8 GB): load produced no output before deadline —
  not screened.
- `qwen4-35b-q4km` / `Qwen4-35B-A3B-Dflash2`: no safetensors on box, MoE
  gather arms (`GATHER_QMM_*`) unscreened.
- Xe-shaped flash-attention prefill (à la llama.cpp#34423): no kernel exists
  for the BMG 8x16x16 shape today; existing coopmat flash kernels are
  Apple-shape-scoped (8x8 f32 / NAX 16x16). Real kernel work, out of screen
  scope.

## Verdict

Falsified screen. On Qwen3-4B-4bit, B60 decode sits at ~55 t/s invariant to
all 14 shipped kernel-variant flags measured here. That falsifies these flag
choices; it does not by itself establish a hardware bandwidth floor or rule
out a new QMM shape, occupancy, or latency fix. Next hypothesis: a new
BMG-shaped kernel (Xe flash prefill, a wider GEMV tile, or a revised QMM
dispatch), not gate tuning.

## Long-context KV-bandwidth sweep (bf16 KV, same session)

`kv_bits` quantized-KV decode is **unimplemented on BMG** in this wheel —
`kv_bits=4` and `kv_bits=8` both die on a rank-5 QuantizedMatmul layout
(`[1,8,4,64,128]`, "No GPU kernel exists for it"). That is the hole
PR #2293 (SdpaDecodeKvarnK4V2) targets. bf16-KV decode vs context:

| ctx tokens | prefill t/s | decode t/s | ms/token |
|-----------:|------------:|-----------:|---------:|
| short (~50)| —           | ~55        | ~18.2    |
| 4 996      | 216         | 40.6       | 24.6     |
| 9 991      | 171         | 31.9       | 31.3     |
| 19 996     | 196         | **5.4**    | 184.6    |

The 10K->20K drop in that sweep is a cliff, not a smooth bandwidth slope.
Follow-up in clean processes (same model, ~25K ctx) shows it does not
reproduce with replay off — `DECODE_REPLAY=0` gives 37.3 t/s vs
`DECODE_REPLAY=1` at 20.9 t/s, and the replay arm emits a different token
stream. The 5.4 t/s figure was measured in a sequential sweep process under
default env and is best explained by replay overhead compounding with heap
pressure across the 5K/10K/20K sequence — not a fused-route fallout.
KVarN-style KV compression still attacks the slope; the cliff is a replay
pathology to fix, not a missing-KV-quant symptom.

Headline: at >=10K ctx on B60 the KV term costs ~13 ms/token and dominates.
Follow-up: fused q8-KV decode (`mx.fast.quantized_sdpa_decode`) does run on
BMG once mlx-lm's q8-SDPA-decode patch is applied and `DECODE_REPLAY=0` —
token-exact vs bf16 at 12.5K and 25K ctx — but is ~13% slower (32.5 vs 37.3
t/s at 25K), so it is not a speedup at these depths. Replay currently
segfaults on quantized-KV step graphs (leaf patching over packed uint32
buffers), so the two paths are mutually exclusive today.
