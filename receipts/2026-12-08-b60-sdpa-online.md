# B60 (BMG G21) decode SDPA: single-dispatch online-softmax default to 3071 keys

2026-12-08. Lane w80. Verdict: **online-softmax is the measured BMG default
through 3071 keys** (PR branch `w80/b60-sdpa-online`).

## Environment

- Lab box (name withheld); kernel `7.3.0-2-20261110.1-lab-ARCH`
- Intel Arc Pro B60 (BMG G21), PCI 0001:05:00.0, ANV Mesa `26.3.1-arch1.3`,
  apiVersion 1.4.363, deviceID `0xe211`
- Isolation: `flock /tmp/b60-gpu.lock` per leg;
  `VK_ICD_FILENAMES=intel_icd.json` pins B60-only enumeration;
  `MLX_OMARCHY_FOREIGN_ICD=intel_icd.json`, `MLX_OMARCHY_ALLOW_NON_APPLE=1`
- Wheel: `mlx-0.32.4.dev202612080200+diag.06a23b8` (this branch's head,
  installed in `~/.venvs/w80-b60`); route forced per leg with
  `MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS=0` (legacy route) vs `=100000` (forced
  online). `MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS` unset on BMG selects online
  for <= 3071 keys by this PR's entry.
- mlx-lm 0.32.0 with `scripts/apply-mlx-lm-patches.sh` applied
- Model: `Qwen3-4B-4bit` affine-g64, `model.safetensors` sha256
  `e240c0bdc0ebb0681bf0da0f98d9719fd6ebe269a3633f81542c13e81345651d`,
  `config.json` sha256
  `b5efdcf3b0035a3638e7228dad4d85f5c4a23f156eb7cdb0b44c8366a5d34d9b`,
  `tokenizer_config.json` sha256
  `253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0`
- Workload: `scripts/profile_generate.py --max-tokens 128 --temp 0
  --seed 0 --markers <f>`, `MLX_DISABLE_COMPILE=1`, greedy decode,
  per-dispatch NDJSON via `MLX_OMARCHY_GPU_PROFILE`

## Provenance (scripts/mlx_provenance.py, `~/.venvs/w80-b60`)

Command: `~/.venvs/w80-b60/bin/python scripts/mlx_provenance.py`

```json
{
  "dist": "mlx-omarchy",
  "verified": "match",
  "mismatch": null,
  "files": [
    {"path": "mlx/core.cpython-314-aarch64-linux-gnu.so",
     "label": "mlx.core extension",
     "sha256": "150fba977f3b3c13788127aa3a603dbbbd7d355299edb769c52bfb921300523d",
     "record_sha256": "150fba977f3b3c13788127aa3a603dbbbd7d355299edb769c52bfb921300523d",
     "match": true},
    {"path": "mlx/lib/libmlx.so",
     "label": "mlx/lib/libmlx.so",
     "sha256": "28806a1c6652956a7bc85a97bf0290780beee2a956c9f116b4e19e91993be400",
     "record_sha256": "28806a1c6652956a7bc85a97bf0290780beee2a956c9f116b4e19e91993be400",
     "match": true}
  ],
  "dist_version": "0.32.4.dev202612080200+diag.06a23b8",
  "mx_version": "0.32.4.dev202612080200+diag.06a23b8",
  "version_match": true
}
```

## Crossover map (decode GPU busy, 128 tokens, `+diag.06a23b8`)

Single-process legs, `flock`-serialized, GPU warm. `off` =
`MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS=0` (legacy route), `onl` = `=100000`
(forced online). ctx is the measured prompt token count.

| ctx | legacy route | legacy busy | online busy | delta | greedy |
|-----|--------------|-------------|-------------|-------|--------|
| 242 | SdpaDecodeNativeBF16Hd128 (mean 266.7us) | 6073.4 ms | 2205.4 ms | **-63.7%** | diverges @char 506 |
| 979 | SplitP1VR4/P2 | 2465.1 ms | 2210.4 ms | **-10.3%** | identical |
| 1300 | SplitP1VR4/P2 | 2473.2 ms | 2216.4 ms | **-10.4%** | diverges @char 227 |
| 2600 | SplitP1VR4/P2 | 2347.4 ms | 2337.8 ms | -0.4% | diverges @char 179 |
| 3892 | SplitP1VR4/P2 | 2477.8 ms | 2447.4 ms | -1.2% | identical |
| 5200 | SplitP1VR4/P2 | 2487.8 ms | 2521.3 ms | +1.3% | diverges @char 327 |

- The native route's 266.7us `SdpaDecodeNativeBF16Hd128` (~9x the online
  kernel's 29.9us) drags the whole decode window ~2.8x; the <512 band is
  the largest win.
- Crossover sits between 3892 (still -1.2%) and 5200 (+1.3% loss). The
  3071 cap keeps the default inside the measured win/parity band.
- Default-route confirmation (env unset, ctx~1300): dispatches
  `SdpaDecodeOnlineSg32BF16Hd128`, decode busy 2220.7 ms, 21.60 ms/tok —
  consistent with the forced-online leg above.

## Greedy honesty

Greedy completions are **not bit-exact**: 4/6 ctx points diverge from the
legacy route's output (first diffs at chars 179-506; borderline argmax
flips, coherent text both sides). 2/6 identical. The online softmax itself
is numerically sound (companion defect receipt: 0/390 argmax flips on the
6-prompt logit probe vs the native route on this wheel, mean KL
1.2e-4..6.6e-4, max|dlogit| <= 1.41); the flips here are downstream
accumulation over 128 generated tokens, same class of divergence accepted
for prior online-route defaults on Apple parts.

## Numerics gate vs independent reference (wB4 request)

Reference: model dequantized to fp32 (`mlx_lm.utils.dequantize_model`),
one full-sequence forward per prompt on `mx.cpu`, stats in numpy fp64.
GPU legs: teacher-forced decode under each route on the same wheel
(`+diag.06a23b8`), same prompts, same 256 teacher tokens/prompt.
4 prompts (real ctx 242/979/1300/2600) x 256 forced steps = 1024
positions. Harness validated per docs/numerics-gate.md: identical
teacher token sets across all three runs; no negative top-2 gaps in
reference stats; teacher-forced decode PPL of the legacy route matches
its prefill PPL on the same text (p0 1.0832/1.0832, p1 1.3331/1.3343,
p2 1.2257/1.2288, p3 1.3573/1.3555; max dev 0.25%).

| metric | legacy route | online route |
|---|---|---|
| top-1 agreement vs fp32 ref | 1013/1024 = 98.93% | 1017/1024 = 99.32% |
| argmax flips vs ref | 11 | 7 |
| flips at <=2 bf16 ULP margin (near ties, do not count) | 10/11 | 6/7 |
| counted flips | 1 (p1:187, 9 ULP) | 1 (p1:187, 10 ULP) |
| mean |dlogprob| vs ref | 0.0140 | 0.0090 |
| S=1 PPL deviation vs ref | -0.019% to -1.955% | +0.026% to +0.154% |
| max |chosen-token logprob gpu-ref| | 5.02 (flip site p2:101) | 0.289 |

- Route-vs-route top-1 agreement (legacy vs online): 1018/1024 = 99.41%.
- Per-op check: real decode operands captured at k_len=1301
  (q 1x32x1x128, k/v 1x8x1301x128, GQA repeat 4x), replayed under both
  routes vs an fp64 CPU reference: legacy max_rel = 3.6e-4, online
  max_rel = 3.6e-4 (identical error; old-vs-new output delta = 0.0).
- Every argmax flip occurs at a top-2 margin <= 10 bf16 ULPs of the
  top logit; most are exact bf16 ties. The single large chosen-token
  logprob delta (5.02 nats) is at a legacy-route flip site where the
  reference ranked the teacher token low; the online route did not
  flip there.
- GPU top-2 gaps carry sign ordering noise (backend `topk` does not
  order the k=2 pair); magnitudes are the margins used above.
- The single counted flip (top-2 margin > 2 bf16 ULP) is the same
  site for both routes: p1 step187, margin 9-10 ULPs -- both GPU
  routes disagree with the fp32 reference there by the same class of
  borderline decision; the new kernel does not add failures.
- Gate verdict (docs/numerics-gate.md): the online route's error
  against the independent reference is equal to or better than the
  legacy route's on every check -- per-op error identical (3.6e-4),
  top-1 agreement higher (99.32% vs 98.93%), counted flips equal (1),
  PPL deviation tighter. PASS.

Raw data: `~/scratch/w80-b60-runs/{teacher,tf-off,tf-onl,tf-ref}.json`,
`ng_{teacher,tf,ref,analyze,sdpa_capture,sdpa_replay,sdpa_compare}.py`
on the bench host.

## Contamination note

An unrelated resident `llama-server` holds ~17 GB B60 VRAM (zero dispatch,
verified idle) and `strata-inkling` serving jobs hit two `xe` GT job
timeouts at 19:57 and 20:19 during early legs; legs measured inside those
windows inflated ~5-8x and were discarded (files `r2-400/2k/3k-*` from the
first sweep; the table above uses the clean re-runs `r3-*` and `r2-4k/8k-*
` which replicate the pre-incident `+diag.9da1812` figures within ~1%).

## Reproduction

```bash
cd ~/scratch/w80-b60-runs   # prompts prompt-{s,400,2k,3k,4k,8k}.txt
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json \
  MLX_OMARCHY_FOREIGN_ICD=intel_icd.json MLX_OMARCHY_ALLOW_NON_APPLE=1 \
  MLX_DISABLE_COMPILE=1 MLX_OMARCHY_NO_MLXLM_WARNING=1
flock /tmp/b60-gpu.lock env MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS=<0|100000> \
  MLX_OMARCHY_GPU_PROFILE=$PWD/<tag>.jsonl \
  ~/.venvs/w80-b60/bin/python ~/scratch/w80-b60/scripts/profile_generate.py \
    --model /home/joshuawarren/models/Qwen3-4B-4bit \
    --prompt "$(cat prompt-<ctx>.txt)" --max-tokens 128 --temp 0 --seed 0 \
    --markers $PWD/<tag>.markers.jsonl
~/.venvs/w80-b60/bin/python ~/scratch/w80-b60/scripts/profile_analyze.py \
  <tag>.jsonl --markers <tag>.markers.jsonl
```
