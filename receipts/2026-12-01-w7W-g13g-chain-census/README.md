# R65 re-run: 13-inch (G13G, jwm1) elementwise chain audit at bf2035e — the updated chain table

Date: 2026-12-01. Host: jwm1 (13-inch M1, G13G B1). Workload: Qwen3.8-2B-4bit
(`SiddhJagani/Qwen3.8-2B-mlx-4Bit`, snapshot `0867d98b`, hybrid qwen3_5:
24 layers = 18 linear-attention (GDN) + 6 full-attention, hd 256),
greedy decode, 32 tokens, `--raw-prompt`, MLX_DISABLE_COMPILE=1, HF_HUB_OFFLINE=1.

This is the same audit as `receipts/2026-11-29-g13g-elementwise-chain`,
re-run at head `bf2035e0` because the fusion candidates that receipt ranked
have since landed (ResNorm epilogue, balanced QKV, gate_up+SwiGLU, GDN Sg32).

## Instrument change (load-bearing caveat)

The 2026-11-29 audit counted dispatches from the release wheel's
`MLX_OMARCHY_STEP_TIMELINE` ring. At this head the ring records **zero**
`cmd_record/dispatch` events: dispatches are now recorded into the encoder
tape (`node.descriptor_set` early return, encoder.cpp) before the
ScopedEvent runs. The release ring still reports submits, waits, and
descriptor writes — but the dispatch census now needs a diagnostics wheel
(`scripts/build-wheel.sh --diagnostics`) + `MLX_OMARCHY_GPU_PROFILE` +
`scripts/chain_census.py`. The earlier 124/token number was the
non-tape-path event count, an undercount of the true total.

## Measured numbers (diagnostics wheels, GPU_PROFILE census)

| Wheel (stamped commit) | Dispatches/token | ms/token (median) | tok/s |
|---|---|---|---|
| `0.32.4.dev202611300721+diag.197b068` (Nov-30) | **207** | 28.86 | 34.6 |
| `0.32.4.dev202612012330+diag.bf2035e` (this run) | **155** | 25.81 | 38.7 |

Same model, same prompt, same mlx-lm 0.31.3 + same HEAD patch series on
both sides — the delta is backend-only. A/B stamp check: two different
`+diag.<commit>` stamps, each matching its intended tree. Release wheel
`0.32.4.dev202612011955+a4a4d5b` on the same workload: **19.84 ms/token =
50.4 tok/s**, ~2.2 submissions/token (76 queue_submits / 35 step
windows). The a4a4d5b↔bf2035e0 delta is four commits (inkling2
wave-3/4, f32-coopmat shape gate, torch dtype lowering) — none touch the
qwen3_5 decode path.

`chain_census.py` chain result, both heads: **chains>=2: 0** — the
elementwise ops are interleaved between GEMV/attention dispatches; they
never formed back-to-back dependent runs under the census's strict
definition. The table below uses the prior receipt's broader
"chain member" class (norm + residual add + gate mul + copy).

## Per-token kernel census, decode median

197b068 → bf2035e, per layer-set of 24:

| Kernel (name from compute.h at each commit) | old /tok | new /tok | what it is |
|---|---|---|---|
| QmmVecQ4MultiSubgroup (R2S16 → R2S8W2Upfront) | 96 | 24 | projections: 4 qmm/layer → **1 fused in_proj/QKV** |
| FastRmsNormAppleBF16 | 49 | 0 | standalone norms → folded into GEMV epilogue |
| QmmVecQ4ResNormVec4BF16R2S16W2Fast | 0 | 48 | **new**: GEMV + residual-add + next-RMSNorm epilogue (2/layer) |
| QmmVecQ4SwigluBF16R1S8W2Fast | 0 | 24 | **new**: fused gate_up + SwiGLU single dispatch (1/layer) |
| GatedDeltaDecodeConvNorm (Pf → Sg32) | 18 | 18 | GDN decode, still 1/linear layer |
| FastRopeNormAppleBF16 | 12 | 12 | q/k norm+rope, 2/full-attn layer |
| SdpaDecodeNativeBF16Hd256 | 6 | 6 | 1/full-attn layer |
| CopyGeneralBF16 | 6 | 6 | KV cache write, 1/full-attn layer |
| UnaryVecBF16 + BinaryVecBF16 | 6+6 | 6+6 | attn_output_gate sigmoid+mul, per full-attn layer |
| Take/Dequant/EltLite + lm_head tail | ~8 | ~5 | embed/lm_head/argmax |
| **Total** | **207** | **155** | |

Per-layer map at bf2035e: GDN layer (x18) = in_proj + GDN kernel +
SwiGLU-qmm + 2 ResNorm GEMV ≈ 5 dispatches. Full-attn layer (x6) =
QKV + 2 rope-norm + SDPA + CopyGeneral + Unary + Binary + SwiGLU-qmm +
2 ResNorm GEMV ≈ 10 dispatches. Tail = embed gather + lm_head +
LogSumExp + BinarySimple + ArgReduce = 5.

## Elementwise chain share — the row's question

| Cut | 197b068 | bf2035e |
|---|---|---|
| strict census class (Elementwise/Cast/Copy/Select/Compare/Fill) | 6/207 = 2.9% | 6/155 = 3.9% |
| broad chain-member class (norm + residual + gate + copy) | 72/207 = 34.8% | 18/155 = 11.6% |
| dependent runs of >=2 elementwise dispatches | 0 | 0 |

The 60-74% chain-share premise the row names does not hold at either
head under direct count — the Nov-29 estimate (~58%) was reconciled to
the undercounted ring total. What did move: every fusion candidate the
old table ranked has landed — the two standalone norms per layer are
gone into ResNormVec4 epilogues (−48 dispatches), QKV/in_proj is one
dispatch instead of four (−72), gate_up+SwiGLU is one dispatch (−24 net
of the two o_proj/down GEMVs moving to epilogue form). Remaining
chain members: the attention output-gate sigmoid+mul pair and the KV
copy (12/token, all on the 6 full-attention layers) — the next fold
candidate is the gate pair into the o_proj ResNorm epilogue, and the KV
write into the rope/value producer (producer-direct already covers the
GDN side).

## Provenance

- host jwm1: kernel `7.3.0-2-20261110.1-lab-ARCH`, mesa git sha `1650fc1a33`,
  Vulkan device `Apple M1 (G13G B1)` (profile meta line)
- wheels: `+diag.197b068` (installed at t7/venv-main, file-copied into a
  scratch venv), `+diag.bf2035e` (built this session at worktree HEAD),
  release `+a4a4d5b` (w7Q build, provenance sha-matched)
- commands: `flock /tmp/m1-gpu.lock` + `profile_generate.py --model
  <2B snapshot> --max-tokens 32 --temp 0 --seed 0 --raw-prompt` with
  `MLX_OMARCHY_GPU_PROFILE` (diag runs) or `MLX_OMARCHY_STEP_TIMELINE`
  (release run); analysis `chain_census.py --compute-h` with compute.h
  at each wheel's own commit
- artifacts: `profile.jsonl` (bf2035e), `profile-old.jsonl` (197b068),
  `steps-rel.ndjson` (release ring), `markers-*.jsonl`
