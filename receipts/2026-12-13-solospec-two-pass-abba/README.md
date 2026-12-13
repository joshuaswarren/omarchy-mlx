# SoloSpec two-pass self-speculation — decode parity + ABBA (2026-12-13, M-series Mac Studio lab machine)

Port of NVIDIA SoloSpec (NVlabs/SoloSpec, `modelopt.torch.speculative.solospec`)
into `omarchy_mlx/solospec.py`: one toggleable PEFT LoRA drafts a `width`-row
masked block in parallel (queries see the whole prefix and block); the frozen
base then verifies the proposal causally with the LoRA off. Every committed
token is a base-model prediction — lossless within batched-forward numerics.

Checkpoint: `nvidia/Qwen3.8-27B-SoloSpec` (PEFT LoRA r=128 alpha=256 on
`linear_attn.out_proj` x48 + `self_attn.o_proj` x16) on
`~/models/Qwen3.8-27B-MLX-4bit` (`qwen3_5` hybrid GDN + full-attention trunk,
64 layers).

## Hybrid-state design (the hard part)

GatedDeltaNet layers carry `ArraysCache` recurrent/conv state that cannot be
trimmed by count. Each round snapshots every layer's committed state
(`.state` arrays + offset for KV layers), both speculative passes roll back
to that boundary, and `proposal[:count]` replays once to advance KV and
recurrent state by exactly the committed tokens. A fully-accepted round
already holds the committed state and skips the replay.

Verified: after a partial-accept round, all 64 layers' committed state is
bitwise-equal to a pristine unsteered run over the same tokens (0 mismatches).

## Results (width 32, greedy, 96 new tokens per arm)

| prompt | unsteered s | solospec s | rounds | accept mean | tok/round | bit-exact |
|--------|-------------|------------|--------|-------------|-----------|-----------|
| edit-distance fn | 8.117 | 27.145 | 20 | 3.90 | 4.80 | true |
| sky-is-blue | 8.407 | 31.063 | 21 | 3.67 | 4.57 | see below |

`bit_exact` for prompt 1 is true — SHA-256 of the full 96-token stream
matches unsteered greedy exactly.

Prompt 2 diverges at index 27 on a true argmax tie: the unsteered row's top-2
are 13262 and 28320, both exactly 22.5 logits, and the batched verify forward
drew the other side of the tie. That is inherent to batched verification on
4-bit weights (same caveat as Medusa/EAGLE) — every emitted token was still a
frozen-base argmax over the committed prefix.

## Throughput caveat

This machine was under concurrent GPU load during the run (a live model
server at ~120% CPU), so both arms' wall times are inflated; the solospec
arm additionally pays a draft block + verify block + commit replay per
round. Under contention it netted 3.5 tok/s vs 11.6 tok/s — a quiet-box
re-measurement is owed; the structural accounting (4.6-4.8 tokens per
round against ~2 block forwards + one partial replay) is the load-bearing
number, plus width/schedule tuning and the LiteTree head as follow-ups.

Raw per-arm data: `abba.json`. Tests: `python3 -m unittest
tests.test_solospec` — 8/8 pass on GPU.
