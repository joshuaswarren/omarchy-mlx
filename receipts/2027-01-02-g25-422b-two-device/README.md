# 2027-01-02 — G25: NemoChonk 422B sparse MoE decoded across two devices (Apple M1 Max GPU + Arc Pro B60, paged expert rows)

Goal G25: a 400B sparse MoE loads and decodes across two devices via unified
memory, with measured tok/s recorded.

**Status: header planning complete on the real shards; the decode leg is
staged behind two fleet gates** (an sshfs mount on jw16 needing an approved
authorized_keys append, and a quiet window on the B60, currently held by
another lane's llama-server). No tok/s claim yet; this file is updated with
the decode JSON, rate log, and SHA256SUMS after the leg.

- Checkpoint: `mlx-community/NemoChonk-Flash-422B-A24B-Preview-oQ4e-mtp`
  (mistral_large5, 435.47B params, 422.29B text parameters, 36 MoE layers,
  512 routed experts, top_k 10, 4-bit affine U32-packed, 242.9 GB on disk).
- Host pair: jw16 — driver Apple M1 Max GPU (Borealis Vulkan), peer Intel
  Arc Pro B60 (mesa Vulkan) on one host, `--devices 2,0 --peer-icd
  intel_icd.json` (vulkaninfo enumeration probed 2027-01-02: 0=B60,
  1=RTX 5060 Ti, 2=Apple M1 Max).
- Branch: `agent/g25-422b-two-device` (ba4d6e727 + a85dcde01), vendored
  `mistral_large5` model + two-device harness extensions; tests 24/24 on the
  dev box, mistral subset 3/3 on jw16's leg venv
  (`~/g25-422b/venv-c`: fleet mlx-lm 0.31.3 fork + mlx_omarchy
  0.34.0.dev+2de145dafb).
- Pre-registered experiment: notebook entry
  `20270101T235406Z-jw16-g25-422b-two-device` (split=8, page-peer, budget
  26 GiB driver, sshfs rate gate 100 MB/s, quiescence discipline).

## Header plan (real shards, jarvis CPU pass)

`bench_expert_sharding.py --model <ckpt> --plan --split 8`
(artifact `plan.json`, sha256 636526f2...b1e90 over the manifest):

| rank | weight bytes | expert bytes |
|---|---|---|
| driver (Apple) | 21,016,978,604 | 3,369,074,688 |
| peer (B60, paged) | 212,251,705,344 | 212,251,705,344 |

Driver resident = dense 17.6 GB + expert rows [0,8) at split 8 — 19.6 GiB
against the 26 GiB budget. The peer pages only the routed rows per layer per
token (4.21 GB worst case for a 10-expert token fully routed remote;
per-row 11.70 MB); paged reads run over sshfs from jarvis and are INCLUDED
in the measured decode interval, cold and warm segments reported separately.

En-route finding: the real shards store switch_mlp w1/w2 scales as U8
(e8m0-style byte exponents; 72 tensors). The header validator accepted only
BF16/F16/F32/U32/I64 and rejected the checkpoint at plan time; U8 added in
a85dcde01 (24/24 tests re-run green).

## Software verification (pre-leg)

- `tests/test_expert_sharding.py` 24/24 on the dev box (no omarchy wheel):
  mistral_large5 header planning, resident and paged two-process splits
  match the unsharded reference exactly (greedy token ids and per-row switch
  outputs), qwen4_exp regression suite intact.
- jw16 leg venv: mistral subset 3/3; four quantized qwen two-process tests
  fail only with the omarchy wheel active (wheel quantized-router numerics
  produce an all-remote pick set and upstream `qwen3_5.py:208` cannot
  reshape an empty local batch; documented for the quant lane, not a G25
  regression).
- jw16 stack: worktree at a85dcde01, patches applied (0.31.3 series),
  vendored model staged, `wait-quiet.sh` + `run-leg.sh` staged under
  `~/g25-422b/` (rate probe + gate first, then the timed leg).

## Decode leg (pending)

To be filled after the leg: sshfs rate log, decode JSON (tok/s cold/warm,
per-rank residency, paged payload peaks), placement logs, dmesg, SHA256SUMS
under `~/.local/share/apple-silicon-lab/artifacts/cez/g25-422b-two-device/`.
