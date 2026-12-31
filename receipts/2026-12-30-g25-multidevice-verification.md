# 2026-12-30 — G25 multi-device expert sharding: independent verification (software legs reproduce; hardware leg still not run)

Goal G25: multi-device expert sharding for MoE pools exceeding single-device
VRAM. Done when a **160B+ sparse MoE loads and decodes across two or more
devices**, with a receipt showing per-device expert residency, no
single-device VRAM OOM, and measured decode tok/s.

**Status: the goal's done-when bar is NOT met.** No two-device decode receipt
exists anywhere in this repository's refs. The sharding runtime itself is
implemented and its CPU-side correctness legs reproduce on an independent
host; the branch's own receipt records `hardware_acceptance: "not_run"` with
`per_device_residency_bytes`, `completed_without_oom` and `decode_tok_s` all
null.

## What exists

Branch `agent/g25-multidevice-0ab90c0f` (head `a284be978`), six commits on top
of `main` (`0921bd2c1`), **no pull request**:

| commit | subject |
|---|---|
| `a284be978` | Record sharding supervisor and header-only validation results |
| `512f59678` | G25: defer GPU initialization until pinning and require both ranks to reopen before recording decode |
| `c4b3ed92b` | Record the 176.94B checkpoint split and sharded correctness checks separately from live metrics |
| `c81bf995f` | G25: pin two GPU workers and shard Qwen4-Exp experts and n-gram lookup before allocation |
| `6e1e46a45` | G25: bound peer unified memory to the current routed expert rows |
| `c75e559fd` | G25: prototype two-node Qwen3.5 MoE expert sharding and synchronized decode |

Files: `omarchy_mlx/expert_sharding.py`, `omarchy_mlx/_checkpoint_headers.py`,
`omarchy_mlx/lumi_expert_cache.py`, `scripts/bench_expert_sharding.py`,
`tests/test_expert_sharding.py`, `docs/architecture.md` ("Two-device expert
sharding"), `.github/workflows/collectors.yml`,
`receipts/2026-12-30-g25-multidevice-plan.json`.

The receipt code paths the goal asks for exist in the bench script:
`resident_expert_bytes` per rank (`scripts/bench_expert_sharding.py:199`),
`completed_without_oom` (`:395`) and `decode_tok_s` (`:291`), written by
`_supervise` (`:449`) only after `_reopen` (`:132`) confirms both ranks.
The runtime is two-rank by construction — `omarchy_mlx/expert_sharding.py:309`
rejects any rank other than 0 or 1 — and batch-one
(`omarchy_mlx/expert_sharding.py:1-6`).

## Independent reproduction (this session)

Host `worker-j15` (Linux x86_64, 2 CPU, 20 GB RAM, **no GPU**), detached
worktree of `a284be978`, fresh venv with the stock wheels
`mlx==0.32.5` + `mlx-cpu==0.32.5`, `mlx-lm==0.31.3`, `numpy 2.4.6`,
Python 3.11.2.

```
OPENBLAS_NUM_THREADS=1 PYTHONPATH=<worktree> python -m pytest -q -s tests/test_expert_sharding.py
21 passed in 14.93s
provenance: mlx 0.32.5 mx=0.32.5 verified=match harness=a284be978 \
  core.cpython-311-x86_64-linux-gnu.so=sha256:488b7b2df84f738d \
  libmlx.so=sha256:2ce0d7cd60baff1e
```

```
OPENBLAS_NUM_THREADS=1 PYTHONPATH=<worktree> python -m pytest -q -rs \
  tests/test_expert_sharding.py tests/test_moe_expert_placement.py \
  tests/test_collectors_workflow.py tests/test_capability_sim_guard.py \
  tests/test_device_pool.py tests/test_lumi_expert_cache.py
109 passed, 5 subtests passed in 26.86s
```

Both counts match the branch receipt's `software_checks` (21, then 109 with 5
subtests), and the MLX binary hashes match the receipt's second check exactly
(`core…so=sha256:488b7b2df84f738d`, `libmlx.so=sha256:2ce0d7cd60baff1e`).
The 21 is pytest's own count: `tests/test_expert_sharding.py` defines 16 test
functions, one of them parametrized `bits` × `paged` = 3 × 2, so
15 + 6 = 21 collected.
The receipt names a *patched* MLX-LM 0.31.3 for that leg; this run used the
stock PyPI wheel and reached the same counts.

Transcripts and host probes are archived with SHA256SUMS under
`~/.local/share/apple-silicon-lab/artifacts/codex/g25-multidevice-verify/`.

## What is still missing

1. **No live two-device decode.** The plan receipt states
   `"status": "No dual-GPU allocation. Validation admission refused before GPU
   execution."` and leaves residency, OOM verdict and tok/s null. The bench
   script's `--plan` path never writes those fields, so the receipt is a
   header-only plan plus software checks.
2. **No PR** for `agent/g25-multidevice-0ab90c0f`.
3. **No two-device decode receipt on any ref.** Every `receipts/` file ever
   added on any ref, filtered to `g25`, is 29 files (`git log --all
   --diff-filter=A --name-only -- receipts | sort -u | grep -i g25`): this
   verification receipt plus 28 files in four others, and none of the four is
   a decode across two devices:
   - `receipts/2026-12-30-g25-multidevice-plan.json` — this branch's
     header-only plan, `live_decode` all null;
   - `receipts/2026-12-30-g25-gpt-oss-120b/preflight.json` —
     `"status": "blocked_before_inference"`, 120B, one host, `"measurements": []`;
   - `receipts/2026-12-27-g25-moe-mixed-quant-pass/*` — a quantization-pass
     receipt (17 passed, 1 skipped, no MLX runtime on that guest), no decode;
   - `receipts/2026-12-30-g25-moe-expert-placement/*` — the merged VRAM/RAM
     placement receipt, one device per leg (an Intel Arc Pro B60 and, separately,
     the Apple M1 Max), stating "The 95B leg was not run. No speed claim."
4. **Scale is untested.** The largest fixture in `tests/test_expert_sharding.py`
   is 2 layers × 7 experts at width 64; the planned target is 48 layers × 512
   experts, top-k 10, 176.94B text parameters, 83.05 GB expert pool and a
   38.4 GB file-backed n-gram table. The two-process tests run over pipes on
   CPU MLX, not across two devices.

## Hardware leg: what a two-GPU host must run

The 176.94B plan in the branch receipt is
`mlx-community/Qwen3.8-Flash-Next-Uncensored-oQ5e-mtp` (revision
`c7d915c693e37fa11810d600b617adb4c36ff596`, 25 safetensors files, `qwen4_exp`),
split 16 (driver experts `[0,16)`, paged peer `[16,512)`), which is the run
that would satisfy the goal. Per `docs/architecture.md` and the bench CLI
(`scripts/bench_expert_sharding.py:489-530`) that is:

```
python scripts/bench_expert_sharding.py --model <checkpoint> --split 16 \
  --devices 0,1 --page-peer --budget-gib <driver> --peer-budget-gib <peer> \
  --prompt-ids <ids> --tokens 32 --out receipts/<date>-g25-multidevice-decode.json
```

(`--peer` / `--peer-root` / `--peer-icd` for an SSH worker or a second ICD;
`--plan` is header-only and cannot produce the receipt.)

This leg was not attempted here: `worker-j15` has no GPU (`nvidia-smi` absent,
no `/dev/dri`, no Vulkan ICD) and no route to the GPU hosts (`ssh
spark|esper|tyrell|codex-a` all time out or return "No route to host"). It
needs a host with two GPUs and the checkpoint staged.
