# Usage

Back to the [README](../README.md).

Use `mlx-omarchy` as a Python interpreter with the wheel and `mlx-lm`
installed. `mlx-omarchy-demo` is the terminal face of the same chat
app. `mlx-omarchy-chat --resume` reattaches to the resident service
instead of loading the weights again. Use `--prompt "TEXT" --once` for
one terminal turn.

The serve CLI plans before it loads:

```bash
mlx-omarchy-serve catalog list --offline
mlx-omarchy-serve plan qwen3.5-9b-mlx-4bit --context 4096 --offline
mlx-omarchy-serve serve qwen3.5-9b-mlx-4bit --context 4096
```

`plan` reports what fits at a given context. Nothing is
fetched without you asking for it.

## Generation with the patched mlx-lm

```bash
mlx-omarchy -m mlx_lm.generate --model "$MODEL" --kv auto --prompt-copy --prompt "$PROMPT"
mlx-omarchy -m mlx_lm.generate --model mlx-community/Inkling-2-Mini-4bit --discover-drafter
mlx-omarchy -m mlx_lm.generate --model mlx-community/Inkling-2-Mini-4bit \
  --draft-model auto --draft-vocab auto --prompt "$PROMPT"
```

`--kv auto` keeps native precision until the cache reaches 524288 tokens.
Set `--quantized-kv-start N` to switch earlier. The switch packs existing
attention rows into Q8 one layer at a time. It preserves sparse indexer
rows and nested sliding windows. `--kv q8` starts at the first cache update.
`--kv f16` keeps the model's unquantized cache.

`--prompt-copy` uses earlier text to propose up to `--num-draft-tokens`
tokens (maximum seven). The target checks each proposal. No draft model
is necessary. With DFlash2, a match replaces a neural proposal.

`--discover-drafter` reads metadata only. It matches `base_model_relation: drafter`
against the target or its base model. `--draft-model auto` requires
a complete local DFlash2 snapshot. For example, the Inkling target above
matches `RedHatAI/Inkling-2-Mini-speculator.dflash2`. Set `HF_HUB_OFFLINE=1`
to use cached model cards only. You can also pass a local snapshot path.

`--draft-vocab auto` scores the first 32768 IDs plus up to 4096 other
conversation IDs. Use `--draft-vocab FILE` for a [Project Maya](https://github.com/mw00/project-maya)
shortlist of little-endian int32 IDs. Set `--draft-vocab-dynamic N` to change
the extra capacity. The drafter returns to the full vocabulary on overflow.
The target always scores the full vocabulary.

## MoE expert placement (VRAM/RAM)

A discrete Vulkan card exposes two heaps that matter for weights: pure
device-local VRAM (23.66 GiB on an Intel Arc Pro B60) and host-visible
system memory (46.71 GiB on the same card). A plain load never puts weights
in VRAM, and a mixture-of-experts checkpoint larger than the system-memory
heap does not load. Expert placement keeps the hot experts of every layer in
VRAM and the rest in system memory, so the model fits and every layer's
most-routed experts stay on the card. On an Apple GPU under Borealis there is
one unified heap (31.14 GiB on a 64 GB M1 Max, `HK_SYSMEM`) and no pure
device-local heap, so this placement does not apply there; see
[ANY-GPU.md](ANY-GPU.md#expert-placement-on-unified-memory). From a repository checkout:

```bash
# 1. Which experts are hot: run a prompt set and count router picks.
mlx-omarchy scripts/moe_expert_stats.py "$MODEL" --prompts prompts.txt --out stats.json

# 2. Plan: the hot experts per layer that fit the card's VRAM heap
#    (vulkaninfo memoryHeaps[0] size for the card), and the loader environment.
python3 scripts/moe_expert_banks.py plan "$MODEL" --hotness stats.json \
  --device-local-heap-bytes 25400705024 --out plan.json
#    Without a table, --uniform plans a cold start (lowest expert ids first):
#    plan, materialize, profile the placed model, then plan again.

# 3. Materialize a banked copy, one tensor at a time.
mlx-omarchy scripts/moe_expert_banks.py materialize "$MODEL" --plan plan.json --out "$BANKED"

# 4. Load it with the plan's environment.
MLX_OMARCHY_VRAM_WEIGHTS="$(realpath "$BANKED")" MLX_OMARCHY_HYBRID_OFFLOAD=1 \
  MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES="$(python3 -c 'import json; print(json.load(open("plan.json"))["kv_reserve_bytes"])')" \
  MLX_OMARCHY_VRAM_ACTIVATIONS=0 mlx-omarchy -m mlx_lm.generate --model "$BANKED" --prompt "$PROMPT"
```

The banked copy holds the dense weights and the hot experts as `banks.vram`
tensors and the cold experts as `banks.ram` tensors; the backend's loads are
lazy and its fill runs at evaluation, so the patched `mlx_lm.load` evaluates
the dense weights and every `banks.vram` tensor before any `banks.ram`
tensor, and `MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES` from the plan stops the VRAM
fill after the hot banks. Bit-exact against the unbanked checkpoint on both decode and
prefill paths. `scripts/moe_expert_banks.py fixture OUT` writes a banked
random-weight 95B-class `qwen3_moe` with a planted router for machines
without a real checkpoint; see [ANY-GPU.md](ANY-GPU.md#expert-placement-on-unified-memory).

For a materialized sparse checkpoint of at least 95 billion parameters larger
than the card's VRAM, run the smoke test on the selected two-heap device:

```bash
mlx-omarchy scripts/moe_expert_placement_check.py "$BANKED" --smoke-95b \
  --weights-log weights.log --out smoke.json 2>weights.log
```

The test uses `placement_plan.json`, maps activations into host RAM, and
requires 128 generated tokens with Vulkan compute dispatches. It checks
that the hot banks occupy VRAM and the cold banks occupy mapped RAM.
`peak.rss_plus_vram_bytes` adds Linux peak RSS to all device-local weight
allocations logged during the run and must be below `MemTotal`. The MLX
peak already includes mapped weights and is reported separately.

## Parakeet

Parakeet runs the pinned model end to end. The encoder runs on the
ANE; the decoder runs on the GPU.

```bash
mlx-omarchy-parakeet download
mlx-omarchy-parakeet verify
mlx-omarchy-parakeet transcribe recording.wav -o out/
```

`transcribe` refuses rather than guess. Exit 1 and the reason are
printed: missing assets, a hash mismatch, or no ANE. The contract is
in [docs/parakeet.md](parakeet.md).
