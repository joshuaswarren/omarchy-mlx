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
