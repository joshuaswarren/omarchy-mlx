# M4 Pro (G16S) small-M prefill: one-paste A/B

The fix itself is #1728 (`e68ea1f2aa`): bf16 4-bit prefill products with 9 to
255 rows are padded to the next fast row count, on by default for G16S. Its
measurements on an M4 Pro are in
`receipts/2026-12-04-m4-pro-g16s-qmm-pad-rows/`. This folder adds a repeatable
A/B for that part. It has not been run on hardware yet.

It compares row padding off (`MLX_OMARCHY_QMM_PAD_ROWS=0`) with the shipped
default (nothing set), in the order off, default, default, off.

## Run it on the M4 Pro

```sh
cd ~/src/mlx-omarchy/receipts/2026-12-23-g412-g16s-small-m-ab/tools &&
HF_HUB_OFFLINE=1 ~/.local/share/mlx-omarchy/venv/bin/python ab.py | tee g412-ab.txt
```

It needs a build with `e68ea1f2aa` or later, `mlx-community/Qwen3-8B-4bit` in
the local cache, and an otherwise idle GPU. Set `MODEL` for another model.

## Reading the result

- `VOID`: a single 24-row product is not at least 1.2x faster by default, so
  the switch did not take effect. On record it is 1.66x (6.42 against 3.86 ms).
- `FAIL`: a generated token differs between any two runs, the 23-token prompt
  gains less than 5 %, or any prompt gets more than 5 % slower.
- `PASS`: none of these.

The first repetition of every process is dropped as warm-up. On record, prompts
of 13 and 25 tokens gained 24 % and 35 %. A 521-token prompt has 520 rows and
is not padded, so it should not change.

`python3 test_ab.py` checks the verdict and the arm settings without a GPU.
