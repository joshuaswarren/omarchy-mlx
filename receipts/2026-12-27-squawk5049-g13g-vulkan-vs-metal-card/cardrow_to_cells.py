#!/usr/bin/env python3
"""cardrow_to_cells.py — split a `wheel_card_row.py` receipt into the per-cell
files `scripts/m3_compare_card.py` reads.

The Vulkan leg writes one `cardrow-<model>-ctx<n>.json` holding both modes;
the macOS twin (`m3_macos_baseline.py`) writes `decode-<model>-<ctx>.json` and
`prefill-<model>-<ctx>.json`. This writes the Linux side in the twin's shape,
under the same names, so the comparator can verify the pair:

    python3 cardrow_to_cells.py OUTDIR cardrow-2b-ctx512.json
    python3 scripts/m3_compare_card.py --linux OUTDIR/decode-2b-512.json \
        OUTDIR/prefill-2b-512.json --macos <macos out>/decode-2b-512.json \
        <macos out>/prefill-2b-512.json --chip "13-inch M1 (G13G)"

Nothing is recomputed: every field is copied from the receipt.
"""
import json
import sys
from pathlib import Path

# The card's model labels, as scripts/wheel_card_row.py and
# scripts/m3_macos_baseline.py name them.
LABELS = {
    "SiddhJagani/Qwen3.8-2B-mlx-4Bit": "2b",
    "mlx-community/Qwen3-4B-Instruct-2507-4bit": "4b",
    "mlx-community/Qwen3.5-9B-MLX-4bit": "9b",
}


def cells(cardrow: dict) -> dict:
    """{filename: cell} for the two modes of one card row."""
    label = LABELS.get(cardrow["repo"], cardrow["repo"].rsplit("/", 1)[-1])
    ctx = cardrow["ctx"]
    common = {k: cardrow[k] for k in
              ("repo", "revision", "prompt", "ctx", "input_sha256",
               "warmups_discarded")}
    common["decode_tokens"] = cardrow["decode_tokens"]
    common["side"] = "linux"
    out = {}
    for mode in ("decode", "prefill"):
        body = cardrow[mode]
        out[f"{mode}-{label}-{ctx}.json"] = {
            **common,
            "mode": mode,
            "timed_tok_s": body["timed_tok_s"],
            "median_tok_s": body["median_tok_s"],
            "output_sha256": body["output_sha256"],
            "output_ids": body["output_ids"],
            "all_outputs_identical": body["all_outputs_identical"],
            "mlx": cardrow["mlx"],
            "mlx_lm": cardrow["mlx_lm"],
            "boot_id": cardrow["boot_id"],
            "runner_sha256": cardrow["runner_sha256"],
        }
    return out


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(args[0])
    out.mkdir(parents=True, exist_ok=True)
    cardrow = json.loads(Path(args[1]).read_text())
    for name, cell in cells(cardrow).items():
        (out / name).write_text(json.dumps(cell, indent=2) + "\n")
        print(out / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
