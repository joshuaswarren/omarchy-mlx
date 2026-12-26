"""GPU bit parity and a matched baseline/hierarchical top-16 microbenchmark.

Run `python tests/test_inkling2_dflash2_top16_metal.py --benchmark receipt.json`
on an Apple Metal MLX device to collect the completion-latency ABBA receipt.
Both arms call the actual patched selector's top-16 launcher.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import test_inkling2_dflash2_patch as patch_fixture
else:
    import test_inkling2_dflash2_patch as patch_fixture


MODE = "MLX_OMARCHY_DFLASH2_HIERARCHICAL_TOP16"
mx = patch_fixture.mx


def _load():
    with patch_fixture._stubbed_dflash2(
        patch_fixture._extract_added_file(patch_fixture.PATCH_032)
    ) as module:
        module.mx = mx
    mx.set_default_device(mx.gpu)
    return module


def _candidates(launch, logits, mode):
    ids, scores = launch(logits, hierarchical=mode)
    mx.eval(ids, scores)
    return ids, scores


def _parity(launch, logits):
    old_ids, old_scores = _candidates(launch, logits, False)
    new_ids, new_scores = _candidates(launch, logits, True)
    if not mx.array_equal(old_ids, new_ids).item():
        raise AssertionError("candidate IDs or tie order differ")
    if not mx.array_equal(old_scores.view(mx.uint32), new_scores.view(mx.uint32)).item():
        raise AssertionError("FP32 candidate scores differ in bits")
    return new_ids, new_scores


def _reference(row):
    # Match the deployed four-per-lane candidate cap and stable ties. This
    # oracle is deliberately independent of the subgroup merge structure.
    entries = []
    for lane in range(256):
        local = [(score, tok) for tok in range(lane, len(row), 256)
                 if (score := row[tok]) > -1e30]
        local.sort(key=lambda item: -item[0])
        entries.extend(local[:4])
    entries.sort(key=lambda item: -item[0])
    return [tok for _, tok in (entries + [(-1e30, 0)] * 16)[:16]]


@unittest.skipUnless(mx is not None and mx.metal.is_available(), "requires an MLX Metal GPU")
class TestDFlash2Top16Metal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load()

    def test_short_and_unaligned_vocab_with_ties(self):
        for vocab in (16, 257, 1025):
            with self.subTest(vocab=vocab):
                rows = [[float((tok + shift) % 9) for tok in range(vocab)] for shift in (0, 3)]
                ids, _ = _parity(self.module._top16_candidates, mx.array(rows, dtype=mx.float32))
                self.assertEqual(ids.tolist(), [_reference(row) for row in rows])

    def test_sparse_groups_concentrated_lane_and_signed_zero(self):
        # More than four large entries on the same lane is intentionally not
        # an exact global top-k. Preserve the baseline's candidate contract.
        vocab = 2305
        clustered = [-float("inf")] * vocab
        for j in range(9):
            clustered[33 + 256 * j] = float(30 - j)
        clustered[224] = 11.0
        clustered[31] = 12.0
        signed_zero = [(-0.0 if tok % 2 else 0.0) for tok in range(vocab)]
        rows = [clustered, signed_zero, [-float("inf")] * vocab]
        ids, _ = _parity(self.module._top16_candidates, mx.array(rows, dtype=mx.float32))
        self.assertEqual(ids.tolist(), [_reference(row) for row in rows])

    def test_deployed_selector_preserves_token_path_with_id_map(self):
        positions, vocab, rank = 8, 513, 32
        mx.random.seed(929)
        logits = mx.random.normal((1, positions, vocab)).astype(mx.bfloat16)
        hidden = mx.random.normal((1, positions, rank))
        id_map = mx.arange(vocab - 1, -1, -1, dtype=mx.int32)
        predecessor = SimpleNamespace(weight=mx.random.normal((vocab, rank)))
        successor = SimpleNamespace(weight=mx.random.normal((vocab, rank)))
        selector = SimpleNamespace(
            top_k=16, rank=rank, hidden_projection=lambda h: h,
            predecessor_codebook=predecessor, successor_codebook=successor,
        )
        select = self.module._DFlash2Selector.select_greedy
        outputs = []
        for enabled in ("0", "1"):
            with patch.dict("os.environ", {MODE: enabled, "MLX_OMARCHY_DFLASH2_KERNELS": "1"}):
                outputs.append(select(selector, hidden, logits, 71, id_map))
                mx.eval(outputs[-1])
        self.assertEqual(outputs[0].shape, (positions,))
        self.assertTrue(mx.array_equal(*outputs).item())


def _benchmark(launch, logits, rounds=15, repeats=12):
    def block(hierarchical):
        samples = []
        for _ in range(repeats):
            outputs = launch(logits, hierarchical=hierarchical)
            start = perf_counter_ns()
            mx.eval(*outputs)
            samples.append(perf_counter_ns() - start)
        return median(samples) / 1_000

    mx.eval(logits)
    _parity(launch, logits)
    for mode in (False, True, True, False):
        block(mode)
    paired = []
    for _ in range(rounds):
        a1, b1, b2, a2 = [block(mode) for mode in (False, True, True, False)]
        paired.append({"baseline_us": [a1, a2], "hierarchical_us": [b1, b2],
                       "speedup": (a1 + a2) / (b1 + b2)})
    return {
        "shape": list(logits.shape),
        "dtype": str(logits.dtype),
        "baseline_median_us": median(v for pair in paired for v in pair["baseline_us"]),
        "hierarchical_median_us": median(v for pair in paired for v in pair["hierarchical_us"]),
        "paired_median_speedup": median(pair["speedup"] for pair in paired),
        "rounds_hierarchical_faster": sum(pair["speedup"] > 1.0 for pair in paired),
        "repeats_per_block": repeats,
        "rounds": paired,
    }


def _write_benchmark(output: Path):
    if mx is None or not mx.metal.is_available():
        raise RuntimeError("ABBA measurement requires a Metal GPU; CPU timing is not valid")
    module = _load()
    mx.random.seed(297)
    vocab = patch_fixture.REDHAT_DFLASH2_CONFIG["draft_vocab_size"]
    # The production common-token shortlist keeps about 54% of this vocabulary.
    cases = [(1, vocab), (4, vocab), (8, vocab), (8, vocab * 54 // 100)]
    results = [_benchmark(module._top16_candidates, mx.random.normal(shape).astype(mx.bfloat16))
               for shape in cases]
    report = {
        "device": mx.metal.device_info(),
        "platform": platform.platform(),
        "clock": "host wall-clock around mx.eval (synchronized kernel completion)",
        "order": "ABBA (A=original, B=hierarchical)",
        "baseline_workgroup_barriers": 32,
        "hierarchical_workgroup_barriers": 1,
        "results": results,
    }
    output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    for row in results:
        print(f"{row['shape']}: {row['baseline_median_us']:.2f} → "
              f"{row['hierarchical_median_us']:.2f} µs; {row['paired_median_speedup']:.3f}× "
              f"({row['rounds_hierarchical_faster']}/{len(row['rounds'])} faster rounds)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, help="write raw ABBA rounds to this JSON file")
    args, unknown = parser.parse_known_args()
    if args.benchmark is not None:
        _write_benchmark(args.benchmark)
    else:
        unittest.main(argv=[__file__, *unknown])
