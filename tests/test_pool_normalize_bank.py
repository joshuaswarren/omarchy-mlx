# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Offline coverage for the fused pool-normalize banked layout
(WB #359 port; offline reference only — no GPU kernel exists in this
change)."""

import importlib.util
import pathlib
import struct
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
_SPEC = (REPO / "overlay" / "python" / "mlx"
         / "_omarchy_pool_normalize_bank.py")
_spec_loader = importlib.util.spec_from_file_location(
    "_omarchy_pool_normalize_bank_under_test", _SPEC)
pnb = importlib.util.module_from_spec(_spec_loader)
sys.modules[_spec_loader.name] = pnb
_spec_loader.loader.exec_module(pnb)


def _lcg_rows(count, lanes=pnb.LANES, seed=0x5EED):
    """Deterministic pseudo-random BF16 rows (no random module)."""
    state = seed
    rows = []
    for _ in range(count):
        row = []
        for _ in range(lanes):
            state = (state * 1103515245 + 12345) % (1 << 31)
            # Small dyadic floats: 1 + k/16, exact in BF16.
            k = 1 + (state % 32)
            row.append(struct.unpack(
                ">H", struct.pack(">e", 1.0 + k / 16.0))[0])
        rows.append(row)
    return rows


class TestReceiptAnchors(unittest.TestCase):
    """The two WB #359 receipt points the savings model fits."""

    def test_plain_receipt_reproduces_exactly(self):
        self.assertEqual(pnb.savings_bytes(131_072), 85_196_800)
        self.assertEqual(pnb.savings_bytes(131_072),
                         pnb.RECEIPT_SAVINGS_BYTES)
        self.assertAlmostEqual(
            pnb.savings_bytes(131_072) / (1 << 20), 81.25, places=6)

    def test_mtp_receipt_reproduces_exactly(self):
        self.assertEqual(pnb.savings_bytes(131_072, mtp=True), 93_716_480)
        self.assertEqual(pnb.savings_bytes(131_072, mtp=True),
                         pnb.RECEIPT_SAVINGS_MTP_BYTES)
        self.assertAlmostEqual(pnb.savings_bytes(131_072, mtp=True) / (1 << 20),
                               89.375, places=6)

    def test_model_is_linear_for_sizing(self):
        self.assertEqual(pnb.savings_bytes(65_536),
                         pnb.savings_bytes(131_072) // 2)
        self.assertEqual(pnb.savings_bytes(0), 0)

    def test_savings_rejects_negative(self):
        with self.assertRaises(ValueError):
            pnb.savings_bytes(-1)

    def test_dispatch_accounting_halves(self):
        self.assertEqual(pnb.DISPATCHES_UNFUSED, 20)
        self.assertEqual(pnb.DISPATCHES_FUSED, 10)
        self.assertEqual(pnb.DISPATCHES_UNFUSED, 2 * pnb.DISPATCHES_FUSED)


class TestBf16Kernel(unittest.TestCase):
    def test_add_exact_dyadic(self):
        one = pnb.BF16_ONE
        self.assertEqual(pnb.bf16_add(one, one), 0x4000)      # 1+1 = 2
        self.assertEqual(pnb.bf16_add(one, 0x0000), one)      # 1+0 = 1
        self.assertEqual(pnb.bf16_add(0x0000, 0x0000), 0x0000)
        # -1.0 in BF16 is 0xBF80 (f32 0xBF800000 >> 16).
        self.assertEqual(pnb.bf16_add(one, 0xBF80), 0x0000)   # 1-1 = 0
        self.assertEqual(pnb.bf16_add(one, 0xBC00), 0x3F7E)   # 1-1/128

    def test_div_exact_dyadic(self):
        self.assertEqual(pnb.bf16_div(0x4000, 0x4000), pnb.BF16_ONE)
        self.assertEqual(pnb.bf16_div(0x0000, 0x4000), 0x0000)

    def test_div_by_zero_raises(self):
        with self.assertRaises(ZeroDivisionError):
            pnb.bf16_div(pnb.BF16_ONE, 0x0000)

    def test_pool_pairs_lane_i_with_i_xor_8(self):
        row = [float(i) for i in range(32)]
        bits = [struct.unpack(">H", struct.pack(">e", v))[0]
                for v in row]
        pooled = pnb.pool_row_unfused(bits)
        for i in range(32):
            self.assertEqual(pooled[i], pnb.bf16_add(bits[i],
                                                     bits[i ^ 8]))

    def test_pool_rejects_rows_that_cannot_pair_at_distance_8(self):
        """Regression (w17): an 8-lane row raised IndexError because
        lane i ^ 8 lands outside the row. Rows must be a non-zero
        multiple of 16 lanes."""
        with self.assertRaises(ValueError):
            pnb.pool_row_unfused([pnb.BF16_ONE] * 8)
        with self.assertRaises(ValueError):
            pnb.pool_row_unfused([])
        # 16 lanes is the minimum legal shape.
        pooled = pnb.pool_row_unfused([pnb.BF16_ONE] * 16)
        self.assertEqual(len(pooled), 16)


class TestParityContract(unittest.TestCase):
    """The fusion must be bit-identical: storage changes, not math."""

    def _parity(self, rows):
        fused, index = pnb.fused_pool_normalize_bank(rows)
        unfused = pnb.unfused_pool_normalize(rows)
        blocks = [fused[index[r]:index[r] + len(rows[r])]
                  for r in range(len(rows))]
        self.assertEqual(pnb.parity_diffs(blocks, unfused), 0)
        return fused, index, unfused

    def test_parity_uniform_rows(self):
        self._parity([[pnb.BF16_ONE] * 32 for _ in range(4)])

    def test_parity_single_row(self):
        self._parity([_lcg_rows(1)[0]])

    def test_parity_odd_row_count(self):
        self._parity(_lcg_rows(7))

    def test_parity_many_lcg_rows(self):
        self._parity(_lcg_rows(64))

    def test_parity_mixed_dyadic_rows(self):
        row_a = [struct.unpack(">H", struct.pack(">e", v))[0]
                 for v in [0.5, 1.0, 2.0, 4.0] * 8]
        row_b = [struct.unpack(">H", struct.pack(">e", v))[0]
                 for v in [1.0, 0.25, 0.0625, 16.0] * 8]
        self._parity([row_a, row_b])

    def test_bank_shape_and_index(self):
        rows = _lcg_rows(5)
        fused, index = pnb.fused_pool_normalize_bank(rows)
        self.assertEqual(len(fused), 5 * 32)
        self.assertEqual(list(index.keys()), list(range(5)))
        self.assertEqual([index[r] for r in range(5)],
                         [r * 32 for r in range(5)])

    def test_parity_diffs_detects_a_flipped_bit(self):
        rows = _lcg_rows(3)
        fused, _ = pnb.fused_pool_normalize_bank(rows)
        unfused = pnb.unfused_pool_normalize(rows)
        tampered = [list(block) for block in unfused]
        tampered[1][2] ^= 0x0001
        blocks = [fused[i * 32:(i + 1) * 32] for i in range(3)]
        self.assertEqual(pnb.parity_diffs(blocks, tampered), 1)

    def test_parity_diffs_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            pnb.parity_diffs([1, 2, 3], [1, 2])

    def test_zero_pooled_block_is_rejected(self):
        with self.assertRaises(ZeroDivisionError):
            pnb.unfused_pool_normalize([[0x0000] * 32])
        with self.assertRaises(ZeroDivisionError):
            pnb.fused_pool_normalize_bank([[0x0000] * 32])


class TestMemoryAccounting(unittest.TestCase):
    def test_intermediates_are_one_pooled_copy_per_row(self):
        # rows * lanes * dtype_bytes(=2): the per-row pooled buffer the
        # fused path never materializes (synthetic shape accounting).
        self.assertEqual(pnb.intermediate_bytes_saved(131_072),
                         131_072 * 32 * 2)
        self.assertEqual(pnb.intermediate_bytes_saved(131_072), 8 << 20)
        self.assertEqual(pnb.intermediate_bytes_saved(1, lanes=8,
                                                      dtype_bytes=4), 32)

    def test_intermediates_reject_bad_inputs(self):
        for kwargs in (dict(rows=-1), dict(rows=1, lanes=0),
                       dict(rows=1, dtype_bytes=0)):
            with self.assertRaises(ValueError):
                pnb.intermediate_bytes_saved(**kwargs)


if __name__ == "__main__":
    unittest.main()
