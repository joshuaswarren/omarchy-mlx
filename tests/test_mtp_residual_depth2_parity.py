# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Offline coverage for the depth-2 MTP residual correction helper
(WB #359 port; score-space contract only — no GPU, no model here)."""

import importlib.util
import pathlib
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
_SPEC = (REPO / "overlay" / "python" / "mlx" / "_omarchy_mtp_residual.py")
_spec_loader = importlib.util.spec_from_file_location(
    "_omarchy_mtp_residual_under_test", _SPEC)
mtp = importlib.util.module_from_spec(_spec_loader)
sys.modules[_spec_loader.name] = mtp
_spec_loader.loader.exec_module(mtp)


def _base(scores, ids=None):
    return mtp.DraftProposal(mtp.DEPTH_BASE, ids or list(range(len(scores))),
                             list(scores))


class TestReceiptAnchors(unittest.TestCase):
    def test_decode_win_and_parity_constants(self):
        self.assertEqual(mtp.DECODE_WIN_FRAC_MIN, 0.036)
        self.assertEqual(mtp.DECODE_WIN_FRAC_MAX, 0.074)
        self.assertEqual(mtp.PARITY_WIN_FRAC, 0.045)


class TestDraftProposal(unittest.TestCase):
    def test_rejects_unknown_depth(self):
        with self.assertRaises(ValueError):
            mtp.DraftProposal(3, [0], [1.0])

    def test_rejects_misaligned_ids_and_scores(self):
        with self.assertRaises(ValueError):
            mtp.DraftProposal(mtp.DEPTH_BASE, [0, 1], [1.0])


class TestScoreArithmetic(unittest.TestCase):
    def test_add_residual_exact(self):
        self.assertEqual(mtp.add_residual([1.0, 2.0], [0.5, -0.25]),
                         [1.5, 1.75])

    def test_add_residual_requires_alignment(self):
        with self.assertRaises(ValueError):
            mtp.add_residual([1.0], [0.1, 0.2])

    def test_greedy_picks_argmax(self):
        self.assertEqual(mtp.greedy_id([0.1, 3.0, 2.0]), 1)

    def test_greedy_tie_breaks_to_lowest_index(self):
        self.assertEqual(mtp.greedy_id([2.0, 2.0, 1.0]), 0)
        self.assertEqual(mtp.greedy_id([1.0, 2.0, 2.0]), 1)

    def test_greedy_needs_scores(self):
        with self.assertRaises(ValueError):
            mtp.greedy_id([])


class TestParityContract(unittest.TestCase):
    """Correction off or zero residual must be output-identical."""

    def test_gate_off_is_identity(self):
        base = _base([1.0, 2.0, 3.0])
        result = mtp.apply_correction(base, [9.0, -9.0, 0.0],
                                      gate_enabled=False)
        self.assertEqual(result.token_ids, base.token_ids)
        self.assertEqual(result.flips, [])

    def test_zero_residual_is_identity_even_with_gate_on(self):
        base = _base([1.0, 2.0, 3.0])
        result = mtp.apply_correction(base, [0.0, 0.0, 0.0])
        self.assertEqual(result.token_ids, base.token_ids)
        self.assertEqual(result.flips, [])

    def test_non_flipping_correction_keeps_outputs(self):
        base = _base([1.0, 3.0], ids=[10, 11])
        result = mtp.apply_correction(base, [0.25, -0.5])
        self.assertEqual(result.token_ids, [10, 11])
        self.assertEqual(result.flips, [])

    def test_accepted_flip_is_recorded_and_applied(self):
        base = _base([1.0, 2.0], ids=[10, 11])
        result = mtp.apply_correction(base, [5.0, -2.0])
        # Corrected scores [6.0, 0.0]: argmax moves 1 -> 0; the token
        # that lands in the output is candidate 0's OWN id, 10.
        self.assertEqual(result.token_ids, [10, 10])
        self.assertEqual(len(result.flips), 1)
        flip = result.flips[0]
        self.assertEqual((flip.position, flip.base_id, flip.corrected_id),
                         (1, 11, 10))
        self.assertEqual(flip.margin, 6.0)

    def test_flip_writes_token_not_score_index(self):
        """Regression (w17): the corrected argmax INDEX used to be
        stored as if it were a token id (ids [101, 205, 77] once
        produced [101, 2, 77])."""
        base = mtp.DraftProposal(mtp.DEPTH_BASE, [101, 205, 77],
                                 [0.1, 0.9, 0.3])
        result = mtp.apply_correction(base, [0.0, 0.0, 1.0])
        # Corrected scores [0.1, 0.9, 1.3]: pick moves to candidate 2,
        # whose token id is 77.
        self.assertEqual(result.token_ids, [101, 77, 77])
        self.assertEqual(result.flips[0].corrected_id, 77)

    def test_default_ids_no_longer_hide_the_bug(self):
        """With the default range ids the old bug was invisible; an
        explicit non-identity token table must be the documented
        behavior: the candidate's own token lands in the output."""
        base = mtp.DraftProposal(mtp.DEPTH_BASE, [50, 60, 70, 80],
                                 [1.0, 2.0, 3.0, 4.0])
        # Corrected scores [1.0, 2.0, 9.0, 4.0]: the pick moves from
        # candidate 3 to candidate 2, whose token id is 70.
        result = mtp.apply_correction(base, [0.0, 0.0, 6.0, 0.0])
        self.assertEqual(result.token_ids, [50, 60, 70, 70])

    def test_margin_gate_blocks_small_flips(self):
        base = _base([1.0, 2.0], ids=[10, 11])
        result = mtp.apply_correction(base, [1.5, -1.0], margin=2.0)
        # Corrected [2.5, 1.0]: argmax flips with margin 1.5, below 2.
        self.assertEqual(result.token_ids, [10, 11])
        self.assertEqual(result.flips, [])

    def test_margin_boundary_is_strict(self):
        base = _base([1.0, 2.0], ids=[10, 11])
        # Win exactly 2.0 must NOT flip at margin 2.0.
        result = mtp.apply_correction(base, [2.0, -1.0], margin=2.0)
        self.assertEqual(result.token_ids, [10, 11])
        # One epsilon more flips; candidate 0's token is 10.
        result = mtp.apply_correction(base, [2.001, -1.0], margin=2.0)
        self.assertEqual(result.token_ids, [10, 10])

    def test_correction_rejects_depth2_base(self):
        depth2 = mtp.DraftProposal(mtp.DEPTH_CORRECTION, [0], [1.0])
        with self.assertRaises(ValueError):
            mtp.apply_correction(depth2, [0.0])

    def test_outputs_identical_helper(self):
        self.assertTrue(mtp.outputs_identical([1, 2, 3], [1, 2, 3]))
        self.assertFalse(mtp.outputs_identical([1, 2, 3], [1, 2, 4]))


class TestRowsMtpGate(unittest.TestCase):
    def test_verified_width_participates(self):
        self.assertTrue(mtp.rows_mtp_gate(256))
        self.assertTrue(mtp.rows_mtp_gate(1))

    def test_wider_than_verified_stays_off(self):
        self.assertFalse(mtp.rows_mtp_gate(257))
        self.assertFalse(mtp.rows_mtp_gate(0))

    def test_kill_switch_forces_off(self):
        env = {"MLX_OMARCHY_NO_MTP_RESIDUAL": "1"}
        self.assertFalse(mtp.rows_mtp_gate(256, environ=env))


class TestAlternation(unittest.TestCase):
    def test_rounds_alternate(self):
        self.assertEqual(mtp.alternating_rounds(2), [False, True])
        self.assertEqual(mtp.alternating_rounds(3), [False, True, False])
        with self.assertRaises(ValueError):
            mtp.alternating_rounds(1)

    def test_decision_must_be_alternation_invariant(self):
        base = _base([1.0, 2.0], ids=[10, 11])

        def run(flipped):
            residual = [5.0, -2.0] if not flipped else [-2.0, 5.0]
            return tuple(mtp.apply_correction(base, residual).token_ids)

        # Order-dependent residuals: the helper must flag them.
        self.assertFalse(mtp.deterministic_under_alternation(run))

        def stable(flipped):
            return tuple(mtp.apply_correction(base, [5.0, -2.0]).token_ids)

        self.assertTrue(mtp.deterministic_under_alternation(stable))

    def test_parity_holds_under_alternation(self):
        base = _base([1.0, 2.0, 0.5], ids=[4, 5, 6])
        result = mtp.deterministic_under_alternation(
            lambda flipped: mtp.outputs_identical(
                base.token_ids,
                mtp.apply_correction(base, [0.0, 0.0, 0.0]).token_ids))
        self.assertTrue(result)


if __name__ == "__main__":
    unittest.main()
