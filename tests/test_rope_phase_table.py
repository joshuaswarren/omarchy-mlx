"""Parity and contract tests for omarchy_mlx.rope_phase_table (Joshua #17938)."""
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omarchy_mlx.rope_phase_table import NaiveRotary, PhaseTable


def freq(dim, base):
    return [base ** (-2.0 * i / dim) for i in range(dim // 2)]


class PhaseTableTest(unittest.TestCase):
    def test_first_step_is_position_zero_and_rows_are_bit_identical(self):
        naive = NaiveRotary(128, 10000.0, 64)
        table = PhaseTable(128, 10000.0, 64)
        s = table.session()
        for _ in range(40):
            ns, nc = naive.step()
            ts, tc = s.step()
            self.assertEqual(ts, ns)
            self.assertEqual(tc, nc)

    def test_rows_match_direct_sin_cos_evaluations(self):
        table = PhaseTable(64, 500000.0, 16)
        for pos in (0, 1, 7, 15):
            ts, tc = table.row(pos)
            freqs = freq(64, 500000.0)
            self.assertEqual(ts, [math.sin(pos * f) for f in freqs])
            self.assertEqual(tc, [math.cos(pos * f) for f in freqs])

    def test_a_row_computes_only_the_asked_position(self):
        # A session resuming at a late absolute position pays one row, not a
        # fill of every position before it.
        table = PhaseTable(8, 10000.0, 65536)
        self.assertEqual(table.evals, 0)
        table.row(32000)
        self.assertEqual(table.evals, 8)  # one row x dim sin+cos
        s = table.session(32000)
        s.step()
        self.assertEqual(table.evals, 8)  # no recompute on revisit

    def test_one_table_serves_every_session(self):
        table = PhaseTable(32, 10000.0, 1024)
        sessions = [table.session() for _ in range(8)]
        for _ in range(100):
            for s in sessions:
                s.step()
        # every session covered positions 0..99 on the same table: 100 rows, not 800
        self.assertEqual(table.evals, 100 * 32)

    def test_same_absolute_position_returns_the_same_row_object(self):
        table = PhaseTable(16, 10000.0, 64)
        early = table.session(0)
        rows = [early.step() for _ in range(10)]  # rows for positions 0..9
        late = table.session(5)
        self.assertIs(late.step()[0], rows[5][0])
        self.assertIs(table.row(5)[0], rows[5][0])
        self.assertIsNot(table.row(5)[0], table.row(6)[0])

    def test_row_objects_are_stable_across_steps(self):
        table = PhaseTable(16, 10000.0, 64)
        s = table.session()
        r0 = s.step()
        s.step()
        self.assertIs(s.step()[0], table.row(2)[0])
        self.assertIs(table._rows[0][0], r0[0])

    def test_step_advances_by_n_and_positions_stay_aligned(self):
        naive = NaiveRotary(32, 10000.0, 64)
        s = PhaseTable(32, 10000.0, 64).session()
        for n in (3, 1, 7, 2):
            self.assertEqual(s.step(n), naive.step(n))
        self.assertEqual(s.pos, naive.pos)

    def test_max_pos_refuses_overflow_but_allows_boundary(self):
        s = PhaseTable(8, 10000.0, 4).session()
        s.step(3)
        row = s.step()
        self.assertEqual(len(row[0]), 4)
        self.assertRaises(OverflowError, s.step)
        self.assertRaises(OverflowError, NaiveRotary(8, 10000.0, 4).step, 5)

    def test_hygiene_refuses_bad_inputs(self):
        self.assertRaises(ValueError, PhaseTable, 0, 10000.0, 8)
        self.assertRaises(ValueError, PhaseTable, 7, 10000.0, 8)
        self.assertRaises(ValueError, PhaseTable, 8, -1, 8)
        self.assertRaises(ValueError, PhaseTable, 8, 10000.0, 0)
        t = PhaseTable(8, 10000.0, 8)
        self.assertRaises(ValueError, t.row, 8)
        self.assertRaises(ValueError, t.row, -1)
        self.assertRaises(ValueError, t.session, "0")
        self.assertRaises(ValueError, t.session().step, 0)
        self.assertRaises(ValueError, t.session().step, True)

    def test_seeded_random_parity_over_interleaved_sessions(self):
        rng = random.Random(20261228)
        dim, base, max_pos = 64, 10000.0, 2000
        rots = [NaiveRotary(dim, base, max_pos) for _ in range(6)]
        table = PhaseTable(dim, base, max_pos)
        sessions = [table.session() for _ in range(6)]
        seen = set()
        for step in range(400):
            i = rng.randrange(6)
            n = rng.choice((1, 1, 1, 2, 4))
            if rots[i].pos + n >= max_pos:
                continue
            seen.add(sessions[i].pos)
            self.assertEqual(sessions[i].step(n), rots[i].step(n),
                             f"step {step} session {i}")
        # only the positions actually stepped are minted — skips stay unminted
        self.assertEqual(table.evals, len(seen) * dim)

    def test_concurrent_sessions_never_double_mint_a_row(self):
        # One table serves every session: threads stepping at once must not
        # mint a position twice or hand out a torn row.
        import threading

        dim, positions = 64, 600
        table = PhaseTable(dim, 10000.0, positions)
        freqs = freq(dim, 10000.0)
        errs = []

        def worker(seed):
            rng = random.Random(seed)
            s = table.session(rng.randrange(positions // 2))
            try:
                for _ in range(200):
                    if s.pos + 1 >= positions:
                        break
                    s.step()
            except Exception as exc:  # pragma: no cover - failure path
                errs.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errs, [])
        # every minted row holds the exact evaluation of its own position
        self.assertEqual(table.evals % dim, 0)
        self.assertEqual(table.evals, dim * len(table._rows))
        for pos, (sin, cos) in table._rows.items():
            self.assertEqual(sin, [math.sin(pos * f) for f in freqs])
            self.assertEqual(cos, [math.cos(pos * f) for f in freqs])


if __name__ == "__main__":
    unittest.main()
