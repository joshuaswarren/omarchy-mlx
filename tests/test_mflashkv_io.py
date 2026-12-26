"""mflashkv_io: the ring path on a liburing host, the pread fallback everywhere; both byte-exact."""

import os
import unittest
from unittest import mock

from omarchy_mlx import mflashkv_io

ALIGN = 4096
BIG = (1 << 20) * 3 + 12345  # spans several 1 MiB chunks plus a tail


def make_file(tmp, size=BIG):
    path = os.path.join(tmp, "shard.bin")
    with open(path, "wb") as f:
        f.write(bytes((i * 31 + 7) % 256 for i in range(256)) * (size // 256 + 1))
    with open(path, "rb") as f:
        data = f.read(size)
    os.truncate(path, size)
    return path, data


class TestExpertReaderFallback(unittest.TestCase):
    """The pread fallback must run on every host, ring or no ring."""

    def setUp(self):
        import tempfile

        self.tmp = tempfile.mkdtemp()
        self.path, self.data = make_file(self.tmp)
        self.reader = mflashkv_io.ExpertReader(force_pread=True)

    def tearDown(self):
        self.reader.close()

    def test_reads_match_file_bytes(self):
        wants = [(self.path, 0, 4096), (self.path, 12345, 70000), (self.path, BIG - 1000, 1000)]
        got = self.reader.read_slices(wants)
        for (p, off, n), b in zip(wants, got):
            self.assertEqual(b, self.data[off : off + n])
        self.assertEqual(self.reader.pread_bytes + self.reader.ring_bytes, 4096 + 70000 + 1000)

    def test_single_slice_uses_calling_thread(self):
        with mock.patch.object(self.reader._fallback, "map") as pool_map:
            self.assertEqual(
                self.reader.read_slices([(self.path, 15, 120)]),
                [self.data[15:135]],
            )
        pool_map.assert_not_called()
        self.assertEqual(self.reader.pread_bytes, 120)

    def test_fallback_submits_builtin_reads_in_order(self):
        wants = [(self.path, 4096, 17), (self.path, 1, 32)]
        pool = self.reader._fallback
        assert pool is not None
        with mock.patch.object(pool, "map", wraps=pool.map) as submit:
            self.assertEqual(self.reader.read_slices(wants), [self.data[4096:4113], self.data[1:33]])
            self.assertIs(submit.call_args.args[0], os.pread)
        self.assertEqual(self.reader.read_slices([]), [])
        self.assertEqual(self.reader.pread_bytes, 49)

    def test_short_read_at_eof_raises(self):
        with self.assertRaises(OSError):
            self.reader.read_slices([(self.path, BIG - 100, 500)])

    def test_close_is_idempotent(self):
        self.reader.close()
        self.reader.close()


@unittest.skipUnless(mflashkv_io.available(), "io_uring + liburing not available on this host")
class TestExpertReaderRing(unittest.TestCase):
    """The ring path: chunked reads, pooled reuse, O_DIRECT on a filesystem that allows it."""

    def setUp(self):
        import tempfile

        self.tmp = tempfile.mkdtemp()
        self.path, self.data = make_file(self.tmp)
        self.reader = mflashkv_io.ExpertReader()

    def tearDown(self):
        self.reader.close()

    def test_ring_is_selected_when_available(self):
        self.assertIsNotNone(self.reader._ring)

    def test_reads_match_file_bytes_chunked(self):
        # Directly on the ring: read_slices routes a local file to preads by the per-file rule.
        ring = self.reader._ring
        assert ring is not None  # skipUnless guarantees it; narrows for type checkers
        wants = [
            (self.path, 0, mflashkv_io.CHUNK * 2 + 777),  # three chunks
            (self.path, 511, 4096),  # O_DIRECT alignment span
            (self.path, BIG // 2, BIG - BIG // 2 - 1),
        ]
        got = [bytes(r.result()) for r in (ring.read(p, o, n) for p, o, n in wants)]
        for (p, off, n), b in zip(wants, got):
            self.assertEqual(b, self.data[off : off + n])

    def test_buffers_are_reused_across_reads(self):
        ring = self.reader._ring
        assert ring is not None  # skipUnless guarantees it; narrows for type checkers
        r1 = ring.read(self.path, 0, 4096)
        r1.result()
        r1.release()
        r2 = ring.read(self.path, 4096, 4096)
        r2.result()
        r2.release()
        self.assertGreaterEqual(ring._free_bytes, 4096)

    def test_short_read_at_eof_raises(self):
        with self.assertRaises(OSError):
            self.reader.read_slices([(self.path, BIG - 100, 500)])

    def test_direct_or_fallback_recorded(self):
        ring = self.reader._ring
        assert ring is not None  # skipUnless guarantees it; narrows for type checkers
        ring.read(self.path, 0, ALIGN)
        ring.poll()
        self.assertTrue(len(ring._fds) == 1)
        (_, direct), = ring._fds.values()
        self.assertIsInstance(direct, bool)

    def test_local_file_reads_go_through_pread(self):
        """The merge bar allows no local-NVMe regression: a local file must use the pread threads even on a ring host."""
        self.reader.read_slices([(self.path, 0, 4096)])
        self.assertEqual(self.reader.ring_bytes, 0)
        self.assertEqual(self.reader.pread_bytes, 4096)

    def test_is_network_fs_classifies_local_tmp(self):
        got = mflashkv_io.is_network_fs(self.path)
        if got is not None:
            self.assertFalse(got)


class TestPerFileSelection(unittest.TestCase):
    """Explicitly non-network paths take preads; a network-magic statfs would take the ring."""

    def setUp(self):
        import tempfile

        self.tmp = tempfile.mkdtemp()
        self.path, self.data = make_file(self.tmp)
        self.reader = mflashkv_io.ExpertReader()

    def tearDown(self):
        self.reader.close()

    def test_mixed_wants_stay_ordered_and_exact(self):
        # In one call: the same file twice — both go through whichever mode statfs picks, order preserved.
        wants = [(self.path, 0, 4096), (self.path, 4096, 4096), (self.path, 8192, 16)]
        got = self.reader.read_slices(wants)
        for (p, off, n), b in zip(wants, got):
            self.assertEqual(b, self.data[off : off + n])

    def test_repeated_calls_do_not_leak_fds(self):
        """One fd per path for the reader's lifetime, closed at close() — not one per slice per call
        (wFQ review: 100 calls x 8 slices went 4 -> 804 open fds)."""
        import tempfile

        paths = [make_file(tempfile.mkdtemp(), 8192)[0] for _ in range(4)]

        def open_fds():
            return len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else None

        before = open_fds()
        for _ in range(100):
            self.reader.read_slices([(p, 0, 256) for p in paths])
        after = open_fds()
        if before is not None and after is not None:
            self.assertLessEqual(after - before, len(paths) + 2, "one fd per path, not per slice")
        self.reader.close()
        closed = open_fds()
        if before is not None and closed is not None:
            self.assertLessEqual(closed, before + 1, "close() releases the per-path fds")

    def test_use_ring_false_for_local(self):
        got = mflashkv_io.is_network_fs(self.path)
        if got is None:
            self.skipTest("statfs unavailable")
        self.assertFalse(got)
        if self.reader._ring is not None:
            self.assertFalse(self.reader._use_ring(self.path))


if __name__ == "__main__":
    unittest.main()
