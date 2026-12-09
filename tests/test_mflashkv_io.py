"""mflashkv_io: the ring path on a liburing host, the pread fallback everywhere; both byte-exact."""

import os
import unittest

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
        self.reader = mflashkv_io.ExpertReader()
        if self.reader._ring is None:
            self.FALLBACK = True

    def tearDown(self):
        self.reader.close()

    def test_reads_match_file_bytes(self):
        wants = [(self.path, 0, 4096), (self.path, 12345, 70000), (self.path, BIG - 1000, 1000)]
        got = self.reader.read_slices(wants)
        for (p, off, n), b in zip(wants, got):
            self.assertEqual(b, self.data[off : off + n])
        self.assertEqual(self.reader.pread_bytes + self.reader.ring_bytes, 4096 + 70000 + 1000)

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
        wants = [
            (self.path, 0, mflashkv_io.CHUNK * 2 + 777),  # three chunks
            (self.path, 511, 4096),  # O_DIRECT alignment span
            (self.path, BIG // 2, BIG - BIG // 2 - 1),
        ]
        got = self.reader.read_slices(wants)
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


if __name__ == "__main__":
    unittest.main()
