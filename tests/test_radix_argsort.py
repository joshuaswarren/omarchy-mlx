import unittest

try:
    import numpy as np
    import mlx.core as mx
except ImportError:
    np = None
    mx = None


class TestRadixArgSort(unittest.TestCase):
    def setUp(self):
        if mx is None or np is None:
            self.skipTest("mlx unavailable")

    def _assert_exact_stable(self, arr_np, dtype):
        x = mx.array(arr_np, dtype=dtype)
        got = mx.argsort(x, axis=-1)
        mx.eval(got)
        got_np = np.array(got)
        ref_np = np.argsort(arr_np, axis=-1, kind="stable").astype(np.uint32)
        np.testing.assert_array_equal(got_np, ref_np)

    def test_u32_moe_patterns_and_ragged_lengths(self):
        rng = np.random.default_rng(123)
        for n in [1025, 1279, 2048, 4088, 8192, 16385]:
            # Expert IDs in [0, 255] (1 active byte pass, lots of duplicates -> tests stability!)
            inds = rng.integers(0, 256, size=n, dtype=np.uint32)
            self._assert_exact_stable(inds, mx.uint32)
            # Inverse permutation in [0, n-1] (2 active byte passes)
            perm = rng.permutation(n).astype(np.uint32)
            self._assert_exact_stable(perm, mx.uint32)

    def test_u32_all_equal_and_sparse_bytes(self):
        # All equal (0 active passes -> identity)
        self._assert_exact_stable(np.full(2049, 42, dtype=np.uint32), mx.uint32)
        # Only byte 2 varies (bytes 0, 1, 3 constant!)
        rng = np.random.default_rng(7)
        vals = (rng.integers(0, 256, size=3001, dtype=np.uint32) << 16) | np.uint32(0xA500005A)
        self._assert_exact_stable(vals, mx.uint32)
        # Full 32-bit range including 0 and 0xFFFFFFFF
        full = rng.integers(0, 0x100000000, size=4100, dtype=np.uint64).astype(np.uint32)
        full[0] = 0
        full[1] = 0xFFFFFFFF
        full[2] = 0xFFFFFFFF
        full[3] = 0
        self._assert_exact_stable(full, mx.uint32)

    def test_i32_signed_extremes_and_stability(self):
        rng = np.random.default_rng(99)
        vals = rng.integers(-100000, 100000, size=4099, dtype=np.int32)
        vals[0] = -2147483648
        vals[1] = 2147483647
        vals[2] = -1
        vals[3] = 0
        vals[4] = -2147483648
        vals[5] = 2147483647
        self._assert_exact_stable(vals, mx.int32)
        # Constant negative values
        self._assert_exact_stable(np.full(1500, -7, dtype=np.int32), mx.int32)

    def test_multirow_and_sliced_offset(self):
        rng = np.random.default_rng(55)
        mat = rng.integers(0, 500, size=(12, 2051), dtype=np.uint32)
        self._assert_exact_stable(mat, mx.uint32)
        # Sliced non-zero offset input
        big = mx.array(rng.integers(0, 256, size=5000, dtype=np.uint32))
        sliced = big[17:4113]
        got = mx.argsort(sliced)
        mx.eval(got)
        ref = np.argsort(np.array(sliced), kind="stable").astype(np.uint32)
        np.testing.assert_array_equal(np.array(got), ref)


if __name__ == "__main__":
    unittest.main(verbosity=2)
