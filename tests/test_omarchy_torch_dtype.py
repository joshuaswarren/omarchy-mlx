# SPDX-License-Identifier: MIT
# Copyright 2026 Joshua Warren
"""Q-71: every dtype-accepting lowering honors _MX_DT and raises on an
unknown dtype instead of silently falling back. The fixed examples are
nansum/nanmean (and the two linalg norms); this file pins the rest -
the producer lambdas, the scalar/producer method paths, and the
dtype-casting reductions (mean/sum/std/cumsum/softmax/tril/triu indices).

Direct-table style: each test calls the ATEN entry with a torch dtype,
the way the FX walk does, and asserts the mx output dtype or the
NotImplementedError raise for an unmapped dtype (complex*).
Skipped where mlx or torch is absent."""
import unittest


class TestDtypeGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pytest

        mx = pytest.importorskip("mlx.core")
        torch = pytest.importorskip("torch")
        try:
            mx.ones((1,))
        except Exception as error:  # GPU-less mlx raises at device init
            pytest.skip(f"no usable mlx device: {error}", allow_module_level=True)

        import mlx.omarchy_torch as ot

        cls.mx = mx
        cls.torch = torch
        cls.ot = ot

    def _unknown(self):
        return self.torch.complex64

    def test_zeros_unknown_dtype_raises(self):
        with self.assertRaises(NotImplementedError):
            self.ot.ATEN_TABLE["zeros"](3, dtype=self._unknown())

    def test_zeros_known_dtype_maps(self):
        out = self.ot.ATEN_TABLE["zeros"](3, dtype=self.torch.float16)
        self.assertEqual(out.dtype, self.mx.float16)

    def test_zeros_none_dtype_keeps_default(self):
        out = self.ot.ATEN_TABLE["zeros"](3)
        self.assertEqual(out.dtype, self.mx.float32)

    def test_like_entries_unknown_dtype_raises(self):
        a = self.mx.ones((2, 2))
        for name in ("zeros_like", "ones_like", "full_like"):
            with self.assertRaises(NotImplementedError, msg=name):
                args = (1.0,) if name == "full_like" else ()
                self.ot.ATEN_TABLE[name](a, *args, dtype=self._unknown())

    def test_new_method_unknown_dtype_raises(self):
        obj = self.mx.ones((2,))
        for name in ("new_zeros", "new_ones", "new_empty", "new_full"):
            with self.assertRaises(NotImplementedError, msg=name):
                self.ot._run_method(obj, name, ((2,),),
                                    {"dtype": self._unknown()})

    def test_scalar_tensor_unknown_dtype_raises(self):
        with self.assertRaises(NotImplementedError):
            self.ot.ATEN_TABLE["scalar_tensor"](1.5, dtype=self._unknown())

    def test_to_unknown_dtype_raises(self):
        obj = self.mx.ones((2,))
        with self.assertRaises(NotImplementedError):
            self.ot._run_method(obj, "to", (self._unknown(),), {})

    def test_mean_sum_std_cast_and_raise(self):
        a = self.mx.arange(4, dtype=self.mx.float32)
        for name in ("mean", "sum", "std"):
            out = self.ot.ATEN_TABLE[name](a, dtype=self.torch.float16)
            self.assertEqual(out.dtype, self.mx.float16, name)
            with self.assertRaises(NotImplementedError, msg=name):
                self.ot.ATEN_TABLE[name](a, dtype=self._unknown())

    def test_cumsum_softmax_cast_and_raise(self):
        a = self.mx.arange(4, dtype=self.mx.float32)
        out = self.ot.ATEN_TABLE["cumsum"](a, 0, dtype=self.torch.float16)
        self.assertEqual(out.dtype, self.mx.float16)
        with self.assertRaises(NotImplementedError):
            self.ot.ATEN_TABLE["cumsum"](a, 0, dtype=self._unknown())
        out = self.ot.ATEN_TABLE["softmax"](a, dtype=self.torch.float32)
        self.assertEqual(out.dtype, self.mx.float32)
        with self.assertRaises(NotImplementedError):
            self.ot.ATEN_TABLE["softmax"](a, dtype=self._unknown())

    def test_tri_indices_cast_and_raise(self):
        for name in ("tril_indices", "triu_indices"):
            out = self.ot.ATEN_TABLE[name](3, 3, dtype=self.torch.int32)
            self.assertEqual(out[0].dtype, self.mx.int32, name)
            with self.assertRaises(NotImplementedError, msg=name):
                self.ot.ATEN_TABLE[name](3, 3, dtype=self._unknown())

    def test_nansum_nanmean_linalg_raise(self):
        a = self.mx.ones((4,))
        for name in ("nansum", "nanmean", "linalg_norm", "linalg_vector_norm"):
            with self.assertRaises(NotImplementedError, msg=name):
                self.ot.ATEN_TABLE[name](a, dtype=self._unknown())

    def test_linalg_vector_norm_cast(self):
        a = self.mx.ones((4,))
        out = self.ot.ATEN_TABLE["linalg_vector_norm"](a, dtype=self.torch.float16)
        self.assertEqual(out.dtype, self.mx.float16)


if __name__ == "__main__":
    unittest.main()
