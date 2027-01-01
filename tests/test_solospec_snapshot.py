# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""SoloSpec's cache snapshot must not change when the live cache does.

`_snapshot` and `_restore` handle containers only, so these tests load the module with a stand-in
for mlx and run on every host. Strings stand in for arrays. The cache classes copy the `state`
layouts of mlx-lm 0.31 (ArraysCache returns its own list) and 0.32 (that list inside a tuple).
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

SOURCE = Path(__file__).resolve().parents[1] / "omarchy_mlx" / "solospec.py"


def _load():
    mlx, core, nn = types.ModuleType("mlx"), mock.MagicMock(name="mlx.core"), types.ModuleType("mlx.nn")
    nn.Module = object
    mlx.core, mlx.nn = core, nn
    spec = importlib.util.spec_from_file_location("solospec_without_mlx", SOURCE)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"mlx": mlx, "mlx.core": core, "mlx.nn": nn, spec.name: module}):
        spec.loader.exec_module(module)
    return module


class ArraysCache031:
    def __init__(self, *arrays):
        self.cache = list(arrays)

    @property
    def state(self):
        return self.cache

    @state.setter
    def state(self, v):
        self.cache = v

    def __setitem__(self, i, v):
        self.cache[i] = v


class ArraysCache032(ArraysCache031):
    left_padding = None
    lengths = None

    @property
    def state(self):
        return self.cache, self.left_padding, self.lengths

    @state.setter
    def state(self, v):
        self.cache, self.left_padding, self.lengths = v


class CacheList:
    def __init__(self, *caches):
        self.caches = caches

    @property
    def state(self):
        return [c.state for c in self.caches]

    @state.setter
    def state(self, v):
        for c, s in zip(self.caches, v):
            c.state = s


class OffsetOnly:
    offset = 3


class SnapshotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _load()

    def check(self, cache, leaf):
        """Two failed proposals in a row: each must leave the committed state behind."""
        snap = self.m._snapshot([cache])
        for proposal in ("draft 1", "draft 2"):
            leaf[0] = proposal
            leaf[1] = proposal
            self.m._restore([cache], snap)
            self.assertEqual(leaf.cache, ["conv", "state"])
            self.assertIsInstance(leaf.cache, list)

    def test_arrays_cache_of_mlx_lm_031(self):
        c = ArraysCache031("conv", "state")
        self.check(c, c)

    def test_arrays_cache_of_mlx_lm_032(self):
        c = ArraysCache032("conv", "state")
        c.lengths = "lengths"
        self.check(c, c)
        self.assertEqual((c.left_padding, c.lengths), (None, "lengths"))

    def test_cache_list_with_a_recurrent_member(self):
        for kind in (ArraysCache031, ArraysCache032):
            with self.subTest(kind=kind.__name__):
                inner = kind("conv", "state")
                self.check(CacheList(kind("other"), inner), inner)

    def test_snapshot_reads_each_state_once(self):
        class CountedCache(ArraysCache032):
            reads = 0

            @ArraysCache032.state.getter
            def state(self):
                self.reads += 1
                return super().state

        c = CountedCache("conv", "state")
        self.check(CacheList(c), c)
        self.assertEqual(c.reads, 1)

    def test_offset_only_and_empty_slots(self):
        c = OffsetOnly()
        snap = self.m._snapshot([None, c])
        c.offset = 9
        self.m._restore([None, c], snap)
        self.assertEqual(c.offset, 3)


if __name__ == "__main__":
    unittest.main()
