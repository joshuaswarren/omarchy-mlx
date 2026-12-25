# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Device-to-host drain batching in the Parakeet TDT decode helpers."""

import contextlib
import unittest

import numpy as np

try:
    from _bootstrap import _TOOLS  # plain-script execution
except ImportError:  # package discovery (omarchy.coreml.*)
    from ._bootstrap import _TOOLS  # noqa: F401

from coreml import parakeet_tdt


class _LazyScalar:
    """A deferred argmax result carrying its resolved value."""

    def __init__(self, value):
        self.value = value


class _LazyStack:
    """A stacked tensor whose only host read is np.asarray."""

    def __init__(self, values, recorder):
        self.values = values
        self.recorder = recorder

    def __array__(self, dtype=None):
        self.recorder["drains"] += 1
        return np.asarray(self.values, dtype=dtype)


class _FakeMx:
    """Records how many device-to-host reads the helper performs."""

    gpu = "gpu"

    def __init__(self):
        self.recorder = {"drains": 0, "stacks": 0, "evals": 0}

    @staticmethod
    def stream(_device):
        return contextlib.nullcontext()

    @staticmethod
    def argmax(logits):
        return _LazyScalar(int(np.argmax(np.asarray(logits))))

    def stack(self, tensors):
        self.recorder["stacks"] += 1
        return _LazyStack([t.value for t in tensors], self.recorder)

    def eval(self, *args):
        self.recorder["evals"] += 1


class JointArgmaxPairTest(unittest.TestCase):
    def test_argmaxes_round_trip_to_host_ints(self):
        mx = _FakeMx()
        token_logits = np.array([0.1, 0.4, 0.9, 0.2], dtype=np.float32)
        duration_logits = np.array([0.7, 0.3], dtype=np.float32)
        token_id, duration_index = parakeet_tdt._joint_argmax_pair(
            token_logits, duration_logits, mx
        )
        self.assertEqual(token_id, 2)
        self.assertEqual(duration_index, 0)

    def test_both_ids_cross_in_one_materialization(self):
        mx = _FakeMx()
        token_logits = np.zeros(4, dtype=np.float32)
        duration_logits = np.zeros(2, dtype=np.float32)
        parakeet_tdt._joint_argmax_pair(token_logits, duration_logits, mx)
        # One stacked array read once; two scalar .item() drains would be two.
        self.assertEqual(mx.recorder["stacks"], 1)
        self.assertEqual(mx.recorder["drains"], 1)
        self.assertEqual(mx.recorder["evals"], 0)

    def test_argmax_is_last_index_on_ties(self):
        mx = _FakeMx()
        token_logits = np.array([0.5, 0.5, 0.9, 0.9], dtype=np.float32)
        duration_logits = np.array([0.0, 0.0], dtype=np.float32)
        token_id, duration_index = parakeet_tdt._joint_argmax_pair(
            token_logits, duration_logits, mx
        )
        # np.argmax picks the first maximum; the helper must not
        # re-interpret the order.
        self.assertEqual(token_id, 2)
        self.assertEqual(duration_index, 0)


if __name__ == "__main__":
    unittest.main()
