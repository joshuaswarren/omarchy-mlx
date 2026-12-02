"""ExpertStore LRU: one step can mix cache hits with misses whose inserts
evict entries. A hit of that same step must still be served."""

import json
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "serve"))
pytest.importorskip("mlx.core")

from mlx_omarchy_ergo import stream  # noqa: E402

EXPERTS = 4


def _write_shard(directory):
    tensors = {}
    for proj in ("up_proj", "down_proj"):
        stem = f"layers.0.feed_forward.{proj}"
        tensors[stem] = np.arange(EXPERTS * 8, dtype=np.uint8).reshape(EXPERTS, 2, 4)
        tensors[stem + "_scale"] = np.arange(EXPERTS * 2, dtype=np.uint8).reshape(EXPERTS, 2, 1)
    header, blob = {}, b""
    for name, array in tensors.items():
        raw = array.tobytes()
        header[name] = {"dtype": "U8", "shape": list(array.shape), "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    encoded = json.dumps(header).encode()
    (directory / "shard.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + blob)
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "shard.safetensors")}))
    return tensors


class ExpertStoreEvictionTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.tensors = _write_shard(self.dir)
        # The cache logic is under test, not device upload: keep slices on host.
        self.enterContext(mock.patch.object(stream, "mx", types.SimpleNamespace(array=np.array)))

    def test_hit_evicted_by_a_miss_of_the_same_step_is_still_served(self):
        store = stream.ExpertStore(self.dir, cache_bytes=20)  # two (weight, scale) pairs of 10 bytes
        store.get_many(0, [("fc1", 1)])
        store.get_many(0, [("fc1", 2)])
        weight, scale = store.get_many(0, [("fc1", 3), ("fc1", 1)])[1]
        up = self.tensors["layers.0.feed_forward.up_proj"]
        np.testing.assert_array_equal(weight, up[1].view(np.uint32))
        np.testing.assert_array_equal(scale, self.tensors["layers.0.feed_forward.up_proj_scale"][1])
        self.assertEqual((store.hits, store.misses), (1, 3))
        self.assertLessEqual(store.held, store.cache_bytes)


if __name__ == "__main__":
    unittest.main()
