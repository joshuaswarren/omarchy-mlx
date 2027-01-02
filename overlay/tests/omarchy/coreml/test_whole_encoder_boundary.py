# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Whole-encoder submit boundary: host-consumed outputs stay on the host.

The whole-encoder submit hands back two outputs with different
consumers: decode reads ``encoder_hidden`` on the device, and host
logic reads ``output_mask`` for the valid-frame count. Before the
boundary fix the submit packed both into device arrays:
``_run_whole`` then drained ``encoder_hidden`` back to host for an
fp32 upcast and re-uploaded it (three device crossings where one
suffices), and ``output_mask`` rode upload -> drain -> upload ->
drain without a device op ever reading it.

The submit now names both outputs ``host_names``, so the wire bytes
never take a device round-trip: hidden uploads exactly once as fp16
(the callers' fp32 astype casts on device, bit-identical upcast), and
the mask reaches callers as a plain numpy int32 array.
"""

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    from _bootstrap import _TOOLS  # plain-script execution
except ImportError:  # package discovery (omarchy.coreml.*)
    from ._bootstrap import _TOOLS  # noqa: F401

_TOOLS_DIR = Path(_TOOLS).resolve()
for _entry in (str(_TOOLS_DIR), str(_TOOLS_DIR / "coreml")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import numpy as np  # noqa: E402

_HOST_NAMES = frozenset({"encoder_hidden", "output_mask"})


class _FakeMx:
    """numpy-backed stand-in for mlx.core.array."""

    def __init__(self, value, dtype=None):
        array = np.asarray(value)
        self._array = array
        self.dtype = np.dtype(dtype) if dtype is not None else array.dtype
        self.shape = array.shape
        self.size = array.size

    def __array__(self, dtype=None):
        return np.asarray(self._array, dtype=dtype)

    def reshape(self, *shape):
        return _FakeMx(self._array.reshape(*shape), self.dtype)

    def astype(self, dtype):
        return _FakeMx(self._array.astype(dtype), dtype)


def _mlx_stubs() -> dict:
    core = types.ModuleType("mlx.core")
    core.float16 = np.dtype(np.float16)
    core.float32 = np.dtype(np.float32)
    core.int32 = np.dtype(np.int32)
    core.bool_ = np.dtype(np.bool_)
    core.array = _FakeMx
    core.eval = lambda *args: None
    core.async_eval = lambda *args: None
    core.stream = lambda *_a, **_k: mock.MagicMock()
    core.gpu = object()
    core.swapaxes = lambda x, a, b: _FakeMx(np.swapaxes(x._array, a, b), x.dtype)
    pkg = types.ModuleType("mlx")
    pkg.core = core
    return {"mlx": pkg, "mlx.core": core}


def _import_encoder():
    """Import vulkan_encoder fresh, bound to the mlx stub."""
    sys.modules.pop("vulkan_encoder", None)
    with mock.patch.dict(sys.modules, _mlx_stubs()):
        import vulkan_encoder
    return vulkan_encoder


class _FakeIsland:
    """submit_whole packing per _pack_results' contract."""

    def __init__(self):
        self.calls = []

    def submit_whole(self, tag, inputs, outputs, host_names=frozenset()):
        self.calls.append({
            "tag": tag,
            "inputs": inputs,
            "host_names": frozenset(host_names),
        })
        packed = {}
        for name, (shape, dtype_name) in outputs.items():
            host = np.zeros(
                shape, dtype={"fp16": np.float16, "fp32": np.float32,
                              "int32": np.int32}[dtype_name]
            )
            packed[name] = host if name in host_names else _FakeMx(host)
        return packed


def _runner(vulkan_encoder, island):
    runner = vulkan_encoder.EncoderRunner.__new__(vulkan_encoder.EncoderRunner)
    runner.island = island
    runner.executed = 0
    return runner


class WholeBoundaryTest(unittest.TestCase):
    def tearDown(self):
        sys.modules.pop("vulkan_encoder", None)

    def _inputs(self):
        return {
            "input_features": np.zeros((1, 3000, 128), dtype=np.float32),
            "attention_mask": np.ones((1, 3000), dtype=np.int32),
        }

    def test_run_whole_keeps_host_outputs_off_the_device(self):
        """Wire outputs whose consumers are host-side never upload.

        The submit asks for host packing on both outputs; the mask
        lands in keep as a numpy int32 (its only readers call
        np.asarray for the valid-frame count), and encoder_hidden
        uploads once as fp16 -- the callers' astype(mx.float32) casts
        on device, so the host never pays a 960 KB fp32 copy.
        """
        vulkan_encoder = _import_encoder()
        island = _FakeIsland()
        runner = _runner(vulkan_encoder, island)
        keep = runner._run_whole(
            self._inputs(), {"encoder_hidden", "encoder_mask"}
        )
        self.assertEqual(island.calls[0]["host_names"], _HOST_NAMES)
        mask = keep["encoder_mask"]
        self.assertIsInstance(mask, np.ndarray)
        self.assertEqual(mask.dtype, np.int32)
        self.assertEqual(mask.shape, vulkan_encoder.EncoderRunner.WHOLE_MASK_SHAPE)
        hidden = keep["encoder_hidden"]
        self.assertIsInstance(hidden, _FakeMx)
        self.assertEqual(hidden.dtype, np.float16)
        self.assertEqual(
            hidden.shape, vulkan_encoder.EncoderRunner.WHOLE_HIDDEN_SHAPE
        )

    def test_submit_whole_forwards_host_names_to_the_pack(self):
        """AneIsland.submit_whole plumbs host_names into _pack_results.

        With the resident session faked, named outputs come back as
        numpy views of the wire bytes instead of device arrays.
        """
        vulkan_encoder = _import_encoder()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            island = vulkan_encoder.AneIsland(
                worker=root / "worker", libane=root / "libane",
                bundles=root / "bundles", scratch=root / "scratch",
            )
            island._mode = "resident-batch"
            island._session_shared = False
            whole = root / "whole"
            whole.mkdir()
            (whole / "manifest.json").write_text(
                json.dumps({"name": "parakeet-encoder-whole"})
            )
            island.whole_bundle = whole

            class _FakeSession:
                transport = "private"
                log = [{"elapsed_ns": 50, "write_ns": 20, "read_ns": 30}]

                def submit(self, bundle, tag, payload, out_names, keep=None):
                    sizes = {
                        "encoder_hidden": (1, 375, 640),
                        "output_mask": (1, 375),
                    }
                    return {
                        name: np.zeros(sizes[name], dtype=np.float16).tobytes()
                        for name in out_names
                    }

            fake = _FakeSession()
            outputs = {
                "encoder_hidden": ((1, 375, 640), "fp16"),
                "output_mask": ((1, 375), "fp16"),
            }
            with mock.patch.object(island, "_ensure_session",
                                   return_value=fake):
                results = island.submit_whole(
                    "whole-encoder", {"input_features": b"\x00" * 8},
                    outputs, host_names=_HOST_NAMES,
                )
        self.assertIsInstance(results["encoder_hidden"], np.ndarray)
        self.assertIsInstance(results["output_mask"], np.ndarray)

    def test_flag_off_restores_device_packed_outputs(self):
        """MLX_OMARCHY_WHOLE_HOST_OUTPUTS=0 is the A/B arm: the old
        device-packed boundary, byte-identical to the pre-fix path."""
        vulkan_encoder = _import_encoder()
        island = _FakeIsland()
        runner = _runner(vulkan_encoder, island)
        saved = os.environ.get("MLX_OMARCHY_WHOLE_HOST_OUTPUTS")
        os.environ["MLX_OMARCHY_WHOLE_HOST_OUTPUTS"] = "0"
        try:
            keep = runner._run_whole(
                self._inputs(), {"encoder_hidden", "encoder_mask"}
            )
        finally:
            if saved is None:
                os.environ.pop("MLX_OMARCHY_WHOLE_HOST_OUTPUTS", None)
            else:
                os.environ["MLX_OMARCHY_WHOLE_HOST_OUTPUTS"] = saved
        self.assertEqual(island.calls[0]["host_names"], frozenset())
        self.assertIsInstance(keep["encoder_mask"], _FakeMx)
        self.assertIsInstance(keep["encoder_hidden"], _FakeMx)
        self.assertEqual(keep["encoder_hidden"].dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
