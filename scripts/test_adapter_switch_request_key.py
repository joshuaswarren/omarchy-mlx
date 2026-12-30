"""WB #331: request_key, the function that decides whether a request hits the base model or a
resident adapter, runs from the block the patcher injects into mlx_lm/server.py. Every mapping
and refusal it can make is pinned here against the real injected text, with no mlx."""

import importlib.util
import json
import os
import tempfile
import time
import types
import unittest
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "adapter_switch_patch", HERE / "patch-mlx-lm-adapter-switch.py"
)
assert _spec is not None and _spec.loader is not None
patcher = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(patcher)


def namespace(inplace=True):
    """The injected helper block plus the injected request_key/load methods, as one module.

    The helper block re-opens "class ModelProvider:", so exec needs a body for that header;
    the LOAD_NEW block is exactly the two methods that live inside that class. The block's
    own imports win, so the in-place switch is set after the exec, not through an env fake."""
    ns: Dict[str, Any] = {
        "Path": Path, "json": json, "time": time, "Any": Any, "Dict": dict,
        "List": list, "Optional": Optional, "Tuple": Tuple, "os": os,
    }
    exec(patcher.HELPER_BLOCK + "    pass\n", ns)
    ns["_INPLACE_ADAPTER_SWITCH"] = inplace
    exec("class Provider:\n" + patcher.LOAD_NEW, ns)
    return ns


class Provider:
    """A minimal ModelProvider: just the maps the injected request_key reads."""

    def __init__(self, ns, model_map=None, adapter_map=None, draft_map=None):
        self._model_map = model_map or {}
        self._adapter_map = adapter_map or {}
        self._draft_model_map = draft_map or {}
        self.is_distributed = False
        self.request_key = types.MethodType(ns["Provider"].request_key, self)


class RequestKeyTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.adapter = Path(self.td.name) / "ad"
        self.adapter.mkdir()
        (self.adapter / "adapter_config.json").write_text("{}")
        (self.adapter / "adapters.safetensors").write_bytes(b"\x00")

    def test_no_adapter_is_the_plain_model_key(self):
        p = Provider(namespace())
        self.assertEqual(p.request_key("/m/model"), ("/m/model", None, None))
        self.assertEqual(p.request_key("/m/model", None, None), ("/m/model", None, None))

    def test_an_adapter_key_carries_the_resolved_path_and_the_files_version(self):
        out = Provider(namespace()).request_key("/m/model", str(self.adapter))
        self.assertEqual(out[0], "/m/model")
        self.assertEqual(out[1], str(self.adapter.resolve()))
        self.assertEqual(out[2], None)
        self.assertIsInstance(out[3], tuple)  # the (config, adapter_model, adapters) stamps

    def test_a_draft_path_passes_through_and_maps(self):
        p = Provider(namespace(), draft_map={"/d/draft": "/d/other"})
        self.assertEqual(p.request_key("/m/model", None, "/d/draft")[2], "/d/other")
        self.assertEqual(Provider(namespace()).request_key("/m/model", None, "/d/x")[2], "/d/x")

    def test_the_model_and_adapter_maps_redirect_an_alias(self):
        p = Provider(namespace(), model_map={"/alias": "/m/model"},
                     adapter_map={"/alias": str(self.adapter)})
        out = p.request_key("/alias")
        self.assertEqual(out[0], "/m/model")
        self.assertEqual(out[1], str(self.adapter.resolve()))

    def test_a_symlink_retarget_changes_both_key_and_version(self):
        ns = namespace()
        p = Provider(ns)
        link = Path(self.td.name) / "link"
        os.symlink(self.adapter, link)
        first = p.request_key("/m/model", str(link))
        second_dir = Path(self.td.name) / "ad2"
        second_dir.mkdir()
        (second_dir / "adapter_config.json").write_text("{}")
        (second_dir / "adapters.safetensors").write_bytes(b"\x01")
        link.unlink()
        os.symlink(second_dir, link)
        second = p.request_key("/m/model", str(link))
        self.assertNotEqual(first[1], second[1])  # WB #331: the new adapter is a different key
        self.assertNotEqual(first[3], second[3])  # and its files are a different version

    def test_inplace_off_returns_the_plain_three_tuple(self):
        p = Provider(namespace(inplace=False))
        out = p.request_key("/m/model", str(self.adapter), "/d/draft")
        self.assertEqual(out, ("/m/model", str(self.adapter), "/d/draft"))


if __name__ == "__main__":
    unittest.main()
