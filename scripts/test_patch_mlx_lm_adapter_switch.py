#!/usr/bin/env python3
"""Tests for patch-mlx-lm-adapter-switch.py without mlx: the patch anchors still
apply exactly once to a fixture server text (031 and 032), refuse a duplicated
anchor, and are idempotent; and the registry logic that ships inside the helper
block - adapter versions, the PEFT settle wait, fine-tune-type peeking, and the
LRU that reloads an adapter saved again in place - runs against fixtures."""

import importlib.util
import json
import os
import shutil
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


def helper_namespace(env=None):
    """The code the patch injects into mlx_lm/server.py, executed with stdlib fakes.

    The block imports only math/os/re/OrderedDict itself; the rest of its names
    (typing, Path, json, time) resolve from the globals handed to exec."""
    
    ns: Dict[str, Any] = {
        "Path": Path,
        "json": json,
        "time": time,
        "Any": Any,
        "Dict": dict,
        "List": list,
        "Optional": Optional,
        "Tuple": Tuple,
        "Callable": None,
    }
    ns["os"] = os
    if env is not None:
        ns["_os_adapter_switch"] = types.SimpleNamespace(
            environ=env,
            path=os.path,
            stat=os.stat,
        )
    exec(patcher.HELPER_BLOCK + "    pass\n", ns)
    return ns


class NormalizeKeyTests(unittest.TestCase):
    def setUp(self):
        self.ns = helper_namespace()

    def test_none_and_empty_mean_base(self):
        self.assertIsNone(self.ns["_normalize_adapter_key"](None))
        self.assertIsNone(self.ns["_normalize_adapter_key"]("   "))

    def test_paths_resolve_through_symlinks_and_tilde(self):
        with tempfile.TemporaryDirectory() as td:
            real = Path(td) / "real-adapter"
            real.mkdir()
            link = Path(td) / "link"
            os.symlink(real, link)
            self.assertEqual(
                self.ns["_normalize_adapter_key"](str(link)), str(real.resolve())
            )
            self.assertEqual(
                self.ns["_normalize_adapter_key"]("~/nonexistent-adapter-zz"),
                os.path.expanduser("~/nonexistent-adapter-zz"),
            )


class AdapterVersionTests(unittest.TestCase):
    def setUp(self):
        self.ns = helper_namespace()
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.dir = Path(self.td.name) / "ad"
        self.dir.mkdir()
        (self.dir / "adapter_config.json").write_text("{}")
        (self.dir / "adapters.safetensors").write_bytes(b"\x00" * 4)

    def test_version_names_what_is_on_disk(self):
        version = self.ns["_adapter_version"](str(self.dir))
        self.assertEqual(len(version), 3)
        self.assertIsNotNone(version[0])  # adapter_config.json
        self.assertIsNone(version[1])  # adapter_model.safetensors absent
        self.assertIsNotNone(version[2])  # adapters.safetensors
        self.assertEqual(
            version, self.ns["_adapter_version"](str(self.dir)), "stable while untouched"
        )

    def test_a_re_saved_weight_file_is_a_new_version(self):
        before = self.ns["_adapter_version"](str(self.dir))
        time.sleep(0.01)
        (self.dir / "adapters.safetensors").write_bytes(b"\x01" * 5)
        after = self.ns["_adapter_version"](str(self.dir))
        self.assertNotEqual(before, after)

    def test_a_missing_directory_is_all_absent(self):
        self.assertEqual(
            self.ns["_adapter_version"](str(self.dir / "nope")), (None, None, None)
        )

    def test_settle_returns_at_once_when_config_is_not_behind(self):
        self.ns["_PEFT_CONFIG_WAIT_S"] = 30.0  # would hang if the guard misfired
        self.assertEqual(
            self.ns["_settled_adapter_version"](str(self.dir)),
            self.ns["_adapter_version"](str(self.dir)),
        )

    def test_settle_returns_when_the_wait_window_is_zero(self):
        (self.dir / "adapters.safetensors").write_bytes(b"\x02" * 6)  # weights newest
        self.ns["_PEFT_CONFIG_WAIT_S"] = 0.0
        self.assertIsNotNone(self.ns["_settled_adapter_version"](str(self.dir))[2])


class PeekFineTuneTypeTests(unittest.TestCase):
    def setUp(self):
        self.ns = helper_namespace()

    def _write(self, body):
        d = Path(tempfile.mkdtemp()) / "ad"
        d.mkdir()
        (d / "adapter_config.json").write_text(json.dumps(body))
        self.addCleanup(shutil.rmtree, d.parent, ignore_errors=True)
        return d

    def test_lora_is_the_default_and_dora_and_full_are_read(self):
        self.assertEqual(self.ns["_peek_adapter_fine_tune_type"](str(self._write({}))), "lora")
        self.assertEqual(
            self.ns["_peek_adapter_fine_tune_type"](
                str(self._write({"fine_tune_type": "dora"}))
            ),
            "dora",
        )
        self.assertEqual(
            self.ns["_peek_adapter_fine_tune_type"](
                str(self._write({"fine_tune_type": "full"}))
            ),
            "full",
        )

    def test_a_missing_dir_config_or_object_shape_is_named(self):
        peek = self.ns["_peek_adapter_fine_tune_type"]
        with self.assertRaises(FileNotFoundError):
            peek("/nonexistent-adapter-zz")
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        with self.assertRaises(FileNotFoundError):
            peek(str(d))
        bad = d / "ad"
        bad.mkdir()
        (bad / "adapter_config.json").write_text("[]")
        with self.assertRaises(ValueError):
            peek(str(bad))


class RegistryLruTests(unittest.TestCase):
    def _registry(self, max_resident):
        ns = helper_namespace()
        loads = []

        class Reg(ns["_OmarchyAdapterRegistry"]):
            def _load_adapter(self, key, version):
                loads.append((key, version))
                self._resident[key] = (version, {})

        return Reg(None, max_resident=max_resident), loads

    def test_resident_adapters_are_not_loaded_twice(self):
        reg, loads = self._registry(max_resident=4)
        reg.activate("a", "v1")
        reg.activate("b", "v1")
        reg.activate("a", "v1")
        self.assertEqual(loads, [("a", "v1"), ("b", "v1")])
        self.assertEqual(reg.active_adapter, "a")
        self.assertEqual(reg.resident_adapters, ("b", "a"))

    def test_an_adapter_saved_again_in_place_is_read_again(self):
        reg, loads = self._registry(max_resident=4)
        reg.activate("a", "v1")
        reg.activate("a", "v2")
        self.assertEqual(loads, [("a", "v1"), ("a", "v2")])

    def test_the_least_recently_used_adapter_is_evicted(self):
        reg, loads = self._registry(max_resident=1)
        reg.activate("a", "v1")
        reg.activate("b", "v1")
        self.assertEqual(reg.resident_adapters, ("b",))
        self.assertFalse(reg.is_resident("a", "v1"))
        reg.activate("b", "v1")  # re-request of the resident adapter: no reload
        self.assertEqual(loads, [("a", "v1"), ("b", "v1")])

    def test_a_zero_or_negative_residency_clamps_to_one(self):
        reg, _ = self._registry(max_resident=0)
        self.assertEqual(reg._max_resident, 1)

    def test_binding_base_clears_the_active_adapter(self):
        reg, _ = self._registry(max_resident=2)
        reg.activate("a", "v1")
        reg.activate(None, None)
        self.assertIsNone(reg.active_adapter)


class PatchTextTests(unittest.TestCase):
    def _fixture(self, load_old):
        return (
            patcher.CLASS_ANCHOR
            + patcher.INIT_OLD
            + patcher.RESET_032_OLD
            + load_old
            + patcher.BATCH_OLD
        )

    def test_the_patch_applies_once_and_is_idempotent(self):
        text = self._fixture(patcher.LOAD_032_OLD)
        patched, status = patcher.patch_text(text)
        self.assertEqual(status, "patched")
        self.assertEqual(patched.count(patcher.HELPER_BLOCK), 1)
        self.assertEqual(patched.count(patcher.LOAD_NEW), 1)
        # the NEW blocks extend the OLD ones, so each OLD survives exactly once
        # inside its replacement; the 032 load block is fully replaced instead
        for new in (patcher.INIT_NEW, patcher.RESET_032_NEW, patcher.BATCH_NEW):
            self.assertIn(new, patched)
        self.assertNotIn(patcher.LOAD_032_OLD, patched)
        again, status = patcher.patch_text(patched)
        self.assertEqual((again, status), (patched, "already patched"))

    def test_the_031_load_anchor_is_supported(self):
        patched, status = patcher.patch_text(self._fixture(patcher.LOAD_031_OLD))
        self.assertEqual(status, "patched")
        self.assertIn(patcher.LOAD_NEW, patched)
        self.assertNotIn(patcher.LOAD_031_OLD, patched)
        # the fixture still carries the 032 reset block; only the load anchor differs
        self.assertIn(patcher.RESET_032_NEW, patched)

    def test_a_duplicated_anchor_refuses_to_patch(self):
        text = self._fixture(patcher.LOAD_032_OLD) + patcher.INIT_OLD
        with self.assertRaises(RuntimeError):
            patcher.patch_text(text)


class PeftPatternTests(unittest.TestCase):
    def setUp(self):
        self.ns = helper_namespace()

    def test_a_pattern_key_that_is_not_a_regex_is_a_value_error(self):
        value = self.ns["_peft_pattern_value"]
        with self.assertRaises(ValueError):
            value({"q_proj(": 2}, "model.layers.0.self_attn.q_proj", 8)
        # an unbalanced-but-valid regex and a literal key still match as before
        self.assertEqual(
            value({"q_proj": 2}, "model.layers.0.self_attn.q_proj", 8), 2
        )
        self.assertEqual(value({"q_proj": 2}, "model.layers.0.v_proj", 8), 8)

    def test_a_non_object_pattern_option_is_named_before_any_tensor_read(self):
        fn = self.ns["_peft_lora_modules"]
        for opt in ("rank_pattern", "alpha_pattern"):
            config = {"peft_type": "LORA", "r": 2, "lora_alpha": 8, opt: ["q_proj"]}
            with self.assertRaisesRegex(ValueError, f"non-object {opt}"):
                fn(config, {}, Path("/nonexistent-adapter-zz"))


if __name__ == "__main__":
    unittest.main()
