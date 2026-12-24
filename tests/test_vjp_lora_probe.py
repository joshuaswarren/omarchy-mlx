"""WB-tool audit: tools/vjp-lora-probe.py had no test, and it cannot run here (needs mlx, a
model and Metal). What CAN be pinned without any of that is the probe's own logic, exercised
end to end against fake mlx: the tile-to-seq math, the seed pair before every leg, the
composed/fused leg order with MLX_OMARCHY_NO_FUSED_VJP set exactly while the composed leg
runs, the JSON row shape, the peak-memory fallback, and that the results file is appended to,
never truncated."""

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent / "tools" / "vjp-lora-probe.py"


def fake_mlx(calls, peak=None):
    mx = types.ModuleType("mlx.core")
    captured = {}

    mx.float32 = "float32"

    def array(ids):
        captured["ids"] = ids
        return "x"

    mx.array = array
    mx.random = types.SimpleNamespace(seed=lambda s: calls.setdefault("seeds", []).append(("mx", s)))
    mx.mean = lambda logits: 1.25

    def eval_(*parts):
        calls.setdefault("eval_envs", []).append(dict(os.environ))
        calls["eval_parts"] = parts

    mx.eval = eval_
    mx.metal = types.SimpleNamespace(get_peak_memory=lambda: peak if peak is not None else (_ for _ in ()).throw(RuntimeError("no metal")))
    nn = types.ModuleType("mlx.nn")

    def value_and_grad(model, loss_fn):
        def run(m):
            loss = loss_fn(m)
            grads = {"blocks": {"0": "g1", "1": "g2"}}
            return loss, grads
        return run

    nn.value_and_grad = value_and_grad
    mlx = types.ModuleType("mlx")
    mlx.core = mx
    mlx.nn = nn
    return mlx, mx, nn, captured


class FakeTok:
    def encode(self, text):
        return list(range(33))  # the probe tiles this to --seq


class FakeModel:
    logits = types.SimpleNamespace(astype=lambda dt: "logits32")

    def __call__(self, x):
        return self


class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.calls = {}
        self.out = Path(self.td.name) / "probe.jsonl"
        mlx, mx, nn, captured = fake_mlx(self.calls, peak=12345)
        self.captured = captured
        for name, mod in (("mlx", mlx), ("mlx.core", mx), ("mlx.nn", nn)):
            sys.modules[name] = mod
        self.addCleanup(lambda: [sys.modules.pop(n, None) for n in ("mlx", "mlx.core", "mlx.nn")])
        mlx_lm = types.ModuleType("mlx_lm")
        mlx_lm.load = lambda path: (FakeModel(), FakeTok())
        tuner = types.ModuleType("mlx_lm.tuner.utils")
        tuner.linear_to_lora_layers = lambda model, count, config: self.calls.setdefault("lora", []).append((count, config))
        mlx_lm.tuner = tuner
        sys.modules["mlx_lm"] = mlx_lm
        sys.modules["mlx_lm.tuner"] = types.ModuleType("mlx_lm.tuner")
        sys.modules["mlx_lm.tuner.utils"] = tuner
        self.addCleanup(lambda: [sys.modules.pop(n, None) for n in ("mlx_lm", "mlx_lm.tuner", "mlx_lm.tuner.utils")])
        spec = importlib.util.spec_from_file_location("vjp_lora_probe", PROBE)
        assert spec is not None and spec.loader is not None
        self.probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.probe)

    def run_probe(self, seq=512, preexisting=None):
        if preexisting is not None:
            self.out.write_text(preexisting)
        argv = ["vjp-lora-probe.py", "--model", "/m/model", "--out", str(self.out), "--seed", "7", "--seq", str(seq)]
        old = sys.argv
        sys.argv = argv
        try:
            self.probe.main()
        finally:
            sys.argv = old

    def rows(self):
        return [json.loads(line) for line in self.out.read_text().splitlines()]

    def test_two_legs_in_order_with_the_env_set_only_while_composed_runs(self):
        self.run_probe()
        legs = [r["leg"] for r in self.rows()]
        self.assertEqual(legs, ["composed", "fused"])
        envs = self.calls["eval_envs"]
        self.assertEqual(envs[0].get("MLX_OMARCHY_NO_FUSED_VJP"), "1")
        self.assertNotIn("MLX_OMARCHY_NO_FUSED_VJP", envs[1])

    def test_the_input_is_tiled_to_seq_and_wrapped_as_one_row(self):
        self.run_probe(seq=512)
        ids = self.captured["ids"]
        self.assertEqual(ids.shape, (1, 512))
        np.testing.assert_array_equal(ids[0][:33], np.arange(33, dtype=np.int32))
        np.testing.assert_array_equal(ids[0][33:66], np.arange(33, dtype=np.int32))

    def test_both_seeds_fire_before_every_leg(self):
        np_seeds = []
        old = np.random.seed
        np.random.seed = lambda s: np_seeds.append(s)
        self.addCleanup(setattr, np.random, "seed", old)
        self.run_probe()
        seeds = self.calls["seeds"]
        self.assertEqual([s[1] for s in seeds], [7, 7])  # mx seeds once per leg
        self.assertEqual(np_seeds, [7, 7])  # numpy matches, before each leg

    def test_the_row_shape_and_the_peak_memory_fallback(self):
        self.run_probe()
        for row in self.rows():
            self.assertEqual(sorted(row), ["eval_ms", "leg", "loss", "peak_mem"])
            self.assertIsInstance(row["loss"], float)
            self.assertEqual(row["peak_mem"], 12345)
        self.calls.clear()
        mx = sys.modules["mlx.core"]
        mx.metal = types.SimpleNamespace(get_peak_memory=lambda: (_ for _ in ()).throw(RuntimeError("cpu")))
        self.run_probe()
        self.assertEqual([r["peak_mem"] for r in self.rows()[2:]], ["", ""])

    def test_the_results_file_is_appended_to_not_truncated(self):
        self.run_probe()
        first = self.out.read_text()
        self.run_probe()
        self.assertTrue(self.out.read_text().startswith(first))
        self.assertEqual(len(self.rows()), 4)

    def test_the_lora_targets_come_from_the_config_dict(self):
        self.run_probe()
        (count, config), = self.calls["lora"]
        self.assertEqual(count, 8)
        self.assertEqual(config["rank"], 8)
        self.assertIn("self_attn.q_proj", config["keys"])
        self.assertIn("linear_attn.out_proj", config["keys"])


if __name__ == "__main__":
    unittest.main()
