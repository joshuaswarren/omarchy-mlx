#!/usr/bin/env python3
# Checks the verdict and the arm environment without a GPU: python3 test_ab.py
import os
import unittest

from ab import arm_env, verdict


def run(arm, tps, ids=(1, 2, 3), canary=None):
    canary = canary or {"off": 6.4, "default": 3.9}[arm]
    return {"arm": arm, "canary_ms": canary,
            "prompts": {str(t): {"tps": v, "ids": [list(ids)] * len(v)} for t, v in tps.items()}}


OFF = {23: [50, 110, 112], 521: [300, 400, 402]}
ON = {23: [60, 150, 152], 521: [300, 401, 403]}


class Verdict(unittest.TestCase):
    def test_pass_and_warm_up_is_dropped(self):
        status, lines = verdict([run("off", OFF), run("default", ON), run("default", ON), run("off", OFF)])
        self.assertEqual(status, "PASS")
        self.assertIn("23 tokens: off 111.0, default 151.0, +36.0 %", lines)

    def test_void_when_the_switch_has_no_effect(self):
        self.assertEqual(verdict([run("off", OFF, canary=4.0), run("default", ON)])[0], "VOID")

    def test_fail_when_one_token_differs(self):
        self.assertEqual(verdict([run("off", OFF), run("default", ON, ids=(1, 2, 4))])[0], "FAIL")

    def test_fail_when_a_prompt_gets_slower(self):
        slow = {**ON, 521: [300, 350, 352]}
        self.assertEqual(verdict([run("off", OFF), run("default", slow)])[0], "FAIL")

    def test_fail_when_the_short_prompt_gains_nothing(self):
        self.assertEqual(verdict([run("off", OFF), run("default", OFF)])[0], "FAIL")

    def test_arms_differ_only_in_the_padding_switch(self):
        os.environ.update(MLX_OMARCHY_QMM_PAD_ROWS="1", MLX_OMARCHY_QMM_FUSED_Q4="1", MLX_OMARCHY_GPU_CORES="9")
        off, default = arm_env("off"), arm_env("default")
        self.assertEqual(off.pop("MLX_OMARCHY_QMM_PAD_ROWS"), "0")
        self.assertEqual(off, default)
        self.assertNotIn("MLX_OMARCHY_QMM_FUSED_Q4", default)
        self.assertNotIn("MLX_OMARCHY_GPU_CORES", default)


if __name__ == "__main__":
    unittest.main()
