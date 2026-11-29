#!/usr/bin/env python3
"""AN-4 regression pin: prompt-34 position-47 greedy decode on G13G.

#1104 (b4765af4) enabled MLX_OMARCHY_SDPA_G13C_FAST on G13G claiming 0-ULP
parity. On the 13-inch M1 the claim failed on a real prompt: greedy decode
of this fixed prompt emitted token 198 at position 47 where the correct
stream emits 1887 (a vocab-tail near-tie flipped by the fast HD=128
SdpaOnlineRope path). The parent commit 3cbad18783 emits 1887; forcing
SDPA_G13C_FAST=1 on it reproduces 198, and =0 restores 1887 on the broken
wheel (receipts/2026-11-29-an4-g13g-bisect.md).

The bug is prompt-sensitive: the rng-prompt token-parity goldens
(SUP-121) never tripped it, so this test pins the exact fixed prompt.

Runs only on G13G (the excluded part): every other machine skips. If the
model snapshot or mlx_lm is missing the test skips rather than fails.
"""
import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

# The prompt that caught it: 10 x ("git commit -m 'update'\n" +
# "git push origin main\n"). Greedy decode is periodic on it: the correct
# 48-token stream is this 12-token cycle repeated four times.
PROMPT = "git commit -m 'update'\ngit push origin main\n" * 10
GOLDEN_CYCLE = [12882, 5266, 481, 76, 364, 2386, 1248, 12882, 4484, 6238,
                1887, 198]
GOLDEN = GOLDEN_CYCLE * 4
GOLDEN_SHA256 = hashlib.sha256(str(GOLDEN).encode()).hexdigest()
POS47 = GOLDEN[46]  # 1887; the broken wheel emits 198 here

HF = Path(os.environ.get("HF_HUB_CACHE", "")) if os.environ.get("HF_HUB_CACHE") \
    else Path.home() / ".cache" / "huggingface" / "hub"
MODEL_SNAPSHOT = (
    "models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/"
    "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b")

DECODE = (
    "import sys, mlx.core as mx\n"
    "from mlx_lm import load\n"
    "from mlx_lm.generate import generate_step\n"
    "model, tok = load(sys.argv[1])\n"
    "ids = mx.array(tok.encode(sys.argv[2]))\n"
    "out = [int(t[0]) for t in generate_step(ids, model, max_tokens=48)]\n"
    "print(out)\n")


def _gpu_family():
    try:
        r = subprocess.run(
            [sys.executable, "-c",
             "import mlx.core as mx\n"
             "fn = getattr(mx, 'device_info', None)\n"
             "if fn is None:\n"
             "    fn = getattr(mx.metal, 'device_info', None)\n"
             "if fn is None:\n"
             "    raise SystemExit(1)\n"
             "info = fn()\n"
             "print(info.get('device_name', '') if hasattr(info, 'get') "
             "else info)"],
            capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    import re
    m = re.search(r"\bG\d{2}[A-Z]\b", r.stdout)
    return m.group(0) if m else r.stdout.strip() or None


def _model_dir():
    env = os.environ.get("MLX_OMARCHY_AN4_MODEL_DIR")
    if env and Path(env, "config.json").is_file():
        return env
    snap = HF / MODEL_SNAPSHOT
    if (snap / "config.json").is_file():
        return str(snap)
    for cand in HF.glob(MODEL_SNAPSHOT.split("/snapshots")[0] +
                        "/snapshots/*"):
        if (cand / "config.json").is_file():
            return str(cand)
    return None


class An4Prompt34Tests(unittest.TestCase):
    def test_pos47_golden_on_g13g(self):
        family = _gpu_family()
        if family != "G13G":
            self.skipTest(f"AN-4 pin is G13G-scoped; this GPU is {family}")
        model_dir = _model_dir()
        if model_dir is None:
            self.skipTest("Qwen3-4B-Instruct-2507-4bit snapshot not cached")
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("MLX_OMARCHY_")}
        r = subprocess.run(
            [sys.executable, "-c", DECODE, model_dir, PROMPT],
            capture_output=True, text=True, timeout=600, env=env,
            check=False)
        self.assertEqual(r.returncode, 0,
                         f"decode failed: {r.stderr[-400:]}")
        ids = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual(len(ids), 48)
        self.assertEqual(ids[46], POS47,
                         f"pos47 emitted {ids[46]}, want 1887 "
                         f"(AN-4 vocab-tail flip, SDPA_G13C_FAST)")
        self.assertEqual(ids, GOLDEN)
        self.assertEqual(
            hashlib.sha256(str(ids).encode()).hexdigest(), GOLDEN_SHA256)


if __name__ == "__main__":
    unittest.main()
