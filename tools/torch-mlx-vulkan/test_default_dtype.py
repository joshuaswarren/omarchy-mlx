#!/usr/bin/env python3
"""Activation-dtype default contract: bf16 is opt-in/measured on
Apple/Honeykrisp only; every other vendor defaults to fp32.

bf16 silently downcasts fp32 inputs and measurably loses correctness:
PT-D5 bisect flipped a 0.024-margin greedy tie on B60 (Intel ANV), and
CloudRift Wave-1 on RTX 5090 measured max_abs_err 1.42 vs the fp64
oracle on an fp32 dequant matvec (0.0005 under fp32).
"""
import os
import sys
from pathlib import Path
from unittest import mock

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlx_vulkan


def _dt(info=None, mv_dt=None):
    info = info or {"driver": "", "vendor_id": 0}
    with mock.patch.object(mx, "device_info", return_value=info), \
         mock.patch.dict(os.environ):
        if mv_dt is None:
            os.environ.pop("MV_DT", None)
        else:
            os.environ["MV_DT"] = mv_dt
        return mlx_vulkan._default_dt()


def test_default_fp32_on_intel():
    assert _dt({"driver": "intel", "vendor_id": 0x8086}) == mx.float32


def test_default_fp32_on_nvidia():
    # The Wave-1 RTX 5090 leg: bf16 default was the err-1.42 regression.
    assert _dt({"driver": "NVIDIA", "vendor_id": 0x10DE}) == mx.float32


def test_default_fp32_on_unknown_vendor():
    assert _dt({"driver": "llvmpipe", "vendor_id": 0x10005}) == mx.float32


def test_default_bf16_on_honeykrisp():
    # The one arm where bf16 was measured faster (~2x decode, Qwen3-0.6B).
    assert _dt({"driver": "Honeykrisp", "vendor_id": 0x106B}) == mx.bfloat16
    assert _dt({"driver": "Borealis", "vendor_id": 0x106B}) == mx.bfloat16


def test_mv_dt_override_wins():
    assert _dt({"driver": "intel", "vendor_id": 0x8086}, "bf16") == mx.bfloat16
    assert _dt({"driver": "Honeykrisp", "vendor_id": 0x106B}, "fp32") == mx.float32
