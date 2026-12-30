# Copyright © 2026 Joshua Warren / omarchy-mlx contributors.
# SPDX-License-Identifier: MIT
"""Behavior of the installed MLX-LM dispatcher without an accelerator."""

import ast
import os
from types import SimpleNamespace as NS

import pytest

from tests.test_apply_mlxlm_series import _apply, _pristine_venv


@pytest.fixture(scope="module")
def dispatcher_code(tmp_path_factory):
    root = _pristine_venv(tmp_path_factory.mktemp("gdn-lazy"), "0.32.0")
    result = _apply(root)
    assert result.returncode == 0, result.stdout[-1500:] + result.stderr[-1500:]
    src = root / "lib/python3.11/site-packages/mlx_lm/models/gated_delta.py"
    tree = ast.parse(src.read_text())
    dispatch = next(n for n in tree.body if getattr(n, "name", None) == "gated_delta_update")
    tree.body = ast.parse("from __future__ import annotations").body + [dispatch]
    return compile(tree, str(src), "exec")


@pytest.mark.parametrize(
    "steps,device,use_kernel,lower,negative,raw,fast,metal,route,gates",
    [
        (1, "gpu", True, None, False, True, True, False, "raw", []),
        (2, "gpu", True, None, False, True, True, False, "fast", ["beta", "g"]),
        (1, "gpu", True, -2.0, False, True, True, False, "fast", ["beta", "lower"]),
        (1, "gpu", True, None, True, True, True, False, "fast", ["beta", "g"]),
        (1, "gpu", True, None, False, False, True, False, "fast", ["beta", "g"]),
        (1, "gpu", True, None, False, False, False, False, "ops", ["beta", "g"]),
        (1, "gpu", True, None, False, False, False, True, "metal", ["beta", "g"]),
        (1, "cpu", True, None, False, True, True, False, "ops", ["beta", "g"]),
        (1, "gpu", False, None, False, True, True, False, "ops", ["beta", "g"]),
    ],
)
def test_route(dispatcher_code, monkeypatch, steps, device, use_kernel, lower,
               negative, raw, fast, metal, route, gates):
    monkeypatch.delenv("MLX_OMARCHY_GDN_RAW_REPEAT", raising=False)
    calls = []
    routed = []

    def gate(name):
        def record(*args):
            calls.append(name)
            return 0.25

        return record

    def kernel(name):
        def record(*args):
            routed.append(args)
            return name, args[-2]

        return record

    q = NS(shape=(1, steps, 8, 128))
    v = NS(shape=(1, steps, 16, 128))
    state, mask, a, b, A_log, dt_bias = (object() for _ in range(6))
    mx = NS(
        fast=NS(), gpu="gpu", default_device=lambda: device,
        metal=NS(is_available=lambda: metal), sigmoid=gate("beta"),
        float32="f32", zeros=lambda shape, dtype: (shape, dtype),
        repeat=lambda x, ratio, axis: NS(shape=(1, steps, x.shape[-2] * ratio, 128)),
    )
    if raw:
        mx.fast.gated_delta_update_raw = kernel("raw")
    if fast:
        mx.fast.gated_delta_update = kernel("fast")
    ns = dict(mx=mx, os=os, compute_g=gate("g"), compute_lower_bound_g=gate("lower"),
              gated_delta_ops=kernel("ops"), gated_delta_kernel=kernel("metal"))
    exec(dispatcher_code, ns)
    update = ns["gated_delta_update"]
    assert update(q, q, v, a, b, A_log, dt_bias, state, mask, use_kernel=use_kernel,
                  lower_bound=lower, allow_neg_eigval=negative) == (route, state)
    assert calls == gates
    if route == "raw":
        assert routed == [(q, q, v, a, b, A_log, dt_bias, state, mask)]
        assert update(q, q, v, a, b, A_log, dt_bias, mask=mask) == (
            "raw", ((1, 16, 128, 128), "f32"),
        )
        assert calls == []
    else:
        assert routed[0][3:] == (0.25, 0.5 if negative else 0.25, state, mask)
