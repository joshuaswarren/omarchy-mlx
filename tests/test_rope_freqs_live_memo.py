#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract and runtime parity tests for rope_trig_gate live-owner memoization.

Verifies two residual host-sync eliminations in overlay/mlx/backend/omarchy/primitives.cpp:
  1. Discrete GPUs (device_local_activations_enabled() == true): caches the
     min(abs(freqs)) bound on the live array::Data weak_ptr (56x/token -> 0/token
     after first use for persistent Llama3/Yarn/SuScaled RoPE freqs).
  2. All GPUs (UMA + discrete) on lazy in-graph freqs: checks the live-owner
     memo BEFORE settle + synchronize so K-RoPE reuses Q-RoPE's synchronized
     bound on the same layer (halving prefill drains).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRIMITIVES_CPP = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "primitives.cpp"

def _extract_rope_trig_gate() -> str:
    text = PRIMITIVES_CPP.read_text(encoding="utf-8")
    start = text.rindex("void rope_trig_gate(")
    end = text.index("void RoPE::eval_gpu(", start)
    return text[start:end]


class RopeFreqsLiveMemoContractTests(unittest.TestCase):
    def test_live_memo_checked_before_sync_and_host_read_branch(self) -> None:
        body = _extract_rope_trig_gate()
        for token in (
            "MLX_OMARCHY_ROPE_FREQS_MEMO",
            "from_host_read",
            "byte_offset",
            "full_size",
            "donatable = false",
        ):
            self.assertIn(token, body, f"missing {token!r} in rope_trig_gate")
        # Live-owner cache lookup must precede both !bytes_final sync and the
        # host_read/else split so discrete GPUs and Q/K prefill pairs hit it.
        live_hit_pos = body.index("it->second.owner.lock().get() == store")
        host_branch_pos = body.index("if (!found && host_read && n_freqs > 0)")
        sync_host_pos = body.index('"rope_freqs_host"')
        self.assertLess(live_hit_pos, host_branch_pos, "live-owner lookup must precede host_read branch")
        self.assertLess(live_hit_pos, sync_host_pos, "live-owner lookup must precede rope_freqs_host synchronize")

    def test_else_branch_populates_live_memo_and_marks_non_donatable(self) -> None:
        body = _extract_rope_trig_gate()
        else_pos = body.index('"rope_freqs_bound"')
        tail = body[else_pos:]
        self.assertIn("donatable = false", tail, "device-local branch must mark cached freqs non-donatable")
        self.assertIn("insert_bound_entry(", tail, "device-local branch must insert bound into bound_by_store")

    def test_kill_switches_and_expired_entry_pruning_present(self) -> None:
        body = _extract_rope_trig_gate()
        self.assertIn("MLX_OMARCHY_NO_ROPE_FREQS_HOST", body)
        self.assertIn("MLX_OMARCHY_ROPE_FREQS_MEMO", body)
        self.assertIn("expired()", body, "bound_by_store should prune expired weak_ptr entries when large")


def _run_child(code: str, extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def _resolve_expected_rev(cli_rev: str | None) -> str:
    if cli_rev:
        return cli_rev.strip().lower()[:7]
    env_rev = os.environ.get("MLX_OMARCHY_EXPECTED_REV", "").strip()
    if env_rev:
        return env_rev.lower()[:7]
    r = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short=7", "HEAD"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"could not determine expected source rev: {r.stderr.strip()}")
    return r.stdout.strip().lower()[:7]


def run_runtime_parity(require_runtime: bool, expected_rev: str | None = None) -> int:
    if importlib.util.find_spec("mlx.core") is None:
        if require_runtime:
            print("FAIL: mlx.core not importable", file=sys.stderr)
            return 1
        print("SKIP: mlx.core unavailable")
        return 0

    exp_rev = _resolve_expected_rev(expected_rev)
    prov_snippet = (
        f"import re as _re, sys as _sys; _sys.path.insert(0, {str(ROOT / 'scripts')!r}); "
        "import mlx_provenance as _mp; "
        "_prov = _mp.installed_provenance(); "
        "_pline = _mp.provenance_line(_prov); "
        "print('PROVENANCE=' + _pline, flush=True); "
        "assert _prov['verified'] == 'match', f'provenance mismatch: {_prov}'; "
        "_dist_ver = str(_prov.get('dist_version') or ''); "
        "_m = _re.search(r'\\+(?:diag\\.)?([0-9a-fA-F]{7,})', _dist_ver); "
        f"_exp = {exp_rev!r}; "
        "_got = _m.group(1).lower()[:7] if _m else '<missing>'; "
        "assert _got == _exp, f'wheel source stamp mismatch: installed={_dist_ver!r} (got={_got}) != expected={_exp}'\n"
    )
    child_code = (
        prov_snippet
        + """
import os, numpy as np, mlx.core as mx
mx.random.seed(123)
out = {}

# 1. Persistent Llama3-style freqs across 28 layers x Q/K x 4 decode steps
dims = 64
base = 500000.0
freqs = (base ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims))
mx.eval(freqs)
q = mx.random.normal((1, 8, 1, dims)).astype(mx.bfloat16)
k = mx.random.normal((1, 2, 1, dims)).astype(mx.bfloat16)
mx.eval(q, k)

print("PERSIST_BEGIN", file=__import__("sys").stderr, flush=True)
acc_q = q
acc_k = k
for step in range(4):
    for _layer in range(28):
        acc_q = mx.fast.rope(acc_q, dims, traditional=False, base=None, scale=1.0, offset=step, freqs=freqs)
        acc_k = mx.fast.rope(acc_k, dims, traditional=False, base=None, scale=1.0, offset=step, freqs=freqs)
    mx.eval(acc_q, acc_k)
print("PERSIST_END", file=__import__("sys").stderr, flush=True)
out["persist_q"] = np.array(acc_q.view(mx.uint16))
out["persist_k"] = np.array(acc_k.view(mx.uint16))

# 2. Lazy in-graph freqs shared by Q and K RoPE in a single eval (prefill pattern)
print("LAZY_BEGIN", file=__import__("sys").stderr, flush=True)
lazy_freqs = mx.power(mx.array(10000.0, dtype=mx.float32), mx.arange(0, dims, 2, dtype=mx.float32) / dims)
q_p = mx.random.normal((1, 8, 8, dims)).astype(mx.bfloat16)
k_p = mx.random.normal((1, 2, 8, dims)).astype(mx.bfloat16)
mx.eval(q_p, k_p)
q_out = mx.fast.rope(q_p, dims, traditional=False, base=None, scale=1.0, offset=0, freqs=lazy_freqs)
k_out = mx.fast.rope(k_p, dims, traditional=False, base=None, scale=1.0, offset=0, freqs=lazy_freqs)
mx.eval(q_out, k_out)
print("LAZY_END", file=__import__("sys").stderr, flush=True)
out["lazy_q"] = np.array(q_out.view(mx.uint16))
out["lazy_k"] = np.array(k_out.view(mx.uint16))

# 3. Donation safety: consuming a cached freqs in a downstream op must not corrupt it
f_orig = mx.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0], dtype=mx.float32)
x_small = mx.random.normal((1, 1, 4, 16)).astype(mx.float16)
mx.eval(f_orig, x_small)
y1 = mx.fast.rope(x_small, 16, traditional=False, base=None, scale=1.0, offset=2, freqs=f_orig)
mx.eval(y1)
f_scaled = f_orig * 0.5
mx.eval(f_scaled)
y2 = mx.fast.rope(x_small, 16, traditional=False, base=None, scale=1.0, offset=2, freqs=f_orig)
y3 = mx.fast.rope(x_small, 16, traditional=False, base=None, scale=1.0, offset=2, freqs=f_scaled)
mx.eval(y2, y3)
out["donate_y1"] = np.array(y1.view(mx.uint16))
out["donate_y2"] = np.array(y2.view(mx.uint16))
out["donate_y3"] = np.array(y3.view(mx.uint16))

# 4. Trig limit refusal parity
tiny = mx.full((8,), 1e-4, dtype=mx.float32)
mx.eval(tiny)
refused = 0
for _ in range(2):
    try:
        r = mx.fast.rope(x_small, 16, traditional=False, base=None, scale=1.0, offset=32000, freqs=tiny)
        mx.eval(r)
    except RuntimeError as e:
        if "exceeds the trig reduction limit" in str(e):
            refused += 1
out["refused"] = np.array([refused], dtype=np.int32)

# 5. NaN frequency parity
nan_f = mx.array([1.0, 0.5, float("nan"), 0.125, 0.0625, 0.03, 0.015, 0.007], dtype=mx.float32)
mx.eval(nan_f)
yn = mx.fast.rope(x_small, 16, traditional=False, base=None, scale=1.0, offset=3, freqs=nan_f)
mx.eval(yn)
out["nan_y"] = np.array(yn.view(mx.uint16))

np.savez(os.environ["OUT_NPZ"], **out)
"""
    )
    with tempfile.TemporaryDirectory() as td:
        p_off = Path(td) / "off.npz"
        p_on = Path(td) / "on.npz"
        r_off = _run_child(
            child_code,
            {
                "MLX_OMARCHY_ROPE_FREQS_MEMO": "0",
                "MLX_OMARCHY_TRACE_DISPATCH": "1",
                "OUT_NPZ": str(p_off),
            },
        )
        r_on = _run_child(
            child_code,
            {
                "MLX_OMARCHY_ROPE_FREQS_MEMO": "1",
                "MLX_OMARCHY_TRACE_DISPATCH": "1",
                "OUT_NPZ": str(p_on),
            },
        )
        if r_off.returncode != 0 or r_on.returncode != 0:
            print(f"FAIL child rc off={r_off.returncode} on={r_on.returncode}\n{r_off.stdout}\n{r_off.stderr}\n{r_on.stdout}\n{r_on.stderr}", file=sys.stderr)
            return 1
        def _extract_prov(proc: subprocess.CompletedProcess[str]) -> str:
            lines = [ln.split("=", 1)[1] for ln in proc.stdout.splitlines() if ln.startswith("PROVENANCE=")]
            return lines[-1] if lines else ""

        prov_off = _extract_prov(r_off)
        prov_on = _extract_prov(r_on)
        if not prov_off or prov_off != prov_on:
            print(f"FAIL: wheel provenance mismatch off={prov_off!r} on={prov_on!r}", file=sys.stderr)
            return 1
        import numpy as np
        d_off = np.load(p_off)
        d_on = np.load(p_on)
        for key in d_off.files:
            if not np.array_equal(d_off[key], d_on[key]):
                print(f"FAIL 0-ULP mismatch on {key}", file=sys.stderr)
                return 1
        if int(d_on["refused"][0]) != 2:
            print(f"FAIL expected 2 trig refusals, got {d_on['refused'][0]}", file=sys.stderr)
            return 1
        join_re = re.compile(
            r"^\[rtmod\]\s+JOIN\b.*?\breason=rope_freqs_(?:host|bound)\b",
            re.MULTILINE,
        )
        m_lazy_off = re.search(r"LAZY_BEGIN(.*?)LAZY_END", r_off.stderr, re.DOTALL)
        m_lazy_on = re.search(r"LAZY_BEGIN(.*?)LAZY_END", r_on.stderr, re.DOTALL)
        m_pers_off = re.search(r"PERSIST_BEGIN(.*?)PERSIST_END", r_off.stderr, re.DOTALL)
        m_pers_on = re.search(r"PERSIST_BEGIN(.*?)PERSIST_END", r_on.stderr, re.DOTALL)
        if not (m_lazy_off and m_lazy_on and m_pers_off and m_pers_on):
            print("FAIL: missing LAZY/PERSIST trace markers in stderr", file=sys.stderr)
            return 1
        rope_trace = re.findall(r"\[rtmod\]\s+ROPE-FREQS\b.*?\bhost_read=([01])", m_pers_off.group(1))
        if not rope_trace:
            print("FAIL: no [rtmod] ROPE-FREQS trace records observed (gate not exercised)", file=sys.stderr)
            return 1
        lazy_off_joins = len(join_re.findall(m_lazy_off.group(1)))
        lazy_on_joins = len(join_re.findall(m_lazy_on.group(1)))
        pers_off_joins = len(join_re.findall(m_pers_off.group(1)))
        pers_on_joins = len(join_re.findall(m_pers_on.group(1)))
        if lazy_off_joins < 2:
            print(
                f"FAIL: baseline lazy Q+K expected >= 2 [rtmod] JOIN records, saw {lazy_off_joins}",
                file=sys.stderr,
            )
            return 1
        if lazy_on_joins != 1:
            print(
                f"FAIL: memoized lazy Q+K expected exactly 1 [rtmod] JOIN record, saw {lazy_on_joins}",
                file=sys.stderr,
            )
            return 1
        discrete_vram = "0" in rope_trace
        if discrete_vram:
            if pers_off_joins < 56:
                print(
                    f"FAIL: discrete VRAM baseline expected >= 56 [rtmod] JOIN records, saw {pers_off_joins}",
                    file=sys.stderr,
                )
                return 1
            if pers_on_joins > 1:
                print(
                    f"FAIL: discrete VRAM memoized expected <= 1 [rtmod] JOIN record, saw {pers_on_joins}",
                    file=sys.stderr,
                )
                return 1
        elif pers_on_joins != 0:
            print(
                f"FAIL: UMA host-final persistent expected 0 [rtmod] JOIN records, saw {pers_on_joins}",
                file=sys.stderr,
            )
            return 1
        mode_tag = "discrete_vram(host_read=0)" if discrete_vram else "uma(host_read=1)"
        print(
            f"PASS 0-ULP runtime parity [{mode_tag}] "
            f"(persist JOINs {pers_off_joins}->{pers_on_joins}, "
            f"lazy Q+K JOINs {lazy_off_joins}->{lazy_on_joins}) | {prov_on}"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    ap.add_argument("--expected-rev", default=None, help="Expected 7+ char git SHA stamped into installed wheel version")
    args, _ = ap.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RopeFreqsLiveMemoContractTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    if args.require_runtime:
        return run_runtime_parity(require_runtime=True, expected_rev=args.expected_rev)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
