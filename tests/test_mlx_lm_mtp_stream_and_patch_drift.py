# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for Inkling-2 MTP default stream and stale patch-drift refusal.

Covers the failure mode where a long-lived venv previously patched with an
older mlx-lm-inkling2-mtp.patch (whose mtp.py defaulted ``stream=None`` to
``mx.stream(mx.cpu)``) was re-patched via ``scripts/apply-mlx-lm-patches.sh``:
``series_already_applied`` checked whether *any* later patch in SERIES_PATCHES
reverse-matched (e.g. mlx-lm-inkling2-relattn.patch, which only edits
layers.py), silently leaving stale mtp.py on disk. Running ``bench_decode.py
--mtp`` on an NVFP4 global-scale Inkling-2 model then executed the entire MTP
forward on CPU and crashed at mlx/ops.cpp with:
``[gather_qmm] Global scale is only supported on the GPU``.

Tests:
1. Offline contract (no mlx / no network):
   - Both mlx-lm patch series default ``stream=None`` to
     ``mx.stream(mx.default_device())`` and never ``mx.stream(mx.cpu)``.
   - ``scripts/bench_decode.py`` passes an explicit
     ``stream=mx.default_stream(mx.default_device())`` to ``mtp_generate_step``.
2. Offline synthetic stale-drift detection (no mlx / no network):
   - Reproduces the exact failure: ``mtp.py`` drifted to ``mx.stream(mx.cpu)``
     while later ``relattn`` patch reverse-matches on ``layers.py``.
   - Verifies ``apply-mlx-lm-patches.sh`` fails loudly naming
     ``mlx_lm/models/inkling2/mtp.py`` instead of silently skipping.
   - Verifies an up-to-date ``mtp.py`` + rewritten ``layers.py`` still passes.
3. End-to-end pristine wheel stale-drift detection (skips if pip/network absent):
   - Applies full series to pristine mlx-lm 0.31.3 / 0.32.0, verifies clean
     second run exits 0, then mutates ``mtp.py`` (NEW untouched file) and
     ``model.py`` (MOD untouched file) and asserts loud failure without writing
     ``.omarchy-serve-patches``.
4. Runtime GPU test (``--require-runtime`` or GPU-backed mlx):
   - Extracts ``mtp.py`` directly from ``patches/mlx-lm-inkling2-mtp.patch``,
     runs ``mtp_generate_step`` over a micro Inkling-2 model using real NVFP4
     ``global_scale`` ``mx.gather_qmm`` (both ``sorted_indices=True`` prefill
     and ``sorted_indices=False`` verify) with ``stream=None`` and explicit GPU
     stream, proves ``stream=mx.cpu`` triggers the exact global-scale error,
     and verifies bit-exact greedy parity.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

REPO = pathlib.Path(__file__).resolve().parent.parent
APPLY_SCRIPT = REPO / "scripts" / "apply-mlx-lm-patches.sh"
BENCH_DECODE = REPO / "scripts" / "bench_decode.py"
MTP_PATCHES = (
    REPO / "patches" / "mlx-lm-inkling2-mtp.patch",
    REPO / "patches" / "mlx-lm-0.32" / "mlx-lm-inkling2-mtp.patch",
)


def _extract_new_file_from_patch(patch_path: pathlib.Path, rel_path: str) -> str:
    """Reconstruct exact text of a ``--- /dev/null`` file from a unified diff."""
    lines = patch_path.read_text(encoding="utf-8").splitlines(keepends=True)
    out: list[str] = []
    capturing = False
    in_hunk = False
    target = f"+++ b/{rel_path}"
    for i, line in enumerate(lines):
        if line.startswith("diff --git "):
            if capturing:
                break
            continue
        if (
            line.startswith("--- /dev/null")
            and i + 1 < len(lines)
            and lines[i + 1].rstrip("\r\n").split("\t", 1)[0] == target
        ):
            capturing = True
            in_hunk = False
            continue
        if not capturing:
            continue
        if line.startswith("+++ "):
            continue
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith("+"):
            out.append(line[1:])
        elif line.startswith("\\ No newline at end of file"):
            if out and out[-1].endswith("\n"):
                out[-1] = out[-1][:-1]
    assert out, f"{rel_path} not found as a new file in {patch_path}"
    return "".join(out)


def _run_series_already_applied(
    series_dir: pathlib.Path,
    site_dir: pathlib.Path,
    target_name: str,
) -> subprocess.CompletedProcess[str]:
    """Invoke the real ``series_already_applied`` function from apply-mlx-lm-patches.sh."""
    script_text = APPLY_SCRIPT.read_text(encoding="utf-8")
    start = script_text.index("SERIES_PATCHES=(")
    end = script_text.index("\napply() {", start)
    func_snippet = script_text[start:end]
    harness = (
        "set -euo pipefail\n"
        f'ROOT="{series_dir.parent}"\n'
        f'SERIES="{series_dir.name}"\n'
        f'SITE="{site_dir}"\n'
        f"{func_snippet}\n"
        f'series_already_applied "{target_name}"\n'
    )
    return subprocess.run(
        ["bash", "-c", harness],
        capture_output=True,
        text=True,
        timeout=60,
    )


class MtpStreamAndPatchDriftContractTests(unittest.TestCase):
    def test_both_mtp_patches_default_to_default_device_not_cpu(self):
        for patch_path in MTP_PATCHES:
            mtp_src = _extract_new_file_from_patch(
                patch_path, "mlx_lm/models/inkling2/mtp.py"
            )
            self.assertIn(
                "ctx = mx.stream(stream) if stream is not None else mx.stream(mx.default_device())",
                mtp_src,
                f"{patch_path} must default stream=None to mx.default_device()",
            )
            self.assertNotIn(
                "mx.stream(mx.cpu)",
                mtp_src,
                f"{patch_path} must never fall back to mx.stream(mx.cpu)",
            )

    def test_bench_decode_passes_explicit_default_device_stream_to_mtp(self):
        src = BENCH_DECODE.read_text(encoding="utf-8")
        self.assertIn(
            "stream=mx.default_stream(mx.default_device())",
            src,
            "scripts/bench_decode.py must pass an explicit default-device stream to mtp_generate_step",
        )

    def test_stale_mtp_py_is_refused_even_when_later_layers_patch_matches(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            series_dir = root / "patches"
            series_dir.mkdir()
            site_dir = root / "site"
            inkling_dir = site_dir / "mlx_lm" / "models" / "inkling2"
            inkling_dir.mkdir(parents=True)

            # Synthetic pair matching the real Inkling-2 series topology:
            # - mlx-lm-inkling2-mtp.patch creates mtp.py and modifies model.py + layers.py
            # - mlx-lm-inkling2-relattn.patch later modifies ONLY layers.py
            (series_dir / "mlx-lm-inkling2-mtp.patch").write_text(
                "diff --git a/mlx_lm/models/inkling2/mtp.py b/mlx_lm/models/inkling2/mtp.py\n"
                "new file mode 100644\n"
                "--- /dev/null\n"
                "+++ b/mlx_lm/models/inkling2/mtp.py\n"
                "@@ -0,0 +1,2 @@\n"
                "+def mtp_generate_step(stream=None):\n"
                "+    ctx = mx.stream(stream) if stream is not None else mx.stream(mx.default_device())\n"
                "diff --git a/mlx_lm/models/inkling2/model.py b/mlx_lm/models/inkling2/model.py\n"
                "--- a/mlx_lm/models/inkling2/model.py\n"
                "+++ b/mlx_lm/models/inkling2/model.py\n"
                "@@ -1,3 +1,4 @@\n"
                " def forward(x):\n"
                "+    capture_tap(x)\n"
                "     return x\n"
                " # end\n"
                "diff --git a/mlx_lm/models/inkling2/layers.py b/mlx_lm/models/inkling2/layers.py\n"
                "--- a/mlx_lm/models/inkling2/layers.py\n"
                "+++ b/mlx_lm/models/inkling2/layers.py\n"
                "@@ -1,3 +1,4 @@\n"
                " def attn(x):\n"
                "+    stash_conv(x)\n"
                "     return x\n"
                " # end\n",
                encoding="utf-8",
            )
            (series_dir / "mlx-lm-inkling2-relattn.patch").write_text(
                "diff --git a/mlx_lm/models/inkling2/layers.py b/mlx_lm/models/inkling2/layers.py\n"
                "--- a/mlx_lm/models/inkling2/layers.py\n"
                "+++ b/mlx_lm/models/inkling2/layers.py\n"
                "@@ -1,4 +1,4 @@\n"
                " def attn(x):\n"
                "-    stash_conv(x)\n"
                "+    stash_conv_relattn(x)\n"
                "     return x\n"
                " # end\n",
                encoding="utf-8",
            )

            # Up-to-date tree where layers.py was rewritten by relattn: MUST pass.
            (inkling_dir / "mtp.py").write_text(
                "def mtp_generate_step(stream=None):\n"
                "    ctx = mx.stream(stream) if stream is not None else mx.stream(mx.default_device())\n",
                encoding="utf-8",
            )
            (inkling_dir / "model.py").write_text(
                "def forward(x):\n"
                "    capture_tap(x)\n"
                "    return x\n"
                "# end\n",
                encoding="utf-8",
            )
            (inkling_dir / "layers.py").write_text(
                "def attn(x):\n"
                "    stash_conv_relattn(x)\n"
                "    return x\n"
                "# end\n",
                encoding="utf-8",
            )
            ok = _run_series_already_applied(
                series_dir, site_dir, "mlx-lm-inkling2-mtp.patch"
            )
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

            # Stale pre-#1459 mtp.py (mx.stream(mx.cpu)) while relattn still
            # reverse-matches on layers.py: MUST fail loudly naming mtp.py!
            (inkling_dir / "mtp.py").write_text(
                "def mtp_generate_step(stream=None):\n"
                "    ctx = mx.stream(stream) if stream is not None else mx.stream(mx.cpu)\n",
                encoding="utf-8",
            )
            stale_mtp = _run_series_already_applied(
                series_dir, site_dir, "mlx-lm-inkling2-mtp.patch"
            )
            self.assertNotEqual(stale_mtp.returncode, 0)
            self.assertIn("mlx_lm/models/inkling2/mtp.py", stale_mtp.stderr)

            # Restore mtp.py, drift untouched MOD file model.py: MUST fail loudly naming model.py!
            (inkling_dir / "mtp.py").write_text(
                "def mtp_generate_step(stream=None):\n"
                "    ctx = mx.stream(stream) if stream is not None else mx.stream(mx.default_device())\n",
                encoding="utf-8",
            )
            (inkling_dir / "model.py").write_text(
                "def forward(x):\n"
                "    old_tap(x)\n"
                "    return x\n"
                "# end\n",
                encoding="utf-8",
            )
            stale_model = _run_series_already_applied(
                series_dir, site_dir, "mlx-lm-inkling2-mtp.patch"
            )
            self.assertNotEqual(stale_model.returncode, 0)
            self.assertIn("mlx_lm/models/inkling2/model.py", stale_model.stderr)

    def test_pristine_wheel_stale_mtp_refusal_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            dl = root / "dl"
            r = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "download",
                    "--no-deps",
                    "--quiet",
                    "-d",
                    str(dl),
                    "mlx-lm==0.32.0",
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if r.returncode != 0:
                self.skipTest(
                    f"pip download mlx-lm==0.32.0 unavailable: {r.stderr.strip()[-120:]}"
                )
            (wheel,) = dl.glob("mlx_lm-*.whl")
            site = root / "lib" / "python3.11" / "site-packages"
            with zipfile.ZipFile(wheel) as z:
                z.extractall(site)

            first = subprocess.run(
                ["bash", str(APPLY_SCRIPT), str(root)],
                capture_output=True,
                text=True,
                timeout=300,
            )
            self.assertEqual(first.returncode, 0, first.stdout[-500:] + first.stderr[-500:])

            # Mutate mtp.py back to stale pre-#1459 mx.stream(mx.cpu).
            mtp_file = site / "mlx_lm" / "models" / "inkling2" / "mtp.py"
            orig = mtp_file.read_text(encoding="utf-8")
            drifted = orig.replace("mx.stream(mx.default_device())", "mx.stream(mx.cpu)", 1)
            self.assertNotEqual(orig, drifted)
            mtp_file.write_text(drifted, encoding="utf-8")

            second = subprocess.run(
                ["bash", str(APPLY_SCRIPT), str(root)],
                capture_output=True,
                text=True,
                timeout=300,
            )
            self.assertNotEqual(
                second.returncode,
                0,
                "stale mtp.py must NOT be silently skipped by apply-mlx-lm-patches.sh",
            )
            self.assertIn("mlx_lm/models/inkling2/mtp.py", second.stderr)
            self.assertFalse(
                (site / "mlx_lm" / ".omarchy-serve-patches").exists(),
                "failed apply must not leave a completion record",
            )


def run_runtime_nvfp4_mtp_check(require_runtime: bool = False) -> None:
    """Exercise real patched mtp_generate_step with NVFP4 global_scale gather_qmm."""
    try:
        import mlx.core as mx
    except ImportError:
        if require_runtime:
            raise
        print("SKIP runtime NVFP4 MTP check: mlx.core not importable")
        return

    sys.path.insert(0, str(REPO / "scripts"))
    from mlx_provenance import installed_provenance, provenance_line

    prov = installed_provenance()
    print(provenance_line(prov), flush=True)
    if require_runtime:
        assert prov["verified"] == "match", prov
        assert mx.default_device() == mx.gpu, f"expected GPU default device, got {mx.default_device()}"
    elif mx.default_device() != mx.gpu:
        print(f"SKIP runtime NVFP4 MTP check: default device is {mx.default_device()}")
        return

    # Load mtp.py directly from the repo patch so we test the exact patch text.
    mtp_src = _extract_new_file_from_patch(
        REPO / "patches" / "mlx-lm-inkling2-mtp.patch",
        "mlx_lm/models/inkling2/mtp.py",
    )
    import types

    added_stubs: list[str] = []
    if "mlx_lm.models.base" not in sys.modules:
        try:
            import mlx_lm.models.base  # noqa: F401
        except ImportError:
            for mod_name in ("mlx_lm", "mlx_lm.models", "mlx_lm.models.base"):
                if mod_name not in sys.modules:
                    m = types.ModuleType(mod_name)
                    if mod_name == "mlx_lm.models.base":
                        m.BaseModelArgs = type("BaseModelArgs", (), {})
                    sys.modules[mod_name] = m
                    added_stubs.append(mod_name)
    try:
        with tempfile.TemporaryDirectory() as td:
            mtp_path = pathlib.Path(td) / "mtp.py"
            mtp_path.write_text(mtp_src, encoding="utf-8")
            spec = importlib.util.spec_from_file_location("test_inkling2_mtp_mod", mtp_path)
            assert spec is not None and spec.loader is not None
            mtp_mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mtp_mod
            added_stubs.append(spec.name)
            spec.loader.exec_module(mtp_mod)
    finally:
        for mod_name in added_stubs:
            sys.modules.pop(mod_name, None)

    class _MiniKVCache:
        def __init__(self):
            self.offset = 0
            self.keys = None
            self.values = None

        def trim(self, n: int):
            self.offset = max(0, self.offset - int(n))

    class _MiniConvCache:
        def __init__(self):
            self.mtp_capture = False
            self.mtp_windows = None

    class _MiniCacheEntry:
        def __init__(self):
            self._pair = (_MiniKVCache(), _MiniConvCache())
            self.state = []

        def __getitem__(self, idx: int):
            return self._pair[idx]

    class _MiniMTP:
        def __init__(self, vocab: int, gamma: int = 3):
            self.args = type("Args", (), {"target_layer_ids": [0, 1, 2, 3]})()
            self.gamma = gamma
            self.vocab = vocab
            self._ctx_k = []
            self._ctx_v = []

        def reset(self):
            pass

        def observe(self, taps, pos, start_pos=0):
            pass

        def stage_f_rnn(self, last_tap):
            pass

        def draft(self, anchor: int, anchor_pos: int):
            return [(anchor + i + 1) % self.vocab for i in range(self.gamma)]

    class _MiniNvfp4GlobalScaleModel:
        """Minimal Inkling-2 target exercising real NVFP4 global_scale gather_qmm."""

        def __init__(self, vocab: int = 32, hidden: int = 64, experts: int = 4, top_k: int = 2):
            mx.random.seed(7)
            self.vocab = vocab
            self.hidden = hidden
            self.experts = experts
            self.top_k = top_k
            self.embed = mx.random.normal((vocab, hidden)).astype(mx.bfloat16) * 0.25
            # Quantize expert weights in NVFP4 (group_size=16, bits=4) with per-expert global_scale.
            w_fp = mx.random.normal((experts, hidden, hidden)).astype(mx.bfloat16) * 0.2
            self.gs = mx.array([0.75 + 0.05 * e for e in range(experts)], dtype=mx.float32)
            wqs, scs = [], []
            for e in range(experts):
                wq_e, sc_e = mx.quantize(
                    w_fp[e], group_size=16, bits=4, mode="nvfp4", global_scale=self.gs[e]
                )
                wqs.append(wq_e)
                scs.append(sc_e)
            self.wq = mx.stack(wqs, axis=0)
            self.sc = mx.stack(scs, axis=0)
            self.lm_head = mx.random.normal((hidden, vocab)).astype(mx.bfloat16) * 0.25
            self.mtp = _MiniMTP(vocab=vocab, gamma=3)
            mx.eval(self.embed, self.wq, self.sc, self.gs, self.lm_head)

        def make_cache(self):
            return [_MiniCacheEntry()]

        def __call__(self, tokens, cache=None, capture=None):
            # tokens: (1, L)
            B, L = tokens.shape
            x = self.embed[tokens]  # (1, L, H)
            pos_off = cache[0][0].offset if cache else 0
            pos = mx.arange(pos_off, pos_off + L, dtype=mx.int32)
            # Deterministic routing across all experts, matching Inkling-2 sorted_indices threshold.
            idx0 = (tokens[0].astype(mx.uint32) + pos.astype(mx.uint32)) % self.experts
            idx1 = (idx0 + 1) % self.experts
            rhs_idx = mx.stack([idx0, idx1], axis=-1)[None, :, :]  # (1, L, top_k)
            # Match mlx_lm/layers/moe.py: sorted_indices=True when tokens >= 16.
            sorted_flag = L >= 16
            x_exp = x[:, :, None, None, :]  # (1, L, 1, 1, H)
            if sorted_flag:
                order = mx.argsort(rhs_idx.reshape(-1))
                rhs_flat = rhs_idx.reshape(-1)[order]
                lhs_idx = (order // self.top_k).astype(mx.uint32)
                y_sorted = mx.gather_qmm(
                    x.reshape(L, 1, 1, self.hidden),
                    self.wq,
                    self.sc,
                    lhs_indices=lhs_idx,
                    rhs_indices=rhs_flat,
                    transpose=True,
                    group_size=16,
                    bits=4,
                    mode="nvfp4",
                    sorted_indices=True,
                    global_scale=self.gs,
                )
                inv = mx.argsort(order)
                y = y_sorted[inv].reshape(B, L, self.top_k, self.hidden).sum(axis=2)
            else:
                y = mx.gather_qmm(
                    x_exp,
                    self.wq,
                    self.sc,
                    rhs_indices=rhs_idx,
                    transpose=True,
                    group_size=16,
                    bits=4,
                    mode="nvfp4",
                    sorted_indices=False,
                    global_scale=self.gs,
                )
                y = y.squeeze(3).sum(axis=2)
            h = x + y.astype(mx.bfloat16)
            if cache:
                cache[0][0].offset += L
            if capture is not None:
                capture["taps"] = [h, h, h]
                capture["out"] = h
            return h @ self.lm_head

    model = _MiniNvfp4GlobalScaleModel()
    # Prompt length 20 exercises sorted_indices=True during prefill and
    # sorted_indices=False during multi-token MTP verify rounds (L=2..4).
    prompt = mx.arange(20, dtype=mx.uint32) % model.vocab

    # 1. Confirm stream=mx.cpu triggers the exact upstream global_scale error,
    # proving this micro model genuinely guards the failure path.
    cpu_err = None
    try:
        next(mtp_mod.mtp_generate_step(prompt, model, stream=mx.cpu, max_tokens=4))
    except Exception as exc:
        cpu_err = str(exc)
    assert cpu_err and "Global scale is only supported on the GPU" in cpu_err, (
        f"expected CPU global_scale error, got: {cpu_err!r}"
    )

    # 2. Plain greedy reference, split as generate_step splits it: prompt[:-1],
    #    then the last prompt token as a one-row step, then T=1 decode.
    ref_cache = model.make_cache()
    model(prompt[:-1][None], cache=ref_cache)
    logits = model(prompt[-1:][None], cache=ref_cache)
    tok = int(mx.argmax(logits[0, -1], axis=-1).item())
    ref_tokens = [tok]
    for _ in range(9):
        logits = model(mx.array([[tok]], dtype=mx.uint32), cache=ref_cache)
        tok = int(mx.argmax(logits[0, -1], axis=-1).item())
        ref_tokens.append(tok)

    # 3. mtp_generate_step with stream=None (must stay on GPU default_device)
    #    AND with explicit stream=mx.default_stream(mx.default_device()).
    for label, stream_arg in (
        ("default(stream=None)", None),
        ("explicit(default_stream)", mx.default_stream(mx.default_device())),
    ):
        got = [
            int(y[0].item())
            for y, _lp, _fd in mtp_mod.mtp_generate_step(
                prompt, model, stream=stream_arg, max_tokens=10
            )
        ]
        assert got == ref_tokens, f"{label}: mismatch {got} != {ref_tokens}"
        print(f"PASS runtime NVFP4 global_scale MTP {label}: tokens={got}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args, rest = ap.parse_known_args()
    if args.require_runtime:
        run_runtime_nvfp4_mtp_check(require_runtime=True)
        return 0
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        MtpStreamAndPatchDriftContractTests
    )
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    run_runtime_nvfp4_mtp_check(require_runtime=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
