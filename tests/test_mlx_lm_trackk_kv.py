# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Track K compact KV (robbiemu/sufficient-work, MIT) contract tests.

``mlx_lm.models.trackk_kv`` seals every full 128-row KV tile into two int8
code planes (key_high, shared) plus BF16 affine headers and per-32-row
Euclidean error bounds — asymmetric K10/V6 at ~52% of dense BF16. Tail rows
stay dense; ``--trackk-kv`` converts layers ``--trackk-start-layer`` and
beyond so early layers never leave dense BF16.

Codec and cache tests run the real series patch in a child process against
a patched mlx_lm tree — the installed package when present, else a pristine
pinned wheel with the full series applied (the mlx[cpu] CI leg). They skip
when no mlx backend can eval at all.
"""

import functools
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
PATCH31 = REPO / "patches" / "mlx-lm-trackk-kv.patch"
PATCH32 = REPO / "patches" / "mlx-lm-0.32" / "mlx-lm-trackk-kv.patch"
SCRIPT = REPO / "scripts" / "apply-mlx-lm-patches.sh"

CHILD = r"""
import json, sys
import mlx.core as mx
import numpy as np

sys.path.insert(0, sys.argv[1])
from mlx_lm.models.cache import KVCache
from mlx_lm.models.trackk_kv import TrackKKVCache, open_tile, seal_tile, trackk_entry

mx.random.seed(0)
B, H, S, D = 1, 2, 300, 128
k = (mx.random.normal((B, H, S, D)) * 0.4).astype(mx.bfloat16)
v = (mx.random.normal((B, H, S, D)) * 0.3).astype(mx.bfloat16)

out = {}

# --- codec round-trip on one sealed tile -------------------------------
kt = k[:, :, :128, :].astype(mx.float32)
vt = v[:, :, :128, :].astype(mx.float32)
packed, hdr, meta, vbound = seal_tile(kt, vt)
mx.eval(packed, hdr, meta, vbound)
out["packed_shape"] = list(packed.shape)
out["hdr_shape"] = list(hdr.shape)
out["meta_shape"] = list(meta.shape)
dk, dv = open_tile(packed, hdr)
kn, vn = (
    np.array(k[:, :, :128, :].astype(mx.float32)),
    np.array(v[:, :, :128, :].astype(mx.float32)),
)
dkn, dvn = np.array(dk.astype(mx.float32)), np.array(dv.astype(mx.float32))
out["k_err"] = float(np.abs(kn - dkn).max())
out["v_err"] = float(np.abs(vn - dvn).max())
out["meta_finite"] = bool(np.isfinite(np.array(meta)).all())
out["vbound_ok"] = bool(
    (np.array(vbound)[..., 0] <= np.array(vbound)[..., 1]).all()
)

# --- cache append / seal / tail -----------------------------------------
c = TrackKKVCache()
kf, vf = c.update_and_fetch(k, v)
mx.eval(kf, vf)
out["shape_ok"] = list(kf.shape) == list(k.shape)
out["cache_err"] = float(mx.abs(kf.astype(mx.float32) - k.astype(mx.float32)).max().item())

# decode-step append stays correct across the tile boundary
k1 = (mx.random.normal((B, H, 1, D)) * 0.4).astype(mx.bfloat16)
v1 = (mx.random.normal((B, H, 1, D)) * 0.3).astype(mx.bfloat16)
kf2, vf2 = c.update_and_fetch(k1, v1)
mx.eval(kf2)
out["decode_ok"] = c.offset == S + 1 and kf2.shape[-2] == S + 1
out["offset"] = c.offset
out["sealed"] = c.sealed_tiles
out["tail"] = c._tail
out["nbytes_ratio"] = c.nbytes / (B * H * S * D * 2 * 2)

# state round-trip
st = c.state
ms = c.meta_state
c2 = TrackKKVCache()
c2.state = st
c2.meta_state = ms
kf3, _ = c2.keys_and_values()
mx.eval(kf3)
out["state_ok"] = (
    c2.offset == c.offset and c2.sealed_tiles == c.sealed_tiles
    and float(mx.abs(kf3 - kf2).max().item()) == 0.0
)

# trim across a sealed boundary: drop 100 -> 201 rows (1 sealed tile + 73 tail)
c2.trim(100)
kk, _ = c2.keys_and_values()
mx.eval(kk)
out["trim_ok"] = kk.shape[-2] == 201 and c2.offset == 201

# dense -> trackk conversion through trackk_entry
d = KVCache()
d.update_and_fetch(k, v)
t = trackk_entry(d, 0)
kf4, _ = t.update_and_fetch(k1, v1)
mx.eval(kf4)
out["convert_ok"] = (
    isinstance(t, TrackKKVCache)
    and t.offset == S + 1
    and t.sealed_tiles == 2
    and kf4.shape[-2] == S + 1
)

# ingest boundary sweep: a remainder above one tile must not overflow the
# dense tail buffer (broadcast crash repro at S=257/300/2048)
bounds = {}
for s in (255, 256, 257, 384):
    bc = TrackKKVCache()
    bk = (mx.random.normal((B, H, s, D)) * 0.4).astype(mx.bfloat16)
    bv = (mx.random.normal((B, H, s, D)) * 0.3).astype(mx.bfloat16)
    bout, _ = bc.update_and_fetch(bk, bv)
    mx.eval(bout)
    bounds[str(s)] = [bc.offset, bc.sealed_tiles, bc._tail, list(bout.shape)]
out["bounds"] = bounds

# asymptotic compression: at 1024 rows the sealed tiles must beat dense bf16
# (small prompts stay net-negative — min tile-table capacity dominates)
big = TrackKKVCache()
S2 = 1024
bk2 = (mx.random.normal((B, H, S2, D)) * 0.4).astype(mx.bfloat16)
bv2 = (mx.random.normal((B, H, S2, D)) * 0.3).astype(mx.bfloat16)
big_k, _ = big.update_and_fetch(bk2, bv2)
mx.eval(big_k)
out["big_ratio"] = big.nbytes / (B * H * S2 * D * 2 * 2)
out["big_sealed"] = big.sealed_tiles
out["big_tail"] = big._tail

# non-128 head dim stays a plain KVCache
k5 = mx.random.normal((B, H, 8, 64)).astype(mx.bfloat16)
v5 = mx.random.normal((B, H, 8, 64)).astype(mx.bfloat16)
d5 = KVCache()
d5.update_and_fetch(k5, v5)
out["skip_dim"] = trackk_entry(d5, 0) is d5

# layer gate: offset below start is untouched
d6 = KVCache()
d6.update_and_fetch(k[:, :, :64], v[:, :, :64])
out["skip_start"] = trackk_entry(d6, 128) is d6

print(json.dumps(out))
"""


def _mx_eval():
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            "import mlx.core as mx; mx.eval(mx.array([1.0]) + 1)",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return r.returncode == 0


def _patched_tree(tmp_path):
    import mlx_lm

    site = pathlib.Path(mlx_lm.__file__).resolve().parent.parent
    root = tmp_path / "root"
    shutil.copytree(site / "mlx_lm", root / "mlx_lm")
    return root


def _cpu_wheel():
    """True when the upstream MLX CPU wheel is installed (mlx-cpu dist)."""
    try:
        from importlib.metadata import version as dist_version

        dist_version("mlx-cpu")
        return True
    except Exception:
        return False


@functools.lru_cache(maxsize=None)
def _series_site(version):
    """Pristine pinned mlx-lm with the full patch series applied."""
    from tests.test_apply_mlxlm_series import _apply, _pristine_venv

    root = pathlib.Path(tempfile.mkdtemp())
    venv_root = _pristine_venv(root, version)
    r = _apply(venv_root)
    if r.returncode != 0:
        return None
    return venv_root / "lib" / "python3.11" / "site-packages"


def _codec_sites():
    """site-packages dirs the CHILD interpreter can import mlx_lm from."""
    sites = []
    try:
        import mlx_lm
    except Exception:
        mlx_lm = None
    if mlx_lm is not None:
        root = _patched_tree(pathlib.Path(tempfile.mkdtemp()))
        for patch in (PATCH32, PATCH31):
            r = subprocess.run(
                ["patch", "-s", "-d", str(root), "-p1", "--dry-run", "-i", str(patch)],
                capture_output=True,
                text=True,
            )
            if r.returncode == 0:
                subprocess.run(
                    ["patch", "-s", "-d", str(root), "-p1", "-i", str(patch)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                sites.append((patch.name, root))
                break
    if _cpu_wheel():
        from tests.test_apply_mlxlm_series import VERSIONS

        for version in VERSIONS:
            try:
                site = _series_site(version)
            except Exception:
                site = None
            if site is not None:
                sites.append((f"series-{version}", site))
    return sites


class TrackKPatchWiring(unittest.TestCase):
    def test_patches_exist_in_both_series(self):
        for p in (PATCH31, PATCH32):
            self.assertTrue(p.is_file(), p)

    def test_patch_registered_in_series_and_script(self):
        txt = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("mlx-lm-trackk-kv.patch", txt)
        self.assertIn("apply mlx-lm-trackk-kv.patch", txt)
        series = txt.split("SERIES_PATCHES=(")[1].split(")")[0].split()
        self.assertIn("mlx-lm-trackk-kv.patch", series)
        # parameter-views must stay the last series apply (its hunks anchor on
        # the final layers.py); trackk-kv sits directly before it.
        self.assertLess(
            series.index("mlx-lm-trackk-kv.patch"),
            series.index("mlx-lm-inkling2-parameter-views.patch"),
        )

    def test_patch_content_contract(self):
        for p in (PATCH31, PATCH32):
            txt = p.read_text(encoding="utf-8")
            for token in (
                "b/mlx_lm/models/trackk_kv.py",
                "class TrackKKVCache:",
                "def seal_tile(",
                "def open_tile(",
                "def trackk_entry(",
                "def configure_trackk_kv(",
                '"--trackk-kv"',
                '"--trackk-start-layer"',
            ):
                self.assertIn(token, txt, f"{p.name}: {token}")

    def test_twin_module_section_identical(self):
        # Both series ship the same trackk_kv.py payload; generate.py hunks
        # may carry series-specific context.
        def module_section(path):
            txt = path.read_text(encoding="utf-8")
            i = txt.index("diff --git a/mlx_lm/models/trackk_kv.py")
            return txt[i:]

        self.assertEqual(module_section(PATCH31), module_section(PATCH32))

    def test_patch_applies_on_both_pins(self):
        if not _cpu_wheel():
            self.skipTest("requires the upstream MLX CPU wheel")
        from tests.test_apply_mlxlm_series import VERSIONS

        for version in VERSIONS:
            site = _series_site(version)
            self.assertIsNotNone(site, f"full series failed on mlx-lm {version}")
            self.assertTrue(
                (site / "mlx_lm" / "models" / "trackk_kv.py").is_file(), version
            )
            gen = (site / "mlx_lm" / "generate.py").read_text(encoding="utf-8")
            self.assertIn("configure_trackk_kv", gen, version)


class TrackKCodecTests(unittest.TestCase):
    def _run_child(self):
        if not _mx_eval():
            self.skipTest("no mlx backend can eval on this host")
        sites = _codec_sites()
        if not sites:
            self.skipTest("no patched mlx_lm tree available")
        outs = []
        for label, site in sites:
            r = subprocess.run(
                [sys.executable, "-c", CHILD, str(site)],
                capture_output=True,
                text=True,
                timeout=900,
            )
            self.assertEqual(r.returncode, 0, f"{label}: {r.stderr[-2000:]}")
            import json

            outs.append((label, json.loads(r.stdout.strip().splitlines()[-1])))
        return outs

    def test_codec_and_cache_contract(self):
        for label, out in self._run_child():
            with self.subTest(tree=label):
                self.assertEqual(out["packed_shape"], [1, 2, 128, 128, 2])
                self.assertEqual(out["hdr_shape"], [1, 2, 4, 128])
                self.assertEqual(out["meta_shape"], [1, 2, 4, 10])
                self.assertLess(out["k_err"], 0.05)
                self.assertLess(out["v_err"], 0.05)
                self.assertTrue(out["meta_finite"])
                self.assertTrue(out["vbound_ok"])
                self.assertEqual(out["offset"], 301)
                self.assertEqual(out["sealed"], 2)
                self.assertEqual(out["tail"], 45)
                self.assertTrue(out["shape_ok"])
                self.assertTrue(out["decode_ok"])
                self.assertTrue(out["state_ok"])
                self.assertTrue(out["trim_ok"])
                self.assertTrue(out["convert_ok"])
                self.assertTrue(out["skip_dim"])
                self.assertTrue(out["skip_start"])
                for s, sealed, tail in (
                    (255, 1, 127),
                    (256, 2, 0),
                    (257, 2, 1),
                    (384, 3, 0),
                ):
                    self.assertEqual(
                        out["bounds"][str(s)][:3], [s, sealed, tail], s
                    )
                    self.assertEqual(out["bounds"][str(s)][3], [1, 2, s, 128], s)
                self.assertEqual(out["big_sealed"], 8)
                self.assertEqual(out["big_tail"], 0)
                self.assertLess(out["big_ratio"], 0.75)
                # codec loss must stay far below dense bf16 noise floor concerns:
                # K10/V6 relative error ~1e-2, never above 5% of signal range here
                self.assertLess(out["cache_err"], 0.2)
