# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""End-to-end regression for scripts/apply-mlx-lm-patches.sh on pristine mlx-lm trees.

The v0.7.30 g1-clean-install gate caught this failure class: the three 0.32-only
python patchers (kv-maskless, kv-host-offset, batch-greedy-head) anchor on the
mlx-lm 0.32 BatchKVCache/generate API and ran unconditionally in the 0.31.3
series too, so every pristine mlx-lm 0.31.3 tree (the version install.sh pins)
exited 1 mid-series at "unrecognized BatchKVCache content". This test applies
the FULL series, in the installer's order, to a pristine pip mlx-lm tree for
each supported line and pins the contract:

- the first run exits 0 and selects the right series for the tree;
- a second run exits 0 (idempotent: "already patched" is reported, not an error);
- per-line markers: both series carry the unconditional KV host offset mirror
  (no switch), while the
  0.31.3 series leaves the 0.32-only masking and greedy patches out;
- where mlx.core is importable (CPU is enough), the patched trees behave:
  0.32 BatchKVCache.make_mask(1) drops the all-valid decode mask and keeps the
  prefill mask; 0.31.3 keeps the upstream array mask for both.

Needs network for `pip download --no-deps` of the pinned wheels; skips that
case when pip or the network cannot provide them.
"""

import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
import zipfile

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "apply-mlx-lm-patches.sh"
VERSIONS = ["0.31.3", "0.32.0"]


def _pristine_venv(root: pathlib.Path, version: str) -> pathlib.Path:
    """A venv-shaped tree whose mlx_lm comes straight from the pinned wheel."""
    dl = root / "dl"
    r = subprocess.run(
        [sys.executable, "-m", "pip", "download", "--no-deps", "--quiet",
         "-d", str(dl), f"mlx-lm=={version}"],
        capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        pytest.skip(f"pip download mlx-lm=={version} failed, "
                    f"no pristine tree: {r.stderr.strip()[-160:]}")
    (wheel,) = dl.glob("mlx_lm-*.whl")
    with zipfile.ZipFile(wheel) as z:
        z.extractall(root / "lib" / "python3.11" / "site-packages")
    return root


@pytest.fixture(scope="module", params=VERSIONS)
def venv(request, tmp_path_factory):
    return _pristine_venv(tmp_path_factory.mktemp(f"mlxlm-{request.param}"),
                          request.param), request.param


def _apply(venv_root: pathlib.Path):
    return subprocess.run(["bash", str(SCRIPT), str(venv_root)],
                          capture_output=True, text=True, timeout=600)


def _patched_mlx_lm(root: pathlib.Path, version: str) -> pathlib.Path:
    """The pinned mlx_lm with the full series applied, for patched code that
    runs on the stock MLX CPU wheel; skips without that wheel."""
    pytest.importorskip("mlx.core")
    try:
        from importlib.metadata import version as dist_version

        dist_version("mlx-cpu")
    except Exception:
        pytest.skip("requires the upstream MLX CPU wheel")
    r = _apply(_pristine_venv(root, version))
    assert r.returncode == 0, r.stdout[-400:] + r.stderr[-400:]
    return root / "lib" / "python3.11" / "site-packages" / "mlx_lm"


def _run_patched(code: str, site: pathlib.Path):
    """Run ``code`` in a fresh interpreter whose argv[1] is the patched mlx_lm."""
    r = subprocess.run([sys.executable, "-c", code, str(site)], capture_output=True,
                       text=True, timeout=300,
                       env=dict(os.environ, PYTHONPATH=str(REPO / "scripts")))
    assert r.returncode == 0, r.stderr[-1200:]


def test_cold_four_chat_prefill_reserves_only_the_current_segment(tmp_path):
    pytest.importorskip("transformers")
    site = _patched_mlx_lm(tmp_path, "0.32.0")
    _run_patched(
        """
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(sys.argv[1]).parent))
import mlx.core as mx
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import KVCache

class EchoKV:
    args = SimpleNamespace(num_attention_heads=1, num_key_value_heads=1, head_dim=4)

    def make_cache(self):
        return [KVCache()]

    def __call__(self, tokens, cache):
        b, n = tokens.shape
        k = mx.broadcast_to(tokens[:, None, :, None].astype(mx.float32), (b, 1, n, 4))
        cache[0].update_and_fetch(k, k + 20)
        return mx.broadcast_to(mx.arange(16, dtype=mx.float32), (b, n, 16))

mx.set_default_device(mx.cpu)
runner = BatchGenerator(EchoKV(), prefill_batch_size=4, completion_batch_size=4,
                        prefill_step_size=2048, max_tokens=3)
prefix = 32767
uids = runner.insert_segments([[[i] * prefix, [i + 4]] for i in range(1, 5)])
runner.next()
cache = runner._prompt_batch.prompt_cache[0]
assert cache.size() == 2048 and cache.offset.tolist() == [2048] * 4
assert cache.keys.shape == (4, 1, 32768, 4)
for _ in range(15):
    runner.next()
    assert cache.keys.shape[2] == 32768
assert cache.size() == prefix
assert cache.keys[:, 0, prefix - 1, 0].tolist() == [1, 2, 3, 4]
assert cache.values[:, 0, prefix - 1, 0].tolist() == [21, 22, 23, 24]
runner.next()  # Move the four rows from prefill to decode.
seen = {u: [] for u in uids}
for _ in range(3):
    _, out = runner.next()
    for row in out:
        seen[row.uid].append(row.token)
assert list(seen.values()) == [[15] * 3] * 4
runner.close()

# The first cache allocation is based on the current segment, not the
# request's total length across multiple segments or the decode budget.
runner = BatchGenerator(EchoKV(), prefill_step_size=256)
runner.insert_segments([[[2] * 513, [3] * 4097]])
runner.next()
cache = runner._prompt_batch.prompt_cache[0]
assert cache.size() == 256 and cache.keys.shape[2] == 768
runner.close()
""",
        site,
    )


@pytest.mark.parametrize("version", VERSIONS)
def test_server_selects_disk_prompt_cache(tmp_path, version):
    site = _patched_mlx_lm(tmp_path, version)
    _run_patched(r'''
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace
site = Path(sys.argv[1]).parent
sys.path.insert(0, str(site))
from mlx_lm import server
from omarchy_mlx.prefix_kv import TieredPromptCache
assert Path(inspect.getfile(TieredPromptCache)).parent == site / "omarchy_mlx"

server.mx.distributed.init = lambda: SimpleNamespace(rank=lambda: 0)
server.ModelProvider = lambda args: SimpleNamespace(cli_args=args)
server.ResponseGenerator = lambda provider, cache: cache
selected = []
server._run_http_server = lambda host, port, cache, **kwargs: selected.append(cache)

sys.argv = ["mlx_lm.server"]
server.main()
assert type(selected.pop()) is server.LRUPromptCache

sys.argv += ["--prompt-cache-cold-dir", str(Path(server.__file__).parent),
             "--prompt-cache-hot-mib", "0", "--prompt-cache-bytes", "1M"]
server.main()
cache = selected.pop()
assert type(cache) is TieredPromptCache
layer = server.make_prompt_cache(SimpleNamespace(layers=[None]))[0]
keys = server.mx.ones((1, 1, 3, 4))
layer.update_and_fetch(keys, keys)
cache.insert_cache("model", [1, 2, 3], [layer])
state, rest = cache.fetch_nearest_cache("model", [1, 2, 3, 4])
assert cache.hot_bytes == 0 and rest == [4] and state[0].offset == 3
merged = layer.merge(state)
assert merged.keys[0, 0, :3, :].sum().item() == 12
''', site)


@pytest.mark.parametrize("version", VERSIONS)
def test_vendored_qwen4_loop_commits_only_the_first_pass(tmp_path, version):
    pytest.importorskip("transformers")
    site = _patched_mlx_lm(tmp_path, version)
    _run_patched(
        """
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(sys.argv[1]).parent))
import mlx.core as mx
mx.set_default_device(mx.cpu)
from mlx_lm.generate import _merge_caches
from mlx_lm.models import cache as caches
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.qwen4_exp.loop import snapshot_core_cache
from mlx_lm.models.qwen4_exp.model import Qwen4ExpModel

reads = []
def attention(h, cache, **kwargs):
    for leaf in cache.caches:
        keys, values = leaf.update_and_fetch(h[:, None], -h[:, None])
        if isinstance(leaf.offset, mx.array):
            reads.append((leaf.offset.tolist(), leaf.left_padding.tolist(), keys, values))
        elif getattr(leaf, "prefix_offset", 0):
            assert getattr(leaf, "prefix_keys", None) is not None
            assert getattr(leaf, "prefix_values", None) is not None
            if type(leaf) is not KVCache:
                assert not leaf.empty()
                assert leaf.nbytes == sum(
                    x.nbytes for x in (leaf.prefix_keys, leaf.prefix_values, keys, values)
                )
            reads.append((leaf.prefix_keys, leaf.prefix_values, leaf.size(), keys, values))
    return h + 1

def recurrent(h, cache, **kwargs):
    cache[0] = h
    return h + 2

# A two-layer core with deterministic replay. No checkpoint is needed.
model = SimpleNamespace(first_attention=0, first_linear=1, hc=2,
                        layers=[attention, recurrent], hyper_connection_mixer=lambda h: h)
cache = [CacheList(KVCache()), ArraysCache(2)]
def step(batch=1):
    return Qwen4ExpModel.__call__(model, mx.zeros((batch, 1), mx.int32), cache,
                                  mx.ones((batch, 1, 2)))

assert step().tolist() == [[[4.] * 4]]
assert cache[0][0].offset == 1

passes = []
model.loop = SimpleNamespace(core=range(2), extra_passes=1, syndrome_early_exit=False,
                             syndrome_taus=(), workspace_entry=lambda a, prev, p: prev,
                             mix=lambda h, *args: h, record_decode_passes=passes.extend)
assert step().tolist() == [[[7.] * 4]]
assert passes == [2]
assert cache[0][0].offset == 2
assert cache[1][0].tolist() == [[[2.] * 4]]

# BatchGenerator merges both the attention and indexer leaves even for one row.
def row(n):
    layer = CacheList(KVCache(), KVCache())
    for leaf in layer.caches:
        leaf.reserve = 16
        x = mx.full((1, 1, n, 4), n, mx.float32)
        leaf.update_and_fetch(x, -x)
    return [layer, ArraysCache(2)]

for lengths in ([2], [1, 3, 2]):
    cache = _merge_caches([row(n) for n in lengths])
    assert type(cache[0][0]) is caches.BatchKVCache
    reads.clear()
    assert step(len(lengths)).tolist() == [[[7.] * 4]] * len(lengths)
    padding = [max(lengths) - n for n in lengths]
    assert len(reads) == 4
    for i, (offset, pad, keys, values) in enumerate(reads):
        assert offset == [n + 1 for n in lengths] and pad == padding
        assert keys[:, 0, :, 0].tolist() == [
            [0.] * p + [n] * n + [1. if i < 2 else 4.] for p, n in zip(padding, lengths)
        ]
        assert mx.array_equal(values, -keys).item()
    for leaf in cache[0].caches:
        assert leaf.size() == max(lengths) + 1
        assert leaf.offset.tolist() == [n + 1 for n in lengths]
        assert leaf.left_padding.tolist() == padding
        assert leaf.keys[:, 0, max(lengths), 0].tolist() == [1.] * len(lengths)
    assert cache[1][0].tolist() == [[[2.] * 4]] * len(lengths)

unsupported = [caches.QuantizedKVCache(), caches.BatchRotatingKVCache(16, [0])]
if hasattr(caches, "BatchQuantizedKVCache"):
    unsupported.append(caches.BatchQuantizedKVCache([0]))
for leaf in unsupported:
    try:
        snapshot_core_cache(CacheList(leaf))
    except TypeError as exc:
        assert "commit_p1" in str(exc)
    else:
        raise AssertionError(type(leaf))

# A serial disk restore keeps the frozen prefix separate from the live tail.
if hasattr(KVCache, "split_prefix"):
    cache = row(2)
    cache[0] = CacheList.from_state(cache[0].state)
    prefix = [(leaf.prefix_keys, leaf.prefix_values) for leaf in cache[0].caches]
    for prev in (0, 1):
        reads.clear()
        assert step().tolist() == [[[7.] * 4]]
        assert len(reads) == 4
        for i, (pk, pv, size, keys, values) in enumerate(reads):
            assert pk is prefix[i % 2][0] and pv is prefix[i % 2][1]
            assert size == 2 + prev + 1
            assert keys[0, 0, :, 0].tolist() == [1.] * prev + [1. if i < 2 else 4.]
            assert mx.array_equal(values, -keys).item()
        for leaf in cache[0].caches:
            assert leaf.offset == 2 + prev + 1
            assert leaf.keys_and_values()[0][0, 0, :, 0].tolist() == [2., 2.] + [1.] * (prev + 1)
""", site)


def test_full_series_applies(venv):
    venv_root, version = venv
    r = _apply(venv_root)
    detail = r.stdout[-800:] + r.stderr[-400:]
    assert r.returncode == 0, f"series failed on mlx-lm {version}:\n{detail}"
    expected_series = "patches/mlx-lm-0.32" if version == "0.32.0" else "patches"
    assert f"mlx-lm patch series: {expected_series}" in r.stdout
    models = venv_root / "lib" / "python3.11" / "site-packages" / "mlx_lm" / "models"
    qwen4 = (models / "qwen4_exp" / "layers.py").read_text()
    assert ("def _take_split(" in qwen4) == (version == "0.32.0")
    assets = {
        "bailing_moe_v3_vl.py": "ling33.py",
        "ling33_csa.py": "ling33_csa.py",
        "ling33_csa.LICENSE": "ling33-csa-license.txt",
    }
    for installed, source in assets.items():
        if version == "0.32.0":
            assert (models / installed).read_bytes() == (REPO / "omarchy_mlx" / source).read_bytes()
        else:
            assert not (models / installed).exists()


def test_second_run_is_idempotent(venv):
    venv_root, version = venv
    r = _apply(venv_root)
    detail = r.stdout[-800:] + r.stderr[-400:]
    assert r.returncode == 0, f"second run failed on mlx-lm {version}:\n{detail}"
    assert "already patched:" in r.stdout


def _tree_digest(pkg: pathlib.Path) -> str:
    """sha256 over every file under ``pkg`` (relative path and bytes), bytecode caches excluded."""
    digest = hashlib.sha256()
    for path in sorted(p for p in pkg.rglob("*")
                       if p.is_file() and "__pycache__" not in p.parts):
        digest.update(str(path.relative_to(pkg)).encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


@pytest.mark.parametrize("version", VERSIONS)
def test_one_run_is_a_fixed_point(tmp_path, version):
    """#2562: after one run on a fresh tree, a second run changes no file.

    The Qwen4 patchers used to run before the vendored qwen4_exp package was
    installed, so a fresh venv skipped all three and only a second run patched
    qwen4_exp; and mlx-lm-q4-sdpa-decode.patch applied again on every run,
    adding another def _q4_sdpa_decode_ok to base.py each time.
    """
    root = _pristine_venv(tmp_path, version)
    pkg = root / "lib" / "python3.11" / "site-packages" / "mlx_lm"
    first = _apply(root)
    assert first.returncode == 0, first.stdout[-800:] + first.stderr[-800:]
    assert "no qwen4_exp/" not in first.stdout, (
        f"a Qwen4 patcher ran before qwen4_exp was installed on mlx-lm {version}")
    # A no-op patcher is also a fixed point. The vendored Qwen4 model and
    # loader must both be hooked, alongside Qwen3.5's separate LoopRes hook.
    qwen = pkg / "models" / "qwen4_exp"
    assert (qwen / "loop.py").is_file()
    assert "snapshot_core_cache" in (qwen / "model.py").read_text()
    loader = (pkg / "utils.py").read_text()
    assert loader.count("load_loop_adapter(model, passes, model_path)") == 1
    assert loader.count("attach_loopres(model, model_path, passes)") == 1
    compile(loader, str(pkg / "utils.py"), "exec")
    after_first = _tree_digest(pkg)
    second = _apply(root)
    assert second.returncode == 0, second.stdout[-800:] + second.stderr[-800:]
    assert "qwen4-loop: loop.py already installed" in second.stdout
    reapplied = re.findall(r"^applied: .*$", second.stdout, re.M)
    assert not reapplied, f"second run re-applied on mlx-lm {version}: {reapplied}"
    assert _tree_digest(pkg) == after_first, (
        f"second run changed mlx_lm on mlx-lm {version}:\n{second.stdout[-800:]}")


@pytest.mark.parametrize("version", VERSIONS)
def test_bitlinear_fallback_on_upstream_cpu(tmp_path, version):
    """The installer upgrades an existing non-Metal gate without losing FP16 range."""
    pytest.importorskip("mlx.core")
    from importlib.metadata import PackageNotFoundError, version as dist_version

    try:
        dist_version("mlx-cpu")
    except PackageNotFoundError:
        pytest.skip("requires the upstream MLX CPU wheel")
    root = _pristine_venv(tmp_path, version)
    module = root / "lib/python3.11/site-packages/mlx_lm/models/bitlinear_layers.py"
    code = """
import importlib.util
import sys
import mlx.core as mx
from mlx_provenance import native_provenance, provenance_line

prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), flush=True)
assert prov["verified"] == "match", prov
mx.set_default_device(mx.cpu)
assert not mx.metal.is_available()
spec = importlib.util.spec_from_file_location("bitlinear_layers", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
for invert, scale in ((False, 0.5), (True, 2.0)):
    layer = module.BitLinear(1024, 8, bias=False, invert_weight_scales=invert)
    layer.weight = mx.stack([mx.full((1024,), 0b10_01_00_10, dtype=mx.uint8),
                             mx.full((1024,), 0b00_10_01_00, dtype=mx.uint8)])
    layer.weight_scale = mx.array([scale], dtype=mx.float16)
    result = layer(mx.full((1, 2, 1024), 100, dtype=mx.float16))
    assert result.dtype == mx.float16
    want = [51200, -51200, -51200, 0, 0, 51200, 51200, -51200]
    assert result.tolist() == [[want, want]], result
print("BitLinear FP16: finite output in both scale modes")
"""

    def run():
        result = subprocess.run(
            [sys.executable, "-c", code, str(module)],
            env=dict(os.environ, PYTHONPATH=str(REPO / "scripts")),
            capture_output=True, text=True, timeout=30,
        )
        print(result.stdout, end="")
        return result

    unpatched = run()
    assert unpatched.returncode != 0 and "[metal_kernel] No Metal back-end." in unpatched.stderr, (
        unpatched.stdout + unpatched.stderr
    )
    series = REPO / ("patches" if version == "0.31.3" else "patches/mlx-lm-0.32")
    legacy = subprocess.run(
        ["patch", "--batch", "--fuzz=0", "-p1", "-i",
         str(series / "mlx-lm-bitlinear-cpu-fallback.patch")],
        cwd=module.parents[2], capture_output=True, text=True, timeout=30,
    )
    assert legacy.returncode == 0, legacy.stdout + legacy.stderr
    overflow = run()
    assert overflow.returncode != 0 and "inf" in overflow.stderr, overflow.stdout + overflow.stderr

    applied = _apply(root)
    assert applied.returncode == 0, applied.stdout + applied.stderr
    patched = run()
    assert patched.returncode == 0, patched.stdout + patched.stderr
    repeated = _apply(root)
    assert repeated.returncode == 0, repeated.stdout + repeated.stderr
    assert "already applied: mlx-lm-bitlinear-fp32.patch" in repeated.stdout


def test_series_markers_per_line(venv):
    venv_root, version = venv
    models = venv_root / "lib" / "python3.11" / "site-packages" / "mlx_lm" / "models"
    cache = (models / "cache.py").read_text()
    generate = (venv_root / "lib" / "python3.11" / "site-packages"
                / "mlx_lm" / "generate.py").read_text()
    # Both lines carry the ssm-maskless patch (it supports both APIs).
    # The switch is gone: asserted via a split literal so this hygiene check
    # does not itself grep as a reference to the deleted variable.
    kv_switch = "MLX_OMARCHY_KV_HOST" + "_OFFSET"
    assert "MLX_OMARCHY_SSM_MASKLESS" in cache
    if version == "0.32.0":
        assert "MLX_OMARCHY_KV_MASKLESS" in cache
        assert kv_switch not in cache
        assert "MLX_OMARCHY_BATCH_GREEDY" in generate
    else:
        # The legacy port changes offset placement only, not masking or greedy decode.
        assert "MLX_OMARCHY_KV_MASKLESS" not in cache
        assert kv_switch not in cache
        assert "MLX_OMARCHY_BATCH_GREEDY" not in generate
    # Both lines route decode-shaped quantized attention to the fused
    # mx.fast.quantized_sdpa_decode primitive (MLX_OMARCHY_Q8_SDPA switch).
    base = (models / "base.py").read_text()
    assert "_q8_sdpa_decode_ok" in base
    assert "MLX_OMARCHY_Q8_SDPA" in base
    # The q4 sibling route applies on both lines too (#2278 kernel +
    # this routing patch): gs64 affine-q4 QuantizedKVCache decode steps
    # reach mx.fast.quantized_sdpa_decode.
    assert "_q4_sdpa_decode_ok" in base
    assert "MLX_OMARCHY_Q4_SDPA_DECODE" in base


def test_batched_decode_mask_behavior(venv, tmp_path):
    """CPU check: the patched trees' BatchKVCache masking, without transformers.

    cache.py only needs models/base.py (mlx + stdlib), so a two-file synthetic
    package stands in for mlx_lm and the real patched cache.py runs as-is.
    """
    site, version = venv
    pytest.importorskip("mlx.core")
    pkg = tmp_path / "series_mlxlm_pkg"
    (pkg / "models").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "models" / "__init__.py").write_text("")
    for f in ("base.py", "cache.py"):
        shutil.copy(site / "lib" / "python3.11" / "site-packages" / "mlx_lm"
                    / "models" / f, pkg / "models" / f)
    code = f"""
import sys
import mlx.core as mx
from series_mlxlm_pkg.models.cache import BatchKVCache
c = BatchKVCache([0, 0])
c.update_and_fetch(mx.zeros((2, 2, 1, 8)), mx.zeros((2, 2, 1, 8)))
decode = c.make_mask(1)
prefill = c.make_mask(2)
if "{version}" == "0.32.0":
    assert decode is None, "0.32 unpadded decode must drop the all-valid mask"
    assert prefill is not None, "prefill keeps the mask"
else:
    assert decode is not None, "0.31.3 keeps the upstream array decode mask"
    assert prefill is not None
    m = BatchKVCache([0, 1])
    keys = mx.zeros((2, 2, 2, 8))
    m.update_and_fetch(keys, keys)
    m.filter([1, 0])
    assert m.offset.tolist() == [1, 2]
    m.update_and_fetch(keys, keys)
    assert m.offset.tolist() == [3, 4]
    assert m._host_offset == [3, 4], "prompt split must keep the host mirror"
    m.offset = mx.array([8, 9])
    m.update_and_fetch(keys, keys)
    assert m.offset.tolist() == [10, 11]
    assert m._host_offset is None, "outside assignment must not reuse the stale mirror"
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path) + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"behavior check failed on {version}:\n{r.stderr[-400:]}"


@pytest.mark.parametrize("venv", ["0.31.3"], indirect=True)
def test_legacy_cache_constructs_with_only_the_offset_patch(venv, tmp_path):
    """Do not let the preceding SSM patch supply imports to this patch."""
    pytest.importorskip("mlx.core")
    site, _ = venv
    (wheel,) = (site / "dl").glob("mlx_lm-*.whl")
    with zipfile.ZipFile(wheel) as archive:
        for name in ("cache.py", "base.py"):
            archive.extract(f"mlx_lm/models/{name}", tmp_path)
    for package in (tmp_path / "mlx_lm", tmp_path / "mlx_lm/models"):
        (package / "__init__.py").write_text("")
    subprocess.run(
        ["patch", "-p1", "-i", str(REPO / "patches/mlx-lm-kv-host-offset.patch")],
        cwd=tmp_path, check=True, capture_output=True, text=True, timeout=30,
    )
    code = """
import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache
mx.set_default_device(mx.cpu)
cache = BatchKVCache([0, 1])
keys = mx.zeros((2, 2, 2, 8))
cache.update_and_fetch(keys, keys)
cache.filter([1, 0])
assert cache.offset.tolist() == [1, 2]
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(tmp_path)), check=False,
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("venv", ["0.31.3"], indirect=True)
def test_host_offset_mirror_tracks_device_through_transitions(venv, tmp_path):
    """Check the shipped mlx-lm 0.31.3 offset patch pair (land, then the successor that removes the switch) on CPU."""
    pytest.importorskip("mlx.core")
    site, _ = venv
    (wheel,) = (site / "dl").glob("mlx_lm-*.whl")
    with zipfile.ZipFile(wheel) as archive:
        for name in ("cache.py", "base.py"):
            archive.extract(f"mlx_lm/models/{name}", tmp_path)
    for package in (tmp_path / "mlx_lm", tmp_path / "mlx_lm/models"):
        (package / "__init__.py").write_text("")
    for name in ("mlx-lm-kv-host-offset.patch", "mlx-lm-kv-host-offset-default.patch"):
        subprocess.run(
            ["patch", "-p1", "-i", str(REPO / "patches" / name)],
            cwd=tmp_path, check=True, capture_output=True, text=True, timeout=30,
        )
    code = """
import importlib.metadata
import os
import sys
import mlx.core as mx
from mlx_lm.models import cache
from mlx_lm.models.cache import BatchKVCache, KVCache
mx.set_default_device(mx.cpu)
check_cpu_prov = os.environ.get("MLX_TEST_UPSTREAM_CPU") == "1"
if not check_cpu_prov and sys.platform == "linux":
    try:
        importlib.metadata.distribution("mlx-cpu")
        check_cpu_prov = True
    except importlib.metadata.PackageNotFoundError:
        pass
if check_cpu_prov:
    from mlx_provenance import native_provenance, provenance_line

    prov = native_provenance(upstream_cpu=True)
    print(provenance_line(prov))
    for binary in prov["files"]:
        print(f"{binary['path']} sha256={binary['sha256']} RECORD={binary['record_sha256']}")
    assert prov["verified"] == "match", prov["mismatch"] or prov["note"]
print(f"mlx={mx.__version__} binding={mx.__file__} device={mx.default_device()} "
      f"mlx-lm={os.environ['TEST_MLX_LM_VERSION']} cache={cache.__file__}")
keys3 = mx.zeros((3, 2, 2, 8))
keys2 = mx.zeros((2, 2, 2, 8))

def mirror(c, want):
    got = c.offset.tolist()
    assert got == want, f"device {got} != {want}"
    if c.keys is not None:
        assert c.keys.shape[0] == len(want), f"batch {c.keys.shape[0]} != {len(want)}"
    assert c._host_offset == want, f"host {c._host_offset} != {want}"

# mixed left-padding (3-row cache receives 3-row keys)
c = BatchKVCache([0, 1, 3])
mirror(c, [0, -1, -3])
# extend through two updates
c.update_and_fetch(keys3, keys3)
mirror(c, [2, 1, -1])
c.update_and_fetch(keys3, keys3)
mirror(c, [4, 3, 1])
# filter with a list rewrites the mirror in the new row order
c.filter([2, 0])
mirror(c, [1, 4])
c.update_and_fetch(keys2, keys2)
mirror(c, [3, 6])
# trim while the mirror is live must update both device and host offsets
assert c.trim(2) == 2
mirror(c, [1, 4])
c.update_and_fetch(keys2, keys2)
mirror(c, [3, 6])
# filter with a device index array must drop the mirror, not stale it
c.filter(mx.array([1, 0]))
assert c.offset.tolist() == [6, 3], c.offset.tolist()
assert c._host_offset is None, "device-index filter must drop the mirror"
# once dropped, trim and update keep tracking device-only
assert c.trim(2) == 2
assert c.offset.tolist() == [4, 1], c.offset.tolist()
assert c._host_offset is None, "trim must not resurrect a dropped mirror"
c.update_and_fetch(keys2, keys2)
assert c.offset.tolist() == [6, 3], c.offset.tolist()
assert c._host_offset is None
# retirement clamps at the consumed length, still device-only
assert c.trim(100) == 6
assert c.offset.tolist() == [0, -3], c.offset.tolist()
assert c._host_offset is None

# external assignment invalidates; later updates must not resurrect it
e = BatchKVCache([1, 0])
e.update_and_fetch(keys2, keys2)
mirror(e, [1, 2])
e.offset = mx.array([8, 9])
assert e.offset.tolist() == [8, 9]
assert e._host_offset is None, "outside assignment must drop the mirror"
e.update_and_fetch(keys2, keys2)
assert e.offset.tolist() == [10, 11]
assert e._host_offset is None
assert e.trim(100) == 4
assert e.offset.tolist() == [6, 7]
assert e._host_offset is None

# Merge takes ordinary KVCache inputs with scalar offsets.
longer, shorter = KVCache(), KVCache()
row = keys2[:1]
longer.update_and_fetch(row, row)
shorter.update_and_fetch(row[:, :, :1], row[:, :, :1])
merged = BatchKVCache.merge([longer, shorter])
mirror(merged, [2, 1])

# State assignment invalidates the destination's old mirror.
r = BatchKVCache([1, 0])
r.update_and_fetch(keys2, keys2)
r.state = merged.state
assert r.offset.tolist() == [2, 1]
assert r._host_offset is None
r.update_and_fetch(keys2, keys2)
assert r.offset.tolist() == [4, 3]
assert r._host_offset is None
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path,
        env=dict(os.environ, TEST_MLX_LM_VERSION=venv[1], PYTHONPATH=os.pathsep.join(
            [str(tmp_path), str(REPO / "scripts"), os.environ.get("PYTHONPATH", "")])),
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout, end="")


@pytest.mark.parametrize("defer", ["default", "0"])
def test_stream_generate_rates_survive_deferred_yield(tmp_path, monkeypatch, defer):
    """stream_generate reports the real decode rate whether or not token yield is deferred.

    The fake model spends 20 ms of host time per decode step, so the true rate is about
    50 tok/s. With the default MLX_OMARCHY_DEFER_TOKENS=8 and no read-back stamps, a
    16-token run reported about 110 tok/s on the upstream CPU wheel."""
    mlx_lm_dir = _patched_mlx_lm(tmp_path, "0.31.3")
    code = """
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).parent))
if os.environ["DEFER_UNDER_TEST"] == "default":
    os.environ.pop("MLX_OMARCHY_DEFER_TOKENS", None)
else:
    os.environ["MLX_OMARCHY_DEFER_TOKENS"] = os.environ["DEFER_UNDER_TEST"]
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import stream_generate
from mlx_provenance import native_provenance, provenance_line

prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), flush=True)
assert prov["verified"] == "match", prov
mx.set_default_device(mx.cpu)
STEP_S = 0.02


class Fake(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = []

    def __call__(self, inputs, cache=None, input_embeddings=None, **kwargs):
        if inputs.shape[1] == 1:
            time.sleep(STEP_S)
        return mx.zeros((inputs.shape[0], inputs.shape[1], 16)) + mx.arange(16)


class Tok:
    eos_token_id = 0
    bos_token = None
    chat_template = None
    clean_up_tokenization_spaces = False

    def decode(self, ids, **kwargs):
        return "a" * len(ids)

    def encode(self, text, add_special_tokens=True):
        return [1] * len(text)

    def get_vocab(self):
        return {"a": 1}


last = None
for last in stream_generate(Fake(), Tok(), [1] * 8, max_tokens=16):
    pass
rate = last.generation_tps
assert last.generation_tokens == 16, last.generation_tokens
assert 0.7 / STEP_S <= rate <= 1.3 / STEP_S, f"{rate} tok/s; {provenance_line(prov)}"
"""
    monkeypatch.setenv("DEFER_UNDER_TEST", defer)
    _run_patched(code, mlx_lm_dir)


@pytest.mark.parametrize("version", VERSIONS)
def test_gated_delta_nonmetal_fallback_is_ops(tmp_path, version):
    """#2613 audit: a wheel without mx.fast.gated_delta_update on a non-Metal
    part must reach the composed gated_delta_ops, never the Metal kernel
    (which is None off Metal). The 0.31.3 fast-route patch had dropped that
    upstream guard; the twin-sync audit restored it as
    mlx-lm-gated-delta-ops-fallback.patch. Both series now share the
    fallback contract.
    """
    mlx_lm_dir = _patched_mlx_lm(tmp_path, version)
    module = mlx_lm_dir / "models" / "gated_delta.py"
    code = """
import importlib.util
import sys
import types

import mlx.core as mx

spec = importlib.util.spec_from_file_location("gated_delta", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

calls = []
def ops(*args):
    calls.append("ops")
    return None, None
def kernel(*args, **kwargs):
    calls.append("kernel")
    return None, None
mod.gated_delta_ops = ops
mod.gated_delta_kernel = kernel

# A GPU-default, non-Metal host without the fused op: the dispatch must
# fall to the composed ops path, not the (None) Metal kernel.
mx.default_device = lambda: mx.gpu
mx.metal.is_available = lambda: False
mx.fast = types.SimpleNamespace()

q = mx.zeros((1, 2, 1, 64))
k = mx.zeros((1, 2, 1, 64))
v = mx.zeros((1, 2, 1, 64))
a = mx.zeros((1, 2, 1))
b = mx.zeros((1, 2, 1))
A_log = mx.zeros((1,))
dt_bias = mx.zeros((1,))
mod.gated_delta_update(q, k, v, a, b, A_log, dt_bias)
assert calls == ["ops"], f"fallback dispatched {calls}, want ['ops']"
print("gated_delta fallback: composed ops on non-Metal without the fused op")
"""
    _run_patched(code, module)


def test_qwen4_split_prefix_matches_contiguous_attention(tmp_path):
    pytest.importorskip("transformers")
    site = _patched_mlx_lm(tmp_path, "0.32.0")
    _run_patched(
        """
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(sys.argv[1]).parent))
import mlx.core as mx
mx.set_default_device(mx.cpu)
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import CacheList, KVCache
from mlx_lm.models.qwen4_exp.layers import Attention

mx.random.seed(19)
layer = Attention(SimpleNamespace(
    hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    partial_rotary_factor=0.5, rope_theta=10000, rms_norm_eps=1e-6,
    indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=8,
    indexer_compress_ratio=4, sparse_attention=True, sparse_prefill_fused=False,
    sparse_prefill_min_context=32768,
))
layer.eval()

def run(x, cache):
    return layer(x, mask=create_attention_mask(x, cache=cache[0]), cache=cache)

for sparse_min in (1, 32768):
    layer.sparse_prefill_min_context = sparse_min
    for history in (12, 13, 15):
        dense = CacheList(KVCache(), KVCache())
        mx.eval(run(mx.random.normal((1, history, 32)), dense))
        restored = CacheList.from_state(dense.state)

        # Prefill before, on and across a block boundary. Continue decoding,
        # then overwrite the tail and finally rewind into the frozen prefix.
        for target, lengths in ((history, (2, 1, 1, 1)), (history + 1, (3,)), (history - 1, (2, 1))):
            for cache in (dense, restored):
                cache.trim(cache[0].offset - target)
            assert all(c.prefix_offset == min(history, target) for c in restored.caches)
            prefixes = [(c.prefix_keys, c.prefix_values) for c in restored.caches]
            for length in lengths:
                x = mx.random.normal((1, length, 32))
                wanted, actual = run(x, dense), run(x, restored)
                assert mx.allclose(actual, wanted, rtol=1e-5, atol=1e-6).item()
                n = dense[1].offset
                summaries = restored[1].keys_and_values()[1]
                assert mx.array_equal(summaries[:, :, 3::4], dense[1].values[:, :, 3:n:4]).item()
                for cache, (keys, values) in zip(restored.caches, prefixes):
                    assert cache.prefix_keys is keys and cache.prefix_values is values
""", site)

def test_stock_vulkan_32k_admits_four_and_caps_prefill(tmp_path):
    """Real HTTP/worker queues, deterministic stream stand-in (no Vulkan claim)."""
    site = _patched_mlx_lm(tmp_path, "0.32.0")
    _run_patched(r'''
import concurrent.futures
import functools
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace as NS
from unittest.mock import patch

import mlx.core as mx
from mlx_provenance import native_provenance, provenance_line
prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), flush=True)
assert prov["verified"] == "match", prov
mx.set_default_device(mx.cpu)
sys.path.insert(0, str(__import__('pathlib').Path(sys.argv[1]).parent))
from mlx_lm import server

N = 32768

class Tokenizer:
    has_thinking = has_tool_calling = False
    tool_parser = None
    structural_markers = ()
    eos_token_ids = {0}

    def encode(self, text, **kwargs):
        return [1] if text == "\n" else [int(text)] * N

class Provider:
    is_batchable = True
    model_key = ('test', None, None)
    model = object()
    tokenizer = Tokenizer()
    draft_model = None

    def __init__(self, args):
        self.cli_args = args

    def load_default(self): pass
    def load(self, *args): return self.model, self.tokenizer
    def reset(self): pass

class NoRetention:
    def fetch_nearest_cache(self, *args): raise AssertionError('retained KV lookup')
    def insert_cache(self, *args): raise AssertionError('retained KV insert')


def run(bits):
    options = NS(omarchy_kv_pressure="auto", kv_bits=bits, quantized_kv_start=None,
                 prefill_step_size=None if bits is None else 64, kv_group_size=64, max_tokens=1,
                 num_draft_tokens=0, temp=0.0, top_p=1.0, top_k=0,
                 min_p=0.0, allowed_origins=[])
    with patch.object(mx, 'default_device', return_value=mx.gpu):
        server._configure_omarchy_kv_pressure(options)
    assert options.omarchy_kv_pressure and options.kv_bits == (bits or 8)
    assert options.quantized_kv_start == 0
    started, release = threading.Event(), threading.Event()
    visits = []

    def fake_stream(**kw):
        row = kw['prompt'][0]
        assert len(kw['prompt']) == N
        assert kw['prefill_step_size'] == (256 if bits is None else 64), kw['prefill_step_size']
        assert kw['kv_bits'] == (bits or 8) and kw['quantized_kv_start'] == 0
        if not visits:
            started.set()
            assert release.wait(15)
        visits.append(row)
        if row == 99:
            raise RuntimeError('injected generation failure')
        yield NS(text='ok', token=42, finish_reason='length', logprobs=None)

    with patch.object(server, 'make_prompt_cache', return_value=[]), \
            patch.object(server, 'stream_generate', fake_stream):
        rg = server.ResponseGenerator(Provider(options), NoRetention())
        handler = functools.partial(server.APIHandler, rg, system_fingerprint='cpu')
        with server.ThreadingHTTPServer(('127.0.0.1', 0), handler) as httpd:
            thread = threading.Thread(target=httpd.serve_forever)
            thread.start()

            def request(row):
                url = f'http://127.0.0.1:{httpd.server_port}/v1/completions'
                req = urllib.request.Request(url, json.dumps({'prompt': str(row)}).encode(),
                                             {'Content-Type': 'application/json'})
                try:
                    with urllib.request.urlopen(req, timeout=20) as res:
                        return res.status, json.load(res), res.headers.get('Retry-After')
                except urllib.error.HTTPError as err:
                    with err:
                        return err.code, json.load(err), err.headers.get('Retry-After')

            try:
                with concurrent.futures.ThreadPoolExecutor(4) as pool:
                    jobs = [pool.submit(request, row) for row in range(1, 5)]
                    try:
                        assert started.wait(10)
                        deadline = time.monotonic() + 5
                        while rg.requests.qsize() < 3 and time.monotonic() < deadline:
                            time.sleep(.01)
                        assert rg.requests.qsize() == 3 and not visits
                        assert request(5) == (503, {'error': 'server_busy'}, '1')
                    finally:
                        release.set()
                    for job in jobs:
                        status, body, _ = job.result(timeout=20)
                        assert status == 200 and body['usage']['prompt_tokens'] == N, body
                        assert body['choices'][0]['finish_reason'] == 'length', body
                assert sorted(visits) == [1, 2, 3, 4]
                assert request(99)[:2] == (500, {'error': 'generation_failed'})
                assert request(6)[0] == 200
            finally:
                httpd.shutdown()
                thread.join()
                rg.stop_and_join()

with patch.object(mx, 'device_info', return_value={'device_name': 'Apple G17C'}), \
        patch.object(server, '_omarchy_prefill_headroom_bytes', return_value=4 << 30), \
        patch.object(server, '_omarchy_prefill_retained_layers', return_value=0):
    run(None)
    run(4)
    off = NS(omarchy_kv_pressure='off', kv_bits=None, quantized_kv_start=None)
    server._configure_omarchy_kv_pressure(off)
    assert not off.omarchy_kv_pressure and off.kv_bits is None
    assert off.quantized_kv_start == server.DEFAULT_QUANTIZED_KV_START
''', site)
