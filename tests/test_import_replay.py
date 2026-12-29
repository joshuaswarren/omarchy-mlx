# SPDX-License-Identifier: MIT
# Copyright 2026 Joshua Warren
"""Regression tests for the omarchy import-replay dispatch cache.

The cache records the Vulkan submission stream of a repeated imported
(.mlxfn) call and re-submits it with leaf buffers rebound. Every test
below pins one capture/replay correctness contract from the PR #2042
review:

1. Wave-scheduled record sites must note nodes for capture, so replayed
   batches contain copy/fill/update work (concat exercises Copy nodes).
2. The signature mixes strides and the contiguous flag, so a same-shape
   input with a different layout never collides with a captured recipe.
3. The capture call's returned arrays are private copies: later replays
   must not mutate arrays the caller still holds.
4. An output that view-aliases an input buffer is rejected (its view
   metadata cannot survive buffer-level rebinding).
5. Two inputs sharing one buffer are rejected (a VkBuffer-keyed leaf map
   would rebind both slots to a single argument).

Each contract is asserted from the public surface: results stay bitwise
equal to eager evaluation. Rejection paths are covered by outputs that
would corrupt if a bad recipe ever replayed.
"""
import numpy as np

try:
    import mlx.core as mx
except ImportError:  # pragma: no cover - mlx-less hosts skip at import
    mx = None
    import pytest

    pytestmark = pytest.mark.skip(reason="mlx.core unavailable")


def _to_np(arrays):
    return [np.asarray(a) for a in arrays]


def _roundtrip(tmp_path, fn, *args):
    path = str(tmp_path / "step.mlxfn")
    mx.export_function(path, fn, *args)
    return mx.import_function(path)


def test_replay_matches_eager_and_capture_outputs_are_private(tmp_path):
    """Repeated calls replay bitwise, and replayed writes cannot reach
    the arrays an earlier call returned (review bugs 1 and 3)."""
    w = mx.array(np.arange(32, dtype=np.float32).reshape(8, 4) / 100.0)

    def fn(x, y):
        z = x @ w + y
        return mx.concatenate([z, z], axis=0), z * y

    x1 = mx.array(np.ones((4, 8), dtype=np.float32))
    y1 = mx.array(np.full((4, 4), 0.5, dtype=np.float32))
    f = _roundtrip(tmp_path, fn, x1, y1)

    outs1 = f([x1, y1])
    outs2 = f([x1, y1])  # second sighting: this call is captured
    mx.eval(outs1, outs2)
    snap2 = _to_np(outs2)

    x2 = mx.array(np.full((4, 8), 3.0, dtype=np.float32))
    y2 = mx.array(np.full((4, 4), -1.0, dtype=np.float32))
    outs3 = f([x2, y2])  # replayed recipe, different leaf buffers
    outs4 = f([x2, y2])
    consumer = mx.new_stream(mx.default_device())
    cross_stream = mx.add(outs3[0], 1, stream=consumer)
    mx.eval(cross_stream, outs4)

    # Bitwise replay parity against eager evaluation of the same math.
    exp1 = fn(x1, y1)
    exp3 = fn(x2, y2)
    mx.eval(exp1, exp3)
    for got, want in zip(_to_np(outs1), _to_np(exp1)):
        np.testing.assert_array_equal(got, want)
    for got, want in zip(_to_np(outs4), _to_np(exp3)):
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(np.asarray(cross_stream), np.asarray(exp3[0]) + 1)

    # The capture call's returned arrays must not track later replays:
    # the held write targets are private to the cache.
    for got, want in zip(_to_np(outs2), snap2):
        np.testing.assert_array_equal(got, want)


def test_same_shape_different_strides_never_replays(tmp_path):
    """A transposed input with the same shape must get its own signature
    (review bug 2)."""
    w = mx.array(np.full((8, 4), 2.0, dtype=np.float32))

    def fn(x):
        return x @ w

    base = np.arange(32, dtype=np.float32).reshape(8, 4)
    x_contig = mx.array(np.ascontiguousarray(base.T.copy()))
    f = _roundtrip(tmp_path, fn, x_contig)

    for _ in range(3):
        out = f([x_contig])
        mx.eval(out)
    x_strided = mx.array(base).T  # same (4, 8) shape, non-contiguous
    out = f([x_strided])
    mx.eval(out)
    np.testing.assert_array_equal(np.asarray(out[0]), np.asarray(fn(x_strided)))


def test_view_aliased_output_rejected_but_correct(tmp_path):
    """An output that is a view of an input's buffer cannot be rebound
    at replay; capture must refuse and the call stays correct
    (review bug 4)."""

    def fn(x, y):
        return x[1:3], y * 2

    x = mx.array(np.arange(8, dtype=np.float32))
    y = mx.array(np.full((2,), 1.5, dtype=np.float32))
    f = _roundtrip(tmp_path, fn, x, y)
    for _ in range(4):
        outs = f([x, y])
        mx.eval(outs)
    exp = fn(x, y)
    mx.eval(exp)
    for got, want in zip(_to_np(outs), _to_np(exp)):
        np.testing.assert_array_equal(got, want)


def test_storage_offset_changes_signature(tmp_path):
    """Copy/Fill leaf rebinds swap only the VkBuffer — the captured byte
    offsets stay authoritative. Two same-buffer inputs at different
    storage offsets must therefore get different recipes (w82 finding)."""

    def fn(x):
        return mx.concatenate([x, x], axis=0)

    base_np = np.arange(64, dtype=np.float32)
    base = mx.array(base_np)
    f = _roundtrip(tmp_path, fn, base[:16])
    for _ in range(3):
        out = f([base[:16]])
        mx.eval(out)
    out = f([base[16:32]])
    mx.eval(out)
    np.testing.assert_array_equal(
        np.asarray(out[0]), np.tile(base_np[16:32], 2))


def test_aliased_inputs_rejected_but_correct(tmp_path):
    """f(a, a) shares one buffer across two input slots; a leaf map
    keyed by buffer cannot express it, so capture must refuse
    (review bug 5)."""

    def fn(x, y):
        return x + y, x * y

    a = mx.array(np.arange(6, dtype=np.float32))
    f = _roundtrip(tmp_path, fn, a, a)
    for _ in range(4):
        outs = f([a, a])
        mx.eval(outs)
    exp = fn(a, a)
    mx.eval(exp)
    for got, want in zip(_to_np(outs), _to_np(exp)):
        np.testing.assert_array_equal(got, want)


def test_two_independent_imports_never_share_recipe(tmp_path):
    """Cache entries retain their FunctionTable, so a freed Function
    address can never be recycled into a stale recipe hit for a
    different graph (w7H ABA finding)."""
    w = mx.array(np.arange(32, dtype=np.float32).reshape(8, 4) / 100.0)
    x = mx.array(np.arange(8, dtype=np.float32) / 10.0)

    def fn_a(x):
        return mx.matmul(x, w) + 1.0

    def fn_b(x):
        return mx.matmul(x, w) * 3.0

    pa = str(tmp_path / "a.mlxfn")
    pb = str(tmp_path / "b.mlxfn")
    mx.export_function(pa, fn_a, x)
    mx.export_function(pb, fn_b, x)
    fa = mx.import_function(pa)
    want_a = fn_a(x)
    for _ in range(3):  # sight, capture, replay
        ra = fa([x])
        mx.eval(ra)
    np.testing.assert_allclose(np.asarray(ra[0]), np.asarray(want_a))
    del fa  # release graph A; a later import may reuse its address

    fb = mx.import_function(pb)
    want_b = fn_b(x)
    for _ in range(3):
        rb = fb([x])
        mx.eval(rb)
    np.testing.assert_allclose(np.asarray(rb[0]), np.asarray(want_b))

    # Graph A re-imported still replays its own recipe correctly.
    fa2 = mx.import_function(pa)
    for _ in range(3):
        ra = fa2([x])
        mx.eval(ra)
    np.testing.assert_allclose(np.asarray(ra[0]), np.asarray(want_a))


def test_one_call_imports_do_not_leak_tables(tmp_path):
    """Entries hold the graph weakly — a released one-call import frees
    its FunctionTable instead of pinning it in the cache (wB4 leak
    finding)."""
    import gc
    import resource

    def rss():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    def fn(x, w):
        return mx.matmul(x, w)

    w = mx.array(np.ones((256, 256), dtype=np.float32))
    x = mx.array(np.ones((4, 256), dtype=np.float32))
    path = str(tmp_path / "g.mlxfn")
    mx.export_function(path, fn, x, w)
    for _ in range(3):  # warm the allocator
        f = mx.import_function(path)
        mx.eval(*f([x, w]))
        del f
        gc.collect()
    base = rss()
    for _ in range(64):  # one-call imports at distinct tables
        f = mx.import_function(path)
        mx.eval(*f([x, w]))
        del f
        gc.collect()
    assert (rss() - base) < 8 * 1024, "one-call imports leaked tables"


def test_expired_keys_do_not_starve_hot_graph(tmp_path):
    """64 dead one-call keys must not fill the sightings table and
    starve a live hot key — expired weak refs are pruned before the
    capacity check, and expired captured entries are reclaimed with
    their held buffers (wB4 starvation finding)."""
    import os
    import subprocess
    import sys

    probe = tmp_path / "probe.py"
    probe.write_text(
        "import gc\n"
        "import sys\n"
        "import mlx.core as mx\n"
        "import numpy as np\n"
        "w = mx.array(np.ones((64, 64), dtype=np.float32))\n"
        "x = mx.array(np.ones((4, 64), dtype=np.float32))\n"
        "def fn(a, b):\n"
        "    return mx.matmul(a, b)\n"
        "p = sys.argv[1]\n"
        "mx.export_function(p, fn, x, w)\n"
        "imports = [mx.import_function(p) for _ in range(64)]\n"
        "for f in imports:\n"
        "    mx.eval(*f([x, w]))\n"
        "del imports, f\n"
        "gc.collect()\n"
        "hot = mx.import_function(p)\n"
        "for _ in range(3):\n"
        "    mx.eval(*hot([x, w]))\n"
    )
    path = str(tmp_path / "g.mlxfn")
    r = subprocess.run(
        [sys.executable, str(probe), path],
        env={**os.environ, "MLX_OMARCHY_REPLAY_DEBUG": "1"},
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "ok=1" in r.stderr, "dead keys starved the hot graph's capture"


def test_tracked_key_captures_at_capacity(tmp_path):
    """The 64-slot cap limits NEW sightings only — a key already
    tracked must keep counting and capture even when every other slot
    holds a live key (wB4)."""
    import os
    import subprocess
    import sys

    probe = tmp_path / "probe.py"
    probe.write_text(
        "import sys\n"
        "import mlx.core as mx\n"
        "import numpy as np\n"
        "w = mx.array(np.ones((64, 64), dtype=np.float32))\n"
        "x = mx.array(np.ones((4, 64), dtype=np.float32))\n"
        "def fn(a, b):\n"
        "    return mx.matmul(a, b)\n"
        "p = sys.argv[1]\n"
        "mx.export_function(p, fn, x, w)\n"
        "hot = mx.import_function(p)\n"
        "mx.eval(*hot([x, w]))\n"  # sighting 1 while slots are free
        "imports = [mx.import_function(p) for _ in range(63)]\n"
        "for f in imports:\n"
        "    mx.eval(*f([x, w]))\n"  # 63 more live sightings -> 64/64
        "for _ in range(3):\n"
        "    mx.eval(*hot([x, w]))\n"  # must still reach capture
    )
    path = str(tmp_path / "g.mlxfn")
    r = subprocess.run(
        [sys.executable, str(probe), path],
        env={**os.environ, "MLX_OMARCHY_REPLAY_DEBUG": "1"},
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "ok=1" in r.stderr, "live capacity starved a tracked key's capture"


def test_unready_index_input_falls_back_to_eager(tmp_path):
    """Replay host-reads slice_update index words under the same
    readiness gate as eager DynamicSliceUpdate — an index input whose
    words are not host-readable (e.g. a lazy GPU-produced array) must
    miss the recipe and run eager, never read stale words (w7H)."""

    def fn(src, upd, idx):
        return mx.slice_update(src, upd, idx, axes=[0])

    src_np = np.arange(64, dtype=np.float32).reshape(8, 8)
    upd = mx.array(np.ones((2, 8), dtype=np.float32))
    src = mx.array(src_np)
    f = _roundtrip(tmp_path, fn, src, upd, mx.array([0], dtype=mx.int32))
    for k in (0, 0, 4):  # sight, capture at offset 0, replay nonzero
        out = f([src, upd, mx.array([k], dtype=mx.int32)])
        mx.eval(out)
    want = src_np.copy()
    want[4:6] = 1.0
    np.testing.assert_array_equal(np.asarray(out[0]), want)
    # Lazy index: same signature key, words not host-readable.
    lazy_idx = mx.array([6], dtype=mx.int32) + mx.zeros([1], dtype=mx.int32)
    out = f([src, upd, lazy_idx])
    mx.eval(out)
    want = src_np.copy()
    want[6:8] = 1.0
    np.testing.assert_array_equal(np.asarray(out[0]), want)


def test_pending_index_falls_back_to_eager(tmp_path):
    """A materialized index whose producer write is still in flight
    must miss the recipe and run eager — the replay host-read would
    race the undrained write (wB4)."""
    import os
    import subprocess
    import sys

    probe = tmp_path / "probe.py"
    probe.write_text(
        "import sys\n"
        "import mlx.core as mx\n"
        "import numpy as np\n"
        "def fn(src, upd, idx):\n"
        "    return mx.slice_update(src, upd, idx, axes=[0])\n"
        "src_np = np.arange(64, dtype=np.float32).reshape(8, 8)\n"
        "src = mx.array(src_np)\n"
        "upd = mx.ones([2, 8], dtype=mx.float32)\n"
        "mx.export_function(sys.argv[1], fn, src, upd,"
        " mx.array([0], dtype=mx.int32))\n"
        "f = mx.import_function(sys.argv[1])\n"
        "for k in (0, 0, 4):\n"
        "    mx.eval(f([src, upd, mx.array([k], dtype=mx.int32)]))\n"
        # allocated (async_eval submitted it) but the producer write is
        # still in flight: a 4096x4096 matmul cannot drain in the
        # microseconds before the imported call.
        "h1 = mx.random.normal([4096, 4096])\n"
        "h2 = mx.random.normal([4096, 4096])\n"
        "idx = mx.array([6], dtype=mx.int32) + "
        "((h1 @ h2).sum() * 0).astype(mx.int32).reshape(1)\n"
        "mx.async_eval(idx)\n"
        "out = f([src, upd, idx])\n"
        "mx.eval(out)\n"
        "want = src_np.copy()\n"
        "want[6:8] = 1.0\n"
        "np.testing.assert_array_equal(np.asarray(out[0]), want)\n"
        "print('pending-ok')\n"
    )
    r = subprocess.run(
        [sys.executable, str(probe), str(tmp_path / "g.mlxfn")],
        env={**os.environ, "MLX_OMARCHY_REPLAY_DEBUG": "1"},
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "pending-ok" in r.stdout
    assert "aborted" in r.stderr, (
        "undrained index should abort replay before the host read")


def test_shifted_index_view_rejects_capture(tmp_path):
    """An index that is a shifted view of an input buffer must reject
    capture: the patch would read word 0 of the arg, not of the view,
    so a replay would patch offsets from the wrong words (wB4)."""
    import os
    import subprocess
    import sys

    probe = tmp_path / "probe.py"
    probe.write_text(
        "import sys\n"
        "import mlx.core as mx\n"
        "import numpy as np\n"
        "def fn(src, upd, idxbuf):\n"
        "    return mx.slice_update(src, upd, idxbuf[1:2], axes=[0])\n"
        "src_np = np.arange(64, dtype=np.float32).reshape(8, 8)\n"
        "src = mx.array(src_np)\n"
        "upd = mx.ones([2, 8], dtype=mx.float32)\n"
        "mx.export_function(sys.argv[1], fn, src, upd,"
        " mx.array([0, 0], dtype=mx.int32))\n"
        "f = mx.import_function(sys.argv[1])\n"
        "for k in (0, 0, 4):\n"
        "    out = f([src, upd, mx.array([0, k], dtype=mx.int32)])\n"
        "    mx.eval(out)\n"
        "want = src_np.copy()\n"
        "want[4:6] = 1.0\n"
        "np.testing.assert_array_equal(np.asarray(out[0]), want)\n"
        "print('shifted-ok')\n"
    )
    r = subprocess.run(
        [sys.executable, str(probe), str(tmp_path / "g.mlxfn")],
        env={**os.environ, "MLX_OMARCHY_REPLAY_DEBUG": "1"},
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "shifted-ok" in r.stdout
    assert "ok=0" in r.stderr and "ok=1" not in r.stderr, (
        "shifted index view must abort the capture")


def test_input_scalar_fill_rejects_capture(tmp_path):
    """A fill scalar read from a caller input is baked into the
    captured Fill node — replay would reuse the capture step's value.
    Capture must refuse and stay eager-correct (w7H)."""
    import os
    import subprocess
    import sys

    probe = tmp_path / "probe.py"
    probe.write_text(
        "import sys\n"
        "import mlx.core as mx\n"
        "import numpy as np\n"
        "def fn(s):\n"
        "    return mx.full([4], s)\n"
        "mx.export_function(sys.argv[1], fn, mx.array(0, dtype=mx.int32))\n"
        "f = mx.import_function(sys.argv[1])\n"
        "for v in (0, 0, 0):\n"
        "    mx.eval(f([mx.array(v, dtype=mx.int32)]))\n"
        "out = f([mx.array(7, dtype=mx.int32)])\n"
        "mx.eval(out)\n"
        "np.testing.assert_array_equal(np.asarray(out[0]), [7, 7, 7, 7])\n"
        "print('scalar-ok')\n"
    )
    r = subprocess.run(
        [sys.executable, str(probe), str(tmp_path / "g.mlxfn")],
        env={**os.environ, "MLX_OMARCHY_REPLAY_DEBUG": "1"},
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "scalar-ok" in r.stdout
    assert "ok=0" in r.stderr and "ok=1" not in r.stderr, (
        "input-derived scalar fill must abort the capture")


def test_scalar_view_of_input_rejects_capture(tmp_path):
    """A fill scalar read from a slice view of a caller input shares
    the input's buffer but not its byte window: the frozen host read is
    still the capture step's bytes. Capture must refuse (w7H)."""
    import os
    import subprocess
    import sys

    probe = tmp_path / "probe.py"
    probe.write_text(
        "import sys\n"
        "import mlx.core as mx\n"
        "import numpy as np\n"
        "def fn(a):\n"
        "    return mx.full([4], a[0:1])\n"
        "mx.export_function(sys.argv[1], fn,"
        " mx.array([0, 0], dtype=mx.int32))\n"
        "f = mx.import_function(sys.argv[1])\n"
        "for v in (1, 1, 1):\n"
        "    mx.eval(f([mx.array([v, 5], dtype=mx.int32)]))\n"
        "out = f([mx.array([7, 5], dtype=mx.int32)])\n"
        "mx.eval(out)\n"
        "np.testing.assert_array_equal(np.asarray(out[0]), [7, 7, 7, 7])\n"
        "print('scalar-view-ok')\n"
    )
    r = subprocess.run(
        [sys.executable, str(probe), str(tmp_path / "g.mlxfn")],
        env={**os.environ, "MLX_OMARCHY_REPLAY_DEBUG": "1"},
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "scalar-view-ok" in r.stdout
    assert "ok=0" in r.stderr and "ok=1" not in r.stderr, (
        "scalar view of an input must abort the capture")


def test_computed_update_index_rejects_capture(tmp_path):
    """A slice_update index produced on the device folds its capture-step
    words into the recorded Copy offset. Replay would reuse that offset,
    so capture must refuse and stay eager-correct (w7H)."""
    import os
    import subprocess
    import sys

    probe = tmp_path / "probe.py"
    probe.write_text(
        "import sys\n"
        "import mlx.core as mx\n"
        "import numpy as np\n"
        "def fn(src, upd, idx):\n"
        "    return mx.slice_update(src, upd, idx * 1, axes=[0])\n"
        "src_np = np.arange(64, dtype=np.float32).reshape(8, 8)\n"
        "src = mx.array(src_np)\n"
        "upd = mx.ones([2, 8], dtype=mx.float32)\n"
        "mx.export_function(sys.argv[1], fn, src, upd,"
        " mx.array([0], dtype=mx.int32))\n"
        "f = mx.import_function(sys.argv[1])\n"
        "for k in (0, 0, 4):\n"
        "    out = f([src, upd, mx.array([k], dtype=mx.int32)])\n"
        "    mx.eval(out)\n"
        "want = src_np.copy()\n"
        "want[4:6] = 1.0\n"
        "np.testing.assert_array_equal(np.asarray(out[0]), want)\n"
        "print('computed-idx-ok')\n"
    )
    r = subprocess.run(
        [sys.executable, str(probe), str(tmp_path / "g.mlxfn")],
        env={**os.environ, "MLX_OMARCHY_REPLAY_DEBUG": "1"},
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "computed-idx-ok" in r.stdout
    assert "ok=0" in r.stderr and "ok=1" not in r.stderr, (
        "device-produced update index must abort the capture")


def test_out_of_window_index_falls_back_to_eager(tmp_path):
    """A replayed start outside the eager per-axis window bound
    [0, dim - win] is a write the eager call would refuse — the replay
    must abort to eager so the same refusal surfaces, never emit the
    patched output_offset (w7H)."""
    import os
    import subprocess
    import sys

    probe = tmp_path / "probe.py"
    probe.write_text(
        "import sys\n"
        "import mlx.core as mx\n"
        "import numpy as np\n"
        "def fn(src, upd, idx):\n"
        "    return mx.slice_update(src, upd, idx, axes=[0])\n"
        "src_np = np.arange(64, dtype=np.float32).reshape(8, 8)\n"
        "src = mx.array(src_np)\n"
        "upd = mx.ones([2, 8], dtype=mx.float32)\n"
        "mx.export_function(sys.argv[1], fn, src, upd,"
        " mx.array([0], dtype=mx.int32))\n"
        "f = mx.import_function(sys.argv[1])\n"
        "for k in (0, 0, 4):\n"
        "    mx.eval(f([src, upd, mx.array([k], dtype=mx.int32)]))\n"
        # 7 > dim(8) - win(2) = 6: eager throws; replay must abort first
        # so the throw comes from the eager path, not a silent bad write.
        "try:\n"
        "    mx.eval(f([src, upd, mx.array([7], dtype=mx.int32)]))\n"
        "    print('no-raise')\n"
        "except Exception:\n"
        "    print('eager-raise')\n"
    )
    r = subprocess.run(
        [sys.executable, str(probe), str(tmp_path / "g.mlxfn")],
        env={**os.environ, "MLX_OMARCHY_REPLAY_DEBUG": "1"},
        capture_output=True,
        text=True,
    )
    assert "eager-raise" in r.stdout, r.stderr[-2000:]
    assert "aborted" in r.stderr, (
        "an out-of-window replay must abort to eager before patching")
