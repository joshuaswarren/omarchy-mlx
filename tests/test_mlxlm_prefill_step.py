"""Memory-aware prefill chunk for direct mlx-lm use on a small Honeykrisp heap.

On a 15.1 GiB host the Honeykrisp heap is mesa's 50% default (about 7.55 GiB). Qwen3.8-9B 4-bit (4.71 GiB of weights) prefilling an
8k prompt with mlx-lm's default 2048-token chunk fails with VK_ERROR_OUT_OF_DEVICE_MEMORY; with a 512-token chunk the same run
completes (measured on the 13-inch M1, peak 6.18 GB). The patch makes generate_step pick the chunk from the heap headroom when the
caller gave none. An explicit value always wins, and the rule never raises the chunk above the old default, so a host with room
keeps 2048."""
import ast
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.test_apply_mlxlm_series import _apply, _pristine_venv

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "serve"))
from mlx_omarchy_serve import budget  # noqa: E402

PATCH = "mlx-lm-prefill-step-memory.patch"
FENCE = "mlx-lm-fence-step-cap.patch"
GIB = 1024 ** 3
HELPERS = {"_omarchy_prefill_step", "_omarchy_prefill_headroom_bytes",
           "_omarchy_prefill_retained_layers", "_omarchy_prefill_align",
           "_omarchy_prefill_chunk", "_omarchy_prefill_keep_cache",
           "_omarchy_backend_packaged"}


@pytest.fixture(scope="module", params=["0.31.3", "0.32.0"])
def patched(request, tmp_path_factory):
    root = _pristine_venv(tmp_path_factory.mktemp("prefill-step"), request.param)
    series = "patches" if request.param == "0.31.3" else "patches/mlx-lm-0.32"
    site = root / "lib/python3.11/site-packages"
    subprocess.run(["patch", "--directory", str(site), "--strip=1", "--fuzz=0", "--quiet"],
                   input=(REPO / series / PATCH).read_bytes() + b"\n"
                   + (REPO / series / FENCE).read_bytes(), check=True)
    return request.param, site / "mlx_lm/generate.py"


def namespace(source, **extra):
    """The patch's module-level constants and helper functions, executed on their own."""
    tree = ast.parse(source.read_text())
    keep = [node for node in tree.body
            if (isinstance(node, ast.FunctionDef) and node.name in HELPERS)
            or (isinstance(node, ast.Assign) and any(getattr(t, "id", "").startswith("_OMARCHY") for t in node.targets))]
    module = ast.Module(body=keep, type_ignores=[])
    ast.fix_missing_locations(module)
    ns = dict(extra)
    exec(compile(module, str(source), "exec"), ns)
    return ns


def chooser(source):
    return namespace(source)["_omarchy_prefill_step"]


def test_explicit_value_always_wins(patched):
    step = chooser(patched[1])
    assert step(512, 8192, 0) == 512
    assert step(4096, 1000, 1) == 4096


def test_unknown_headroom_keeps_the_old_default(patched):
    assert chooser(patched[1])(None, 8192, None) == 2048


def test_a_host_with_room_caps_at_the_fence_budget(patched):
    # the Linux/Vulkan drm_sched fence timeout is 1000 ms and measured submits on the
    # 13-inch M1 cross it at every chunk size the ladder can pick (2.87 s at 512-token
    # chunks, 1.30 s at 160), so the ladder result is capped at 64 tokens regardless
    # of headroom; the kill switch restores the pure memory ladder.
    step = chooser(patched[1])
    assert step(None, 8192, 16 * GIB) == 64
    assert step(None, 32768, 40 * GIB) == 64
    assert ns_fence_cap(patched[1]) == 64


def test_qwen38_9b_on_the_13_inch_is_clamped(patched):
    # heap 15843696 kB / 2, weights about 5.06e9 bytes: about 3.05e9 bytes of headroom.
    headroom = 15843696 * 1024 // 2 - 5_060_000_000
    step = chooser(patched[1])
    assert step(None, 8192, headroom) == 64
    assert step(None, 32768, headroom) == 64


def test_chunk_never_grows_when_headroom_shrinks_or_context_grows(patched):
    step = chooser(patched[1])
    for context in (512, 2048, 8192, 32768):
        sizes = [step(None, context, h) for h in (40 * GIB, 8 * GIB, 4 * GIB, 2 * GIB, GIB, GIB // 4, 1)]
        assert sizes == sorted(sizes, reverse=True)
        assert all(s == 64 for s in sizes)
    for headroom in (GIB, 3 * GIB, 8 * GIB):
        sizes = [step(None, c, headroom) for c in (512, 2048, 8192, 32768)]
        assert sizes == sorted(sizes, reverse=True)


def ns_fence_cap(source):
    return namespace(source)["_OMARCHY_FENCE_STEP_CAP"]


def test_fence_cap_is_64_tokens(patched):
    # 4.5 ms/token marginal plus 583 ms fixed fits the three measured points on the
    # 13-inch M1 (2.87 s whole-ctx512, 2.87 s per 512-token chunk, 1.30 s per
    # 160-token chunk), so the 1000 ms fence buys about 93 tokens; 64 keeps margin.
    assert ns_fence_cap(patched[1]) == 64


def ns_fence_cap_by_device(source):
    return namespace(source)["_OMARCHY_FENCE_STEP_CAP_BY_DEVICE"]


FULL_TABLE = (
    ("G17S", 2048), ("G14G", 2048), ("G13C", 2048), ("G14C", 2048),
    ("G15G", 2048), ("G16S", 2048), ("G15S", 512), ("G16G", 512),
    ("G13G", 512), ("G13S", 1024),
    # G17C (M5 Max): measured 2026-12-16 ladder
    # (receipts/2026-12-16-g17c-fence-ladder.md): longest GPU job
    # 49.252 ms at 256 against the 1000 ms drm_sched timeout, zero
    # fault lines to 1024, haiku ids bit-identical at every rung.
    ("G17C", 256),
    # GFX1201 (RADV RX 9070): measured 2026-12-17 ladder
    # (receipts/2026-12-17-vibe-rx9070-gfx1201-fence-ladder.md): longest
    # GPU submission 25.2 ms at 512 against the 1000 ms drm_sched
    # timeout, zero fence/fault lines to 2048, greedy ids identical on
    # the measured prompt at every rung.
    ("GFX1201", 512),
    # Intel Arc Pro B60 (BMG G21): measured 2026-12-17 ladder
    # (receipts/2026-12-17-b60-prefill-tail-align.md): longest GPU
    # submission under 80 ms against the 1000 ms drm_sched timeout, greedy
    # ids identical at every rung; paired with the tail alignment.
    ("Pro B60", 1024),
    # G18G (Apple M6): measured 2026-12-17 ladder
    # (receipts/2026-12-17-g18g-fence-ladder.md): 8B and 14B dense Q4 at
    # 256, zero DRM scheduler timeouts, greedy ids identical at every rung.
    ("G18G", 256),
)


def test_g17s_lifts_the_cap_to_the_ladder_top(patched):
    # G17S (M5 Pro) submits whole-2048 prefill evals with no fence event - the
    # G13G 4.5 ms/token + 583 ms model does not apply; the measured cap is the
    # ladder top (receipts/2026-12-12-w95-g17s-fence-cap.md). G13G itself
    # re-measured clean through whole-2048 submits (+76%/+70% matched ABBA
    # prefill at cap 512, receipts/2026-12-12-w99-g13g-fence-cap.md).
    assert ns_fence_cap_by_device(patched[1]) == FULL_TABLE
    mx = SimpleNamespace(device_info=lambda: {"device_name": "Apple M5 Pro (G17S B1)"})
    step = namespace(patched[1], mx=mx)["_omarchy_prefill_step"]
    assert step(None, 8192, 16 * GIB) == 2048
    headroom = 15843696 * 1024 // 2 - 5_060_000_000
    assert step(None, 8192, headroom) == 1024
    assert step(None, 32768, headroom) == 256


@pytest.mark.parametrize(
    "dev_name,expected",
    [
        ("Apple M2 (G14G)", 2048),
        ("Apple M1 Max (G13C C0)", 2048),
        ("Apple M2 Max (G14C B1)", 2048),
        ("Apple M3 (G15G)", 2048),
        ("Apple M4 Max (G16S)", 2048),
        ("Apple M4 Pro (G15S)", 512),
        ("Apple M4 (G16G)", 512),
        # Dec-9 calibration is stale: matched ABBA on jwm1 shows +76%/+70%
        # prefill at cap 512 with zero fence events
        # (receipts/2026-12-12-w99-g13g-fence-cap.md).
        ("Apple M1 (G13G)", 512),
        ("Apple M1 Pro (G13S)", 1024),
        # Measured ladder, receipts/2026-12-16-g17c-fence-ladder.md.
        ("Apple M5 Max (G17C B1)", 256),
        # Measured ladder,
        # receipts/2026-12-17-vibe-rx9070-gfx1201-fence-ladder.md.
        ("AMD Radeon RX 9070 (RADV GFX1201)", 512),
        # Measured ladder, receipts/2026-12-17-b60-prefill-tail-align.md.
        ("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)", 1024),
        # Measured ladder, receipts/2026-12-17-g18g-fence-ladder.md.
        ("Apple M6 (G18G B1)", 256),
    ],
)
def test_measured_devices_lift_the_cap(patched, dev_name, expected):
    mx = SimpleNamespace(device_info=lambda: {"device_name": dev_name})
    step = namespace(patched[1], mx=mx)["_omarchy_prefill_step"]
    assert step(None, 8192, 16 * GIB) == expected


def test_unlisted_devices_keep_the_g13g_cap(patched):
    mx = SimpleNamespace(device_info=lambda: {"device_name": "Apple M4 Max (G16C)"})
    step = namespace(patched[1], mx=mx)["_omarchy_prefill_step"]
    assert step(None, 8192, 16 * GIB) == 64


def test_the_g18g_row_does_not_leak_to_its_neighbours(patched):
    # Only the measured M6 board is lifted: another G18 part, or any name that merely
    # contains the digits, keeps the cap until it has its own ladder.
    for name in ("Apple M6 Pro (G18P B1)", "Apple M6 Max (G18C B1)", "Apple M6 (G18)", "Apple G180"):
        mx = SimpleNamespace(device_info=lambda name=name: {"device_name": name})
        step = namespace(patched[1], mx=mx)["_omarchy_prefill_step"]
        assert step(None, 8192, 16 * GIB) == 64, name


def test_the_g18g_cap_still_yields_to_the_memory_ladder_and_an_explicit_step(patched):
    mx = SimpleNamespace(device_info=lambda: {"device_name": "Apple M6 (G18G B1)"})
    step = namespace(patched[1], mx=mx)["_omarchy_prefill_step"]
    assert step(None, 8192, 16 * GIB) == 256
    assert step(None, 32768, 16 * GIB) <= 256  # never above the cap, whatever the memory ladder says
    assert step(2048, 8192, 16 * GIB) == 2048  # an explicit value always wins
    assert step(None, 8192, 0) == 64  # no room: the ladder's floor, not the cap


def test_the_fence_kill_switch_restores_the_memory_ladder(patched, monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_FENCE_CAP", "0")
    step = chooser(patched[1])
    assert step(None, 8192, 16 * GIB) == 2048
    headroom = 15843696 * 1024 // 2 - 5_060_000_000
    assert step(None, 8192, headroom) == 1024
    assert step(None, 32768, headroom) == 256


def test_explicit_chunk_still_wins_under_the_cap(patched):
    step = chooser(patched[1])
    assert step(2048, 8192, 16 * GIB) == 2048
    assert step(1024, 8192, 0) == 1024


def test_estimator_constants_match_the_serve_budget(patched):
    ns = namespace(patched[1])
    assert ns["_OMARCHY_PREFILL_TOKEN_BYTES"] == budget.PREFILL_TOKEN_BYTES
    assert ns["_OMARCHY_PREFILL_SCORE_HEADS"] == budget.PREFILL_SCORE_HEADS
    assert ns["_OMARCHY_PREFILL_SCORE_TENSOR_BYTES"] == budget.PREFILL_SCORE_TENSOR_BYTES
    assert ns["_OMARCHY_PREFILL_RETAINED_PLANE_BYTES"] == budget.PREFILL_RETAINED_PLANE_BYTES
    assert ns["_OMARCHY_PREFILL_MARGIN"] == budget.PREFILL_MARGIN
    # the chosen chunk fits under the same estimate the serve path admits requests with
    step = chooser(patched[1])
    for context, headroom in ((8192, 3_050_000_000), (32768, 3_050_000_000), (4096, 2 * GIB)):
        chosen = step(None, context, headroom)
        assert budget.prefill_scratch_bytes(chosen, context) <= headroom or chosen == 64


def test_discrete_retained_layers_shrink_the_chunk(patched, monkeypatch):
    # RTX 5060 Ti, Qwen3-4B-4bit, ctx1921 measured (Q4-2048-OOM-1): a
    # single-eval prefill retains all 36 layers' [32,T,L] f32 score planes
    # (17.0 GB) and OOMs a ~13.7 GB headroom; the per-chunk-only estimate
    # passes 2048 and dies. With the retention term the ladder picks 1024.
    monkeypatch.setenv("MLX_OMARCHY_FENCE_CAP", "0")
    step = chooser(patched[1])
    headroom = 13_700_000_000
    assert step(None, 1921, headroom) == 2048
    assert step(None, 1921, headroom, retained_layers=36) == 1024
    assert budget.prefill_scratch_bytes(1024, 1921, retained_layers=36) <= headroom


def test_retained_layers_helper_is_discrete_only(patched):
    ns = namespace(
        patched[1],
        mx=SimpleNamespace(device_info=lambda: {"unified_memory": 0}))
    model = SimpleNamespace(args=SimpleNamespace(num_hidden_layers=36))
    assert ns["_omarchy_prefill_retained_layers"](model) == 36
    unified = namespace(
        patched[1],
        mx=SimpleNamespace(device_info=lambda: {"unified_memory": 1}))
    assert unified["_omarchy_prefill_retained_layers"](model) == 0
    no_args = namespace(
        patched[1],
        mx=SimpleNamespace(device_info=lambda: {"unified_memory": 0}))
    assert no_args["_omarchy_prefill_retained_layers"](object()) == 0


class Fs:
    def __init__(self, meminfo):
        self.meminfo = meminfo

    def open(self, path, *args, **kwargs):
        if path != "/proc/meminfo" or self.meminfo is None:
            raise FileNotFoundError(path)
        import io
        return io.StringIO(self.meminfo)


MEMINFO = "MemTotal:       15843696 kB\nMemFree:         100 kB\n"


def headroom_fn(source, monkeypatch, *, total=7_920_824 * 1024, active=5_000_000_000, installed=True, hk=None,
                device_info=True):
    """The patch's headroom reader against a fake mx; /proc/meminfo is deliberately a different (wrong) answer."""
    import importlib.metadata as md

    def version(name):
        if not installed:
            raise md.PackageNotFoundError(name)
        return "0.32.4.dev"

    monkeypatch.setattr(md, "version", version)
    if hk is None:
        monkeypatch.delenv("HK_SYSMEM", raising=False)
    else:
        monkeypatch.setenv("HK_SYSMEM", hk)
    fields = {"get_active_memory": lambda: active}
    if device_info:
        fields["device_info"] = lambda: {"total_memory": total}
    return namespace(source, mx=SimpleNamespace(**fields), open=Fs(MEMINFO).open)["_omarchy_prefill_headroom_bytes"]


def test_headroom_is_the_heap_the_backend_reports_minus_arrays(patched, monkeypatch):
    fn = headroom_fn(patched[1], monkeypatch, total=8_110_923_776, active=5_000_000_000)
    assert fn() == 8_110_923_776 - 5_000_000_000


def test_headroom_follows_a_heap_the_backend_raised_after_python_started(patched, monkeypatch):
    # A 62 GiB host: the backend sets HK_SYSMEM with a C setenv, so os.environ never shows it and
    # MemTotal / 2 (the old reading, here 7.5 GiB from MEMINFO) is wrong. The reported heap is 46 GiB.
    fn = headroom_fn(patched[1], monkeypatch, total=46 * GIB, active=33 * GIB)
    assert fn() == 13 * GIB
    assert chooser(patched[1])(None, 8192, fn()) == 64  # room no longer raises the chunk past the fence cap


def test_headroom_does_not_read_hk_sysmem_or_proc_from_python(patched, monkeypatch):
    fn = headroom_fn(patched[1], monkeypatch, total=20 * GIB, active=GIB, hk="1")
    assert fn() == 19 * GIB


def test_headroom_uses_device_local_heap_on_discrete(patched, monkeypatch):
    # device_info total_memory sums every heap including the host-mapped
    # BAR (50 GB on a 16 GB RTX 5060 Ti); the device-local heap is the one
    # prefill planes actually allocate from.
    import importlib.metadata as md
    monkeypatch.setattr(md, "version", lambda name: "0.32.4.dev")
    fields = {
        "get_active_memory": lambda: 2_000_000_000,
        "device_info": lambda: {
            "total_memory": 50 * GIB,
            "unified_memory": 0,
            "device_local_memory": 16 * GIB,
        },
    }
    ns = namespace(patched[1], mx=SimpleNamespace(**fields),
                   open=Fs(MEMINFO).open)
    assert ns["_omarchy_prefill_headroom_bytes"]() == 16 * GIB - 2_000_000_000
    fields["device_info"] = lambda: {
        "total_memory": 32 * GIB,
        "unified_memory": 1,
        "device_local_memory": 16 * 1024 * 1024,
    }
    ns = namespace(patched[1], mx=SimpleNamespace(**fields),
                   open=Fs(MEMINFO).open)
    assert ns["_omarchy_prefill_headroom_bytes"]() == 32 * GIB - 2_000_000_000


def test_headroom_is_none_off_omarchy(patched, monkeypatch):
    assert headroom_fn(patched[1], monkeypatch, installed=False)() is None


def test_backend_probe_runs_once_per_process(patched, monkeypatch):
    # version() walks every installed distribution's metadata (tens of ms on a
    # populated environment); the answer cannot change inside a process, so the
    # second headroom call must not pay the scan again.
    import importlib.metadata as md
    calls = []

    def counting(name):
        calls.append(name)
        return "0.32.4.dev"

    monkeypatch.setattr(md, "version", counting)
    ns = namespace(patched[1], mx=SimpleNamespace(
        device_info=lambda: {"unified_memory": 1, "total_memory": 8 * GIB},
        get_active_memory=lambda: 0))
    fn = ns["_omarchy_prefill_headroom_bytes"]
    assert fn() == 8 * GIB == fn()
    assert calls == ["mlx-omarchy"]


def test_backend_probe_caches_the_absent_answer_too(patched, monkeypatch):
    import importlib.metadata as md
    calls = []

    def counting(name):
        calls.append(name)
        raise md.PackageNotFoundError(name)

    monkeypatch.setattr(md, "version", counting)
    ns = namespace(patched[1], mx=SimpleNamespace(
        device_info=lambda: {"total_memory": 8 * GIB},
        get_active_memory=lambda: 0))
    fn = ns["_omarchy_prefill_headroom_bytes"]
    assert fn() is None and fn() is None
    assert calls == ["mlx-omarchy"]


def test_headroom_is_none_when_the_memory_api_is_missing_or_unusable(patched, monkeypatch):
    import importlib.metadata as md
    monkeypatch.setattr(md, "version", lambda name: "x")
    assert headroom_fn(patched[1], monkeypatch, device_info=False)() is None  # no mx.device_info
    assert headroom_fn(patched[1], monkeypatch, total=0)() is None  # a heap of 0 is no reading
    no_active = namespace(patched[1], mx=SimpleNamespace(device_info=lambda: {"total_memory": GIB}))
    assert no_active["_omarchy_prefill_headroom_bytes"]() is None  # no mx.get_active_memory
    empty = namespace(patched[1], mx=SimpleNamespace(device_info=lambda: {}, get_active_memory=lambda: 0))
    assert empty["_omarchy_prefill_headroom_bytes"]() is None  # no total_memory field


def _assignments_from_call(fn, target, func):
    """Assignments to `target` whose value is a call of the plain name `func`."""
    def targets_name(node):
        return any(getattr(t, "id", "") == target for t in node.targets)

    def calls_func(node):
        return isinstance(node.value, ast.Call) and getattr(node.value.func, "id", "") == func

    return [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and targets_name(n) and calls_func(n)]


def test_generate_step_resolves_the_chunk_before_prefill(patched):
    version, source = patched
    tree = ast.parse(source.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "generate_step")
    args = {a.arg: d for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults)}
    assert isinstance(args["prefill_step_size"], ast.Constant) and args["prefill_step_size"].value is None
    resolved = _assignments_from_call(fn, "prefill_step_size", "_omarchy_prefill_step")
    assert len(resolved) == 1
    first_use = next(n for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "min"
                     and any(getattr(a, "id", "") == "prefill_step_size" for a in n.args))
    assert resolved[0].lineno < first_use.lineno


def test_the_032_cli_no_longer_forces_the_old_default(patched):
    version, source = patched
    if version != "0.32.0":
        pytest.skip("0.31.3 has no --prefill-step-size option")
    tree = ast.parse(source.read_text())
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"
                and n.args and getattr(n.args[0], "value", "") == "--prefill-step-size")
    default = next(k.value for k in call.keywords if k.arg == "default")
    assert isinstance(default, ast.Constant) and default.value is None


@pytest.mark.parametrize("version", ["0.31.3", "0.32.0"])
def test_prefill_cache_between_chunks_only(monkeypatch, tmp_path, version):
    root = _pristine_venv(tmp_path, version)
    _apply(root).check_returncode()
    target = root / "lib/python3.11/site-packages/mlx_lm/generate.py"
    monkeypatch.delenv("MLX_OMARCHY_PREFILL_KEEP_CACHE", raising=False)

    def keep(name):
        mx = SimpleNamespace(device_info=lambda: {"device_name": name})
        return namespace(target, mx=mx, os=os)["_omarchy_prefill_keep_cache"]

    b60 = "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)"
    assert keep(b60)(2) == (version == "0.32.0")
    assert not keep(b60)(1)
    assert keep("Apple M5 Max (G17C)")(2) == (version == "0.31.3")
    assert not keep("Intel(R) Arc(tm) B580 Graphics (BMG G21)")(2)
    monkeypatch.setenv("MLX_OMARCHY_PREFILL_KEEP_CACHE", "0")
    assert not keep(b60)(2)
    monkeypatch.setenv("MLX_OMARCHY_PREFILL_KEEP_CACHE", "1")
    assert keep(b60)(2) and not keep(b60)(1)

    if version == "0.31.3":
        # Upgrade an existing #2578 install without changing the G17C default.
        original = target.read_bytes()
        subprocess.run(["patch", "-p1", "--forward", "--fuzz=0", "-d", str(target.parents[1])],
                       input=(REPO / "patches/mlx-lm-prefill-keep-cache-b60.patch").read_bytes(), check=True)
        _apply(root).check_returncode()
        assert target.read_bytes() == original


def _align_namespace(source, dev_name):
    mx = SimpleNamespace(device_info=lambda: {"device_name": dev_name})
    return namespace(source, mx=mx)["_omarchy_prefill_align"]


def test_tail_align_is_b60_only(patched, monkeypatch):
    monkeypatch.delenv("MLX_OMARCHY_PREFILL_ALIGN", raising=False)
    assert _align_namespace(patched[1], "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)")() == 16
    for other in ("Apple M1 Max (G13C C0)", "AMD Radeon RX 9070 (RADV GFX1201)",
                  "Intel(R) Arc(tm) B580 Graphics (BMG G21)", ""):
        assert _align_namespace(patched[1], other)() == 0


def test_tail_align_kill_switch(patched, monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_PREFILL_ALIGN", "0")
    assert _align_namespace(patched[1], "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)")() == 0


def test_tail_align_device_failure_keeps_upstream_chunking(patched):
    def boom():
        raise RuntimeError("no device")
    ns = namespace(patched[1], mx=SimpleNamespace(device_info=boom))
    assert ns["_omarchy_prefill_align"]() == 0


def _schedule(source, dev_name, n_tokens, step):
    """The chunk sizes generate_step's prefill loop would run, replaying its arithmetic."""
    mx = SimpleNamespace(device_info=lambda: {"device_name": dev_name})
    chunk = namespace(source, mx=mx)["_omarchy_prefill_chunk"]
    sizes, done = [], 0
    while n_tokens - done > 1:
        remaining = (n_tokens - done) - 1
        n = chunk(min(step, remaining), remaining)
        sizes.append(n)
        done += n
    return sizes


B60 = "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)"


def test_b60_schedule_rounds_only_the_final_chunk(patched, monkeypatch):
    monkeypatch.delenv("MLX_OMARCHY_PREFILL_ALIGN", raising=False)
    src = patched[1]
    assert _schedule(src, B60, 512, 512) == [496, 15]
    assert _schedule(src, B60, 512, 256) == [256, 240, 15]
    # every chunk but the last is a 16-row multiple, the last under 16, total is N - 1
    for n_tokens, step in ((2048, 1024), (4096, 1024), (300, 128), (33, 64), (17, 64)):
        sizes = _schedule(src, B60, n_tokens, step)
        assert sum(sizes) == n_tokens - 1
        assert all(s % 16 == 0 for s in sizes[:-1])
        assert sizes[-1] % 16 == 0 or sizes[-1] < 16


def test_other_devices_keep_the_upstream_schedule(patched):
    for dev in ("Apple M1 Max (G13C C0)", "AMD Radeon RX 9070 (RADV GFX1201)"):
        assert _schedule(patched[1], dev, 512, 512) == [511]
        assert _schedule(patched[1], dev, 2048, 1024) == [1024, 1023]


def test_kill_switch_restores_the_upstream_schedule(patched, monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_PREFILL_ALIGN", "0")
    assert _schedule(patched[1], B60, 512, 512) == [511]


def test_generate_step_calls_the_chunk_helper(patched):
    src = patched[1].read_text()
    assert src.count("n_to_process = _omarchy_prefill_chunk(n_to_process, remaining)") == 1


def _added_block(series, patch_name, new_file, first, last):
    """The added lines of `new_file` from the line starting `first` through the one starting `last`,
    without the diff '+', dedented to run as a function body."""
    import textwrap
    text = (REPO / series / patch_name).read_text().split("\n")
    start = text.index("+++ b/" + new_file)
    body = []
    for line in text[start + 2:]:
        if line.startswith("diff --git"):
            break
        if line.startswith("+"):
            body.append(line[1:])
    i = next(k for k, l in enumerate(body) if l.startswith(first))
    j = next(k for k in range(i, len(body)) if body[k].lstrip().startswith(last))
    return textwrap.dedent("\n".join(body[i:j + 1]))


class _Arr:
    """Just enough of an mx array for the prefill loops: .size, slicing, [None]."""

    def __init__(self, n):
        self.size = n

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, _ = key.indices(self.size)
            return _Arr(max(0, stop - start))
        return self


def _run_loop(source, env):
    exec(compile("def _loop(" + ", ".join(env) + "):\n"
                 + "\n".join("    " + l for l in source.split("\n"))
                 + "\n    return sizes\n", "<loop>", "exec"), env_globals := {})
    return env_globals["_loop"](*env.values())


def _generate_stub(source, dev_name):
    ns = namespace(source, mx=SimpleNamespace(device_info=lambda: {"device_name": dev_name}))
    return SimpleNamespace(_omarchy_prefill_chunk=ns["_omarchy_prefill_chunk"],
                           _omarchy_rechoose_step=lambda step, *_: step)


def _loopahead_sizes(series, source, dev_name, total, step):
    code = _added_block(series, "mlx-lm-inkling2-loopahead.patch",
                        "mlx_lm/models/inkling2/loopahead.py",
                        "    while prompt.size > 1:", "step = generate._omarchy_rechoose_step")
    sizes = []
    model = lambda x, cache=None: sizes.append(x.size)  # noqa: E731
    mx = SimpleNamespace(eval=lambda *_: None, clear_cache=lambda: None)
    # the helper is only reached through the hasattr guard in the patched loop
    env = {"prompt": _Arr(total), "step": step, "model": model, "cache": [SimpleNamespace(state=0)],
           "mx": mx, "generate": _generate_stub(source, dev_name), "auto": False, "reserved": False,
           "sizes": sizes}
    return _run_loop(code, env)


def _mtp_sizes(series, source, dev_name, total, step):
    code = _added_block(series, "mlx-lm-inkling2-mtp.patch", "mlx_lm/models/inkling2/mtp.py",
                        "        rest = y", "step = generate._omarchy_rechoose_step")
    sizes = []

    def run(x):
        sizes.append(x.size)
        return None, None

    mx = SimpleNamespace(eval=lambda *_: None, clear_cache=lambda: None, arange=lambda *a, **k: 0,
                         int32=None)
    mtp = SimpleNamespace(observe=lambda *a, **k: None, _ctx_k=None, _ctx_v=None)
    env = {"y": _Arr(total), "step": step, "_run": run, "mtp": mtp, "mx": mx,
           "model_cache": [SimpleNamespace(state=0)], "generate": _generate_stub(source, dev_name),
           "auto": False, "reserved": False, "sizes": sizes}
    return _run_loop(code, env)


@pytest.mark.parametrize("walker", [_loopahead_sizes, _mtp_sizes])
def test_mtp_and_loopahead_prefill_loops_round_the_final_chunk(patched, monkeypatch, walker):
    monkeypatch.delenv("MLX_OMARCHY_PREFILL_ALIGN", raising=False)
    version, source = patched
    series = "patches" if version == "0.31.3" else "patches/mlx-lm-0.32"
    # same schedule as generate_step on the B60 ...
    assert walker(series, source, B60, 512, 512) == [496, 15]
    assert walker(series, source, B60, 512, 256) == [256, 240, 15]
    assert walker(series, source, B60, 2048, 1024) == _schedule(source, B60, 2048, 1024)
    # ... and the upstream schedule everywhere else, or with the kill switch
    assert walker(series, source, "Apple M1 Max (G13C C0)", 512, 512) == [511]
    monkeypatch.setenv("MLX_OMARCHY_PREFILL_ALIGN", "0")
    assert walker(series, source, B60, 512, 512) == [511]


def test_every_inkling2_prefill_loop_asks_the_chunk_helper(patched):
    # Any other patch that adds a min(step, <remaining> - 1) prefill loop must route through
    # generate._omarchy_prefill_chunk too, or the B60 keeps its ragged final chunk there.
    version, _ = patched
    series = "patches" if version == "0.31.3" else "patches/mlx-lm-0.32"
    import re
    for name in ("mlx-lm-inkling2-mtp.patch", "mlx-lm-inkling2-loopahead.patch"):
        text = (REPO / series / name).read_text()
        loops = re.findall(r"^\+\s+n = min\(step, (\S+) - 1\)\n\+\s+if hasattr\(generate, \"_omarchy_prefill_chunk\"\):\n"
                           r"\+\s+n = generate\._omarchy_prefill_chunk\(n, (\S+) - 1\)$", text, re.M)
        assert loops and all(a == b for a, b in loops), name
        assert text.count("n = min(step, ") == len(loops), name
