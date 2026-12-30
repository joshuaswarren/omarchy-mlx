"""Offline gate tests only. Simulated clocks never produce hardware receipts."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from omarchy_mlx.expert_pressure import Headroom
from omarchy_mlx.lumi_expert_cache import CacheStats
from scripts import bench_expert_eviction as bench


def test_only_full_size_full_duration_pressure_decode_can_qualify():
    identity = {"routed_parameters": 95_000_000_000, "moe_layers": 4}
    counters = {"pressure_checks": 4000, "pressure_gpu_evictions": 7, "pressure_host_evictions": 0}
    result = {
        "decode_tokens": 1000,
        "vk_compute_dispatches": 2000,
        "decode_seconds": 86400,
        "max_gap_seconds": 100,
        "max_pressure_eviction_gap_seconds": 3600,
        "stats": counters,
        "oom_delta": {"oom_kill": 0},
    }
    assert bench.qualifies(identity, result)
    assert not bench.qualifies({**identity, "routed_parameters": 94_999_999_999}, result)
    for change in (
        {"decode_seconds": 86399},
        {"max_gap_seconds": 301},
        {"max_pressure_eviction_gap_seconds": 3601},
        {"oom_delta": {}},
        {"decode_tokens": 0},
        {"vk_compute_dispatches": 999},
        {"oom_delta": {"oom_kill": 1}},
        {"stats": {**counters, "pressure_checks": 3999}},
        {"stats": {**counters, "pressure_gpu_evictions": 0, "gpu_evictions": 100}},
    ):
        assert not bench.qualifies(identity, {**result, **change})


def test_kernel_monitor_counts_only_new_events(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "memory_cgroups", lambda: [tmp_path])
    events = tmp_path / "memory.events"
    events.write_text("oom 3\noom_kill 1\n")
    delta = bench.oom_monitor()
    assert not any(delta().values())
    events.write_text("oom 4\noom_kill 2\n")
    assert delta() == {"oom": 1, "oom_kill": 1}


def test_synchronized_progress_and_warmup_exclusion(monkeypatch):
    monkeypatch.setattr(bench, "CONTEXT", 3)
    mx = SimpleNamespace(array=np.array, uint32=np.uint32, argmax=np.argmax, get_peak_memory=lambda: 100)
    cache = SimpleNamespace(
        assert_invariants=lambda: None, pressure=SimpleNamespace(probe=lambda: Headroom(50, 50))
    )
    store = SimpleNamespace(cache=cache, stats=CacheStats(), gpu_held=5, host_held=10)

    class Model:
        make_cache = list
        now = 0
        delay = 20

        def __call__(self, token, cache):
            cache.append(token)
            assert len(cache) <= 3
            self.now += self.delay
            store.stats.pressure_checks += 1
            store.stats.pressure_gpu_evictions += 1
            return np.array([[[1, 2]]])

    model = Model()
    rows = []

    def run(oom=0, dispatch_count=lambda: model.now, seconds=100):
        return bench.decode(
            mx, model, store, 0, seconds, lambda: {"oom": oom}, rows.append, dispatch_count, lambda: model.now
        )

    result = run()
    assert [r["decode_tokens"] for r in rows] == [3, 5]
    assert result["decode_seconds"] == 100 and result["kv_resets"] == 1
    assert result["stats"]["pressure_gpu_evictions"] == 5
    assert result["max_pressure_eviction_gap_seconds"] == 20
    assert result["vk_compute_dispatches"] == 100  # no warmup dispatches
    with pytest.raises(RuntimeError, match="Vulkan compute"):
        run(dispatch_count=lambda: 0)
    # A busy first interval must not conceal a stalled GPU in a later interval.
    with pytest.raises(RuntimeError, match="Vulkan compute"):
        run(dispatch_count=iter([0, 500, 500]).__next__)
    monkeypatch.setattr(bench, "MAX_EVICTION_GAP", 19)
    with pytest.raises(RuntimeError, match="pressure eviction"):
        run(seconds=bench.DAY)
    with pytest.raises(MemoryError, match="kernel OOM"):
        run(oom=1)
    model.delay = 301
    with pytest.raises(RuntimeError, match="progress"):
        run()


def test_cli_refuses_capability_simulation(monkeypatch, capsys):
    monkeypatch.setenv("MLX_OMARCHY_CAPS_SIM", "1")
    with pytest.raises(SystemExit) as error:
        bench.main(["missing-model"])
    assert error.value.code != 0
    assert "simulation" in capsys.readouterr().err


def test_cli_refuses_cpu_before_model_load(monkeypatch, capsys):
    monkeypatch.delenv("MLX_OMARCHY_CAPS_SIM", raising=False)
    monkeypatch.setattr(bench, "require_match", lambda: "test")
    core = SimpleNamespace(default_device=lambda: "cpu", gpu="gpu")
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=core))
    with pytest.raises(SystemExit) as error:
        bench.main(["missing-model"])
    assert error.value.code != 0
    assert "GPU backend" in capsys.readouterr().err


@pytest.mark.parametrize("info", [{"simulated": 1}, {"device_name": "llvmpipe"}, {"driver": "SwiftShader"}])
def test_cli_refuses_software_vulkan_before_model_load(monkeypatch, capsys, info):
    monkeypatch.delenv("MLX_OMARCHY_CAPS_SIM", raising=False)
    monkeypatch.setattr(bench, "require_match", lambda: "test")
    core = SimpleNamespace(default_device=lambda: "gpu", gpu="gpu", device_info=lambda: info)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=core))
    with pytest.raises(SystemExit) as error:
        bench.main(["missing-model"])
    assert error.value.code != 0
    assert "physical GPU" in capsys.readouterr().err
