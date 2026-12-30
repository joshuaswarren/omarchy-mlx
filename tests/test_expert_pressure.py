"""Linux pressure policy and streamed expert lifetime tests; no GPU or model download."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from omarchy_mlx import expert_pressure as pressure
from omarchy_mlx.expert_pressure import ExpertPressure, Headroom
from omarchy_mlx.lumi_expert_cache import (
    InclusiveExpertCache,
    SafetensorsExpertSource,
    discover_ergo_bindings,
    discover_moe_3bank_bindings,
)
from tests.test_lumi_expert_cache import (
    _host_copy_uploader,
    _make_ergo_mxfp4_checkpoint,
    _make_fp8_3bank_checkpoint,
)


def test_ram_budget_respects_cgroup_and_reclaimable_file_cache(tmp_path):
    info = tmp_path / "meminfo"
    info.write_text("MemFree: 12 kB\nMemAvailable: 30 kB\n")
    (tmp_path / "memory.max").write_text("20000")
    (tmp_path / "memory.current").write_text("19500")
    (tmp_path / "memory.stat").write_text("anon 15000\ninactive_file 2500\n")
    assert pressure.ram_available([tmp_path], info) == 3000
    (tmp_path / "memory.max").write_text("max")
    assert pressure.ram_available([tmp_path], info) == 30 * 1024
    info.write_text("MemFree: 12 kB\n")
    with pytest.raises(RuntimeError, match="MemAvailable"):
        pressure.ram_available([], info)


@pytest.mark.parametrize("unified,limit", [(False, 1000), (True, 1500)])
def test_mlx_heap_allocator_and_cache_reclamation(monkeypatch, unified, limit):
    monkeypatch.setattr(pressure, "memory_cgroups", list)
    monkeypatch.setattr(pressure, "ram_available", lambda groups: 10000)
    mx = SimpleNamespace(
        device_info=lambda: {"unified_memory": unified, "device_local_memory": 1000, "total_memory": 3000},
        get_memory_limit=lambda: 1500,
        get_active_memory=lambda: 500,
        get_cache_memory=lambda: 300,
        clear_cache=Mock(side_effect=lambda: setattr(mx, "get_cache_memory", lambda: 0)),
    )
    policy = ExpertPressure.from_mlx(mx, gpu_reserve=100, ram_reserve=0)
    assert policy.probe() == Headroom(limit - 800, 10000, 300)
    assert policy.targets(limit - 600, 0) == (0, 0)
    mx.clear_cache.assert_called_once()


@pytest.fixture
def store(tmp_path):
    expected = _make_ergo_mxfp4_checkpoint(tmp_path)
    source = SafetensorsExpertSource(tmp_path, discover_ergo_bindings(tmp_path, [0, 1, 2]))
    row = source.row_bytes
    state = SimpleNamespace(free=Headroom(100 * row, 100 * row), row=row, expected=expected)
    policy = ExpertPressure(lambda: state.free, gpu_reserve=4 * row, ram_reserve=4 * row, hysteresis=row)
    state.cache = InclusiveExpertCache(
        source,
        gpu_slots=5,
        host_slots=6,
        pressure=policy,
        force_pread=True,
        h2d_upload=_host_copy_uploader,
        anchor_per_layer=0,
    )
    try:
        yield state
        state.cache.assert_invariants()
    finally:
        state.cache.close()


def test_pressure_reads_do_not_allocate_a_second_pool_of_registered_buffers(tmp_path, monkeypatch):
    from omarchy_mlx import mflashkv_io

    _make_ergo_mxfp4_checkpoint(tmp_path)
    source = SafetensorsExpertSource(tmp_path, discover_ergo_bindings(tmp_path, [0]))
    monkeypatch.setattr(mflashkv_io, "available", lambda: True)
    ring = Mock(side_effect=AssertionError("unexpected staging pool"))
    monkeypatch.setattr(mflashkv_io, "IoRing", ring)
    cache = InclusiveExpertCache(
        source, gpu_slots=1, host_slots=1, pressure=ExpertPressure(lambda: Headroom(1 << 32, 1 << 32)),
        h2d_upload=_host_copy_uploader,
    )
    try:
        cache.fetch_experts(0, [0])
        ring.assert_not_called()
        assert cache.stats.ssd_read_bytes == source.row_bytes
    finally:
        cache.close()


def test_all_hit_gpu_pressure_trims_before_stack_and_recovers_from_host(store):
    cache, row = store.cache, store.row
    cache.fetch_experts(0, [0, 1, 2, 3])
    # One byte short including the stack: evict two rows (one for hysteresis).
    store.free = Headroom(5 * row - 1, 100 * row)
    cache.fetch_experts(0, [0, 0])
    assert cache.resident_gpu_keys() == [(0, 3), (0, 0)]
    assert cache.stats.pressure_gpu_evictions == 2
    assert cache.stats.pressure_host_evictions == 0
    store.free = Headroom(100 * row, 100 * row)
    banks = cache.fetch_experts(0, [1, 2])
    assert cache.stats.host_hits == 2 and cache.stats.ssd_misses == 4
    assert len(cache.resident_gpu_keys()) == 4
    np.testing.assert_array_equal(banks[1]["fc1.weight"], store.expected[0, 1]["fc1.weight"])


def test_ram_pressure_demotes_before_read_preserving_active_wave(store, monkeypatch):
    cache, row = store.cache, store.row
    cache.fetch_experts(0, [0], keep_pinned=True)
    cache.fetch_experts(0, [1, 2, 3])
    store.free = Headroom(100 * row, 4 * row)
    read = cache.source.read_experts

    def checked(keys, reader):
        assert cache.resident_host_keys() == [(0, 0), (0, 1)]
        assert cache.resident_gpu_keys() == [(0, 0), (0, 1)]
        return read(keys, reader)

    with monkeypatch.context() as mp:
        mp.setattr(cache.source, "read_experts", checked)
        cache.fetch_experts(0, [1, 4])
    assert cache.stats.pressure_gpu_evictions == cache.stats.pressure_host_evictions == 2
    cache.release_experts(0, [0])
    store.free = Headroom(100 * row, 100 * row)
    banks = cache.fetch_experts(0, [2])
    np.testing.assert_array_equal(banks[2]["fc2.scales"], store.expected[0, 2]["fc2.scales"])
    assert cache.stats.ssd_misses == 6


def test_fp8_three_bank_cache_reloads_exact_rows_across_pressure_cycles(tmp_path):
    expected = _make_fp8_3bank_checkpoint(tmp_path)
    source = SafetensorsExpertSource(tmp_path, discover_moe_3bank_bindings(tmp_path, [0, 1]))
    row = source.row_bytes
    policy = ExpertPressure(
        lambda: Headroom(free, free),
        gpu_reserve=4 * row,
        ram_reserve=4 * row,
        hysteresis=0,
        unified_memory=True,
    )
    cache = InclusiveExpertCache(
        source, gpu_slots=5, host_slots=8, h2d_upload=_host_copy_uploader, pressure=policy, force_pread=True
    )
    try:
        for step in range(32):
            free = row * (6 if step % 3 == 2 else 100)
            layer = step % 2
            picked = [step % 6, (step + 1) % 6]
            banks = cache.fetch_experts(layer, picked)
            for e in picked:
                for name, value in expected[layer, e].items():
                    np.testing.assert_array_equal(banks[e][name], value)
            cache.assert_invariants()
        assert cache.stats.pressure_gpu_evictions and cache.stats.pressure_host_evictions
    finally:
        cache.close()


def test_shared_heap_reserves_numpy_upload_and_stack_once_each():
    policy = ExpertPressure(lambda: Headroom(300, 299), 0, 0, 0, unified_memory=True)
    assert policy.targets(200, 100) == (0, 1)
    with pytest.raises(ValueError):
        ExpertPressure(policy.probe, hysteresis=-1)


def test_insufficient_space_refuses_before_io_and_unwinds_pins(store):
    cache = store.cache
    cache.fetch_experts(0, [0, 1, 2, 3, 4])
    cache.fetch_experts(0, [5])
    assert cache.stats.gpu_evictions == 1 and cache.stats.pressure_gpu_evictions == 0
    assert cache.prefetch([(2, 1)]) is None
    store.free = Headroom(0, 0)
    with pytest.raises(MemoryError, match="active expert wave"):
        cache.fetch_experts(0, [0, 5, 6])  # host hit, device hit and cold miss
    assert cache.stats.ssd_misses == 6
    assert all(not h.step_pins and not h.inflight_h2d_refs for h in cache._host.values())
    assert all(not g.step_pins for g in cache._gpu.values())
    store.free = Headroom(100 * store.row, 100 * store.row)
    cache.fetch_experts(1, range(5))
