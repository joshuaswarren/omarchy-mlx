"""CPU-only GroupIndex planner and DoSA++ probe dispatch tests."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

PATH = (Path(__file__).resolve().parents[1] / "overlay" / "python" / "mlx"
        / "_omarchy_groupindex.py")
SPEC = importlib.util.spec_from_file_location("_omarchy_groupindex_test", PATH)
groupindex = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = groupindex
SPEC.loader.exec_module(groupindex)

LayerProfile = groupindex.LayerProfile
PlanningError = groupindex.PlanningError
ProbeConfig = groupindex.ProbeConfig
ProfilePoint = groupindex.ProfilePoint
plan_groupindex = groupindex.plan_groupindex

MIXED = ProbeConfig(global_probes=2, local_probes=2, group_width=4, candidate_budget=2048)
GLOBAL = replace(MIXED, local_probes=0)


def test_latency_wins_independently_at_the_per_layer_recall_floor():
    # Synthetic measurements; both layers have the same fixed 2:2 baseline.
    # Layer 0 can omit local probes; layer 3 would miss the floor without them.
    mixed = ProfilePoint(MIXED, latency_ms=10, recall=0.999)
    global_only = ProfilePoint(GLOBAL, latency_ms=7, recall=0.995)
    wide = ProfilePoint(replace(GLOBAL, group_width=8, candidate_budget=4096), 8, 1.0)
    plan = plan_groupindex([
        LayerProfile(3, 1024, (replace(global_only, recall=0.9949), mixed)),
        LayerProfile(0, 1024, (mixed, wide, global_only)),
    ], expected_layers=[0, 3])
    assert list(plan.layers) == [0, 3]
    assert plan.for_layer(0) == global_only
    assert plan.for_layer(3) == mixed
    assert plan.total_latency_ms == 17
    assert plan.worst_layer_recall == 0.995
    with pytest.raises(TypeError):
        plan.layers[0] = mixed

    global_probe = Mock(return_value="global candidates")
    local_probe = Mock(return_value="local candidates")
    assert plan.run_layer_probes(0, global_probe, local_probe) == ("global candidates", None)
    global_probe.assert_called_once_with(GLOBAL)
    local_probe.assert_not_called()
    assert plan.run_layer_probes(3, global_probe, local_probe) == ("global candidates", "local candidates")
    global_probe.assert_called_with(MIXED)
    local_probe.assert_called_once_with(MIXED)
    with pytest.raises(PlanningError, match="not in the qualified plan"):
        plan.run_layer_probes(2, global_probe, local_probe)
    assert (global_probe.call_count, local_probe.call_count) == (2, 1)


def test_uses_measured_cost_not_probe_count_and_honors_a_stricter_floor():
    mixed = ProfilePoint(MIXED, 5, 1.0)
    global_slower = ProfilePoint(GLOBAL, 6, 1.0)
    global_less_accurate = ProfilePoint(replace(GLOBAL, global_probes=4), 4, 0.997)
    profile = LayerProfile(0, 1024, (global_slower, mixed, global_less_accurate), recall_floor=0.999)
    assert plan_groupindex([profile], expected_layers=[0]).for_layer(0) == mixed


def test_equal_latency_prefers_no_local_dispatch_and_is_order_independent():
    mixed = ProfilePoint(MIXED, 1, 1.0)
    global_only = ProfilePoint(GLOBAL, 1, 0.995)
    for points in [(mixed, global_only), (global_only, mixed)]:
        assert plan_groupindex([LayerProfile(0, 1024, points)], expected_layers=[0]).for_layer(0) == global_only


def test_a_high_average_cannot_hide_one_layer_below_the_recall_floor():
    perfect = ProfilePoint(MIXED, 5, 1.0)
    subfloor = replace(perfect, recall=0.9949)
    with pytest.raises(PlanningError, match="layer 7 has no measured candidate"):
        plan_groupindex([LayerProfile(0, 1024, (perfect,)), LayerProfile(7, 1024, (subfloor,))],
                        expected_layers=[0, 7])


@pytest.mark.parametrize("bad", [-0.001, float("nan"), float("inf"), -float("inf"), True, "1", 10**400],
                         ids=["negative", "nan", "inf", "negative-inf", "bool", "string", "huge-int"])
def test_bad_latencies_fail_closed_even_on_candidates_below_the_recall_floor(bad):
    with pytest.raises(PlanningError, match="layer 2 candidate 1 latency_ms"):
        plan_groupindex([LayerProfile(2, 1024, (ProfilePoint(MIXED, 1, 1), ProfilePoint(GLOBAL, bad, 0)))],
                        expected_layers=[2])


@pytest.mark.parametrize("bad", [-0.001, 1.001, float("nan"), float("inf"), True, "99.5%"])
def test_bad_recall_cannot_enter_the_candidate_set(bad):
    with pytest.raises(PlanningError, match="layer 0 candidate 0 recall"):
        plan_groupindex([LayerProfile(0, 1024, (ProfilePoint(GLOBAL, 1, bad),))], expected_layers=[0])


@pytest.mark.parametrize(("field", "value"), [
    ("global_probes", 0), ("local_probes", -1), ("local_probes", 1.5),
    ("group_width", False), ("group_width", 0), ("candidate_budget", 1023),
])
def test_invalid_probe_budget_is_rejected(field, value):
    invalid = replace(GLOBAL, **{field: value})
    with pytest.raises(PlanningError, match=field):
        plan_groupindex([LayerProfile(0, 1024, (ProfilePoint(invalid, 0, 1),))], expected_layers=[0])


@pytest.mark.parametrize(("field", "value", "message"), [
    ("layer", -1, "profile layer"), ("layer", True, "profile layer"),
    ("top_k", 0, "top_k"), ("top_k", 1.5, "top_k"),
    ("recall_floor", 0.99, "recall floor"), ("recall_floor", float("nan"), "recall floor"),
    ("points", (), "measured candidate"), ("points", (None,), "probe configuration"),
])
def test_invalid_layer_profile_is_rejected(field, value, message):
    layer = LayerProfile(0, 1024, (ProfilePoint(GLOBAL, 1, 1),))
    with pytest.raises(PlanningError, match=message):
        plan_groupindex([replace(layer, **{field: value})], expected_layers=[0])


def test_exact_layer_and_candidate_coverage_is_required():
    point = ProfilePoint(GLOBAL, 1, 1)
    layer = LayerProfile(0, 1024, (point,))
    for profiles, layers, error in [
        ([], [], "at least one sparse layer"), ([layer], [True], "expected layer"),
        ([layer], [0, 0], "duplicate expected layer"), ([layer], [0, 1], "missing profiles"),
        ([layer], [1], "unexpected profile"), ([layer, layer], [0], "duplicate profile"),
        ([replace(layer, points=(point, point))], [0], "repeats a measured configuration"),
    ]:
        with pytest.raises(PlanningError, match=error):
            plan_groupindex(profiles, expected_layers=layers)


def test_nonrepresentable_total_is_refused():
    point = ProfilePoint(GLOBAL, 1e308, 1)
    with pytest.raises(PlanningError, match="total profile latency"):
        plan_groupindex([LayerProfile(0, 1024, (point,)), LayerProfile(1, 1024, (point,))],
                        expected_layers=[0, 1])
