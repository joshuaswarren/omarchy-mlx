# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""GroupIndex-style per-layer specialization for a DoSA++ probe executor.

Each candidate is one measured configuration on the target runtime. Use the
full indexer latency (probing, scan, and refinement) and recall against the
same reference top-k on representative queries. Keep model, backend, and
workload fixed within one planning call. The planner neither interpolates
missing measurements nor infers recall from probe counts.

The calling executor owns the existing DoSA++ kernels. It can use the
selected group width and candidate budget for the joint scan and refinement,
and ``run_layer_probes`` to omit local work when a zero-local plan qualifies.
No existing attention route is changed without an explicit plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Iterable, Mapping, TypeVar

MIN_RECALL = 0.995
_Result = TypeVar("_Result")


class PlanningError(ValueError):
    """The measurements cannot qualify a plan for the requested layers."""


@dataclass(frozen=True)
class ProbeConfig:
    global_probes: int
    local_probes: int
    group_width: int
    candidate_budget: int


@dataclass(frozen=True)
class ProfilePoint:
    probes: ProbeConfig
    latency_ms: float
    recall: float


@dataclass(frozen=True)
class LayerProfile:
    layer: int
    top_k: int
    points: tuple[ProfilePoint, ...]
    recall_floor: float = MIN_RECALL


@dataclass(frozen=True)
class GroupIndexPlan:
    layers: Mapping[int, ProfilePoint]
    total_latency_ms: float
    worst_layer_recall: float

    def for_layer(self, layer: int) -> ProfilePoint:
        _integer(layer, "layer", minimum=0)
        try:
            return self.layers[layer]
        except KeyError:
            raise PlanningError(f"layer {layer} is not in the qualified plan") from None

    def run_layer_probes(
        self,
        layer: int,
        global_probe: Callable[[ProbeConfig], _Result],
        local_probe: Callable[[ProbeConfig], _Result],
    ) -> tuple[_Result, _Result | None]:
        """Run the selected probes only; an absent local result is ``None``."""
        config = self.for_layer(layer).probes
        global_result = global_probe(config)
        local_result = local_probe(config) if config.local_probes else None
        return global_result, local_result


def _integer(value: int, name: str, *, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise PlanningError(f"{name} must be an integer >= {minimum}")


def _finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PlanningError(f"{name} must be a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise PlanningError(f"{name} must be a finite number")


def _candidate_key(point: ProfilePoint) -> tuple:
    config = point.probes
    # Measured latency wins. If it ties, omit local work when qualified,
    # then favor higher recall. Remaining ties are independent of input order.
    return (point.latency_ms, config.local_probes != 0, -point.recall,
            config.global_probes + config.local_probes, config.group_width,
            config.candidate_budget, config.global_probes, config.local_probes)


def _pick(profile: LayerProfile) -> ProfilePoint:
    where = f"layer {profile.layer}"
    _integer(profile.top_k, f"{where} top_k", minimum=1)
    _finite(profile.recall_floor, f"{where} recall floor")
    if not MIN_RECALL <= profile.recall_floor <= 1:
        raise PlanningError(f"{where} recall floor must be in [{MIN_RECALL}, 1]")
    if not isinstance(profile.points, (tuple, list)) or not profile.points:
        raise PlanningError(f"{where} needs at least one measured candidate")
    seen = set()
    eligible = []
    for index, point in enumerate(profile.points):
        name = f"{where} candidate {index}"
        if not isinstance(point, ProfilePoint) or not isinstance(point.probes, ProbeConfig):
            raise PlanningError(f"{name} must provide a probe configuration and measurements")
        config = point.probes
        _integer(config.global_probes, f"{name} global_probes", minimum=1)
        _integer(config.local_probes, f"{name} local_probes", minimum=0)
        _integer(config.group_width, f"{name} group_width", minimum=1)
        _integer(config.candidate_budget, f"{name} candidate_budget", minimum=profile.top_k)
        if config in seen:
            raise PlanningError(f"{name} repeats a measured configuration")
        seen.add(config)
        _finite(point.latency_ms, f"{name} latency_ms")
        if point.latency_ms < 0:
            raise PlanningError(f"{name} latency_ms must be nonnegative")
        _finite(point.recall, f"{name} recall")
        if not 0 <= point.recall <= 1:
            raise PlanningError(f"{name} recall must be in [0, 1]")
        if point.recall >= profile.recall_floor:
            eligible.append(point)
    if not eligible:
        raise PlanningError(f"{where} has no measured candidate meeting recall {profile.recall_floor}")
    return min(eligible, key=_candidate_key)


def plan_groupindex(
    profiles: Iterable[LayerProfile], *, expected_layers: Iterable[int],
) -> GroupIndexPlan:
    """Choose the fastest qualified measured point independently for every sparse layer.

    ``expected_layers`` comes from the model, not the measurements. It can
    be noncontiguous, but coverage must be exact: an incomplete profile must
    not quietly turn into a partial plan or a fixed-ratio fallback.
    """
    required = set()
    for layer in expected_layers:
        _integer(layer, "expected layer", minimum=0)
        if layer in required:
            raise PlanningError(f"duplicate expected layer {layer}")
        required.add(layer)
    if not required:
        raise PlanningError("expected_layers must name at least one sparse layer")

    selected = {}
    for profile in profiles:
        if not isinstance(profile, LayerProfile):
            raise PlanningError("each layer profile must be a LayerProfile")
        layer = profile.layer
        _integer(layer, "profile layer", minimum=0)
        if layer not in required:
            raise PlanningError(f"unexpected profile for layer {layer}")
        if layer in selected:
            raise PlanningError(f"duplicate profile for layer {layer}")
        selected[layer] = _pick(profile)
    missing = required - selected.keys()
    if missing:
        raise PlanningError(f"missing profiles for layers {sorted(missing)}")
    ordered = dict(sorted(selected.items()))
    try:
        total = math.fsum(point.latency_ms for point in ordered.values())
    except OverflowError as error:
        raise PlanningError("total profile latency is not representable") from error
    return GroupIndexPlan(MappingProxyType(ordered), total,
                          min(point.recall for point in ordered.values()))
