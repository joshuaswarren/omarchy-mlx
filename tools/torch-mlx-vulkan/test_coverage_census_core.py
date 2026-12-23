#!/usr/bin/env python3
"""Unit tests for coverage_census_core.census_families.

The noise regex's `_backward$` rule silently deleted every *_backward op from
the census survivors — including the ones the FAMILIES lists advertise as
lane pieces ("activation backwards", the losses backwards) — so those families
could never print, and lanes reading the census believed backward work absent.
The fix: a family that lists a piece must see it; the regex still governs
UNGROUPED survivors. The pt-f probe censuses select_backward as a lowering
target, so backward ops are in this backend's scope."""
from coverage_census_core import census_families

FAMILIES = [
    ("activation backwards", ["elu_backward", "sigmoid_backward"]),
    ("sort", ["sort", "argsort"]),
    ("rnn (likely defer)", ["quantized_lstm", "lstm"]),
]

LOWERED = {"sort", "add"}
ALIAS = {"t", "item"}
ATEN = LOWERED | ALIAS | {
    "elu_backward", "sigmoid_backward",   # family pieces, currently filtered
    "mystery_backward",                    # unlisted backward: noise-filtered
    "cudnn_conv", "sym_size",              # noise
    "lstm", "quantized_lstm",              # rnn family
    "argsort",                             # unlowered family piece
    "leftover_op",                         # in scope, no family claims it
}


def test_family_listed_backward_survives_the_noise_filter():
    _, in_scope, grouped, _ = census_families(
        LOWERED, ATEN, FAMILIES, ALIAS)
    assert "elu_backward" in in_scope
    assert ("activation backwards", ["elu_backward", "sigmoid_backward"]) in grouped


def test_unlisted_backward_is_still_noise_filtered():
    _, in_scope, _, rest = census_families(LOWERED, ATEN, FAMILIES, ALIAS)
    assert "mystery_backward" not in in_scope and "mystery_backward" not in rest


def test_lowered_and_alias_names_do_not_reappear():
    missing, _, grouped, _ = census_families(
        LOWERED, ATEN, FAMILIES, ALIAS)
    assert "sort" not in missing and "t" not in missing and "item" not in missing
    assert all("sort" not in ops for _, ops in grouped)


def test_quantized_family_member_is_visible_but_flagged_by_its_family():
    # quantized_lstm is out of general scope, yet the family lists it: what
    # the queue enumerates, the census shows
    _, in_scope, grouped, _ = census_families(LOWERED, ATEN, FAMILIES, ALIAS)
    assert "quantized_lstm" in in_scope
    assert ("rnn (likely defer)", ["quantized_lstm", "lstm"]) in grouped


def test_unclaimed_survivors_land_in_rest():
    _, _, _, rest = census_families(LOWERED, ATEN, FAMILIES, ALIAS)
    assert "leftover_op" in rest and "elu_backward" not in rest


def test_count_keys_stay_consistent():
    missing, in_scope, grouped, rest = census_families(
        LOWERED, ATEN, FAMILIES, ALIAS)
    claimed = {o for _, ops in grouped for o in ops}
    assert set(in_scope) == claimed | set(rest)
    assert set(missing) == set(in_scope) | {
        m for m in missing if m not in in_scope}
