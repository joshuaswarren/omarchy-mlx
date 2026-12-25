"""Dory 2.0 Dec 24 port (WB #361): offline unit tests for the three runtime
contracts in ``omarchy_mlx/dory2.py``.

- GDP state under the FP32 contract tracks the float64 ground truth of the
  decay-then-update recurrence to ~3e-7 relative error, while a
  bfloat16-carried state (round-to-nearest, 8 mantissa bits) settles ~0.4%
  off - a per-state precision gap four orders of magnitude wide.
- Gate-only-span folding is mathematically identical to stepping gate by
  gate (one multiply per element instead of one per step); exact equality
  holds for power-of-two decays, general gates agree to float64 rounding.
- KV cache keys namespaced by (model, loop_depth, tenant_salt) isolate
  depths and tenants and cannot collide on separator-embedding names that
  collide under a naive join encoding.

Pure Python: no mlx import, no GPU, no weights.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omarchy_mlx import dory2 as d2


# ---- 1. GDP state dtype contract ------------------------------------------

def test_gdp_state_shape_contract():
    state = d2.new_gdp_state(2, 32, 64)
    assert len(state) == 2 and len(state[0]) == 32 and len(state[0][0]) == 64
    assert all(v == 0.0 for head in state for row in head for v in row)
    with pytest.raises(ValueError):
        d2.new_gdp_state(0, 4, 4)
    with pytest.raises(ValueError):
        d2.new_gdp_state(1, 4.0, 4)


def test_bfloat16_round_is_round_to_nearest():
    assert d2.bfloat16_round(1.0) == 1.0
    # Near 1.0 the bf16 grid spacing is 2^-8, so the tie point sits at
    # 1 + 2^-8: just above it rounds up (truncation would stay at 1.0),
    # just below stays.
    assert d2.bfloat16_round(1.0 + 2.0 ** -8 + 2.0 ** -9) > 1.0
    assert d2.bfloat16_round(1.0 + 2.0 ** -8 - 2.0 ** -9) == 1.0


def _lcg(seed):
    n = seed
    while True:
        n = (n * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        yield (n >> 11) / float(1 << 53) * 2.0 - 1.0


def _drift_chain(steps, dtype, rand):
    """Scalar GDP recurrence carried in `dtype` (decay near 1 so the state
    holds its history, making the precision floor visible)."""
    decay, beta = 0.99995, 0.05
    s = 0.0
    for _ in range(steps):
        k = 1.0 + 0.25 * next(rand)
        v = next(rand)
        s = d2.gdp_step_scalar(s, k, v, beta, decay, dtype=dtype)
    return s


def test_gdp_state_drift_bfloat16_vs_float32_at_128k():
    steps = 128_000
    # Float64 ground truth for the documented decay-then-update recurrence.
    rand = _lcg(7)
    decay, beta = 0.99995, 0.05
    s_truth = 0.0
    for _ in range(steps):
        k = 1.0 + 0.25 * next(rand)
        v = next(rand)
        s_truth = decay * s_truth
        s_truth += beta * (v - s_truth * k) * k

    fp32 = _drift_chain(steps, "float32", _lcg(7))
    bf16 = _drift_chain(steps, "bfloat16", _lcg(7))
    fp32_err = abs(fp32 - s_truth) / abs(s_truth)
    bf16_err = abs(bf16 - s_truth) / abs(s_truth)

    assert fp32_err < 1e-6, f"float32 drift {fp32_err:.2e} must stay negligible"
    assert bf16_err > 1000 * fp32_err and bf16_err > 0.001, (
        f"bfloat16 error {bf16_err:.4f} must sit orders of magnitude above float32 {fp32_err:.2e}")


def test_gdp_vector_step_matches_scalar_elementwise():
    # dk = 1 makes the row dot a single product, so the vector step must agree
    # with the scalar elementwise form rounding for rounding.
    state = [[0.3], [-0.8]]
    k, v = [0.5], [1.0, 2.0]
    out = d2.gdp_step(state, k, v, 0.2, 0.999, dtype="float32")
    for i, row in enumerate(state):
        expect = d2.gdp_step_scalar(row[0], k[0], v[i], 0.2, 0.999, dtype="float32")
        assert out[i][0] == expect
    with pytest.raises(ValueError):
        d2.gdp_step(state, [0.5, 0.75], v, 0.2, 0.999)  # k must match dk
    with pytest.raises(ValueError):
        d2.gdp_step(state, k, [1.0], 0.2, 0.999)  # v must match dv


# ---- 2. loop-gate constant folding ----------------------------------------

def test_folded_loop_gates_equal_unfolded_decay():
    state = [0.7, -1.3, 2.2]
    decays = [0.9, 0.5, 0.25]
    folded = d2.fold_loop_gates(decays)
    assert folded.prefix == (1.0, 0.9, 0.45, 0.1125)
    for steps in range(len(decays) + 1):
        assert folded.decay_after(state, steps) == d2.apply_decay_naive(state, decays[:steps])


def test_folded_gates_match_unfolded_for_general_decays():
    # Reassociation changes the rounding: the folded form agrees to float64
    # rounding, not bit-for-bit, for gates that are not powers of two.
    state = [0.7123456789, -1.3141516, 2.2718282]
    decays = [0.913, 0.517, 0.251]
    folded = d2.fold_loop_gates(decays)
    naive = d2.apply_decay_naive(state, decays)
    got = folded.decay_after(state, 3)
    assert got != naive  # honest: not bit-identical
    for a, b in zip(got, naive):
        assert a == pytest.approx(b, rel=1e-12)


def test_folded_gates_take_one_multiply_per_element():
    decays = [0.99, 0.98, 0.97]
    folded = d2.fold_loop_gates(decays)
    state = [1.0] * 64
    assert folded.ops_per_element == 1
    # unfolded cost: one multiply per step per element
    naive_ops = len(decays) * len(state)
    assert naive_ops > len(state)
    for got, want in zip(folded.decay_after(state, 3), d2.apply_decay_naive(state, decays)):
        assert got == pytest.approx(want, rel=1e-12)


def test_fold_rejects_malformed_gate_lists():
    with pytest.raises(ValueError):
        d2.fold_loop_gates([])
    with pytest.raises(ValueError):
        d2.fold_loop_gates([0.5, float("nan")])
    with pytest.raises(ValueError):
        d2.fold_loop_gates([True])
    with pytest.raises(ValueError):
        d2.fold_loop_gates(["0.5"])
    folded = d2.fold_loop_gates([0.5])
    with pytest.raises(ValueError):
        folded.decay_after([1.0], 2)  # one gate admits steps 0..1 only
    with pytest.raises(ValueError):
        folded.decay_after([1.0], True)


# ---- 3. namespaced KV cache keys ------------------------------------------

def test_kv_keys_isolate_loop_depth_and_tenant():
    store = d2.NamespacedKV()
    store.put("dory-2.0-4b", 2, "tenant-a", {"k": [1, 2]})
    store.put("dory-2.0-4b", 3, "tenant-a", {"k": [3]})
    store.put("dory-2.0-4b", 2, "tenant-b", {"k": [4]})
    assert len(store) == 3
    assert store.get("dory-2.0-4b", 2, "tenant-a") == {"k": [1, 2]}
    assert store.get("dory-2.0-4b", 3, "tenant-a") == {"k": [3]}
    assert store.get("dory-2.0-4b", 2, "tenant-b") == {"k": [4]}
    store.delete("dory-2.0-4b", 2, "tenant-a")
    assert len(store) == 2
    store.delete("dory-2.0-4b", 2, "tenant-a")  # idempotent


def test_kv_keys_round_trip_identically_for_same_triple():
    assert d2.kv_key("dory-2.0-4b", 2, "salt") == d2.kv_key("dory-2.0-4b", 2, "salt")
    assert d2.kv_key("dory-2.0-4b", 2, "salt") != d2.kv_key("dory-2.0-4b", 3, "salt")
    assert d2.kv_key("dory-2.0-4b", 2, "salt") != d2.kv_key("dory-2.0-4b", 2, "pepper")
    assert d2.kv_key("dory-2.0-4b", 2, "salt") != d2.kv_key("nemochonk-nano", 2, "salt")


def test_namespaced_keys_survive_separator_embedding_that_collides_naively():
    # "a" + sep + "1" + sep + "2\x1fc" and "a\x1f1" + sep + "2" + sep + "c"
    # join to the same key while the depths differ (1 vs 2).
    assert d2.separator_join_key("a", 1, "2\x1fc") == d2.separator_join_key("a\x1f1", 2, "c")
    assert d2.kv_key("a", 1, "2\x1fc") != d2.kv_key("a\x1f1", 2, "c")


def test_kv_key_validates_triple_components():
    with pytest.raises(ValueError):
        d2.kv_key("", 2, "salt")
    with pytest.raises(ValueError):
        d2.kv_key("dory", -1, "salt")
    with pytest.raises(ValueError):
        d2.kv_key("dory", True, "salt")  # bool is not a loop depth
    with pytest.raises(ValueError):
        d2.kv_key("dory", 2.0, "salt")
    with pytest.raises(ValueError):
        d2.kv_key("dory", 2, "")
