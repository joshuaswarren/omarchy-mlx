# SPDX-License-Identifier: MIT
# Copyright 2026 Joshua Warren
"""M2Optimizer parity and convergence tests.

Reference: Jiang et al., "Optimizers through the Lens of Fixed-Point
Iterations" (arXiv:2612.29715), Algorithm 1 in the constant-parameter,
single-loop (N_t = 1) form:

    T_t(x_t) = InnerOptimizer(x_t, 1)
    Delta_t  = x_t - T_t(x_t)
    m_t      = omega * m_{t-1} + lambda_ * Delta_t     (m_{-1} = Delta_0)
    x_{t+1}  = x_t - (m_t + nu * (m_t - m_{t-1}))
"""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.random.seed(0)
import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
from mlx.optimizers.m2 import M2Optimizer  # noqa: E402
from mlx.utils import tree_flatten, tree_map  # noqa: E402


def _as_np(tree):
    return tree_map(lambda x: np.array(x, copy=True), tree)


def _as_mx(tree):
    return tree_map(lambda x: mx.array(x), tree)


def _inner_deltas(inner, params, grads_seq):
    """Run the inner optimizer alone and record Delta_t = x_t - T_t(x_t)."""
    params = _as_mx(_as_np(params))
    deltas = []
    for g in grads_seq:
        updated = inner.apply_gradients(g, params)
        deltas.append(
            tree_map(lambda p, u: p - u, params, updated)
        )
        params = updated
    mx.eval(params)
    return deltas


def _reference_m2(x0, deltas, lam, om, nu):
    """Numpy reference for Algorithm 1 with constant parameters."""
    x = _as_np(x0)
    m = {k: None for k in x}
    for d in deltas:
        d = _as_np(d)
        for k in x:
            delta = d[k]
            m_prev = delta if m[k] is None else m[k]
            m[k] = om * m_prev + lam * delta
            x[k] = x[k] - (m[k] + nu * (m[k] - m_prev))
    return x


def _check_close(actual, expected, rtol=1e-5, atol=1e-6):
    for k in expected:
        np.testing.assert_allclose(
            np.array(actual[k]), expected[k], rtol=rtol, atol=atol
        )


def _toy_params(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "w": mx.array(rng.standard_normal((3, 4), dtype=np.float32)),
        "b": mx.array(rng.standard_normal((4,), dtype=np.float32)),
    }


def _toy_grads(seed=1, steps=10):
    rng = np.random.default_rng(seed)
    return [
        {
            "w": mx.array(rng.standard_normal((3, 4), dtype=np.float32)),
            "b": mx.array(rng.standard_normal((4,), dtype=np.float32)),
        }
        for _ in range(steps)
    ]


class TestParity:
    @pytest.mark.parametrize(
        "inner_factory,lam,om,nu",
        [
            # lambda_=1, omega=0, nu=0 degenerates to the inner optimizer.
            (lambda: optim.SGD(learning_rate=0.05), 1.0, 0.0, 0.0),
            # Generic constant Polyak-Nesterov KM triple.
            (lambda: optim.SGD(learning_rate=0.05), 0.3, 0.8, 1.7),
            # QHM-like point: lambda = 1 - beta, omega = beta.
            (lambda: optim.SGD(learning_rate=0.05, momentum=0.9), 0.1, 0.9, 2.0),
            # Stateful inner optimizer: Adam moments advance once per step.
            (
                lambda: optim.Adam(learning_rate=0.01, betas=(0.9, 0.999)),
                0.024,
                0.99,
                4.65,
            ),
        ],
    )
    def test_trajectory_matches_reference(self, inner_factory, lam, om, nu):
        x0 = _toy_params()
        grads_seq = _toy_grads(steps=10)

        deltas = _inner_deltas(inner_factory(), x0, grads_seq)
        expected = _reference_m2(x0, deltas, lam, om, nu)

        opt = M2Optimizer(inner_factory(), lambda_=lam, omega=om, nu=nu)
        params = _as_mx(_as_np(x0))
        for g in grads_seq:
            params = opt.apply_gradients(g, params)
        mx.eval(params)

        _check_close(params, expected)

    def test_degenerate_recovers_inner_optimizer(self):
        x0 = _toy_params()
        grads_seq = _toy_grads(steps=8)

        inner = optim.SGD(learning_rate=0.1)
        reference = _as_mx(_as_np(x0))
        for g in grads_seq:
            reference = inner.apply_gradients(g, reference)

        opt = M2Optimizer(
            optim.SGD(learning_rate=0.1), lambda_=1.0, omega=0.0, nu=0.0
        )
        params = _as_mx(_as_np(x0))
        for g in grads_seq:
            params = opt.apply_gradients(g, params)
        mx.eval(params, reference)

        _check_close(params, _as_np(reference), rtol=1e-6, atol=1e-7)

    def test_callable_parameters(self):
        x0 = _toy_params()
        grads_seq = _toy_grads(steps=6)
        deltas = _inner_deltas(optim.SGD(learning_rate=0.05), x0, grads_seq)

        # Constant callables must reproduce the float-parameter trajectory.
        opt = M2Optimizer(
            optim.SGD(learning_rate=0.05),
            lambda_=lambda t: 0.3,
            omega=lambda t: 0.8,
            nu=lambda t: 1.7,
        )
        params = _as_mx(_as_np(x0))
        for g in grads_seq:
            params = opt.apply_gradients(g, params)
        expected = _reference_m2(x0, deltas, 0.3, 0.8, 1.7)
        _check_close(params, expected)


class TestState:
    def test_single_extra_buffer_and_step_count(self):
        model = nn.Linear(8, 4)
        inner = optim.Adam(learning_rate=0.001)
        opt = M2Optimizer(inner, lambda_=0.1, omega=0.9, nu=1.5)

        params = model.trainable_parameters()
        grads = tree_map(lambda p: mx.random.normal(p.shape), params)
        for _ in range(5):
            opt.update(model, grads)

        flat_state = dict(tree_flatten(opt.state))
        param_paths = [k for k, _ in tree_flatten(grads)]
        assert set(flat_state) == {"step"} | {k + ".m" for k in param_paths}
        for k in param_paths:
            assert isinstance(flat_state[k + ".m"], mx.array)
        assert int(opt.step) == 5
        # The inner optimizer advanced exactly once per outer step.
        assert int(inner.step) == 5

    def test_state_survives_init(self):
        opt = M2Optimizer(optim.SGD(learning_rate=0.1), lambda_=0.5, omega=0.5, nu=1.0)
        model = nn.Linear(4, 4)
        params = model.trainable_parameters()
        opt.init(params)
        flat = dict(tree_flatten(opt.state))
        param_paths = [k for k, _ in tree_flatten(params)]
        assert set(flat) == {"step"} | {k + ".m" for k in param_paths}
        for k in param_paths:
            assert isinstance(flat[k + ".m"], mx.array)


class TestConvergence:
    def _quadratic_step_data(self, seed=0, steps=300):
        rng = np.random.default_rng(seed)
        x = mx.array(rng.standard_normal((16, 8), dtype=np.float32))
        true_w = mx.array(rng.standard_normal((8, 8), dtype=np.float32))
        y = x @ true_w
        model = nn.Linear(8, 8, bias=False)
        model.update({"weight": mx.zeros((8, 8))})

        def loss_fn(m, x, y):
            return nn.losses.mse_loss(m(x), y)

        loss_and_grad = nn.value_and_grad(model, loss_fn)
        return model, loss_and_grad, x, y

    def _run(self, make_opt, steps=300):
        model, loss_and_grad, x, y = self._quadratic_step_data()
        opt = make_opt()
        losses = []
        for _ in range(steps):
            loss, grads = loss_and_grad(model, x, y)
            opt.update(model, grads)
            losses.append(float(loss))
        return losses[-1]

    def test_m2_rmsprop_beats_inner_on_quadratic(self):
        lr = 0.05
        inner_final = self._run(lambda: optim.RMSprop(learning_rate=lr))
        m2_final = self._run(
            lambda: M2Optimizer(
                optim.RMSprop(learning_rate=lr),
                lambda_=0.1,
                omega=0.95,
                nu=3.0,
            )
        )
        assert m2_final < inner_final
        assert m2_final < 1e-3

    def test_m2_converges_with_sgd_inner(self):
        final = self._run(
            lambda: M2Optimizer(
                optim.SGD(learning_rate=0.05), lambda_=0.5, omega=0.9, nu=1.0
            ),
            steps=500,
        )
        assert final < 1e-3
