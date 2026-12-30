# SPDX-License-Identifier: MIT
# Copyright 2026 Joshua Warren

from typing import Callable, Union

import mlx.core as mx
from mlx.utils import tree_map

from mlx.optimizers.optimizers import Optimizer


class M2Optimizer(Optimizer):
    """Momentum-of-Momentum (M2) wrapper around any MLX optimizer.

    Clean-room implementation of the constant-parameter, single-loop
    (``N_t = 1``) form of Algorithm 1 in Jiang et al., "Optimizers through
    the Lens of Fixed-Point Iterations" (arXiv:2612.29715). Each outer
    step runs the inner optimizer for one step to form the fixed-point
    residual ``Delta_t = x_t - T_t(x_t)``, accumulates it into a momentum
    buffer ``m_t``, and applies the second-order update
    ``x_{t+1} = x_t - (m_t + nu (m_t - m_{t-1}))``. The inner optimizer
    keeps its own state (moments, step counter, schedules), so the wrapper
    composes with SGD, Adam, RMSProp, and friends unchanged.

    Args:
        optimizer (Optimizer): The inner optimizer ``T_t``.
        lambda_ (float or callable): ``lambda_t`` coefficient on ``Delta_t``.
        omega (float or callable): ``omega_t`` momentum coefficient.
        nu (float or callable): ``nu_t`` second-order (momentum-of-momentum)
            coefficient; may exceed 1.

    The Polyak-Nesterov KM parameters ``mu_t`` are recovered through
    ``nu_t = (omega_t - (1 - lambda_t) mu_t) / lambda_t`` and never appear
    explicitly. Constant ``(lambda, omega, nu)`` recovers the classical
    momentum forms of Table 1 in the paper; ``lambda_=1, omega=0, nu=0``
    degenerates exactly to the inner optimizer.

    State: one extra buffer ``m`` per parameter leaf, plus the shared
    ``step`` counter. Callables receive the current step index.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        lambda_: Union[float, Callable[[int], float]] = 0.5,
        omega: Union[float, Callable[[int], float]] = 0.5,
        nu: Union[float, Callable[[int], float]] = 1.0,
    ):
        super().__init__()
        self.optimizer = optimizer
        self.lambda_ = lambda_
        self.omega = omega
        self.nu = nu

    def init_single(self, parameter: mx.array, state: dict):
        state["m"] = mx.zeros_like(parameter)

    def _resolve(self, param, step: int):
        return param(step) if callable(param) else param

    def apply_gradients(self, gradients: dict, parameters: dict):
        """Apply one M2 outer step and return the updated parameters.

        The inner optimizer's ``apply_gradients`` is invoked exactly once,
        so its state advances once per outer step (``N_t = 1``). The
        returned tree has the same structure as ``gradients``.
        """
        if not self._initialized:
            self.init(gradients)

        step = int(self.step)
        first = step == 0
        lam = self._resolve(self.lambda_, step)
        om = self._resolve(self.omega, step)
        nu = self._resolve(self.nu, step)
        self.state["step"] = self.step + 1

        inner_updated = self.optimizer.apply_gradients(gradients, parameters)

        def leaf(inner_param, parameter, state):
            delta = parameter - inner_param
            m_prev = delta if first else state["m"]
            m = om * m_prev + lam * delta
            state["m"] = m
            return parameter - (m + nu * (m - m_prev))

        return tree_map(leaf, inner_updated, parameters, self.state)
