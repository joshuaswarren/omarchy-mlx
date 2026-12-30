# SPDX-License-Identifier: MIT
"""Opt-in row split for a qualified token-local projection on Apple silicon.

A resident worker owns a compiled copy of one frozen, bias-free FP16 linear.
Its physical input and output are contiguous (tile_rows, features) tensors.
The caller must qualify those weights and the tile size before opting in.
All participating requests on the device share the same gate.
"""

from contextlib import contextmanager
from threading import Condition


class PhaseGate:
    """Allow one synchronous worker call and give waiting decoders priority."""

    def __init__(self):
        self._changed = Condition()
        self._busy = False
        self._decoders = 0

    @contextmanager
    def prefill(self, prompt_tokens):
        """Use the original prompt length, not the current chunk or batch size."""
        with self._changed:
            admitted = 2048 <= prompt_tokens <= 8192 and not self._decoders and not self._busy
            if admitted:
                self._busy = True
        try:
            yield admitted
        finally:
            if admitted:
                with self._changed:
                    self._busy = False
                    self._changed.notify_all()

    @contextmanager
    def decode(self):
        """Close admission before draining. Keep it closed through the last decoder."""
        with self._changed:
            self._decoders += 1
        try:
            with self._changed:
                self._changed.wait_for(lambda: not self._busy)
            yield
        finally:
            with self._changed:
                self._decoders -= 1


class AnePrefill:
    """Bind a loaded ResidentAneWorker bundle to its original MLX linear."""

    gate = PhaseGate()

    def __init__(self, linear, worker, bundle, tile_rows, input_name="x", output_name="y"):
        if type(tile_rows) is not int or tile_rows <= 0:
            raise ValueError("tile_rows must be a positive integer")
        self.linear = linear
        self._weight = linear.weight
        self.worker = worker
        self.bundle = bundle
        self.tile_rows = tile_rows
        self.input_name = input_name
        self.output_name = output_name

    def _matches(self, linear, x):
        import mlx.core as mx

        return (
            linear is self.linear and linear.weight is self._weight and "bias" not in linear
            and x.ndim == 3 and x.shape[0] == 1 and x.shape[1] > self.tile_rows
            and x.dtype == mx.float16 and linear.weight.dtype == mx.float16
        )

    def project(self, linear, x, prompt_tokens):
        """Run one independent ANE prefix alongside the GPU suffix. Never queue a second tile."""
        if not self._matches(linear, x):
            return linear(x)
        with self.gate.prefill(prompt_tokens) as admitted:
            if not admitted:
                return linear(x)
            import mlx.core as mx
            import numpy as np

            prefix = mx.contiguous(x[0, :self.tile_rows])
            mx.eval(prefix)
            suffix = linear(x[:, self.tile_rows:])
            mx.async_eval(suffix)
            result = self.worker.submit(
                self.bundle, "prefill", {self.input_name: memoryview(np.asarray(prefix))}, [self.output_name]
            )
            payload = result[self.output_name]
            expected = self.tile_rows * suffix.shape[-1] * np.dtype(np.float16).itemsize
            if len(payload) != expected:
                raise ValueError(f"{self.bundle}: expected {expected} output bytes, got {len(payload)}")
            head = np.frombuffer(payload, dtype=np.float16).reshape(1, self.tile_rows, suffix.shape[-1])
            return mx.concatenate([mx.array(head), suffix], axis=1)
