# SPDX-License-Identifier: MIT
"""Phase admission works without an accelerator or an MLX installation."""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from omarchy_mlx.ane_prefill import PhaseGate


class PhaseGateTest(unittest.TestCase):
    def setUp(self):
        self.gate = PhaseGate()

    def check_admission(self, expected, tokens=4096):
        with self.gate.prefill(tokens) as admitted:
            self.assertIs(admitted, expected)

    def test_prompt_window_is_inclusive(self):
        for tokens in (0, 1, 2047, 8193, 32768):
            self.check_admission(False, tokens)
        for tokens in (2048, 2049, 4096, 8191, 8192):
            self.check_admission(True, tokens)

    def test_no_worker_queue_and_no_release_by_an_unadmitted_caller(self):
        with self.gate.prefill(2048) as admitted:
            self.assertTrue(admitted)
            self.check_admission(False)
            self.check_admission(False)
        self.check_admission(True)

    def test_only_last_decoder_reopens_admission(self):
        with self.gate.decode():
            with self.gate.decode():
                self.check_admission(False)
            self.check_admission(False)
        self.check_admission(True)

    def test_exception_and_cancellation_release_their_reservations(self):
        for phase in (self.gate.prefill(2048), self.gate.decode()):
            with self.assertRaises(GeneratorExit), phase:
                raise GeneratorExit
            self.check_admission(True)

    def test_decode_waits_for_completion_then_blocks_other_threads(self):
        submitted = threading.Event()
        finish = threading.Event()
        decoding = threading.Event()
        release = threading.Event()
        order = []

        def submit():
            with self.gate.prefill(4096) as admitted:
                self.assertTrue(admitted)
                submitted.set()
                self.assertTrue(finish.wait(5))
                order.append("completion")

        def decode():
            with self.gate.decode():
                order.append("decode")
                decoding.set()
                self.assertTrue(release.wait(5))

        with ThreadPoolExecutor(2) as executor:
            job = executor.submit(submit)
            self.assertTrue(submitted.wait(5))
            generation = executor.submit(decode)
            try:
                self.assertFalse(decoding.wait(0.05))
                finish.set()
                job.result(timeout=5)
                self.assertTrue(decoding.wait(5))
                self.check_admission(False)
            finally:
                finish.set()
                release.set()
            generation.result(timeout=5)
        self.assertEqual(order, ["completion", "decode"])
        self.check_admission(True)
