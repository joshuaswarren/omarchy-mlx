# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Behavioral tests for greedy-head default gating in mlx-lm-greedy-prune patches."""

import ast
import os
import pathlib
import re
import types
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
DEVICE_H = REPO / "overlay" / "mlx" / "backend" / "omarchy" / "device.h"
PATCH_PATHS = (
    REPO / "patches" / "mlx-lm-greedy-prune.patch",
    REPO / "patches" / "mlx-lm-0.32" / "mlx-lm-greedy-prune.patch",
)
BATCH_PATCHER = REPO / "scripts" / "patch-mlx-lm-batch-greedy-head.py"


def _extract_greedy_head_source(patch_path: pathlib.Path) -> str:
    """Return the added _greedy_head function source from hunk 1 of patch_path."""
    lines = patch_path.read_text(encoding="utf-8").splitlines()
    start = lines.index("+def _greedy_head(model):")
    collected = []
    for line in lines[start:]:
        if not line.startswith("+"):
            break
        collected.append(line[1:])
    src = "\n".join(collected).rstrip() + "\n"
    ast.parse(src)
    return src


def _load_batch_head_old() -> str:
    tree = ast.parse(BATCH_PATCHER.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "HEAD_OLD":
                    val = ast.literal_eval(node.value)
                    assert isinstance(val, str)
                    return val
    raise AssertionError("HEAD_OLD not found in patch-mlx-lm-batch-greedy-head.py")


class GreedyPruneDefaultTests(unittest.TestCase):
    def _eval_greedy_head(self, src: str, dev_info_fn, env_val):
        class qwen3_5:  # noqa: N801
            class Model:
                pass

            class TextModel:
                pass

        class FakeFast:
            @staticmethod
            def greedy_quantized_argmax(*_args, **_kwargs):
                return ("tok", "rest")

        class FakeMx:
            fast = FakeFast()
            bfloat16 = "bf16"
            array = object

        if dev_info_fn is not None:
            FakeMx.device_info = staticmethod(dev_info_fn)

        class FakeEmb:
            bits = 4
            group_size = 64
            mode = "affine"
            weight = types.SimpleNamespace(shape=(100, 256))
            scales = object()
            biases = object()
            _greedy_high_bits = object()

            def __contains__(self, key):
                return key == "biases"

            def as_linear(self, _hidden):
                return "logits"

        class TiedTextModel(qwen3_5.TextModel):
            args = types.SimpleNamespace(tie_word_embeddings=True)
            model = types.SimpleNamespace(embed_tokens=FakeEmb())

        prev = os.environ.get("MLX_OMARCHY_NO_GREEDY_PRUNE")
        try:
            if env_val is None:
                os.environ.pop("MLX_OMARCHY_NO_GREEDY_PRUNE", None)
            else:
                os.environ["MLX_OMARCHY_NO_GREEDY_PRUNE"] = env_val
            ns = {
                "mx": FakeMx(),
                "nn": types.SimpleNamespace(QuantizedEmbedding=FakeEmb),
                "qwen3_5": qwen3_5,
            }
            patched = src.replace("from .models import qwen3_5", "")
            exec(patched, ns)
            return ns["_greedy_head"](TiedTextModel())
        finally:
            if prev is None:
                os.environ.pop("MLX_OMARCHY_NO_GREEDY_PRUNE", None)
            else:
                os.environ["MLX_OMARCHY_NO_GREEDY_PRUNE"] = prev

    def test_032_patch_preserves_batch_greedy_head_anchor(self):
        src = _extract_greedy_head_source(PATCH_PATHS[1])
        head_old = _load_batch_head_old()
        self.assertIn(head_old, src)

    def test_g14c_default_and_overrides_on_both_patch_series(self):
        def g14c():
            return {"device_name": "Apple M2 Max (G14C B1)"}

        def g13c():
            return {"device_name": "Apple M1 Max (G13C C0)"}

        def g16g():
            return {"device_name": "Apple M4 (G16G B0)"}

        def g13g():
            return {"device_name": "Apple M1 (G13G B1)"}

        def raises():
            raise RuntimeError("no device info")

        for patch_path in PATCH_PATHS:
            src = _extract_greedy_head_source(patch_path)
            with self.subTest(patch=patch_path.as_posix()):
                self.assertIsNotNone(self._eval_greedy_head(src, g14c, None))
                self.assertIsNotNone(self._eval_greedy_head(src, g14c, ""))
                self.assertIsNone(self._eval_greedy_head(src, g14c, "1"))
                self.assertIsNotNone(self._eval_greedy_head(src, g14c, "0"))

                self.assertIsNotNone(self._eval_greedy_head(src, g13c, None))
                self.assertIsNotNone(self._eval_greedy_head(src, g13c, "0"))
                self.assertIsNone(self._eval_greedy_head(src, g13c, "1"))

                self.assertIsNotNone(self._eval_greedy_head(src, g16g, None))
                self.assertIsNone(self._eval_greedy_head(src, g16g, "1"))

                # M1D-2: G13G defaults off (the greedy head measured a net
                # loss on 2B and 4B decode on the 13-inch); =0 forces on.
                self.assertIsNone(self._eval_greedy_head(src, g13g, None))
                self.assertIsNone(self._eval_greedy_head(src, g13g, "1"))
                self.assertIsNotNone(self._eval_greedy_head(src, g13g, "0"))

                # Missing or failing device_info fails open to enabled behavior.
                self.assertIsNotNone(self._eval_greedy_head(src, None, None))
                self.assertIsNotNone(self._eval_greedy_head(src, raises, None))

    def test_repack_step_covers_rows_in_bounded_chunks(self):
        """The repack loop slices weight rows by the cols-scaled step
        (4M packed words) and covers every row once."""
        for patch_path in PATCH_PATHS:
            src = _extract_greedy_head_source(patch_path)
            for rows, cols in ((5000, 2048), (50000, 256)):
                with self.subTest(patch=patch_path.as_posix(), shape=(rows, cols)):
                    slices = []

                    class _Sink:
                        def __init__(self, shape=None):
                            self._shape = shape

                        def __getattr__(self, name):
                            if name == "shape" and self._shape is not None:
                                return self._shape
                            return lambda *a, **k: self

                        def __call__(self, *a, **k):
                            return self

                        def _bin(self, *_a, **_k):
                            return self

                        __lshift__ = __rlshift__ = __rshift__ = __rrshift__ = _bin
                        __and__ = __rand__ = __add__ = __radd__ = __lt__ = _bin

                        def __getitem__(self, _k):
                            return self

                        def item(self):
                            return True

                    class FakeWeight:
                        def __init__(self, shape):
                            self.shape = shape

                        def __getitem__(self, key):
                            if isinstance(key, slice):
                                slices.append((key.start, key.stop))
                                return _Sink(shape=(key.stop - key.start, self.shape[1]))
                            return _Sink()

                    class FakeFast:
                        @staticmethod
                        def greedy_quantized_argmax(*_a, **_k):
                            return ("tok", "rest")

                    class FakeMx:
                        uint32 = object()
                        bfloat16 = "bf16"
                        fast = FakeFast()
                        arange = staticmethod(lambda *a, **k: _Sink())
                        array = staticmethod(lambda *a, **k: _Sink())
                        abs = staticmethod(lambda *a, **k: _Sink())
                        stack = staticmethod(lambda *a, **k: _Sink())
                        eval = staticmethod(lambda *a, **k: None)
                        logsumexp = staticmethod(lambda *a, **k: _Sink())
                        tanh = staticmethod(lambda *a, **k: _Sink())
                        concatenate = staticmethod(lambda parts, *a, **k: parts)

                    class FakeEmb:
                        bits = 4
                        group_size = 64
                        mode = "affine"
                        weight = FakeWeight((rows, cols))
                        scales = _Sink()
                        biases = _Sink()

                        def __contains__(self, key):
                            return key == "biases"

                        def as_linear(self, _hidden):
                            return _Sink()

                    class qwen3_5:  # noqa: N801
                        class TextModel:
                            pass

                    class TiedTextModel(qwen3_5.TextModel):
                        args = types.SimpleNamespace(tie_word_embeddings=True)
                        model = types.SimpleNamespace(embed_tokens=FakeEmb())

                    prev = os.environ.get("MLX_OMARCHY_NO_GREEDY_PRUNE")
                    os.environ.pop("MLX_OMARCHY_NO_GREEDY_PRUNE", None)
                    try:
                        ns = {
                            "mx": FakeMx(),
                            "nn": types.SimpleNamespace(
                                QuantizedLinear=None, QuantizedEmbedding=FakeEmb
                            ),
                            "qwen3_5": qwen3_5,
                        }
                        exec(src.replace("from .models import qwen3_5", ""), ns)
                        ns["_greedy_head"](TiedTextModel())
                    finally:
                        if prev is None:
                            os.environ.pop("MLX_OMARCHY_NO_GREEDY_PRUNE", None)
                        else:
                            os.environ["MLX_OMARCHY_NO_GREEDY_PRUNE"] = prev

                    step = max(4096, 4 * 1024 * 1024 // cols)
                    expected = []
                    r = 0
                    while r < rows:
                        expected.append((r, r + step))
                        r += step
                    self.assertEqual(slices, expected)
                    self.assertIsNotNone(
                        TiedTextModel.model.embed_tokens._greedy_high_bits
                    )

    def test_repack_prefers_backend_primitive_when_available(self):
        """When mx.fast.greedy_high_bits exists the repack defers to it —
        no chunk slicing, one call with the 4-bit/64-group contract."""
        for patch_path in PATCH_PATHS:
            src = _extract_greedy_head_source(patch_path)
            for rows, cols in ((50000, 256),):
                with self.subTest(patch=patch_path.as_posix(), shape=(rows, cols)):
                    slices = []
                    calls = []
                    marker = object()

                    class _Sink:
                        def __getattr__(self, name):
                            return lambda *a, **k: self

                        def __call__(self, *a, **k):
                            return self

                        def _bin(self, *_a, **_k):
                            return self

                        __lshift__ = __rlshift__ = __rshift__ = __rrshift__ = _bin
                        __and__ = __rand__ = __add__ = __radd__ = __lt__ = _bin

                        def __getitem__(self, _k):
                            return self

                        def item(self):
                            return True

                    class FakeWeight:
                        def __init__(self, shape):
                            self.shape = shape

                        def __getitem__(self, key):
                            if isinstance(key, slice):
                                slices.append((key.start, key.stop))
                            return _Sink()

                    class FakeFast:
                        @staticmethod
                        def greedy_quantized_argmax(*_a, **_k):
                            return ("tok", "rest")

                        @staticmethod
                        def greedy_high_bits(w, **kwargs):
                            calls.append((w, kwargs))
                            return marker

                    class FakeMx:
                        uint32 = object()
                        bfloat16 = "bf16"
                        fast = FakeFast()
                        arange = staticmethod(lambda *a, **k: _Sink())
                        array = staticmethod(lambda *a, **k: _Sink())
                        abs = staticmethod(lambda *a, **k: _Sink())
                        stack = staticmethod(lambda *a, **k: _Sink())
                        eval = staticmethod(lambda *a, **k: None)
                        logsumexp = staticmethod(lambda *a, **k: _Sink())
                        tanh = staticmethod(lambda *a, **k: _Sink())
                        concatenate = staticmethod(lambda parts, *a, **k: parts)

                    class FakeEmb:
                        bits = 4
                        group_size = 64
                        mode = "affine"
                        weight = FakeWeight((rows, cols))
                        scales = _Sink()
                        biases = _Sink()

                        def __contains__(self, key):
                            return key == "biases"

                        def as_linear(self, _hidden):
                            return _Sink()

                    class qwen3_5:  # noqa: N801
                        class TextModel:
                            pass

                    class TiedTextModel(qwen3_5.TextModel):
                        args = types.SimpleNamespace(tie_word_embeddings=True)
                        model = types.SimpleNamespace(embed_tokens=FakeEmb())

                    prev = os.environ.get("MLX_OMARCHY_NO_GREEDY_PRUNE")
                    os.environ.pop("MLX_OMARCHY_NO_GREEDY_PRUNE", None)
                    try:
                        ns = {
                            "mx": FakeMx(),
                            "nn": types.SimpleNamespace(
                                QuantizedLinear=None, QuantizedEmbedding=FakeEmb
                            ),
                            "qwen3_5": qwen3_5,
                        }
                        exec(src.replace("from .models import qwen3_5", ""), ns)
                        ns["_greedy_head"](TiedTextModel())
                    finally:
                        if prev is None:
                            os.environ.pop("MLX_OMARCHY_NO_GREEDY_PRUNE", None)
                        else:
                            os.environ["MLX_OMARCHY_NO_GREEDY_PRUNE"] = prev

                    self.assertEqual(
                        calls,
                        [
                            (
                                TiedTextModel.model.embed_tokens.weight,
                                {"group_size": 64, "bits": 4},
                            )
                        ],
                    )
                    self.assertEqual(slices, [])
                    self.assertIs(
                        TiedTextModel.model.embed_tokens._greedy_high_bits,
                        marker,
                    )

    def test_031_word_route_skips_k2048_token_sync_on_word_default_parts(self):
        src = _extract_greedy_head_source(PATCH_PATHS[0])
        sentinel_syncs = []

        class FakeToken:
            def __int__(self):
                sentinel_syncs.append(1)
                return 0

        class FakeLogits:
            def __sub__(self, _other):
                return self

            def squeeze(self, _axis):
                return self

        class qwen3_5:  # noqa: N801
            class TextModel:
                pass

        class FakeFast:
            @staticmethod
            def greedy_quantized_argmax(*_args, **_kwargs):
                return (FakeToken(), "rest")

        class FakeEmb:
            bits = 4
            group_size = 64
            mode = "affine"
            weight = types.SimpleNamespace(shape=(100, 256))
            scales = object()
            biases = object()
            _greedy_high_bits = object()

            def __contains__(self, key):
                return key == "biases"

            def as_linear(self, _hidden):
                return FakeLogits()

        class TiedTextModel(qwen3_5.TextModel):
            args = types.SimpleNamespace(tie_word_embeddings=True)
            model = types.SimpleNamespace(embed_tokens=FakeEmb())

        def run_case(dev_name, gw_env, ngp_env=None):
            sentinel_syncs.clear()
            prev_np = os.environ.get("MLX_OMARCHY_NO_GREEDY_PRUNE")
            prev_gw = os.environ.get("MLX_OMARCHY_GREEDY_WORD")
            try:
                if ngp_env is None:
                    os.environ.pop("MLX_OMARCHY_NO_GREEDY_PRUNE", None)
                else:
                    os.environ["MLX_OMARCHY_NO_GREEDY_PRUNE"] = ngp_env
                if gw_env is None:
                    os.environ.pop("MLX_OMARCHY_GREEDY_WORD", None)
                else:
                    os.environ["MLX_OMARCHY_GREEDY_WORD"] = gw_env

                class FakeMx:
                    fast = FakeFast()
                    bfloat16 = "bf16"
                    array = object

                    @staticmethod
                    def device_info():
                        return {"device_name": dev_name}

                    @staticmethod
                    def logsumexp(_x, **_kw):
                        return FakeLogits()

                    @staticmethod
                    def argmax(_x):
                        return 0

                ns = {
                    "mx": FakeMx(),
                    "nn": types.SimpleNamespace(QuantizedEmbedding=FakeEmb),
                    "qwen3_5": qwen3_5,
                }
                exec(src.replace("from .models import qwen3_5", ""), ns)
                head = ns["_greedy_head"](TiedTextModel())
                head(types.SimpleNamespace(shape=(1, 2048)))
                return len(sentinel_syncs)
            finally:
                if prev_np is None:
                    os.environ.pop("MLX_OMARCHY_NO_GREEDY_PRUNE", None)
                else:
                    os.environ["MLX_OMARCHY_NO_GREEDY_PRUNE"] = prev_np
                if prev_gw is None:
                    os.environ.pop("MLX_OMARCHY_GREEDY_WORD", None)
                else:
                    os.environ["MLX_OMARCHY_GREEDY_WORD"] = prev_gw

        # G14C default uses the 3-dispatch word route: no per-token int(token) sync.
        self.assertEqual(run_case("Apple M2 Max (G14C B1)", None), 0)
        # Explicit MLX_OMARCHY_GREEDY_WORD=0 restores the staged route and its sync.
        self.assertEqual(run_case("Apple M2 Max (G14C B1)", "0"), 1)
        # G13G word route: with M1D-2 the part defaults the head off, so the
        # word-route cases force it on with MLX_OMARCHY_NO_GREEDY_PRUNE=0.
        self.assertEqual(run_case("Apple M1 (G13G B1)", None, "0"), 0)
        self.assertEqual(run_case("Apple M1 (G13G B1)", "0", "0"), 1)
        # G13C default uses the 3-dispatch word route: no per-token int(token) sync.
        self.assertEqual(run_case("Apple M1 Max (G13C C0)", None), 0)
        # Explicit MLX_OMARCHY_GREEDY_WORD=0 restores the staged route and its sync.
        self.assertEqual(run_case("Apple M1 Max (G13C C0)", "0"), 1)
        # G16G (Apple M4) was de-admitted from the word route by #2224: the
        # staged route runs by default and the per-token sync is back.
        self.assertEqual(run_case("Apple M4 (G16G B1)", None), 1)
        # Explicit MLX_OMARCHY_GREEDY_WORD=1 skips the sync on any chip.
        self.assertEqual(run_case("Apple M4 (G16G B1)", "1"), 0)

        # Guard against C++/Python drift: every chip token listed in
        # greedy_word_over_staged_part() in device.h must skip the int(token)
        # sync in patches/mlx-lm-greedy-prune.patch by default.
        device_h = DEVICE_H.read_text(encoding="utf-8")
        m = re.search(
            r"greedy_word_over_staged_part\s*\([^)]*\)\s*\{(.*?)\}",
            device_h,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "greedy_word_over_staged_part not found in device.h")
        cpp_chips = re.findall(r'device_name\.find\("([^"]+)"\)', m.group(1))
        self.assertTrue(cpp_chips, "no chip names parsed from greedy_word_over_staged_part")
        for chip in cpp_chips:
            with self.subTest(cpp_chip=chip):
                # the drift cases force the head on (=0) where the part
                # defaults it off (G13G per M1D-2); the default-off behavior
                # is pinned separately in test_g14c_default_and_overrides.
                self.assertEqual(run_case(f"Apple Silicon ({chip} B1)", None, "0"), 0)
                self.assertEqual(run_case(f"Apple Silicon ({chip} B1)", "0", "0"), 1)

    def test_word_route_chip_sets_match_device_h(self):
        # Two-way drift guard: the chip set in the patch's word_route must
        # equal the set in device.h's greedy_word_over_staged_part. The
        # behavior loop above only walks the C++ set, so a stale extra chip
        # in the patch (G16G, left behind by #2224) passed it silently.
        device_h = DEVICE_H.read_text(encoding="utf-8")
        m = re.search(
            r"greedy_word_over_staged_part\s*\([^)]*\)\s*\{(.*?)\}",
            device_h,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "greedy_word_over_staged_part not found in device.h")
        cpp_chips = set(re.findall(r'device_name\.find\("([^"]+)"\)', m.group(1)))
        self.assertTrue(cpp_chips, "no chip names parsed from greedy_word_over_staged_part")

        for patch_path in PATCH_PATHS:
            src = _extract_greedy_head_source(patch_path)
            wm = re.search(r'word_route\s*=.*', src)
            with self.subTest(patch=patch_path.as_posix()):
                if wm is None:
                    # the 0.32 patch series carries no word route at all
                    continue
                patch_chips = set(re.findall(r'"([^"]+)" in dev_name', wm.group(0)))
                self.assertEqual(
                    patch_chips,
                    cpp_chips,
                    f"{patch_path.name} word_route chips drifted from "
                    f"greedy_word_over_staged_part: "
                    f"patch-only={sorted(patch_chips - cpp_chips)}, "
                    f"cpp-only={sorted(cpp_chips - patch_chips)}",
                )


# DH-P6-03b lever-2 follow-up: the greedy head admits the dense tied-4-bit
# class (the dense Qwen3-4B), not just qwen3_5 - the word route is G14C's
# default and the 5-dispatch vocab tail is the lever.


class _DenseText:
    args = types.SimpleNamespace(tie_word_embeddings=True)
    model = types.SimpleNamespace(embed_tokens=None)


class _UntiedText:
    args = types.SimpleNamespace(tie_word_embeddings=False)
    model = types.SimpleNamespace(embed_tokens=None)


class _FakeEmb:
    bits = 4
    group_size = 64
    mode = "affine"
    weight = types.SimpleNamespace(shape=(100, 256))
    scales = object()
    biases = object()
    _greedy_high_bits = object()

    def __contains__(self, key):
        return key == "biases"

    def as_linear(self, _hidden):
        return "logits"


class _FakeFast:
    @staticmethod
    def greedy_quantized_argmax(*_a, **_k):
        return ("tok", "rest")


class _FakeMx:
    fast = _FakeFast()
    bfloat16 = "bf16"
    array = object

    @staticmethod
    def device_info():
        return {"device_name": "Apple M2 Max (G14C B1)"}


def _eval_head_on_model(src, model_obj):
    ns = {
        "mx": _FakeMx(),
        "nn": types.SimpleNamespace(QuantizedEmbedding=_FakeEmb),
        "types": types,
        "os": os,
    }
    patched = src.replace("from .models import qwen3_5", "")
    exec(patched, ns)
    return ns["_greedy_head"](model_obj)


class DenseAdmissionTests(unittest.TestCase):
    def _admitted(self, patch_path, weight_shape1):
        src = _extract_greedy_head_source(patch_path)
        model = _DenseText()
        emb = _FakeEmb()
        emb.weight = types.SimpleNamespace(shape=(100, weight_shape1))
        model.model.embed_tokens = emb
        head = _eval_head_on_model(src, model)
        self.assertIsNotNone(head, "the dense tied-4-bit class must be admitted on G14C")

    def test_main_patch_admits_the_320_packed_dense_class(self):
        self._admitted(PATCH_PATHS[0], 320)

    def test_032_patch_admits_the_320_packed_dense_class(self):
        self._admitted(PATCH_PATHS[1], 320)

    def test_untied_head_is_not_admitted(self):
        src = _extract_greedy_head_source(PATCH_PATHS[0])
        model = _UntiedText()
        model.model.embed_tokens = _FakeEmb()
        head = _eval_head_on_model(src, model)
        self.assertIsNone(head, "an untied head has no greedy-argmax contract")

    def test_model_without_text_body_is_not_admitted(self):
        # mtp_generate_step asks for the head of any target, test stubs included.
        for path in PATCH_PATHS:
            with self.subTest(patch=path.parent.name):
                src = _extract_greedy_head_source(path)
                head = _eval_head_on_model(src, types.SimpleNamespace(lm_head=object()))
                self.assertIsNone(head, "a model without .model and .args has no tied embedding head")


if __name__ == "__main__":
    unittest.main()
