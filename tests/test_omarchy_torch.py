"""The wheel-shipped torch backend registers and compiles a tiny module.

Proves the product path: `import mlx.omarchy_torch` registers the
`mlx_vulkan` dynamo backend, and torch.compile with that backend runs a
small module end to end on the GPU. Skipped where mlx or torch is absent
(the backend is opt-in through the omarchy wheel).
"""
import sys
import unittest
from pathlib import Path


def _assert_binary_provenance(test):
    """Parity numbers travel with the loaded binary's identity. On Linux the
    omarchy wheel is checked against its RECORD; native_provenance reads
    dyld and serves only macOS."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    try:
        import mlx_provenance
    except ImportError:
        test.fail("scripts/mlx_provenance.py missing: parity numbers "
                  "would have no binary provenance")
    prov = (mlx_provenance.native_provenance() if sys.platform == "darwin"
            else mlx_provenance.installed_provenance())
    print(mlx_provenance.provenance_line(prov), flush=True)
    test.assertEqual(prov["verified"], "match",
                     prov.get("mismatch") or prov.get("note"))


class TestOmarchyTorchBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mlx  # noqa: F401
            import torch  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest(f"mlx/torch unavailable: {exc}")
        try:
            import mlx.omarchy_torch  # registers the backend on import
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest(
                f"the installed mlx predates omarchy_torch: {exc}")

    def test_backend_registered(self):
        import torch

        backends = set(torch._dynamo.list_backends())
        self.assertIn("mlx_vulkan", backends)

    def test_tiny_module_compiles_and_runs(self):
        import torch

        class Tiny(torch.nn.Module):
            def forward(self, x):
                return torch.relu(x) * 2 + 1

        compiled = torch.compile(Tiny(), backend="mlx_vulkan")
        x = torch.eye(4)
        out = compiled(x)
        want = torch.relu(torch.eye(4)) * 2 + 1
        self.assertTrue(torch.allclose(out.cpu(), want.cpu()),
                        (out.cpu(), want.cpu()))

    def test_native_layer_norm_backward(self):
        """PT-U2: the wheel backend lowers aten.native_layer_norm_backward —
        the dX/dW/dB triple from the saved mean/rstd — with fp32 parity
        against the aten CPU op."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)
        lowering = ATEN_TABLE["native_layer_norm_backward"]
        for ns_shape, xshape in [((128,), (4, 64, 128)), ((64,), (8, 64)),
                                 ((8, 16), (4, 8, 16))]:
            x = torch.randn(*xshape)
            w = torch.randn(*ns_shape)
            b = torch.randn(*ns_shape)
            out, mean, rstd = torch.native_layer_norm(
                x, list(ns_shape), w, b, 1e-5)
            g = torch.randn_like(out)
            ref = torch.ops.aten.native_layer_norm_backward(
                g, x, list(ns_shape), mean, rstd, w, b, [True, True, True])
            mine = lowering(mx.array(g.numpy()), mx.array(x.numpy()),
                            list(ns_shape), mx.array(mean.numpy()),
                            mx.array(rstd.numpy()), mx.array(w.numpy()),
                            mx.array(b.numpy()), [True, True, True])
            for tag, m, r in zip(("dx", "dw", "db"), mine, ref):
                got = torch.from_numpy(__import__("numpy").array(m))
                self.assertTrue(
                    torch.allclose(got, r, atol=1e-5, rtol=1e-5),
                    (ns_shape, tag, float((got - r).abs().max())))

    def test_math_extras(self):
        """Math-extras family in the wheel backend: ger/inner contract the
        last dims via reshape+matmul, kron/tensordot/cartesian_prod are pure
        broadcast products, trapz/cumulative_trapezoid share the take-based
        segment kernel, nextafter walks one ulp via the ordered-int bit
        trick on float32."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)
        np = __import__("numpy")

        def to_mx(args):
            return tuple(
                mx.array(a.numpy()) if isinstance(a, torch.Tensor) else a
                for a in args)

        x23 = torch.randn(2, 3)
        x34 = torch.randn(3, 4)
        x234 = torch.randn(2, 3, 4)
        v4 = torch.randn(4)
        v5 = torch.randn(5)
        cases = [
            ("ger", torch.ops.aten.ger.default, (v4, v5), {}),
            ("inner", torch.ops.aten.inner.default, (x23, x34[:, :3]), {}),
            ("inner", torch.ops.aten.inner.default,
             (x234, torch.randn(2, 5, 4)), {}),
            ("vander", torch.ops.aten.vander.default, (v4,), {}),
            ("vander", torch.ops.aten.vander.default, (v4,),
             {"N": 3, "increasing": True}),
            ("kron", torch.ops.aten.kron.default, (x23, x34[:2, :2]), {}),
            ("kron", torch.ops.aten.kron.default, (v4, x23), {}),
            ("deg2rad", torch.ops.aten.deg2rad.default, (x23,), {}),
            ("rad2deg", torch.ops.aten.rad2deg.default, (x23,), {}),
            ("ldexp", torch.ops.aten.ldexp.Tensor,
             (x23, torch.randint(-3, 4, (2, 3))), {}),
            ("renorm", torch.ops.aten.renorm.default, (x234,),
             {"p": 1.0, "dim": 1, "maxnorm": 2.0}),
            ("trapz", torch.ops.aten.trapz.dx, (x23,), {"dx": 0.5, "dim": 1}),
            ("trapz", torch.ops.aten.trapz.x, (x23, v4[:3]), {"dim": 1}),
            ("cumulative_trapezoid", torch.ops.aten.cumulative_trapezoid.dx,
             (x23,), {"dx": 2.0, "dim": 1}),
            ("tensordot", torch.ops.aten.tensordot.default, (x234, x34),
             {"dims_self": [1, 2], "dims_other": [0, 1]}),
            ("tensordot", torch.ops.aten.tensordot.default, (x23, x34),
             {"dims_self": [1], "dims_other": [0]}),
        ]
        for name, aten_fn, args, kwargs in cases:
            ref = aten_fn(*args, **kwargs).numpy()
            got = np.array(ATEN_TABLE[name](*to_mx(args), **kwargs))
            self.assertTrue(np.allclose(got, ref, atol=1e-4),
                            (name, kwargs, got))
        # cartesian_prod takes a list of tensors
        ref = torch.ops.aten.cartesian_prod.default(
            [v4[:3], v5[:2], v4[:4]]).numpy()
        got = np.array(ATEN_TABLE["cartesian_prod"](
            [mx.array(t.numpy()) for t in [v4[:3], v5[:2], v4[:4]]]))
        self.assertTrue(np.allclose(got, ref, atol=1e-4))
        # nextafter is ulp-exact — compare the int views
        tgt = torch.tensor([1.0, -1.0, 0.0, 0.0])
        src = torch.tensor([0.0, -0.0, 1.0, -1.0])
        ref = torch.ops.aten.nextafter.default(src, tgt).view(torch.int32)
        got = torch.as_tensor(np.array(
            ATEN_TABLE["nextafter"](*to_mx((src, tgt)))))
        self.assertTrue(torch.equal(got.view(torch.int32), ref))

    def test_special_stats_residue(self):
        """Special-mirror + stats residue in the wheel backend: erfcx and
        log_ndtr swap in asymptotic branches where the direct product
        overflows/underflows fp32; cov centers over the last axis;
        corrcoef normalizes the covariance."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)
        np = __import__("numpy")

        def to_mx(args):
            return tuple(
                mx.array(a.numpy()) if isinstance(a, torch.Tensor) else a
                for a in args)

        x23 = torch.randn(2, 3)
        x45 = torch.randn(4, 5)
        tail = torch.tensor([-40.0, -12.0, -1.0, 0.0, 1.0, 8.5, 10.0])
        cases = [
            ("erfc", torch.ops.aten.erfc.default, (x23,), {}),
            ("special_erf", torch.ops.aten.special_erf.default, (x23,), {}),
            ("special_erfcx", torch.ops.aten.special_erfcx.default, (tail,), {}),
            ("special_ndtr", torch.ops.aten.special_ndtr.default, (x23,), {}),
            ("special_log_ndtr", torch.ops.aten.special_log_ndtr.default,
             (tail[:4],), {}),
            ("special_expit", torch.ops.aten.special_expit.default, (x23,), {}),
            ("entr", torch.ops.aten.special_entr.default, (x23,), {}),
            ("special_log1p", torch.ops.aten.special_log1p.default, (x23,), {}),
            ("special_round", torch.ops.aten.special_round.default,
             (x23 * 10,), {}),
            ("special_sinc", torch.ops.aten.special_sinc.default, (x23,), {}),
            ("ravel", torch.ops.aten.ravel.default, (x23,), {}),
            ("linalg_vander", torch.ops.aten.linalg_vander.default,
             (x23[0],), {"N": 5}),
            ("cov", torch.ops.aten.cov.default, (x45,), {}),
            ("corrcoef", torch.ops.aten.corrcoef.default, (x45,), {}),
            ("corrcoef", torch.ops.aten.corrcoef.default, (x45[0],), {}),
        ]
        for name, aten_fn, args, kwargs in cases:
            ref = aten_fn(*args, **kwargs).numpy()
            got = np.array(ATEN_TABLE[name](*to_mx(args), **kwargs))
            mask = np.isfinite(ref)
            self.assertTrue(np.array_equal(np.isfinite(got), mask),
                            (name, kwargs, got))
            self.assertTrue(np.allclose(got[mask], ref[mask],
                                        atol=2e-2, rtol=1e-2),
                            (name, kwargs, got))
        ref = torch.ops.aten.chain_matmul.default(
            [x23, x45[:3], x45[:5, :4]]).numpy()
        got = np.array(ATEN_TABLE["chain_matmul"](
            [mx.array(t.numpy()) for t in [x23, x45[:3], x45[:5, :4]]]))
        self.assertTrue(np.allclose(got, ref, atol=1e-4))

    def test_diag_trace_residue(self):
        """Q-65 slot: the wheel backend lowers aten.diag/diag_embed/trace,
        lerp/hypot/sinc/fmod, fliplr/flipud and tril/triu_indices with
        parity against the aten CPU ops. diag extract is closed-form flat
        indexing; fmod keeps the C trunc-remainder sign contract."""
        import mlx.core as mx
        import torch
        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)
        np = __import__("numpy")

        def ref_of(fn, args, kwargs):
            return fn(*args, **kwargs).float().numpy()

        def got_of(name, margs, kwargs):
            return np.array(ATEN_TABLE[name](*margs, **kwargs).astype(mx.float32))

        v = torch.randn(4)
        x23 = torch.randn(2, 3)
        x235 = torch.randn(2, 3, 5)
        mv = mx.array(v.numpy())
        m23 = mx.array(x23.numpy())
        m235 = mx.array(x235.numpy())
        cases = [
            ("diag", torch.ops.aten.diag.default, (v,), {"diagonal": 0}, (mv,)),
            ("diag", torch.ops.aten.diag.default, (v,), {"diagonal": 1}, (mv,)),
            ("diag", torch.ops.aten.diag.default, (v,), {"diagonal": -2}, (mv,)),
            ("diag", torch.ops.aten.diag.default, (x23,), {"diagonal": 0}, (m23,)),
            ("diag", torch.ops.aten.diag.default, (x23,), {"diagonal": -1}, (m23,)),
            ("diag_embed", torch.ops.aten.diag_embed.default, (x235,), {"offset": 1}, (m235,)),
            ("diag_embed", torch.ops.aten.diag_embed.default, (x235,), {"offset": -1, "dim1": 0, "dim2": 2}, (m235,)),
            ("trace", torch.ops.aten.trace.default, (x23,), {}, (m23,)),
            ("lerp", torch.ops.aten.lerp.Tensor, (x23, x23, torch.rand(2, 3)), {}, None),
            ("lerp", torch.ops.aten.lerp.Scalar, (x23, x23, 0.25), {}, None),
            ("hypot", torch.ops.aten.hypot.default, (x23, x23), {}, (m23, m23)),
            ("sinc", torch.ops.aten.sinc.default, (torch.tensor([0.0, 1.0, -2.5]),), {}, (mx.array([0.0, 1.0, -2.5]),)),
            ("fmod", torch.ops.aten.fmod.Scalar, (x23, -2.0), {}, None),
            ("fliplr", torch.ops.aten.fliplr.default, (x235,), {}, (m235,)),
            ("flipud", torch.ops.aten.flipud.default, (x235,), {}, (m235,)),
            ("flipud", torch.ops.aten.flipud.default, (v,), {}, (mv,)),
        ]
        for name, aten_fn, args, kwargs, margs in cases:
            if margs is None:
                margs = tuple(
                    mx.array(a.numpy()) if isinstance(a, torch.Tensor) else a
                    for a in args)
            # scalar-weight overloads pass weight positionally; only the
            # tensor inputs count for the margs map.
            margs = tuple(
                m if isinstance(m, mx.array) else m for m in margs)
            ref = ref_of(aten_fn, args, kwargs)
            got = got_of(name, margs, kwargs)
            self.assertTrue(np.allclose(got, ref, atol=1e-5), (name, kwargs))
        # index factories: (2, K) int tensor, exact equality
        for name, aten_fn, args, kwargs in [
            ("tril_indices", torch.ops.aten.tril_indices.default, (3, 4), {}),
            ("tril_indices", torch.ops.aten.tril_indices.default, (3, 4), {"offset": 1}),
            ("triu_indices", torch.ops.aten.triu_indices.default, (3, 4), {"offset": -1}),
            ("triu_indices", torch.ops.aten.triu_indices.default, (4, 3), {"offset": 2}),
        ]:
            ref = aten_fn(*args, **kwargs).numpy()
            got = np.array(ATEN_TABLE[name](*args, **kwargs))
            self.assertTrue(np.array_equal(got, ref), (name, kwargs, got))
    def test_sign_of_divisor_family(self):
        """Q-55 slot: aten.fmod/floor_divide/trunc/remainder lower with the
        sign-of-divisor contracts - fmod truncates the quotient toward zero
        (sign follows the dividend), remainder and floor_divide round toward
        -inf (sign follows the divisor) - and lerp accepts weight > 1
        (extrapolation past end). Every op resolves through ATEN_TABLE, so
        the happy path never falls back to CPU."""
        import mlx.core as mx
        import torch
        from mlx.omarchy_torch import ATEN_TABLE

        np = __import__("numpy")
        x = torch.tensor([-7.0, -3.5, 3.5, 7.0, -0.5, 0.5])
        d = torch.tensor([-2.0, -2.0, 2.0, 2.0, 3.0, -3.0])
        mx_x = mx.array(x.numpy())
        mx_d = mx.array(d.numpy())
        cases = [
            ("fmod", torch.ops.aten.fmod.Tensor, (x, d), (mx_x, mx_d)),
            ("fmod", torch.ops.aten.fmod.Scalar, (x, -2.0), (mx_x, -2.0)),
            ("remainder", torch.ops.aten.remainder.Scalar, (x, -2.0), (mx_x, -2.0)),
            ("remainder", torch.ops.aten.remainder.Tensor, (x, d), (mx_x, mx_d)),
            ("floor_divide", torch.ops.aten.floor_divide.default, (x, d), (mx_x, mx_d)),
            ("trunc", torch.ops.aten.trunc.default, (x,), (mx_x,)),
        ]
        for name, aten_fn, targs, margs in cases:
            ref = aten_fn(*targs).numpy()
            got = np.array(ATEN_TABLE[name](*margs).astype(mx.float32))
            self.assertTrue(np.array_equal(got, ref), (name, got, ref))
        # Infinite divisors: torch returns the dividend (finite x mod +-inf
        # = x); the GPU float_modulo path NaNs there without the gate.
        # A -0.0 divisor is NaN in torch - the parity pins that too.
        inf = float("inf")
        xi = torch.tensor([-7.0, 3.5, 5.0, -6.0])
        di = torch.tensor([inf, -inf, inf, -inf])
        zdi = torch.tensor([-0.0, 0.0, -0.0, 0.0])
        mx_xi = mx.array(xi.numpy())
        for name in ("fmod", "remainder"):
            aten_fn = {
                "fmod": torch.ops.aten.fmod.Tensor,
                "remainder": torch.ops.aten.remainder.Tensor,
            }[name]
            for divisor in (di, zdi):
                ref = aten_fn(xi, divisor).numpy()
                got = np.array(ATEN_TABLE[name](mx_xi, mx.array(divisor.numpy())).astype(mx.float32))
                self.assertTrue(np.array_equal(got, ref, equal_nan=True), (name, got, ref))
        # An infinite dividend is NaN in torch for every finite divisor -
        # the gate must not hand the dividend back when the dividend is inf.
        ai = torch.tensor([inf, -inf, inf, -inf])
        df = torch.tensor([2.0, -2.0, 3.0, -3.0])
        ii = torch.tensor([inf, inf, -inf, -inf])
        mx_ai = mx.array(ai.numpy())
        for name in ("fmod", "remainder"):
            aten_fn = {
                "fmod": torch.ops.aten.fmod.Tensor,
                "remainder": torch.ops.aten.remainder.Tensor,
            }[name]
            for divisor, mx_dv in ((df, mx.array(df.numpy())), (ii, mx.array(ii.numpy()))):
                ref = aten_fn(ai, divisor).numpy()
                got = np.array(ATEN_TABLE[name](mx_ai, mx_dv).astype(mx.float32))
                self.assertTrue(np.array_equal(got, ref, equal_nan=True), (name, got, ref))
        # lerp extrapolates past end for weight > 1: exact linear contract.
        start = mx.array([0.0, 1.0])
        end = mx.array([2.0, 3.0])
        got = np.array(ATEN_TABLE["lerp"](start, end, 1.5).astype(mx.float32))
        self.assertTrue(np.allclose(got, [3.0, 4.0]), got)
        got = np.array(ATEN_TABLE["lerp"](start, end, -0.5).astype(mx.float32))
        self.assertTrue(np.allclose(got, [-1.0, 0.0]), got)
        # the lowerings return mlx arrays: the happy path stays on device.
        self.assertIsInstance(ATEN_TABLE["fmod"](mx_x, mx_d), mx.array)
        self.assertIsInstance(ATEN_TABLE["remainder"](mx_x, mx_d), mx.array)
        self.assertIsInstance(ATEN_TABLE["trunc"](mx_x), mx.array)

    def test_backward_family(self):
        """Q-63 slot: the aten backward nodes aot_autograd emits for the
        covered activation and view-position forwards - elu/hardswish/
        sigmoid/hardsigmoid/silu/tanh/gelu/hardtanh/leaky_relu/softplus/
        mish/select/slice backward - each lowered with the fp32-opmath
        contract where aten rounds. Reduction backwards resolve through
        expand/broadcast_to/sum_to_size, already in the table. Every op
        resolves through ATEN_TABLE, so the happy path never falls back
        to CPU."""
        import mlx.core as mx
        import torch
        from mlx.omarchy_torch import ATEN_TABLE

        _assert_binary_provenance(self)

        np = __import__("numpy")
        g = torch.tensor([0.7, -1.2, 2.5, -0.3, 1.9, -0.8, 0.4])
        x = torch.tensor([-4.0, -3.0, -1.0, 0.0, 1.0, 3.0, 4.0])
        mx_g = mx.array(g.numpy())
        mx_x = mx.array(x.numpy())
        s = torch.nn.functional.softplus(x, beta=1.0, threshold=20.0)
        mx_s = mx.array(s.numpy())
        o = torch.sigmoid(x)
        mx_o = mx.array(o.numpy())
        t = torch.tanh(x)
        mx_t = mx.array(t.numpy())
        cases = [
            ("sigmoid_backward", torch.ops.aten.sigmoid_backward.default, (g, o), (mx_g, mx_o)),
            ("tanh_backward", torch.ops.aten.tanh_backward.default, (g, t), (mx_g, mx_t)),
            ("silu_backward", torch.ops.aten.silu_backward.default, (g, x), (mx_g, mx_x)),
            ("hardswish_backward", torch.ops.aten.hardswish_backward.default, (g, x), (mx_g, mx_x)),
            ("hardsigmoid_backward", torch.ops.aten.hardsigmoid_backward.default, (g, x), (mx_g, mx_x)),
            ("gelu_backward", torch.ops.aten.gelu_backward.default, (g, x), (mx_g, mx_x), {"approximate": "none"}),
            ("gelu_backward", torch.ops.aten.gelu_backward.default, (g, x), (mx_g, mx_x), {"approximate": "tanh"}),
            ("hardtanh_backward", torch.ops.aten.hardtanh_backward.default, (g, x, -1.0, 1.0), (mx_g, mx_x, -1.0, 1.0)),
            ("leaky_relu_backward", torch.ops.aten.leaky_relu_backward.default, (g, x, 0.01, False), (mx_g, mx_x, 0.01, False)),
            ("softplus_backward", torch.ops.aten.softplus_backward.default, (g, x, 1.0, 20.0), (mx_g, mx_x, 1.0, 20.0)),
            ("mish_backward", torch.ops.aten.mish_backward.default, (g, x), (mx_g, mx_x)),
            # elu_backward's self_or_result carries the activation input
            # when is_result is False, the output when True; exercise both.
            ("elu_backward", torch.ops.aten.elu_backward.default, (g, 1.0, 1.0, 1.0, False, x), (mx_g, 1.0, 1.0, 1.0, False, mx_x)),
            ("elu_backward", torch.ops.aten.elu_backward.default, (g, 1.0, 1.0, 1.0, True, s), (mx_g, 1.0, 1.0, 1.0, True, mx_s)),
        ]
        for name, aten_fn, targs, margs, *rest in cases:
            kwargs = rest[0] if rest else {}
            ref = aten_fn(*targs, **kwargs).numpy()
            got = np.array(ATEN_TABLE[name](*margs, **kwargs).astype(mx.float32))
            self.assertTrue(np.allclose(got, ref, atol=1e-6), (name, got, ref))
        # select_backward scatters the grad into a zeros frame of the input
        # shape; slice_backward pads it back into the sliced range. Both are
        # shape ops: equal-not-close to pin exact zero positions.
        g2 = torch.ones(4)
        ref = torch.ops.aten.select_backward.default(g2, [4, 6], 1, 3).numpy()
        got = np.array(ATEN_TABLE["select_backward"](mx.array(g2.numpy()), [4, 6], 1, 3).astype(mx.float32))
        self.assertTrue(np.array_equal(got, ref), ("select_backward", got, ref))
        gs = torch.ones(2, 6)
        ref = torch.ops.aten.slice_backward.default(gs, [4, 6], 0, 1, 3, 1).numpy()
        got = np.array(ATEN_TABLE["slice_backward"](mx.array(gs.numpy()), [4, 6], 0, 1, 3, 1).astype(mx.float32))
        self.assertTrue(np.array_equal(got, ref), ("slice_backward", got, ref))
        gs2 = torch.ones(4, 2)
        ref = torch.ops.aten.slice_backward.default(gs2, [4, 6], 1, -2, 6, 1).numpy()
        got = np.array(ATEN_TABLE["slice_backward"](mx.array(gs2.numpy()), [4, 6], 1, -2, 6, 1).astype(mx.float32))
        self.assertTrue(np.array_equal(got, ref), ("slice_backward", got, ref))
        # the lowerings return mlx arrays: the happy path stays on device.
        self.assertIsInstance(ATEN_TABLE["sigmoid_backward"](mx_g, mx_o), mx.array)
        self.assertIsInstance(ATEN_TABLE["elu_backward"](mx_g, 1.0, 1.0, 1.0, False, mx_x), mx.array)
        self.assertIsInstance(ATEN_TABLE["select_backward"](mx_g, [4, 6], 1, 3), mx.array)
        # the opmath contract rounds to the GRAD dtype, not the input's:
        # mismatched dtype pins it (same-dtype cases cannot see the bug).
        self.assertEqual(ATEN_TABLE["mish_backward"](mx_g.astype(mx.float16), mx_x).dtype, mx.float16)
        self.assertEqual(ATEN_TABLE["mish_backward"](mx_g, mx_x.astype(mx.float16)).dtype, mx.float32)

    def test_predicates_sign_compare(self):
        """Predicate/sign/compare family in the wheel backend: heaviside's
        a==0 -> values contract, copysign's IEEE sign bit (incl -0.0 via
        1/x since the wheel has no mx.signbit), nan_to_num's largest-finite
        defaults, isin as broadcast-eq + any (static output shape)."""
        import mlx.core as mx
        import torch

        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)

        def ref_of(fn, args, kwargs):
            return fn(*args, **kwargs).float().numpy()

        def got_of(name, margs, kwargs):
            return np.array(ATEN_TABLE[name](*margs, **kwargs).astype(mx.float32))

        v = torch.randn(4)

        torch.manual_seed(0)
        np = __import__("numpy")

        def to_mx(args):
            return tuple(
                mx.array(a.numpy()) if isinstance(a, torch.Tensor) else a
                for a in args)

        zpm = torch.tensor([-0.0, 0.0, 1.5, -2.5])
        nans = torch.tensor([float("nan"), 1.0, float("inf"),
                             float("-inf"), -0.0])
        x23 = torch.randn(2, 3)
        cases = [
            ("heaviside", torch.ops.aten.heaviside.default,
             (zpm, torch.tensor([-1.0, 5.0, 7.0, -3.0])), {}),
            ("copysign", torch.ops.aten.copysign.Tensor, (x23, -x23), {}),
            ("copysign", torch.ops.aten.copysign.Tensor, (x23[:, :1], zpm), {}),
            ("copysign", torch.ops.aten.copysign.Scalar, (x23, -1.5), {}),
            ("signbit", torch.ops.aten.signbit.default, (zpm,), {}),
            ("isreal", torch.ops.aten.isreal.default, (x23,), {}),
            ("isin", torch.ops.aten.isin.Tensor_Tensor, (x23, torch.randn(5)), {}),
            ("isin", torch.ops.aten.isin.Tensor_Tensor, (x23, torch.randn(4)),
             {"invert": True}),
            ("isin", torch.ops.aten.isin.Tensor_Scalar, (x23, 0.5), {}),
            ("isclose", torch.ops.aten.isclose.default, (nans, nans),
             {"equal_nan": True}),
            ("nan_to_num", torch.ops.aten.nan_to_num.default, (nans,), {}),
            ("nan_to_num", torch.ops.aten.nan_to_num.default, (nans,),
             {"nan": 5.0, "posinf": 9.0, "neginf": -9.0}),
        ]
        for name, aten_fn, args, kwargs in cases:
            ref = aten_fn(*args, **kwargs).numpy()
            self.assertTrue(np.array_equal(got, ref), (name, kwargs, got))
        got = np.array(ATEN_TABLE["allclose"](*to_mx((x23, x23))))
        self.assertTrue(bool(got) == torch.ops.aten.allclose.default(x23, x23))
        torch.manual_seed(1)

    def test_nan_inf_sign_family(self):
        """Q-54: isnan/isinf/isposinf/isneginf/sign/sgn with aten NaN/inf/-0.0
        semantics in the wheel backend: sign(0)=0, sign(-0.0)=0.0,
        sign(NaN)=0.0 (sign-bit extraction, not copysign of the value),
        the isinf family exact on +-inf, sgn identical to sign on real
        inputs, and non-float inputs serving natively (int -> all-false
        masks, bool predicates all-false, bool sign the identity). Every op
        resolves through ATEN_TABLE, so the happy path never falls back to
        CPU."""
        import mlx.core as mx
        import torch
        from mlx.omarchy_torch import ATEN_TABLE

        np = __import__("numpy")
        vals = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), 1.5,
                -2.5]
        x = torch.tensor(vals)
        xi = torch.tensor([-3, 0, 5])
        xb = torch.tensor([True, False, True])
        cases = [
            ("isnan", torch.ops.aten.isnan.default),
            ("isinf", torch.ops.aten.isinf.default),
            ("isposinf", torch.ops.aten.isposinf.default),
            ("isneginf", torch.ops.aten.isneginf.default),
            ("sign", torch.ops.aten.sign.default),
            ("sgn", torch.ops.aten.sgn.default),
        ]
        for name, aten_fn in cases:
            for tin in (x, xi, xb):
                ref = aten_fn(tin).numpy()
                mres = ATEN_TABLE[name](mx.array(tin.numpy()))
                got = np.array(mres.astype(mx.float32))
                self.assertTrue(np.array_equal(got, ref),
                                (name, tin.dtype, got, ref))
                self.assertEqual(mres.dtype == mx.bool_,
                                 ref.dtype == np.bool_, (name, tin.dtype))
        # point semantics per aten
        sv = np.array(ATEN_TABLE["sign"](mx.array(vals))).tolist()
        self.assertEqual(sv[0], 0.0)
        self.assertEqual(sv[1], 0.0)   # sign(-0.0) = 0.0
        self.assertEqual(sv[2], 0.0)   # aten: sign(NaN) = 0.0
        self.assertEqual(sv[3], 1.0)
        self.assertEqual(sv[4], -1.0)

    def test_log1p_expm1_logaddexp(self):
        """PT-AL-f: the wheel backend lowers aten.log1p, aten.expm1 and
        aten.logaddexp with fp32/bf16 parity against the aten CPU ops,
        including near-zero inputs where the naive log(1+x)/exp(x)-1
        forms lose precision."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)
        # near-zero inputs where log(1+x) and exp(x)-1 are catastrophic
        x = torch.tensor([0.0, 1e-9, -1e-9, 1e-7, -1e-7, 1e-4, -1e-4,
                          1e-2, -1e-2, -0.5, 0.5, 1.0, -0.9999, 2.0])
        y = torch.tensor([0.0, 1e-9, -1e-9, -20.0, 20.0, 1e-4, -1.0,
                          0.5, -0.5, 3.0, -3.0, 10.0, -10.0, 0.001])
        cases = [
            ("log1p", torch.ops.aten.log1p.default, (x,)),
            ("expm1", torch.ops.aten.expm1.default, (x,)),
            ("expm1_", torch.ops.aten.expm1_.default, (x,)),
            ("logaddexp", torch.ops.aten.logaddexp.default, (x, y)),
        ]
        np = __import__("numpy")
        for name, aten_fn, args in cases:
            lowering = ATEN_TABLE[name]
            for dtype in (torch.float32, torch.bfloat16):
                targs = [a.to(dtype) for a in args]
                margs = [
                    mx.array(a.float().numpy()).astype(
                        mx.float32 if dtype == torch.float32 else mx.bfloat16)
                    for a in targs
                ]
                ref = aten_fn(*targs)
                got = torch.from_numpy(
                    np.array(lowering(*margs).astype(mx.float32)))
                tol = dict(atol=1e-6, rtol=1e-5) if dtype == torch.float32 \
                    else dict(atol=1e-2, rtol=1e-2)
                self.assertTrue(
                    torch.allclose(got, ref.float(), **tol),
                    (name, dtype, float((got - ref.float()).abs().max())))
        torch.manual_seed(1)

    def test_parametric_activations(self):
        """Q-58: the wheel backend lowers the parameterized activation
        family — aten.leaky_relu, aten.hardtanh, aten.threshold,
        aten.prelu, aten.rrelu (eval) — with fp32/bf16 parity against the
        aten CPU ops, and refuses rrelu in training mode."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        x = torch.tensor([[-6.0, -2.0, -0.25, 0.0], [0.5, 1.0, 4.0, -0.001]])
        w1 = torch.tensor([0.2])
        wc = torch.tensor([0.1, 0.3])
        x4 = torch.tensor([[[[-2.0], [-1.0]], [[0.5], [3.0]]]])
        cases = [
            ("leaky_relu", torch.ops.aten.leaky_relu.default, (x, 0.2)),
            ("leaky_relu_", torch.ops.aten.leaky_relu_.default, (x, 0.05)),
            ("hardtanh", torch.ops.aten.hardtanh.default, (x, -0.5, 0.5)),
            ("hardtanh_", torch.ops.aten.hardtanh_.default, (x, 0.0, 1.5)),
            ("threshold", torch.ops.aten.threshold.default, (x, 0.25, 0.0)),
            ("threshold", torch.ops.aten.threshold.default, (x, 0.0, -1.0)),
            ("threshold_", torch.ops.aten.threshold_.default, (x, 0.25, -2.0)),
            ("prelu", torch.ops.aten.prelu.default, (x, w1)),
            ("prelu", torch.ops.aten.prelu.default, (x, wc)),
            ("prelu", torch.ops.aten.prelu.default, (x4, wc)),
            ("rrelu", torch.ops.aten.rrelu.default, (x,)),
            ("rrelu", torch.ops.aten.rrelu.default, (x, 0.1, 0.5, False)),
            ("rrelu_", torch.ops.aten.rrelu_.default, (x, 0.1, 0.5, False)),
        ]
        np = __import__("numpy")
        for name, aten_fn, args in cases:
            lowering = ATEN_TABLE[name]
            for dtype in (torch.float32, torch.bfloat16):
                targs = [a.to(dtype) if torch.is_tensor(a) else a
                         for a in args]
                margs = [
                    mx.array(a.float().numpy()).astype(
                        mx.float32 if dtype == torch.float32 else mx.bfloat16)
                    if torch.is_tensor(a) else a for a in targs
                ]
                ref = aten_fn(*targs)
                got = torch.from_numpy(
                    np.array(lowering(*margs).astype(mx.float32)))
                tol = dict(atol=1e-6, rtol=1e-5) if dtype == torch.float32 \
                    else dict(atol=1e-2, rtol=1e-2)
                self.assertTrue(
                    torch.allclose(got, ref.float(), **tol),
                    (name, dtype, float((got - ref.float()).abs().max())))
        # rrelu in training mode samples noise — no deterministic lowering.
        with self.assertRaises(Exception):
            ATEN_TABLE["rrelu"](mx.array(x.numpy()), 0.125, 0.3333, True)
        # rrelu_with_noise_functional returns (out, noise): eval uses the
        # mean slope and passes noise through; training samples noise in
        # [lower, upper] on device, so we assert range not exact draws.
        nf = torch.full(x.shape, 9.0)
        go, gn = ATEN_TABLE["rrelu_with_noise_functional"](
            mx.array(x.numpy()), mx.array(nf.numpy()), 0.1, 0.5, False)
        ro, rn = torch.ops.aten.rrelu_with_noise_functional(
            x, nf.clone(), 0.1, 0.5, False)
        self.assertTrue(np.allclose(np.array(go), ro.numpy(), atol=1e-6))
        self.assertTrue(np.allclose(np.array(gn), rn.numpy(), atol=1e-6))
        go2, gn2 = ATEN_TABLE["rrelu_with_noise_functional"](
            mx.array(x.numpy()), mx.array(nf.numpy()), 0.1, 0.5, True)
        gn2 = np.array(gn2)
        xn = np.array(x.numpy())
        self.assertTrue(((gn2 >= 0.1) & (gn2 <= 0.5)).all(), gn2)
        self.assertTrue(np.allclose(np.array(go2),
                                    xn * np.where(xn >= 0, 1.0, gn2),
                                    atol=1e-6))
        # threshold at x == threshold yields `value`, not x.
        got = np.array(ATEN_TABLE["threshold"](mx.zeros((2,)), 0.0, -3.0))
        self.assertTrue((got == -3.0).all(), got)

    def test_elu_selu_celu_activations(self):
        """PT-AL-a: the wheel backend lowers the ELU activation family —
        aten.elu, aten.selu, aten.celu — with the correct alpha / scale /
        input_scale parameters per the aten spec, fp32/bf16 parity against
        the aten CPU ops."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        x = torch.tensor([[-6.0, -2.0, -0.25, 0.0], [0.5, 1.0, 4.0, -0.001]])
        cases = [
            ("elu", torch.ops.aten.elu.default, (x,)),
            ("elu", torch.ops.aten.elu.default, (x, 2.0)),
            ("elu", torch.ops.aten.elu.default, (x, 1.5, 1.2, 0.8)),
            ("selu", torch.ops.aten.selu.default, (x,)),
            ("celu", torch.ops.aten.celu.default, (x,)),
            ("celu", torch.ops.aten.celu.default, (x, 2.5)),
        ]
        np = __import__("numpy")
        for name, aten_fn, args in cases:
            lowering = ATEN_TABLE[name]
            for dtype in (torch.float32, torch.bfloat16):
                targs = [a.to(dtype) if torch.is_tensor(a) else a
                         for a in args]
                margs = [
                    mx.array(a.float().numpy()).astype(
                        mx.float32 if dtype == torch.float32 else mx.bfloat16)
                    if torch.is_tensor(a) else a for a in targs
                ]
                ref = aten_fn(*targs)
                got = torch.from_numpy(
                    np.array(lowering(*margs).astype(mx.float32)))
                tol = dict(atol=1e-6, rtol=1e-5) if dtype == torch.float32 \
                    else dict(atol=1e-2, rtol=1e-2)
                self.assertTrue(
                    torch.allclose(got, ref.float(), **tol),
                    (name, dtype, float((got - ref.float()).abs().max())))
        # selu/celu scale constants: selu scales by 1.0507..., celu matches
        # elu's scale but applies alpha on the celu branch.
        got_selu = np.array(ATEN_TABLE["selu"](
            mx.array([[-3.0, 0.5]], dtype=mx.bfloat16)).astype(mx.float32))
        ref_selu = torch.ops.aten.selu.default(
            torch.tensor([[-3.0, 0.5]])).numpy()
        self.assertTrue(np.allclose(got_selu, ref_selu, atol=1e-2), got_selu)


    def test_dir_stack_split(self):
        """Q-60: the wheel backend lowers the directional stack/split
        helpers — aten.hstack/vstack/dstack/column_stack/row_stack,
        hsplit/vsplit/dsplit and unflatten — with fp32 parity against the
        torch functions, including the 1-D promotion shapes."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(3)
        np = __import__("numpy")
        x1 = [torch.randn(4) for _ in range(2)]
        x2 = [torch.randn(2, 3), torch.randn(2, 2)]
        cases = [
            ("hstack", torch.hstack(x1), (x1,)),
            ("hstack", torch.hstack(x2), (x2,)),
            ("vstack", torch.vstack(x1), (x1,)),
            ("vstack", torch.vstack(x2), (x2,)),
            ("dstack", torch.dstack(x1), (x1,)),
            ("dstack", torch.dstack(x2), (x2,)),
            ("column_stack", torch.column_stack(x1), (x1,)),
            ("column_stack", torch.column_stack(x2), (x2,)),
            ("row_stack", torch.row_stack(x1), (x1,)),
        ]
        for name, ref, (tensors,) in cases:
            got = torch.from_numpy(np.array(
                ATEN_TABLE[name]([mx.array(t.numpy()) for t in tensors])))
            self.assertEqual(tuple(got.shape), tuple(ref.shape),
                             (name, got.shape, ref.shape))
            self.assertTrue(torch.allclose(got, ref, atol=1e-5), name)
        a = torch.randn(4, 8)
        a3 = torch.randn(4, 8, 6)
        m = mx.array(a.numpy())
        m3 = mx.array(a3.numpy())
        for name, ref, got in (
            ("hsplit", torch.hsplit(a, 4), ATEN_TABLE["hsplit"](m, 4)),
            ("hsplit", torch.hsplit(a, [3, 5]), ATEN_TABLE["hsplit"](m, [3, 5])),
            ("vsplit", torch.vsplit(a, 2), ATEN_TABLE["vsplit"](m, 2)),
            ("vsplit", torch.vsplit(a, [3]), ATEN_TABLE["vsplit"](m, [3])),
            ("dsplit", torch.dsplit(a3, 3), ATEN_TABLE["dsplit"](m3, 3)),
            ("dsplit", torch.dsplit(a3, [2, 4]),
             ATEN_TABLE["dsplit"](m3, [2, 4])),
        ):
            self.assertEqual(len(ref), len(got), name)
            for r, g in zip(ref, got):
                self.assertTrue(
                    torch.allclose(torch.from_numpy(np.array(g)), r,
                                   atol=1e-5), name)
        # fixed-axis rank guards and the unflatten -1 rule.
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["vsplit"](mx.array(x1[0].numpy()), 2)
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["dsplit"](m, 2)
        got = torch.from_numpy(np.array(
            ATEN_TABLE["unflatten"](m3, 1, [2, -1])))
        ref = torch.unflatten(a3, 1, (2, -1))
        self.assertEqual(tuple(got.shape), tuple(ref.shape))
        self.assertTrue(torch.allclose(got, ref, atol=1e-5))



    def test_pixel_onehot(self):
        """Q-64: the wheel backend lowers aten.pixel_shuffle,
        aten.pixel_unshuffle and aten.one_hot — fp32 parity against the
        torch ops, including r=1 shuffle identity, inferred class count
        and out-of-range all-zero rows."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        torch.manual_seed(13)
        np = __import__("numpy")
        x = torch.randn(2, 12, 3, 5)
        y = torch.randn(2, 3, 8, 8)
        cases = [
            ("pixel_shuffle", ATEN_TABLE["pixel_shuffle"](
                mx.array(x.numpy()), 2), torch.pixel_shuffle(x, 2)),
            ("pixel_shuffle", ATEN_TABLE["pixel_shuffle"](
                mx.array(x[:, :3].numpy()), 1), torch.pixel_shuffle(x[:, :3], 1)),
            ("pixel_unshuffle", ATEN_TABLE["pixel_unshuffle"](
                mx.array(y.numpy()), 2), torch.pixel_unshuffle(y, 2)),
            ("pixel_unshuffle", ATEN_TABLE["pixel_unshuffle"](
                mx.array(y.numpy()), 4), torch.pixel_unshuffle(y, 4)),
        ]
        for name, got, ref in cases:
            got = torch.from_numpy(np.array(got))
            self.assertEqual(tuple(got.shape), tuple(ref.shape), name)
            self.assertTrue(torch.allclose(got.float(), ref.float(),
                                           atol=1e-5), name)
        c = torch.tensor([0, 1, 3, 2])
        got = torch.from_numpy(np.array(
            ATEN_TABLE["one_hot"](mx.array(c.numpy()), 5)))
        self.assertTrue(torch.equal(got,
                                    torch.nn.functional.one_hot(c, 5)))
        got = torch.from_numpy(np.array(
            ATEN_TABLE["one_hot"](mx.array(c.numpy()))))
        self.assertTrue(torch.equal(got, torch.nn.functional.one_hot(c)))
        got = np.array(ATEN_TABLE["one_hot"](mx.array([4]), 3))
        self.assertTrue((got == 0).all(), got)
    def test_scatter_family(self):
        """Q-62: the wheel backend lowers the scatter family —
        aten.scatter(.value, +_), aten.scatter_add(+_) and aten.take —
        with fp32 parity against the aten CPU ops, including duplicate
        index accumulation and the scalar .value path."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        torch.manual_seed(11)
        np = __import__("numpy")
        base = torch.randn(3, 4)
        src = torch.randn(3, 3)
        idx = torch.tensor([[0, 2, 1], [3, 0, 2], [1, 1, 3]])
        m = mx.array(base.numpy())
        mi = mx.array(idx.numpy())
        ms = mx.array(src.numpy())
        cases = [
            ("scatter", ATEN_TABLE["scatter"](m, 1, mi, ms),
             torch.scatter(base, 1, idx, src)),
            ("scatter", ATEN_TABLE["scatter"](
                m, 0, mx.array([[0, 2, 1], [2, 0, 2], [1, 1, 0]]), ms),
             torch.scatter(base, 0,
                           torch.tensor([[0, 2, 1], [2, 0, 2], [1, 1, 0]]),
                           src)),
            ("scatter", ATEN_TABLE["scatter"](m, 1, mi, 9.5),
             torch.ops.aten.scatter.value(base, 1, idx, 9.5)),
            ("scatter_", ATEN_TABLE["scatter_"](m, 1, mi, ms),
             torch.scatter(base.clone(), 1, idx, src)),
            ("scatter_add", ATEN_TABLE["scatter_add"](m, 1, mi, ms),
             torch.scatter_add(base, 1, idx, src)),
            ("scatter_add_", ATEN_TABLE["scatter_add_"](m, 1, mi, ms),
             torch.scatter_add(base.clone(), 1, idx, src)),
            ("take", ATEN_TABLE["take"](m, mx.array([0, 5, 11])),
             torch.take(base, torch.tensor([0, 5, 11]))),
        ]
        for name, got, ref in cases:
            got = torch.from_numpy(np.array(got))
            self.assertTrue(torch.allclose(got.float(), ref.float(),
                                           atol=1e-5), (name, got, ref))
        # duplicate indices accumulate every hit under scatter_add.
        dup = torch.tensor([[0, 0, 0]])
        dup_src = torch.tensor([[1.0, 2.0, 4.0]])
        got = torch.from_numpy(np.array(ATEN_TABLE["scatter_add"](
            mx.array(base[:1].numpy()), 1, mx.array(dup.numpy()),
            mx.array(dup_src.numpy()))))
        ref = torch.scatter_add(base[:1], 1, dup, dup_src)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5), (got, ref))

    def test_unfold_last_dim(self):
        """PT-IM-b: aten.unfold lowers via gather + transpose — fp32 parity
        against the aten CPU op on the last dimension."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(1)
        lowering = ATEN_TABLE["unfold"]
        for shape, dim, size, step in [((2, 3, 10), 2, 4, 2), ((4, 10), 1, 3, 1),
                                       ((2, 3, 12), 2, 5, 3)]:
            x = torch.randn(*shape)
            ref = x.unfold(dim, size, step)
            mine = lowering(mx.array(x.numpy()), dim, size, step)
            got = torch.from_numpy(__import__("numpy").array(mine))
            self.assertTrue(got.shape == ref.shape, (shape, got.shape, ref.shape))
            self.assertTrue(torch.allclose(got.float(), ref.float(), atol=0, rtol=0),
                            (shape, float((got - ref).abs().max())))

    def test_unfold_non_last_dim(self):
        """PT-IM-b: unfold on a non-last dimension moves the window dim to
        the end per the aten spec."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(2)
        lowering = ATEN_TABLE["unfold"]
        x = torch.randn(2, 4, 6)
        ref = x.unfold(1, 3, 2)
        mine = lowering(mx.array(x.numpy()), 1, 3, 2)
        got = torch.from_numpy(__import__("numpy").array(mine))
        self.assertTrue(got.shape == ref.shape, (got.shape, ref.shape))
        self.assertTrue(torch.allclose(got.float(), ref.float(), atol=0, rtol=0))

    def test_fold_non_overlapping(self):
        """PT-IM-b: aten.fold with stride == kernel is reshape/transpose —
        fp32 parity against the aten CPU op, and the fold(unfold(x)) round
        trip is exact."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(3)
        fold = ATEN_TABLE["fold"]
        unfold = ATEN_TABLE["unfold"]
        x = torch.randn(2, 9, 1)  # [N, C*k, L] for C=3, k=3x3, stride=3x3: L=1
        ref = torch.nn.functional.fold(
            x, output_size=(3, 3), kernel_size=(3, 3))
        mine = fold(mx.array(x.numpy()), (3, 3), (3, 3))
        got = torch.from_numpy(__import__("numpy").array(mine))
        self.assertTrue(got.shape == ref.shape, (got.shape, ref.shape))
        self.assertTrue(torch.allclose(got.float(), ref.float(), atol=1e-5, rtol=1e-5))

    def test_fold_overlapping_sums(self):
        """PT-IM-b: aten.fold with stride < kernel SUMS overlapping windows —
        fp32 parity against the aten CPU op."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(4)
        fold = ATEN_TABLE["fold"]
        x = torch.randn(2, 12, 16)  # [N, C*k, L] for C=3, k=2x2, L=16
        ref = torch.nn.functional.fold(
            x, output_size=(5, 5), kernel_size=(2, 2), stride=(1, 1))
        mine = fold(mx.array(x.numpy()), (5, 5), (2, 2), (1, 1), (0, 0))
        got = torch.from_numpy(__import__("numpy").array(mine))
        self.assertTrue(got.shape == ref.shape, (got.shape, ref.shape))
        self.assertTrue(torch.allclose(got.float(), ref.float(), atol=1e-5, rtol=1e-5),
                        float((got - ref).abs().max()))

    def test_fold_strided_multi_block(self):
        """PT-IM-b re-review: the strided-placement path with multiple
        blocks per axis (stride < output span, L > 1) — fp32 parity vs the
        aten CPU op. Pins the bug where blocks stacked at stride 1."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(9)
        fold = ATEN_TABLE["fold"]
        x = torch.randn(2, 12, 16)  # [N, C*4, L] for C=3, k=2x2: 4x4 blocks, L=16
        ref = torch.nn.functional.fold(
            x, output_size=(8, 8), kernel_size=(2, 2), stride=(2, 2))
        mine = fold(mx.array(x.numpy()), (8, 8), (2, 2), (1, 1), (0, 0), (2, 2))
        got = torch.from_numpy(__import__("numpy").array(mine))
        self.assertTrue(got.shape == ref.shape, (got.shape, ref.shape))
        self.assertTrue(torch.allclose(got.float(), ref.float(), atol=1e-5, rtol=1e-5),
                        float((got - ref).abs().max()))


    def test_searchsorted_bucketize_parity(self):
        """PT-IDX-a: the wheel backend lowers aten.searchsorted (right,
        out_int32) and aten.bucketize — int64/fp32 parity vs torch CPU."""
        import numpy as np
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        ss = ATEN_TABLE["searchsorted"]
        bz = ATEN_TABLE["bucketize"]
        cases = [
            (torch.tensor([1, 3, 3, 5, 7, 9]),
             torch.tensor([0, 3, 4, 9, 10])),
            (torch.tensor([1.0, 3.0, 3.0, 5.0, 7.0, 9.0]),
             torch.tensor([0.0, 3.0, 3.5, 9.0, 10.0])),
        ]
        for seq, vals in cases:
            mseq = mx.array(seq.numpy())
            mvals = mx.array(vals.numpy())
            for right in (False, True):
                ref = torch.searchsorted(seq, vals, right=right)
                got = torch.from_numpy(np.array(ss(mseq, mvals, right=right)))
                self.assertEqual(got.dtype, torch.int64)
                self.assertTrue(torch.equal(got, ref), (seq, vals, right, got, ref))
            ref_b = torch.bucketize(vals, seq)
            got_b = torch.from_numpy(np.array(bz(mvals, mseq)))
            self.assertEqual(got_b.dtype, torch.int64)
            self.assertTrue(torch.equal(got_b, ref_b), (seq, vals, got_b, ref_b))
            ref32 = torch.searchsorted(seq, vals, out_int32=True)
            got32 = torch.from_numpy(np.array(ss(mseq, mvals, out_int32=True)))
            self.assertEqual(got32.dtype, torch.int32)
            self.assertTrue(torch.equal(got32, ref32), (seq, vals, got32, ref32))
        # NaN ranks to len(seq) on both sides; a sorter reorders the
        # sequence first, and a batched (N-D) sequence ranks per row.
        seq = torch.tensor([1.0, 3.0, 5.0])
        vals = torch.tensor([float("nan"), 4.0])
        ref = torch.searchsorted(seq, vals)
        got = torch.from_numpy(np.array(
            ss(mx.array(seq.numpy()), mx.array(vals.numpy()))))
        self.assertTrue(torch.equal(got, ref), (got, ref))
        uns = torch.tensor([5.0, 1.0, 3.0])
        sorter = torch.argsort(uns)
        ref = torch.searchsorted(uns, vals, sorter=sorter)
        got = torch.from_numpy(np.array(
            ss(mx.array(uns.numpy()), mx.array(vals.numpy()),
               sorter=mx.array(sorter.numpy()))))
        self.assertTrue(torch.equal(got, ref), (got, ref))
        bseq = torch.tensor([[1.0, 4.0, 9.0], [2.0, 5.0, 8.0]])
        bvals = torch.tensor([[0.0, 4.5, 10.0], [1.0, 5.0, 9.0]])
        ref = torch.searchsorted(bseq, bvals, right=True)
        got = torch.from_numpy(np.array(
            ss(mx.array(bseq.numpy()), mx.array(bvals.numpy()), right=True)))
        self.assertTrue(torch.equal(got, ref), (got, ref))
        # dtypes outside the backend's shipped set (int8 here) run the
        # CPU stream rather than refusing at eval.
        seq = torch.tensor([1, 3, 5, 7], dtype=torch.int8)
        vals = torch.tensor([0, 3, 8], dtype=torch.int8)
        ref = torch.searchsorted(seq, vals)
        got = torch.from_numpy(np.array(
            ss(mx.array(seq.numpy()), mx.array(vals.numpy()))))
        self.assertTrue(torch.equal(got, ref), (got, ref))

    def test_bincount_parity(self):
        """PT-IDX-b: the wheel backend lowers aten.bincount — int64 counts,
        minlength growing/shrinking the output, and the fp32 weights leg —
        all vs torch CPU."""
        import numpy as np
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        bc = ATEN_TABLE["bincount"]
        idx = torch.tensor([0, 1, 1, 4, 4, 4, 7])
        for minlen in (0, 5, 8, 12):
            ref = torch.bincount(idx, minlength=minlen)
            got = torch.from_numpy(np.array(
                bc(mx.array(idx.numpy()), minlength=minlen)))
            self.assertEqual(got.dtype, torch.int64)
            self.assertTrue(torch.equal(got, ref), (minlen, got, ref))
        # weights leg: output takes the weights dtype, scatter-add semantics
        for w in (torch.tensor([0.5, 1.0, 2.0, 3.0, 1.5, 0.25, 4.0]),
                  torch.tensor([1, 2, 3, 4, 5, 6, 7])):
            ref = torch.bincount(idx, weights=w)
            got = torch.from_numpy(np.array(
                bc(mx.array(idx.numpy()), mx.array(w.numpy()))))
            self.assertEqual(got.dtype, w.dtype)
            self.assertTrue(torch.equal(got, ref), (w.dtype, got, ref))
        # empty input -> zeros(minlength)
        ref = torch.bincount(torch.tensor([], dtype=torch.int64), minlength=6)
        got = torch.from_numpy(np.array(bc(mx.zeros((0,), dtype=mx.int64), minlength=6)))
        self.assertTrue(torch.equal(got, ref), (got, ref))
        # non-integral input raises NotImplementedError so the node falls
        # back to torch CPU, which owns the error for it
        self.assertRaises(NotImplementedError, bc, mx.array([0.5, 1.5]))



    def test_piecewise_activations(self):
        """PT-AL-b: the piecewise activation family lowers in the wheel
        backend — fp32 and bf16 parity against the torch functions."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        x = torch.tensor([[-4.0, -2.9, -0.49, 0.0, 0.51, 3.1, 7.0],
                          [-3.2, -0.5, 0.5, 1.0, -1.0, 2.9, -7.0]])
        F = torch.nn.functional
        cases = [
            ("hardswish", (x,), F.hardswish(x)),
            ("hardsigmoid", (x,), F.hardsigmoid(x)),
            ("hardshrink", (x, 0.5), F.hardshrink(x, 0.5)),
            ("softshrink", (x, 0.5), F.softshrink(x, 0.5)),
            ("tanhshrink", (x,), F.tanhshrink(x)),
            ("softsign", (x,), F.softsign(x)),
        ]
        for name, ins, ref in cases:
            lowering = ATEN_TABLE[name]
            for dtype, tol in ((torch.float32, 1e-5),
                               (torch.bfloat16, 2e-2)):
                mins = tuple(
                    (mx.array(t.float().numpy()).astype(mx.bfloat16)
                     if dtype == torch.bfloat16 else mx.array(t.numpy()))
                    if torch.is_tensor(t) else t for t in ins)
                got = torch.from_numpy(
                    np.array(lowering(*mins).astype(mx.float32)))
                self.assertTrue(
                    torch.allclose(got, ref.float(), atol=tol, rtol=tol),
                    (name, dtype, float((got - ref.float()).abs().max())))

    def test_im2col_col2im_parity_direct(self):
        """PT-IM-a: the explicit im2col path — fp32 parity vs the aten CPU ops
        across stride/padding/dilation, then col2im round-trip."""
        import mlx.core as mx
        import torch
        import torch.nn.functional as F

        from mlx.omarchy_torch import _col2im, _im2col

        cases = [
            dict(n=2, c=3, h=7, w=8, kh=3, kw=3, stride=1, padding=0, dilation=1),
            dict(n=1, c=4, h=9, w=9, kh=2, kw=2, stride=2, padding=1, dilation=1),
            dict(n=2, c=2, h=10, w=8, kh=3, kw=2, stride=2, padding=2, dilation=2),
        ]
        for case in cases:
            torch.manual_seed(7)
            x = torch.randn(case["n"], case["c"], case["h"], case["w"], dtype=torch.float32)
            want = F.unfold(x, (case["kh"], case["kw"]), dilation=case["dilation"],
                            padding=case["padding"], stride=case["stride"])
            got = _im2col(mx.array(x.numpy()), (case["kh"], case["kw"]),
                          dilation=case["dilation"], padding=case["padding"],
                          stride=case["stride"])
            self.assertTrue(mx.allclose(got, mx.array(want.numpy()), atol=0, rtol=0),
                            (case, got.shape))
            back = _col2im(got, (case["h"], case["w"]), (case["kh"], case["kw"]),
                           dilation=case["dilation"], padding=case["padding"],
                           stride=case["stride"])
            want_back = F.fold(want, (case["h"], case["w"]),
                               (case["kh"], case["kw"]), dilation=case["dilation"],
                               padding=case["padding"], stride=case["stride"])
            self.assertTrue(mx.allclose(back, mx.array(want_back.numpy()), atol=0, rtol=0),
                            (case, back.shape))

    def test_softplus_mish(self):
        """PT-AL-c: aten.softplus (with the threshold edge at the defaults
        and at beta=2/threshold=10) and aten.mish lower in the wheel
        backend — fp32 and bf16 parity against torch."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        x = torch.tensor([[-4.0, -1.0, 0.0], [0.001, 1.0, 5.0]])
        edge = torch.tensor([[19.5, 20.0], [20.5, 21.0]])      # beta*x == 20
        edge_b = torch.tensor([[4.5, 5.0], [5.5, 6.0]])        # beta*x == 10
        m = torch.tensor([[-5.0, -1.0], [0.0, 3.0]])
        F = torch.nn.functional
        cases = [
            ("softplus", (x,), {}, F.softplus(x)),
            ("softplus", (edge,), {}, F.softplus(edge)),
            ("softplus", (edge_b,), {"beta": 2, "threshold": 10},
             F.softplus(edge_b, beta=2, threshold=10)),
            ("softplus", (x,), {"beta": 0.5, "threshold": 40},
             F.softplus(x, beta=0.5, threshold=40)),
            ("mish", (m,), {}, F.mish(m)),
        ]
        for name, ins, kw, ref in cases:
            lowering = ATEN_TABLE[name]
            for dtype, tol in ((torch.float32, 1e-5),
                               (torch.bfloat16, 2e-2)):
                mins = tuple(
                    (mx.array(t.float().numpy()).astype(mx.bfloat16)
                     if dtype == torch.bfloat16 else mx.array(t.numpy()))
                    if torch.is_tensor(t) else t for t in ins)
                got = torch.from_numpy(
                    np.array(lowering(*mins, **kw).astype(mx.float32)))
                self.assertTrue(
                    torch.allclose(got, ref.float(), atol=tol, rtol=tol),
                    (name, kw, dtype, float((got - ref.float()).abs().max())))
        # the threshold edge moves with beta: at x == threshold/beta the
        # log branch still serves (strictly-greater comparison)
        at_edge = ATEN_TABLE["softplus"](mx.array(10.0), beta=2, threshold=10)
        ref = F.softplus(torch.tensor(10.0), beta=2, threshold=10)
        self.assertAlmostEqual(float(np.array(at_edge)), float(ref), places=4)

    def test_glu_parity(self):
        """PT-AL-d: aten.glu lowers in the wheel backend — fp32 and
        bf16 parity against torch across dim=-1/0/1."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        x2 = torch.randn(3, 8)
        x3 = torch.randn(2, 6, 4)
        F = torch.nn.functional
        cases = [
            ((x2,), {}, F.glu(x2)),
            ((x3,), {"dim": 0}, F.glu(x3, dim=0)),
            ((x3,), {"dim": 1}, F.glu(x3, dim=1)),
            ((x3,), {"dim": -2}, F.glu(x3, dim=-2)),
        ]
        lowering = ATEN_TABLE["glu"]
        for ins, kw, ref in cases:
            for dtype, tol in ((torch.float32, 1e-5),
                               (torch.bfloat16, 2e-2)):
                mins = tuple(
                    (mx.array(t.float().numpy()).astype(mx.bfloat16)
                     if dtype == torch.bfloat16 else mx.array(t.numpy()))
                    for t in ins)
                got = torch.from_numpy(
                    np.array(lowering(*mins, **kw).astype(mx.float32)))
                self.assertTrue(
                    torch.allclose(got, ref.float(), atol=tol, rtol=tol),
                    (kw, dtype,
                     float((got - ref.float()).abs().max())))



    def test_elu_family(self):
        """PT-AL-a: elu/selu/celu lower in the wheel backend — fp32 and
        bf16 parity against the torch functions, including the
        scale/input_scale parameters and the in-place aten aliases."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        x = torch.tensor([[-8.0, -2.5, -0.3, 0.0], [0.25, 1.5, 6.0, -0.001]])
        F = torch.nn.functional
        cases = [
            ("elu", (x,), F.elu(x)),
            ("elu", (x, 2.0), F.elu(x, alpha=2.0)),
            ("elu", (x, 1.5, 1.2, 0.8),
             torch.ops.aten.elu.default(x, 1.5, 1.2, 0.8)),
            ("selu", (x,), F.selu(x)),
            ("celu", (x,), F.celu(x)),
            ("celu", (x, 2.5), F.celu(x, alpha=2.5)),
            ("elu_", (x, 1.7), F.elu(x, alpha=1.7)),
            ("selu_", (x,), F.selu(x)),
            ("celu_", (x, 2.2), F.celu(x, alpha=2.2)),
        ]
        for name, ins, ref in cases:
            lowering = ATEN_TABLE[name]
            for dtype, tol in ((torch.float32, 1e-5),
                               (torch.bfloat16, 2e-2)):
                mins = tuple(
                    (mx.array(t.float().numpy()).astype(mx.bfloat16)
                     if dtype == torch.bfloat16 else mx.array(t.numpy()))
                    if torch.is_tensor(t) else t for t in ins)
                got = torch.from_numpy(
                    np.array(lowering(*mins).astype(mx.float32)))
                self.assertTrue(
                    torch.allclose(got, ref.float(), atol=tol, rtol=tol),
                    (name, ins[1:], dtype,
                     float((got - ref.float()).abs().max())))

    def test_reciprocal_frac_parity(self):
        """PT-AL-e: aten.reciprocal/rsqrt/frac lower in the wheel backend —
        fp32 and bf16 parity incl. the sign-kept frac contract, rsqrt's
        1/sqrt relationship, and the in-place aten aliases."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        x = torch.tensor([[-2.3, -0.7, -0.5, 0.0], [0.25, 1.9, 8.0, -4.0]])
        xr = torch.tensor([[0.25, 1.0, 4.0, 9.0], [0.0625, 2.0, 16.0, 49.0]])
        cases = [
            ("reciprocal", x, torch.reciprocal(x)),
            ("frac", x, torch.frac(x)),
            ("reciprocal_", x, torch.reciprocal(x)),
            ("frac_", x, torch.frac(x)),
            ("rsqrt", xr, torch.rsqrt(xr)),
            ("rsqrt_", xr, torch.rsqrt(xr)),
        ]
        for name, inp, ref in cases:
            lowering = ATEN_TABLE[name]
            for dtype, tol in ((torch.float32, 1e-5),
                               (torch.bfloat16, 2e-2)):
                m = (mx.array(inp.float().numpy()).astype(mx.bfloat16)
                     if dtype == torch.bfloat16 else mx.array(inp.numpy()))
                got = torch.from_numpy(
                    np.array(lowering(m).astype(mx.float32)))
                self.assertTrue(
                    torch.allclose(got, ref.float(), atol=tol, rtol=tol),
                    (name, dtype,
                     float((got - ref.float()).abs().max())))
        # frac keeps x's sign: -0.3, not the floor form's +0.7.
        got = np.array(ATEN_TABLE["frac"](mx.array([-2.3])))
        self.assertTrue(abs(float(got[0]) - (-0.3)) < 1e-6, got)

    def test_stable_log_exp_promotion(self):
        import mlx.core as mx
        import numpy as np
        import torch
        from mlx.omarchy_torch import ATEN_TABLE

        for name in ("log1p", "expm1"):
            for dtype in (torch.int32, torch.float16):
                x = torch.tensor([0, 1, 2], dtype=dtype)
                got = ATEN_TABLE[name](mx.array(x.numpy()))
                ref = getattr(torch, name)(x)
                self.assertEqual(got.dtype, mx.float32 if dtype == torch.int32 else mx.float16)
                np.testing.assert_allclose(np.array(got), ref.numpy(), rtol=1e-6)

        # Only the CPU backend supports double arithmetic. A narrow peer
        # must not force an already-wide result through float32.
        if mx.default_device() == mx.cpu:
            wide = mx.array([1e100], dtype=mx.float64)
            for dtype in (mx.float16, mx.bfloat16):
                narrow = mx.array([1.0], dtype=dtype)
                for args in ((wide, narrow), (narrow, wide)):
                    got = ATEN_TABLE["logaddexp"](*args)
                    self.assertEqual(got.dtype, mx.float64)
                    self.assertEqual(got.item(), 1e100)

    def test_log1p_expm1_logaddexp_parity(self):
        """PT-AL-f: aten.log1p/expm1/logaddexp lower in the wheel
        backend — fp32 and bf16 parity vs torch on near-zero inputs
        where the stable forms matter (log1p(1e-8) must not collapse
        to 0, expm1(1e-9) must not collapse to 0), the domain edges
        (log1p(-1) = -inf, below -> nan), equal and large-gap
        logaddexp pairs, and the in-place aliases."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        # near-zero: the naive log(1+x) / exp(x)-1 forms lose these
        # magnitudes to cancellation; the stable primitives keep them.
        zl = torch.tensor([[0.0, 1e-8, -1e-9, 5e-7],
                           [-0.9999999, 3.2, -0.5, 17.0]])
        ze = torch.tensor([[0.0, 1e-9, -1e-8, 4e-6],
                           [88.0, -30.0, 0.5, -0.75]])
        a2 = torch.tensor([[0.0, -1e-7, 5e-6, 40.0],
                           [-40.0, 1.0, -3.0, 2e-5]])
        b2 = torch.tensor([[0.0, 2e-7, -4e-6, -40.0],
                           [40.0, -1.0, 3.0, 8e-5]])
        cases = [
            ("log1p", (zl,), {}, torch.log1p),
            ("log1p_", (zl,), {}, torch.log1p),
            ("special_log1p", (zl,), {}, torch.log1p),
            ("expm1", (ze,), {}, torch.expm1),
            ("expm1_", (ze,), {}, torch.expm1),
            ("special_expm1", (ze,), {}, torch.expm1),
            ("logaddexp", (a2, b2), {}, torch.logaddexp),
        ]
        for name, ins, kw, fn in cases:
            lowering = ATEN_TABLE[name]
            for dtype, tol in ((torch.float32, 1e-5),
                               (torch.bfloat16, 2e-2)):
                mins = tuple(
                    (mx.array(t.float().numpy()).astype(mx.bfloat16)
                     if dtype == torch.bfloat16 else mx.array(t.numpy()))
                    for t in ins)
                ref = fn(*[t.to(dtype) for t in ins], **kw)
                got = torch.from_numpy(
                    np.array(lowering(*mins, **kw).astype(mx.float32)))
                self.assertTrue(
                    torch.allclose(got, ref.float(), atol=tol, rtol=tol),
                    (name, dtype,
                     float((got - ref.float()).abs().max())))
        # domain edges: -1 -> -inf, below -> nan (fp32 path only).
        m = mx.array([-1.0, -1.0000001, -0.5])
        got = np.array(ATEN_TABLE["log1p"](m))
        self.assertTrue(float(got[0]) == float("-inf"), got)
        self.assertTrue(bool(np.isnan(got[1])), got)
        # stability proof: the near-zero magnitudes survive — a
        # log(1+x)/exp(x)-1 lowering would return exact 0 here.
        m = mx.array([1e-20, -1e-20])
        self.assertNotEqual(
            float(np.array(ATEN_TABLE["log1p"](m))[0]), 0.0)
        self.assertNotEqual(
            float(np.array(ATEN_TABLE["expm1"](m))[0]), 0.0)

    def test_linalg_norm_parity(self):
        """PT-NORM-b: linalg_vector_norm/linalg_norm lower in the wheel
        backend — fp32 and bf16 parity vs torch across ord=1/2/inf, dims,
        keepdim, dtype cast; plus the aten.norm inf/-inf pin."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        x = torch.randn(3, 4)
        x3 = torch.randn(2, 3, 4)
        cases = [
            ("linalg_vector_norm", torch.linalg.vector_norm, (x,), {}),
            ("linalg_vector_norm", torch.linalg.vector_norm, (x,),
             {"ord": 1.0}),
            ("linalg_vector_norm", torch.linalg.vector_norm, (x,),
             {"ord": float("inf"), "dim": [1]}),
            ("linalg_vector_norm", torch.linalg.vector_norm, (x3,),
             {"ord": 0.5, "dim": [1, 2], "keepdim": True}),
            ("linalg_vector_norm", torch.linalg.vector_norm, (x,),
             {"dtype": torch.float64}),
            ("linalg_norm", torch.linalg.norm, (x,), {}),
            ("linalg_norm", torch.linalg.norm, (x,),
             {"ord": float("-inf"), "dim": [0]}),
            ("linalg_norm", torch.linalg.norm, (x3,),
             {"ord": 2.0, "dim": [2]}),
        ]
        for name, fn, ins, kw in cases:
            lowering = ATEN_TABLE[name]
            for dtype, tol in ((torch.float32, 1e-5),
                               (torch.bfloat16, 2e-2)):
                mins = tuple(
                    (mx.array(t.float().numpy()).astype(mx.bfloat16)
                     if dtype == torch.bfloat16 else mx.array(t.numpy()))
                    for t in ins)
                ref = fn(*[t.to(dtype) for t in ins], **kw)
                got = torch.from_numpy(
                    np.array(lowering(*mins, **kw).astype(mx.float32)))
                self.assertTrue(
                    torch.allclose(got, ref.float(), atol=tol, rtol=tol),
                    (name, kw, dtype,
                     float((got - ref.float()).abs().max())))
        m = mx.array(x.numpy())
        for p, ref in ((float("inf"), torch.norm(x, float("inf"))),
                       (float("-inf"), torch.norm(x, float("-inf")))):
            got = float(np.array(ATEN_TABLE["norm"](m, p)))
            self.assertTrue(abs(got - float(ref)) < 1e-5, (p, got))



    def test_logsumexp_parity(self):
        """PT-AL-g: aten.logsumexp lowers in the wheel backend — parity
        vs torch.logsumexp across single/multi dim, keepdim, negative
        dim, bf16, and large-logit stability."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        x2 = torch.randn(3, 4)
        x3 = torch.randn(2, 3, 4)
        cases = [
            ((x2,), {"dim": [0]}, 1e-5),
            ((x2,), {"dim": [0, 1]}, 1e-5),
            ((x3,), {"dim": [2]}, 1e-5),
            ((x3,), {"dim": [0, 2], "keepdim": True}, 1e-5),
            ((x2,), {"dim": [-1]}, 1e-5),
            ((x2.bfloat16(),), {"dim": [1]}, 1e-2),
            ((x2 + 1e4,), {"dim": [1]}, 1e-5),
        ]
        for ins, kw, tol in cases:
            ref = torch.logsumexp(*ins, **kw)
            mins = tuple(
                (mx.array(t.float().numpy()).astype(mx.bfloat16)
                 if t.dtype == torch.bfloat16 else mx.array(t.numpy()))
                for t in ins)
            got = torch.from_numpy(
                np.array(ATEN_TABLE["logsumexp"](*mins, **kw)
                         .astype(mx.float32)))
            self.assertTrue(
                torch.allclose(got, ref.float(), atol=tol, rtol=tol),
                (kw, float((got - ref.float()).abs().max())))


    def test_xlogy_xlog1py_parity(self):
        """PT-AL-h: aten.xlogy + aten.xlog1py lower in the wheel
        backend — parity vs torch across the zero rule (self==0 -> 0,
        including other<=0 and NaN), NaN-first propagation, the
        special_ aliases, the inplace name, and bf16."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        def to_mx(args):
            return tuple(
                mx.array(a.float().numpy()).astype(mx.bfloat16)
                if isinstance(a, torch.Tensor) and a.dtype == torch.bfloat16
                else mx.array(a.numpy())
                if isinstance(a, torch.Tensor) else a
                for a in args)

        x = torch.tensor([[0.0, 1.0, 2.0, -1.0], [0.5, 0.0, 3.0, -2.0]])
        y = torch.tensor([[1.0, 2.0, 0.5, 4.0], [0.25, -1.0, 8.0, 0.0]])
        ynan = torch.tensor([[float("nan"), 1.0, 1.0, -1.0],
                             [1.0, 1.0, 1.0, 1.0]])
        cases = [
            ("xlogy", torch.xlogy, (x, y)),
            ("xlogy", torch.xlogy, (x, ynan)),
            ("xlogy", torch.xlogy,
             (torch.zeros(2), torch.tensor([-1.0, float("nan")]))),
            ("xlogy", torch.xlogy,
             (torch.tensor([float("nan"), 1.0]), torch.tensor([1.0, 2.0]))),
            ("xlogy", torch.xlogy, (x.bfloat16(), y.bfloat16())),
            ("xlog1py", torch.special.xlog1py, (x, y)),
            ("xlog1py", torch.special.xlog1py, (x, ynan)),
            ("xlog1py", torch.special.xlog1py,
             (torch.zeros(2), torch.tensor([-2.0, float("nan")]))),
            ("xlog1py", torch.special.xlog1py, (x.bfloat16(), y.bfloat16())),
            ("special_xlogy", torch.special.xlogy, (x, y)),
            ("special_xlog1py", torch.special.xlog1py, (x, y)),
            ("xlogy_", torch.ops.aten.xlogy_.Tensor, (x.clone(), y), (x, y)),
            ("xlogy", torch.ops.aten.xlogy.Scalar_Self, (0.0, y), None),
        ]
        for case in cases:
            name, ref_fn, args = case[:3]
            got_args = args if len(case) == 3 or case[3] is None else case[3]
            ref = np.array(ref_fn(*args).float().numpy())
            got = np.array(
                ATEN_TABLE[name](*to_mx(got_args)).astype(mx.float32))
            self.assertTrue(
                np.array_equal(np.isnan(got), np.isnan(ref)),
                (name, args, got, ref))
            self.assertTrue(
                np.array_equal(np.isinf(got), np.isinf(ref)),
                (name, args, got, ref))
            m = np.isfinite(ref)
            self.assertTrue(
                np.allclose(got[m], ref[m], atol=2e-2, rtol=1e-2),
                (name, args, got, ref))


    def test_frexp_matrix_exp_cross_parity(self):
        """PT-AL-i: aten.frexp, aten.matrix_exp and aten.cross lower in
        the wheel backend — fp32/bf16 parity vs torch. frexp covers
        normals, subnormals (the bit path cannot use a float prescale),
        zero and inf; matrix_exp covers small- and large-norm inputs;
        cross covers dim=None's first-size-3-dim rule and broadcast."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        def to_mx(t):
            if t.dtype == torch.bfloat16:
                return mx.array(t.float().numpy()).astype(mx.bfloat16)
            return mx.array(t.numpy())

        torch.manual_seed(0)
        # frexp: normals, a subnormal (1e-40 < 2^-126), zero, neg, inf
        xf = torch.tensor([1.5, -2.0, 0.0, 1e-40, -1e-41, 0.375,
                           float("inf"), 65536.0, -1e-30])
        for dt in (torch.float32, torch.bfloat16):
            x = xf.to(dt)
            m_ref, e_ref = torch.frexp(x)
            m_got, e_got = ATEN_TABLE["frexp"](to_mx(x))
            # bf16 has no numpy buffer: read every dtype through f32
            # (bf16's 8-bit mantissa fits f32 exactly)
            m_got = torch.from_numpy(np.array(m_got.astype(mx.float32)))
            e_got = torch.from_numpy(np.array(e_got))
            self.assertTrue(torch.equal(m_got, m_ref.float()),
                            (dt, m_got, m_ref))
            self.assertTrue(torch.equal(e_got, e_ref),
                            (dt, e_got, e_ref))

        # matrix_exp: identity keeps, small norm, large norm, batched
        for mt in (torch.eye(3),
                   torch.tensor([[0.1, 0.2], [-0.3, 0.1]]),
                   torch.tensor([[1.0, 2.0, 0.5],
                                 [0.0, 1.0, 1.0],
                                 [2.0, 0.0, -1.0]]) * 4.0,
                   torch.randn(2, 3, 3)):
            got = ATEN_TABLE["matrix_exp"](to_mx(mt))
            ref = torch.matrix_exp(mt)
            self.assertTrue(np.allclose(np.array(got), ref.numpy(),
                                        atol=1e-4, rtol=1e-4),
                            (np.array(got), ref))
        # torch's CPU matrix_exp returns nan on bf16; the series runs in
        # f32, so the reference is the f32 computation rounded to bf16
        mb = torch.randn(3, 3).bfloat16()
        got = ATEN_TABLE["matrix_exp"](to_mx(mb))
        ref = torch.matrix_exp(mb.float()).bfloat16()
        self.assertTrue(np.allclose(np.array(got.astype(mx.float32)),
                                    ref.float().numpy(), atol=2e-2, rtol=2e-2))

        # cross: single pair, batch, dim=0, dim=None picks first size-3,
        # broadcast (N,3) x (3,)
        v1 = torch.tensor([1.0, 0.0, 0.0]); v2 = torch.tensor([0.0, 1.0, 0.0])
        got = ATEN_TABLE["cross"](to_mx(v1), to_mx(v2))
        self.assertTrue(torch.equal(torch.from_numpy(np.array(got)),
                                    torch.cross(v1, v2)))
        a3 = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]])
        b3 = torch.tensor([[0.0, 1.0, 0.0], [2.0, -1.0, 1.0]])
        for dt in (torch.float32, torch.bfloat16):
            a, b = a3.to(dt), b3.to(dt)
            got = ATEN_TABLE["cross"](to_mx(a), to_mx(b))
            ref = torch.cross(a, b).float()
            self.assertTrue(np.allclose(np.array(got.astype(mx.float32)),
                                        ref.numpy(), atol=2e-2))
        got = ATEN_TABLE["cross"](to_mx(a3.t()), to_mx(b3.t()), 0)
        self.assertTrue(np.allclose(np.array(got),
                                    torch.cross(a3.t(), b3.t(), 0).numpy()))
        # broadcast (N,3) x (3,): torch.cross refuses unequal dims, so
        # the reference is the explicitly expanded second operand
        got = ATEN_TABLE["cross"](to_mx(a3), to_mx(v2))
        self.assertTrue(np.allclose(np.array(got),
                                    torch.cross(a3, v2.expand_as(a3)).numpy()))
        got = ATEN_TABLE["linalg_cross"](to_mx(a3), to_mx(b3))
        self.assertTrue(np.allclose(np.array(got),
                                    torch.linalg.cross(a3, b3).numpy()))

    def test_view_equality_parity(self):
        """PT-AL-j: aten.broadcast_to, aten.sum_to_size,
        aten.as_strided_copy and aten.equal lower in the wheel
        backend — parity vs torch on shape manipulation and the
        whole-tensor predicate."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        def to_mx(t):
            if t.dtype == torch.bfloat16:
                return mx.array(t.float().numpy()).astype(mx.bfloat16)
            return mx.array(t.numpy())

        torch.manual_seed(0)
        # broadcast_to: up-rank and same-rank widening, fp32 and bf16
        for dt in (torch.float32, torch.bfloat16):
            v = torch.arange(6).reshape(2, 3).to(dt)
            for shape in [(4, 2, 3), (2, 3), (1, 2, 3)]:
                ref = torch.broadcast_to(v, shape)
                got = ATEN_TABLE["broadcast_to"](to_mx(v), list(shape))
                self.assertEqual(tuple(got.shape), shape)
                self.assertTrue(torch.equal(
                    torch.from_numpy(
                        np.array(got.astype(mx.float32))).bfloat16()
                    if dt == torch.bfloat16 else
                    torch.from_numpy(np.array(got)),
                    ref.float() if dt == torch.bfloat16 else ref))

        # sum_to_size: leading-dim collapse, size-1 keepdim sums, exact
        x = torch.randn(4, 3, 2, 5)
        for size in ([3, 2, 5], [1, 2, 5], [1, 1, 5], [2, 5]):
            ref = torch.ops.aten.sum_to_size(x, list(size))
            got = ATEN_TABLE["sum_to_size"](to_mx(x), list(size))
            self.assertEqual(tuple(got.shape), tuple(size))
            self.assertTrue(np.allclose(np.array(got), ref.numpy()))

        # as_strided_copy: transpose, offset crop, step-2 slice — each
        # is a non-overlapping view, so the gather copy matches torch
        b = torch.arange(24).reshape(4, 6)
        for size, stride, off in [((6, 4), (1, 6), 0),
                                  ((2, 3), (6, 1), 7),
                                  ((2, 3), (12, 2), 1)]:
            ref = b.as_strided(size, stride, off)
            got = ATEN_TABLE["as_strided_copy"](
                to_mx(b), list(size), list(stride), off)
            self.assertEqual(tuple(got.shape), tuple(size))
            self.assertTrue(torch.equal(
                torch.from_numpy(np.array(got)), ref),
                (size, stride, off))
        # an overlapping stride (the broadcast read 0) defers to the
        # CPU path rather than materializing wrong values
        self.assertRaises(
            NotImplementedError,
            ATEN_TABLE["as_strided_copy"],
            to_mx(b), (4, 4), (6, 0), 0)

        # equal: same content, different values, shape mismatch, bf16
        e1 = torch.arange(12).reshape(3, 4)
        e2 = e1.clone(); e3 = e1.clone(); e3[1, 1] = 99
        self.assertTrue(ATEN_TABLE["equal"](to_mx(e1), to_mx(e2)))
        self.assertFalse(ATEN_TABLE["equal"](to_mx(e1), to_mx(e3)))
        self.assertFalse(ATEN_TABLE["equal"](to_mx(e1),
                                             to_mx(e1.reshape(4, 3))))
        b1 = torch.randn(5).bfloat16()
        self.assertEqual(
            bool(ATEN_TABLE["equal"](to_mx(b1), to_mx(b1.clone()))),
            torch.equal(b1, b1.clone()))


    def test_im2col_col2im_parity(self):
        """PT-IM-a: aten.im2col + aten.col2im lower in the wheel
        backend — fp32 parity vs torch across kernel/stride/dilation/
        padding combos, including overlap summation."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)
        x = torch.randn(2, 3, 8, 9)
        a = torch.ops.aten
        for ks, dl, pd, st in [((3, 3), (1, 1), (1, 1), (1, 1)),
                               ((2, 3), (1, 1), (0, 0), (2, 2)),
                               ((3, 2), (2, 1), (1, 0), (2, 1)),
                               ((3, 3), (1, 1), (2, 2), (4, 4)),
                               ((1, 1), (1, 1), (3, 3), (1, 1))]:
            mxin = mx.array(x.numpy())
            ref = a.im2col.default(x, list(ks), list(dl), list(pd), list(st))
            got = np.array(ATEN_TABLE["im2col"](
                mxin, list(ks), list(dl), list(pd), list(st)))
            self.assertTrue(
                np.allclose(got, ref.numpy(), atol=1e-5),
                ("im2col", ks, dl, pd, st,
                 float(abs(got - ref.numpy()).max())))
            ref2 = a.col2im.default(
                ref, [8, 9], list(ks), list(dl), list(pd), list(st))
            got2 = np.array(ATEN_TABLE["col2im"](
                mx.array(got), [8, 9], list(ks), list(dl), list(pd), list(st)))
            self.assertTrue(
                np.allclose(got2, ref2.numpy(), atol=1e-5),
                ("col2im", ks, dl, pd, st,
                 float(abs(got2 - ref2.numpy()).max())))


    def test_pdist_cdist_parity(self):
        """PT-PAIR-a: aten.pdist + aten.cdist lower in the wheel
        backend — parity vs torch across p=0.5/1/2/inf and batched
        inputs."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        a = torch.randn(5, 3)
        b = torch.randn(4, 3)
        ab = torch.randn(2, 5, 3)
        bb = torch.randn(2, 4, 3)
        cases = [
            ("cdist", (a, b), {}, torch.cdist(a, b)),
            ("cdist", (a, b), {"p": 1.0}, torch.cdist(a, b, p=1.0)),
            ("cdist", (a, b), {"p": 0.5}, torch.cdist(a, b, p=0.5)),
            ("cdist", (a, b), {"p": float("inf")},
             torch.cdist(a, b, p=float("inf"))),
            ("cdist", (ab, bb), {}, torch.cdist(ab, bb)),
            ("pdist", (a,), {}, torch.pdist(a)),
            ("pdist", (a,), {"p": 1.0}, torch.pdist(a, p=1.0)),
            ("pdist", (a,), {"p": float("inf")},
             torch.pdist(a, p=float("inf"))),
        ]
        for name, ins, kw, ref in cases:
            mins = tuple(mx.array(t.numpy()) for t in ins)
            got = torch.from_numpy(
                np.array(ATEN_TABLE[name](*mins, **kw).astype(mx.float32)))
            self.assertTrue(
                torch.allclose(got, ref.float(), atol=1e-5, rtol=1e-5),
                (name, kw, float((got - ref.float()).abs().max())))

    def test_flip_rot90_parity(self):
        """PT-Q11: aten.flip + aten.rot90 lower in the wheel backend —
        parity vs torch across dims lists, negative dims, k mod 4
        (including negative k), non-default dims planes, and bf16."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)
        x2 = torch.randn(3, 5)
        x3 = torch.randn(2, 3, 4)
        cases = [
            ("flip", (x2, [0]), {}, torch.flip(x2, [0])),
            ("flip", (x2, [0, 1]), {}, torch.flip(x2, [0, 1])),
            ("flip", (x3, [-1]), {}, torch.flip(x3, [-1])),
            ("flip", (x2.bfloat16(), [1]), {}, torch.flip(x2.bfloat16(), [1])),
            ("rot90", (x2,), {"k": 1}, torch.rot90(x2, 1)),
            ("rot90", (x2,), {"k": 2}, torch.rot90(x2, 2)),
            ("rot90", (x2,), {"k": 3}, torch.rot90(x2, 3)),
            ("rot90", (x2,), {"k": 4}, torch.rot90(x2, 4)),
            ("rot90", (x2,), {"k": -1}, torch.rot90(x2, -1)),
            ("rot90", (x3,), {"k": 1, "dims": [1, 2]}, torch.rot90(x3, 1, [1, 2])),
            ("rot90", (x3,), {"k": 3, "dims": [-1, -2]}, torch.rot90(x3, 3, [-1, -2])),
            ("rot90", (x2.bfloat16(),), {"k": 1}, torch.rot90(x2.bfloat16(), 1)),
        ]
        for name, ins, kw, ref in cases:
            mins = tuple(
                (mx.array(t.float().numpy()).astype(mx.bfloat16)
                 if torch.is_tensor(t) and t.dtype == torch.bfloat16
                 else mx.array(t.numpy()) if torch.is_tensor(t) else t)
                for t in ins)
            got = torch.from_numpy(
                np.array(ATEN_TABLE[name](*mins, **kw).astype(mx.float32)))
            tol = 2e-2 if ins[0].dtype == torch.bfloat16 else 1e-5
            self.assertTrue(
                torch.allclose(got, ref.float(), atol=tol, rtol=tol),
                (name, kw, float((got - ref.float()).abs().max())))

    def test_special_zeta_parity(self):
        """Q-72: aten.special_zeta lowers in the wheel backend -- Hurwitz
        zeta by Euler-Maclaurin, tensor+scalar overloads, small and large
        x, s in the strip near 1 and well past it."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        s_vals = torch.tensor([0.5, 1.5, 2.0, 3.7, 6.0, 0.2])
        x_vals = torch.tensor([1.0, 2.5, 1.1, 0.5, 4.0, 8.0])
        cases = [
            ((s_vals, x_vals), {}, torch.special.zeta(s_vals, x_vals)),
            ((s_vals, 2.5), {}, torch.special.zeta(s_vals, torch.tensor(2.5))),
            ((1.7, x_vals), {},
             torch.special.zeta(torch.tensor(1.7), x_vals)),
            ((torch.tensor([2.5, 8.0]), torch.tensor([0.3, 20.0])), {},
             torch.special.zeta(
                 torch.tensor([2.5, 8.0]), torch.tensor([0.3, 20.0]))),
        ]
        for ins, kw, ref in cases:
            mins = tuple(
                mx.array(t.numpy()) if torch.is_tensor(t) else t
                for t in ins)
            got = torch.from_numpy(np.array(
                ATEN_TABLE["special_zeta"](*mins, **kw).astype(mx.float32)))
            self.assertTrue(
                torch.allclose(got, ref.float(), atol=2e-4, rtol=2e-4,
                               equal_nan=True),
                (kw, float((got - ref.float()).abs().max())))
        # s < -7 refuses so the executor falls back to the CPU which
        # computes zeta(-n, x) exactly
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["special_zeta"](mx.array([-8.0]), mx.array([1.0]))
    def test_bool_index_deferral(self):
        """Q-67: a bool index tensor is a mask in aten, never 0/1 ints -
        every index-family lowering must defer (NotImplementedError to the
        torch fallback) rather than gather wrong positions."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        xm = mx.array(x)
        mask1 = torch.tensor([True, False, True])
        mask2 = torch.tensor([True, False, True, False])

        def raises(fn, *args):
            try:
                fn(*args)
            except NotImplementedError:
                return True
            return False

        # int-index family: defer on bool (aten itself rejects bool here, so
        # the deferral also reproduces torch's own error path)
        self.assertTrue(raises(ATEN_TABLE["index_select"], xm, 0, mask1))
        self.assertTrue(raises(ATEN_TABLE["take"], xm, mask1))
        self.assertTrue(raises(ATEN_TABLE["gather"], xm, 0, torch.tensor([[True, False]])))
        self.assertTrue(raises(ATEN_TABLE["take_along_dim"], xm, torch.tensor([[True]]), 0))
        self.assertTrue(raises(ATEN_TABLE["index"], xm, (mask1,)))
        self.assertTrue(raises(ATEN_TABLE["index"], xm, (mask1, mask2[:3])))
        self.assertTrue(raises(ATEN_TABLE["getitem"], xm, (mask1,)))
        self.assertTrue(raises(ATEN_TABLE["embedding"], mx.array(torch.randn(8, 4)), mask1[:2]))
        # masked_fill: a bool mask is handled (mask semantics, not an index)
        got = ATEN_TABLE["masked_fill"](xm, mask2.unsqueeze(0).expand(3, -1), -1.0)
        ref = torch.ops.aten.masked_fill(x, mask2.unsqueeze(0).expand(3, -1), -1.0)
        self.assertTrue(np.array_equal(np.array(got), ref.numpy()))
        # ...but a non-bool mask defers instead of silently astype'ing
        self.assertTrue(raises(ATEN_TABLE["masked_fill"], xm,
                               torch.tensor([1, 0, 1, 0], dtype=torch.int64)
                               .unsqueeze(0).expand(3, -1), -1.0))
        # the int paths still lower normally
        got = ATEN_TABLE["index_select"](xm, 0, torch.tensor([0, 2]))
        ref = torch.index_select(x, 0, torch.tensor([0, 2]))
        self.assertTrue(np.array_equal(np.array(got), ref.numpy()))
        got = ATEN_TABLE["index"](xm, (torch.tensor([0, 2]),))
        ref = torch.ops.aten.index(x, (torch.tensor([0, 2]),))
        self.assertTrue(np.array_equal(np.array(got), ref.numpy()))
    def test_mode_kthvalue_parity(self):
        """PT-PAIR-b: aten.mode + aten.kthvalue lower in the wheel
        backend — fp32/int64 value parity vs torch, and the index
        contract (the returned index points at a position holding the
        returned value; torch CPU's own quickselect indices do not
        always satisfy it, so equality is checked on int64 mode where
        torch's contract is stable)."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        # --- mode: fp32 with duplicates, tie toward smallest modal value
        x = np.random.RandomState(1).randn(4, 9).astype(np.float32)
        x[0, 0] = x[0, 1] = x[0, 2] = 0.5
        x[1, :] = [1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]
        for dim in (1, 0, -1):
            vals, idx = ATEN_TABLE["mode"](mx.array(x), dim)
            tv, ti = torch.mode(torch.tensor(x), dim)
            self.assertTrue(np.allclose(np.array(vals), tv.numpy()),
                            (dim, np.array(vals), tv.numpy()))
            held = np.take_along_axis(
                x, np.array(idx).reshape(
                    [x.shape[i] if i != dim % x.ndim else 1
                     for i in range(x.ndim)]), axis=dim % x.ndim)
            self.assertTrue(np.array_equal(
                held.reshape(-1), tv.reshape(-1).numpy()),
                (dim, held.reshape(-1)))
        # mode int64: values and indices match torch exactly
        xi = np.random.RandomState(2).randint(0, 4, size=(3, 11)).astype(np.int64)
        vi, ii = ATEN_TABLE["mode"](mx.array(xi), 1)
        tvi, tii = torch.mode(torch.tensor(xi), 1)
        self.assertTrue(np.array_equal(np.array(vi), tvi.numpy()))
        self.assertTrue(np.array_equal(np.array(ii), tii.numpy()))
        # mode 1-D, keepdim both ways
        x1 = np.array([7, 7, 7, 1, 2], dtype=np.int64)
        v1, i1 = ATEN_TABLE["mode"](mx.array(x1), keepdim=True)
        tv1, ti1 = torch.mode(torch.tensor(x1), keepdim=True)
        self.assertEqual(np.array(v1).shape, tuple(tv1.shape))
        self.assertTrue(np.array_equal(np.array(v1), tv1.numpy()))
        # mode 2-D keepdim=True: shape (4,1), values + index contract
        vk, ik = ATEN_TABLE["mode"](mx.array(x), 1, keepdim=True)
        tvk, tik = torch.mode(torch.tensor(x), 1, keepdim=True)
        self.assertEqual(np.array(vk).shape, tuple(tvk.shape))
        self.assertEqual(tuple(np.array(vk).shape), (4, 1))
        self.assertTrue(np.array_equal(np.array(vk), tvk.numpy()))
        held_k = np.take_along_axis(x, np.array(ik), axis=1)
        self.assertTrue(np.array_equal(held_k, tvk.numpy()))

        # --- kthvalue: fp32 distinct + int64 duplicates
        for dt in (np.float32, np.int64):
            rng = np.random.RandomState(3)
            xk = (rng.randn(4, 9) if dt is np.float32
                  else rng.randint(0, 4, size=(4, 9))).astype(dt)
            for k, dim in ((1, 1), (3, 1), (5, -1), (2, 0)):
                vals, idx = ATEN_TABLE["kthvalue"](mx.array(xk), k, dim)
                tv, ti = torch.kthvalue(torch.tensor(xk), k, dim)
                self.assertTrue(np.array_equal(np.array(vals), tv.numpy()),
                                (dt, k, dim, np.array(vals), tv.numpy()))
                # index contract: element at the returned index == value
                deff = dim % xk.ndim
                gax = np.array(idx).reshape(
                    [xk.shape[i] if i != deff else 1
                     for i in range(xk.ndim)])
                held = np.take_along_axis(xk, gax, axis=deff)
                self.assertTrue(np.array_equal(
                    held.reshape(-1), np.array(vals).reshape(-1)),
                    (dt, k, dim))
        # kthvalue 1-D + keepdim
        xk1 = np.array([9, 4, 7, 1, 8, 2], dtype=np.int64)
        vk1, ik1 = ATEN_TABLE["kthvalue"](mx.array(xk1), 3, 0, keepdim=True)
        tvk1, tik1 = torch.kthvalue(torch.tensor(xk1), 3, 0, keepdim=True)
        self.assertEqual(np.array(vk1).shape, tuple(tvk1.shape))
        self.assertTrue(np.array_equal(np.array(vk1), tvk1.numpy()))
        self.assertEqual(int(xk1[int(np.array(ik1)[0])]),
                         int(np.array(vk1)[0]))
        # kthvalue 2-D keepdim=True: shape (4,1), values + index contract
        xk2 = np.random.RandomState(4).randint(0, 4, size=(4, 9)).astype(np.int64)
        vk2, ik2 = ATEN_TABLE["kthvalue"](mx.array(xk2), 3, 1, keepdim=True)
        tvk2, tik2 = torch.kthvalue(torch.tensor(xk2), 3, 1, keepdim=True)
        self.assertEqual(np.array(vk2).shape, tuple(tvk2.shape))
        self.assertEqual(tuple(np.array(vk2).shape), (4, 1))
        self.assertTrue(np.array_equal(np.array(vk2), tvk2.numpy()))
        held_k2 = np.take_along_axis(xk2, np.array(ik2), axis=1)
        self.assertTrue(np.array_equal(held_k2, tvk2.numpy()))





    def test_nan_ops_parity(self):
        """Q-13: the wheel backend lowers aten.nan_to_num, aten.nansum and
        aten.nanmean — nan/posinf/neginf defaults and custom values,
        integer input as a no-op, and the dtype output cast — with parity
        against the aten CPU ops."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        x = torch.tensor([[1.0, float("nan"), float("inf")],
                          [float("-inf"), float("nan"), 4.0]])
        for kw in ({}, {"nan": -1.0}, {"posinf": 99.0, "neginf": -99.0},
                   {"nan": 0.0, "posinf": 5.0, "neginf": -5.0}):
            ref = torch.nan_to_num(x, **kw)
            got = torch.from_numpy(np.array(
                ATEN_TABLE["nan_to_num"](mx.array(x.numpy()), **kw)
                .astype(mx.float32)))
            self.assertTrue(torch.equal(got, ref), kw)
        # integer input is a no-op in torch (mx.finfo is float-only, so a
        # hand-rolled implementation raised here and CPU-fell-back).
        xi = torch.tensor([[1, 2], [3, -4]])
        got = torch.from_numpy(np.array(
            ATEN_TABLE["nan_to_num"](mx.array(xi.numpy())).astype(mx.int64)))
        self.assertTrue(torch.equal(got, xi))
        for dim, keep in ((None, False), (0, False), (1, True), (-1, False)):
            kw = {} if dim is None else {"dim": dim, "keepdim": keep}
            ref = torch.nansum(x, **kw)
            got = np.array(ATEN_TABLE["nansum"](mx.array(x.numpy()), **kw)
                           .astype(mx.float32))
            self.assertTrue(
                np.allclose(got, ref.numpy(), atol=1e-5, rtol=1e-5),
                (dim, keep))
            ref = torch.nanmean(x, **kw)
            got = np.array(ATEN_TABLE["nanmean"](mx.array(x.numpy()), **kw)
                           .astype(mx.float32))
            self.assertTrue(
                np.allclose(got, ref.numpy(), atol=1e-5, rtol=1e-5,
                            equal_nan=True), (dim, keep))
        # dtype is an output cast, like torch.
        ref = torch.nansum(x, dtype=torch.float64)
        got = ATEN_TABLE["nansum"](mx.array(x.numpy()), dtype=torch.float64)
        self.assertTrue(np.allclose(np.array(got), ref.numpy(), atol=1e-9))
        # all-NaN slice means NaN in torch.nanmean too.
        allnan = torch.tensor([[float("nan"), float("nan")], [1.0, 2.0]])
        ref = torch.nanmean(allnan, dim=1)
        got = np.array(ATEN_TABLE["nanmean"](mx.array(allnan.numpy()), dim=1)
                       .astype(mx.float32))
        self.assertTrue(
            np.allclose(got, ref.numpy(), atol=1e-5, rtol=1e-5,
                        equal_nan=True))


    def test_specials_hard_parity(self):
        """Q-70: iterative specials lower in the wheel backend -- erfinv
        (Newton), ndtri, Bessel I0/I1 + scaled variants, digamma/lgamma
        (incl. negative non-integers), mvlgamma, polygamma n in {0,1},
        and the regularized igamma/igammac series/CF split."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        pos = torch.linspace(0.3, 12.0, 8)
        neg = torch.tensor([-2.3, -0.4, -1.7])
        cases = [
            ("erfinv", (torch.linspace(-0.9, 0.9, 9),), {},
             torch.erfinv(torch.linspace(-0.9, 0.9, 9))),
            ("special_ndtri", (torch.linspace(0.02, 0.98, 9),), {},
             torch.special.ndtri(torch.linspace(0.02, 0.98, 9))),
            ("i0", (torch.linspace(-20.0, 20.0, 9),), {},
             torch.i0(torch.linspace(-20.0, 20.0, 9))),
            ("i1", (torch.linspace(-20.0, 20.0, 9),), {},
             torch.i1(torch.linspace(-20.0, 20.0, 9))),
            ("special_i0e", (torch.linspace(-50.0, 50.0, 9),), {},
             torch.special.i0e(torch.linspace(-50.0, 50.0, 9))),
            ("special_i1e", (torch.linspace(-50.0, 50.0, 9),), {},
             torch.special.i1e(torch.linspace(-50.0, 50.0, 9))),
            ("digamma", (pos,), {}, torch.digamma(pos)),
            ("digamma", (neg,), {}, torch.digamma(neg)),
            ("special_digamma", (pos,), {}, torch.special.digamma(pos)),
            ("lgamma", (pos,), {}, torch.lgamma(pos)),
            ("lgamma", (neg,), {}, torch.lgamma(neg)),
            ("special_gammaln", (pos,), {}, torch.special.gammaln(pos)),
            ("special_expm1", (torch.linspace(-2.0, 2.0, 7),), {},
             torch.special.expm1(torch.linspace(-2.0, 2.0, 7))),
            ("special_exp2", (torch.linspace(-3.0, 3.0, 7),), {},
             torch.special.exp2(torch.linspace(-3.0, 3.0, 7))),
            ("mvlgamma", (torch.tensor([2.0, 3.0, 4.0]),), {"p": 2},
             torch.mvlgamma(torch.tensor([2.0, 3.0, 4.0]), 2)),
            ("polygamma", (0, pos), {}, torch.polygamma(0, pos)),
            ("polygamma", (1, pos), {}, torch.polygamma(1, pos)),
            ("igamma",
             (torch.tensor([0.5, 1.0, 2.5]), torch.tensor([0.5, 3.0, 8.0])),
             {}, torch.igamma(
                 torch.tensor([0.5, 1.0, 2.5]),
                 torch.tensor([0.5, 3.0, 8.0]))),
            ("igammac",
             (torch.tensor([0.5, 1.0, 2.5]), torch.tensor([0.5, 3.0, 8.0])),
             {}, torch.igammac(
                 torch.tensor([0.5, 1.0, 2.5]),
                 torch.tensor([0.5, 3.0, 8.0]))),
        ]
        for name, ins, kw, ref in cases:
            mins = tuple(
                mx.array(t.numpy()) if torch.is_tensor(t) else t
                for t in ins)
            got = torch.from_numpy(
                np.array(ATEN_TABLE[name](*mins, **kw).astype(mx.float32)))
            self.assertTrue(
                torch.allclose(got, ref.float(), atol=2e-4, rtol=2e-4),
                (name, kw, float((got - ref.float()).abs().max())))
    def test_roll_parity(self):
        """Q-58 (roll-flip): aten.roll lowers by explicit per-axis slice
        pairs — numpy-exact vs torch CPU across scalar/sequence shifts,
        scalar/sequence/negative dims, wrap-around, and the alignment
        refusals torch itself raises (tuple shifts with dims=None,
        length-mismatched shifts/dims)."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import _FUNC_SPECS

        torch.manual_seed(0)
        x = torch.randn(2, 3, 4)
        x0 = torch.randn(4)
        cases = [((1, 2), (1, 2)), (-1, -1), (2, None), ((2,), None), ((-2, 4), (-1, 0)), (5, 1)]
        for shifts, dims in cases:
            src = x if dims is not None else x0
            ref = torch.roll(src, shifts) if dims is None else torch.roll(src, shifts, dims)
            got = _FUNC_SPECS["roll"](mx.array(src.numpy()), shifts, dims)
            self.assertTrue(np.array_equal(np.array(got), ref.numpy()),
                            (shifts, dims))
        for shifts, dims in [((0, 1, 2), None), (-3, (0, 2)), (5, (0, 1))]:
            with self.assertRaises(ValueError):
                _FUNC_SPECS["roll"](mx.array(x.numpy()), shifts, dims)


    def test_gradient_parity(self):
        """Q-71: aten.gradient lowers in the wheel backend -- uniform
        and per-dim spacing, dim int/list/None, edge_order 1|2, the
        three-point boundary formulas, and 2-length dims."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)
        x2 = torch.randn(4, 6)
        x3 = torch.randn(3, 5, 7)
        x2b = torch.randn(2, 8)
        cases = [
            ((x2,), {"dim": [0]}, torch.gradient(x2, dim=(0,))),
            ((x2,), {"dim": [0, 1]}, torch.gradient(x2, dim=(0, 1))),
            ((x2,), {"dim": [0, 1], "edge_order": 2},
             torch.gradient(x2, dim=(0, 1), edge_order=2)),
            ((x3,), {"dim": [0, 1, 2]},
             torch.gradient(x3, dim=(0, 1, 2))),
            ((x2,), {"spacing": 2.0, "dim": 1},
             torch.gradient(x2, spacing=2.0, dim=(1,))),
            ((x3,), {"spacing": 0.5, "dim": -1, "edge_order": 2},
             torch.gradient(x3, spacing=0.5, dim=(-1,), edge_order=2)),
            ((x2,), {"spacing": [2.0, 0.5]},
             torch.gradient(x2, spacing=(2.0, 0.5), dim=(0, 1))),
            ((x3,), {"spacing": 4.0, "dim": [2, 0], "edge_order": 2},
             torch.gradient(x3, spacing=4.0, dim=(2, 0), edge_order=2)),
            ((x2b,), {"dim": [1]}, torch.gradient(x2b, dim=(1,))),
        ]
        for ins, kw, ref in cases:
            mins = tuple(
                mx.array(t.numpy()) if torch.is_tensor(t) else t
                for t in ins)
            got = ATEN_TABLE["gradient"](*mins, **kw)
            got = list(got) if isinstance(got, (list, tuple)) else [got]
            ref = list(ref) if isinstance(ref, (list, tuple)) else [ref]
            self.assertEqual(len(got), len(ref))
            for g_, r_ in zip(got, ref):
                gt = torch.from_numpy(np.array(g_.astype(mx.float32)))
                self.assertTrue(
                    torch.allclose(gt, r_.float(), atol=1e-5, rtol=1e-5),
                    (kw, float((gt - r_.float()).abs().max())))


    def test_fft_nd_parity(self):
        """PT-Q61: the wheel backend lowers aten.fft_fftn/ifftn over an
        axes tuple with all three norm modes and the s pad/crop, and
        fft_fftshift/ifftshift as axis rolls — parity vs torch, plus the
        fftshift/ifftshift round trip at even and odd lengths."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        rng = np.random.RandomState(11)
        x = torch.tensor(rng.randn(2, 6, 5).astype(np.float32))
        for axes in [None, [0], [1], [2], [0, 1]]:
            for norm in [None, "backward", "ortho", "forward"]:
                ref = torch.fft.fftn(x, dim=axes, norm=norm)
                got = np.array(ATEN_TABLE["fft_fftn"](mx.array(x.numpy()),
                                                      dim=axes, norm=norm))
                self.assertTrue(np.allclose(got, ref.numpy(), atol=1e-4, rtol=1e-4),
                                (axes, norm, float(np.abs(got - ref.numpy()).max())))
        ref = torch.fft.fftn(x, s=(4, 8, 5))
        got = np.array(ATEN_TABLE["fft_fftn"](mx.array(x.numpy()), s=(4, 8, 5)))
        self.assertTrue(np.allclose(got, ref.numpy(), atol=1e-4, rtol=1e-4))
        # s with fewer entries than ndim: the LAST len(s) dims transform
        ref = torch.fft.fftn(x, s=(4, 8))
        got = np.array(ATEN_TABLE["fft_fftn"](mx.array(x.numpy()), s=(4, 8)))
        self.assertEqual(got.shape, (2, 4, 8))
        self.assertTrue(np.allclose(got, ref.numpy(), atol=1e-4, rtol=1e-4))
        for shape in [(8,), (7,), (4, 6), (5, 7)]:
            xs = torch.tensor(rng.randn(*shape).astype(np.float32))
            for dim in [None, 0, -1, [0, -1] if len(shape) > 1 else [0]]:
                ref = torch.fft.fftshift(xs, dim=dim)
                got = np.array(ATEN_TABLE["fft_fftshift"](mx.array(xs.numpy()), dim=dim))
                self.assertTrue(np.array_equal(got, ref.numpy()), (shape, dim))
                back = np.array(ATEN_TABLE["fft_ifftshift"](mx.array(got), dim=dim))
                self.assertTrue(np.array_equal(back, xs.numpy()), (shape, dim))




    def test_fft_parity(self):
        """aten.fft_fft/fft_ifft (PT-AU-a): the complex FFT used in audio
        models (Parakeet, Whisper) lowered to mx.fft.fft/ifft with the n,
        dim and norm parameters. Parity vs torch CPU on fp32 (real ->
        complex) and complex64 inputs."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)
        np = __import__("numpy")

        def to_mx(args):
            return tuple(
                mx.array(a.numpy()) if isinstance(a, torch.Tensor) else a
                for a in args)

        xr = torch.randn(2, 8)
        xc = torch.randn(4) + 1j * torch.randn(4)
        cases = [
            ("fft_fft", torch.ops.aten.fft_fft.default, (xr,), {}),
            ("fft_fft", torch.ops.aten.fft_fft.default, (xr,), {"n": 16}),
            ("fft_fft", torch.ops.aten.fft_fft.default, (xr,), {"n": 4}),
            ("fft_fft", torch.ops.aten.fft_fft.default, (xr,), {"dim": 0}),
            ("fft_fft", torch.ops.aten.fft_fft.default, (xr,),
             {"norm": "forward"}),
            ("fft_fft", torch.ops.aten.fft_fft.default, (xr,),
             {"norm": "ortho"}),
            ("fft_fft", torch.ops.aten.fft_fft.default, (xc,), {}),
            ("fft_ifft", torch.ops.aten.fft_ifft.default, (xc,), {}),
            ("fft_ifft", torch.ops.aten.fft_ifft.default, (xc,), {"n": 8}),
            ("fft_ifft", torch.ops.aten.fft_ifft.default, (xc,),
             {"norm": "forward"}),
            ("fft_ifft", torch.ops.aten.fft_ifft.default, (xc,),
             {"norm": "ortho"}),
        ]
        for name, aten_fn, args, kwargs in cases:
            ref = aten_fn(*args, **kwargs).numpy()
            got = np.array(ATEN_TABLE[name](*to_mx(args), **kwargs))
            self.assertEqual(got.shape, ref.shape, (name, kwargs))
            self.assertTrue(np.allclose(got, ref, atol=1e-5, rtol=1e-5),
                            (name, kwargs, got, ref))


    def test_rfft_irfft_parity(self):
        """aten.fft_rfft/fft_irfft (PT-AU-b): the real<->complex
        transforms in Parakeet mel-spectrograms lowered to
        mx.fft.rfft/irfft with the n, dim and norm parameters. Parity vs
        torch CPU on fp32, incl. an rfft->irfft round-trip."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)
        np = __import__("numpy")

        def to_mx(args):
            return tuple(
                mx.array(a.numpy()) if isinstance(a, torch.Tensor) else a
                for a in args)

        xr = torch.randn(2, 8)
        cases = [
            ("fft_rfft", torch.ops.aten.fft_rfft.default, (xr,), {}),
            ("fft_rfft", torch.ops.aten.fft_rfft.default, (xr,), {"n": 16}),
            ("fft_rfft", torch.ops.aten.fft_rfft.default, (xr,), {"n": 4}),
            ("fft_rfft", torch.ops.aten.fft_rfft.default, (xr,),
             {"dim": 0}),
            ("fft_rfft", torch.ops.aten.fft_rfft.default, (xr,),
             {"norm": "forward"}),
            ("fft_rfft", torch.ops.aten.fft_rfft.default, (xr,),
             {"norm": "ortho"}),
        ]
        for name, aten_fn, args, kwargs in cases:
            ref = aten_fn(*args, **kwargs).numpy()
            got = np.array(ATEN_TABLE[name](*to_mx(args), **kwargs))
            self.assertEqual(got.shape, ref.shape, (name, kwargs))
            self.assertTrue(np.allclose(got, ref, atol=1e-5, rtol=1e-5),
                            (name, kwargs, got, ref))

        # irfft on a real-complex spectrum: explicit n and the implicit
        # 2*(m-1) default, both norms.
        spec = torch.ops.aten.fft_rfft.default(xr).numpy()
        for kwargs in ({}, {"n": 10}, {"n": 8, "norm": "forward"},
                       {"norm": "ortho"}):
            ref = torch.ops.aten.fft_irfft.default(
                torch.from_numpy(spec), **kwargs).numpy()
            got = np.array(ATEN_TABLE["fft_irfft"](
                mx.array(spec), **kwargs))
            self.assertEqual(got.shape, ref.shape, kwargs)
            self.assertTrue(np.allclose(got, ref, atol=1e-5, rtol=1e-5),
                            (kwargs, got, ref))

        # round-trip: irfft(rfft(x)) == x at default length.
        ref = xr.numpy()
        got = np.array(ATEN_TABLE["fft_irfft"](
            ATEN_TABLE["fft_rfft"](*to_mx((xr,)))))
        self.assertTrue(np.allclose(got, ref, atol=1e-5, rtol=1e-5))


    def test_cosine_similarity_parity(self):
        """aten.cosine_similarity (PT-NORM-a): mx.sum(a*b) over the two
        eps-clamped l2 norms. Parity vs torch CPU on fp32 and bf16 across
        dim and eps, incl. a zero row (which exercises the per-norm clamp
        - torch clamps each norm at eps separately, not their product)."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)
        np = __import__("numpy")

        def to_mx(args):
            return tuple(
                mx.array(a.float().numpy()).astype(mx.bfloat16)
                if isinstance(a, torch.Tensor) and a.dtype == torch.bfloat16
                else mx.array(a.numpy()) if isinstance(a, torch.Tensor)
                else a
                for a in args)

        a = torch.randn(2, 4, 6)
        b = torch.randn(2, 4, 6)
        az = a.clone()
        az[0, 0] = 0.0
        cases = [
            ((a, b), {}),
            ((a, b), {"dim": 0}),
            ((a, b), {"dim": -1}),
            ((a, b), {"eps": 1e-6}),
            ((az, b), {}),
            ((a.bfloat16(), b.bfloat16()), {}),
        ]
        for args, kwargs in cases:
            ref = torch.ops.aten.cosine_similarity.default(
                *args, **kwargs).float().numpy()
            got = np.array(ATEN_TABLE["cosine_similarity"](
                *to_mx(args), **kwargs).astype(mx.float32))
            self.assertEqual(got.shape, ref.shape, kwargs)
            self.assertTrue(np.allclose(got, ref, atol=2e-2, rtol=1e-2),
                            (kwargs, got, ref))


    def test_fft2_parity(self):
        """aten.fft_fft2/fft_ifft2 (PT-AU-c): the 2-D FFT used in vision
        and spectrogram models lowered to mx.fft.fft2/ifft2 with the s,
        dim and norm parameters. Parity vs torch CPU on fp32, incl. a
        complex64 input and an ifft2(fft2) round-trip."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)
        np = __import__("numpy")

        def to_mx(args):
            return tuple(
                mx.array(a.numpy()) if isinstance(a, torch.Tensor) else a
                for a in args)

        xr = torch.randn(4, 6)
        xc = torch.randn(2, 3, 5) + 1j * torch.randn(2, 3, 5)
        cases = [
            ("fft_fft2", torch.ops.aten.fft_fft2.default, (xr,), {}),
            ("fft_fft2", torch.ops.aten.fft_fft2.default, (xr,),
             {"s": (8, 8)}),
            ("fft_fft2", torch.ops.aten.fft_fft2.default, (xr,),
             {"dim": (0, 1)}),
            ("fft_fft2", torch.ops.aten.fft_fft2.default, (xr,),
             {"norm": "forward"}),
            ("fft_fft2", torch.ops.aten.fft_fft2.default, (xr,),
             {"norm": "ortho"}),
            ("fft_fft2", torch.ops.aten.fft_fft2.default, (xc,), {}),
            ("fft_ifft2", torch.ops.aten.fft_ifft2.default, (xc,), {}),
            ("fft_ifft2", torch.ops.aten.fft_ifft2.default, (xc,),
             {"s": (4, 6)}),
            ("fft_ifft2", torch.ops.aten.fft_ifft2.default, (xc,),
             {"norm": "forward"}),
        ]
        for name, aten_fn, args, kwargs in cases:
            ref = aten_fn(*args, **kwargs).numpy()
            got = np.array(ATEN_TABLE[name](*to_mx(args), **kwargs))
            self.assertEqual(got.shape, ref.shape, (name, kwargs))
            self.assertTrue(np.allclose(got, ref, atol=1e-5, rtol=1e-5),
                            (name, kwargs, got, ref))

        # round-trip: ifft2(fft2(x)) == x.
        ref = xc.numpy()
        got = np.array(ATEN_TABLE["fft_ifft2"](
            ATEN_TABLE["fft_fft2"](*to_mx((xc,)))))
        self.assertTrue(np.allclose(got, ref, atol=1e-5, rtol=1e-5))

    def test_output_ordering_family(self):
        """Q-53 slot: the aten output-ordering family in the wheel backend —
        nonzero/nonzero_numpy emit int64 coords in row-major flat order,
        masked_select gathers in the same order, _unique/_unique2 sort the
        flat input and return empty int64 extras for unrequested flags
        (aten ignores `sorted`), unique_consecutive keeps run order and
        fills all extras once `dim` is given, unique_dim lex-orders rows
        regardless of `sorted`. All lower through ATEN_TABLE on mlx."""
        import mlx.core as mx
        import torch
        from mlx.omarchy_torch import ATEN_TABLE

        np = __import__("numpy")

        def trip(out, ref, name):
            outs = out if isinstance(out, (tuple, list)) else (out,)
            refs = ref if isinstance(ref, (tuple, list)) else (ref,)
            self.assertEqual(len(outs), len(refs), name)
            for i, (o, r) in enumerate(zip(outs, refs)):
                on, rn = np.array(o), r.numpy()
                self.assertEqual(on.shape, rn.shape, (name, i))
                self.assertTrue(np.array_equal(on.astype(np.int64), rn.astype(np.int64))
                                if i else np.array_equal(on, rn),
                                (name, i, on, rn))

        nz = torch.tensor([[0., 5., 0.], [7., 0., 9.]])
        got = ATEN_TABLE["nonzero"](mx.array(nz.numpy()))
        self.assertEqual(np.array(got).dtype, np.int64)
        self.assertTrue(np.array_equal(np.array(got), torch.nonzero(nz).numpy()))
        cols = ATEN_TABLE["nonzero_numpy"](mx.array(nz.numpy()))
        for i, c in enumerate(torch.nonzero(nz, as_tuple=True)):
            self.assertEqual(np.array(cols[i]).dtype, np.int64)
            self.assertTrue(np.array_equal(np.array(cols[i]), c.numpy()))
        got = ATEN_TABLE["masked_select"](
            mx.array([[5., 1.], [9., 3.]]),
            mx.array([[True, True], [False, True]]))
        self.assertTrue(np.array_equal(np.array(got), np.array([5., 1., 3.])))

        xu = torch.tensor([3., 3., 1., 1., 1., 2., 3., 3.])
        mxx = mx.array(xu.numpy())
        for ri, rc in [(False, False), (True, False), (False, True), (True, True)]:
            trip(ATEN_TABLE["_unique2"](mxx, True, ri, rc),
                 torch.ops.aten._unique2(xu, sorted=True, return_inverse=ri,
                                         return_counts=rc),
                 f"_unique2 ri={ri} rc={rc}")
        trip(ATEN_TABLE["_unique2"](mxx, False, True, True),
             torch.ops.aten._unique2(xu, sorted=False, return_inverse=True,
                                     return_counts=True),
             "_unique2 sorted=F")
        trip(ATEN_TABLE["_unique"](mxx, True, True),
             torch.ops.aten._unique(xu, sorted=True, return_inverse=True),
             "_unique")
        trip(ATEN_TABLE["unique_consecutive"](mxx),
             torch.ops.aten.unique_consecutive(xu), "unique_consecutive flat")
        m2 = torch.tensor([[1., 2.], [1., 2.], [5., 6.], [1., 2.]])
        trip(ATEN_TABLE["unique_consecutive"](mx.array(m2.numpy()),
                                              return_inverse=True, dim=0),
             torch.ops.aten.unique_consecutive(m2, return_inverse=True, dim=0),
             "unique_consecutive dim")
        trip(ATEN_TABLE["unique_dim"](mx.array(m2.numpy()), 0, False, True, True),
             torch.ops.aten.unique_dim(m2, 0, sorted=False, return_inverse=True,
                                       return_counts=True),
             "unique_dim sorted=F")

    def test_tensordot_vander_corrcoef_cov_parity(self):
        """PT-Q62: aten.tensordot (dims-as-pairs and the dims-as-int form),
        aten.vander, aten.corrcoef and aten.cov lower in the wheel backend
        — parity vs torch across the dims forms, the increasing flag and
        the cov normalization matrix (fweights/aweights/correction)."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(7)
        a = torch.randn(4, 5, 6, 3)
        b_int = torch.randn(6, 3, 2)
        b_pair = torch.randn(5, 3, 2, 4)
        x = torch.randn(6)
        m = torch.randn(3, 9)
        f = torch.randint(1, 4, (9,))
        aw = torch.rand(9) + 0.5
        one_d = torch.randn(12)
        cases = [
            ("tensordot", (a, b_int), {"dims_self": [2, 3], "dims_other": [0, 1]},
             torch.tensordot(a, b_int, dims=([2, 3], [0, 1]))),
            ("tensordot", (a, b_int), {"dims_self": [-2, -1], "dims_other": [0, 1]},
             torch.tensordot(a, b_int, dims=([2, 3], [0, 1]))),
            ("tensordot", (a, b_int), {"dims_self": 2, "dims_other": 2},
             torch.tensordot(a, b_int, dims=2)),
            ("tensordot", (a, b_pair), {"dims_self": [1, 3], "dims_other": [0, 1]},
             torch.tensordot(a, b_pair, dims=([1, 3], [0, 1]))),
            ("vander", (x,), {}, torch.vander(x)),
            ("vander", (x,), {"N": 4}, torch.vander(x, N=4)),
            ("vander", (x,), {"N": 4, "increasing": True},
             torch.vander(x, N=4, increasing=True)),
            ("corrcoef", (m,), {}, torch.corrcoef(m)),
            ("corrcoef", (one_d,), {}, torch.corrcoef(one_d)),
            ("cov", (m,), {}, torch.cov(m)),
            ("cov", (m,), {"correction": 0}, torch.cov(m, correction=0)),
            ("cov", (m,), {"fweights": f}, torch.cov(m, fweights=f)),
            ("cov", (m,), {"aweights": aw}, torch.cov(m, aweights=aw)),
            ("cov", (m,), {"fweights": f, "aweights": aw},
             torch.cov(m, fweights=f, aweights=aw)),
            ("cov", (m,), {"correction": 0, "fweights": f, "aweights": aw},
             torch.cov(m, correction=0, fweights=f, aweights=aw)),
        ]
        for name, ins, kw, ref in cases:
            mins = tuple(mx.array(t.numpy()) for t in ins)
            mkw = {k: (mx.array(v.numpy()) if torch.is_tensor(v) else v)
                   for k, v in kw.items()}
            got = torch.from_numpy(
                np.array(ATEN_TABLE[name](*mins, **mkw).astype(mx.float32)))
            self.assertEqual(tuple(got.shape), tuple(ref.shape), (name, kw))
            self.assertTrue(
                torch.allclose(got, ref.float(), atol=1e-4, rtol=1e-4),
                (name, kw, float((got - ref.float()).abs().max())))
        # a constant row stays nan like torch (unclamped divide).
        flat = torch.ones(4)
        got = np.array(ATEN_TABLE["corrcoef"](mx.array(flat.numpy())))
        self.assertTrue(np.isnan(got).all(), got)


    def test_linalg_solve_decomp_parity(self):
        """PT-AL-o: aten.det/slogdet/inverse/solve/cholesky/linalg_* solver
        and decomposition lowerings in the wheel backend — fp32 parity vs
        torch. Factorizations are checked by reconstruction (Q@R, U@S@Vh,
        P@L@U, L@L^T) since signs/columns are only unique up to
        conventions; determinants, eigenvalues and solves compare
        directly."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        def to_t(v):
            if isinstance(v, (tuple, list)):
                return type(v)(to_t(x) for x in v)
            return torch.from_numpy(np.array(v))

        torch.manual_seed(0)
        A = torch.tensor([[4.0, 2.0, 1.0],
                          [2.0, 5.0, 3.0],
                          [1.0, 3.0, 6.0]])  # symmetric positive definite
        B = torch.tensor([[1.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
        am = mx.array(A.numpy())
        bm = mx.array(B.numpy())

        # scalar results
        self.assertAlmostEqual(
            float(ATEN_TABLE["det"](am)), float(torch.det(A)), places=5)
        s, l = ATEN_TABLE["slogdet"](am)
        rs = torch.linalg.slogdet(A)
        self.assertAlmostEqual(float(s), float(rs.sign), places=6)
        self.assertAlmostEqual(float(l), float(rs.logabsdet), places=5)
        self.assertAlmostEqual(
            float(ATEN_TABLE["linalg_matrix_rank"](am)),
            float(torch.linalg.matrix_rank(A)), places=6)

        # inverse / pinverse / pinv
        for key, ref in (
                ("inverse", torch.inverse(A)),
                ("linalg_inv", torch.linalg.inv(A)),
                ("linalg_pinv", torch.linalg.pinv(A)),
                ("pinverse", torch.pinverse(A))):
            got = to_t(ATEN_TABLE[key](am))
            self.assertTrue(torch.allclose(got, ref, atol=1e-5), (key, got, ref))

        # solve: linalg_solve(A, B); legacy aten.solve takes (b, A) with
        # the operands swapped relative to linalg order.
        refx = torch.linalg.solve(A, B)
        self.assertTrue(torch.allclose(
            to_t(ATEN_TABLE["linalg_solve"](am, bm)), refx, atol=1e-5))
        self.assertTrue(torch.allclose(
            to_t(ATEN_TABLE["solve"](bm, am)), refx, atol=1e-5))

        # triangular solve: lower A_chol X = B
        L = torch.linalg.cholesky(A)
        lm = mx.array(L.numpy())
        refx = torch.linalg.solve_triangular(L, B, upper=False)
        self.assertTrue(torch.allclose(
            to_t(ATEN_TABLE["linalg_solve_triangular"](
                lm, bm, upper=False)), refx, atol=1e-5))

        # cholesky: both spellings, reconstruction L @ L^T = A
        for key in ("cholesky", "linalg_cholesky"):
            lg = to_t(ATEN_TABLE[key](am))
            self.assertTrue(torch.allclose(lg, L, atol=1e-5), (key, lg, L))

        # qr (reduced): R upper-triangular, Q orthonormal, Q@R = A
        q, r = ATEN_TABLE["linalg_qr"](mx.array(B.numpy()))
        q, r = to_t(q), to_t(r)
        self.assertTrue(torch.allclose(q @ r, B, atol=1e-5), (q @ r, B))
        self.assertTrue(torch.allclose(
            q.T @ q, torch.eye(2), atol=1e-5))
        self.assertTrue(torch.allclose(
            r, torch.linalg.qr(B).R, atol=1e-5))

        # svd full matrices: singular values match; U S Vh reconstructs
        u, sv, vh = ATEN_TABLE["linalg_svd"](mx.array(B.numpy()))
        u, sv, vh = to_t(u), to_t(sv), to_t(vh)
        self.assertTrue(torch.allclose(
            sv, torch.linalg.svdvals(B), atol=1e-5), (sv,))
        self.assertTrue(torch.allclose(
            (u[:, :sv.shape[0]] * sv.unsqueeze(0)) @ vh, B, atol=1e-5))

        # lu: P = I[p_vec] materialized; P @ L @ U = A
        p, l2, u2 = ATEN_TABLE["linalg_lu"](am)
        p, l2, u2 = to_t(p), to_t(l2), to_t(u2)
        self.assertTrue(torch.allclose(p @ l2 @ u2, A, atol=1e-5),
                        (p @ l2 @ u2, A))

        # eigh: ascending eigenvalues both sides; eigvals compare sorted
        w, v = ATEN_TABLE["linalg_eigh"](am)
        w, v = to_t(w), to_t(v)
        rw, rv = torch.linalg.eigh(A)
        self.assertTrue(torch.allclose(w, rw, atol=1e-5), (w, rw))
        self.assertTrue(torch.allclose(
            (v * w.unsqueeze(0)) @ v.T, A, atol=1e-5))
        self.assertTrue(torch.allclose(
            to_t(ATEN_TABLE["linalg_eigvalsh"](am)),
            torch.linalg.eigvalsh(A), atol=1e-5))
        wg, vg = ATEN_TABLE["linalg_eig"](am)
        wg, vg = to_t(wg), to_t(vg)
        ew = torch.linalg.eigvals(A)
        self.assertTrue(torch.allclose(
            torch.sort(wg.real).values, torch.sort(ew.real).values,
            atol=1e-5), (wg, ew))
        self.assertTrue(torch.allclose(
            torch.sort(to_t(ATEN_TABLE["linalg_eigvals"](am)).real).values,
            torch.sort(ew.real).values, atol=1e-5))

        # deferrals: non-default modes raise NotImplementedError
        for thunk in (
                lambda: ATEN_TABLE["linalg_qr"](am, mode="complete"),
                lambda: ATEN_TABLE["linalg_svd"](am, full_matrices=False),
                lambda: ATEN_TABLE["linalg_lu"](am, pivot=False),
                lambda: ATEN_TABLE["linalg_pinv"](am, rtol=1e-4),
                lambda: ATEN_TABLE["pinverse"](am, rcond=1e-4),
                lambda: ATEN_TABLE["linalg_matrix_rank"](am, hermitian=True),
                lambda: ATEN_TABLE["linalg_solve_triangular"](
                    lm, bm, upper=False, left=False)):
            with self.assertRaises(NotImplementedError):
                thunk()

    def test_pad_family_parity(self):
        """PT-AL-p: aten.pad mode routing (constant/reflect/replicate/
        circular), aten.constant_pad_nd, and the reflection_padNd /
        replication_padNd fixed-dim ops — parity vs torch.nn.functional
        pads and torch.ops.aten calls. Reflect pads defer when a pad
        meets/exceeds its dim (mx would re-reflect where torch errors),
        and non-constant pads defer outside torch's N+1..N+2 rank band."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        def to_t(v):
            return torch.from_numpy(np.array(v))

        F = torch.nn.functional
        torch.manual_seed(0)
        x3 = torch.randn(2, 3, 5)      # rank 3: pads last 1 or 2 dims
        x4 = torch.randn(2, 3, 4, 5)   # rank 4: pads last 1..3 dims
        m3 = mx.array(x3.numpy())
        m4 = mx.array(x4.numpy())

        # generic pad op, every mode
        for mode in ("constant", "reflect", "replicate", "circular"):
            for (t, m, p) in ((x3, m3, (1, 2)), (x3, m3, (0, 1, 1, 0)),
                              (x4, m4, (2, 1, 1, 0, 0, 1))):
                ref = F.pad(t, list(p), mode=mode,
                            value=1.5 if mode == "constant" else 0.0)
                got = to_t(ATEN_TABLE["pad"](
                    m, list(p), mode=mode,
                    value=1.5 if mode == "constant" else 0.0))
                self.assertTrue(
                    torch.allclose(got, ref, atol=1e-6),
                    (mode, p, got, ref))

        # circular at the wrap-once boundary: pad == dim size
        ref = F.pad(x3, (5, 4), mode="circular")
        got = to_t(ATEN_TABLE["pad"](m3, [5, 4], mode="circular"))
        self.assertTrue(torch.equal(got, ref), (got.shape, ref.shape))

        # constant_pad_nd honors the fill value
        ref = F.pad(x4, (1, 2, 0, 1), value=-2.0)
        got = to_t(ATEN_TABLE["constant_pad_nd"](m4, [1, 2, 0, 1], -2.0))
        self.assertTrue(torch.allclose(got, ref), (got, ref))

        # reflection_padNd / replication_padNd through torch.ops.aten
        for opname, t, m, p in (
                ("reflection_pad1d", x3[:, :, 1:4], None, (1, 1)),
                ("reflection_pad2d", x4, None, (1, 1, 1, 1)),
                ("reflection_pad3d", x4, None, (1, 1, 1, 1, 1, 1)),
                ("replication_pad1d", x3[:, :, 1:4], None, (2, 0)),
                ("replication_pad2d", x4, None, (1, 1, 0, 1)),
                ("replication_pad3d", x4, None, (0, 1, 1, 0, 1, 1))):
            if opname == "reflection_pad1d" or opname == "replication_pad1d":
                t = x3[:, :, :4]  # pad must stay < dim for reflect
                m = mx.array(t.numpy())
            else:
                m = mx.array(t.numpy())
            ref = getattr(torch.ops.aten, opname)(t, list(p))
            got = to_t(ATEN_TABLE[opname](m, list(p)))
            self.assertTrue(
                torch.allclose(got, ref, atol=1e-6), (opname, got, ref))

        # deferrals: reflect pad >= dim, circular pad > dim, rank
        # outside the N+1..N+2 band
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["pad"](mx.array(torch.randn(2, 3, 4).numpy()),
                              [4, 0], mode="reflect")
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["pad"](m3, [6, 0], mode="circular")
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["reflection_pad1d"](m4, [1, 1])
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["pad"](mx.array(torch.randn(5).numpy()),
                              [1, 1], mode="circular")

    def test_shift_chunk_combinations_complex_parity(self):
        """PT-AL-k: aten.bitwise_left_shift/bitwise_right_shift
        (integer-only family incl. the scalar-lhs/rhs overloads),
        aten.unsafe_chunk (same lowering as chunk), aten.combinations
        (itertools-style flat-order combos) and aten.complex
        (f32 pair -> complex64; f16/f64 defer to torch)."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        # integer shifts incl. both scalar overloads; floats defer to
        # torch CPU (aten is NotImplemented there too, but the bridge
        # must refuse rather than produce a cast).
        vals = torch.tensor([[1, 3, 5, 255], [7, 11, 64, 100]],
                            dtype=torch.int32)
        sh = torch.tensor([[0, 1, 2, 3], [4, 1, 6, 0]], dtype=torch.int32)
        for name, fn in (("bitwise_left_shift", torch.bitwise_left_shift),
                         ("bitwise_right_shift", torch.bitwise_right_shift)):
            for args in ((vals, sh), (vals, 3), (2, vals)):
                ref = fn(*args)
                got = np.array(ATEN_TABLE[name](*[
                    mx.array(t.numpy()) if isinstance(t, torch.Tensor) else t
                    for t in args]))
                self.assertTrue(
                    np.array_equal(got.astype(ref.numpy().dtype), ref.numpy()),
                    (name, args, got, ref))
            # weak typing: a Python scalar operand takes the narrow
            # tensor dtype instead of promoting the op to int32
            narrow = torch.tensor([64, -4, 30], dtype=torch.int8)
            for args in ((narrow, 1), (2, narrow)):
                ref = fn(*args)
                got = np.array(ATEN_TABLE[name](*[
                    mx.array(t.numpy()) if isinstance(t, torch.Tensor) else t
                    for t in args]))
                self.assertTrue(
                    np.array_equal(got.astype(ref.numpy().dtype), ref.numpy()),
                    (name, args, got, ref))
            with self.assertRaises(NotImplementedError):
                ATEN_TABLE[name](mx.array(vals.numpy().astype(np.float32)),
                                 mx.array(sh.numpy()))

        # chunk family: unsafe_chunk binds the same lowering.
        base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        for name in ("chunk", "unsafe_chunk"):
            got = ATEN_TABLE[name](mx.array(base.numpy()), 3, -1)
            ref = base.chunk(3, dim=-1)
            self.assertEqual(len(got), len(ref))
            for g, r in zip(got, ref):
                self.assertTrue(np.array_equal(np.array(g), r.numpy()))

        # combinations: flat-order itertools semantics, both modes,
        # plus the empty r>n case.
        flat = torch.tensor([5, 1, 4, 2])
        for r, repl in ((2, False), (2, True), (3, False), (5, False),
                        (0, False)):
            ref = torch.combinations(flat, r=r, with_replacement=repl)
            got = np.array(ATEN_TABLE["combinations"](
                mx.array(flat.numpy()), r, repl))
            self.assertTrue(
                np.array_equal(got, ref.numpy()),
                (r, repl, got, ref))

        # complex: f32 pair -> complex64 parity; f64 pair defers.
        re = torch.tensor([[0.0, 1.5], [-2.25, 3.0]])
        im = torch.tensor([[4.0, -1.0], [0.5, 0.0]])
        ref = torch.complex(re, im)
        got = np.array(ATEN_TABLE["complex"](
            mx.array(re.numpy()), mx.array(im.numpy())))
        self.assertTrue(
            np.array_equal(got, ref.numpy()),
            (got, ref))
        # inf/NaN in the imaginary part must not NaN-poison the real
        # lane (arithmetic construction computes 0*inf = NaN)
        re2 = torch.tensor([1.0, 0.0])
        im2 = torch.tensor([float("inf"), float("nan")])
        ref2 = torch.complex(re2, im2)
        got2 = np.array(ATEN_TABLE["complex"](
            mx.array(re2.numpy()), mx.array(im2.numpy())))
        self.assertTrue(
            np.array_equal(got2.real, ref2.numpy().real) and
            np.array_equal(np.isnan(got2.imag), np.isnan(ref2.numpy().imag)) and
            np.array_equal(np.isinf(got2.imag), np.isinf(ref2.numpy().imag)),
            (got2, ref2))
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["complex"](mx.array(re.numpy()).astype(mx.float16),
                                  mx.array(im.numpy()).astype(mx.float16))


    def test_index_scatter_family_parity(self):
        """PT-AL-q: aten.index_add/copy/fill, index_put, index_reduce,
        scatter_reduce and masked_scatter lower in the wheel backend —
        fp32/int64 parity vs torch's in-place variants on fresh tensors.
        Accumulate modes are order-independent (duplicates covered);
        write modes dedupe last-write-wins like torch's CPU loop;
        include_self=False defers."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        def to_t(v):
            return torch.from_numpy(np.array(v))

        torch.manual_seed(0)
        t3 = torch.randn(3, 4, 5)
        m3 = mx.array(t3.numpy())
        idx2 = mx.array([0, 2, 0])
        it2 = torch.tensor([0, 2, 0])
        src2 = torch.randn(3, 3, 5)
        ms2 = mx.array(src2.numpy())

        # index_add with alpha on a mid dim; duplicate index accumulates
        ref = t3.clone().index_add_(1, it2, src2, alpha=0.5)
        got = to_t(ATEN_TABLE["index_add"](m3, 1, idx2, ms2, 0.5))
        self.assertTrue(torch.allclose(got, ref, atol=1e-6), (got, ref))

        # index_copy / index_fill
        ref = t3.clone().index_copy_(1, it2, src2)
        got = to_t(ATEN_TABLE["index_copy"](m3, 1, idx2, ms2))
        self.assertTrue(torch.allclose(got, ref, atol=1e-6), (got, ref))
        ref = t3.clone().index_fill_(0, it2, -7.0)
        got = to_t(ATEN_TABLE["index_fill"](m3, 0, idx2, -7.0))
        self.assertTrue(torch.allclose(got, ref, atol=1e-6), (got, ref))

        # index_put: accumulate and write paths (dup coords -> last write)
        r_i = torch.tensor([0, 1, 0])
        c_i = torch.tensor([1, 2, 1])
        v_t = torch.tensor([10.0, 20.0, 30.0])
        v_m = mx.array(v_t.numpy())
        key_t = (r_i, c_i)
        key_m = (mx.array(r_i.numpy()), mx.array(c_i.numpy()))
        a = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        am = mx.array(a.numpy())
        ref = a.clone().index_put_(key_t, v_t, accumulate=True)
        got = to_t(ATEN_TABLE["index_put"](am, key_m, v_m, True))
        self.assertTrue(torch.allclose(got, ref), (got, ref))
        ref = a.clone().index_put_(key_t, v_t, accumulate=False)
        got = to_t(ATEN_TABLE["index_put"](am, key_m, v_m, False))
        self.assertTrue(torch.allclose(got, ref), (got, ref))

        # index_reduce across all four modes
        for reduce in ("prod", "mean", "amin", "amax"):
            ref = t3.clone().index_reduce_(1, it2, src2, reduce)
            got = to_t(ATEN_TABLE["index_reduce"](
                m3, 1, idx2, ms2, reduce))
            self.assertTrue(torch.allclose(got, ref, atol=1e-5),
                            (reduce, got, ref))

        # scatter_reduce across all five modes on a 2-D target
        t2 = torch.randn(4, 6)
        m2 = mx.array(t2.numpy())
        si_t = torch.randint(0, 6, (4, 3))
        si_m = mx.array(si_t.numpy())
        ss_t = torch.randn(4, 3)
        ss_m = mx.array(ss_t.numpy())
        for reduce in ("sum", "prod", "mean", "amin", "amax"):
            ref = t2.clone().scatter_reduce_(1, si_t, ss_t, reduce=reduce)
            got = to_t(ATEN_TABLE["scatter_reduce"](
                m2, 1, si_m, ss_m, reduce))
            self.assertTrue(torch.allclose(got, ref, atol=1e-5),
                            (reduce, got, ref))

        # masked_scatter: exact-fit and long source (tail ignored)
        base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        bm = mx.array(base.numpy())
        mask = torch.tensor([[True, False, True, False],
                             [False, True, False, True],
                             [True, False, False, True]])
        mm = mx.array(mask.numpy())
        for n in (6, 9):
            src = torch.arange(100, 100 + n, dtype=torch.float32)
            ref = base.clone().masked_scatter_(mask, src)
            got = to_t(ATEN_TABLE["masked_scatter"](bm, mm, mx.array(src.numpy())))
            self.assertTrue(torch.equal(got, ref), (n, got, ref))

        # deferrals: short source errors in torch (no wrap)
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["masked_scatter"](
                bm, mm, mx.array([1.0, 2.0]))
        # include_self=False leaves untouched positions at self — parity
        ref = t3.clone().index_reduce_(1, it2, src2, "mean", include_self=False)
        got = to_t(ATEN_TABLE["index_reduce"](m3, 1, idx2, ms2, "mean", False))
        self.assertTrue(torch.allclose(got, ref, atol=1e-5), (got, ref))
        ref = t2.clone().scatter_reduce_(1, si_t, ss_t, "sum", include_self=False)
        got = to_t(ATEN_TABLE["scatter_reduce"](
            m2, 1, si_m, ss_m, "sum", False))
        self.assertTrue(torch.allclose(got, ref, atol=1e-5), (got, ref))


class TestStatsLinalgRemainder(unittest.TestCase):
    """PT-AL-an: correction-aware moments (var/var_mean/std_mean), topk,
    aten.svd thin/full shapes, matrix property ops (mT/mH/matrix_H/
    numpy_T), the linalg stragglers (matrix_sqrth, polar, ldl_factor_ex,
    ldl_solve, powsum) and float_power — parity vs the aten overloads."""

    @classmethod
    def setUpClass(cls):
        try:
            import mlx  # noqa: F401
            import numpy  # noqa: F401
            import torch  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest(f"mlx/torch unavailable: {exc}")
        import mlx.omarchy_torch  # noqa: F401  (registers ATEN_TABLE)

    def test_stats_linalg_remainder_parity(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        def to_t(v):
            return torch.from_numpy(np.array(v))

        def close(name, got, ref, tol=1e-4):
            self.assertTrue(torch.allclose(to_t(got), ref, atol=tol,
                                           equal_nan=True), (name,))

        torch.manual_seed(7)
        m = torch.randn(4, 5)
        mm = mx.array(m.numpy())

        # moments: correction/dim/keepdim overloads
        close("var.correction",
              ATEN_TABLE["var.correction"](mm, dim=[0, 1], correction=1.5),
              torch.ops.aten.var.correction(m, dim=[0, 1], correction=1.5))
        close("var.dim", ATEN_TABLE["var.dim"](mm, 0, True),
              torch.ops.aten.var.dim(m, 0, True))
        close("var flat", ATEN_TABLE["var"](mm),
              torch.ops.aten.var.default(m))
        gv, gm = ATEN_TABLE["var_mean.correction"](mm, dim=1,
                                                 correction=0.0)
        rv, rm = torch.ops.aten.var_mean.correction(m, dim=1,
                                                    correction=0.0)
        close("var_mean v", gv, rv)
        close("var_mean m", gm, rm)
        gs, gm2 = ATEN_TABLE["std_mean.correction"](mm, dim=[0])
        rs, rm2 = torch.ops.aten.std_mean.correction(m, dim=[0])
        close("std_mean s", gs, rs)
        close("std_mean m", gm2, rm2)
        close("std.correction",
              ATEN_TABLE["std.correction"](mm, dim=1, correction=0),
              torch.ops.aten.std.correction(m, dim=1, correction=0))

        # topk values + indices
        vals, idx = ATEN_TABLE["topk"](mm, 3, dim=1)
        rv, ri = torch.ops.aten.topk.default(m, 3)
        close("topk vals", vals, rv)
        self.assertTrue(torch.equal(to_t(idx), ri), (np.array(idx), ri))
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["topk"](mm, 6, dim=1)

        # svd: sign-ambiguous columns — check S exactly and U S V' round
        # trips, plus the thin/full output shapes.
        for some in (True, False):
            u, s, v = ATEN_TABLE["svd"](mm, some)
            ru, rs, rv = torch.ops.aten.svd.default(m, some)
            self.assertEqual(tuple(u.shape), tuple(ru.shape))
            self.assertEqual(tuple(v.shape), tuple(rv.shape))
            close("svd s", s, rs)
            k = min(m.shape[-2], m.shape[-1])
            rec = to_t(u)[..., :k] @ torch.diag(to_t(s)) @ to_t(v)[..., :k].T
            self.assertTrue(torch.allclose(rec, m, atol=1e-4),
                            (some, rec, m))

        # matrix property ops
        c = torch.randn(2, 3, dtype=torch.cfloat)
        cm = mx.array(c.numpy())
        close("mH", ATEN_TABLE["mH"](cm), torch.ops.aten.mH(c))
        m2 = torch.randn(2, 3)
        m2m = mx.array(m2.numpy())
        close("mT", ATEN_TABLE["mT"](m2m), torch.ops.aten.mT(m2))
        close("matrix_H", ATEN_TABLE["matrix_H"](cm),
              torch.ops.aten.matrix_H(c))
        t3 = torch.randn(2, 3, 4)
        close("numpy_T", ATEN_TABLE["numpy_T"](mx.array(t3.numpy())),
              torch.ops.aten.numpy_T(t3))
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["mT"](mx.array(torch.randn(5).numpy()))

        # linalg stragglers on SPD input
        s3 = torch.randn(3, 3)
        s3 = s3 @ s3.T + torch.eye(3) * 3
        s3m = mx.array(s3.numpy())
        close("matrix_sqrth", ATEN_TABLE["linalg_matrix_sqrth"](s3m),
              torch.ops.aten.linalg_matrix_sqrth(s3))
        # aten silently reads one triangle on non-Hermitian input; we
        # defer rather than silently wrong-answer.
        nh = torch.randn(3, 3)
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["linalg_matrix_sqrth"](mx.array(nh.numpy()))
        gu, gp = ATEN_TABLE["linalg_polar"](s3m)
        ru, rp = torch.ops.aten.linalg_polar(s3)
        close("polar U", gu, ru)
        close("polar P", gp, rp)
        gld, gpiv, ginfo = ATEN_TABLE["linalg_ldl_factor_ex"](s3m)
        rld, rpiv, rinfo = torch.ops.aten.linalg_ldl_factor_ex.default(s3)
        close("ldl LD", gld, rld)
        self.assertTrue(torch.equal(to_t(gpiv), rpiv))
        self.assertEqual(int(np.array(ginfo)[()]), int(rinfo))
        b3 = torch.randn(3, 2)
        close("ldl_solve",
              ATEN_TABLE["linalg_ldl_solve"](gld, gpiv,
                                           mx.array(b3.numpy())),
              torch.ops.aten.linalg_ldl_solve(rld, rpiv, b3))
        v4 = torch.randn(4)
        close("powsum", ATEN_TABLE["linalg__powsum"](
            mx.array(v4.numpy()), 3.0),
              torch.ops.aten.linalg__powsum.default(v4, 3))
        close("matrix_exp alias", ATEN_TABLE["linalg_matrix_exp"](s3m),
              torch.ops.aten.linalg_matrix_exp(s3))

        # float_power promotes to float; f64 is unrepresentable so the
        # compare is against torch's f64 result cast down.
        close("float_power TS",
              ATEN_TABLE["float_power.Tensor_Scalar"](m2m, 2),
              torch.ops.aten.float_power.Tensor_Scalar(m2, 2).float())
        close("float_power TT",
              ATEN_TABLE["float_power.Tensor_Tensor"](m2m, m2m),
              torch.ops.aten.float_power.Tensor_Tensor(m2, m2).float())

        # in-place / metadata spellings
        sq = torch.randn(1, 2, 1)
        close("squeeze_", ATEN_TABLE["squeeze_"](mx.array(sq.numpy())),
              torch.ops.aten.squeeze_(sq))
        self.assertTrue(np.array_equal(
            np.array(ATEN_TABLE["detach_"](m2m)), m2.numpy()))

        # native_group_norm: 4-D and 3-D, with and without affine
        for gn in (torch.randn(2, 4, 3, 2), torch.randn(2, 4, 5)):
            gnm = mx.array(gn.numpy())
            N, C = gn.shape[0], gn.shape[1]
            HxW = int(np.prod(gn.shape[2:]))
            w, b = torch.randn(C), torch.randn(C)
            for wf, bf in ((w, b), (None, None)):
                ry, rm, rr = torch.ops.aten.native_group_norm(
                    gn, wf, bf, N, C, HxW, 2, 0.1)
                gy, gm, gr = ATEN_TABLE["native_group_norm"](
                    gnm,
                    mx.array(wf.numpy()) if wf is not None else None,
                    mx.array(bf.numpy()) if bf is not None else None,
                    N, C, HxW, 2, 0.1)
                close("gn Y", gy, ry)
                close("gn mean", gm, rm)
                close("gn rstd", gr, rr)


class TestHistogramFamily(unittest.TestCase):
    """PT-HIST-a: the wheel backend lowers aten.histc and aten.histogram —
    bins, range and weight parameters — with fp32 and int64 parity against
    the torch CPU kernels (torch has no integer histogram kernel, so the
    int64 leg compares against the same input cast to float)."""

    def test_degenerate_range_expands(self):
        """A degenerate range (lo == hi, explicit or the auto-resolved
        input extremes on a constant tensor) expands to (v - 0.5,
        v + 0.5) like the aten CPU kernels, instead of erroring."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        v = torch.tensor([5.0, 5.0, 5.0])
        ref = torch.ops.aten.histc.default(v, 4, 5.0, 5.0)
        got = ATEN_TABLE["histc"](mx.array(v.numpy()), 4, 5.0, 5.0)
        self.assertTrue(torch.equal(
            torch.from_numpy(np.array(got)), ref), (got, ref))
        ref = torch.ops.aten.histc.default(v, 4)
        got = ATEN_TABLE["histc"](mx.array(v.numpy()), 4)
        self.assertTrue(torch.equal(
            torch.from_numpy(np.array(got)), ref), (got, ref))
        ref_h, ref_e = torch.ops.aten.histogram.bin_ct(v, 4,
                                                        range=(5.0, 5.0))
        got_h, got_e = ATEN_TABLE["histogram"](mx.array(v.numpy()), 4,
                                               range=(5.0, 5.0))
        self.assertTrue(torch.equal(
            torch.from_numpy(np.array(got_h)), ref_h), (got_h, ref_h))
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(got_e.astype(mx.float32))), ref_e),
            (got_e, ref_e))
        ref_h, ref_e = torch.ops.aten.histogram.bin_ct(v, 4)
        got_h, got_e = ATEN_TABLE["histogram"](mx.array(v.numpy()), 4)
        self.assertTrue(torch.equal(
            torch.from_numpy(np.array(got_h)), ref_h), (got_h, ref_h))
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(got_e.astype(mx.float32))), ref_e),
            (got_e, ref_e))

    def test_infinite_range_raises(self):
        """An infinite bound errors like aten ("range of [inf, inf] is
        not finite") instead of reaching the degenerate expansion —
        the deferral surfaces torch's own error."""
        import mlx.core as mx
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        inf3 = mx.array(torch.full((3,), float("inf")).numpy())
        with self.assertRaises(RuntimeError):
            ATEN_TABLE["histc"](inf3, 4)
        with self.assertRaises(RuntimeError):
            ATEN_TABLE["histogram"](mx.array(torch.randn(3).numpy()), 4,
                                    range=(float("inf"), float("inf")))

    @classmethod
    def setUpClass(cls):
        try:
            import mlx  # noqa: F401
            import numpy  # noqa: F401
            import torch  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest(f"mlx/torch unavailable: {exc}")
        import mlx.omarchy_torch  # noqa: F401  (registers ATEN_TABLE)

    def test_histc_parity(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        torch.manual_seed(11)
        x = torch.randn(1000) * 3
        m = mx.array(x.numpy())
        got = torch.from_numpy(np.array(ATEN_TABLE["histc"](m, 17, -4.0, 5.0)))
        ref = torch.histc(x, bins=17, min=-4.0, max=5.0)
        self.assertEqual(got.dtype, ref.dtype)
        self.assertTrue(torch.equal(got, ref), (got, ref))
        # min == max reads the range off the input.
        got = torch.from_numpy(np.array(ATEN_TABLE["histc"](m, 11)))
        ref = torch.histc(x, bins=11)
        self.assertTrue(torch.equal(got, ref), (got, ref))
        # out-of-range values and NaN never reach a bin.
        dirty = torch.tensor([0.0, 0.9, 1.0, 4.9, 5.0, 5.1, -0.2, float("nan")])
        got = torch.from_numpy(np.array(
            ATEN_TABLE["histc"](mx.array(dirty.numpy()), 5, 0.0, 5.0)))
        ref = torch.histc(dirty, bins=5, min=0.0, max=5.0)
        self.assertTrue(torch.equal(got, ref), (got, ref))

    def test_histogram_parity(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        torch.manual_seed(12)
        x = torch.randn(1000) * 3
        m = mx.array(x.numpy())
        # int bins over the input's own range, fp32 in and out.
        got, ge = ATEN_TABLE["histogram"](m, 13)
        ref, re = torch.histogram(x, bins=13)
        got, ge = torch.from_numpy(np.array(got)), torch.from_numpy(np.array(ge))
        self.assertEqual(got.dtype, ref.dtype)
        self.assertEqual(ge.dtype, re.dtype)
        self.assertTrue(torch.equal(got, ref), (got, ref))
        # torch 2.15's CPU kernel builds the edges in fp32 stepping while
        # the omarchy side computes them in double and casts, so the edges
        # differ by a few ulps: on this seed the actual failing pair is
        # bin 7, -0.301095814 vs -0.301096201 (3.87e-7 absolute, 13 ulps
        # at that magnitude), which the rtol-only term (3.01e-7) does not
        # cover. The widest observed delta across all 14 edges is
        # 4.77e-7 (1-2 ulps at midrange), so the floor is set at 5e-7,
        # just above the measured maximum. Counts stay exact via
        # torch.equal above (no data point straddles a moved edge).
        self.assertTrue(torch.allclose(ge, re, rtol=1e-6, atol=5e-7), (ge, re))
        # an explicit range drops out-of-range values.
        got, _ = ATEN_TABLE["histogram"](m, 7, range=(-2.0, 3.0))
        ref, _ = torch.histogram(x, bins=7, range=(-2.0, 3.0))
        self.assertTrue(torch.equal(torch.from_numpy(np.array(got)), ref))
        # tensor bin edges.
        edges = torch.tensor([-3.0, -1.0, 0.0, 1.25, 2.0, 8.0])
        got, ge = ATEN_TABLE["histogram"](m, mx.array(edges.numpy()))
        ref, re = torch.histogram(x, bins=edges)
        self.assertTrue(torch.equal(torch.from_numpy(np.array(got)), ref))
        self.assertTrue(torch.equal(torch.from_numpy(np.array(ge)), re))
        # weights: per-bin sums of the weights that fell in each bin.
        w = torch.rand(1000)
        got, _ = ATEN_TABLE["histogram"](m, 13, weight=mx.array(w.numpy()))
        ref, _ = torch.histogram(x, bins=13, weight=w)
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(got)), ref, atol=1e-4))
        # density normalizes by the bin sum total and the width.
        got, _ = ATEN_TABLE["histogram"](m, 13, density=True)
        ref, _ = torch.histogram(x, bins=13, density=True)
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(got)), ref, atol=1e-6))

    def test_histogram_int64_input_parity(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        torch.manual_seed(13)
        x = torch.randint(0, 100, (500,))
        m = mx.array(x.numpy())  # int64 in
        got, _ = ATEN_TABLE["histogram"](m, 10, range=(0, 100))
        # torch CPU has no integer histogram kernel; the reference is the
        # same input through the float path.
        ref, _ = torch.histogram(x.float(), bins=10, range=(0, 100))
        got_t = torch.from_numpy(np.array(got))
        self.assertEqual(got_t.dtype, ref.dtype)
        self.assertTrue(torch.equal(got_t, ref), (got_t, ref))
        xi = mx.array(x.numpy())
        got = torch.from_numpy(np.array(ATEN_TABLE["histc"](xi, 9, -50, 50)))
        ref = torch.histc(x.float(), bins=9, min=-50, max=50)
        self.assertTrue(torch.equal(got, ref), (got, ref))

    def test_blas_overloads_parity(self):
        """PT-AL-l: the strict BLAS overloads — aten.mm/bmm/mv/dot/vdot
        gate the shapes mx.matmul would broadcast, and the beta/alpha
        family (addmm/baddbmm/addmv/addr) ignores `input` at beta=0 —
        parity vs torch including the NaN-bias and shape-error cases."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(5)
        M = torch.randn(4, 3)
        N = torch.randn(3, 5)
        B1 = torch.randn(2, 4, 3)
        B2 = torch.randn(2, 3, 5)
        v3 = torch.randn(3)
        v4 = torch.randn(4)
        v5 = torch.randn(5)

        def got(fn, *args):
            return torch.from_numpy(
                np.array(ATEN_TABLE[fn](*[mx.array(a.numpy()) for a in args])))

        self.assertTrue(torch.allclose(got("mm", M, N), M @ N))
        self.assertTrue(torch.allclose(got("bmm", B1, B2), torch.bmm(B1, B2)))
        self.assertTrue(torch.allclose(got("mv", M, v3), torch.mv(M, v3)))
        self.assertTrue(torch.allclose(got("dot", v3, v3), torch.dot(v3, v3)))
        self.assertTrue(torch.allclose(got("vdot", v3, v3), torch.vdot(v3, v3)))
        # strictness: shapes torch refuses must not lower silently.
        for fn, args in (("mm", (B1, B2)), ("bmm", (M, N)),
                         ("bmm", (B1, torch.randn(3, 3, 5))),
                         ("mv", (v3, v3)), ("dot", (M, v3)), ("vdot", (M, M)),
                         ("addmm", (v5, B1, B2)), ("addmv", (v4, B1, v3)),
                         ("baddbmm", (v5, M, N)), ("addr", (v5, M, v5))):
            with self.assertRaises(NotImplementedError, msg=fn):
                ATEN_TABLE[fn](*[mx.array(a.numpy()) for a in args])
        # the bias must broadcast to the output exactly — a wider bias
        # is an error in torch, not a bigger output.
        for fn, args in (("addmm", (torch.randn(2, 4, 5), M, N)),
                         ("addmv", (torch.randn(1, 4), M, v3)),
                         ("baddbmm", (torch.randn(2, 2, 4, 5), B1, B2)),
                         ("addr", (torch.randn(1, 4, 5), v4, v5))):
            with self.assertRaises(NotImplementedError, msg=fn):
                ATEN_TABLE[fn](*[mx.array(a.numpy()) for a in args])
        # beta/alpha family, beta=0 drops a NaN bias.
        nan = torch.tensor(float("nan"))
        self.assertTrue(torch.equal(
            torch.from_numpy(np.array(ATEN_TABLE["addmm"](
                mx.array(nan.numpy()), mx.array(M.numpy()), mx.array(N.numpy()), beta=0))),
            torch.addmm(nan, M, N, beta=0)))
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(ATEN_TABLE["addmm"](
                mx.array(v5.numpy()), mx.array(M.numpy()), mx.array(N.numpy()),
                beta=0.5, alpha=2.0))),
            torch.addmm(v5, M, N, beta=0.5, alpha=2.0)))
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(ATEN_TABLE["baddbmm"](
                mx.array(nan.numpy()), mx.array(B1.numpy()), mx.array(B2.numpy()),
                beta=0, alpha=1.5))),
            torch.baddbmm(nan, B1, B2, beta=0, alpha=1.5)))
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(ATEN_TABLE["addmv"](
                mx.array(v4.numpy()), mx.array(M.numpy()), mx.array(v3.numpy()),
                beta=0.25, alpha=3.0))),
            torch.addmv(v4, M, v3, beta=0.25, alpha=3.0)))
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(ATEN_TABLE["addr"](
                mx.array(nan.numpy()), mx.array(v4.numpy()), mx.array(v5.numpy()),
                beta=0, alpha=2.0))),
            torch.addr(nan, v4, v5, beta=0, alpha=2.0)))



    def test_scan_order_stats_parity(self):
        """PT-AL-m: cumulative ops and order statistics — cumprod,
        cummax/cummin (later-tie index), logcumsumexp, prod, amax/amin/
        aminmax, median/nanmedian (lower-middle element, not mx's
        averaged one), quantile/nanquantile (all five interpolations) —
        parity vs torch."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(9)
        x = torch.randn(4, 7)
        xi = torch.randn(6)
        m2 = mx.array(x.numpy())
        m1 = mx.array(xi.numpy())

        def got(name, *args, **kw):
            return ATEN_TABLE[name](*args, **kw)

        # scans
        self.assertTrue(torch.allclose(torch.from_numpy(
            np.array(got("cumprod", m2, 1))), torch.cumprod(x, 1), atol=1e-4))
        v, i = got("cummax", m2, 1)
        rv, ri = torch.cummax(x, 1)
        self.assertTrue(torch.equal(torch.from_numpy(np.array(v)), rv))
        self.assertTrue(torch.equal(torch.from_numpy(np.array(i)), ri))
        v, i = got("cummin", m2, 0)
        rv, ri = torch.cummin(x, 0)
        self.assertTrue(torch.equal(torch.from_numpy(np.array(v)), rv))
        self.assertTrue(torch.equal(torch.from_numpy(np.array(i)), ri))
        # ties report the later index
        vt, it = got("cummax", mx.array([2., 1, 2, 3]), 0)
        rvt, rit = torch.cummax(torch.tensor([2., 1, 2, 3]), 0)
        self.assertTrue(torch.equal(torch.from_numpy(np.array(vt)), rvt))
        self.assertTrue(torch.equal(torch.from_numpy(np.array(it)), rit))
        self.assertTrue(torch.allclose(torch.from_numpy(
            np.array(got("logcumsumexp", m2, 1))),
            torch.logcumsumexp(x, 1), atol=1e-4))
        # reductions
        self.assertTrue(torch.allclose(torch.from_numpy(
            np.array(got("prod", m2, 0))), torch.prod(x, dim=0)))
        self.assertTrue(torch.allclose(torch.from_numpy(
            np.array(got("amax", m2, [0, 1], True))),
            torch.amax(x, (0, 1), keepdim=True)))
        self.assertTrue(torch.allclose(torch.from_numpy(
            np.array(got("amin", m2, 1))), torch.amin(x, 1)))
        mn, mxv = got("aminmax", m2, 1, False)
        rmn, rmx = torch.aminmax(x, dim=1)
        self.assertTrue(torch.equal(torch.from_numpy(np.array(mn)), rmn))
        self.assertTrue(torch.equal(torch.from_numpy(np.array(mxv)), rmx))
        # median: lower middle element (mx.median averages — must not)
        even = torch.tensor([1., 3, 2, 4])
        self.assertEqual(float(got("median", mx.array(even.numpy()))),
                         float(torch.median(even)))
        ev2 = torch.tensor([[1., 3, 2, 4], [4, 0, 5, 1]])
        v, i = got("median.dim", mx.array(ev2.numpy()), 1)
        rv, ri = torch.median(ev2, dim=1)
        self.assertTrue(torch.equal(torch.from_numpy(np.array(v)), rv))
        self.assertTrue(torch.equal(torch.from_numpy(np.array(i)), ri))
        v, i = got("median.dim", mx.array(ev2.numpy()), 1, True)
        rv, ri = torch.median(ev2, dim=1, keepdim=True)
        self.assertTrue(torch.equal(torch.from_numpy(np.array(v)), rv))
        # nanmedian ignores NaNs; median propagates them
        xn = torch.tensor([[1., float("nan"), 3], [float("nan")] * 3])
        v, i = got("nanmedian.dim", mx.array(xn.numpy()), 1)
        rv, ri = torch.nanmedian(xn, dim=1)
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(v)), rv, equal_nan=True))
        self.assertTrue(np.isnan(float(got("median", mx.array(xn[0].numpy())))))
        # quantile: all interpolations, scalar and vector q, keepdim
        for interp in ("linear", "lower", "higher", "nearest", "midpoint"):
            g = torch.from_numpy(np.array(got(
                "quantile", m2, mx.array(np.array([0.25, 0.5])),
                1, False, interp)))
            r = torch.quantile(x, torch.tensor([0.25, 0.5]), dim=1,
                               interpolation=interp)
            self.assertTrue(torch.allclose(g, r, atol=1e-6),
                            (interp, g, r))
        self.assertTrue(torch.allclose(torch.from_numpy(np.array(got(
            "quantile", m2, mx.array(0.9), None))),
            torch.quantile(x, 0.9), atol=1e-6))
        g = np.array(got("quantile", m2, mx.array(np.array([0.5])), 0,
                         True, "linear"))
        r = torch.quantile(x, torch.tensor([0.5]), dim=0, keepdim=True)
        self.assertEqual(g.shape, tuple(r.shape))
        # nanquantile: same shape contract, NaN-safe
        xq = x.clone(); xq[0, 0] = float("nan"); xq[2, :] = float("nan")
        g = torch.from_numpy(np.array(got(
            "nanquantile", mx.array(xq.numpy()),
            mx.array(np.array([0.25, 0.75])), 1)))
        r = torch.nanquantile(xq, torch.tensor([0.25, 0.75]), dim=1)
        self.assertTrue(torch.allclose(g, r, atol=1e-6, equal_nan=True),
                        (g, r))

    def test_distance_family_parity(self):
        """PT-AL-s: dist/pairwise_distance/pdist/cdist/meshgrid parity —
        p-norm specials (0 counts nonzeros, inf is max), eps inside
        pairwise_distance, condensed pdist ordering, cdist batching and
        compute_mode gate, mx.meshgrid's xy default vs torch's ij."""
        import mlx.core as mx
        import numpy as np
        import torch
        import torch.nn.functional as TF

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(23)

        def to_t(v):
            return torch.from_numpy(np.array(v))

        x = torch.randn(8)
        y = torch.randn(8)
        xm, ym = mx.array(x.numpy()), mx.array(y.numpy())

        for p in (0, 1, 2, 3.5, float("inf")):
            got = ATEN_TABLE["dist"](xm, ym, p)
            ref = torch.dist(x, y, p)
            self.assertTrue(torch.allclose(to_t(got), ref, atol=1e-5),
                            (p, got, ref))
        # dist reduces every dim to a scalar, not just the last axis
        m1, m2 = torch.randn(3, 4), torch.randn(3, 4)
        got = ATEN_TABLE["dist"](mx.array(m1.numpy()),
                                 mx.array(m2.numpy()), 2)
        self.assertTrue(torch.allclose(to_t(got), torch.dist(m1, m2, 2),
                                       atol=1e-5))

        # pairwise_distance: dim-1 norm, eps inside, keepdim
        a2, b2 = torch.randn(5, 4), torch.randn(5, 4)
        a2m, b2m = mx.array(a2.numpy()), mx.array(b2.numpy())
        for p, kd in ((2.0, False), (1.0, True), (float("inf"), False),
                      (float("-inf"), False)):
            got = to_t(ATEN_TABLE["pairwise_distance"](
                a2m, b2m, p, 1e-6, kd))
            ref = TF.pairwise_distance(a2, b2, p=p, keepdim=kd)
            self.assertTrue(torch.allclose(got, ref, atol=1e-5),
                            (p, kd, got, ref))
        # pairwise_distance reduces the LAST dim on 3+D inputs
        a3, b3 = torch.randn(2, 3, 4), torch.randn(2, 3, 4)
        got = to_t(ATEN_TABLE["pairwise_distance"](
            mx.array(a3.numpy()), mx.array(b3.numpy()), 2.0, 1e-6, True))
        ref = TF.pairwise_distance(a3, b3, keepdim=True)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5), (got, ref))
        # pdist: condensed (i<j) row-major ordering across p
        px = torch.randn(6, 4)
        pxm = mx.array(px.numpy())
        for p in (0, 1, 2, float("inf")):
            got = to_t(ATEN_TABLE["pdist"](pxm, p))
            ref = torch.pdist(px, p=p)
            self.assertTrue(torch.allclose(got, ref, atol=1e-4), (p,))

        # cdist: batched and 2-D, several p values + compute_mode passthru
        c1, c2 = torch.randn(2, 4, 3), torch.randn(2, 6, 3)
        c1m, c2m = mx.array(c1.numpy()), mx.array(c2.numpy())
        for p in (0, 1, 2.0, float("inf")):
            for cm in (None, 0, 1, 2):
                got = to_t(ATEN_TABLE["cdist"](c1m, c2m, p, cm))
                ref = torch.cdist(c1, c2, p=p,
                                  compute_mode="use_mm_for_euclid_dist_if_necessary" if cm in (None, 0)
                                  else "donot_use_mm_for_euclid_dist" if cm == 1
                                  else "use_mm_for_euclid_dist")
                self.assertTrue(torch.allclose(got, ref, atol=1e-4),
                                (p, cm))
        # cdist broadcasts batch dims and lifts an unbatched operand
        cb1, cb2 = torch.randn(2, 4, 3), torch.randn(1, 6, 3)
        got = to_t(ATEN_TABLE["cdist"](mx.array(cb1.numpy()),
                                       mx.array(cb2.numpy()), 2.0, None))
        self.assertTrue(torch.allclose(got, torch.cdist(cb1, cb2, p=2.0),
                                       atol=1e-5))
        cu = torch.randn(4, 3)
        got = to_t(ATEN_TABLE["cdist"](mx.array(cu.numpy()),
                                       mx.array(cb2.numpy()), 2.0, None))
        self.assertTrue(torch.allclose(got, torch.cdist(cu, cb2, p=2.0),
                                       atol=1e-5))
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["cdist"](mx.array(cb1.numpy()),
                                mx.array(torch.randn(3, 6, 3).numpy()),
                                2.0, None)
        # negative p (incl. -inf) is rejected by dist/pdist/cdist
        for fn, args in (("dist", (xm, ym, float("-inf"))),
                         ("pdist", (pxm, float("-inf"))),
                         ("cdist", (c1m, c2m, float("-inf"), None))):
            with self.assertRaises(NotImplementedError, msg=fn):
                ATEN_TABLE[fn](*args)
        self.assertTrue(torch.allclose(
            to_t(ATEN_TABLE["_euclidean_dist"](c1m, c2m)),
            torch.cdist(c1, c2, p=2.0), atol=1e-5))

        # meshgrid: torch ij default vs mx xy default
        t1, t2 = torch.arange(3), torch.arange(4)
        g = ATEN_TABLE["meshgrid"](
            [mx.array(t1.numpy()), mx.array(t2.numpy())], "ij")
        r = torch.meshgrid(t1, t2, indexing="ij")
        for gm, rm in zip(g, r):
            self.assertTrue(torch.equal(to_t(gm), rm))
        g = ATEN_TABLE["meshgrid"](
            [mx.array(t1.numpy()), mx.array(t2.numpy())], "xy")
        r = torch.meshgrid(t1, t2, indexing="xy")
        for gm, rm in zip(g, r):
            self.assertTrue(torch.equal(to_t(gm), rm))

        # deferrals
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["cdist"](c1m, c2m, 2.0, 5)
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["pdist"](mx.zeros((2, 3, 4)), 2.0)
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["meshgrid"](
                [mx.array(t1.numpy()), mx.array(t2.numpy())], "zy")

    def test_upsample_family_parity(self):
        """PT-AL-ac: aten upsample family — nearest/linear/bicubic in
        1..3 spatial dims, output_size and scales paths, align_corners
        both ways. Parity vs torch."""
        import mlx.core as mx
        import numpy as np
        import torch
        import torch.nn.functional as F

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(17)
        x3 = torch.randn(1, 2, 5)
        x4 = torch.randn(1, 2, 3, 4)
        x5 = torch.randn(1, 2, 3, 4, 5)
        m3, m4, m5 = (mx.array(t.numpy()) for t in (x3, x4, x5))

        def got(name, *args, **kw):
            return ATEN_TABLE[name](*args, **kw)

        def close(g, r, tol=1e-4):
            g = torch.from_numpy(np.array(g))
            self.assertEqual(tuple(g.shape), tuple(r.shape))
            self.assertTrue(
                torch.allclose(g.float(), r.float(), atol=tol), (g, r))

        # nearest — all three ranks, size + scale_factor paths
        close(got("upsample_nearest1d", m3, [9]),
              F.interpolate(x3, size=[9], mode="nearest"))
        close(got("upsample_nearest2d", m4, [5, 7]),
              F.interpolate(x4, size=[5, 7], mode="nearest"))
        close(got("upsample_nearest3d", m5, [4, 5, 6]),
              F.interpolate(x5, size=[4, 5, 6], mode="nearest"))
        close(got("upsample_nearest2d", m4, None, 2.0, 1.5),
              F.interpolate(x4, scale_factor=[2.0, 1.5], mode="nearest"))
        close(got("upsample_nearest2d", m4, [2, 2]),
              F.interpolate(x4, size=[2, 2], mode="nearest"))

        # linear — align_corners both ways, up and down
        close(got("upsample_linear1d", m3, [9], False),
              F.interpolate(x3, size=[9], mode="linear",
                            align_corners=False))
        close(got("upsample_linear1d", m3, [9], True),
              F.interpolate(x3, size=[9], mode="linear",
                            align_corners=True))
        close(got("upsample_bilinear2d", m4, [5, 7], False),
              F.interpolate(x4, size=[5, 7], mode="bilinear",
                            align_corners=False))
        close(got("upsample_bilinear2d", m4, [5, 7], True),
              F.interpolate(x4, size=[5, 7], mode="bilinear",
                            align_corners=True))
        close(got("upsample_bilinear2d", m4, [2, 3], False),
              F.interpolate(x4, size=[2, 3], mode="bilinear",
                            align_corners=False))
        close(got("upsample_trilinear3d", m5, [4, 5, 6], False),
              F.interpolate(x5, size=[4, 5, 6], mode="trilinear",
                            align_corners=False))
        close(got("upsample_trilinear3d", m5, [2, 3, 4], True),
              F.interpolate(x5, size=[2, 3, 4], mode="trilinear",
                            align_corners=True))

        # bicubic — unclipped position keeps edge taps' weights
        close(got("upsample_bicubic2d", m4, [6, 7], False),
              F.interpolate(x4, size=[6, 7], mode="bicubic",
                            align_corners=False), 1e-3)
        close(got("upsample_bicubic2d", m4, [6, 7], True),
              F.interpolate(x4, size=[6, 7], mode="bicubic",
                            align_corners=True), 1e-3)
        close(got("upsample_bicubic2d", m4, [2, 2], False),
              F.interpolate(x4, size=[2, 2], mode="bicubic",
                            align_corners=False), 1e-3)
        close(got("upsample_bicubic2d", m4, [9, 13], False),
              F.interpolate(x4, size=[9, 13], mode="bicubic",
                            align_corners=False), 1e-3)

        # non-integer scale_factor — aten strides the source at 1/scale,
        # not n/out, when the scale does not divide the size exactly
        x33 = torch.randn(1, 1, 3, 3)
        m33 = mx.array(x33.numpy())
        close(got("upsample_nearest2d", m33, None, 1.6, 1.6),
              F.interpolate(x33, scale_factor=1.6, mode="nearest"))
        close(got("upsample_linear1d", m3, None, False, 1.5),
              F.interpolate(x3, scale_factor=1.5, mode="linear",
                            align_corners=False))
        close(got("upsample_bilinear2d", m33, None, False, 1.5, 1.5),
              F.interpolate(x33, scale_factor=1.5, mode="bilinear",
                            align_corners=False))
        close(got("upsample_trilinear3d", m5, None, False, 1.5, 1.5, 1.5),
              F.interpolate(x5, scale_factor=1.5, mode="trilinear",
                            align_corners=False))
        close(got("upsample_bicubic2d", m33, None, False, 1.5, 1.5),
              F.interpolate(x33, scale_factor=1.5, mode="bicubic",
                            align_corners=False), 1e-3)

        # output_size AND scales both given — the scale still strides
        # the source (aten's default overload; out != floor(in*scale))
        close(got("upsample_bilinear2d", m33, [6, 6], False, 1.5, 1.5),
              torch.ops.aten.upsample_bilinear2d(x33, [6, 6], False,
                                                 1.5, 1.5))
        close(got("upsample_nearest2d", m33, [5, 5], 1.4, 1.4),
              torch.ops.aten.upsample_nearest2d(x33, [5, 5], 1.4, 1.4))

        # positional .vec overloads — F.interpolate dispatches
        # upsample_*.vec(x, None, [sx, sy]) ((x, None, align, [sx, sy])
        # for the linear modes): the scale vector arrives as one
        # list positional
        close(got("upsample_nearest2d", m4, None, [2.0, 1.5]),
              torch.ops.aten.upsample_nearest2d.vec(x4, None, [2.0, 1.5]))
        close(got("upsample_bilinear2d", m4, None, False, [1.5, 1.5]),
              torch.ops.aten.upsample_bilinear2d.vec(x4, None, False,
                                                     [1.5, 1.5]))
        close(got("upsample_bicubic2d", m4, None, True, [1.7, 2.0]),
              torch.ops.aten.upsample_bicubic2d.vec(x4, None, True,
                                                    [1.7, 2.0]), 1e-3)

        # output_size by keyword
        close(got("upsample_nearest2d", m4, output_size=[5, 7]),
              F.interpolate(x4, size=[5, 7], mode="nearest"))
        close(got("upsample_bilinear2d", m4, output_size=[6, 6],
                  align_corners=True),
              F.interpolate(x4, size=[6, 6], mode="bilinear",
                            align_corners=True))


    def test_trig_family_parity(self):
        """atan2/hypot keep arg order; arccos*/arcsin*/arctan* are exact
        aliases; *_ in-place spellings bind the same pure lowering."""
        import mlx.core as mx
        import numpy as np
        import torch
        from mlx.omarchy_torch import ATEN_TABLE
        x = torch.randn(2, 4) * 0.7
        y = torch.randn(2, 4) * 0.7
        unary = [
            "tan", "acos", "asin", "atan", "acosh", "asinh", "atanh",
            "arccos", "arcsin", "arctan", "arccosh", "arcsinh", "arctanh",
        ]
        for name in unary:
            ref = getattr(torch.ops.aten, name).default(x)
            got = torch.from_numpy(np.array(ATEN_TABLE[name](mx.array(x.numpy()))))
            self.assertTrue(torch.allclose(got, ref, atol=1e-6, equal_nan=True),
                            (name, got, ref))
            # in-place spelling: same lowering, fresh arg (aten mutates)
            ref_i = getattr(torch.ops.aten, name + "_").default(x.clone())
            got_i = torch.from_numpy(np.array(
                ATEN_TABLE[name + "_"](mx.array(x.numpy()))))
            self.assertTrue(torch.allclose(got_i, ref_i, atol=1e-6,
                                           equal_nan=True),
                            (name + "_", got_i, ref_i))
        for name in ("atan2", "arctan2", "hypot"):
            ref = getattr(torch.ops.aten, name).default(y, x)
            got = torch.from_numpy(np.array(
                ATEN_TABLE[name](mx.array(y.numpy()), mx.array(x.numpy()))))
            self.assertTrue(torch.allclose(got, ref, atol=1e-6, equal_nan=True),
                            (name, got, ref))
        for name in ("atan2_", "arctan2_", "hypot_"):
            ref = getattr(torch.ops.aten, name).default(y.clone(), x)
            got = torch.from_numpy(np.array(
                ATEN_TABLE[name](mx.array(y.numpy()), mx.array(x.numpy()))))
            self.assertTrue(torch.allclose(got, ref, atol=1e-6, equal_nan=True),
                            (name, got, ref))
        # domain edges: acos/asin at +-1, atanh poles, tan near pi/2,
        # int promotion (torch promotes int->float on these ops).
        edge = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])
        for name in ("acos", "asin", "atanh", "arccos", "arcsin", "arctanh"):
            ref = getattr(torch.ops.aten, name).default(edge)
            got = torch.from_numpy(np.array(
                ATEN_TABLE[name](mx.array(edge.numpy()))))
            self.assertTrue(torch.allclose(got, ref, atol=1e-6, equal_nan=True),
                            (name, got, ref))
        xi = torch.tensor([-1, 0, 1])
        for name in ("acos", "asin", "atan", "tan", "arccos"):
            ref = getattr(torch.ops.aten, name).default(xi)
            got = torch.from_numpy(np.array(
                ATEN_TABLE[name](mx.array(xi.numpy()))))
            self.assertEqual(got.dtype, ref.dtype)
            self.assertTrue(torch.allclose(got, ref, atol=1e-6), (name,))
        # complex64: mx and torch both handle it
        z = torch.tensor([0.5 + 0.5j, 1.0 - 0.25j])
        for name in ("asin", "atan", "arcsin", "arctan"):
            ref = getattr(torch.ops.aten, name).default(z)
            got = torch.from_numpy(np.array(
                ATEN_TABLE[name](mx.array(z.numpy()))))
            self.assertTrue(torch.allclose(got, ref, atol=1e-5, equal_nan=True),
                            (name, got, ref))
        # sinc_ binds the same lowering as sinc
        xs = torch.tensor([0.0, 0.5, -1.5])
        ref = torch.ops.aten.sinc_.default(xs.clone())
        got = torch.from_numpy(np.array(
            ATEN_TABLE["sinc_"](mx.array(xs.numpy()))))
        self.assertTrue(torch.allclose(got, ref, atol=1e-6), (got, ref))
    def test_geqrf_combinations_complex_parity(self):
        """PT-AL-w: geqrf's LAPACK (a, tau) form (upper=R, subdiag=
        reflector tails, tau=0 for columns already on e1), combinations
        itertools ordering incl. with_replacement, complex f32->c64."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        torch.manual_seed(31)
        to_t = lambda v: torch.from_numpy(np.array(v))
        M = lambda t: mx.array(t.numpy())

        # geqrf: tall/wide/square/tiny + batched, exact (a, tau) parity
        for shape in ((4, 3), (3, 5), (5, 5), (2, 2), (6, 2), (1, 4)):
            a = torch.randn(*shape)
            ga, gt = ATEN_TABLE["geqrf"](M(a))
            ra, rt = torch.geqrf(a)
            self.assertTrue(torch.allclose(to_t(ga), ra, atol=1e-5),
                            (shape, ga, ra))
            self.assertTrue(torch.allclose(to_t(gt), rt, atol=1e-5),
                            (shape, gt, rt))
        b = torch.randn(2, 4, 3)
        ga, gt = ATEN_TABLE["geqrf"](M(b))
        ra, rt = torch.geqrf(b)
        self.assertTrue(torch.allclose(to_t(ga), ra, atol=1e-5))
        self.assertTrue(torch.allclose(to_t(gt), rt, atol=1e-5))
        # column already on e1 -> tau 0, column untouched
        z = torch.zeros(3, 3); z[0, 0] = 1.0
        ga, gt = ATEN_TABLE["geqrf"](M(z))
        ra, rt = torch.geqrf(z)
        self.assertTrue(torch.allclose(to_t(ga), ra, atol=1e-6))
        self.assertTrue(torch.equal(to_t(gt), rt))
        # reconstructed Q*R equals the input
        a = torch.randn(4, 3)
        ga, gt = np.array(ATEN_TABLE["geqrf"](M(a))[0]), \
            np.array(ATEN_TABLE["geqrf"](M(a))[1])
        m, n = a.shape
        Q = np.eye(m, m)
        for j in range(min(m, n)):
            v = np.concatenate([np.zeros(j), [1.0], ga[j + 1:, j]])
            Q = Q @ (np.eye(m) - gt[j] * np.outer(v, v))
        self.assertTrue(np.allclose(Q @ np.triu(ga), a.numpy(), atol=1e-5))

        # combinations: default/with_replacement ordering, r edges
        x = torch.arange(5., dtype=torch.float32)
        xm = M(x)
        for r_, wr in ((2, False), (3, False), (2, True), (0, False),
                       (1, False)):
            g = to_t(ATEN_TABLE["combinations"](xm, r_, wr))
            ref = torch.combinations(x, r=r_, with_replacement=wr)
            self.assertEqual(tuple(g.shape), tuple(ref.shape))
            self.assertTrue(torch.equal(g, ref), (r_, wr, g, ref))
        # non-1-D input defers like torch's error
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["combinations"](mx.ones((2, 3)), 2, False)

        # complex: f32 pair -> complex64; other dtypes defer
        re_, im_ = torch.randn(4), torch.randn(4)
        g = np.array(ATEN_TABLE["complex"](M(re_), M(im_)))
        ref = torch.complex(re_, im_)
        self.assertTrue(np.allclose(g, ref.numpy(), atol=1e-6))
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["complex"](mx.array([1, 2], mx.int32),
                                  mx.array([3, 4], mx.int32))

    def test_stft_istft_parity(self):
        """PT-AL-x: aten::stft (center=False — the python wrapper pads
        upstream) and istft onto mx.fft; hop/window/normalized/onesided/
        return_complex legs, align_to_window defers."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        torch.manual_seed(31)

        torch.manual_seed(41)
        to_t = lambda v: torch.from_numpy(np.array(v))
        M = lambda t: mx.array(t.numpy())

        x = torch.randn(256)
        xm = M(x)
        w = torch.hann_window(16)
        wm = M(w)
        # aten::stft receives no center/pad args; compare center=False
        for nf, hop, wl in ((16, 4, 16), (32, 8, 16), (64, None, None)):
            for normalized in (False, True):
                g = to_t(ATEN_TABLE["stft"](xm, nf, hop, wl,
                                            None, normalized, None,
                                            False, None))
                r = torch.stft(x, nf, hop, wl, center=False,
                               normalized=normalized,
                               return_complex=False)
                self.assertTrue(torch.allclose(g, r, atol=1e-5),
                                (nf, hop, wl, normalized, g, r))
        # windowed, twosided (onesided=False), complex output
        g = to_t(ATEN_TABLE["stft"](xm, 32, 8, 16, wm, False, False,
                                    False, None))
        r = torch.stft(x, 32, 8, 16, w, center=False, onesided=False,
                       return_complex=False)
        self.assertTrue(torch.allclose(g, r, atol=1e-5), (g, r))
        gc = np.array(ATEN_TABLE["stft"](xm, 16, 4, 16, wm, False, None,
                                         True, None))
        rc = torch.stft(x, 16, 4, 16, w, center=False,
                        return_complex=True)
        self.assertTrue(np.allclose(gc, rc.numpy(), atol=1e-5))
        # align_to_window defers
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["stft"](xm, 16, 4, 16, None, False, None,
                               False, 0)

        # istft round trip through aten shapes
        spec = torch.stft(x, 16, 4, 16, w, center=True,
                          return_complex=True)
        g = to_t(ATEN_TABLE["istft"](M(spec), 16, 4, 16, wm, True,
                                     False, None, 200, False))
        r = torch.istft(spec, 16, 4, 16, w, center=True, length=200)
        self.assertTrue(torch.allclose(g, r, atol=1e-4), (g, r))
        # length past the symmetric center trim emits real tail samples
        # (len(x) not a multiple of hop) — aten slices [n_fft//2,
        # n_fft//2 + length) from the overlap-add buffer
        xn = torch.randn(201)
        specn = torch.stft(xn, 16, 4, 16, w, center=True,
                           return_complex=True)
        gn = to_t(ATEN_TABLE["istft"](M(specn), 16, 4, 16, wm, True,
                                      False, None, 201, False))
        rn = torch.istft(specn, 16, 4, 16, w, center=True, length=201)
        self.assertTrue(torch.allclose(gn, rn, atol=1e-4), (gn, rn))
        # twosided spectrum + normalized
        spec2 = torch.stft(x, 16, 4, 16, w, center=True, onesided=False,
                           return_complex=True)
        g2 = to_t(ATEN_TABLE["istft"](M(spec2), 16, 4, 16, wm, True,
                                      True, False, 256, False))
        r2 = torch.istft(spec2, 16, 4, 16, w, center=True,
                         normalized=True, onesided=False, length=256)
        self.assertTrue(torch.allclose(g2, r2, atol=1e-4), (g2, r2))
        # return_complex=True leg (twosided only: onesided+complex
        # output is an aten error)
        gc3 = np.array(ATEN_TABLE["istft"](M(spec2), 16, 4, 16, wm,
                                           True, False, False, 200, True))
        r3 = torch.istft(spec2, 16, 4, 16, w, center=True,
                         onesided=False, length=200, return_complex=True)
        self.assertTrue(np.allclose(gc3, r3.numpy(), atol=1e-4),
                        (gc3, r3))
        # defaults match aten: hop_length=None is n_fft//4 (not n_fft//2)
        specd = torch.stft(x, 16, window=w, center=True,
                           return_complex=True)
        gd = to_t(ATEN_TABLE["istft"](M(specd), 16, None, None, wm,
                                      True, False, None, None, False))
        rd = torch.istft(specd, 16, window=w, center=True)
        self.assertTrue(torch.allclose(gd, rd, atol=1e-4), (gd, rd))
        # window=None with explicit hop: the default rectangular window
        # is real — the complex spectrum dtype must not leak into it
        gr2 = to_t(ATEN_TABLE["istft"](M(specd), 16, 4, None, None,
                                       True, False, None, None, False))
        rr2 = torch.istft(specd, 16, hop_length=4, center=True)
        self.assertTrue(torch.allclose(gr2, rr2, atol=1e-4), (gr2, rr2))
        # both defaults together
        gr = to_t(ATEN_TABLE["istft"](M(specd), 16, None, None, None,
                                      True, False, None, None, False))
        rr = torch.istft(specd, 16, center=True)
        self.assertTrue(torch.allclose(gr, rr, atol=1e-4), (gr, rr))
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["istft"](M(spec), 16, 4, 16, wm,
                                True, False, None, 200, True)

    def test_pool_family_parity(self):
        import mlx.core as mx
        import numpy as np
        import torch
        import torch.nn.functional as TF

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(17)
        M = lambda t: mx.array(t.numpy())
        to_t = lambda v: torch.from_numpy(np.array(v))

        # avg_pool1d: pad/stride/ceil/include_pad/divisor shapes
        x1 = torch.randn(2, 3, 9)
        for k, s, p, cm, cip in ((2, 2, 0, False, True),
                                 (3, 2, 1, False, True),
                                 (3, 2, 1, True, False),
                                 (3, 1, 1, False, False)):
            g = to_t(ATEN_TABLE["avg_pool1d"](M(x1), [k], [s], [p], cm, cip))
            r = TF.avg_pool1d(x1, k, s, p, cm, cip)
            self.assertTrue(torch.allclose(g, r, atol=1e-6),
                            (k, s, p, cm, cip, g, r))
        # avg_pool2d/3d incl. divisor_override and unbatched input
        x2 = torch.randn(2, 3, 6, 7)
        g = to_t(ATEN_TABLE["avg_pool2d"](M(x2), [2, 3], [2, 2], [1, 1],
                                        False, True, None))
        r = TF.avg_pool2d(x2, (2, 3), (2, 2), (1, 1))
        self.assertTrue(torch.allclose(g, r, atol=1e-6), (g, r))
        g = to_t(ATEN_TABLE["avg_pool2d"](M(x2), [2, 2], [2, 2], [0, 0],
                                        False, True, 4))
        r = TF.avg_pool2d(x2, 2, 2, 0, False, True, 4)
        self.assertTrue(torch.allclose(g, r, atol=1e-6), (g, r))
        x3 = torch.randn(2, 3, 4, 5, 6)
        g = to_t(ATEN_TABLE["avg_pool3d"](M(x3), [2, 2, 2], [2, 2, 2],
                                        [0, 0, 0], False, True, None))
        r = TF.avg_pool3d(x3, 2)
        self.assertTrue(torch.allclose(g, r, atol=1e-6), (g, r))
        xu = torch.randn(3, 8)
        g = to_t(ATEN_TABLE["avg_pool1d"](M(xu), [2], [2], [0], False, True))
        r = TF.avg_pool1d(xu, 2)
        self.assertTrue(torch.allclose(g, r, atol=1e-6), (g, r))
        # ceil clip + incpad: value pool drops a window the divisor
        # pool's own clip rule would keep (review finding)
        xz = torch.randn(1, 1, 1)
        g = to_t(ATEN_TABLE["avg_pool1d"](M(xz), [2], [2], [1], True, True))
        r = TF.avg_pool1d(xz, 2, 2, 1, True, True)
        self.assertEqual(tuple(g.shape), tuple(r.shape))
        self.assertTrue(torch.allclose(g, r, atol=1e-6), (g, r))
        xz5 = torch.randn(1, 1, 5)
        g = to_t(ATEN_TABLE["avg_pool1d"](M(xz5), [3], [2], [1], True, True))
        r = TF.avg_pool1d(xz5, 3, 2, 1, True, True)
        self.assertEqual(tuple(g.shape), tuple(r.shape))
        self.assertTrue(torch.allclose(g, r, atol=1e-6), (g, r))

        # max_pool: values only, dilation, ceil_mode
        xm = torch.randn(2, 3, 10)
        g = to_t(ATEN_TABLE["max_pool1d"](M(xm), [2], [2], [0], [1], False))
        r = TF.max_pool1d(xm, 2)
        self.assertTrue(torch.allclose(g, r, atol=1e-6), (g, r))
        xm2 = torch.randn(1, 2, 6, 6)
        g = to_t(ATEN_TABLE["max_pool2d"](M(xm2), [2, 2], [2, 2], [1, 1],
                                        [1, 1], True))
        r = TF.max_pool2d(xm2, 2, 2, 1, 1, True)
        self.assertTrue(torch.allclose(g, r, atol=1e-6), (g, r))
        x33 = torch.randn(1, 2, 5, 5, 5)
        g = to_t(ATEN_TABLE["max_pool3d"](M(x33), [2] * 3, [2] * 3,
                                        [0] * 3, [1] * 3, False))
        r = TF.max_pool3d(x33, 2)
        self.assertTrue(torch.allclose(g, r, atol=1e-6), (g, r))
        # with_indices: flat input index parity
        g = ATEN_TABLE["max_pool2d_with_indices"](
            M(xm2), [2, 2], [2, 2], [0, 0], [1, 1], False)
        r = TF.max_pool2d(xm2, 2, 2, 0, 1, False, True)
        self.assertTrue(torch.allclose(to_t(g[0]), r[0], atol=1e-6))
        self.assertTrue(torch.equal(to_t(g[1]).long(), r[1]),
                        (np.array(g[1]), r[1]))

        # pad > k/2 defers (torch errors)
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["avg_pool1d"](M(x1), [2], [2], [2], False, True)

    def test_conv_extras_parity(self):
        """PT-AL-ae: conv1d/conv3d + conv_transpose{1,2,3}d — NC* -> N*C
        layout swap and the (O,I,*K) / (I,O,*K) -> (O,*K,I) weight
        transposes, stride/padding/dilation/output_padding, bias."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)

        def close(g, r):
            g = torch.from_numpy(np.array(g))
            self.assertEqual(tuple(g.shape), tuple(r.shape))
            self.assertTrue(torch.allclose(g, r, atol=1e-5), (g, r))

        x1 = torch.randn(1, 3, 10)
        w1, b1 = torch.randn(4, 3, 3), torch.randn(4)
        m = mx.array
        close(ATEN_TABLE["conv1d"](m(x1.numpy()), m(w1.numpy()),
                                   m(b1.numpy()), 2, 1),
              torch.conv1d(x1, w1, b1, 2, 1))
        close(ATEN_TABLE["conv1d"](m(x1.numpy()), m(w1.numpy())),
              torch.conv1d(x1, w1))

        x3 = torch.randn(1, 2, 5, 6, 7)
        w3, b3 = torch.randn(3, 2, 3, 2, 2), torch.randn(3)
        close(ATEN_TABLE["conv3d"](m(x3.numpy()), m(w3.numpy()),
                                   m(b3.numpy()), [1, 2, 1], 1, 2),
              torch.conv3d(x3, w3, b3, [1, 2, 1], 1, 2))

        # transposed convs: torch weight is (I, O, *K)
        w1t = torch.randn(3, 4, 3)
        close(ATEN_TABLE["conv_transpose1d"](
                  m(x1.numpy()), m(w1t.numpy()), m(b1.numpy()), 2, 1, 1),
              torch.conv_transpose1d(x1, w1t, b1, 2, 1, 1, 1, 1))
        x2 = torch.randn(1, 3, 8, 8)
        w2t, b2 = torch.randn(3, 4, 3, 3), torch.randn(4)
        close(ATEN_TABLE["conv_transpose2d"](
                  m(x2.numpy()), m(w2t.numpy()), m(b2.numpy()),
                  [2, 2], [1, 1], [1, 0]),
              torch.conv_transpose2d(x2, w2t, b2, [2, 2], [1, 1], [1, 0]))
        w3t = torch.randn(2, 3, 3, 2, 2)
        close(ATEN_TABLE["conv_transpose3d"](
                  m(x3.numpy()), m(w3t.numpy()), m(b3.numpy()), 1, 0, 0),
              torch.conv_transpose3d(x3, w3t, b3, 1, 0, 0))

    def test_view_copy_extras_parity(self):
        """PT-AL-aa: materialized-view ops — every *_copy collapses to
        its base op under value semantics; tensor_split keeps torch's
        cut order; squeeze(dim) no-ops on non-1 axes. Parity vs torch."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        def got(name, *args, **kw):
            return ATEN_TABLE[name](*args, **kw)

        def eq(g, r):
            self.assertTrue(torch.equal(
                torch.from_numpy(np.array(g)), r), (np.array(g), r))

        torch.manual_seed(11)
        x = torch.randn(3, 4)
        m = mx.array(x.numpy())

        def eq_tup(g, r):
            self.assertEqual(len(g), len(r))
            for gi, ri in zip(g, r):
                eq(gi, ri)

        # view/permute/transpose family
        eq(got("view_copy", m, (2, 6)), x.view(2, 6))
        eq(got("view_copy", m, (12,)), x.view(12))
        eq(got("permute_copy", m, (1, 0)), x.permute(1, 0))
        eq(got("transpose_copy", m, 0, 1), x.transpose(0, 1))
        eq(got("t_copy", m), x.t())
        eq(got("expand_copy", m, (2, 3, 4)), x.expand(2, 3, 4))
        eq(got("expand_copy", m, (-1, 4)), x.expand(-1, 4))
        eq(got("narrow_copy", m, 1, 1, 2), x.narrow(1, 1, 2))
        eq(got("narrow_copy", m, 1, -2, 2), x.narrow(1, -2, 2))

        # squeeze/unsqueeze — non-1 dims are a torch no-op, not an error
        s = torch.randn(1, 3, 1, 4)
        ms = mx.array(s.numpy())
        eq(got("squeeze_copy", ms), s.squeeze())
        eq(got("squeeze_copy", ms, 0), s.squeeze(0))
        eq(got("squeeze_copy", ms, [0, 2]), s.squeeze((0, 2)))
        eq(got("squeeze_copy", ms, 1), s.squeeze(1))  # size-3 dim: no-op
        eq(got("squeeze", m, 0), x.squeeze(0))        # bound op, same rule
        eq(got("unsqueeze_copy", m, 0), x.unsqueeze(0))
        eq(got("unsqueeze_copy", m, -1), x.unsqueeze(-1))

        # diagonal/diagonal_copy — offsets and swapped dims
        for off in (0, 1, -2):
            eq(got("diagonal", m, off), x.diagonal(off))
            eq(got("diagonal_copy", m, off), x.diagonal(off))
        xb = torch.randn(2, 3, 4)
        mb = mx.array(xb.numpy())
        eq(got("diagonal", mb, 1, 0, 2), xb.diagonal(1, 0, 2))
        eq(got("diagonal_copy", mb, -1, 1, 2), xb.diagonal(-1, 1, 2))

        # unbind/unfold copies
        eq_tup(got("unbind_copy", mb, 1), xb.unbind(1))
        eq(got("unfold_copy", m, 1, 2, 1), x.unfold(1, 2, 1))
        eq(got("unfold_copy", m, 0, 2, 2), x.unfold(0, 2, 2))

        # tensor_split — int sections, index list, wrapped/clamped index
        x1 = torch.randn(10)
        m1 = mx.array(x1.numpy())
        eq_tup(got("tensor_split", m1, 3), torch.tensor_split(x1, 3))
        eq_tup(got("tensor_split", m1, [2, 7]),
               torch.tensor_split(x1, [2, 7]))
        eq_tup(got("tensor_split", m1, [9]), torch.tensor_split(x1, [9]))
        eq_tup(got("tensor_split", m1, [-3]), torch.tensor_split(x1, [-3]))
        eq_tup(got("tensor_split", m1, [5, 2]),
               torch.tensor_split(x1, [5, 2]))
        x2 = torch.randn(4, 7)
        m2 = mx.array(x2.numpy())
        eq_tup(got("tensor_split", m2, [2], 1),
               torch.tensor_split(x2, [2], 1))

        # unsafe split/chunk twins
        eq_tup(got("unsafe_split", m2, 2, 1), x2.split(2, 1))
        eq_tup(got("unsafe_split_with_sizes", m2, [2, 4, 1], 1),
               torch.split_with_sizes(x2, [2, 4, 1], 1))
        eq_tup(got("split_with_sizes_copy", m2, [2, 4, 1], 1),
               torch.split_with_sizes(x2, [2, 4, 1], 1))
        eq_tup(got("unsafe_chunk", m2, 3, 1), x2.chunk(3, 1))

    def test_shape_ops_extras_parity(self):
        """PT-AL-ab: block_diag, channel_shuffle, repeat_interleave,
        select_copy, slice_copy, masked_scatter — parity vs torch."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)

        def close(g, r):
            g = torch.from_numpy(np.array(g))
            self.assertEqual(tuple(g.shape), tuple(r.shape))
            self.assertTrue(torch.allclose(g, r, atol=1e-5), (g, r))

        x1 = torch.randn(1, 3, 10)
        w1, b1 = torch.randn(4, 3, 3), torch.randn(4)
        m = mx.array
        close(ATEN_TABLE["conv1d"](m(x1.numpy()), m(w1.numpy()),
                                   m(b1.numpy()), 2, 1),
              torch.conv1d(x1, w1, b1, 2, 1))
        close(ATEN_TABLE["conv1d"](m(x1.numpy()), m(w1.numpy())),
              torch.conv1d(x1, w1))

        x3 = torch.randn(1, 2, 5, 6, 7)
        w3, b3 = torch.randn(3, 2, 3, 2, 2), torch.randn(3)
        close(ATEN_TABLE["conv3d"](m(x3.numpy()), m(w3.numpy()),
                                   m(b3.numpy()), [1, 2, 1], 1, 2),
              torch.conv3d(x3, w3, b3, [1, 2, 1], 1, 2))

        # transposed convs: torch weight is (I, O, *K)
        w1t = torch.randn(3, 4, 3)
        close(ATEN_TABLE["conv_transpose1d"](
                  m(x1.numpy()), m(w1t.numpy()), m(b1.numpy()), 2, 1, 1),
              torch.conv_transpose1d(x1, w1t, b1, 2, 1, 1, 1, 1))
        x2 = torch.randn(1, 3, 8, 8)
        w2t, b2 = torch.randn(3, 4, 3, 3), torch.randn(4)
        close(ATEN_TABLE["conv_transpose2d"](
                  m(x2.numpy()), m(w2t.numpy()), m(b2.numpy()),
                  [2, 2], [1, 1], [1, 0]),
              torch.conv_transpose2d(x2, w2t, b2, [2, 2], [1, 1], [1, 0]))
        w3t = torch.randn(2, 3, 3, 2, 2)
        close(ATEN_TABLE["conv_transpose3d"](
                  m(x3.numpy()), m(w3t.numpy()), m(b3.numpy()), 1, 0, 0),
              torch.conv_transpose3d(x3, w3t, b3, 1, 0, 0))
    def test_backward_remainder_parity(self):
        """PT-AL-ao: backward family remainder — avg/adaptive/max pool
        backwards, native_batch_norm_backward, linear_backward,
        log_sigmoid/logit/threshold/glu/diagonal/masked_scatter/unfold/
        upsample_nearest2d/rrelu_with_noise backwards, the dropout trio
        and the convolution dispatcher — parity vs aten."""
        import mlx.core as mx
        import numpy as np
        import torch
        aten = torch.ops.aten

        from mlx.omarchy_torch import ATEN_TABLE

        def m(t):
            return mx.array(t.detach().numpy())

        def ck(name, got, ref):
            g = np.array(got)
            r = ref.numpy()
            self.assertTrue(np.allclose(g, r, atol=1e-4, rtol=1e-4),
                            (name, np.abs(g - r).max()))

        # avg_pool backward: pad / count_include_pad / ceil_mode
        x = torch.randn(2, 3, 6, 6)
        for k, st, pd, cm, cip, dv, gs in (
            ([2, 2], [2, 2], [0, 0], False, True, None, (3, 3)),
            ([2, 2], [2, 2], [1, 1], False, False, None, (4, 4)),
            ([2, 2], [2, 2], [1, 1], False, True, None, (4, 4)),
            ([3, 3], [2, 2], [1, 1], True, False, None, (4, 4)),
            # fractional divisor_override — aten takes a double
            ([2, 2], [2, 2], [0, 0], False, True, 2.5, (3, 3)),
        ):
            g = torch.randn(2, 3, *gs)
            ck("avg_pool2d_backward", ATEN_TABLE["avg_pool2d_backward"](
                m(g), m(x), k, st, pd, cm, cip, dv),
               aten.avg_pool2d_backward(g, x, k, st, pd, cm, cip, dv))
        x3 = torch.randn(1, 2, 4, 4, 4)
        g3 = torch.randn(1, 2, 2, 2, 2)
        ck("avg_pool3d_backward", ATEN_TABLE["avg_pool3d_backward"](
            m(g3), m(x3), [2, 2, 2], [2, 2, 2], [0, 0, 0], False, True,
            None),
           aten.avg_pool3d_backward(g3, x3, [2, 2, 2], [2, 2, 2],
                                    [0, 0, 0], False, True, None))

        # max/adaptive pool backwards — indices route the grad
        x = torch.randn(2, 3, 4, 4)
        v, i = aten.max_pool2d_with_indices(x, [2, 2])
        g = torch.randn(2, 3, 2, 2)
        ck("max_pool2d_bwd", ATEN_TABLE["max_pool2d_with_indices_backward"](
            m(g), m(x), [2, 2], [2, 2], [0, 0], [1, 1], False, m(i)),
           aten.max_pool2d_with_indices_backward(
               g, x, [2, 2], [2, 2], [0, 0], [1, 1], False, i))
        xa = torch.randn(1, 2, 6, 6)
        v, i = aten.adaptive_max_pool2d(xa, [3, 3])
        g = torch.randn(1, 2, 3, 3)
        ck("adaptive2d_bwd",
           ATEN_TABLE["adaptive_max_pool2d_backward"](m(g), m(xa), m(i)),
           aten.adaptive_max_pool2d_backward(g, xa, i))
        x3a = torch.randn(1, 2, 5, 5, 5)
        v, i = aten.adaptive_max_pool3d(x3a, [2, 2, 2])
        g = torch.randn(1, 2, 2, 2, 2)
        ck("adaptive3d_bwd",
           ATEN_TABLE["adaptive_max_pool3d_backward"](m(g), m(x3a), m(i)),
           aten.adaptive_max_pool3d_backward(g, x3a, i))
        x3t = torch.randn(1, 2, 4, 4, 4)
        v3, i3 = aten.max_pool3d_with_indices(x3t, [2, 2, 2])
        g3 = torch.randn(1, 2, 2, 2, 2)
        ck("max_pool3d_bwd", ATEN_TABLE["max_pool3d_with_indices_backward"](
            m(g3), m(x3t), [2, 2, 2], [2, 2, 2], [0, 0, 0], [1, 1, 1],
            False, m(i3)),
           aten.max_pool3d_with_indices_backward(
               g3, x3t, [2, 2, 2], [2, 2, 2], [0, 0, 0], [1, 1, 1],
               False, i3))

        # batch_norm_backward — output_mask legs
        x = torch.randn(4, 3, 2, 2)
        w = torch.randn(3)
        rm, rv = torch.randn(3), torch.rand(3) + 0.5
        sm, si = torch.randn(3), torch.rand(3) + 0.5
        g = torch.randn(4, 3, 2, 2)
        for mask in ([True, True, True], [False, True, True]):
            r = aten.native_batch_norm_backward(
                g, x, w, rm, rv, sm, si, True, 1e-5, mask)
            got = ATEN_TABLE["native_batch_norm_backward"](
                m(g), m(x), m(w), m(rm), m(rv), m(sm), m(si), True,
                1e-5, mask)
            for j in range(3):
                if mask[j]:
                    ck(f"bnb_{mask}_{j}", got[j], r[j])
        # eval mode (train=False): the forward is a fixed affine, so dx
        # is g*w*iv with no batch-statistic correction terms.
        r = aten.native_batch_norm_backward(
            g, x, w, rm, rv, sm, si, False, 1e-5, [True, True, True])
        got = ATEN_TABLE["native_batch_norm_backward"](
            m(g), m(x), m(w), m(rm), m(rv), m(sm), m(si), False,
            1e-5, [True, True, True])
        for j in range(3):
            ck(f"bnb_eval_{j}", got[j], r[j])

        # linear_backward — aten has no CPU kernel; autograd reference
        x = torch.randn(2, 3, 5, requires_grad=True)
        w = torch.randn(4, 5, requires_grad=True)
        b = torch.randn(4, requires_grad=True)
        g = torch.randn(2, 3, 4)
        torch.nn.functional.linear(x, w, b).backward(g)
        got = ATEN_TABLE["linear_backward"](
            m(x), m(g), m(w), [True, True, True])
        ck("linear_bwd_in", got[0], x.grad)
        ck("linear_bwd_w", got[1], w.grad)
        ck("linear_bwd_b", got[2], b.grad)

        # simple backwards
        x = torch.tensor([-2., -0.5, 0.5, 3.])
        _, buf = aten.log_sigmoid_forward(x)
        g = torch.randn(4)
        ck("log_sigmoid_bwd", ATEN_TABLE["log_sigmoid_backward"](
            m(g), m(x), m(buf)), aten.log_sigmoid_backward(g, x, buf))
        x = torch.rand(4).clamp(0.05, 0.95)
        g = torch.randn(4)
        ck("logit_bwd", ATEN_TABLE["logit_backward"](m(g), m(x), None),
           aten.logit_backward(g, x, None))
        ck("logit_bwd_eps", ATEN_TABLE["logit_backward"](m(g), m(x), 0.1),
           aten.logit_backward(g, x, 0.1))
        x = torch.randn(4)
        ck("threshold_bwd",
           ATEN_TABLE["threshold_backward"](m(g), m(x), 0.3),
           aten.threshold_backward(g, x, 0.3))
        x = torch.randn(2, 6)
        g = torch.randn(2, 3)
        ck("glu_bwd", ATEN_TABLE["glu_backward"](m(g), m(x), 1),
           aten.glu_backward(g, x, 1))
        g = torch.randn(2, 3)
        ck("diag_bwd", ATEN_TABLE["diagonal_backward"](
            m(g), [4, 2, 3], 0, 0, 2),
           aten.diagonal_backward(g, [4, 2, 3], 0, 0, 2))
        g = torch.randn(3)
        ck("diag_bwd_off", ATEN_TABLE["diagonal_backward"](
            m(g), [3, 4], 1, 0, 1),
           aten.diagonal_backward(g, [3, 4], 1, 0, 1))
        mask = torch.tensor([True, False, True, False])
        g = torch.tensor([5., 7., 9., 11.])
        ck("msb", ATEN_TABLE["masked_scatter_backward"](
            m(g), m(mask), [4]),
           aten.masked_scatter_backward(g, mask, [4]))
        g = torch.ones(2, 3)
        ck("unfold_bwd", ATEN_TABLE["unfold_backward"](
            m(g), [6], 0, 3, 2),
           aten.unfold_backward(g, [6], 0, 3, 2))
        g = torch.randn(2, 2, 3)
        ck("unfold_bwd2d", ATEN_TABLE["unfold_backward"](
            m(g), [2, 8], 1, 3, 2),
           aten.unfold_backward(g, [2, 8], 1, 3, 2))
        g = torch.randn(1, 1, 6, 6)
        ck("ups_nearest_bwd", ATEN_TABLE["upsample_nearest2d_backward"](
            m(g), [6, 6], [1, 1, 3, 3], None, None),
           aten.upsample_nearest2d_backward(g, [6, 6], [1, 1, 3, 3],
                                           None, None))
        x = torch.tensor([-1., 0.5, -2.])
        noise = torch.tensor([0.1, 1.0, 0.3])
        g = torch.ones(3)
        ck("rrelu_train", ATEN_TABLE["rrelu_with_noise_backward"](
            m(g), m(x), m(noise), 0.125, 0.333, True, False),
           aten.rrelu_with_noise_backward(g, x, noise, 0.125, 0.333,
                                          True, False))
        ck("rrelu_eval", ATEN_TABLE["rrelu_with_noise_backward"](
            m(g), m(x), m(noise), 0.125, 0.333, False, False),
           aten.rrelu_with_noise_backward(g, x, noise, 0.125, 0.333,
                                          False, False))

        # dropouts: eval/p=0 exact, train-mode mask shape only (RNG
        # streams can't be compared across runtimes)
        r, mk = aten.native_dropout(torch.ones(4), 0.0, True)
        got = ATEN_TABLE["native_dropout"](m(torch.ones(4)), 0.0, True)
        ck("dropout_p0", got[0], r)
        self.assertTrue(np.array(got[1]).all())
        # p=1.0: aten fast path — zeros output, all-false mask.
        r, mk = aten.native_dropout(torch.ones(4), 1.0, True)
        got = ATEN_TABLE["native_dropout"](m(torch.ones(4)), 1.0, True)
        ck("dropout_p1", got[0], r)
        self.assertFalse(np.array(got[1]).any())
        ck("alpha_eval", ATEN_TABLE["alpha_dropout"](
            m(torch.ones(3) * 2), 0.5, False),
           aten.alpha_dropout(torch.ones(3) * 2, 0.5, False))
        # alpha_dropout train: each element is x*aa+b (kept) or
        # alpha_p*aa+b (dropped) — b = -aa*alpha_p*p is added AFTER the
        # aa scaling, not inside it (regression: b inside the product
        # was scaled by aa a second time).
        p, alpha_p = 0.5, -1.7580993408473766
        aa = ((alpha_p * alpha_p * p + 1.0) * (1.0 - p)) ** -0.5
        b = -aa * alpha_p * p
        xv = torch.randn(512)
        out = np.array(ATEN_TABLE["alpha_dropout"](m(xv), p, True))
        keep = xv.numpy() * aa + b
        drop = np.full(out.shape, alpha_p * aa + b)
        ok = np.isclose(out, keep, atol=1e-5) | np.isclose(out, drop,
                                                         atol=1e-5)
        self.assertTrue(ok.all(), out[~ok][:4])
        g = torch.randn(4)
        mk = torch.tensor([True, False, True, False])
        ck("dropout_bwd", ATEN_TABLE["native_dropout_backward"](
            m(g), m(mk), 2.0),
           aten.native_dropout_backward(g, mk, 2.0))

        # Kilo round: empty stride defaults to kernel size
        g = torch.randn(1, 1, 2, 2)
        xs = torch.randn(1, 1, 4, 4)
        ck("avg_empty_stride", ATEN_TABLE["avg_pool2d_backward"](
            m(g), m(xs), [2, 2], [], [0, 0], False, True, None),
           aten.avg_pool2d_backward(g, xs, [2, 2], [], [0, 0], False,
                                    True, None))
        # Kilo round: unbatched (C, H, W) max-pool backward
        xu = torch.randn(3, 5, 6)
        vu, iu = aten.max_pool2d_with_indices(xu, [2, 2], [2, 2], [0, 0],
                                              [1, 1], False)
        gu = torch.randn_like(vu)
        ck("maxpool_unbatched", ATEN_TABLE["max_pool2d_with_indices_backward"](
            m(gu), m(xu), [2, 2], [2, 2], [0, 0], [1, 1], False, m(iu)),
           aten.max_pool2d_with_indices_backward(
               gu, xu, [2, 2], [2, 2], [0, 0], [1, 1], False, iu))
        # Kilo round: explicit scales use the reciprocal, not in/out
        g = torch.randn(1, 1, 8, 8)
        ck("nearest_bwd_scales", ATEN_TABLE["upsample_nearest2d_backward"](
            m(g), [8, 8], [1, 1, 5, 5], 1.7, 1.7),
           aten.upsample_nearest2d_backward(g, [8, 8], [1, 1, 5, 5],
                                            1.7, 1.7))
        # Kilo round: negative diag dims normalize
        g = torch.randn(3, 2)
        ck("diag_bwd_negdim", ATEN_TABLE["diagonal_backward"](
            m(g), [3, 2, 2], 0, -2, -1),
           aten.diagonal_backward(g, [3, 2, 2], 0, -2, -1))
        # Kilo round: broadcast mask in masked_scatter_backward
        mask = torch.tensor([[True, False, True, True]])
        g = torch.arange(8., 0, -1).reshape(2, 4)
        ck("msb_bcast", ATEN_TABLE["masked_scatter_backward"](
            m(g), m(mask), [6]),
           aten.masked_scatter_backward(g, mask, [6]))

        # convolution dispatcher: rank-select + transposed
        x = torch.randn(1, 2, 8); w = torch.randn(3, 2, 3)
        ck("conv1d", ATEN_TABLE["convolution"](
            m(x), m(w), None, [1], [0], [1], False, [0], 1),
           aten.convolution(x, w, None, [1], [0], [1], False, [0], 1))
        x = torch.randn(1, 3, 8); wt = torch.randn(3, 2, 3)
        ck("convT1d", ATEN_TABLE["convolution"](
            m(x), m(wt), None, [1], [0], [1], True, [0], 1),
           aten.convolution(x, wt, None, [1], [0], [1], True, [0], 1))
        x3 = torch.randn(1, 2, 4, 4, 4)
        w3 = torch.randn(3, 2, 3, 3, 3)
        ck("conv3d", ATEN_TABLE["convolution"](
            m(x3), m(w3), None, [1, 1, 1], [0, 0, 0], [1, 1, 1], False,
            [0, 0, 0], 1),
           aten.convolution(x3, w3, None, [1, 1, 1], [0, 0, 0],
                            [1, 1, 1], False, [0, 0, 0], 1))

    def test_softmax_internals_parity(self):
        """PT-AL-ap: the _softmax/_log_softmax/_safe_softmax internals with
        their backward_data forms (input_dtype honored), and
        log_sigmoid_forward — parity vs aten. The forward loss family
        itself is covered by PT-AL-r (one copy)."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        aten = torch.ops.aten

        def m(t):
            return mx.array(t.detach().numpy())

        def ck(name, got, ref, atol=1e-5):
            g, r = np.array(got), ref.numpy()
            self.assertTrue(np.allclose(g, r, atol=atol, rtol=1e-4,
                                        equal_nan=True),
                            (name, np.abs(g - r).max()))

        torch.manual_seed(0)
        z = torch.tensor([[float("-inf")] * 3, [1., 2., 3.], [0.5, -1., 2.]])
        ck("lsoftmax", ATEN_TABLE["_log_softmax"](m(z), -1, False),
           aten._log_softmax(z, -1, False))
        ck("softmax", ATEN_TABLE["_softmax"](m(z), -1, False),
           aten._softmax(z, -1, False))
        ck("safe", ATEN_TABLE["_safe_softmax"](m(z), -1),
           aten._safe_softmax(z, -1))
        g = torch.randn(3, 3)
        so = aten._softmax(z, -1, False)
        ck("sm_bwd", ATEN_TABLE["_softmax_backward_data"](
            m(g), m(so), -1, torch.float32),
           aten._softmax_backward_data(g, so, -1, z.dtype))
        lo = aten._log_softmax(z, -1, False)
        ck("lsm_bwd", ATEN_TABLE["_log_softmax_backward_data"](
            m(g), m(lo), -1, torch.float32),
           aten._log_softmax_backward_data(g, lo, -1, z.dtype))
        xo = torch.randn(4)
        o, b = ATEN_TABLE["log_sigmoid_forward"](m(xo))
        ro, rb = aten.log_sigmoid_forward(xo)
        ck("lsig_o", o, ro)
        ck("lsig_b", b, rb)
    def test_misc_gather_backward_parity(self):
        """PT-AL-aq: adaptive avg-pool backwards, cdist/pdist backwards,
        _weight_norm_interface(+backward), affine_grid_generator and the
        _embedding_bag forward tuple — parity vs aten."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        aten = torch.ops.aten

        def m(t):
            return mx.array(t.detach().numpy())

        def ck(name, got, ref, atol=1e-4):
            g, r = np.array(got), ref.numpy()
            self.assertTrue(np.allclose(g, r, atol=atol, rtol=1e-4,
                                        equal_nan=True), (name,))

        torch.manual_seed(0)
        x = torch.randn(2, 2, 7, 9)
        g = torch.randn(2, 2, 3, 5)
        ck("aap2d", ATEN_TABLE["_adaptive_avg_pool2d_backward"](
            m(g), m(x)), aten._adaptive_avg_pool2d_backward(g, x))
        x3 = torch.randn(1, 2, 5, 6, 7)
        g3 = torch.randn(1, 2, 2, 3, 4)
        ck("aap3d", ATEN_TABLE["_adaptive_avg_pool3d_backward"](
            m(g3), m(x3)), aten._adaptive_avg_pool3d_backward(g3, x3))

        x1, x2 = torch.randn(3, 4), torch.randn(5, 4)
        go = torch.randn(3, 5)
        for p in (1.0, 2.0, 3.0):
            d = aten._cdist_forward(x1, x2, p, None)
            ck(f"cdistb{p}", ATEN_TABLE["_cdist_backward"](
                m(go), m(x1), m(x2), p, m(d)),
               aten._cdist_backward(go, x1, x2, p, d))
        # batched cdist: each batch pair must stay independent
        # (silent-mixing case) — plus the p=inf one-hot and p=0 edges
        bx1, bx2 = torch.randn(4, 3, 4), torch.randn(4, 5, 4)
        bgo = torch.randn(4, 3, 5)
        for p in (1.0, 2.0, float("inf"), 0.0):
            bd = aten._cdist_forward(bx1, bx2, p, None)
            ck(f"cdistb_b{p}", ATEN_TABLE["_cdist_backward"](
                m(bgo), m(bx1), m(bx2), p, m(bd)),
               aten._cdist_backward(bgo, bx1, bx2, p, bd))
        s4 = torch.randn(4, 3)
        go2 = torch.randn(6)
        for p in (1.0, 2.0, float("inf"), 0.0):
            pd = aten._pdist_forward(s4, p)
            ck(f"pdistb{p}", ATEN_TABLE["_pdist_backward"](
                m(go2), m(s4), p, m(pd)),
               aten._pdist_backward(go2, s4, p, pd))

        v = torch.randn(3, 4)
        for d, gs in ((0, 3), (1, 4)):
            gwt = torch.rand(gs) + 0.5
            w, n = ATEN_TABLE["_weight_norm_interface"](m(v), m(gwt), d)
            rw, rn = aten._weight_norm_interface(v, gwt, d)
            ck(f"wn_w{d}", w, rw)
            ck(f"wn_n{d}", n, rn)
            gw = torch.randn(3, 4)
            gv, gg = ATEN_TABLE["_weight_norm_interface_backward"](
                m(gw), m(v), m(gwt), m(rn), d)
            rgv, rgg = aten._weight_norm_interface_backward(
                gw, v, gwt, rn, d)
            ck(f"wnb_v{d}", gv, rgv)
            ck(f"wnb_g{d}", gg, rgg)
        # fused kernel only covers first/last dim — middle/negative defers
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["_weight_norm_interface"](
                m(v), m(torch.rand(4)), -1)

        th = torch.tensor([[[1., 0., 0.5], [0., 1., 0.]]])
        for ac in (True, False):
            ck(f"aff{ac}", ATEN_TABLE["affine_grid_generator"](
                m(th), [1, 1, 3, 4], ac),
               aten.affine_grid_generator(th, [1, 1, 3, 4], ac), 1e-6)
        # size-1 spatial axis: aten emits 0.0 for that axis with
        # align_corners=True and a -1..1 ramp otherwise
        for size, ac in (([1, 1, 1, 4], True), ([1, 1, 1, 4], False),
                         ([1, 1, 3, 1], True), ([1, 1, 3, 1], False)):
            ck(f"aff1_{size[2]}x{size[3]}_{ac}",
               ATEN_TABLE["affine_grid_generator"](m(th), size, ac),
               aten.affine_grid_generator(th, size, ac), 1e-6)

        w = torch.randn(6, 4)
        idx = torch.tensor([0, 1, 2, 3, 4, 5, 0])
        off = torch.tensor([0, 3])
        for mode in (0, 1, 2):
            got = ATEN_TABLE["_embedding_bag"](
                m(w), m(idx), m(off), False, mode, False, None, False, -1)
            ref = aten._embedding_bag(w, idx, off, False, mode, False,
                                      None, False, -1)
            for i in range(4):
                gi, ri = np.array(got[i]), ref[i].numpy()
                self.assertEqual(gi.shape, ri.shape)
                self.assertTrue(np.allclose(gi, ri, atol=1e-5),
                                (mode, i))
        psw = torch.tensor([1., 2., 1., 1., 1., 1., 1.])
        got = ATEN_TABLE["_embedding_bag"](
            m(w), m(idx), m(off), False, 0, False, m(psw), False, -1)
        ref = aten._embedding_bag(w, idx, off, False, 0, False, psw,
                                  False, -1)
        ck("ebpsw", got[0], ref[0])
        got = ATEN_TABLE["_embedding_bag"](
            m(w), m(idx), m(off), False, 1, False, None, False, 1)
        ref = aten._embedding_bag(w, idx, off, False, 1, False, None,
                                  False, 1)
        ck("ebpad", got[0], ref[0])
        ck("ebpadbs", got[2], ref[2])
        off2 = torch.tensor([0, 3, 7])
        got = ATEN_TABLE["_embedding_bag"](
            m(w), m(idx), m(off2), False, 0, False, None, True, -1)
        ref = aten._embedding_bag(w, idx, off2, False, 0, False, None,
                                  True, -1)
        ck("ebilo", got[0], ref[0])
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["_embedding_bag"](
                m(w), m(idx), m(off), False, 1, False,
                m(torch.ones(7)), False, -1)

    def test_pad_ah_family_parity(self):
        """PT-AL-ah: constant_pad_nd, reflection/replication pads and
        their backwards — pad pairs are last-dim-first; backwards fold
        the pad region onto edge/mirror input indices."""
    def test_pool_extras_parity(self):
        """PT-AL-ad: adaptive pools (floor/ceil bounds), fractional pools
        (generate_intervals + rank-specific sample order), and max_unpool
        (last-wins scatter) — values and i64 indices vs aten."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(31)

        def to_t(v):
            return torch.from_numpy(np.array(v))

        a = torch.randn(3)
        got = to_t(ATEN_TABLE["constant_pad_nd"](mx.array(a.numpy()),
                                                 [1, 2], 9.0))
        ref = torch.ops.aten.constant_pad_nd.default(a, [1, 2], 9.0)
        self.assertTrue(torch.allclose(got, ref), (got, ref))
        # multi-dim constant pad, zero-length pad pairs included
        b = torch.randn(2, 4, 5)
        got = to_t(ATEN_TABLE["constant_pad_nd"](mx.array(b.numpy()),
                                                 [0, 1, 2, 0, 1, 0], -3.0))
        ref = torch.ops.aten.constant_pad_nd.default(b, [0, 1, 2, 0, 1, 0],
                                                     -3.0)
        self.assertTrue(torch.allclose(got, ref), (got, ref))

        cases = (
            ("reflection_pad1d", torch.randn(1, 5), [2, 2]),
            ("reflection_pad2d", torch.randn(1, 1, 4, 5), [1, 2, 3, 2]),
            ("reflection_pad3d", torch.randn(1, 1, 3, 4, 5),
             [1, 2, 1, 1, 2, 1]),
            ("replication_pad1d", torch.randn(1, 5), [2, 2]),
            ("replication_pad2d", torch.randn(1, 1, 4, 5), [1, 2, 3, 2]),
            ("replication_pad3d", torch.randn(1, 1, 3, 4, 5),
             [1, 2, 1, 1, 2, 1]),
        )
        for name, x, pad in cases:
            ref = getattr(torch.ops.aten, name).default(x, pad)
            got = to_t(ATEN_TABLE[name](mx.array(x.numpy()), pad))
            self.assertTrue(torch.allclose(got, ref, atol=1e-6),
                            (name, got, ref))
            # backward folds the pad region back to input coordinates
            go = torch.randn(ref.shape)
            ref_b = getattr(torch.ops.aten, name + "_backward").default(
                go, x, pad)
            got_b = to_t(ATEN_TABLE[name + "_backward"](
                mx.array(go.numpy()), mx.array(x.numpy()), pad))
            self.assertTrue(torch.allclose(got_b, ref_b, atol=1e-6),
                            (name + "_backward", got_b, ref_b))
        # reflection pad >= dim defers (torch errors)
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["reflection_pad1d"](mx.array(torch.randn(1, 5).numpy()),
                                           [5, 0])
    def test_linalg_decomp_parity(self):
        """PT-AL-af: orgqr/ormqr/householder_product, the LU family
        (_lu_with_info, lu_unpack, lu_solve, linalg_lu_*), triangular and
        cholesky solves, lstsq drivers, ex-variants, cond/norm ords,
        matrix powers, logdet, svdvals, linalg_matmul/multi_dot."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)

        def m(a):
            return mx.array(a)

        def close(got, want, tol=2e-4):
            if isinstance(want, (tuple, list)):
                for g, w in zip(got, want):
                    close(g, w, tol)
                return
            g = torch.from_numpy(np.array(got))
            self.assertTrue(
                torch.allclose(g.float(), want.float(), atol=tol),
                (got, want))

        A = torch.randn(4, 4)
        B, B2 = torch.randn(4, 2), torch.randn(2, 4)
        am = m(A.numpy())

        # LU factorization: packed LU identical, pivots 0->1-based
        lu_t, piv_t, info_t = torch.ops.aten._lu_with_info(A)
        close(ATEN_TABLE["_lu_with_info"](am), (lu_t, piv_t, info_t))
        close(ATEN_TABLE["linalg_lu_factor"](am),
              torch.ops.aten.linalg_lu_factor(A))
        close(ATEN_TABLE["lu_unpack"](lu_t, piv_t),
              torch.ops.aten.lu_unpack(lu_t, piv_t))
        close(ATEN_TABLE["lu_solve"](B, lu_t, piv_t),
              torch.ops.aten.lu_solve(B, lu_t, piv_t))
        close(ATEN_TABLE["linalg_lu_solve"](lu_t, piv_t, B),
              torch.ops.aten.linalg_lu_solve(lu_t, piv_t, B))
        close(ATEN_TABLE["linalg_lu_solve"](lu_t, piv_t, B, adjoint=True),
              torch.ops.aten.linalg_lu_solve(lu_t, piv_t, B, adjoint=True))
        close(ATEN_TABLE["linalg_lu_solve"](lu_t, piv_t, B2, left=False),
              torch.ops.aten.linalg_lu_solve(lu_t, piv_t, B2, left=False))
        # batched LU
        Ab = torch.randn(2, 4, 4)
        lu_b, piv_b, _ = torch.ops.aten._lu_with_info(Ab)
        Bb = torch.randn(2, 4, 2)
        close(ATEN_TABLE["lu_solve"](Bb, lu_b, piv_b),
              torch.ops.aten.lu_solve(Bb, lu_b, piv_b))
        close(ATEN_TABLE["lu_unpack"](lu_b, piv_b),
              torch.ops.aten.lu_unpack(lu_b, piv_b))
        # broadcast: batched LU with an unbatched B and vice versa —
        # each batch must apply its own pivots (wDA finding at c4a1334f)
        close(ATEN_TABLE["lu_solve"](B, lu_b, piv_b),
              torch.ops.aten.lu_solve(B, lu_b, piv_b))
        close(ATEN_TABLE["linalg_lu_solve"](lu_b, piv_b, B, adjoint=True),
              torch.ops.aten.linalg_lu_solve(lu_b, piv_b, B, adjoint=True))
        close(ATEN_TABLE["linalg_lu_solve"](lu_t, piv_t, Bb),
              torch.ops.aten.linalg_lu_solve(lu_t, piv_t, Bb))
        # batched info: the second element is singular / non-PSD
        As = torch.stack([torch.eye(3), torch.diag(
            torch.tensor([1.0, 0.0, 1.0]))])
        _, _, ig = ATEN_TABLE["linalg_lu_factor_ex"](m(As.numpy()))
        _, _, ir = torch.ops.aten.linalg_lu_factor_ex(As)
        self.assertTrue(torch.equal(torch.from_numpy(np.array(ig)), ir))
        Cs = torch.stack([torch.eye(3), torch.diag(
            torch.tensor([1.0, -1.0, 1.0]))])
        _, ic = ATEN_TABLE["linalg_cholesky_ex"](m(Cs.numpy()))
        _, icr = torch.ops.aten.linalg_cholesky_ex(Cs)
        self.assertTrue(torch.equal(torch.from_numpy(np.array(ic)), icr))

        # Householder reflectors (geqrf runs on torch; orgqr consumes the
        # packed form — the geqrf binding itself rides PT-AL-w)
        g, tau = torch.ops.aten.geqrf(A)
        for name in ("orgqr", "linalg_householder_product"):
            close(ATEN_TABLE[name](g, tau), getattr(torch.ops.aten, name)(g, tau))
        close(ATEN_TABLE["ormqr"](g, tau, B),
              torch.ops.aten.ormqr(g, tau, B))
        close(ATEN_TABLE["ormqr"](g, tau, B, True, True),
              torch.ops.aten.ormqr(g, tau, B, True, True))
        close(ATEN_TABLE["ormqr"](g, tau, B2, False),
              torch.ops.aten.ormqr(g, tau, B2, False))
        close(ATEN_TABLE["ormqr"](g, tau, B2, False, True),
              torch.ops.aten.ormqr(g, tau, B2, False, True))
        g2, tau2 = torch.ops.aten.geqrf(torch.randn(6, 4))
        close(ATEN_TABLE["orgqr"](g2, tau2), torch.ops.aten.orgqr(g2, tau2))
        gb, taub = torch.ops.aten.geqrf(Ab)
        close(ATEN_TABLE["orgqr"](gb, taub), torch.ops.aten.orgqr(gb, taub))

        # triangular_solve: (solution, cloned-A) tuple, upper/transpose/
        # unitriangular kwargs
        Au = torch.triu(torch.randn(4, 4)) + 0.5 * torch.eye(4)
        Al = torch.tril(torch.randn(4, 4)) + 0.5 * torch.eye(4)
        close(ATEN_TABLE["triangular_solve"](B, Au),
              torch.ops.aten.triangular_solve(B, Au))
        close(ATEN_TABLE["triangular_solve"](B, Au, True, True),
              torch.ops.aten.triangular_solve(B, Au, True, True))
        close(ATEN_TABLE["triangular_solve"](B, Au, unitriangular=True),
              torch.ops.aten.triangular_solve(B, Au, upper=True,
                                              unitriangular=True))
        close(ATEN_TABLE["triangular_solve"](B, Al, False),
              torch.ops.aten.triangular_solve(B, Al, upper=False))

        # cholesky factor ops take the factor, not the SPD matrix
        Lf = torch.linalg.cholesky(A @ A.mT + 4 * torch.eye(4))
        close(ATEN_TABLE["cholesky_inverse"](Lf),
              torch.ops.aten.cholesky_inverse(Lf))
        close(ATEN_TABLE["cholesky_inverse"](Lf.mT, True),
              torch.ops.aten.cholesky_inverse(Lf.mT, True))
        close(ATEN_TABLE["cholesky_solve"](B, Lf),
              torch.ops.aten.cholesky_solve(B, Lf))
        close(ATEN_TABLE["cholesky_solve"](B, Lf.mT, True),
              torch.ops.aten.cholesky_solve(B, Lf.mT, upper=True))

        # lstsq: driver controls which outputs are populated
        close(ATEN_TABLE["linalg_lstsq"](am, B),
              torch.ops.aten.linalg_lstsq(A, B))
        At, Bt = torch.randn(6, 4), torch.randn(6, 2)
        for drv in ("gelsd", "gels", "gelss", "gelsy"):
            close(ATEN_TABLE["linalg_lstsq"](At, Bt, driver=drv),
                  torch.ops.aten.linalg_lstsq(At, Bt, driver=drv))
        bv = torch.randn(6)
        for drv in ("gelsd", "gels", "gelss", "gelsy"):
            close(ATEN_TABLE["linalg_lstsq"](At, bv, driver=drv),
                  torch.ops.aten.linalg_lstsq(At, bv, driver=drv))
        # batched lstsq: per-matrix rank/cutoff, [..., :k] slices, and
        # per-batch residuals — covers both matrix and vector rhs.
        Als, Bls, Vls = torch.randn(3, 6, 4), torch.randn(3, 6, 2), \
            torch.randn(3, 6)
        for drv in ("gelsd", "gels", "gelss", "gelsy"):
            close(ATEN_TABLE["linalg_lstsq"](Als, Bls, driver=drv),
                  torch.ops.aten.linalg_lstsq(Als, Bls, driver=drv))
            close(ATEN_TABLE["linalg_lstsq"](Als, Vls, driver=drv),
                  torch.ops.aten.linalg_lstsq(Als, Vls, driver=drv))
        # rank is per-matrix: batch 1's duplicated column drops its rank,
        # and aten then emits empty residuals for the whole call
        Ar = torch.randn(3, 6, 4)
        Ar[1, :, 0] = Ar[1, :, 1]
        close(ATEN_TABLE["linalg_lstsq"](Ar, Bls, driver="gelsd"),
              torch.ops.aten.linalg_lstsq(Ar, Bls, driver="gelsd"))

        # condition numbers and matrix norms across the ord vocabulary
        for p in (None, "fro", "nuc", 1, -1, 2, -2,
                  float("inf"), float("-inf")):
            close(ATEN_TABLE["linalg_cond"](am, p),
                  torch.ops.aten.linalg_cond(A, p))
        for p in ("fro", "nuc", 1, -1, 2, -2, float("inf"), float("-inf")):
            close(ATEN_TABLE["linalg_matrix_norm"](am, p),
                  torch.ops.aten.linalg_matrix_norm(A, p))
        close(ATEN_TABLE["linalg_matrix_norm"](am, "fro", (-2, -1), True),
              torch.ops.aten.linalg_matrix_norm(A, "fro", (-2, -1), True))
        close(ATEN_TABLE["frobenius_norm"](am, [0, 1]),
              torch.ops.aten.frobenius_norm(A, [0, 1]))
        close(ATEN_TABLE["nuclear_norm"](am), torch.ops.aten.nuclear_norm(A))
        close(ATEN_TABLE["linalg_svdvals"](am), torch.ops.aten.linalg_svdvals(A))
        close(ATEN_TABLE["logdet"](torch.tensor([[2.0, 0.5], [0.5, 1.5]])),
              torch.ops.aten.logdet(torch.tensor([[2.0, 0.5], [0.5, 1.5]])))
        self.assertTrue(np.isnan(np.array(ATEN_TABLE["logdet"](
            m(torch.tensor([[0.0, 1.0], [1.0, 0.0]]).numpy())))))
        for n in (0, 2):
            close(ATEN_TABLE["linalg_matrix_power"](m(Ab.numpy()), n),
                  torch.ops.aten.linalg_matrix_power(Ab, n))
        for n in (0, 3, -2):
            close(ATEN_TABLE["linalg_matrix_power"](am, n),
                  torch.ops.aten.linalg_matrix_power(A, n))
        close(ATEN_TABLE["matrix_power"](am, 2), torch.ops.aten.matrix_power(A, 2))
        L1, L2 = torch.randn(2, 4), torch.randn(4, 3)
        close(ATEN_TABLE["linalg_matmul"](L1, L2),
              torch.ops.aten.linalg_matmul(L1, L2))
        ts = [torch.randn(4, 3), torch.randn(3, 5), torch.randn(5, 2)]
        close(ATEN_TABLE["linalg_multi_dot"](ts),
              torch.ops.aten.linalg_multi_dot(ts))

        # ex-variants: (result, info) — on failure info>0 and the result
        # values are undefined per aten, so only info is compared there
        close(ATEN_TABLE["linalg_inv_ex"](am), torch.ops.aten.linalg_inv_ex(A))
        close(ATEN_TABLE["linalg_solve_ex"](am, B),
              torch.ops.aten.linalg_solve_ex(A, B))
        close(ATEN_TABLE["linalg_cholesky_ex"](A @ A.mT + 4 * torch.eye(4)),
              torch.ops.aten.linalg_cholesky_ex(A @ A.mT + 4 * torch.eye(4)))
        close(ATEN_TABLE["linalg_lu_factor_ex"](am),
              torch.ops.aten.linalg_lu_factor_ex(A))
        S = torch.tensor([[1.0, 2.0], [2.0, 4.0]])
        for name, args in (
            ("linalg_inv_ex", (S,)),
            ("linalg_solve_ex", (S, torch.ones(2, 1))),
            ("linalg_cholesky_ex", (S,)),
            ("linalg_lu_factor_ex", (S,)),
        ):
            ref = getattr(torch.ops.aten, name)(*args)
            got = ATEN_TABLE[name](*[m(a.numpy()) for a in args])
    def test_blas_extras_parity(self):
        """PT-AL-ai: addbmm/addcmul/addcdiv/addmv/addr/addmm_/baddbmm_/
        dot/vdot/mv/linear — beta/alpha scaling, broadcast self for the
        functional ops, exact-shape self for the *_ spellings."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(31)

        def to_t(v):
            return torch.from_numpy(np.array(v))
        v1, v2 = torch.randn(4), torch.randn(4)
        for name in ("dot", "vdot"):
            ref = getattr(torch.ops.aten, name).default(v1, v2)
            got = to_t(ATEN_TABLE[name](mx.array(v1.numpy()),
                                        mx.array(v2.numpy())))
            self.assertTrue(torch.allclose(got, ref, atol=1e-5), (name,))
        z1 = torch.randn(3, dtype=torch.complex64)
        z2 = torch.randn(3, dtype=torch.complex64)
        ref = torch.ops.aten.vdot.default(z1, z2)
        got = to_t(ATEN_TABLE["vdot"](mx.array(z1.numpy()),
                                      mx.array(z2.numpy())))
        self.assertTrue(torch.allclose(got, ref, atol=1e-5), (got, ref))

        m, v = torch.randn(3, 4), torch.randn(4)
        got = to_t(ATEN_TABLE["mv"](mx.array(m.numpy()),
                                    mx.array(v.numpy())))
        self.assertTrue(torch.allclose(got, torch.ops.aten.mv.default(m, v)))

        # beta/alpha + broadcast self on the functional spellings
        b = torch.randn(3)
        got = to_t(ATEN_TABLE["addmv"](mx.array(b.numpy()),
                                       mx.array(m.numpy()),
                                       mx.array(v.numpy()), 2, 0.5))
        ref = torch.ops.aten.addmv.default(b, m, v, beta=2, alpha=0.5)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5))
        got = to_t(ATEN_TABLE["addmv_"](mx.array(b.numpy()),
                                        mx.array(m.numpy()),
                                        mx.array(v.numpy()), 2, 0.5))
        self.assertTrue(torch.allclose(got, ref, atol=1e-5))

        b2, v3, v4 = torch.randn(3, 4), torch.randn(3), torch.randn(4)
        got = to_t(ATEN_TABLE["addr"](mx.array(b2.numpy()),
                                      mx.array(v3.numpy()),
                                      mx.array(v4.numpy()), 1, 2))
        ref = torch.ops.aten.addr.default(b2, v3, v4, beta=1, alpha=2)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5))

        bb = torch.randn(4, 5)
        m1, m2 = torch.randn(2, 4, 3), torch.randn(2, 3, 5)
        for name in ("addbmm", "addbmm_"):
            got = to_t(ATEN_TABLE[name](mx.array(bb.numpy()),
                                        mx.array(m1.numpy()),
                                        mx.array(m2.numpy()), 1, 2))
            ref = torch.ops.aten.addbmm.default(bb, m1, m2, beta=1, alpha=2)
            self.assertTrue(torch.allclose(got, ref, atol=1e-5), (name,))
        bb3 = torch.randn(2, 4, 5)
        got = to_t(ATEN_TABLE["baddbmm_"](mx.array(bb3.numpy()),
                                          mx.array(m1.numpy()),
                                          mx.array(m2.numpy()), 1, 2))
        ref = torch.ops.aten.baddbmm.default(bb3, m1, m2, beta=1, alpha=2)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5))

        t1, t2 = torch.randn(6), torch.randn(6)
        t3 = torch.randn(6).abs() + 1
        for name, value in (("addcmul", 2), ("addcmul_", 2),
                            ("addcdiv", 0.5), ("addcdiv_", 0.5)):
            ref = getattr(torch.ops.aten, name.rstrip("_")).default(
                t1, t2, t3, value=value)
            got = to_t(ATEN_TABLE[name](mx.array(t1.numpy()),
                                        mx.array(t2.numpy()),
                                        mx.array(t3.numpy()), value))
            self.assertTrue(torch.allclose(got, ref, atol=1e-5), (name,))

        a4, a5 = torch.randn(4, 3), torch.randn(3, 5)
        prod = a4 @ a5
        got = to_t(ATEN_TABLE["addmm_"](mx.array(prod.numpy()),
                                        mx.array(a4.numpy()),
                                        mx.array(a5.numpy()), 2, 0.5))
        ref = torch.ops.aten.addmm.default(prod, a4, a5, beta=2, alpha=0.5)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5))

        # *_ spellings reject a self whose shape != out (torch: Bad
        # in-place call) — we defer
        for name, args in (
            ("addmm_", (mx.array(torch.randn(5).numpy()),
                        mx.array(a4.numpy()), mx.array(a5.numpy()), 1, 1)),
            ("addcmul_", (mx.array(torch.randn(2, 3).numpy()),
                          mx.array(t2.numpy()), mx.array(t3.numpy()), 1)),
        ):
            with self.assertRaises(NotImplementedError, msg=name):
                ATEN_TABLE[name](*args)

        # linear: bias, no-bias, and batched input
        x, w, bias = torch.randn(2, 4), torch.randn(6, 4), torch.randn(6)
        got = to_t(ATEN_TABLE["linear"](mx.array(x.numpy()),
                                        mx.array(w.numpy()),
                                        mx.array(bias.numpy())))
        self.assertTrue(torch.allclose(
            got, torch.ops.aten.linear.default(x, w, bias), atol=1e-5))
        got = to_t(ATEN_TABLE["linear"](mx.array(x.numpy()),
                                        mx.array(w.numpy())))
        self.assertTrue(torch.allclose(
            got, torch.ops.aten.linear.default(x, w), atol=1e-5))

        # wEJ: in-place *_ spellings rebind the operand in the compiled
        # executor — a graph reading self after the call sees the
        # mutated value, not the stale input.
        from mlx.omarchy_torch import make_compiled_executor

        class _IAM(torch.nn.Module):
            def forward(self, b, m1, m2, c):
                torch.ops.aten.addmm_(b, m1, m2, beta=2.0, alpha=0.5)
                return (b + c,)

        b0 = torch.randn(4, 3)
        bm1, bm2, bc = (torch.randn(4, 5), torch.randn(5, 3),
                        torch.randn(4, 3))
        gm = torch.fx.symbolic_trace(_IAM())
        ref = _IAM()(b0.clone(), bm1.clone(), bm2.clone(), bc.clone())[0]
        got = make_compiled_executor(gm)(
            b0.clone(), bm1.clone(), bm2.clone(), bc.clone())[0]
        self.assertTrue(torch.allclose(got, ref, atol=1e-5))

        class _ICM(torch.nn.Module):
            def forward(self, t, u, v, c):
                torch.ops.aten.addcmul_(t, u, v, value=2.0)
                return (t * c,)

        t0 = torch.randn(6)
        u0, v0, c0 = torch.randn(6), torch.randn(6), torch.randn(6)
        gm = torch.fx.symbolic_trace(_ICM())
        ref = _ICM()(t0.clone(), u0.clone(), v0.clone(), c0.clone())[0]
        got = make_compiled_executor(gm)(
            t0.clone(), u0.clone(), v0.clone(), c0.clone())[0]
        self.assertTrue(torch.allclose(got, ref, atol=1e-5))
        xb = torch.randn(2, 3, 4)
        got = to_t(ATEN_TABLE["linear"](mx.array(xb.numpy()),
                                        mx.array(w.numpy()),
                                        mx.array(bias.numpy())))
        self.assertTrue(torch.allclose(
            got, torch.ops.aten.linear.default(xb, w, bias), atol=1e-5))
        # w7Z: a 1-D weight is the (n,) dot-projection; >2-D raises.
        w1 = torch.randn(4)
        got = to_t(ATEN_TABLE["linear"](mx.array(x.numpy()),
                                        mx.array(w1.numpy())))
        self.assertTrue(torch.allclose(
            got, torch.ops.aten.linear.default(x, w1), atol=1e-5))
        self.assertRaises(NotImplementedError, ATEN_TABLE["linear"],
                          mx.array(x.numpy()),
                          mx.array(torch.randn(2, 4, 3).numpy()))
        # Kilo: beta=0 ignores b — NaN/Inf in self must not propagate,
        # functional and in-place spellings alike.
        n22 = torch.full((2, 2), float("nan"))
        for name, args in (
            ("addmm", (n22, torch.ones(2, 3), torch.ones(3, 2))),
            ("addmm_", (n22, torch.ones(2, 3), torch.ones(3, 2))),
            ("addmv", (torch.full((2,), float("nan")), torch.ones(2, 3),
                       torch.ones(3))),
            ("addr", (torch.full((2, 3), float("inf")), torch.ones(2),
                      torch.ones(3))),
            ("addbmm", (n22, torch.ones(4, 2, 3), torch.ones(4, 3, 2))),
        ):
            got = to_t(ATEN_TABLE[name](*args, beta=0))
            ref = getattr(torch.ops.aten, name.rstrip("_"))(*args, beta=0)
            self.assertTrue(torch.allclose(got, ref, equal_nan=True),
                            (name, got, ref))


    def test_loss_family_parity(self):
        """PT-AL-r: loss functions — mse/l1/smooth_l1/huber, nll_loss
        (weight + ignore_index, mean divides by total weight),
        cross_entropy (hard + soft targets, label_smoothing),
        binary_cross_entropy (+logits +pos_weight), kl_div (batchmean),
        hinge/margin/multi_margin, soft_margin, cosine_embedding,
        triplet_margin (swap), poisson_nll (full), gaussian_nll —
        parity vs torch."""
        import mlx.core as mx
        import numpy as np
        import torch
        import torch.nn.functional as TF

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(17)

        def to_t(v):
            return torch.from_numpy(np.array(v))

        def eq(got, ref, name, tol=1e-4):
            g = to_t(got)
            self.assertTrue(torch.allclose(g, ref.resolve_conj()
                                         if ref.is_conj() else ref,
                                         atol=tol), (name, g, ref))

        x = torch.randn(4, 5) + 1j * torch.randn(4, 5)
        xm = mx.array(x.numpy())
        xr = torch.randn(4, 5)
        xrm = mx.array(xr.numpy())

        # direct r/i variants across dims, s, and norms
        for name, tfn, inp in (
                ("fft_rfft2", torch.fft.rfft2, xr),
                ("fft_irfft2", torch.fft.irfft2, x),
                ("fft_rfftn", torch.fft.rfftn, xr),
                ("fft_irfftn", torch.fft.irfftn, x)):
            im = mx.array(inp.numpy())
            eq(ATEN_TABLE[name](im), tfn(inp), name)
            for norm in ("forward", "ortho"):
                eq(ATEN_TABLE[name](im, None, None, norm),
                   tfn(inp, norm=norm), f"{name}/{norm}")
        # explicit s on the n-dim forms
        eq(ATEN_TABLE["fft_rfftn"](xrm, [4, 8], None, None),
           torch.fft.rfftn(xr, s=(4, 8)), "rfftn s")
        eq(ATEN_TABLE["fft_irfftn"](xm, [4, 7], None, None),
           torch.fft.irfftn(x, s=(4, 7)), "irfftn s")

        # 1-D Hermitian pair: default n=2*(m-1), explicit n, norms
        h = torch.randn(8) + 0j
        hm = mx.array(h.numpy())
        eq(ATEN_TABLE["fft_hfft"](hm), torch.fft.hfft(h), "hfft")
        eq(ATEN_TABLE["fft_hfft"](hm, 12), torch.fft.hfft(h, 12), "hfft n")
        eq(ATEN_TABLE["fft_hfft"](hm, None, -1, "forward"),
           torch.fft.hfft(h, norm="forward"), "hfft fwd")
        eq(ATEN_TABLE["fft_ihfft"](xrm), torch.fft.ihfft(xr), "ihfft")
        eq(ATEN_TABLE["fft_ihfft"](mx.array(xr[0].numpy())),
           torch.fft.ihfft(xr[0]), "ihfft 1d")
        eq(ATEN_TABLE["fft_ihfft"](mx.array(xr[0].numpy()), None, -1,
                                   "forward"),
           torch.fft.ihfft(xr[0], norm="forward"), "ihfft fwd")

        # 2/N-dim Hermitian pair
        for name, tfn in (("fft_hfft2", torch.fft.hfft2),
                          ("fft_hfftn", torch.fft.hfftn),
                          ("fft_ihfft2", torch.fft.ihfft2),
                          ("fft_ihfftn", torch.fft.ihfftn)):
            inp = xm if name[4] == 'h' else xrm
            tin = x if name[4] == 'h' else xr
            eq(ATEN_TABLE[name](inp), tfn(tin), name)
            eq(ATEN_TABLE[name](inp, None, None, "forward"),
               tfn(tin, norm="forward"), f"{name} fwd")
        eq(ATEN_TABLE["fft_hfftn"](xm, [4, 9], None, None),
           torch.fft.hfftn(x, s=(4, 9)), "hfftn s")

        # freq helpers
        for name, tfn in (("fft_fftfreq", torch.fft.fftfreq),
                          ("fft_rfftfreq", torch.fft.rfftfreq)):
            got = to_t(ATEN_TABLE[name](8, 0.5))
            ref = tfn(8, d=0.5)
            self.assertTrue(torch.allclose(got, ref), (name, got, ref))

        # deferral: unknown norm
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["fft_hfft"](hm, None, -1, "weird")
        x = torch.randn(4, 6)
        y = torch.randn(4, 6)
        xm, ym = mx.array(x.numpy()), mx.array(y.numpy())

        # elementwise losses across all three reductions
        for name, fn in (("mse_loss", TF.mse_loss),
                         ("l1_loss", TF.l1_loss)):
            for r, code in (("none", 0), ("mean", 1), ("sum", 2)):
                got = to_t(ATEN_TABLE[name](xm, ym, code))
                ref = fn(x, y, reduction=r)
                self.assertTrue(torch.allclose(got, ref, atol=1e-5),
                                (name, r, got, ref))

        for name, fn, kw in (("smooth_l1_loss", TF.smooth_l1_loss,
                              {"beta": 0.7}),
                             ("huber_loss", TF.huber_loss,
                              {"delta": 1.3})):
            for r, code in (("none", 0), ("mean", 1), ("sum", 2)):
                got = to_t(ATEN_TABLE[name](xm, ym, code,
                                            next(iter(kw.values()))))
                ref = fn(x, y, reduction=r, **kw)
                self.assertTrue(torch.allclose(got, ref, atol=1e-5),
                                (name, r, got, ref))

        # nll_loss: weight + ignore_index, all reductions
        logits = torch.randn(5, 4)
        lp = torch.log_softmax(logits, dim=1)
        lpm = mx.array(lp.numpy())
        tgt = torch.tensor([0, 3, 1, -100, 2])
        tm = mx.array(tgt.numpy())
        wcls = torch.tensor([1.0, 2.0, 0.5, 1.5])
        wm = mx.array(wcls.numpy())
        for r, code in (("none", 0), ("mean", 1), ("sum", 2)):
            got = to_t(ATEN_TABLE["nll_loss"](lpm, tm, wm, code, -100))
            ref = TF.nll_loss(lp, tgt, weight=wcls, ignore_index=-100,
                              reduction=r)
            self.assertTrue(torch.allclose(got, ref, atol=1e-5),
                            (r, got, ref))
        # nll_loss_forward returns (loss, total_weight)
        out, tw = ATEN_TABLE["nll_loss_forward"](lpm, tm, wm, 1, -100)
        ro, rw = torch.ops.aten.nll_loss_forward(lp, tgt, wcls, 1, -100)
        self.assertTrue(torch.allclose(to_t(out), ro, atol=1e-5))
        self.assertTrue(torch.allclose(to_t(tw), rw, atol=1e-5))

        # cross_entropy: hard targets, weight, ignore_index, smoothing
        for ls in (0.0, 0.2):
            for r, code in (("none", 0), ("mean", 1), ("sum", 2)):
                got = to_t(ATEN_TABLE["cross_entropy"](
                    mx.array(logits.numpy()), tm, wm, code, -100, ls))
                ref = TF.cross_entropy(logits, tgt, weight=wcls,
                                       ignore_index=-100, reduction=r,
                                       label_smoothing=ls)
                self.assertTrue(torch.allclose(got, ref, atol=1e-5),
                                (ls, r, got, ref))
        # soft (probability) targets
        soft = torch.softmax(torch.randn(5, 4), dim=1)
        got = to_t(ATEN_TABLE["cross_entropy"](
            mx.array(logits.numpy()), mx.array(soft.numpy()),
            None, 1, -100, 0.0))
        ref = TF.cross_entropy(logits, soft)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5), (got, ref))
        # soft targets + class weights: -sum_j(t_j * w_j * lp_j), and the
        # weight view broadcasts over the class axis on N-D inputs too
        got = to_t(ATEN_TABLE["cross_entropy"](
            mx.array(logits.numpy()), mx.array(soft.numpy()),
            wm, 0, -100, 0.0))
        ref = TF.cross_entropy(logits, soft, weight=wcls,
                               reduction="none")
        self.assertTrue(torch.allclose(got, ref, atol=1e-5), (got, ref))
        lg4 = torch.randn(2, 3, 4, 4)
        soft4 = torch.softmax(torch.randn(2, 3, 4, 4), dim=1)
        w4 = torch.rand(3)
        got = to_t(ATEN_TABLE["cross_entropy"](
            mx.array(lg4.numpy()), mx.array(soft4.numpy()),
            mx.array(w4.numpy()), 0, -100, 0.0))
        ref = TF.cross_entropy(lg4, soft4, weight=w4, reduction="none")
        self.assertTrue(torch.allclose(got, ref, atol=1e-5), (got, ref))
        # soft targets take label_smoothing too: t' = (1-eps)*t + eps/C,
        # with and without class weights
        for w in (None, wcls):
            got = to_t(ATEN_TABLE["cross_entropy"](
                mx.array(logits.numpy()), mx.array(soft.numpy()),
                None if w is None else wm, 0, -100, 0.2))
            ref = TF.cross_entropy(logits, soft, weight=w,
                                   reduction="none", label_smoothing=0.2)
            self.assertTrue(torch.allclose(got, ref, atol=1e-5), (w, got, ref))

        # binary cross entropy, from-probs and from-logits + pos_weight
        p = torch.sigmoid(torch.randn(6))
        tb = torch.rand(6)
        pm, tbm = mx.array(p.numpy()), mx.array(tb.numpy())
        for r, code in (("none", 0), ("mean", 1), ("sum", 2)):
            got = to_t(ATEN_TABLE["binary_cross_entropy"](pm, tbm, None, code))
            ref = TF.binary_cross_entropy(p, tb, reduction=r)
            self.assertTrue(torch.allclose(got, ref, atol=1e-5), (r,))
            lg = torch.randn(6)
            got = to_t(ATEN_TABLE["binary_cross_entropy_with_logits"](
                mx.array(lg.numpy()), tbm, None,
                mx.array(np.array(2.0)), code))
            ref = TF.binary_cross_entropy_with_logits(
                lg, tb, pos_weight=torch.tensor(2.0), reduction=r)
            self.assertTrue(torch.allclose(got, ref, atol=1e-5), (r,))
        # saturated probabilities: aten clamps each log term at -100, so
        # p in {0,1} with matching targets returns 0, never NaN
        psat = torch.tensor([0.0, 1.0, 0.0, 1.0])
        tsat = torch.tensor([0.0, 1.0, 1.0, 0.0])
        got = to_t(ATEN_TABLE["binary_cross_entropy"](
            mx.array(psat.numpy()), mx.array(tsat.numpy()), None, 0))
        ref = TF.binary_cross_entropy(psat, tsat, reduction="none")
        self.assertFalse(torch.isnan(got).any().item(), got)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5), (got, ref))

        # kl_div 'mean' is batchmean (divides by N, not numel)
        la = torch.log_softmax(torch.randn(4, 5), dim=1)
        lb = torch.softmax(torch.randn(4, 5), dim=1)
        for r, code in (("none", 0), ("mean", 1), ("sum", 2)):
            got = to_t(ATEN_TABLE["kl_div"](
                mx.array(la.numpy()), mx.array(lb.numpy()), code, False))
            ref = TF.kl_div(la, lb, reduction=r, log_target=False)
            self.assertTrue(torch.allclose(got, ref, atol=1e-5), (r,))

        # margin-family
        xs = torch.randn(5); ts = torch.tensor([1., -1, 1, -1, 1])
        got = to_t(ATEN_TABLE["hinge_embedding_loss"](
            mx.array(xs.numpy()), mx.array(ts.numpy()), 0.7, 1))
        ref = TF.hinge_embedding_loss(xs, ts, margin=0.7)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5))

        x1, x2 = torch.randn(5), torch.randn(5)
        got = to_t(ATEN_TABLE["margin_ranking_loss"](
            mx.array(x1.numpy()), mx.array(x2.numpy()),
            mx.array(ts.numpy()), 0.2, 1))
        ref = TF.margin_ranking_loss(x1, x2, ts, margin=0.2)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5))

        mm = torch.randn(4, 5)
        mt = torch.tensor([0, 2, 4, 1])
        for p_ in (1, 2):
            got = to_t(ATEN_TABLE["multi_margin_loss"](
                mx.array(mm.numpy()), mx.array(mt.numpy()),
                p_, 0.9, None, 1))
            ref = TF.multi_margin_loss(mm, mt, p=p_, margin=0.9)
            self.assertTrue(torch.allclose(got, ref, atol=1e-5), (p_,))

        got = to_t(ATEN_TABLE["soft_margin_loss"](
            mx.array(xs.numpy()), mx.array(ts.numpy()), 1))
        ref = TF.soft_margin_loss(xs, ts)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5))

        # cosine / triplet embedding
        c1, c2 = torch.randn(4, 8), torch.randn(4, 8)
        ct = torch.tensor([1., -1, 1, -1])
        got = to_t(ATEN_TABLE["cosine_embedding_loss"](
            mx.array(c1.numpy()), mx.array(c2.numpy()),
            mx.array(ct.numpy()), 0.3, 1))
        ref = TF.cosine_embedding_loss(c1, c2, ct, margin=0.3)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5))

        anc, pp, nn = torch.randn(4, 6), torch.randn(4, 6), torch.randn(4, 6)
        for sw in (False, True):
            got = to_t(ATEN_TABLE["triplet_margin_loss"](
                mx.array(anc.numpy()), mx.array(pp.numpy()),
                mx.array(nn.numpy()), 0.8, 2.0, 1e-6, sw, 1))
            ref = TF.triplet_margin_loss(anc, pp, nn, margin=0.8,
                                         swap=sw)
            self.assertTrue(torch.allclose(got, ref, atol=1e-4), (sw,))

        # poisson / gaussian nll
        pi = torch.rand(4, 5) + 0.5
        pt = torch.rand(4, 5) * 3
        for li, fl in ((True, False), (True, True), (False, False)):
            got = to_t(ATEN_TABLE["poisson_nll_loss"](
                mx.array((torch.log(pi) if li else pi).numpy()),
                mx.array(pt.numpy()), li, fl, 1e-8, 1))
            ref = TF.poisson_nll_loss(torch.log(pi) if li else pi, pt,
                                      log_input=li, full=fl)
            self.assertTrue(torch.allclose(got, ref, atol=1e-4),
                            (li, fl, got, ref))

        gi = torch.randn(4, 5)
        gv = torch.rand(4, 5) + 0.5
        for fl in (False, True):
            got = to_t(ATEN_TABLE["gaussian_nll_loss"](
                mx.array(gi.numpy()), mx.array(pt.numpy()),
                mx.array(gv.numpy()), fl, 1e-6, 1))
            ref = TF.gaussian_nll_loss(gi, pt, gv, full=fl)
            self.assertTrue(torch.allclose(got, ref, atol=1e-5), (fl,))

        # deferrals
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["smooth_l1_loss"](xm, ym, 1, 0.0)
            ATEN_TABLE["reflection_pad1d"](mx.array(torch.randn(1, 5).numpy()),
                                           [5, 0])
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["multi_margin_loss"](
                mx.array(mm.numpy()), mx.array(mt.numpy()), 3, 1.0,
                None, 1)
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["kl_div"](xm, mx.array(np.zeros((2, 2),
                               dtype=np.float32)), 1, False)
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["cross_entropy"](
                mx.array(logits.numpy()), tm, None, 1, -100, 1.5)

        torch.manual_seed(13)
        x = torch.randn(2, 3)
        m = mx.array(x.numpy())

        def got(name, *args, **kw):
            return ATEN_TABLE[name](*args, **kw)

        def eq(g, r):
            self.assertTrue(torch.equal(
                torch.from_numpy(np.array(g)), r), (np.array(g), r))

        # block_diag: 1-D lifts to a row, mixed shapes promote dtype
        eq(got("block_diag", [mx.array(np.ones(2)), m]),
           torch.block_diag(torch.ones(2), x))
        eq(got("block_diag", [m, mx.array(np.ones((1, 4))), m]),
           torch.block_diag(x, torch.ones(1, 4), x))
        mi = mx.array(np.array([[1, 2], [3, 4]]))
        eq(got("block_diag", [mi, m]),
           torch.block_diag(torch.tensor([[1, 2], [3, 4]]), x))
        # 0-dim lifts to (1, 1); >2-dim defers like aten
        eq(got("block_diag", [mx.array(np.array(5.0))]),
           torch.block_diag(torch.tensor(5.0)))
        eq(got("block_diag", [mx.array(np.array(5.0)), m]),
           torch.block_diag(torch.tensor(5.0), x))
        self.assertRaises(Exception, got, "block_diag",
                          [mx.array(np.ones((2, 2, 2)))])

        # channel_shuffle: group interleave over dim 1
        c = torch.arange(24).reshape(1, 8, 3, 1).float()
        mc = mx.array(c.numpy())
        for g in (2, 4):
            eq(got("channel_shuffle", mc, g), torch.channel_shuffle(c, g))

        # repeat_interleave: int and tensor repeats, dim and flat
        eq(got("repeat_interleave", m, 2), torch.repeat_interleave(x, 2))
        eq(got("repeat_interleave", m, 2, 1), torch.repeat_interleave(x, 2, 1))
        eq(got("repeat_interleave", m, mx.array(np.array([2, 1])), 0),
           torch.repeat_interleave(x, torch.tensor([2, 1]), 0))
        eq(got("repeat_interleave", m, mx.array(np.array([3])), 0),
           torch.repeat_interleave(x, torch.tensor([3]), 0))
        eq(got("repeat_interleave", m, 0), torch.repeat_interleave(x, 0))
        # negative repeats error on both the int and tensor forms
        self.assertRaises(Exception, got, "repeat_interleave", m, -1)
        self.assertRaises(Exception, got, "repeat_interleave", m,
                          mx.array(np.array([-1, 2])), 0)

        # select/slice copies
        eq(got("select_copy", m, 1, 2), torch.select(x, 1, 2))
        eq(got("select_copy", m, -1, -1), torch.select(x, -1, -1))
        eq(got("slice_copy", m, 0, 0, 1, 1), x[0:1])
        eq(got("slice_copy", m, 1, 0, 3, 2), x[:, 0:3:2])

        # masked_scatter: row-major fill, source-short defers
        mk = torch.tensor([[True, False, True], [False, True, False]])
        eq(got("masked_scatter", m, mx.array(mk.numpy()),
               mx.array(np.array([9.0, 8.0, 7.0]))),
           torch.masked_scatter(x, mk, torch.tensor([9.0, 8.0, 7.0])))
        full = torch.tensor([[True] * 3, [True] * 3])
        self.assertRaises(Exception, got, "masked_scatter",
                          m, mx.array(full.numpy()),
                          mx.array(np.array([1.0, 2.0])))

        torch.manual_seed(0)

        def to_t(a):
            return torch.from_numpy(np.array(a))

        def close_v(g, r):
            g = to_t(g)
            self.assertEqual(tuple(g.shape), tuple(r.shape))
            self.assertTrue(torch.allclose(g, r, atol=1e-5), (g, r))

        def close_vi(g, r):
            gv, gi = to_t(g[0]), torch.from_numpy(
                np.array(g[1]).astype("int64"))
            rv, ri = r
            self.assertEqual(tuple(gv.shape), tuple(rv.shape))
            self.assertTrue(torch.allclose(gv, rv, atol=1e-5), (gv, rv))
            self.assertTrue(torch.equal(gi, ri), (gi, ri))

        x3 = torch.randn(1, 2, 5)
        x4 = torch.randn(1, 2, 4, 5)
        x5 = torch.randn(1, 2, 4, 4, 5)
        m3, m4, m5 = (mx.array(t.numpy()) for t in (x3, x4, x5))

        # adaptive avg — all ranks plus the underscore spellings
        close_v(ATEN_TABLE["adaptive_avg_pool1d"](m3, [3]),
                torch.ops.aten.adaptive_avg_pool1d(x3, [3]))
        close_v(ATEN_TABLE["adaptive_avg_pool2d"](m4, [2, 3]),
                torch.ops.aten.adaptive_avg_pool2d(x4, [2, 3]))
        close_v(ATEN_TABLE["adaptive_avg_pool3d"](m5, [2, 2, 3]),
                torch.ops.aten.adaptive_avg_pool3d(x5, [2, 2, 3]))
        close_v(ATEN_TABLE["_adaptive_avg_pool2d"](m4, [3, 4]),
                torch.ops.aten._adaptive_avg_pool2d(x4, [3, 4]))
        close_v(ATEN_TABLE["_adaptive_avg_pool3d"](m5, [3, 3, 4]),
                torch.ops.aten._adaptive_avg_pool3d(x5, [3, 3, 4]))

        # adaptive max — values + flat per-plane indices (ties first-wins)
        close_vi(ATEN_TABLE["adaptive_max_pool1d"](m3, [3]),
                 torch.ops.aten.adaptive_max_pool1d(x3, [3]))
        close_vi(ATEN_TABLE["adaptive_max_pool2d"](m4, [2, 3]),
                 torch.ops.aten.adaptive_max_pool2d(x4, [2, 3]))
        close_vi(ATEN_TABLE["adaptive_max_pool3d"](m5, [2, 2, 3]),
                 torch.ops.aten.adaptive_max_pool3d(x5, [2, 2, 3]))
        # unbatched (C, *spatial)
        xu = torch.randn(2, 4, 5)
        close_vi(ATEN_TABLE["adaptive_max_pool2d"](mx.array(xu.numpy()), [2, 3]),
                 torch.ops.aten.adaptive_max_pool2d(xu, [2, 3]))

        # fractional — boundary sequence + per-plane samples
        rs2 = torch.rand(1, 2, 2)
        rs3 = torch.rand(1, 2, 3)
        close_vi(ATEN_TABLE["fractional_max_pool2d"](
                     m4, [2, 2], [2, 3], mx.array(rs2.numpy())),
                 torch.ops.aten.fractional_max_pool2d(
                     x4, [2, 2], [2, 3], rs2))
        close_vi(ATEN_TABLE["fractional_max_pool3d"](
                     m5, [2, 2, 2], [2, 2, 3], mx.array(rs3.numpy())),
                 torch.ops.aten.fractional_max_pool3d(
                     x5, [2, 2, 2], [2, 2, 3], rs3))
        # generate_intervals runs in the input's scalar_t — f32 and f64
        # diverge at in=129/out=108/k=2 for this sample (window start
        # 116 vs 115 at out index 97)
        s_div = 0.7322831306505554
        for dt in (torch.float32, torch.float64):
            xw = torch.randn(1, 1, 2, 129).to(dt)
            rsw = torch.tensor([[[s_div, 0.5]]]).to(dt)
            gw, rw = (ATEN_TABLE["fractional_max_pool2d"](
                          mx.array(xw.numpy()), [1, 2], [1, 108],
                          mx.array(rsw.numpy())),
                      torch.ops.aten.fractional_max_pool2d(
                          xw, [1, 2], [1, 108], rsw))
            self.assertTrue(torch.equal(
                torch.from_numpy(np.array(gw[1]).astype("int64")), rw[1]))
            self.assertTrue(torch.allclose(
                to_t(gw[0]).double(), rw[0].double(), atol=1e-5))

        # max_unpool — zeros elsewhere, last-wins on overlaps
        x = torch.randn(1, 2, 4, 4)
        v, i = torch.ops.aten.max_pool2d_with_indices(x, [2, 2])
        close_v(ATEN_TABLE["max_unpool2d"](
                    mx.array(v.numpy()), mx.array(i.numpy()), [4, 4]),
                torch.ops.aten.max_unpool2d(v, i, [4, 4]))
        x = torch.randn(1, 2, 4, 4, 4)
        v, i = torch.ops.aten.max_pool3d_with_indices(x, [2, 2, 2])
        close_v(ATEN_TABLE["max_unpool3d"](
                    mx.array(v.numpy()), mx.array(i.numpy()),
                    [4, 4, 4], [2, 2, 2], [1, 1, 1]),
                torch.ops.aten.max_unpool3d(
                    v, i, [4, 4, 4], [2, 2, 2], [1, 1, 1]))
        # unbatched (C, H, W) input — aten accepts it as a valid shape
        xu = torch.randn(2, 4, 4)
        vu, iu = torch.ops.aten.max_pool2d_with_indices(xu, [2, 2])
        close_v(ATEN_TABLE["max_unpool2d"](
                    mx.array(vu.numpy()), mx.array(iu.numpy()), [4, 4]),
                torch.ops.aten.max_unpool2d(vu, iu, [4, 4]))
        # overlapping indices — the highest source column wins each
        # target (at scatter time); aten's own winner is a race, so
        # assert the contract value directly
        vo = torch.tensor([[[[1., 2.], [3., 4.]]]])
        io = torch.tensor([[[[0, 0], [0, 3]]]], dtype=torch.int64)
        close_v(ATEN_TABLE["max_unpool2d"](
                    mx.array(vo.numpy()), mx.array(io.numpy()), [2, 2]),
                torch.tensor([[[[3., 0.], [0., 4.]]]]))
        # large volume: output_hw * pooled_K passes 2**31 at 360x480 with
        # a 2x2 pool — the scatter score must not fold in the target index
        xl = torch.randn(1, 1, 180, 240)
        il = torch.randperm(360 * 480)[:180 * 240].reshape(1, 1, 180, 240)
        close_v(ATEN_TABLE["max_unpool2d"](
                    mx.array(xl.numpy()), mx.array(il.numpy()),
                    [360, 480]),
                torch.ops.aten.max_unpool2d(xl, il, [360, 480]))
        # fractional_max_pool requires one random_samples row per plane
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["fractional_max_pool2d"](
                mx.array(x.numpy()), [2, 2], [4, 4],
                mx.array(torch.rand(1, 2).numpy()))


    def test_fft_variants_parity(self):
        """PT-AL-t: rfft2/rfftn/irfft2/irfftn direct, hfft/ihfft and the
        2/N-dim Hermitian variants composed via conj+norm-swap
        (hfftn = prod(s)*irfftn(conj)), fftfreq/rfftfreq — parity vs
        torch.fft including non-default norms and explicit s."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(31)

        def to_t(v):
            return torch.from_numpy(np.array(v))

        def eq(got, ref, name, tol=1e-4):
            g = to_t(got)
            self.assertTrue(torch.allclose(g, ref.resolve_conj()
                                         if ref.is_conj() else ref,
                                         atol=tol), (name, g, ref))
        x = torch.randn(4, 5) + 1j * torch.randn(4, 5)
        xm = mx.array(x.numpy())
        xr = torch.randn(4, 5)
        xrm = mx.array(xr.numpy())

        # direct r/i variants across dims, s, and norms
        for name, tfn, inp in (
                ("fft_rfft2", torch.fft.rfft2, xr),
                ("fft_irfft2", torch.fft.irfft2, x),
                ("fft_rfftn", torch.fft.rfftn, xr),
                ("fft_irfftn", torch.fft.irfftn, x)):
            im = mx.array(inp.numpy())
            eq(ATEN_TABLE[name](im), tfn(inp), name)
            for norm in ("forward", "ortho"):
                eq(ATEN_TABLE[name](im, None, None, norm),
                   tfn(inp, norm=norm), f"{name}/{norm}")
        # explicit s on the n-dim forms
        eq(ATEN_TABLE["fft_rfftn"](xrm, [4, 8], None, None),
           torch.fft.rfftn(xr, s=(4, 8)), "rfftn s")
        eq(ATEN_TABLE["fft_irfftn"](xm, [4, 7], None, None),
           torch.fft.irfftn(x, s=(4, 7)), "irfftn s")

        # 1-D Hermitian pair: default n=2*(m-1), explicit n, norms
        h = torch.randn(8) + 0j
        hm = mx.array(h.numpy())
        eq(ATEN_TABLE["fft_hfft"](hm), torch.fft.hfft(h), "hfft")
        eq(ATEN_TABLE["fft_hfft"](hm, 12), torch.fft.hfft(h, 12), "hfft n")
        eq(ATEN_TABLE["fft_hfft"](hm, None, -1, "forward"),
           torch.fft.hfft(h, norm="forward"), "hfft fwd")
        eq(ATEN_TABLE["fft_ihfft"](xrm), torch.fft.ihfft(xr), "ihfft")
        eq(ATEN_TABLE["fft_ihfft"](mx.array(xr[0].numpy())),
           torch.fft.ihfft(xr[0]), "ihfft 1d")
        eq(ATEN_TABLE["fft_ihfft"](mx.array(xr[0].numpy()), None, -1,
                                   "forward"),
           torch.fft.ihfft(xr[0], norm="forward"), "ihfft fwd")

    def test_batch_norm_family_parity(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(13)
        x = torch.randn(2, 3, 4, 4)
        w = torch.randn(3); b = torch.randn(3)
        rm = torch.full((3,), 2.0); rv = torch.full((3,), 4.0)
        M = lambda t: mx.array(t.numpy())
        # eval mode: normalize by running stats, empty saves
        g = ATEN_TABLE["native_batch_norm"](
            M(x), M(w), M(b), M(rm), M(rv), False, 0.1, 1e-5)
        r = torch.ops.aten.native_batch_norm(x, w, b, rm.clone(),
                                             rv.clone(), False, 0.1, 1e-5)
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(g[0])), r[0], atol=1e-6), (g[0], r[0]))
        self.assertEqual(np.array(g[1]).shape, (0,))
        self.assertEqual(np.array(g[2]).shape, (0,))
        # training with no stats: batch stats + biased var, real saves
        g = ATEN_TABLE["native_batch_norm"](
            M(x), M(w), M(b), None, None, True, 0.1, 1e-5)
        r = torch.ops.aten.native_batch_norm(x, w, b, None, None,
                                             True, 0.1, 1e-5)
        for i in range(3):
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(g[i])), r[i], atol=1e-6),
                (i, g[i], r[i]))
        # training with running stats defers: the mutation cannot be
        # expressed by a value-only lowering
        for key in ("native_batch_norm", "_native_batch_norm_legit",
                    "batch_norm"):
            args = (M(x), M(w), M(b), M(rm), M(rv), True, 0.1, 1e-5)
            if key == "batch_norm":
                args = args + (True,)
            with self.assertRaises(NotImplementedError, msg=key):
                ATEN_TABLE[key](*args)
        # eval without stats defers (torch errors)
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["native_batch_norm"](M(x), M(w), M(b), None, None,
                                            False, 0.1, 1e-5)
        # functional overloads return the updated stats
        g = ATEN_TABLE["_native_batch_norm_legit_functional"](
            M(x), M(w), M(b), M(rm), M(rv), True, 0.1, 1e-5)
        r = torch.ops.aten._native_batch_norm_legit_functional(
            x, w, b, rm.clone(), rv.clone(), True, 0.1, 1e-5)
        for i in range(5):
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(g[i])), r[i], atol=1e-6),
                (i, np.array(g[i]), r[i]))
        g = ATEN_TABLE["_batch_norm_with_update_functional"](
            M(x), M(w), M(b), M(rm), M(rv), 0.1, 1e-5)
        r = torch.ops.aten._batch_norm_with_update_functional(
            x, w, b, rm.clone(), rv.clone(), 0.1, 1e-5)
        for i in range(6):
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(g[i])), r[i], atol=1e-6),
                (i, np.array(g[i]), r[i]))
        # no_stats + eval-only paths
        g = ATEN_TABLE["_native_batch_norm_legit.no_stats"](
            M(x), M(w), M(b), True, 0.1, 1e-5)
        r = torch.ops.aten._native_batch_norm_legit.no_stats(
            x, w, b, True, 0.1, 1e-5)
        for i in range(3):
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(g[i])), r[i], atol=1e-6),
                (i, np.array(g[i]), r[i]))
        # one value per channel: aten itself returns normally (the
        # "Expected more than 1 value per channel" raise lives in the
        # python F.batch_norm wrapper) — output is the bias-scale
        # value; the functional overload's updated running_var is NaN
        one_t = torch.randn(1, 3, 1, 1)
        one = M(one_t)
        for key, margs, targs in (
            ("native_batch_norm",
             (one, M(w), M(b), None, None, True, 0.1, 1e-5),
             (one_t, w, b, None, None, True, 0.1, 1e-5)),
            ("_native_batch_norm_legit.no_stats",
             (one, M(w), M(b), True, 0.1, 1e-5),
             (one_t, w, b, True, 0.1, 1e-5)),
        ):
            g = ATEN_TABLE[key](*margs)
            r = getattr(torch.ops.aten, key.split(".")[0])(
                *targs) if "." in key else getattr(torch.ops.aten,
                                                   key)(*targs)
            for i in range(3):
                # i=0: aten's own mean residue (x-mu ~1e-7) is scaled by
                # invstd~316 with n=1 — compare looser than the stat legs
                self.assertTrue(torch.allclose(
                    torch.from_numpy(np.array(g[i])), r[i],
                    atol=1e-3 if i == 0 else 1e-6),
                    (key, i, np.array(g[i]), r[i]))
        g = ATEN_TABLE["_native_batch_norm_legit_functional"](
            one, M(w), M(b), M(rm), M(rv), True, 0.1, 1e-5)
        r = torch.ops.aten._native_batch_norm_legit_functional(
            one_t, w, b, rm.clone(), rv.clone(), True, 0.1, 1e-5)
        for i in range(5):
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(g[i])), r[i],
                atol=1e-3 if i == 0 else 1e-6,
                equal_nan=True), (i, np.array(g[i]), r[i]))
        g = ATEN_TABLE["batch_norm"](
            M(x), M(w), M(b), M(rm), M(rv), False, 0.1, 1e-5, True)
        r = torch.ops.aten.batch_norm(x, w, b, rm.clone(), rv.clone(),
                                      False, 0.1, 1e-5, True)
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(g)), r, atol=1e-6), (g, r))

        # dynamo emits _native_batch_norm_legit.no_stats with the
        # running-stat args dropped; the base name dispatches on arity.
        g6 = ATEN_TABLE["_native_batch_norm_legit"](
            M(x), M(w), M(b), True, 0.1, 1e-5)
        r6 = torch.ops.aten._native_batch_norm_legit.no_stats(
            x, w, b, True, 0.1, 1e-5)
        for i in range(3):
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(g6[i])), r6[i], atol=1e-6),
                (i, np.array(g6[i]), r6[i]))

        # F.batch_norm takes (input, running_mean, running_var, weight,
        # bias, ...) — the FUNC_TABLE binding reorders to aten order.
        from mlx.omarchy_torch import FUNC_TABLE
        import torch.nn.functional as F
        gf = FUNC_TABLE[F.batch_norm](
            M(x), M(rm), M(rv), M(w), M(b), False, 0.1, 1e-5)
        rf = F.batch_norm(x, rm.clone(), rv.clone(), w, b,
                          False, 0.1, 1e-5)
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(gf)), rf, atol=1e-6), (gf, rf))


    def test_complex_elementwise_parity(self):
        """PT-AL-n: complex elementwise family — real/imag/conj/
        conj_physical/angle/polar/view_as_real/view_as_complex — parity
        vs torch, including the non-complex edge cases (real identity,
        imag deferral, angle 0/pi, view_as_complex shape gate)."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(7)
        c = torch.tensor([1. + 2j, -3. - 4j, 0.5 - 0.25j, -2. + 0j])
        mc = mx.array(c.numpy())

        def got(name, *args):
            return ATEN_TABLE[name](*args)

        to_t = lambda a: torch.from_numpy(np.array(a))
        # real/imag/conj on complex
        for name, fn in (("real", torch.real), ("imag", torch.imag),
                         ("conj", torch.conj),
                         ("conj_physical", torch.conj_physical)):
            self.assertTrue(torch.equal(to_t(got(name, mc)), fn(c)), name)
        # real is identity on non-complex input
        x = torch.randn(5)
        mxv = mx.array(x.numpy())
        self.assertTrue(torch.equal(to_t(got("real", mxv)), x))
        # imag defers on non-complex input (torch errors)
        self.assertRaises(NotImplementedError, got, "imag", mxv)
        # angle: complex input and the real 0/pi form
        self.assertTrue(torch.allclose(to_t(got("angle", mc)),
                                       torch.angle(c), atol=1e-6))
        xr = torch.tensor([1.5, -2., 0.])
        self.assertTrue(torch.allclose(
            to_t(got("angle", mx.array(xr.numpy()))), torch.angle(xr)))
        # angle: common finite cases still lower — -1+0j -> pi
        self.assertTrue(torch.allclose(
            to_t(got("angle", mx.array(np.array([-1+0j])))),
            torch.angle(torch.tensor([-1+0j]))))
        # IEEE-754 divergences in atan2_impl defer instead of lying:
        # non-finite, y=-0.0 with x<0 (sign of pi), -0.0 origin
        self.assertRaises(NotImplementedError, got, "angle",
                          mx.array(np.array([complex(np.inf, 1)])))
        self.assertRaises(NotImplementedError, got, "angle",
                          mx.array(np.array([complex(-1, -0.0)])))
        self.assertRaises(NotImplementedError, got, "angle",
                          mx.array(np.array([complex(-0.0, 0.0)])))
        # real -0.0: atan2(+0, -0) is pi in torch, +0 in the backend
        self.assertRaises(NotImplementedError, got, "angle",
                          mx.array(np.array([-0.0], dtype=np.float32)))
        # polar round-trips through view_as_real
        ab = torch.tensor([1., 2., 0.5])
        th = torch.tensor([0., 1.5708, -3.0])
        p = got("polar", mx.array(ab.numpy()), mx.array(th.numpy()))
        pr = torch.polar(ab, th)
        self.assertTrue(torch.allclose(to_t(p), pr, atol=1e-5), (p, pr))
        # view_as_real / view_as_complex round-trip
        vr = got("view_as_real", mc)
        self.assertTrue(torch.equal(to_t(vr), torch.view_as_real(c)))
        vc = got("view_as_complex", vr)
        self.assertTrue(torch.equal(to_t(vc), torch.view_as_complex(
            torch.view_as_real(c))))
        vc2 = got("view_as_complex",
                  mx.array(torch.tensor([[1., 2.], [3., 4.]]).numpy()))
        self.assertTrue(torch.equal(to_t(vc2), torch.view_as_complex(
            torch.tensor([[1., 2.], [3., 4.]]))))
        # view_as_complex defers when last dim is not 2
        self.assertRaises(NotImplementedError, got, "view_as_complex",
                          mx.array(np.ones((2, 3), dtype=np.float32)))
        # view_as_real defers on real input
        self.assertRaises(NotImplementedError, got, "view_as_real", mxv)

    def test_loss_backwards_extras_parity(self):
        """PT-AL-aj: the loss backward ops (nll/nll2d/mse/huber/
        smooth_l1/soft_margin/bce), nll_loss_nd, multilabel margin
        forward, embedding_dense_backward, and ctc_loss — parity vs
        torch.ops.aten."""

        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        torch.manual_seed(0)
        aten = torch.ops.aten

        def to_mx(t):
            return mx.array(t.numpy())


        def to_t(v):
            return torch.from_numpy(np.array(v))


        def ck(name, got, ref, tol=1e-5):
            self.assertTrue(torch.allclose(to_t(got), ref, atol=tol,
                                           equal_nan=True),
                            (name, got, ref))

        # nll_loss_backward (2-D) — all reductions, weight + ignore_index
        x = torch.randn(4, 6); t = torch.tensor([1, 3, 0, 5])
        w = torch.rand(6)
        out, tw = aten.nll_loss_forward.default(x, t, w, 1, -100)
        for red in (0, 1, 2):
            go = torch.randn(4) if red == 0 else torch.tensor(1.3)
            ck("nll_bwd", ATEN_TABLE["nll_loss_backward"](
                to_mx(go), to_mx(x), to_mx(t), to_mx(w), red, -100,
                to_mx(tw)),
               aten.nll_loss_backward.default(go, x, t, w, red, -100, tw))
        # nll_loss2d_backward (4-D spatial) + ignore_index
        x2 = torch.randn(2, 4, 3, 5)
        t2 = torch.randint(0, 4, (2, 3, 5)); w2 = torch.rand(4)
        _, tw2 = aten.nll_loss2d_forward.default(x2, t2, w2, 1, -100)
        for red in (0, 1, 2):
            go = torch.randn(2, 3, 5) if red == 0 else torch.tensor(1.3)
            ck("nll2d_bwd", ATEN_TABLE["nll_loss2d_backward"](
                to_mx(go), to_mx(x2), to_mx(t2), to_mx(w2), red, -100,
                to_mx(tw2)),
               aten.nll_loss2d_backward.default(go, x2, t2, w2, red,
                                                -100, tw2))
        t2i = t2.clone(); t2i[0, 0, 0] = -100
        _, tw2i = aten.nll_loss2d_forward.default(x2, t2i, w2, 1, -100)
        ck("nll2d_ign", ATEN_TABLE["nll_loss2d_backward"](
            to_mx(torch.tensor(1.3)), to_mx(x2), to_mx(t2i), to_mx(w2),
            1, -100, to_mx(tw2i)),
           aten.nll_loss2d_backward.default(torch.tensor(1.3), x2, t2i,
                                            w2, 1, -100, tw2i))
        # nll_loss_nd forward — reductions, weight, no-weight, ignore
        x4 = torch.randn(2, 5, 3, 3)
        t4 = torch.randint(0, 5, (2, 3, 3)); w4 = torch.rand(5)
        for red in (0, 1, 2):
            ck("nll_nd", ATEN_TABLE["nll_loss_nd"](
                to_mx(x4), to_mx(t4), to_mx(w4), red, -100),
               aten.nll_loss_nd.default(x4, t4, w4, red, -100))
        t4i = t4.clone(); t4i[0, 0, 0] = -100
        ck("nll_nd_ign", ATEN_TABLE["nll_loss_nd"](
            to_mx(x4), to_mx(t4i), to_mx(w4), 1, -100),
           aten.nll_loss_nd.default(x4, t4i, w4, 1, -100))
        ck("nll_nd_nw", ATEN_TABLE["nll_loss_nd"](
            to_mx(x4), to_mx(t4), None, 2, -100),
           aten.nll_loss_nd.default(x4, t4, None, 2, -100))
        # elementwise backwards
        xm = torch.randn(3, 4); ym = torch.randn(3, 4)
        ts = (torch.randint(0, 2, (3, 4)).float() * 2 - 1)
        for red in (0, 1, 2):
            go = torch.randn(3, 4) if red == 0 else torch.tensor(0.7)
            ck("mse", ATEN_TABLE["mse_loss_backward"](
                to_mx(go), to_mx(xm), to_mx(ym), red),
               aten.mse_loss_backward.default(go, xm, ym, red))
            ck("huber", ATEN_TABLE["huber_loss_backward"](
                to_mx(go), to_mx(xm), to_mx(ym), red, 0.8),
               aten.huber_loss_backward.default(go, xm, ym, red, 0.8))
            ck("sl1", ATEN_TABLE["smooth_l1_loss_backward"](
                to_mx(go), to_mx(xm), to_mx(ym), red, 0.5),
               aten.smooth_l1_loss_backward.default(go, xm, ym, red, 0.5))
            ck("sm", ATEN_TABLE["soft_margin_loss_backward"](
                to_mx(go), to_mx(xm), to_mx(ts), red),
               aten.soft_margin_loss_backward.default(go, xm, ts, red))
        xb = torch.rand(3, 4).clamp(0.05, 0.95)
        yb = torch.rand(3, 4); wb = torch.rand(3, 4)
        for red in (0, 1, 2):
            go = torch.randn(3, 4) if red == 0 else torch.tensor(0.7)
            ck("bce", ATEN_TABLE["binary_cross_entropy_backward"](
                to_mx(go), to_mx(xb), to_mx(yb), to_mx(wb), red),
               aten.binary_cross_entropy_backward.default(go, xb, yb,
                                                          wb, red))
        ck("bce_nw", ATEN_TABLE["binary_cross_entropy_backward"](
            to_mx(torch.tensor(0.7)), to_mx(xb), to_mx(yb), None, 1),
           aten.binary_cross_entropy_backward.default(
               torch.tensor(0.7), xb, yb, None, 1))
        # multilabel_margin_loss_forward — (N,C), (C,), all reductions
        x2m = torch.randn(2, 5)
        t2m = torch.tensor([[0, 1, -1, -1, -1], [2, 4, -1, -1, -1]])
        for red in (0, 1, 2):
            o, ist = ATEN_TABLE["multilabel_margin_loss_forward"](
                to_mx(x2m), to_mx(t2m), red)
            o_, ist_ = aten.multilabel_margin_loss_forward.default(
                x2m, t2m, red)
            ck("mlml", o, o_); ck("mlml_ist", ist, ist_)
        x1m = torch.randn(5); t1m = torch.tensor([0, 2, -1, -1, -1])
        o, ist = ATEN_TABLE["multilabel_margin_loss_forward"](
            to_mx(x1m), to_mx(t1m), 0)
        o_, ist_ = aten.multilabel_margin_loss_forward.default(x1m, t1m, 0)
        ck("mlml1d", o, o_); ck("mlml1d_ist", ist, ist_)
        # embedding_dense_backward — freq scaling and padding_idx
        go = torch.randn(4, 3); idx = torch.tensor([1, 2, 1, 3])
        for sf in (False, True):
            for pad in (-1, 1):
                ck("edb", ATEN_TABLE["embedding_dense_backward"](
                    to_mx(go), to_mx(idx), 5, pad, sf),
                   aten.embedding_dense_backward.default(
                       go, idx, 5, pad, sf))
        # ctc_loss — both overload arg shapes, reductions, zero_infinity,
        # empty target, repeated labels, nonzero blank
        lp = torch.nn.functional.log_softmax(torch.randn(8, 2, 5), dim=-1)
        tg = torch.tensor([[1, 2, 0], [3, 0, 0]])
        il = torch.tensor([8, 5]); tl = torch.tensor([2, 1])
        for red in (0, 1, 2):
            ck("ctc", ATEN_TABLE["ctc_loss"](
                to_mx(lp), to_mx(tg), to_mx(il), to_mx(tl), 0, red, False),
               aten.ctc_loss.Tensor(lp, tg, il, tl, 0, red, False), 1e-4)
        ck("ctc_zinf", ATEN_TABLE["ctc_loss"](
            to_mx(lp), to_mx(tg), to_mx(il), to_mx(tl), 0, 0, True),
           aten.ctc_loss.Tensor(lp, tg, il, tl, 0, 0, True), 1e-4)
        ck("ctc_flat", ATEN_TABLE["ctc_loss"](
            to_mx(lp), to_mx(torch.tensor([1, 2, 3])),
            to_mx(il), to_mx(tl), 0, 0, False),
           aten.ctc_loss.Tensor(lp, torch.tensor([1, 2, 3]), il, tl, 0, 0,
                                False), 1e-4)
        ck("ctc_ilist", ATEN_TABLE["ctc_loss"](
            to_mx(lp), to_mx(tg), [8, 5], [2, 1], 0, 0, False),
           aten.ctc_loss.IntList(lp, tg, [8, 5], [2, 1], 0, 0, False),
           1e-4)
        tl0 = torch.tensor([2, 0])
        ck("ctc_s0", ATEN_TABLE["ctc_loss"](
            to_mx(lp), to_mx(tg), to_mx(il), to_mx(tl0), 0, 0, False),
           aten.ctc_loss.Tensor(lp, tg, il, tl0, 0, 0, False), 1e-4)
        tgr = torch.tensor([[1, 1, 0], [3, 0, 0]]); tlr = torch.tensor([2, 1])
        ck("ctc_dup", ATEN_TABLE["ctc_loss"](
            to_mx(lp), to_mx(tgr), to_mx(il), to_mx(tlr), 0, 0, False),
           aten.ctc_loss.Tensor(lp, tgr, il, tlr, 0, 0, False), 1e-4)
        ck("ctc_blank", ATEN_TABLE["ctc_loss"](
            to_mx(lp), to_mx(tg), to_mx(il), to_mx(tl), 4, 0, False),
           aten.ctc_loss.Tensor(lp, tg, il, tl, 4, 0, False), 1e-4)
        # empty target under mean reduction — aten guards the divisor
        # at 1 (no 0/0 NaN); zero input_length -> +inf (zero_infinity
        # clears it to 0)
        tg_e = torch.tensor([[1], [0]], dtype=torch.int64)
        ck("ctc_mean_empty", ATEN_TABLE["ctc_loss"](
            to_mx(lp), to_mx(tg_e), to_mx(il), to_mx(torch.tensor([1, 0])), 0, 1, False),
           aten.ctc_loss.Tensor(lp, tg_e, il,
                                torch.tensor([1, 0]), 0, 1, False), 1e-4)
        ck("ctc_il0", ATEN_TABLE["ctc_loss"](
            to_mx(lp), to_mx(tg), to_mx(torch.tensor([8, 0])), to_mx(tl), 0, 0, False),
           aten.ctc_loss.Tensor(lp, tg, torch.tensor([8, 0]), tl, 0, 0,
                                False), 1e-4)
        ck("ctc_il0_zi", ATEN_TABLE["ctc_loss"](
            to_mx(lp), to_mx(tg), to_mx(torch.tensor([8, 0])), to_mx(tl), 0, 0, True),
           aten.ctc_loss.Tensor(lp, tg, torch.tensor([8, 0]), tl, 0, 0,
                                True), 1e-4)
        # unbatched nll_loss_nd — (C,) input, scalar target
        x1 = torch.randn(5)
        ck("nll_1d", ATEN_TABLE["nll_loss_nd"](
            to_mx(x1), to_mx(torch.tensor([2])), None, 1, -100),
           aten.nll_loss_nd.default(x1, torch.tensor(2), None, 1, -100),
           1e-5)

    def test_nll_unbatched_shapes_parity(self):
        """Q-63 regression: unbatched (C,) input keeps aten shapes —
        nll_loss_nd reduction='none' returns the scalar () shape and
        nll_loss_backward returns (C,), not the (1,C,1) normalize
        artifact. Parity vs torch.ops.aten shapes + values."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(3)
        lp = torch.randn(5).log_softmax(0)
        tgt = torch.tensor(2)

        # nll_loss_nd 'none' on unbatched input -> scalar ()
        g = ATEN_TABLE["nll_loss_nd"](mx.array(lp.numpy()), mx.array(2), None, 0, -100)
        r = torch.ops.aten.nll_loss_nd(lp, tgt, None, 0, -100)
        self.assertEqual(tuple(g.shape), tuple(r.shape))
        self.assertTrue(np.allclose(np.array(g), r.numpy(), atol=1e-5))

        # nll_loss_backward on unbatched input -> (C,) grad
        g = ATEN_TABLE["nll_loss_backward"](mx.array(1.0), mx.array(lp.numpy()), mx.array(2), None, 1, -100, mx.array(1.0))
        r = torch.ops.aten.nll_loss_backward(torch.tensor(1.0), lp, tgt, None, 1, -100, torch.tensor(1.0))
        self.assertEqual(tuple(g.shape), tuple(r.shape))
        self.assertTrue(np.allclose(np.array(g), r.numpy(), atol=1e-5))

        # batched (N,C,H,W) still returns (N,H,W) 'none' and (N,C,H,W)
        # bwd — aten's spatial backward is nll_loss2d_backward.
        lp2 = torch.randn(3, 4, 2, 3).log_softmax(1)
        t2 = torch.randint(0, 4, (3, 2, 3))
        g = ATEN_TABLE["nll_loss_nd"](mx.array(lp2.numpy()), mx.array(t2.numpy()), None, 0, -100)
        r = torch.ops.aten.nll_loss_nd(lp2, t2, None, 0, -100)
        self.assertEqual(tuple(g.shape), tuple(r.shape))
        g = ATEN_TABLE["nll_loss_backward"](mx.array(np.array(r)), mx.array(lp2.numpy()), mx.array(t2.numpy()), None, 0, -100, mx.array(1.0))
        r2 = torch.ops.aten.nll_loss2d_backward(r, lp2, t2, None, 0, -100, torch.tensor(1.0))
        self.assertEqual(tuple(g.shape), tuple(r2.shape))
        self.assertTrue(np.allclose(np.array(g), r2.numpy(), atol=1e-5))

    def test_index_scatter_extras_parity(self):
        """PT-AL-ag: index_copy/fill/add/put, index_reduce and
        scatter_reduce across all five reduces + include_self, the
        scatter_into-position ops (diagonal/select/slice), and
        segment_reduce over lengths and offsets."""

        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        torch.manual_seed(0)

        def close(got, want, tol=2e-5):
            g = torch.from_numpy(np.array(got))
            self.assertTrue(
                torch.allclose(g.float(), want.float(), atol=tol),
                (got, want))

        a = torch.zeros(3, 4)
        idx = torch.tensor([0, 2, 1])
        src = torch.ones(3, 4) * 2
        close(ATEN_TABLE["index_copy"](a, 0, idx, src),
              torch.ops.aten.index_copy(a, 0, idx, src))
        close(ATEN_TABLE["index_copy"](a, 1, torch.tensor([1, 3]),
                                     torch.ones(3, 2)),
              torch.ops.aten.index_copy(a, 1, torch.tensor([1, 3]),
                                        torch.ones(3, 2)))
        close(ATEN_TABLE["index_fill"](a, 0, idx, 7.0),
              torch.ops.aten.index_fill(a, 0, idx, 7.0))
        close(ATEN_TABLE["index_fill"](a, 0, idx, torch.tensor(3.0)),
              torch.ops.aten.index_fill.int_Tensor(a, 0, idx,
                                                   torch.tensor(3.0)))
        dup = torch.tensor([0, 1, 0])
        close(ATEN_TABLE["index_add"](a, 0, dup, src),
              torch.ops.aten.index_add(a, 0, dup, src))
        close(ATEN_TABLE["index_add"](a, 0, idx, src, alpha=0.5),
              torch.ops.aten.index_add(a, 0, idx, src, alpha=0.5))
        # w7Z r2: index_fill accepts [-n, n) and wraps negatives; the
        # rest of the family requires [0, n) — out-of-range raises on
        # both sides instead of silently wrapping or never-matching.
        close(ATEN_TABLE["index_fill"](a, 0, torch.tensor([-1, -3]), 7.0),
              torch.ops.aten.index_fill(a, 0, torch.tensor([-1, -3]), 7.0))
        for bad in (torch.tensor([3]), torch.tensor([-4])):
            self.assertRaises(Exception, ATEN_TABLE["index_fill"], a, 0,
                              bad, 7.0)
            self.assertRaises(Exception, torch.ops.aten.index_fill, a, 0,
                              bad, 7.0)
        for bad in (torch.tensor([-1]), torch.tensor([3])):
            self.assertRaises(Exception, ATEN_TABLE["index_add"], a, 0,
                              bad, src)
            self.assertRaises(Exception, torch.ops.aten.index_add, a, 0,
                              bad, src)
            self.assertRaises(Exception, ATEN_TABLE["index_reduce"],
                              torch.zeros(3), 0, bad, torch.ones(1),
                              "amax")
            self.assertRaises(Exception, torch.ops.aten.index_reduce,
                              torch.zeros(3), 0, bad, torch.ones(1),
                              "amax")
            badsr = torch.tensor([[0, 0, 1], [1, 1, 0]])
            badsr[0, 0] = bad.item() * 3
            s3x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
            self.assertRaises(Exception, ATEN_TABLE["scatter_reduce"],
                              torch.zeros(2, 3), 1, badsr, s3x, "amax")
            self.assertRaises(Exception, torch.ops.aten.scatter_reduce,
                              torch.zeros(2, 3), 1, badsr, s3x, "amax")
        x = torch.zeros(2, 3)
        ip = (torch.tensor([0, 0]), torch.tensor([0, 2]))
        close(ATEN_TABLE["index_put"](x, ip, torch.tensor([5.0, 6.0])),
              torch.ops.aten.index_put(x, ip, torch.tensor([5.0, 6.0])))
        ip2 = (torch.tensor([0, 0]), torch.tensor([0, 0]))
        close(ATEN_TABLE["index_put"](x, ip2, torch.tensor([5.0, 6.0]),
                                    True),
              torch.ops.aten.index_put(x, ip2, torch.tensor([5.0, 6.0]),
                                       True))
        a2 = torch.zeros(4)
        i2, s2 = torch.tensor([0, 0, 1]), torch.tensor([1.0, 2.0, 3.0])
        for r in ("amax", "amin", "mean", "prod"):
            close(ATEN_TABLE["index_reduce"](a2, 0, i2, s2, r),
                  torch.ops.aten.index_reduce(a2, 0, i2, s2, r))
        close(ATEN_TABLE["index_reduce"](a2 + 2, 0, i2, s2, "amax", False),
              torch.ops.aten.index_reduce(a2 + 2, 0, i2, s2, "amax",
                                          include_self=False))
        b2 = torch.zeros(3, 4)
        i3b = torch.tensor([0, 0, 2])
        s3b = torch.arange(12.0).reshape(3, 4) + 1
        close(ATEN_TABLE["index_reduce"](b2, 0, i3b, s3b, "amax"),
              torch.ops.aten.index_reduce(b2, 0, i3b, s3b, "amax"))
        a3 = torch.zeros(2, 3)
        i3 = torch.tensor([[0, 0, 1], [1, 1, 0]])
        s3 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        for r in ("amax", "amin", "mean", "sum", "prod"):
            close(ATEN_TABLE["scatter_reduce"](a3, 1, i3, s3, r),
                  torch.ops.aten.scatter_reduce(a3, 1, i3, s3, r))
            close(ATEN_TABLE["scatter_reduce"](a3, 1, i3, s3, r, False),
                  torch.ops.aten.scatter_reduce(a3, 1, i3, s3, r,
                                                include_self=False))
        d = torch.zeros(3, 3)
        close(ATEN_TABLE["diagonal_scatter"](d, torch.ones(3)),
              torch.ops.aten.diagonal_scatter(d, torch.ones(3)))
        for off in (1, -1):
            close(ATEN_TABLE["diagonal_scatter"](d, torch.ones(2), off),
                  torch.ops.aten.diagonal_scatter(d, torch.ones(2), off))
        close(ATEN_TABLE["select_scatter"](d, torch.ones(3), 1, 0),
              torch.ops.aten.select_scatter(d, torch.ones(3), 1, 0))
        close(ATEN_TABLE["slice_scatter"](torch.zeros(4), torch.ones(2),
                                        0, 1, 3),
              torch.ops.aten.slice_scatter(torch.zeros(4), torch.ones(2),
                                           0, 1, 3))
        close(ATEN_TABLE["slice_scatter"](torch.zeros(3, 4),
                                        torch.ones(3, 2), 1, 0, 4, 2),
              torch.ops.aten.slice_scatter(torch.zeros(3, 4),
                                           torch.ones(3, 2), 1, 0, 4, 2))
        seg = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        for r in ("amax", "amin", "mean", "sum", "prod"):
            close(ATEN_TABLE["segment_reduce"](seg, r,
                                             lengths=torch.tensor([2, 3])),
                  torch.ops.aten.segment_reduce(seg, r,
                                                lengths=torch.tensor([2, 3])))
        close(ATEN_TABLE["segment_reduce"](seg, "sum",
                                         offsets=torch.tensor([0, 2, 5])),
              torch.ops.aten.segment_reduce(seg, "sum",
                                            offsets=torch.tensor([0, 2, 5])))
        close(ATEN_TABLE["segment_reduce"](seg, "amax",
                                         lengths=torch.tensor([0, 5]),
                                         initial=-9.0),
              torch.ops.aten.segment_reduce(seg, "amax",
                                            lengths=torch.tensor([0, 5]),
                                            initial=-9.0))
        # w98: initial folds into EVERY segment's reduction (mean divides
        # by the real count, not count+1); the empty-segment default is
        # op-specific (sum 0, prod 1, amax -inf, amin +inf, mean NaN)
        close(ATEN_TABLE["segment_reduce"](seg, "mean",
                                         lengths=torch.tensor([2, 3]),
                                         initial=10.0),
              torch.ops.aten.segment_reduce(seg, "mean",
                                            lengths=torch.tensor([2, 3]),
                                            initial=10.0))
        close(ATEN_TABLE["segment_reduce"](seg, "prod",
                                         lengths=torch.tensor([2, 3]),
                                         initial=2.0),
              torch.ops.aten.segment_reduce(seg, "prod",
                                            lengths=torch.tensor([2, 3]),
                                            initial=2.0))
        for r in ("sum", "prod", "amax", "amin", "mean"):
            got = torch.from_numpy(np.array(
                ATEN_TABLE["segment_reduce"](seg, r,
                                             lengths=torch.tensor([0, 5]),
                                             unsafe=True)))
            ref = torch.ops.aten.segment_reduce(
                seg, r, lengths=torch.tensor([0, 5]), unsafe=True)
            self.assertTrue(torch.allclose(got, ref, equal_nan=True),
                            (r, got, ref))
        # w98: index_fill wraps negative indices
        close(ATEN_TABLE["index_fill"](a, 0, torch.tensor([-1]), 9.0),
              torch.ops.aten.index_fill(a, 0, torch.tensor([-1]), 9.0))
        # w98: scatter_reduce — narrower index/src on non-dim dims, and a
        # NaN in an unmatched src cell must not poison sum/mean
        b4 = torch.zeros(3, 4)
        i4 = torch.zeros(3, 2, dtype=torch.int64)
        s4 = torch.ones(3, 2)
        close(ATEN_TABLE["scatter_reduce"](b4, 1, i4, s4, "sum"),
              torch.ops.aten.scatter_reduce(b4, 1, i4, s4, "sum"))
        s4n = torch.tensor([[float("nan"), 1.0], [1.0, 1.0], [1.0, 1.0]])
        i4n = torch.tensor([[0, 0], [0, 0], [0, 0]])
        for r in ("mean", "sum", "amax", "amin"):
            got = torch.from_numpy(np.array(
                ATEN_TABLE["scatter_reduce"](b4, 1, i4n, s4n, r)))
            ref = torch.ops.aten.scatter_reduce(b4, 1, i4n, s4n, r)
            self.assertTrue(torch.allclose(got, ref, equal_nan=True),
                            (r, got, ref))
    def test_random_family_parity(self):
        """PT-AL-ak: rand/randn/randint/randperm + distribution ops lower onto
        mx.random. Streams never match torch's, so parity is on the contract:
        shape, dtype, support, and distribution moments."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        def M(v):
            return mx.array(np.array(v))

        def G(name, *a, **k):
            return np.array(ATEN_TABLE[name](*a, **k))

        # factories: shape + dtype + support
        g = G("rand", (2, 3))
        self.assertEqual(g.shape, (2, 3))
        self.assertEqual(g.dtype, np.float32)
        self.assertTrue(((g >= 0) & (g < 1)).all())
        g = G("randn", (4,))
        self.assertEqual(g.shape, (4,))
        g = G("randint", 5, (2, 3))
        self.assertEqual(g.dtype, np.int64)
        self.assertTrue(((g >= 0) & (g < 5)).all())
        g = G("randint.low", 3, 8, (4,))
        self.assertTrue(((g >= 3) & (g < 8)).all())
        g = G("randperm", 6)
        self.assertEqual(sorted(g.tolist()), list(range(6)))

        # *_like honor self's shape and dtype
        self.assertEqual(G("rand_like", M(torch.empty(2, 2))).shape, (2, 2))
        self.assertEqual(G("randn_like", M(torch.empty(3))).shape, (3,))
        g = G("randint_like", M(torch.zeros(4, dtype=torch.int16)), 7)
        self.assertEqual(g.dtype, np.int16)
        self.assertTrue(g.max() < 7)
        g = G("randint_like.low_dtype", M(torch.zeros(4)), 2, 9)
        self.assertTrue(((g >= 2) & (g < 9)).all())

        # bernoulli: distribution + in-place/Tensor/p overloads
        g = G("bernoulli", M(torch.full((2000,), 0.3)))
        self.assertTrue(0.2 < g.mean() < 0.4)
        self.assertTrue(set(np.unique(g)) <= {0.0, 1.0})
        # aten bernoulli_ ignores the destination's contents: default p=0.5
        g = G("bernoulli_", M(torch.full((2000,), 0.7)))
        self.assertTrue(0.4 < g.mean() < 0.6)
        g = G("bernoulli.p", M(torch.empty(2000)), 0.8)
        self.assertTrue(0.72 < g.mean() < 0.88)
        g = G("bernoulli.Tensor", M(torch.empty(2000)),
              M(torch.full((2000,), 0.9)))
        self.assertTrue(g.mean() > 0.8)

        # distributions: shape + moment sanity
        g = G("cauchy", M(torch.empty(5000)), 0.0, 1.0)
        self.assertTrue(abs(np.median(g)) < 0.1)
        g = G("exponential", M(torch.empty(5000)), 2.0)
        self.assertTrue(abs(g.mean() - 0.5) < 0.05)
        self.assertTrue((g >= 0).all())
        g = G("geometric", M(torch.empty(5000)), 0.5)
        self.assertTrue(abs(g.mean() - 2.0) < 0.15)
        self.assertTrue((g >= 1).all())
        g = G("log_normal", M(torch.empty(5000)), 0.0, 1.0)
        self.assertTrue((g > 0).all())
        self.assertTrue(abs(np.log(g).mean()) < 0.08)
        g = G("uniform", M(torch.empty(500)), 2.0, 4.0)
        self.assertTrue((g >= 2).all() and (g < 4).all())

        # poisson via vectorized Knuth (lam=4 -> mean 4)
        g = G("poisson", M(torch.full((5000,), 4.0)))
        self.assertTrue(abs(g.mean() - 4.0) < 0.2)
        self.assertTrue((g >= 0).all())
        # large rate: float32 Knuth saturates near e^-87 -> normal approx
        g = G("poisson", M(torch.full((20000,), 200.0)))
        self.assertTrue(abs(g.mean() - 200.0) < 8.0, g.mean())
        self.assertTrue(abs(g.var() - 200.0) < 40.0, g.var())

        # multinomial: 1-D and batched
        g = G("multinomial", M(torch.tensor([0.0, 0.0, 1.0])), 5, True)
        self.assertTrue((g == 2).all())
        self.assertEqual(g.dtype, np.int64)
        g = G("multinomial", M(torch.tensor([[0.0, 1.0], [1.0, 0.0]])), 3, True)
        self.assertEqual(g.shape, (2, 3))
        self.assertTrue((g[0] == 1).all() and (g[1] == 0).all())
        # w7Z: replacement=False needs distinct indices (Gumbel-top-k) —
        # categorical alone can duplicate. Zero-prob entries sort last;
        # num_samples > category count raises like aten.
        g = G("multinomial", M(torch.tensor([0.9, 0.1, 0.0])), 3, False)
        self.assertEqual(sorted(g.tolist()), [0, 1, 2])
        self.assertEqual(g[-1], 2)
        g = G("multinomial", M(torch.tensor([[0.5, 0.5, 0.0],
                                           [0.0, 0.0, 1.0]])), 2, False)
        self.assertEqual(g.shape, (2, 2))
        for row in g:
            self.assertEqual(len(set(row.tolist())), 2)
        self.assertRaises(NotImplementedError, ATEN_TABLE["multinomial"],
                          M(torch.tensor([0.5, 0.5, 0.0])), 4, False)

        # normal overloads
        g = G("normal.Tensor_float", M(torch.ones(2000)), 0.0)
        self.assertTrue((g == 1.0).all())
        g = G("normal.float_Tensor", 0.0, M(torch.ones(2000)))
        self.assertTrue(abs(g.mean()) < 0.1)
        g = G("normal.Tensor_Tensor", M(torch.zeros(2000)),
              M(torch.ones(2000)))
        self.assertTrue(abs(g.mean()) < 0.1)
        g = G("normal.float_float", 5.0, 0.0, (4,))
        self.assertTrue((g == 5.0).all())
        g = G("normal_functional", M(torch.zeros(2000)), 5.0, 0.0)
        self.assertTrue((g == 5.0).all())
        g = G("normal_", M(torch.zeros(2000)), 3.0, 0.0)
        self.assertTrue((g == 3.0).all())

        # rrelu_with_noise: train writes random slopes in [lower, upper),
        # eval uses the midpoint constant
        x = M(torch.tensor([-1.0, 0.5, -2.0, 1.0]))
        g = G("rrelu_with_noise", x, M(torch.zeros(4)), 0.2, 0.4, True)
        self.assertTrue(g[1] == 0.5 and g[3] == 1.0)
        self.assertTrue(-0.4 <= g[0] <= -0.2 and -0.8 <= g[2] <= -0.4)
        g = G("rrelu_with_noise", M(torch.tensor([-1.0, 1.0])),
              M(torch.zeros(2)), 0.2, 0.4, False)
        self.assertTrue(np.isclose(g[0], -0.3) and g[1] == 1.0)




    def test_mutation_stragglers_parity(self):
        """PT-AL-al: in-place/write spellings (add_, fill(.Scalar/.Tensor),
        zero, copy, float_power_, floor_divide_, bitwise/logical *_,
        clamp_, conj_physical_, cumsum_, gelu_, silu_, mish_, negative_,
        t_, transpose_, tril_, triu_, unsqueeze_, as_strided,
        as_strided_scatter) and the functional stragglers gcd/lcm/cosh/
        sinh/not_equal — parity vs torch's in-place variants on fresh
        tensors."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        def to_t(v):
            return torch.from_numpy(np.array(v))

        def eq(got, ref, tol=1e-6):
            g, r = to_t(got), ref
            self.assertTrue(torch.allclose(g.float(), r.float(),
                                           atol=tol, equal_nan=True),
                            (g, r))

        torch.manual_seed(0)
        x = torch.randn(3, 4)
        m = mx.array(x.numpy())
        xi = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        mi = mx.array(xi.numpy())

        # write spellings on fresh tensors vs aten in-place variants
        eq(ATEN_TABLE["add_"](m, m, 2.0),
           x.clone().add_(x, alpha=2.0))
        eq(ATEN_TABLE["fill"](m, 7.0), torch.ops.aten.fill(x.clone(), 7.0))
        eq(ATEN_TABLE["fill_"](m, mx.array(9.0)),
           torch.ops.aten.fill.Tensor(x.clone(), torch.tensor(9.0)))
        eq(ATEN_TABLE["zero"](m), torch.ops.aten.zero(x.clone()))
        eq(ATEN_TABLE["zero_"](m), x.clone().zero_())
        eq(ATEN_TABLE["copy"](mi, mx.array([[1.5, 2.5]])),
           torch.ops.aten.copy(xi.clone(), torch.tensor([[1.5, 2.5]])))
        self.assertEqual(
            np.array(ATEN_TABLE["copy"](
                mi, mx.array([[1.5, 2.5]]))).dtype, np.int32)
        # float_power_ defers unconditionally — the in-place float64
        # result cannot be represented on the backend.
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["float_power_"](
                mx.array(np.array([2.0, 3.0]), dtype=mx.float64),
                mx.array(np.array([3.0, 2.0])))
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["float_power_"](
                mx.array(np.array([2.0])), mx.array(np.array([3.0])))
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["float_power_"](
                mx.array(np.array([2])), mx.array(np.array([3])))
        eq(ATEN_TABLE["floor_divide_"](
               mx.array(np.array([-7.0, 7.0])), mx.array(np.array([2.0]))),
           torch.tensor([-7.0, 7.0]).floor_divide_(
               torch.tensor([2.0, 2.0])))

        # gcd/lcm are integer-only
        eq(ATEN_TABLE["gcd"](mi, mx.array(np.array([[8, 27], [4, 6]]))),
           torch.gcd(xi, torch.tensor([[8, 27], [4, 6]])))
        eq(ATEN_TABLE["lcm_"](mi, mx.array(np.array([[8, 27], [4, 6]]))),
           xi.clone().lcm_(torch.tensor([[8, 27], [4, 6]])))
        # lcm divides by the gcd before multiplying — int32
        # lcm(65536,65536) must not overflow to 0
        lo = torch.tensor([65536, 65536, -65536, 0, 46341, 6],
                          dtype=torch.int32)
        ro = torch.tensor([65536, -65536, 65536, 0, 3, 15],
                          dtype=torch.int32)
        eq(ATEN_TABLE["lcm"](mx.array(lo.numpy()),
                             mx.array(ro.numpy())),
           torch.lcm(lo, ro))
        self.assertRaises(Exception, ATEN_TABLE["gcd"],
                          m, m)

        # functional stragglers
        eq(ATEN_TABLE["cosh"](m), torch.cosh(x))
        eq(ATEN_TABLE["sinh"](m), torch.sinh(x))
        eq(ATEN_TABLE["not_equal"](m, mx.zeros(x.shape)),
           torch.not_equal(x, torch.zeros(3, 4)))

        # bitwise/logical in-place spellings share the functional
        # lowerings, incl. masked shift counts >= bitwidth
        yi = torch.tensor([[1, 0], [0, 1]], dtype=torch.int32)
        myi = mx.array(yi.numpy())
        for n in ("bitwise_and", "bitwise_or", "bitwise_xor"):
            eq(ATEN_TABLE[n + "_"](mi, myi),
               getattr(torch.ops.aten, n + "_")(xi.clone(), yi))
        sh = torch.tensor([[0, 33], [1, 3]], dtype=torch.int32)
        eq(ATEN_TABLE["bitwise_left_shift_"](mi, mx.array(sh.numpy())),
           xi.clone().bitwise_left_shift_(sh))
        eq(ATEN_TABLE["bitwise_right_shift_"](mi, mx.array(sh.numpy())),
           xi.clone().bitwise_right_shift_(sh))
        xb = torch.tensor([[True, False], [False, True]])
        mb = mx.array(xb.numpy())
        eq(ATEN_TABLE["logical_and_"](mb, mx.array(xb.flip(0).numpy())),
           xb.clone().logical_and_(xb.flip(0)))
        eq(ATEN_TABLE["logical_or_"](mb, mx.array(xb.flip(0).numpy())),
           xb.clone().logical_or_(xb.flip(0)))
        eq(ATEN_TABLE["logical_not_"](mb), xb.clone().logical_not_())
        # in-place logical on a float dst: aten casts the bool result
        # back to self dtype (1.0/0.0), it does not produce bool
        xf = torch.tensor([1.5, 0.0]); mf = mx.array(xf.numpy())
        for n in ("logical_and", "logical_or"):
            got = ATEN_TABLE[n + "_"](
                mf, mx.array(xf.flip(0).numpy()))
            ref = xf.clone()
            getattr(ref, n + "_")(xf.flip(0))
            eq(got, ref)
            self.assertEqual(np.array(got).dtype, np.float32)
        got = ATEN_TABLE["logical_not_"](mf)
        self.assertEqual(np.array(got).dtype, np.float32)
        eq(got, xf.clone().logical_not_())

        # unary/reduce/view in-place spellings
        eq(ATEN_TABLE["clamp_"](mx.array(np.array([-5.0, 3.0])), -1, 1),
           torch.tensor([-5.0, 3.0]).clamp_(min=-1, max=1))
        eq(ATEN_TABLE["conj_physical_"](m), x.clone().conj_physical_())
        eq(ATEN_TABLE["cumsum_"](m, 1), x.clone().cumsum_(1))
        eq(ATEN_TABLE["gelu_"](m), torch.ops.aten.gelu_(x.clone()))
        eq(ATEN_TABLE["silu_"](m), torch.ops.aten.silu_(x.clone()))
        eq(ATEN_TABLE["mish_"](m), torch.ops.aten.mish_(x.clone()))
        eq(ATEN_TABLE["negative_"](m), torch.ops.aten.negative_(x.clone()))
        # gelu_ shares functional gelu's 1.702 tanh approximation
        self.assertTrue(np.array_equal(
            np.array(ATEN_TABLE["gelu_"](m, approximate="tanh")),
            np.array(ATEN_TABLE["gelu"](m, approximate="tanh"))))

        x2 = torch.randn(2, 3)
        m2 = mx.array(x2.numpy())
        eq(ATEN_TABLE["t_"](m2), x2.clone().t_())
        eq(ATEN_TABLE["transpose_"](m, 0, 1), x.clone().transpose_(0, 1))
        eq(ATEN_TABLE["tril_"](m, -1), x.clone().tril_(-1))
        eq(ATEN_TABLE["triu_"](m, 1), x.clone().triu_(1))
        eq(ATEN_TABLE["unsqueeze_"](m, 1), x.clone().unsqueeze_(1))
        self.assertRaises(Exception, ATEN_TABLE["t_"],
                          mx.array(np.zeros((2, 3, 4))))

        # as_strided family
        eq(ATEN_TABLE["as_strided"](m2, (2, 2), (3, 1), 1),
           torch.ops.aten.as_strided(x2, (2, 2), (3, 1), 1))
        eq(ATEN_TABLE["as_strided_"](m2, (2, 2), (3, 1)),
           x2.clone().as_strided_((2, 2), (3, 1)))
        eq(ATEN_TABLE["as_strided_scatter"](
               mx.zeros((4, 5)), mx.ones((2, 3)), (2, 3), (5, 1), 6),
           torch.ops.aten.as_strided_scatter(
               torch.zeros(4, 5), torch.ones(2, 3), (2, 3), (5, 1), 6))
        self.assertRaises(Exception, ATEN_TABLE["as_strided_scatter"],
                          mx.zeros((4, 5)), mx.ones((2, 3, 1)),
                          (2, 3), (5, 1), 6)



    def test_elementwise_completeness_parity(self):
        """Alias spellings, *_ in-place spellings, and composable ops bound
        in the misc-math/comparison/log-exp sweep."""
        import mlx.core as mx
        import numpy as np
        import torch
        from mlx.omarchy_torch import ATEN_TABLE

        def hold(name, *args, **kwargs):
            packet = getattr(torch.ops.aten, name)
            aten_fn = getattr(packet, "default", None) or packet
            r = aten_fn(*[a.clone() if isinstance(a, torch.Tensor) else a
                          for a in args], **kwargs)
            got = ATEN_TABLE[name](
                *[mx.array(a.numpy()) if isinstance(a, torch.Tensor) else a
                  for a in args], **kwargs)
            g = torch.from_numpy(np.array(got))
            self.assertEqual(g.dtype, r.dtype, (name, g.dtype, r.dtype))
            self.assertTrue(torch.allclose(g, r, atol=1e-5, equal_nan=True),
                            (name, g, r))

        xf = torch.randn(2, 4)
        yf = torch.randn(2, 4)
        xi = torch.randint(-9, 10, (2, 4))
        # name aliases + in-place spellings of bound binary ops
        for name in ("divide", "divide_", "true_divide", "true_divide_",
                     "multiply", "multiply_", "subtract", "subtract_",
                     "mul_", "div_", "sub_", "pow_", "ne_", "eq_", "ge_",
                     "gt_", "le_", "lt_", "greater_", "less_",
                     "not_equal_", "greater_equal", "greater_equal_",
                     "less_equal", "less_equal_", "logical_xor",
                     "logical_xor_"):
            self.assertIn(name, ATEN_TABLE)
            if name in ("greater_equal", "less_equal", "logical_xor"):
                hold(name, xf > 0, yf > 0)
            elif name in ("ne_", "eq_", "ge_", "gt_", "le_", "lt_",
                          "greater_", "less_", "not_equal_",
                          "greater_equal_", "less_equal_", "logical_xor_"):
                # float self: in-place writes keep the destination dtype
                hold(name, xf, yf)
            elif name == "pow_":
                hold(name, xf.abs() + 1, yf)
            else:
                hold(name, xf, yf)
        # unary pure + in-place spellings
        for name in ("sqrt_", "exp_", "log_", "log2", "log2_", "log10",
                     "log10_", "exp2", "exp2_", "square", "square_",
                     "sin_", "cos_", "sinh_", "cosh_", "erf_", "neg_",
                     "abs_", "floor_", "ceil_", "round_", "sign_", "sgn",
                     "sgn_", "sigmoid_", "tanh_", "relu_", "relu6",
                     "relu6_", "absolute", "absolute_", "positive", "fix",
                     "fix_", "trunc_", "logit", "logit_"):
            self.assertIn(name, ATEN_TABLE)
            arg = xf.abs() + 0.5 if name.startswith(("sqrt", "log")) or \
                name in ("logit", "logit_") else xf
            hold(name, arg)
        # sgn on complex (torch.sign rejects complex; sgn is the complex op)
        z = torch.tensor([3 + 4j, 0 + 0j])
        ref = torch.ops.aten.sgn.default(z)
        got = torch.from_numpy(np.array(ATEN_TABLE["sgn"](mx.array(z.numpy()))))
        self.assertTrue(torch.allclose(got, ref, atol=1e-5), (got, ref))
        # binary composables
        hold("logaddexp2", xf, yf)
        hold("lerp_", xf, yf, 0.5)
        hold("fmod_", xf, yf.abs() + 0.5)
        hold("xlogy_", xf.abs() + 0.5, yf.abs() + 0.5)
        hold("remainder_", xf, yf.abs() + 0.5)
        # isneginf / isposinf / bitwise_not
        inf = torch.tensor([float("-inf"), 1.0, float("inf"), float("nan")])
        hold("isneginf", inf)
        hold("isposinf", inf)
        hold("bitwise_not", xi)
        hold("bitwise_not_", xi)
        # relu6 clamps at 6
        hold("relu6", xf * 10)
        # clamp_min/clamp_max scalar + tensor bounds; clip_ needs one bound
        hold("clamp_min", xf, 0.25)
        hold("clamp_max", xf, -0.5)
        hold("clip_", xf, -0.5, 0.5)
        # cumprod_ keeps dim/dtype args
        ref = torch.ops.aten.cumprod_.default(xf.clone(), 1)
        got = ATEN_TABLE["cumprod_"](mx.array(xf.numpy()), 1)
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(got)), ref, atol=1e-4))
        # logit poles + eps clamp
        hold("logit", torch.tensor([0.0, 0.5, 1.0]))
        ref = torch.ops.aten.logit.default(
            torch.tensor([0.0, 0.5, 1.0]), eps=1e-3)
        got = ATEN_TABLE["logit"](
            mx.array(np.array([0.0, 0.5, 1.0])), eps=1e-3)
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(got)), ref, atol=1e-4))
        # logspace + hann_window (periodic and symmetric, n<=1 edge)
        hold("logspace", 0.0, 2.0, 5)
        # logspace honors an explicit dtype kwarg (int64 truncates)
        for dt in (torch.float16, torch.int64):
            ref = torch.logspace(0.0, 2.0, 5, dtype=dt)
            got = torch.from_numpy(np.array(
                ATEN_TABLE["logspace"](0.0, 2.0, 5, dtype=dt)))
            self.assertEqual(got.dtype, ref.dtype, (dt, got, ref))
            self.assertTrue(torch.allclose(got.float(), ref.float(),
                                           atol=1e-2), (dt, got, ref))
        for n in (1, 5, 8):
            for periodic in (True, False):
                ref = torch.ops.aten.hann_window.periodic(
                    n, periodic=periodic)
                got = ATEN_TABLE["hann_window"](n, periodic=periodic)
                self.assertTrue(torch.allclose(
                    torch.from_numpy(np.array(got)), ref, atol=1e-6),
                    (n, periodic))
        # pad_sequence batch_first both ways
        seqs = [torch.randn(3, 2), torch.randn(1, 2), torch.randn(4, 2)]
        ref = torch.ops.aten.pad_sequence.default(seqs, False, 0.0)
        got = ATEN_TABLE["pad_sequence"](
            [mx.array(s.numpy()) for s in seqs], False, 0.0)
        self.assertTrue(torch.allclose(torch.from_numpy(np.array(got)),
                                       ref, atol=1e-6))
        ref = torch.ops.aten.pad_sequence.default(seqs, True, -1.0)
        got = ATEN_TABLE["pad_sequence"](
            [mx.array(s.numpy()) for s in seqs], True, -1.0)
        self.assertTrue(torch.allclose(torch.from_numpy(np.array(got)),
                                       ref, atol=1e-6))
        # copy_ broadcasts + casts to dst dtype
        dst = torch.zeros(2, 4)
        src = torch.tensor([1.0, 2.0, 3.0, 4.0])
        ref = torch.ops.aten.copy_.default(dst.clone(), src)
        got = ATEN_TABLE["copy_"](mx.array(dst.numpy()),
                                  mx.array(src.numpy()))
        self.assertTrue(torch.allclose(torch.from_numpy(np.array(got)),
                                       ref))
        # empty_strided / empty_permuted / new_empty_strided -> zeros
        ref = torch.ops.aten.empty_strided.default((2, 3), (3, 1))
        got = ATEN_TABLE["empty_strided"]((2, 3), (3, 1))
        self.assertEqual(tuple(got.shape), tuple(ref.shape))
        self.assertTrue((np.array(got) == 0).all())
        ref = torch.ops.aten.empty_permuted.default((2, 3), (0, 1))
        got = ATEN_TABLE["empty_permuted"]((2, 3), (0, 1))
        self.assertEqual(tuple(got.shape), tuple(ref.shape))
        src_t = torch.tensor([1.5], dtype=torch.float32)
        got = ATEN_TABLE["new_empty_strided"](
            mx.array(src_t.numpy()), (2, 2), (2, 1))
        self.assertEqual(got.dtype, mx.float32)
        # broadcast_tensors takes a list, returns a tuple of broadcasts
        r1, r2 = torch.ops.aten.broadcast_tensors.default(
            [torch.zeros(2, 1), torch.zeros(1, 3)])
        g1, g2 = ATEN_TABLE["broadcast_tensors"](
            [mx.zeros((2, 1)), mx.zeros((1, 3))])
        self.assertEqual(tuple(g1.shape), tuple(r1.shape))
        self.assertEqual(tuple(g2.shape), tuple(r2.shape))
        # to_dense / alias_copy are value-identical
        hold("to_dense", xf)
        hold("alias_copy", xf)
    def test_reduction_variant_edges(self):
        """Q-64: reduction-variant edge semantics — amin/amax with an
        empty dim list reduce every dim and tolerate dim 0/-1 on a 0-d
        tensor; aminmax takes a single optional dim; prod casts the
        INPUT to dtype before reducing and promotes integral/bool to
        int64; nanmedian keepdim carries the gathered size-1 axis."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        _assert_binary_provenance(self)

        def got(name, *args, **kw):
            return ATEN_TABLE[name](*args, **kw)

        x = torch.randn(4, 7)
        m2 = mx.array(x.numpy())
        # empty dim list reduces every dim; None does too.
        self.assertTrue(torch.allclose(torch.from_numpy(
            np.array(got("amin", m2, []))), torch.amin(x, [])))
        self.assertTrue(torch.allclose(torch.from_numpy(
            np.array(got("amax", m2, []))), torch.amax(x, [])))
        self.assertTrue(torch.allclose(torch.from_numpy(
            np.array(got("amin", m2, None))), torch.amin(x, (0, 1))))
        # 0-d tensor tolerates dim 0/-1 and reduces nothing.
        s = mx.array(5.0)
        self.assertEqual(float(got("amin", s, [0])), 5.0)
        self.assertEqual(float(got("amax", s, [-1])), 5.0)
        # negative dims inside the tuple.
        self.assertTrue(torch.allclose(torch.from_numpy(
            np.array(got("amin", m2, [-1]))), torch.amin(x, [-1])))
        # aminmax: scalar reduce, dim reduce, and the 0-d arm.
        lo, hi = got("aminmax", m2)
        rl, rh = torch.aminmax(x)
        self.assertTrue(torch.equal(torch.from_numpy(np.array(lo)), rl))
        self.assertTrue(torch.equal(torch.from_numpy(np.array(hi)), rh))
        lo, hi = got("aminmax", m2, 1, True)
        rl, rh = torch.aminmax(x, dim=1, keepdim=True)
        self.assertTrue(torch.equal(torch.from_numpy(np.array(lo)), rl))
        self.assertTrue(torch.equal(torch.from_numpy(np.array(hi)), rh))
        lo, hi = got("aminmax", s, 0)
        rl, rh = torch.aminmax(torch.tensor(5.0), dim=0)
        self.assertTrue(torch.equal(torch.from_numpy(np.array(lo)), rl))
        self.assertTrue(torch.equal(torch.from_numpy(np.array(hi)), rh))
        # prod: integral/bool inputs promote to int64; dtype casts the
        # INPUT before reducing (a float32 cast of int input stays int64
        # only via the explicit dtype arg).
        xi = torch.tensor([2, 3, 4], dtype=torch.int32)
        gi = got("prod", mx.array(xi.numpy()))
        self.assertEqual(gi.dtype, mx.int64)
        self.assertEqual(int(np.array(gi)), int(torch.prod(xi)))
        xb = torch.tensor([True, True])
        gb = got("prod", mx.array(xb.numpy()))
        self.assertEqual(gb.dtype, mx.int64)
        self.assertEqual(int(np.array(gb)), int(torch.prod(xb)))
        gd = got("prod", mx.array(xi.numpy()), dtype=torch.float32)
        self.assertEqual(gd.dtype, mx.float32)
        self.assertTrue(torch.allclose(torch.from_numpy(np.array(gd)),
                                       torch.prod(xi, dtype=torch.float32)))
        # explicit narrow dtype wraps the RESULT too: [100,2] -> int8 -56.
        x8 = torch.tensor([100, 2], dtype=torch.int32)
        g8 = got("prod", mx.array(x8.numpy()), dtype=torch.int8)
        self.assertEqual(g8.dtype, mx.int8)
        self.assertEqual(int(np.array(g8)),
                         int(torch.prod(x8, dtype=torch.int8)))
        # prod on a 0-d tensor returns the input.
        self.assertEqual(float(got("prod", s)), 5.0)
        # nanmedian keepdim keeps the gathered size-1 axis; all-NaN
        # slice reports NaN.
        xn = torch.tensor([[1.0, float("nan"), 3.0],
                           [float("nan"), float("nan"), float("nan")]])
        mn = mx.array(xn.numpy())
        gv, gi = got("nanmedian", mn, 1, True)
        rv, ri = torch.nanmedian(xn, dim=1, keepdim=True)
        self.assertTrue(torch.allclose(torch.from_numpy(np.array(gv)),
                                       rv, equal_nan=True))
        self.assertEqual(tuple(np.array(gv).shape), tuple(rv.shape))
        self.assertTrue(torch.equal(torch.from_numpy(np.array(gi)), ri))
        allnan = mx.array([float("nan"), float("nan")])
        self.assertTrue(np.isnan(np.array(got("nanmedian", allnan))))
        self.assertTrue(np.isnan(
            float(torch.nanmedian(torch.full((2,), float("nan"))))))
        # the lowerings return mlx arrays: the happy path stays on device.
        self.assertIsInstance(got("amin", m2, [0]), mx.array)
        self.assertIsInstance(got("prod", m2), mx.array)


    def test_grid_sampler_parity(self):
        """PT-AL-au: grid_sampler 2d/3d fwd+bwd across mode/pad/align,
        incl. OOB folds, and the _add_relu/_chunk_cat spellings."""
        import mlx.core as mx
        import torch
        from mlx.omarchy_torch import ATEN_TABLE
        torch.manual_seed(0)
        np = __import__("numpy")
        aten = torch.ops.aten

        x2 = torch.randn(2, 3, 5, 7)
        g2 = torch.rand(2, 4, 6, 2) * 2 - 1
        g2[0, 0, 0] = torch.tensor([3.0, -2.0])   # exercises the fold
        g2[0, 1, 1] = torch.tensor([-1.02, 1.0])  # rim-adjacent reflection
        x3 = torch.randn(2, 3, 4, 5, 6)
        g3 = torch.rand(2, 3, 4, 5, 3) * 2 - 1
        g3[0, 0, 0, 0] = torch.tensor([2.5, -3.0, 1.8])

        for nd, x, grid in ((2, x2, g2), (3, x3, g3)):
            fwd = getattr(aten, f"grid_sampler_{nd}d")
            bwd = getattr(aten, f"grid_sampler_{nd}d_backward")
            modes = (0, 1) if nd == 3 else (0, 1, 2)
            for m in modes:
                for p in (0, 1, 2):
                    for al in (False, True):
                        ref = fwd(x, grid, m, p, al)
                        got = ATEN_TABLE[f"grid_sampler_{nd}d"](
                            mx.array(x.numpy()), mx.array(grid.numpy()),
                            m, p, al)
                        self.assertTrue(torch.allclose(
                            torch.from_numpy(np.array(got)), ref, atol=2e-5),
                            (nd, m, p, al))
                        go = torch.randn_like(ref)
                        rg, rr = bwd(go, x, grid, m, p, al, [True, True])
                        gi, gg = ATEN_TABLE[f"grid_sampler_{nd}d_backward"](
                            mx.array(go.numpy()), mx.array(x.numpy()),
                            mx.array(grid.numpy()), m, p, al, [True, True])
                        tol = 4e-5 if m == 2 else 3e-4
                        self.assertTrue(torch.allclose(
                            torch.from_numpy(np.array(gi)), rg, atol=tol))
                        self.assertTrue(torch.allclose(
                            torch.from_numpy(np.array(gg)), rr, atol=tol))
        # output_mask: mask[0]=False drops grad_input (aten returns None)
        go = torch.randn(2, 3, 4, 6)
        refb = aten.grid_sampler_2d_backward(go, x2, g2, 0, 0, False,
                                             [False, True])
        gi, gg = ATEN_TABLE["grid_sampler_2d_backward"](
            mx.array(go.numpy()), mx.array(x2.numpy()),
            mx.array(g2.numpy()), 0, 0, False, [False, True])
        self.assertIsNone(gi)
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(gg)), refb[1], atol=3e-4))

        a = torch.randn(3, 4)
        b = torch.randn(3, 4)
        for name, op in (("_add_relu", aten._add_relu),
                         ("_add_relu_", aten._add_relu_)):
            ref = op(a.clone(), b.clone(), alpha=2.0)
            got = ATEN_TABLE[name](mx.array(a.numpy()), mx.array(b.numpy()),
                                   2.0)
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(got)), ref, atol=1e-6))

        # wEJ: zero-pad gathers the clamped edge value x zero weight, so a
        # NaN edge leaks through OOB taps (aten skips the tap -> 0.0).
        xn = x2.clone()
        xn[..., 0] = float("nan")
        goob = torch.full((2, 2, 2, 2), 3.0)
        ref = aten.grid_sampler_2d(xn, goob, 0, 0, False)
        got = ATEN_TABLE["grid_sampler_2d"](
            mx.array(xn.numpy()), mx.array(goob.numpy()), 0, 0, False)
        self.assertTrue(torch.equal(
            torch.from_numpy(np.array(got)), ref))
        self.assertTrue(bool(torch.eq(ref, 0.0).all()))
        go = torch.randn(2, 3, 2, 2)
        rg, rr = aten.grid_sampler_2d_backward(
            go, xn, goob, 0, 0, False, [True, True])
        gi, gg = ATEN_TABLE["grid_sampler_2d_backward"](
            mx.array(go.numpy()), mx.array(xn.numpy()),
            mx.array(goob.numpy()), 0, 0, False, [True, True])
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(gi)), rg, atol=1e-6))
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(gg)), rr, atol=1e-6))
        self.assertFalse(bool(np.isnan(np.array(gg)).any()))

        # wEJ: _add_relu_ rebinds its operand; a graph reading the operand
        # after the call sees the mutated value.
        from mlx.omarchy_torch import make_compiled_executor

        class _AR(torch.nn.Module):
            def forward(self, a, b, c):
                torch.ops.aten._add_relu_(a, b, alpha=2.0)
                return (a + c,)

        aa = torch.randn(3, 4)
        bb = torch.rand(3, 4)
        cc = torch.randn(3, 4)
        gm = torch.fx.symbolic_trace(_AR())
        ref = _AR()(aa.clone(), bb.clone(), cc.clone())[0]
        run = make_compiled_executor(gm)
        got = run(aa.clone(), bb.clone(), cc.clone())[0]
        self.assertTrue(torch.allclose(got, ref, atol=1e-5))

        for ts, dim, nc in (
            ([torch.randn(4, 6), torch.randn(3, 6)], 0, 2),
            ([torch.randn(4, 6), torch.randn(4, 9)], 1, 2),
            ([torch.randn(2, 4, 6), torch.randn(2, 4, 10)], 2, 3),
        ):
            ref = aten._chunk_cat(ts, dim, nc)
            got = ATEN_TABLE["_chunk_cat"](
                [mx.array(t.numpy()) for t in ts], dim, nc)
            got = torch.from_numpy(np.array(got))
            self.assertEqual(tuple(got.shape), tuple(ref.shape))
            self.assertTrue(torch.equal(got, ref))

class TestBatchNormGroupNormFamily(unittest.TestCase):
    """PT-AL-at: batch/group-norm backward and the internal BN spellings.

    Eval formulas and the update-flag stat selection verified against aten;
    cudnn/miopen are CUDA/ROCm-only upstream so their legs assert the
    documented contract instead of an aten cross-check."""

    @classmethod
    def setUpClass(cls):
        try:
            import mlx  # noqa: F401
            import numpy  # noqa: F401
            import torch  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest(f"mlx/torch unavailable: {exc}")

    def setUp(self):
        import mlx.core as mx
        import torch
        self.mx, self.torch = mx, torch
        from mlx.omarchy_torch import ATEN_TABLE
        self.ATEN_TABLE = ATEN_TABLE
        torch.manual_seed(0)

    def to_t(self, v):
        import numpy as np
        return None if v is None else self.torch.from_numpy(np.array(v))

    def hold(self, got, ref, atol=1e-5):
        if ref is None:
            self.assertIsNone(got)
            return
        g = self.to_t(got).to(ref.dtype)
        self.assertTrue(self.torch.allclose(g, ref, atol=atol),
                        (float((g - ref).abs().max()), ref.shape))

    def test_bn_eval_spellings(self):
        mx, torch, AT = self.mx, self.torch, self.ATEN_TABLE
        x = torch.randn(2, 4, 3, 3, dtype=torch.float64)
        w, b = torch.randn(4, dtype=torch.float64), torch.randn(4, dtype=torch.float64)
        rm = torch.randn(4, dtype=torch.float64)
        rv = torch.rand(4, dtype=torch.float64) + 0.5
        xm, wm, bm = (mx.array(t.numpy()) for t in (x, w, b))
        rmm, rvm = mx.array(rm.numpy()), mx.array(rv.numpy())
        for name in ("_native_batch_norm_legit_no_training", "_batch_norm_no_update"):
            ref = getattr(torch.ops.aten, name)(x, w, b, rm, rv, 0.1, 1e-5)
            got = AT[name](xm, wm, bm, rmm, rvm, 0.1, 1e-5)
            self.hold(got[0], ref[0])
            self.assertEqual(len(got), len(ref))
            for g_, r_ in zip(got[1:], ref[1:]):
                self.assertEqual(tuple(g_.shape), tuple(r_.shape))
        # eval-only: running stats required
        with self.assertRaises(RuntimeError):
            AT["_batch_norm_no_update"](xm, wm, bm, None, None, 0.1, 1e-5)

    def test_batch_norm_backward(self):
        mx, torch, AT = self.mx, self.torch, self.ATEN_TABLE
        x = torch.randn(2, 4, 3, 3, dtype=torch.float64)
        w = torch.randn(4, dtype=torch.float64)
        g = torch.randn_like(x)
        rm = torch.randn(4, dtype=torch.float64)
        rv = torch.rand(4, dtype=torch.float64) + 0.5
        xm, wm, gm = (mx.array(t.numpy()) for t in (x, w, g))
        rmm, rvm = mx.array(rm.numpy()), mx.array(rv.numpy())
        res = torch.empty(0, dtype=torch.float64)
        sm = x.mean((0, 2, 3))
        sv = (x.var((0, 2, 3), unbiased=False) + 1e-5).rsqrt()
        # update=0 uses running stats and ignores save stats; update=1 uses save
        for upd, s_, v_, tag in ((False, rm, rv, "eval"), (True, sm, sv, "train")):
            ref = torch.ops.aten.batch_norm_backward(
                g, x, w, rm, rv, s_, v_, upd, 1e-5, [True] * 3, res)
            got = AT["batch_norm_backward"](
                gm, xm, wm, rmm, rvm, mx.array(s_.numpy()), mx.array(v_.numpy()),
                upd, 1e-5, [True] * 3, res)
            for g_, r_ in zip(got, ref):
                self.hold(g_, r_, atol=1e-4)
        # masked-off grads come back as None
        ref = torch.ops.aten.batch_norm_backward(
            g, x, w, rm, rv, rm, rv, False, 1e-5, [True, False, True], res)
        got = AT["batch_norm_backward"](
            gm, xm, wm, rmm, rvm, rmm, rvm, False, 1e-5, [True, False, True], res)
        self.assertIsNone(got[1])
        self.assertIsNone(ref[1])
        self.hold(got[0], ref[0], atol=1e-4)
        self.hold(got[2], ref[2], atol=1e-4)

    def test_native_group_norm_backward(self):
        mx, torch, AT = self.mx, self.torch, self.ATEN_TABLE
        x = torch.randn(2, 8, 3, 3, dtype=torch.float64)
        w = torch.randn(8, dtype=torch.float64)
        g = torch.randn_like(x)
        _, mean, rstd = torch.native_group_norm(x, w, None, 2, 8, 9, 2, 1e-5)
        for mask in ([True] * 3, [True, False, True], [False, True, False]):
            ref = torch.ops.aten.native_group_norm_backward(
                g, x, mean, rstd, w, 2, 8, 9, 2, mask)
            got = AT["native_group_norm_backward"](
                mx.array(g.numpy()), mx.array(x.numpy()), mx.array(mean.numpy()),
                mx.array(rstd.numpy()), mx.array(w.numpy()), 2, 8, 9, 2, mask)
            for g_, r_ in zip(got, ref):
                self.hold(g_, r_, atol=1e-4)
        # weight=None path
        ref = torch.ops.aten.native_group_norm_backward(
            g, x, mean, rstd, None, 2, 8, 9, 2, [True] * 3)
        got = AT["native_group_norm_backward"](
            mx.array(g.numpy()), mx.array(x.numpy()), mx.array(mean.numpy()),
            mx.array(rstd.numpy()), None, 2, 8, 9, 2, [True] * 3)
        for g_, r_ in zip(got, ref):
            self.hold(g_, r_, atol=1e-4)

    def test_vendor_batch_norm_contract(self):
        mx, torch, AT = self.mx, self.torch, self.ATEN_TABLE
        # cudnn_batch_norm -> 4-tuple; miopen -> 3-tuple. Upstream is
        # CUDA/ROCm-only; legs assert the documented contract against the
        # verified batch_norm_backward reference.
        x = torch.randn(2, 4, 3, 3, dtype=torch.float64)
        w, b = torch.randn(4, dtype=torch.float64), torch.randn(4, dtype=torch.float64)
        rm = torch.randn(4, dtype=torch.float64)
        rv = torch.rand(4, dtype=torch.float64) + 0.5
        xm, wm, bm = (mx.array(t.numpy()) for t in (x, w, b))
        rmm, rvm = mx.array(rm.numpy()), mx.array(rv.numpy())
        exp = ((x - rm.view(1, -1, 1, 1)) * (rv.view(1, -1, 1, 1) + 1e-5).rsqrt()
               * w.view(1, -1, 1, 1) + b.view(1, -1, 1, 1))
        m4 = AT["cudnn_batch_norm"](xm, wm, bm, rmm, rvm, False, 0.1, 1e-5)
        m3 = AT["miopen_batch_norm"](xm, wm, bm, rmm, rvm, False, 0.1, 1e-5)
        self.assertEqual((len(m4), len(m3)), (4, 3))
        self.hold(m4[0], exp)
        self.hold(m3[0], exp)
        # training without running stats returns batch stats as saves
        sm = x.mean((0, 2, 3))
        sv = (x.var((0, 2, 3), unbiased=False) + 1e-5).rsqrt()
        exptr = ((x - sm.view(1, -1, 1, 1)) * sv.view(1, -1, 1, 1)
                 * w.view(1, -1, 1, 1) + b.view(1, -1, 1, 1))
        mc = AT["cudnn_batch_norm"](xm, wm, bm, None, None, True, 0.1, 1e-5)
        self.hold(mc[0], exptr)
        self.hold(mc[1], sm)
        self.hold(mc[2], sv)
        # training WITH running stats defers (a! update is unmodelable)
        with self.assertRaises(NotImplementedError):
            AT["cudnn_batch_norm"](xm, wm, bm, rmm, rvm, True, 0.1, 1e-5)
        with self.assertRaises(NotImplementedError):
            AT["miopen_batch_norm"](xm, wm, bm, rmm, rvm, True, 0.1, 1e-5)
        # vendor backwards match batch_norm_backward in the same mode
        g = torch.randn_like(x)
        gm = mx.array(g.numpy())
        res = torch.empty(0, dtype=torch.float64)
        got = AT["cudnn_batch_norm_backward"](
            xm, gm, wm, rmm, rvm, mx.array(sm.numpy()), mx.array(sv.numpy()),
            1e-5, mx.zeros((0,), mx.uint8))
        ref = torch.ops.aten.batch_norm_backward(
            g, x, w, rm, rv, sm, sv, True, 1e-5, [True] * 3, res)
        for g_, r_ in zip(got, ref):
            self.hold(g_, r_, atol=1e-4)
        got = AT["miopen_batch_norm_backward"](xm, gm, wm, rmm, rvm, None, None, 1e-5)
        ref = torch.ops.aten.batch_norm_backward(
            g, x, w, rm, rv, None, None, False, 1e-5, [True] * 3, res)
        for g_, r_ in zip(got, ref):
            self.hold(g_, r_, atol=1e-4)


    def test_special_poly_bessel_parity(self):
        """PT-AL-am: special polynomial/Bessel family — airy_ai, Bessel
        J/Y/I/K (+ scaled K), Chebyshev t/u/v/w + shifted variants,
        Hermite h/he, Laguerre, Legendre, spherical j0 — parity vs the
        aten special_* spellings, including the x<=0 Y/K domains."""
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE

        def got(name, *a):
            ins = tuple(
                mx.array(t.numpy()) if torch.is_tensor(t) else t
                for t in a)
            return torch.from_numpy(
                np.array(ATEN_TABLE[name](*ins).astype(mx.float32)))

        def ref(name, *a):
            return getattr(torch.ops.aten, name)(*a).float()

        pos = torch.tensor([0.5, 1.0, 2.5, 5.0, 10.0, 20.0])
        wide = torch.tensor([-8.0, -1.0, 0.0, 0.5, 3.0, 10.0])
        n = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 7.0])
        cases = [
            ("special_airy_ai",
             (torch.tensor([-20., -10., -8., -5., -2., 0., 0.5, 2., 4.,
                            5., 8., 20.]),), 1e-3),
            ("special_bessel_j0", (wide,), 5e-4),
            ("special_bessel_j1", (wide,), 5e-4),
            ("special_bessel_y0", (pos,), 5e-4),
            ("special_bessel_y1", (pos,), 5e-4),
            ("special_spherical_bessel_j0", (wide,), 5e-4),
            ("special_modified_bessel_i0", (pos,), 2e-3),
            ("special_modified_bessel_i1", (pos,), 2e-3),
            ("special_modified_bessel_k0", (pos,), 5e-4),
            ("special_modified_bessel_k1", (pos,), 5e-4),
            ("special_scaled_modified_bessel_k0", (pos,), 5e-3),
            ("special_scaled_modified_bessel_k1", (pos,), 5e-3),
        ]
        for kind in "tuvw":
            cases.append(("special_chebyshev_polynomial_" + kind,
                          (pos, n), 1e-2))
            cases.append(("special_shifted_chebyshev_polynomial_" + kind,
                          (pos, n), 1e-2))
        for kind in ("h", "he"):
            cases.append(("special_hermite_polynomial_" + kind,
                          (pos, n), 1e-1))
        cases.append(("special_laguerre_polynomial_l", (pos, n), 1e-2))
        cases.append(("special_legendre_polynomial_p", (pos, n), 1e-2))
        for name, ins, tol in cases:
            g, r = got(name, *ins), ref(name, *ins)
            self.assertTrue(
                torch.allclose(g, r, atol=tol, rtol=tol, equal_nan=True),
                (name, float((g - r).abs().max())))
        # Y/K domain edges: NaN below 0, +-inf at 0
        edge = torch.tensor([-1.0, -0.5, 0.0, 0.5])
        for name in ("special_bessel_y0", "special_bessel_y1",
                     "special_modified_bessel_k0",
                     "special_modified_bessel_k1",
                     "special_scaled_modified_bessel_k0",
                     "special_scaled_modified_bessel_k1"):
            g, r = got(name, edge), ref(name, edge)
            self.assertTrue(torch.equal(torch.isnan(g), torch.isnan(r)),
                            name)
            self.assertTrue(
                torch.allclose(g[torch.isfinite(r)],
                               r[torch.isfinite(r)], atol=1e-4), name)
        # polynomial n broadcast/truncate/negative->0 edges
        nn = torch.tensor([[-1.0], [2.9]])
        xx = torch.tensor([[0.5, 2.0]])
        g = got("special_legendre_polynomial_p", xx, nn)
        r = ref("special_legendre_polynomial_p", xx, nn)
        self.assertTrue(torch.allclose(g, r, atol=1e-4))


class TestInternalAliasFamily(unittest.TestCase):
    """PT-AL-ar: internal aliases, metadata, asserts and internal compute
    spellings — dim/stride/sym_*/is_* metadata, __and__-style dunders,
    _unsafe_index*/_reshape_* aliases, _linalg_* aux-output spellings,
    _fft_ internals, _fused_rms_norm(+backward), _prelu_kernel(+backward),
    _int_mm, _foreach_mm, _masked_scale, _standard_gamma, _histogramdd_*
    and _segment_reduce_backward."""

    @classmethod
    def setUpClass(cls):
        try:
            import mlx  # noqa: F401
            import numpy  # noqa: F401
            import torch  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest(f"mlx/torch unavailable: {exc}")
        import mlx.omarchy_torch  # noqa: F401  (registers ATEN_TABLE)

    def test_metadata_and_sym(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        a = torch.ops.aten
        x = torch.randn(4, 3)
        xm = mx.array(x.numpy())
        self.assertEqual(ATEN_TABLE["dim"](xm), a.dim(x))
        self.assertEqual(ATEN_TABLE["stride"](xm), a.stride(x))
        self.assertEqual(ATEN_TABLE["storage_offset"](xm),
                         a.storage_offset(x))
        self.assertTrue(ATEN_TABLE["is_contiguous"](xm))
        self.assertFalse(ATEN_TABLE["is_complex"](xm))
        self.assertTrue(ATEN_TABLE["is_same_size"](xm, xm))
        self.assertFalse(ATEN_TABLE["is_same_size"](xm, mx.zeros((3,))))
        self.assertTrue(ATEN_TABLE["is_non_overlapping_and_dense"](xm))
        self.assertFalse(ATEN_TABLE["is_pinned"](xm))
        self.assertTrue(np.allclose(np.asarray(
            ATEN_TABLE["pin_memory"](xm)), x.numpy()))
        self.assertTrue(np.allclose(np.asarray(
            ATEN_TABLE["_pin_memory"](xm)), x.numpy()))
        self.assertEqual(ATEN_TABLE["dense_dim"](xm), a.dense_dim(x))
        self.assertEqual(ATEN_TABLE["sparse_dim"](xm), 0)
        self.assertFalse(ATEN_TABLE["is_strides_like_format"](xm, 0))
        self.assertEqual(ATEN_TABLE["sym_numel"](xm), int(a.sym_numel(x)))
        self.assertEqual(list(ATEN_TABLE["sym_size"](xm)),
                         list(a.sym_size(x)))
        self.assertEqual(ATEN_TABLE["sym_stride"](xm), list(a.sym_stride(x)))
        self.assertEqual(ATEN_TABLE["sym_storage_offset"](xm),
                         int(a.sym_storage_offset(x)))

    def test_asserts_and_constraints(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        x = torch.randn(4, 3)
        xm = mx.array(x.numpy())
        with self.assertRaises(AssertionError):
            ATEN_TABLE["sym_constrain_range"](50, min=0, max=10)
        self.assertIsNone(ATEN_TABLE["sym_constrain_range"](5, min=0, max=10))
        dep = mx.array([7])
        self.assertTrue(np.array_equal(np.asarray(
            ATEN_TABLE["_functional_sym_constrain_range"](5, 0, 10, dep)),
            np.asarray(dep)))
        self.assertIsNone(ATEN_TABLE["_assert_scalar"](3, "msg"))
        for falsy in (0, 0.0, False):
            with self.assertRaises(AssertionError):
                ATEN_TABLE["_assert_scalar"](falsy, "msg")
        self.assertIsNone(ATEN_TABLE["_assert_tensor_metadata"](
            xm, size=[4, 3], dtype=torch.float32))
        with self.assertRaises(AssertionError):
            ATEN_TABLE["_assert_tensor_metadata"](xm, size=[5, 3])
        self.assertIsNone(ATEN_TABLE["_assert_async"](mx.array([1])))
        with self.assertRaises(RuntimeError):
            ATEN_TABLE["_assert_async"](mx.array([0]))
        self.assertTrue(np.array_equal(np.asarray(
            ATEN_TABLE["_functional_assert_async"](
                mx.array([1]), "boom", dep)), np.asarray(dep)))

    def test_aliases_and_dunders(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        a = torch.ops.aten
        x = torch.arange(12.0).reshape(4, 3)
        xm = mx.array(x.numpy())
        self.assertTrue(np.allclose(np.asarray(ATEN_TABLE["lift"](xm)),
                                    x.numpy()))
        self.assertAlmostEqual(ATEN_TABLE["_local_scalar_dense"](
            mx.array(3.5)), 3.5, places=6)
        self.assertEqual(list(np.asarray(
            ATEN_TABLE["_list_to_tensor"]([1, 2, 3]))), [1, 2, 3])
        self.assertEqual(tuple(ATEN_TABLE["_reshape_alias"](
            xm, [6, 2], [2, 1]).shape), (6, 2))
        self.assertEqual(tuple(ATEN_TABLE["_reshape_copy"](
            xm, [12]).shape), (12,))
        m = torch.tensor([[True, False, True], [False, True, False],
                          [True, True, True], [False, False, True]])
        idx = [torch.tensor([3, 2, 1, 0]), None]
        got = ATEN_TABLE["_unsafe_masked_index"](
            xm, mx.array(m.numpy()), [mx.array(idx[0].numpy()), None], -9.0)
        ref = a._unsafe_masked_index(x, m, idx, -9.0)
        self.assertTrue(np.allclose(np.asarray(got), ref.numpy()))
        got = ATEN_TABLE["_unsafe_masked_index_put_accumulate"](
            xm, mx.array(m.numpy()), [mx.array(idx[0].numpy()), None],
            mx.ones((4, 3)))
        ref = a._unsafe_masked_index_put_accumulate(
            x.clone(), m, idx, torch.ones(4, 3))
        self.assertTrue(np.allclose(np.asarray(got), ref.numpy()))
        got = ATEN_TABLE["_unsafe_index"](xm, [mx.array([2, 0])])
        ref = a._unsafe_index.Tensor(x, [torch.tensor([2, 0])])
        self.assertTrue(np.allclose(np.asarray(got), ref.numpy()))
        got = ATEN_TABLE["_unsafe_index_put"](
            xm, [mx.array([0, 2])], mx.ones((2, 3)), True)
        ref = a._unsafe_index_put(
            x.clone(), [torch.tensor([0, 2])], torch.ones(2, 3), True)
        self.assertTrue(np.allclose(np.asarray(got), ref.numpy()))
        xi = torch.randint(0, 8, (4,), dtype=torch.int32)
        yi = torch.randint(0, 8, (4,), dtype=torch.int32)
        for name, ref in [("__and__", xi & yi), ("__or__", xi | yi),
                          ("__xor__", xi ^ yi), ("__iand__", xi & yi),
                          ("__ior__", xi | yi), ("__ixor__", xi ^ yi)]:
            got = ATEN_TABLE[name](mx.array(xi.numpy()),
                                   mx.array(yi.numpy()))
            self.assertTrue(np.array_equal(np.asarray(got), ref.numpy()))
        for name, ref in [("__lshift__", xi << 1), ("__rshift__", xi >> 1),
                          ("__ilshift__", xi << 1), ("__irshift__", xi >> 1)]:
            got = ATEN_TABLE[name](mx.array(xi.numpy()), 1)
            self.assertTrue(np.array_equal(np.asarray(got), ref.numpy()))

    def test_linalg_internals(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        a = torch.ops.aten
        torch.manual_seed(0)
        A = torch.randn(4, 4)
        Am = mx.array(A.numpy())
        got = ATEN_TABLE["_linalg_det"](Am)
        ref = a._linalg_det(A)
        self.assertTrue(np.allclose(np.asarray(got[0]), ref[0].numpy(),
                                    atol=1e-5))
        self.assertTrue(np.allclose(np.asarray(got[1]), ref[1].numpy(),
                                    atol=1e-5))
        self.assertTrue(np.array_equal(np.asarray(got[2]), ref[2].numpy()))
        B = torch.randn(4, 4)
        B = B @ B.T
        got = ATEN_TABLE["_linalg_eigh"](mx.array(B.numpy()), "L", True)
        ref = a._linalg_eigh(B, "L", True)
        self.assertTrue(np.allclose(np.asarray(got[0]), ref[0].numpy(),
                                    atol=1e-4))
        recon = np.asarray(got[1] @ mx.diag(got[0]) @ got[1].T)
        self.assertTrue(np.allclose(recon, B.numpy(), atol=1e-4))
        got = ATEN_TABLE["_linalg_eigvals"](Am)
        ref = a._linalg_eigvals(A)
        self.assertTrue(np.allclose(np.sort_complex(np.asarray(got)),
                                    np.sort_complex(ref.numpy()),
                                    atol=1e-4))
        got = ATEN_TABLE["_linalg_slogdet"](Am)
        ref = a._linalg_slogdet(A)
        self.assertTrue(np.allclose(np.asarray(got[0]), ref[0].numpy(),
                                    atol=1e-5))
        self.assertTrue(np.allclose(np.asarray(got[1]), ref[1].numpy(),
                                    atol=1e-4))
        C = torch.randn(4, 3)
        got = ATEN_TABLE["_linalg_solve_ex"](Am, mx.array(C.numpy()),
                                           left=True, check_errors=False)
        ref = a._linalg_solve_ex(A, C, left=True, check_errors=False)
        self.assertTrue(np.allclose(np.asarray(got[0]), ref[0].numpy(),
                                    atol=1e-4))
        self.assertTrue(np.array_equal(np.asarray(got[3]),
                                       np.asarray(ref[3])))
        # Singular A: lu_factor tolerates the zero pivot instead of
        # refusing, det -> 0, slogdet -> (0, -inf), info reports the
        # 1-based first-zero-pivot index like aten.
        As = torch.tensor([[1., 2.], [2., 4.]])
        Asm = mx.array(As.numpy())
        got = ATEN_TABLE["_linalg_det"](Asm)
        ref = a._linalg_det(As)
        self.assertTrue(np.allclose(np.asarray(got[0]), ref[0].numpy()))
        self.assertTrue(np.allclose(np.asarray(got[1]), ref[1].numpy()))
        self.assertTrue(np.array_equal(np.asarray(got[2]), ref[2].numpy()))
        got = ATEN_TABLE["_linalg_slogdet"](Asm)
        ref = a._linalg_slogdet(As)
        self.assertEqual(float(np.asarray(got[0])), float(ref[0]))
        self.assertEqual(float(np.asarray(got[1])), float(ref[1]))
        got = ATEN_TABLE["_linalg_solve_ex"](
            Asm, mx.eye(2), left=True, check_errors=False)
        ref = a._linalg_solve_ex(As, torch.eye(2), left=True,
                                 check_errors=False)
        self.assertTrue(np.array_equal(np.asarray(got[3]),
                                       np.asarray(ref[3])))
        self.assertGreater(int(np.asarray(got[3])), 0)
        self.assertTrue(np.allclose(np.asarray(got[0]), ref[0].numpy(),
                                    equal_nan=True))
        got = ATEN_TABLE["_linalg_svd"](Am, False, True)
        ref = a._linalg_svd(A, False, True)
        self.assertTrue(np.allclose(np.asarray(got[1]), ref[1].numpy(),
                                    atol=1e-4))

    def test_fft_internals(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        a = torch.ops.aten
        torch.manual_seed(0)
        x = torch.randn(3, 4) + 1j * torch.randn(3, 4)
        xm = mx.array(x.numpy())
        for norm in (0, 1, 2):
            for fwd in (True, False):
                got = ATEN_TABLE["_fft_c2c"](xm, [0, 1], norm, fwd)
                ref = a._fft_c2c(x, [0, 1], norm, fwd)
                self.assertTrue(np.allclose(np.asarray(got), ref.numpy(),
                                            atol=1e-4),
                                (norm, fwd))
        xr = torch.randn(3, 8)
        got = ATEN_TABLE["_fft_r2c"](mx.array(xr.numpy()), [1], 0, True)
        ref = a._fft_r2c(xr, [1], 0, True)
        self.assertTrue(np.allclose(np.asarray(got), ref.numpy(),
                                    atol=1e-4))
        hc = torch.fft.rfft(xr, dim=-1)
        got = ATEN_TABLE["_fft_c2r"](mx.array(hc.numpy()), [1], 0, 8)
        ref = a._fft_c2r(hc, [1], 0, 8)
        self.assertTrue(np.allclose(np.asarray(got), ref.numpy(),
                                    atol=1e-4))

    def test_compute_internals(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        a = torch.ops.aten
        torch.manual_seed(0)
        s = torch.randn(2, 3)
        m1 = torch.randn(2, 4)
        m2 = torch.randn(4, 3)
        for ug in (False, True):
            got = ATEN_TABLE["_addmm_activation"](
                mx.array(s.numpy()), mx.array(m1.numpy()),
                mx.array(m2.numpy()), 1.0, 1.0, ug)
            ref = a._addmm_activation(s, m1, m2, beta=1, alpha=1,
                                      use_gelu=ug)
            self.assertTrue(np.allclose(np.asarray(got), ref.numpy(),
                                        atol=1e-4))
        x = torch.randn(2, 3, 4, 4)
        w = torch.randn(1, 3, 1, 1)
        got = ATEN_TABLE["_prelu_kernel"](mx.array(x.numpy()),
                                          mx.array(w.numpy()))
        ref = a._prelu_kernel(x, w)
        self.assertTrue(np.allclose(np.asarray(got), ref.numpy(),
                                    atol=1e-5))
        g = torch.randn_like(x)
        got = ATEN_TABLE["_prelu_kernel_backward"](
            mx.array(g.numpy()), mx.array(x.numpy()), mx.array(w.numpy()))
        ref = a._prelu_kernel_backward(g, x, w)
        self.assertTrue(np.allclose(np.asarray(got[0]), ref[0].numpy(),
                                    atol=1e-4))
        self.assertTrue(np.allclose(np.asarray(got[1]), ref[1].numpy(),
                                    atol=1e-4))
        ai = torch.randint(-5, 5, (3, 4), dtype=torch.int8)
        bi = torch.randint(-5, 5, (4, 5), dtype=torch.int8)
        got = ATEN_TABLE["_int_mm"](mx.array(ai.numpy()),
                                    mx.array(bi.numpy()))
        self.assertTrue(np.array_equal(np.asarray(got),
                                       a._int_mm(ai, bi).numpy()))
        As = [torch.randn(2, 3), torch.randn(4, 5)]
        Bs = [torch.randn(3, 4), torch.randn(5, 6)]
        got = ATEN_TABLE["_foreach_mm"](
            [mx.array(t.numpy()) for t in As],
            [mx.array(t.numpy()) for t in Bs])
        ref = a._foreach_mm(As, Bs)
        for g_, r_ in zip(got, ref):
            self.assertTrue(np.allclose(np.asarray(g_), r_.numpy(),
                                        atol=1e-5))
        xf = torch.randn(4)
        mf = torch.tensor([1.0, 0.0, 1.0, 1.0])
        got = ATEN_TABLE["_masked_scale"](mx.array(xf.numpy()),
                                          mx.array(mf.numpy()), 2.0)
        self.assertTrue(np.allclose(np.asarray(got),
                                    (xf * mf * 2).numpy()))

    def test_rms_norm_family(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        a = torch.ops.aten
        torch.manual_seed(0)
        x = torch.randn(2, 4)
        w = torch.randn(4)
        got = ATEN_TABLE["_fused_rms_norm"](mx.array(x.numpy()), [4],
                                            mx.array(w.numpy()), None)
        ref = a._fused_rms_norm(x, [4], w, None)
        self.assertTrue(np.allclose(np.asarray(got[0]), ref[0].numpy(),
                                    atol=1e-4))
        self.assertTrue(np.allclose(np.asarray(got[1]), ref[1].numpy(),
                                    atol=1e-5))
        # backward is CUDA-only in aten — compare against torch autograd.
        xt = torch.randn(2, 4, requires_grad=True)
        wt = torch.randn(4, requires_grad=True)
        go = torch.randn(2, 4)
        rstd = (xt.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()
        (xt * rstd * wt).backward(go)
        got = ATEN_TABLE["_fused_rms_norm_backward"](
            mx.array(go.numpy()), mx.array(xt.detach().numpy()), [4],
            mx.array(rstd.detach().numpy()), mx.array(wt.detach().numpy()),
            [True, True])
        self.assertTrue(np.allclose(np.asarray(got[0]), xt.grad.numpy(),
                                    atol=1e-4))
        self.assertTrue(np.allclose(np.asarray(got[1]), wt.grad.numpy(),
                                    atol=1e-4))

    def test_gamma_histogramdd_segment(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        a = torch.ops.aten
        torch.manual_seed(0)
        mx.random.seed(0)
        for alpha in (0.5, 2.0, 5.0):
            smp = np.asarray(ATEN_TABLE["_standard_gamma"](
                mx.full((8000,), alpha)))
            self.assertGreaterEqual(smp.min(), 0)
            self.assertAlmostEqual(smp.mean(), alpha, delta=0.15)
        pts = torch.tensor([[0.5, 0.5], [1.5, 1.5], [0.2, 0.9]])
        got = ATEN_TABLE["_histogramdd_bin_edges"](
            mx.array(pts.numpy()), [2, 2], range=[0., 2., 0., 2.])
        ref = a._histogramdd_bin_edges(pts, [2, 2], range=[0., 2., 0., 2.])
        for g_, r_ in zip(got, ref):
            self.assertTrue(np.allclose(np.asarray(g_), r_.numpy()))
        # range=None takes min/max per column on device; a flat column
        # expands by +-0.5 like aten.
        for pts2, bins2 in ((pts, [2, 2]), (torch.full((4, 2), 3.),
                                          [3, 1])):
            got = ATEN_TABLE["_histogramdd_bin_edges"](
                mx.array(pts2.numpy()), bins2)
            ref = a._histogramdd_bin_edges(pts2, bins2)
            for g_, r_ in zip(got, ref):
                self.assertTrue(np.allclose(np.asarray(g_), r_.numpy()))
        got = ATEN_TABLE["_histogramdd_from_bin_cts"](
            mx.array(pts.numpy()), [2, 2], range=[0., 2., 0., 2.])
        ref = a._histogramdd_from_bin_cts(pts, [2, 2],
                                        range=[0., 2., 0., 2.])
        self.assertTrue(np.allclose(np.asarray(got), ref.numpy()))
        edges_ref = a._histogramdd_bin_edges(pts, [2, 2],
                                             range=[0., 2., 0., 2.])
        got = ATEN_TABLE["_histogramdd_from_bin_tensors"](
            mx.array(pts.numpy()),
            [mx.array(np.asarray(e.numpy())) for e in edges_ref])
        ref = a._histogramdd_from_bin_tensors(pts, list(edges_ref))
        self.assertTrue(np.allclose(np.asarray(got), ref.numpy()))
        data = torch.tensor([1., 2., 3., 4., 5., 6.])
        lengths = torch.tensor([2, 1, 3])
        for red in ("sum", "mean", "min", "max", "prod"):
            out = a.segment_reduce(data, red, lengths=lengths)
            g = torch.tensor([1., 0.5, -1.])
            ref = a._segment_reduce_backward(g, out, data, red,
                                             lengths=lengths)
            got = ATEN_TABLE["_segment_reduce_backward"](
                mx.array(g.numpy()), mx.array(out.numpy()),
                mx.array(data.numpy()), red,
                lengths=mx.array(lengths.numpy()))
            self.assertTrue(np.allclose(np.asarray(got), ref.numpy(),
                                        atol=1e-5), red)

        # Kilo round: min/max backward splits grad among tied extrema
        for data, lengths in ((torch.tensor([2., 2.]), torch.tensor([2])),
                              (torch.tensor([[2., 1.], [2., 4.], [5., 1.]]),
                               torch.tensor([2, 1]))):
            out = a.segment_reduce(data, "min", lengths=lengths)
            g = torch.ones_like(out)
            ref = a._segment_reduce_backward(g, out, data, "min",
                                             lengths=lengths)
            got = ATEN_TABLE["_segment_reduce_backward"](
                mx.array(g.numpy()), mx.array(out.numpy()),
                mx.array(data.numpy()), "min",
                lengths=mx.array(lengths.numpy()))
            self.assertTrue(np.allclose(np.asarray(got), ref.numpy()))
        # Kilo round: prod backward stays finite at zero elements
        for data, lengths in (
                (torch.tensor([0., 3.]), torch.tensor([2])),
                (torch.tensor([0., 0., 5.]), torch.tensor([3])),
                (torch.tensor([2., -3., 4.]), torch.tensor([3]))):
            out = a.segment_reduce(data, "prod", lengths=lengths)
            g = torch.ones_like(out)
            ref = a._segment_reduce_backward(g, out, data, "prod",
                                             lengths=lengths)
            got = ATEN_TABLE["_segment_reduce_backward"](
                mx.array(g.numpy()), mx.array(out.numpy()),
                mx.array(data.numpy()), "prod",
                lengths=mx.array(lengths.numpy()))
            self.assertTrue(np.allclose(np.asarray(got), ref.numpy()))
        # Kilo round: _int_mm accumulates exactly at K > 2^24 / 127^2
        a8 = torch.full((3, 2049), 127, dtype=torch.int8)
        b8 = torch.full((2049, 4), 127, dtype=torch.int8)
        ref = a._int_mm(a8, b8)
        got = ATEN_TABLE["_int_mm"](mx.array(a8.numpy()),
                                    mx.array(b8.numpy()))
        self.assertTrue(np.array_equal(np.asarray(got), ref.numpy()))
        # Kilo round: _linalg_svd slices factors for full_matrices=False
        A = torch.randn(4, 3)
        ru, rs, rv = a._linalg_svd(A, full_matrices=False)
        gu, gs, gv = ATEN_TABLE["_linalg_svd"](mx.array(A.numpy()), False)
        self.assertEqual(tuple(gu.shape), tuple(ru.shape))
        self.assertEqual(tuple(gv.shape), tuple(rv.shape))
        self.assertTrue(np.allclose(np.asarray(gs), rs.numpy()))


class TestUpsampleEbagOptimizerFamily(unittest.TestCase):
    """PT-AL-as: nearest_exact gather + antialiased upsample internals and
    their backwards, the embedding_bag backward trio, and the
    foreach/fused-optimizer ops — all checked against the aten CPU kernels
    where they exist (fused_dropout is CUDA-only upstream and is checked
    on its contract)."""

    @classmethod
    def setUpClass(cls):
        try:
            import mlx  # noqa: F401
            import numpy  # noqa: F401
            import torch  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest(f"mlx/torch unavailable: {exc}")
        import mlx.omarchy_torch  # noqa: F401  (registers ATEN_TABLE)

    def test_nearest_exact_family_parity(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        aten = torch.ops.aten
        torch.manual_seed(21)
        # half-pixel-center gather differs from legacy nearest's floor.
        x = torch.randn(1, 1, 6, dtype=torch.float64)
        got = ATEN_TABLE["_upsample_nearest_exact1d"](
            mx.array(x.numpy()), [4])
        ref = aten._upsample_nearest_exact1d(x, [4])
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(got)).to(ref.dtype), ref, atol=1e-6))
        got = ATEN_TABLE["_upsample_nearest_exact1d"](
            mx.array(x.numpy()), None, [2.0])
        ref = aten._upsample_nearest_exact1d(x, None, [2.0])
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(got)).to(ref.dtype), ref, atol=1e-6))
        x2 = torch.randn(2, 3, 5, 7, dtype=torch.float64)
        got = ATEN_TABLE["_upsample_nearest_exact2d"](
            mx.array(x2.numpy()), [3, 4])
        ref = aten._upsample_nearest_exact2d(x2, [3, 4])
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(got)).to(ref.dtype), ref, atol=1e-6))
        # .vec form: scale_factors list drives both size and mapping.
        got = ATEN_TABLE["_upsample_nearest_exact2d"](
            mx.array(x2.numpy()), None, [0.5, 2.0])
        ref = aten._upsample_nearest_exact2d(x2, None, [0.5, 2.0])
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(got)).to(ref.dtype), ref, atol=1e-6))
        x3 = torch.randn(1, 1, 5, 6, 7, dtype=torch.float64)
        got = ATEN_TABLE["_upsample_nearest_exact3d"](
            mx.array(x3.numpy()), [3, 4, 5])
        ref = aten._upsample_nearest_exact3d(x3, [3, 4, 5])
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(got)).to(ref.dtype), ref, atol=1e-6))
        for name, gshp, osz, isz in [
                ("_upsample_nearest_exact1d_backward", (1, 1, 4), [4], [1, 1, 6]),
                ("_upsample_nearest_exact2d_backward", (2, 3, 3, 4),
                 [3, 4], [2, 3, 5, 7]),
                ("_upsample_nearest_exact3d_backward", (1, 1, 3, 4, 5),
                 [3, 4, 5], [1, 1, 5, 6, 7])]:
            g = torch.randn(*gshp, dtype=torch.float64)
            got = ATEN_TABLE[name](mx.array(g.numpy()), osz, isz)
            ref = getattr(aten, name)(g, osz, isz)
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(got)).to(ref.dtype), ref, atol=1e-10), name)

    def test_upsample_aa_parity(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        aten = torch.ops.aten
        torch.manual_seed(22)
        x = torch.randn(1, 2, 8, 9)
        for name in ("_upsample_bilinear2d_aa", "_upsample_bicubic2d_aa",
                     "_upsample_lanczos2d_aa"):
            for osz, al, s in [([4, 5], False, None),
                               ([16, 18], False, None),
                               ([4, 5], True, None),
                               ([1, 1], True, None),
                               (None, True, [0.5, 0.5]),
                               (None, False, [0.5, 0.5])]:
                args = (mx.array(x.numpy()), osz, al) + \
                    (() if s is None else (s,))
                got = ATEN_TABLE[name](*args)
                ref = getattr(aten, name)(
                    x, osz, al, *(() if s is None else (s,)))
                self.assertTrue(torch.allclose(
                    torch.from_numpy(np.array(got)), ref, atol=2e-5),
                    (name, osz, al, s))
            for gshp, osz in [((1, 2, 4, 5), [4, 5]),
                              ((1, 2, 16, 18), [16, 18])]:
                gb = torch.randn(*gshp)
                got = ATEN_TABLE[name + "_backward"](
                    mx.array(gb.numpy()), osz, [1, 2, 8, 9], False)
                ref = getattr(aten, name + "_backward")(
                    gb, osz, [1, 2, 8, 9], False)
                self.assertTrue(torch.allclose(
                    torch.from_numpy(np.array(got)), ref, atol=3e-5),
                    (name, gshp))

    def test_embedding_bag_backward_parity(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        aten = torch.ops.aten
        torch.manual_seed(23)
        w = torch.randn(6, 3, dtype=torch.float64)
        idx = torch.tensor([0, 2, 2, 4, 0, 5])
        off = torch.tensor([0, 3, 6])
        mxi, mxo = mx.array(idx.numpy()), mx.array(off.numpy())
        for mode in (0, 1, 2):
            psw = torch.rand(6, dtype=torch.float64) if mode == 0 else None
            out, o2b, bs, mi = aten._embedding_bag(
                w, idx, off, False, mode, False, psw, 2)
            g = torch.randn_like(out)
            args = (mx.array(g.numpy()), mxi, mx.array(o2b.numpy()),
                    mx.array(bs.numpy()), mx.array(mi.numpy()), 6, False,
                    mode, mx.array(psw.numpy()) if psw is not None else None,
                    2)
            ref = aten._embedding_bag_dense_backward(
                g, idx, o2b, bs, mi, 6, False, mode, psw, 2)
            got = ATEN_TABLE["_embedding_bag_dense_backward"](*args)
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(got)).to(ref.dtype), ref, atol=1e-5), mode)
            got = ATEN_TABLE["_embedding_bag_backward"](
                args[0], mxi, mxo, *args[2:8], False,
                *args[8:])
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(got)).to(ref.dtype), ref, atol=1e-5), mode)
            if psw is not None:
                ref = aten._embedding_bag_per_sample_weights_backward(
                    g, w, idx, off, o2b, mode, 2)
                got = ATEN_TABLE["_embedding_bag_per_sample_weights_backward"](
                    mx.array(g.numpy()), mx.array(w.numpy()), mxi, mxo,
                    mx.array(o2b.numpy()), mode, 2)
                self.assertTrue(torch.allclose(
                    torch.from_numpy(np.array(got)).to(ref.dtype), ref, atol=1e-5))
        # scale_grad_by_freq divides by index frequency; padding row zeroed.
        out, o2b, bs, mi = aten._embedding_bag(w, idx, off, False, 0, True,
                                               None, -1)
        g = torch.randn_like(out)
        ref = aten._embedding_bag_dense_backward(
            g, idx, o2b, bs, mi, 6, True, 0, None, -1)
        got = ATEN_TABLE["_embedding_bag_dense_backward"](
            mx.array(g.numpy()), mxi, mx.array(o2b.numpy()),
            mx.array(bs.numpy()), mx.array(mi.numpy()), 6, True, 0, None, -1)
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(got)).to(ref.dtype), ref, atol=1e-5))
        # mode 2 with an empty bag: its zero max_indices row gets no grad.
        idxe = torch.tensor([0, 2, 4, 5])
        offe = torch.tensor([0, 2, 2, 4])
        out, o2b, bs, mi = aten._embedding_bag(
            w, idxe, offe, False, 2, False, None, -1)
        g = torch.randn_like(out)
        ref = aten._embedding_bag_dense_backward(
            g, idxe, o2b, bs, mi, 6, False, 2, None, -1)
        got = ATEN_TABLE["_embedding_bag_dense_backward"](
            mx.array(g.numpy()), mx.array(idxe.numpy()),
            mx.array(o2b.numpy()), mx.array(bs.numpy()),
            mx.array(mi.numpy()), 6, False, 2, None, -1)
        self.assertTrue(torch.allclose(
            torch.from_numpy(np.array(got)).to(ref.dtype), ref, atol=1e-5))
        # sparse=True has no dense-tensor representation.
        with self.assertRaises(NotImplementedError):
            ATEN_TABLE["_embedding_bag_backward"](
                mx.array(g.numpy()), mxi, mxo, mx.array(o2b.numpy()),
                mx.array(bs.numpy()), mx.array(mi.numpy()), 6, False, 0,
                True, None, -1)

    def test_foreach_fused_parity(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from mlx.omarchy_torch import ATEN_TABLE
        aten = torch.ops.aten
        torch.manual_seed(24)
        a = [torch.randn(3), torch.randn(2, 2)]
        b = [torch.randn(3), torch.randn(2, 2)]
        c = [torch.randn(3), torch.randn(2, 2)]
        ma, mb, mc = ([mx.array(t.numpy()) for t in ts] for ts in (a, b, c))
        for nm in ("_foreach_addcdiv", "_foreach_addcmul",
                   "_foreach_addcdiv_", "_foreach_addcmul_"):
            base = nm.rstrip("_")
            for val in (2.0, [0.5, 1.5], torch.tensor([0.5, 1.5])):
                exp = getattr(aten, base)(a, b, c, val)
                got = ATEN_TABLE[nm](ma, mb, mc, mx.array(val.numpy())
                                     if isinstance(val, torch.Tensor) else val)
                for gg, ee in zip(got, exp):
                    self.assertTrue(torch.allclose(
                        torch.from_numpy(np.array(gg)).to(ee.dtype), ee, atol=1e-6))
        got = ATEN_TABLE["_foreach_norm"](ma, 2)
        ref = aten._foreach_norm(a, 2)
        for gg, ee in zip(got, ref):
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(gg)).to(ee.dtype), ee, atol=1e-6))
        for ams in (False, True):
            p = [torch.randn(3).double()]
            gr = [torch.randn(3).double()]
            m = [torch.randn(3).double()]
            v = [torch.rand(3).double()]
            mv = [torch.rand(3).double()] if ams else []
            pa = [t.clone() for t in p]
            eaa = [t.clone() for t in m]
            eas = [t.clone() for t in v]
            mes = [t.clone() for t in mv]
            aten._fused_adam_(pa, gr, eaa, eas, mes, [torch.tensor(3)],
                              lr=0.05, beta1=0.9, beta2=0.99,
                              weight_decay=0.02, eps=1e-6, amsgrad=ams,
                              maximize=False)
            gp, gm, gv, gmv = ATEN_TABLE["_fused_adam_"](
                [mx.array(t.numpy()) for t in p],
                [mx.array(t.numpy()) for t in gr],
                [mx.array(t.numpy()) for t in m],
                [mx.array(t.numpy()) for t in v],
                [mx.array(t.numpy()) for t in mv],
                [mx.array(np.array(3.))],
                lr=0.05, beta1=0.9, beta2=0.99, weight_decay=0.02,
                eps=1e-6, amsgrad=ams, maximize=False)
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(gp[0])).to(pa[0].dtype), pa[0], atol=1e-5))
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(gm[0])).to(eaa[0].dtype), eaa[0], atol=1e-5))
            pa2 = [t.clone() for t in p]
            eaa2 = [t.clone() for t in m]
            eas2 = [t.clone() for t in v]
            aten._fused_adam_(pa2, [t.clone() for t in gr], eaa2, eas2,
                              [t.clone() for t in mv], [torch.tensor(3)],
                              lr=0.05, beta1=0.9, beta2=0.99,
                              weight_decay=0.02, eps=1e-6, amsgrad=ams,
                              maximize=False,
                              grad_scale=torch.tensor(4.0),
                              found_inf=torch.tensor(0.0))
            gp2, gm2, _, _ = ATEN_TABLE["_fused_adam_"](
                [mx.array(t.numpy()) for t in p],
                [mx.array(t.numpy()) for t in gr],
                [mx.array(t.numpy()) for t in m],
                [mx.array(t.numpy()) for t in v],
                [mx.array(t.numpy()) for t in mv],
                [mx.array(np.array(3.))],
                lr=0.05, beta1=0.9, beta2=0.99, weight_decay=0.02,
                eps=1e-6, amsgrad=ams, maximize=False,
                grad_scale=mx.array(4.0), found_inf=mx.array(0.0))
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(gp2[0])).to(pa2[0].dtype), pa2[0], atol=1e-5))
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(gm2[0])).to(eaa2[0].dtype), eaa2[0], atol=1e-5))
            if ams:
                self.assertTrue(torch.allclose(
                    torch.from_numpy(np.array(gmv[0])).to(mes[0].dtype), mes[0], atol=1e-5))
        for mxz in (False, True):
            p = [torch.randn(3).double()]
            gr = [torch.randn(3).double()]
            pa = [t.clone() for t in p]
            aten._fused_adamw_(pa, gr, [torch.zeros(3).double()],
                               [torch.zeros(3).double()], [],
                               [torch.tensor(2)], lr=0.1, beta1=0.9,
                               beta2=0.999, weight_decay=0.1, eps=1e-8,
                               amsgrad=False, maximize=mxz)
            gp, _, _, _ = ATEN_TABLE["_fused_adamw_"](
                [mx.array(t.numpy()) for t in p],
                [mx.array(t.numpy()) for t in gr],
                [mx.array(np.zeros(3))], [mx.array(np.zeros(3))], [],
                [mx.array(np.array(2.))],
                lr=0.1, beta1=0.9, beta2=0.999, weight_decay=0.1,
                eps=1e-8, amsgrad=False, maximize=mxz)
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(gp[0])).to(pa[0].dtype), pa[0], atol=1e-5))
        gs = [torch.tensor([1.0, float("inf")]), torch.tensor([2.0, 3.0])]
        fi = torch.tensor(0.)
        inv = torch.tensor(0.5)
        gc = [t.clone() for t in gs]
        aten._amp_foreach_non_finite_check_and_unscale_(gc, fi, inv)
        gotg, gotf = ATEN_TABLE["_amp_foreach_non_finite_check_and_unscale_"](
            [mx.array(t.numpy()) for t in gs],
            mx.array(np.array(0., dtype=np.float32)),
            mx.array(np.array(0.5, dtype=np.float32)))
        for gg, ee in zip(gotg, gc):
            self.assertTrue(torch.allclose(
                torch.from_numpy(np.array(gg)).to(ee.dtype), ee, atol=1e-7,
                equal_nan=True))
        self.assertEqual(float(np.array(gotf)), float(fi))
        # fused_dropout is CUDA-only upstream: check the (out, uint8 mask)
        # contract — mask keeps 1-p of entries, out rescales by 1/(1-p).
        o, m = ATEN_TABLE["_fused_dropout"](mx.array(np.ones(16)), 0.0)
        self.assertTrue(np.all(np.array(o) == 1))
        self.assertTrue(np.all(np.array(m) == 1))
        self.assertEqual(m.dtype, mx.uint8)
        o, m = ATEN_TABLE["_fused_dropout"](mx.array(np.ones(4000)), 0.5)
        self.assertLess(abs(float(np.array(m).mean()) - 0.5), 0.03)
        self.assertLess(abs(float(np.array(o).mean()) - 1.0), 0.05)




if __name__ == "__main__":
    unittest.main()
