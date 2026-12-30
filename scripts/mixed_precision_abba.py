#!/usr/bin/env python3
"""ABBA projection-decode benchmark for BF16, oQ3e, and STQ-4.

The benchmark measures small-batch decode through one real Qwen4 expert
projection: one token row per call. It is an operator decode measurement for
the mixed-precision routing layer, not an end-to-end model serving rate.
Fixture bytes come from pinned Hugging Face revisions; only the required
safetensors byte ranges are fetched, then cached as one small npz.

Default comparisons are BF16/oQ3e and BF16/STQ-4. Legs run A B B A per cycle
so drift lands on both arms. Quality metrics compare each quantized output
with the BF16 projection output for the same input.

Self-test (no GPU, no MLX, no network):
    python3 scripts/mixed_precision_abba.py --self-test

Exit codes: 0 measured; 1 quality or benchmark failure; 2 bad invocation;
3 provenance or runtime refusal.
"""

import argparse
import importlib.util
import json
import os
import statistics
import struct
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

SCHEMA = "mixed-precision-abba/1"
FIXTURE_VERSION = 1

BF16_REPO = "Qwen/Qwen4-35B-A3B"
BF16_REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
OQ_REPO = "mlx-community/Qwen4-35B-A3B-oQ3e-mtp"
OQ_REV = "95e250a45e26d247056b33964ccea908bc3ac1cf"
STQ_REPO = "beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw"
STQ_REV = "745622434e431d40274477276306ffb9f7295651"

ARMS = ("bf16", "oq3e", "stq4")
PROJECTIONS = {
    "gate_proj": {"in": 2048, "out": 512, "gate_half": 0},
    "up_proj": {"in": 2048, "out": 512, "gate_half": 1},
    "down_proj": {"in": 512, "out": 2048, "gate_half": None},
}
DTYPE_SIZES = {"BF16": 2, "F16": 2, "U16": 2, "U32": 4}
USER_AGENT = "omarchy-mlx-mixed-precision-abba/1"


def hf_url(repo, revision, filename):
    return f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"


def http_json(url, max_bytes=4 << 20, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise OSError(f"{url}: JSON exceeds {max_bytes} bytes")
    return json.loads(data)


def http_range(url, start, length, timeout=60):
    """Read exactly length bytes; refuse a server that ignores Range."""
    if start < 0 or length < 0:
        raise ValueError("negative byte range")
    if length == 0:
        return b""
    end = start + length - 1
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end}",
            "User-Agent": USER_AGENT,
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 206)
        if status != 206:
            raise OSError(f"{url}: server returned HTTP {status}, not a ranged response")
        data = resp.read(length + 1)
    if len(data) != length:
        raise OSError(f"{url}: ranged read got {len(data)} of {length} bytes")
    return data


class RemoteSafetensors:
    """Lazy safetensors header and ranged tensor-slice reader."""

    def __init__(self, url):
        self.url = url
        self._meta = None
        self._data_start = None

    @property
    def meta(self):
        if self._meta is None:
            first = http_range(self.url, 0, 8)
            header_len = struct.unpack("<Q", first)[0]
            if header_len <= 0 or header_len > 64 << 20:
                raise OSError(f"{self.url}: invalid safetensors header length {header_len}")
            payload = http_range(self.url, 8, header_len)
            self._meta = json.loads(payload)
            self._data_start = 8 + header_len
        return self._meta

    def info(self, key):
        try:
            return self.meta[key]
        except KeyError as exc:
            raise KeyError(f"{self.url}: missing tensor {key}") from exc

    def read_slice(self, key, start, length):
        info = self.info(key)
        off0, off1 = info["data_offsets"]
        if start < 0 or length < 0 or start + length > off1 - off0:
            raise ValueError(f"{key}: slice [{start}, {start + length}) outside tensor")
        absolute = self._data_start + off0 + start
        return http_range(self.url, absolute, length)


def product(values):
    out = 1
    for value in values:
        out *= int(value)
    return out


def plane_range(shape, itemsize, expert, row0=0, row1=None):
    """Byte range for a row block in dim 1 of an [experts, rows, ...] tensor."""
    if len(shape) < 3:
        raise ValueError(f"expected an expert plane with at least 3 dims, got {shape}")
    rows = int(shape[1])
    row1 = rows if row1 is None else int(row1)
    if not 0 <= expert < int(shape[0]) or not 0 <= row0 < row1 <= rows:
        raise ValueError(f"bad expert/row slice for shape {shape}")
    row_elems = product(shape[2:])
    start = (int(expert) * rows + int(row0)) * row_elems * itemsize
    length = (row1 - int(row0)) * row_elems * itemsize
    return start, length


def vector_range(shape, itemsize, expert):
    """Byte range for one row of an [experts, width] tensor."""
    if len(shape) != 2 or not 0 <= expert < int(shape[0]):
        raise ValueError(f"bad expert vector slice for shape {shape}")
    start = int(expert) * int(shape[1]) * itemsize
    return start, int(shape[1]) * itemsize


def array_from_bytes(data, dtype, shape):
    np_dtype = {"BF16": "<u2", "F16": "<u2", "U16": "<u2", "U32": "<u4"}[dtype]
    arr = np.frombuffer(data, dtype=np_dtype)
    if arr.size != product(shape):
        raise ValueError(f"{dtype} bytes contain {arr.size} elements, expected {product(shape)}")
    return arr.reshape(shape).copy()


def infer_affine_layout(weight_shape, scales_shape, in_features):
    """Infer bits/group_size from the authoritative packed plane shapes."""
    if len(weight_shape) != 3 or len(scales_shape) != 3:
        raise ValueError("expected [experts, out, packed] affine planes")
    if weight_shape[:2] != scales_shape[:2]:
        raise ValueError("affine weight and scale expert/output shapes differ")
    bit_items = int(weight_shape[2]) * 32
    if bit_items % int(in_features):
        raise ValueError("packed affine width is not a whole bit rate")
    bits = bit_items // int(in_features)
    groups = int(scales_shape[2])
    if groups <= 0 or int(in_features) % groups:
        raise ValueError("affine scale width does not divide input features")
    group_size = int(in_features) // groups
    return bits, group_size


def remote_opener(cache, repo, revision, filename):
    key = (repo, revision, filename)
    if key not in cache:
        cache[key] = RemoteSafetensors(hf_url(repo, revision, filename))
    return cache[key]


def load_weight_map(repo, revision):
    return http_json(hf_url(repo, revision, "model.safetensors.index.json"))["weight_map"]


def extract_projection(proj, layer, expert, remotes, indexes):
    """Extract one expert projection in all three formats as raw np arrays."""
    if proj not in PROJECTIONS:
        raise ValueError(f"unknown projection {proj}")
    spec = PROJECTIONS[proj]
    k_in, n_out = spec["in"], spec["out"]

    # BF16: HF stores gate/up fused as (E, 2 * n_out, k_in), gate first.
    if spec["gate_half"] is None:
        bf_key = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
    else:
        bf_key = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
    bf_file = indexes["bf16"][bf_key]
    bf = remote_opener(remotes, BF16_REPO, BF16_REV, bf_file)
    bf_info = bf.info(bf_key)
    bf_shape = bf_info["shape"]
    if bf_info["dtype"] != "BF16" or len(bf_shape) != 3 or bf_shape[2] != k_in:
        raise ValueError(f"unexpected BF16 shape for {proj}: {bf_info}")
    if spec["gate_half"] is None:
        expected_rows, row0, row1 = n_out, 0, n_out
    else:
        expected_rows, row0 = 2 * n_out, spec["gate_half"] * n_out
        row1 = row0 + n_out
    if bf_shape[1] != expected_rows:
        raise ValueError(f"unexpected BF16 row count for {proj}: {bf_shape}")
    start, length = plane_range(bf_shape, 2, expert, row0, row1)
    bf16_u16 = array_from_bytes(bf.read_slice(bf_key, start, length), "BF16", (n_out, k_in))

    # oQ3e: MLX affine packed planes are already (E, out, packed).
    base = f"language_model.model.layers.{layer}.mlp.switch_mlp.{proj}"
    oq = {}
    expected_oq_dtype = {"weight": "U32", "scales": "BF16", "biases": "BF16"}
    for component in ("weight", "scales", "biases"):
        key = f"{base}.{component}"
        filename = indexes["oq3e"][key]
        st = remote_opener(remotes, OQ_REPO, OQ_REV, filename)
        info = st.info(key)
        shape = info["shape"]
        if len(shape) != 3 or shape[1] != n_out:
            raise ValueError(f"unexpected oQ3e shape for {key}: {info}")
        if info["dtype"] != expected_oq_dtype[component]:
            raise ValueError(f"unexpected oQ3e dtype for {key}: {info}")
        itemsize = DTYPE_SIZES[info["dtype"]]
        start, length = plane_range(shape, itemsize, expert)
        arr_shape = tuple(shape[1:])
        oq[component] = array_from_bytes(
            st.read_slice(key, start, length), info["dtype"], arr_shape)
    bits, group_size = infer_affine_layout(
        (1, *oq["weight"].shape),
        (1, *oq["scales"].shape),
        k_in,
    )
    if oq["weight"].shape[1] * 32 != k_in * bits:
        raise ValueError(f"oQ3e packed width does not match K={k_in} at {bits} bits")
    if oq["scales"].shape != oq["biases"].shape:
        raise ValueError("oQ3e scale and bias planes differ")

    # STQ-4: the sushi safetensors layout is (E, K/16, N/16, halfwords/tile),
    # exactly the flat row-major tile order mx.fast.stq_decode consumes.
    stq_file = remote_opener(remotes, STQ_REPO, STQ_REV, f"layer-{layer}.safetensors")
    stq = {}
    stq_base = f"language_model.model.layers.{layer}.mlp.switch_mlp.{proj}"
    t_key = f"{stq_base}.trellis"
    t_info = stq_file.info(t_key)
    t_shape = t_info["shape"]
    metadata = stq_file.meta.get("__metadata__", {})
    if metadata.get("format") != "stq" or metadata.get("k") != "4":
        raise ValueError(f"expected STQ-4 metadata in {stq_file.url}, got {metadata}")
    expected_trellis = k_in * n_out * 4 // 16
    if t_info["dtype"] != "U16" or len(t_shape) != 4 or product(t_shape[1:]) != expected_trellis:
        raise ValueError(f"unexpected STQ trellis shape for {proj}: {t_info}")
    start, length = plane_range(t_shape, 2, expert)
    trellis = array_from_bytes(
        stq_file.read_slice(t_key, start, length), "U16", tuple(t_shape[1:])).reshape(-1)
    stq["trellis"] = trellis
    for component, width in (("suh", k_in), ("svh", n_out)):
        key = f"{stq_base}.{component}"
        info = stq_file.info(key)
        shape = info["shape"]
        if info["dtype"] != "F16" or shape != [256, width]:
            raise ValueError(f"unexpected STQ {component} shape for {proj}: {info}")
        start, length = vector_range(shape, 2, expert)
        stq[component] = array_from_bytes(
            stq_file.read_slice(key, start, length), "F16", (width,))

    return {
        "bf16": bf16_u16,
        "oq_weight": oq["weight"],
        "oq_scales": oq["scales"],
        "oq_biases": oq["biases"],
        "oq_bits": np.array(bits, dtype=np.int64),
        "oq_group_size": np.array(group_size, dtype=np.int64),
        "stq_trellis": stq["trellis"],
        "stq_suh": stq["suh"],
        "stq_svh": stq["svh"],
    }


def fixture_array_keys(projections):
    keys = set()
    for proj in projections:
        keys.add(f"x_{proj}")
        for suffix in (
                "bf16", "oq_weight", "oq_scales", "oq_biases", "oq_bits",
                "oq_group_size", "stq_trellis", "stq_suh", "stq_svh"):
            keys.add(f"{suffix}_{proj}")
    return keys


def fixture_metadata(layer, expert, projections, seed):
    return {
        "fixture_version": FIXTURE_VERSION,
        "bf16": {"repo": BF16_REPO, "revision": BF16_REV},
        "oq3e": {"repo": OQ_REPO, "revision": OQ_REV},
        "stq4": {"repo": STQ_REPO, "revision": STQ_REV},
        "layer": layer,
        "expert": expert,
        "projections": list(projections),
        "seed": seed,
    }


def prepare_fixture(path, layer, expert, projections, seed, refresh=False):
    """Load or build the small byte-range fixture cache."""
    path = Path(path).expanduser()
    expected = fixture_metadata(layer, expert, projections, seed)
    if path.exists() and not refresh:
        try:
            with np.load(path, allow_pickle=False) as z:
                metadata = json.loads(z["metadata"].item())
                keys = set(z.files) - {"metadata"}
                expected_keys = fixture_array_keys(projections)
                if metadata == expected and keys == expected_keys:
                    return {key: z[key].copy() for key in z.files if key != "metadata"}
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass  # corrupt or incompatible cache: rebuild it below

    remotes = {}
    indexes = {
        "bf16": load_weight_map(BF16_REPO, BF16_REV),
        "oq3e": load_weight_map(OQ_REPO, OQ_REV),
    }
    arrays = {}
    for proj_index, proj in enumerate(projections):
        spec = PROJECTIONS[proj]
        rng = np.random.default_rng(seed + layer * 1009 + expert * 131 + proj_index)
        arrays[f"x_{proj}"] = rng.normal(
            0.0, 0.75, (1, spec["in"])).astype(np.float32)
        for suffix, value in extract_projection(proj, layer, expert, remotes, indexes).items():
            arrays[f"{suffix}_{proj}"] = value
    arrays["metadata"] = np.array(json.dumps(expected, sort_keys=True))

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return arrays


def default_fixture_path(layer, expert):
    return (Path.home() / ".cache" / "omarchy-mlx" /
            f"qwen4-mixed-precision-l{layer}-e{expert}.npz")


def load_mixed_module():
    source = Path(__file__).resolve().parents[1] / "overlay/python/mlx/omarchy_mixed.py"
    if source.is_file():
        spec = importlib.util.spec_from_file_location("omarchy_mixed", source)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {source}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    from mlx import omarchy_mixed  # type: ignore
    return omarchy_mixed


def leg_plan(cycles):
    """ABBA order: one cycle is A, B, B, A."""
    return [arm for _ in range(cycles) for arm in ("A", "B", "B", "A")]


def bootstrap_mean_ci(values, iterations=10000, seed=0, alpha=0.05):
    """Percentile bootstrap CI for the mean of independent leg rates."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim != 1 or not vals.size:
        raise ValueError("bootstrap input must be a non-empty vector")
    if not np.isfinite(vals).all() or (vals <= 0).any():
        raise ValueError("bootstrap input must contain finite positive rates")
    if vals.size == 1:
        point = float(vals[0])
        return {"mean": point, "low": point, "high": point}
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, vals.size, size=(int(iterations), vals.size))
    means = vals[indices].mean(axis=1)
    low, high = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(vals.mean()), "low": float(low), "high": float(high)}


def bootstrap_ratio_ci(a_values, b_values, iterations=10000, seed=0, alpha=0.05):
    """Percentile bootstrap CI for mean(B) / mean(A) over leg rates."""
    a = np.asarray(a_values, dtype=np.float64)
    b = np.asarray(b_values, dtype=np.float64)
    if not a.size or not b.size or a.ndim != 1 or b.ndim != 1:
        raise ValueError("ratio bootstrap inputs must be non-empty vectors")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (a <= 0).any() or (b <= 0).any():
        raise ValueError("ratio bootstrap inputs must contain finite positive rates")
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, a.size, size=(int(iterations), a.size))
    ib = rng.integers(0, b.size, size=(int(iterations), b.size))
    ratios = b[ib].mean(axis=1) / a[ia].mean(axis=1)
    low, high = np.percentile(ratios, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "mean": float(b.mean() / a.mean()),
        "low": float(low),
        "high": float(high),
    }


def quality_metrics(reference, measured):
    """Numeric agreement of one quantized projection output against BF16."""
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    got = np.asarray(measured, dtype=np.float64).reshape(-1)
    if ref.shape != got.shape:
        raise ValueError("quality operands have different shapes")
    if not np.isfinite(ref).all() or not np.isfinite(got).all():
        raise ValueError("quality operands contain non-finite values")
    diff = got - ref
    denom = float(np.linalg.norm(ref))
    got_norm = float(np.linalg.norm(got))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    ref_rms = float(np.sqrt(np.mean(ref * ref)))
    if not denom or not got_norm or not ref_rms:
        raise ValueError("quality operands must be nonzero")
    cosine = float(np.dot(ref, got) / (denom * got_norm))
    return {
        "cosine": cosine,
        "rmse": rmse,
        "relative_rmse": rmse / ref_rms,
        "max_abs_error": float(np.max(np.abs(diff))),
        "argmax_equal": bool(np.argmax(ref) == np.argmax(got)),
    }


def mx_view(mx, arr, dtype):
    """Zero-copy bit-pattern conversion for uint16-backed half formats."""
    return mx.array(arr).view(dtype)


def make_runner(mx, mixed, arrays, proj, arm, layer):
    x = mx.array(arrays[f"x_{proj}"]).astype(mx.bfloat16)
    path = f"language_model.model.layers.{layer}.mlp.switch_mlp.{proj}"
    if arm == "bf16":
        weight = mx_view(mx, arrays[f"bf16_{proj}"], mx.bfloat16)
        plan = mixed.Plan(None)
        args = (weight,)
    elif arm == "oq3e":
        weight = mx.array(arrays[f"oq_weight_{proj}"])
        scales = mx_view(mx, arrays[f"oq_scales_{proj}"], mx.bfloat16)
        biases = mx_view(mx, arrays[f"oq_biases_{proj}"], mx.bfloat16)
        bits = int(arrays[f"oq_bits_{proj}"])
        group_size = int(arrays[f"oq_group_size_{proj}"])
        plan = mixed.Plan(mixed.Layout(bits, group_size))
        args = (weight, scales, biases)
    elif arm == "stq4":
        weight = mx.array(arrays[f"stq_trellis_{proj}"])
        scales = mx_view(mx, arrays[f"stq_suh_{proj}"], mx.float16)
        biases = mx_view(mx, arrays[f"stq_svh_{proj}"], mx.float16)
        plan = mixed.Plan(mixed.Layout(4, 128, "pair1-w16-v1"))
        args = (weight, scales, biases)
    else:
        raise ValueError(f"unknown arm {arm}")

    def run():
        return plan.matmul(path, x, *args)

    mx.eval(run())
    return run


def timed_leg(mx, run, tokens):
    start = time.perf_counter()
    for _ in range(tokens):
        mx_value = run()
        mx.eval(mx_value)
    elapsed = time.perf_counter() - start
    return tokens / elapsed


def as_numpy_f32(mx, value):
    mx.eval(value)
    return np.asarray(value.astype(mx.float32))


def import_provenance():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mlx_provenance import installed_provenance, provenance_line
    return installed_provenance, provenance_line


def benchmark(args):
    installed_provenance, provenance_line = import_provenance()
    prov = installed_provenance()
    if prov["verified"] != "match":
        print(f"REFUSING TO EMIT NUMBERS: provenance is {prov['verified']}: "
              f"{prov.get('mismatch')}", file=sys.stderr)
        return 3
    print(provenance_line(prov))

    import mlx.core as mx
    mixed = load_mixed_module()
    if not hasattr(mx.fast, "stq_decode"):
        print("REFUSING TO EMIT NUMBERS: this MLX build has no mx.fast.stq_decode; "
              "use a build containing PR #3048 or newer", file=sys.stderr)
        return 3
    mx.set_default_device(mx.gpu)

    fixture = prepare_fixture(
        args.fixture, args.layer, args.expert, args.projection, args.seed,
        refresh=args.refresh_fixture)
    try:
        device = mx.device_info()
    except RuntimeError:
        device = {"device_name": "unknown"}

    pairs = []
    for item in args.pairs.split(","):
        try:
            a, b = item.split(":", 1)
        except ValueError:
            print(f"bad --pairs entry {item!r}; expected arm:arm", file=sys.stderr)
            return 2
        if a not in ARMS or b not in ARMS or a == b:
            print(f"bad --pairs entry {item!r}; arms are {', '.join(ARMS)}", file=sys.stderr)
            return 2
        pairs.append((a, b))

    result = {
        "schema": SCHEMA,
        "measurement": "single-projection decode; one token row per call; not end-to-end model serving tok/s",
        "provenance": prov,
        "device": device,
        "fixture": fixture_metadata(args.layer, args.expert, args.projection, args.seed),
        "tokens_per_leg": args.tokens,
        "cycles": args.cycles,
        "bootstrap_iterations": args.bootstrap,
        "projections": {},
    }

    failures = []
    for proj in args.projection:
        quality = {}
        outputs = {}
        runners = {arm: make_runner(mx, mixed, fixture, proj, arm, args.layer) for arm in ARMS}
        for arm in ARMS:
            outputs[arm] = as_numpy_f32(mx, runners[arm]())
        ref = outputs["bf16"]
        for arm in ("oq3e", "stq4"):
            try:
                quality[arm] = quality_metrics(ref, outputs[arm])
            except ValueError as exc:
                failures.append(f"{proj}/{arm}: {exc}")

        proj_row = {"quality_vs_bf16": quality, "pairs": {}}
        for pair_index, (a_name, b_name) in enumerate(pairs):
            arm_map = {"A": a_name, "B": b_name}
            legs = []
            sequence = leg_plan(args.cycles)
            for index, label in enumerate(sequence):
                arm = arm_map[label]
                rate = timed_leg(mx, runners[arm], args.tokens)
                legs.append({
                    "index": index,
                    "label": label,
                    "arm": arm,
                    "decode_tps": round(rate, 6),
                    "tokens": args.tokens,
                })
                print(f"{proj} {a_name}/{b_name} leg {index}: {label}={arm} "
                      f"{rate:.3f} tok/s", flush=True)
            rates = {
                label: [leg["decode_tps"] for leg in legs if leg["label"] == label]
                for label in ("A", "B")
            }
            pair_row = {
                "sequence": "".join(sequence),
                "arms": {"A": a_name, "B": b_name},
                "legs": legs,
                "median_tps": {
                    label: round(statistics.median(values), 6)
                    for label, values in rates.items()
                },
                "mean_tps_bootstrap": {
                    label: bootstrap_mean_ci(
                        values, args.bootstrap, args.seed + pair_index + (label == "B"))
                    for label, values in rates.items()
                },
                "speedup_b_over_a_bootstrap": bootstrap_ratio_ci(
                    rates["A"], rates["B"], args.bootstrap, args.seed + 1000 + pair_index),
            }
            proj_row["pairs"][f"{a_name}:{b_name}"] = pair_row
            for label in ("A", "B"):
                ci = pair_row["mean_tps_bootstrap"][label]
                print(f"{proj} {arm_map[label]} mean {ci['mean']:.3f} tok/s "
                      f"95% CI [{ci['low']:.3f}, {ci['high']:.3f}] "
                      f"({len(rates[label])} legs)")
            ratio = pair_row["speedup_b_over_a_bootstrap"]
            print(f"{proj} speedup {b_name}/{a_name} {ratio['mean']:.3f}x "
                  f"95% CI [{ratio['low']:.3f}, {ratio['high']:.3f}]")
            for arm, row in quality.items():
                print(f"{proj} {arm} vs bf16 cosine {row['cosine']:.6f} "
                      f"rel_rmse {row['relative_rmse']:.4f} "
                      f"max_abs {row['max_abs_error']:.4f}")
        result["projections"][proj] = proj_row

    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        print(f"wrote {out}")
    print("result: " + json.dumps(result, sort_keys=True))
    if failures:
        print("FAIL: " + "; ".join(failures), file=sys.stderr)
        return 1
    return 0


def self_test():
    assert leg_plan(2) == ["A", "B", "B", "A", "A", "B", "B", "A"]

    shape = (4, 6, 7, 2)
    # expert 1 rows 2..4 in dim 1: row-major contiguous elements.
    start, length = plane_range(shape, 2, expert=1, row0=2, row1=4)
    assert start == (1 * 6 + 2) * 7 * 2 * 2
    assert length == 2 * 7 * 2 * 2
    start, length = vector_range((3, 5), 2, 2)
    assert (start, length) == (20, 10)

    bits, group = infer_affine_layout((256, 512, 192), (256, 512, 32), 2048)
    assert (bits, group) == (3, 64)
    bits, group = infer_affine_layout((256, 2048, 48), (256, 2048, 8), 512)
    assert (bits, group) == (3, 64)

    ci = bootstrap_mean_ci([10.0, 11.0, 12.0, 13.0], iterations=200, seed=7)
    assert ci["mean"] == 11.5 and ci["low"] <= 11.5 <= ci["high"]
    ratio = bootstrap_ratio_ci([10.0, 10.0], [20.0, 20.0], iterations=100, seed=7)
    assert ratio["mean"] == 2.0 and ratio["low"] == ratio["high"] == 2.0

    q = quality_metrics(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    assert np.isclose(q["cosine"], 1.0) and q["rmse"] == 0.0 and q["argmax_equal"]
    q = quality_metrics(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert q["cosine"] == 0.0 and not q["argmax_equal"]

    # The byte decoders preserve bit patterns, not host floating-point rounding.
    raw = struct.pack("<HH", 0x3F80, 0xC000)
    arr = array_from_bytes(raw, "BF16", (2,))
    assert arr.dtype == np.uint16 and arr.tolist() == [0x3F80, 0xC000]

    print("self-test: OK")


def main():
    if "--self-test" in sys.argv[1:]:
        self_test()
        return 0

    ap = argparse.ArgumentParser(
        description="ABBA projection-decode benchmark for BF16, oQ3e, and STQ-4.")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--expert", type=int, default=0)
    ap.add_argument("--projection", action="append", choices=sorted(PROJECTIONS),
                    help="repeatable; default all three expert projections")
    ap.add_argument("--fixture", type=Path, default=None,
                    help="npz fixture cache (default: ~/.cache/omarchy-mlx/...)")
    ap.add_argument("--refresh-fixture", action="store_true")
    ap.add_argument("--pairs", default="bf16:oq3e,bf16:stq4",
                    help="comma-separated arm pairs; arms: bf16,oq3e,stq4")
    ap.add_argument("--tokens", type=int, default=128,
                    help="pinned token rows per leg")
    ap.add_argument("--cycles", type=int, default=5,
                    help="ABBA cycles per pair; 4N legs")
    ap.add_argument("--bootstrap", type=int, default=10000,
                    help="bootstrap resamples for mean tok/s and ratio CIs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="write the full JSON result here")
    args = ap.parse_args()

    if args.projection is None:
        args.projection = list(PROJECTIONS)
    if args.fixture is None:
        args.fixture = default_fixture_path(args.layer, args.expert)
    if args.tokens < 1 or args.cycles < 1:
        ap.error("--tokens and --cycles must be positive")
    if args.bootstrap < 100:
        ap.error("--bootstrap must be at least 100")
    if not 0 <= args.layer < 40 or not 0 <= args.expert < 256:
        ap.error("Qwen4-35B-A3B has layers 0..39 and experts 0..255")
    return benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
