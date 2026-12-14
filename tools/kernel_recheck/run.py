"""Kernel recheck runner.

Dev box (no mlx import):
    python3 -m tools.kernel_recheck.run --reference-only [--kernel NAME]
Builds inputs, runs the NumPy references, prints one DRYRUN line per kernel.

GPU host (jw16, under the wheel python):
    python3 -m tools.kernel_recheck.run --gpu [--kernel NAME]
Runs every kernel in its own subprocess (`--single NAME`), classifies the
outcome, prints `KERNEL <name> STATUS pass|fail|refused <first error line>
maxdiff <x>` and exits nonzero if any kernel produced a wrong value.

Status classes:
  pass      dispatched and within the pre-declared tolerance of the reference
  refused   the translator's named refusal ("unsupported" / "[omarchy]")
  fail      crash (process abort / Vulkan / GLSL compile failure) or timeout
  wrong     dispatched but outside tolerance (worst class; forces exit 3)
"""
import argparse
import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import defs

# A per-process fresh translation cache: pip-built wheels bake the fallback
# translator SHA ("unknown"), so every wheel shares one ~/.cache translation
# identity and a GPU run can silently serve GLSL translated by an OLDER
# wheel — the 2026-10-08 recheck measured stale pre-fix shaders as
# "compile failures" until a fresh cache exposed the difference. The env
# var still wins when the caller sets one deliberately.


def source_text(spec):
    path = Path(__file__).parent / "sources" / defs.UPSTREAM[spec["name"]]
    text = path.read_text()
    fmt = spec.get("source_format")
    if fmt:
        text = text.format(**fmt)
    return text


def build_inputs(spec):
    arrays = spec["builder"]()
    names = spec["inputs"]
    return {n: arrays[n] for n in names}


# Upstream's own bar for these fp32 kernels is relative-L2 <= 1e-5:
# `k3_cbq.py` __main__ self-test, HF avlp12/Kimi-K3-Alis-MLX-Dynamic-2.10bpw
# ("fp32 기대 ≤1e-5"). Kernels declared atomic_outputs=True accumulate
# through fp32 atomics, so a few near-cancellation elements can exceed any
# per-element relative bound while the aggregate is accurate (~3e-8 rel-L2,
# measured bit-identically on T8103 and G13C). Those outputs are judged at
# upstream's bar and the per-element figure is reported as information.
ATOMIC_REL_L2_BAR = 1e-5


def check(name, spec, inputs, refs, outs_np):
    """Compare kernel outputs against references; returns (ok, maxdiff, detail)."""
    # zip would truncate at the shortest list and score a short kernel "pass"
    # with some references never compared
    if not (len(refs) == len(outs_np) == len(spec["tol"])):
        return False, float("nan"), (f"output count refs={len(refs)} "
                                     f"outs={len(outs_np)} tol={len(spec['tol'])}")
    worst = 0.0
    infos = []
    for i, (ref, out, tol) in enumerate(zip(refs, outs_np, spec["tol"])):
        out = np.asarray(out)
        if ref.shape != out.shape:
            return False, float("nan"), f"shape {list(out.shape)} != ref {list(ref.shape)}"
        if tol[0] == "exact":
            bad = ~np.isclose(out.astype(np.float64), ref.astype(np.float64),
                              rtol=0, atol=0, equal_nan=True)
            diff = float(np.max(np.abs(out.astype(np.float64) - ref.astype(np.float64)))) if out.size else 0.0
        else:
            rtol = tol[1]
            atol = tol[2] if len(tol) > 2 else 0.0
            with np.errstate(invalid="ignore"):
                err = np.abs(out.astype(np.float64) - ref)
            bad = ~np.isclose(out.astype(np.float64), ref.astype(np.float64),
                              rtol=rtol, atol=atol, equal_nan=True)
            diff = float(np.max(err / np.maximum(np.abs(ref), 1e-300))) if out.size else 0.0
        worst = max(worst, diff if diff == diff else 1e308)
        if bad.any():
            j = int(np.argmax(np.abs(out.astype(np.float64) - ref)))
            detail = (f"out[{i}] bad {int(bad.sum())}/{bad.size} at "
                      f"{np.unravel_index(j, out.shape)}: got {out.flat[j]!r} "
                      f"want {ref.flat[j]!r}")
            if spec.get("atomic_outputs"):
                ref64 = ref.astype(np.float64)
                denom = float(np.linalg.norm(ref64))
                rel_l2 = (float(np.linalg.norm(out.astype(np.float64) - ref64) / denom)
                          if denom else float("inf"))
                bar = f"rel-L2 {rel_l2:.4g} vs upstream fp32 bar {ATOMIC_REL_L2_BAR:g}"
                if not rel_l2 <= ATOMIC_REL_L2_BAR:
                    return False, worst, f"out[{i}] {bar}; per-element info: {detail}"
                infos.append(f"out[{i}] {bar}; per-element info: {detail}")
                continue
            return False, worst, detail
    return True, worst, " | ".join(infos)


# ---------------------------------------------------------------- dry run
def reference_only(only=None):
    ok = True
    for spec in defs.SPECS:
        name = spec["name"]
        if only and name != only:
            continue
        inputs = build_inputs(spec)
        try:
            refs = spec["ref"](inputs)
        except Exception as error:  # noqa: BLE001
            print(f"KERNEL {name} dryrun ref-error {type(error).__name__}: {error}")
            ok = False
            continue
        shapes = ";".join("x".join(map(str, r.shape)) for r in refs)
        kinds = ";".join(("int" if r.dtype.kind in "ui" else "f64") for r in refs)
        bad_shape = any(list(r.shape) != list(s) for r, s in zip(refs, spec["out_shapes"]))
        status = "ref-badshape" if bad_shape else "ref-ok"
        # +-inf is a legitimate reference value (mask kernels); NaN is not
        finite = all(not np.isnan(r.astype(np.float64)).any() for r in refs
                     if r.dtype.kind == "f")
        if bad_shape or not finite:
            status = "ref-bad"
            ok = False
        print(f"KERNEL {name} dryrun {status} predict={defs.PREDICT[name]} "
              f"outs=({shapes}) kinds=({kinds}) maxdiff 0")
    return 0 if ok else 1


# ---------------------------------------------------------------- gpu child
def single(name):
    """One kernel on the GPU. Prints 'RESULT <status> maxdiff <x> <detail>'
    as the LAST stdout line; exit 0 pass, 3 wrong, 1 anything else.
    Exceptions print a one-line 'CHILDERR: [Type] message' so the parent can
    classify translator refusals without scraping tracebacks."""
    try:
        return _single(name)
    except SystemExit:
        raise
    except BaseException as error:  # noqa: BLE001 - the parent classifies
        text = str(error).strip()
        joined = " | ".join(text.splitlines()) if text else type(error).__name__
        print(f"CHILDERR: [{type(error).__name__}] {joined[:900]}")
        return 1


def _single(name):
    import mlx.core as mx  # deferred: not needed for --reference-only

    spec = defs.get_spec(name)
    inputs = build_inputs(spec)

    kwargs = {}
    if spec.get("header"):
        kwargs["header"] = (Path(__file__).parent / "sources" / spec["header"]).read_text()
    if spec.get("atomic_outputs"):
        kwargs["atomic_outputs"] = True
    if spec.get("ensure_row_contiguous") is False:
        kwargs["ensure_row_contiguous"] = False

    kernel = mx.fast.metal_kernel(
        name=name,
        input_names=list(spec["inputs"]),
        output_names=list(spec["outputs"]),
        source=source_text(spec),
        **kwargs,
    )

    dtypes = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16,
              "uint32": mx.uint32, "int32": mx.int32, "uint8": mx.uint8,
              "uint16": mx.uint16, "int8": mx.int8}
    mx_arrays = []
    for n, dt_name in zip(spec["inputs"], defs.IN_DTYPES[name]):
        a = inputs[n]
        if dt_name == "bfloat16":
            a32 = np.ascontiguousarray(a, dtype=np.float32)
            mx_arrays.append(mx.array(a32).astype(mx.bfloat16))
        else:
            mx_arrays.append(mx.array(a))
    template = []
    for key, value in spec.get("template", []):
        template.append((key, dtypes[value] if isinstance(value, str) and value in dtypes else value))

    call_kwargs = dict(
        inputs=mx_arrays,
        template=template,
        grid=spec["grid"],
        threadgroup=spec["threadgroup"],
        output_shapes=[tuple(s) for s in spec["out_shapes"]],
        output_dtypes=[dtypes[d] for d in spec["out_dtypes"]],
        stream=mx.gpu,
    )
    if spec.get("init_value") is not None:
        call_kwargs["init_value"] = spec["init_value"]

    outs = kernel(**call_kwargs)
    for o in outs:
        mx.eval(o)

    refs = spec["ref"](inputs)
    outs_np = [np.array(o.astype(mx.float32)) if o.dtype == mx.bfloat16
               else np.array(o) for o in outs]
    dump_dir = os.environ.get("KERNEL_RECHECK_DUMP_DIR")
    if dump_dir:
        Path(dump_dir).mkdir(parents=True, exist_ok=True)
        for i, o in enumerate(outs_np):
            np.save(Path(dump_dir) / f"{name}.out{i}.npy", o)
    ok, worst, detail = check(name, spec, inputs, refs, outs_np)
    if ok:
        tail = f" {detail}" if detail else ""
        print(f"RESULT pass maxdiff {worst:.6g}{tail}")
        return 0
    print(f"RESULT wrong maxdiff {worst:.6g} {detail}")
    return 3


# ---------------------------------------------------------------- gpu parent
def _provenance():
    """Print which wheel produced this run. The 2026-11-13 receipt fixed
    kda_glue_pre/post but a later report replayed the exact pre-fix counts:
    nothing in the KERNEL rows named the library, so a stale wheel read as
    a current result. The PROVENANCE line makes the wheel identity part of
    every receipt."""
    spec = importlib.util.find_spec("mlx")
    dirs = []
    if spec:
        if spec.origin:
            dirs = [Path(spec.origin).parent]
        elif spec.submodule_search_locations:
            # Namespace package: locations arrive in sys.path order and any
            # of them may hold lib/, so search each in order.
            dirs = [Path(p) for p in spec.submodule_search_locations]
    pkgdir = dirs[0] if dirs else None
    so = None
    for cand in dirs:
        libdir = cand / "lib"
        if not libdir.is_dir():
            continue
        for pattern in ("libmlx.so", "libmlx*.so", "libmlx*.dylib"):
            found = sorted(libdir.glob(pattern))
            if found:
                so = found[0]
                pkgdir = cand
                break
        if so:
            break
    if so:
        sha = hashlib.sha256(so.read_bytes()).hexdigest()
        lib = str(so)
    else:
        sha, lib = "missing", "missing"
    print(f"PROVENANCE mlx_dir={pkgdir if pkgdir else 'missing'} "
          f"libmlx={lib} libmlx_sha256={sha} "
          f"translator_source_sha={os.environ.get('MLX_OMARCHY_TRANSLATOR_SOURCE_SHA', 'unset')} "
          f"spirv_cache={os.environ.get('MLX_OMARCHY_SPIRV_CACHE', 'unset')}")


def gpu(only=None, timeout=180):
    _provenance()
    rows = []
    any_wrong = False
    stderr_dir = Path(os.environ.get("KERNEL_RECHECK_STDERR", "stderr"))
    stderr_dir.mkdir(parents=True, exist_ok=True)
    for spec in defs.SPECS:
        name = spec["name"]
        if only and name != only:
            continue
        start = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "tools.kernel_recheck.run", "--single", name],
                capture_output=True, text=True, timeout=timeout)
            rc, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as expired:
            rc = None
            out = expired.stdout or ""
            err = (expired.stderr or "") + f"\n[timeout after {timeout}s]"
        (stderr_dir / f"{name}.stderr").write_text(
            f"# rc={rc}\n--- stdout ---\n{out}\n--- stderr ---\n{err}")
        elapsed = time.time() - start
        predict = defs.PREDICT[name]
        result_line = next((l for l in out.splitlines() if l.startswith("RESULT")), "")
        child_line = next((l for l in out.splitlines() if l.startswith("CHILDERR: ")), "")
        if rc == 0 and result_line:
            status = "pass"
            maxdiff = result_line.split()[3] if len(result_line.split()) > 3 else "n/a"
            first = result_line.split(" ", 4)[-1] if len(result_line.split()) > 4 else ""
        elif rc == 3 and result_line:
            status = "wrong"
            maxdiff = result_line.split()[3] if len(result_line.split()) > 3 else "n/a"
            first = result_line.split(" ", 4)[-1] if len(result_line.split()) > 4 else ""
        else:
            text = (child_line or err or out).strip()
            first = text.splitlines()[0] if text else f"exit {rc}"
            if child_line.startswith("CHILDERR: [omarchy]") or "unsupported" in (child_line or err):
                status = "refused"
            else:
                status = "fail"
            first = first[:200]
            maxdiff = "n/a"
        rows.append((name, status, predict))
        if status == "wrong":
            any_wrong = True
        tail = first
        print(f"KERNEL {name} {status} {tail} maxdiff {maxdiff} [{elapsed:.1f}s] "
              f"predict={predict}")
    if not rows:  # e.g. a typo'd --kernel filter: nothing ran is never "ok"
        print("SUMMARY pass=0 wrong=0 refused=0 fail=0 total=0 prediction_hits=0 "
              "no kernels matched --kernel filter; nothing ran")
        return 1
    passed = sum(1 for r in rows if r[1] == "pass")
    wrong = sum(1 for r in rows if r[1] == "wrong")
    refused = sum(1 for r in rows if r[1] == "refused")
    failed = sum(1 for r in rows if r[1] == "fail")
    hits = sum(1 for n, s, p in rows if s == p or (p == "crash" and s == "fail"))
    print(f"SUMMARY pass={passed} wrong={wrong} refused={refused} fail={failed} "
          f"total={len(rows)} prediction_hits={hits}")
    return 3 if any_wrong else 0


def _fresh_spirv_cache():
    """Point MLX_OMARCHY_SPIRV_CACHE at a fresh temp dir unless the caller
    already chose one. Must run before mlx is imported."""
    if os.environ.get("MLX_OMARCHY_SPIRV_CACHE"):
        return
    os.environ["MLX_OMARCHY_SPIRV_CACHE"] = tempfile.mkdtemp(prefix="krcache-")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--single")
    parser.add_argument("--kernel")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    _fresh_spirv_cache()
    if args.single:
        sys.exit(single(args.single))
    if args.reference_only:
        sys.exit(reference_only(args.kernel))
    if args.gpu:
        sys.exit(gpu(args.kernel, args.timeout))
    parser.error("pick --reference-only, --gpu, or --single")


if __name__ == "__main__":
    main()
