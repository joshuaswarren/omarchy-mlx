#!/usr/bin/env python3
"""Q-19 coverage audit: the PT-F target list (ATEN_TABLE, the aten ops the
omarchy_torch binding implements) against the torch.compile backend's
FUNC_TABLE (the ops the dynamo path can lower).

Two halves:
  - reachability: which target ops have an entry in FUNC_TABLE, so
    torch.compile can route them to the wheel instead of the CPU.
  - runtime verdict: the ops the PT-F census exercises through torch.compile
    with the mlx_vulkan backend, read from the backend's own per-node log
    (LOWERED or GLUE, or FALLBACK).

The gap table lists, once each, the target ops that are not reachable and the
reachable ones that still fall back at runtime.

Run on a GPU host with torch and the toolkit importable:
    python3 census_ptf_functable.py --out <prefix>
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx_vulkan  # the main-line dynamo backend: FUNC_TABLE and ATEN_TABLE

import torch  # noqa: E402


def _name_of(key) -> str:
    """The op's short name, the way the tables key it."""
    for attr in ("__name__", "_schema"):
        val = getattr(key, attr, None)
        if isinstance(val, str) and val:
            return val.split(".")[-1] if attr == "_schema" else val
    return str(key)


def collect() -> dict:
    targets = sorted(set(mlx_vulkan.ATEN_TABLE.keys()))
    table_names = {}
    for key in mlx_vulkan.FUNC_TABLE:
        table_names.setdefault(_name_of(key), key)
    return {
        "targets": targets,
        "functable_entries": len(mlx_vulkan.FUNC_TABLE),
        "reachable": [t for t in targets if t in table_names],
        "missing": [t for t in targets if t not in table_names],
    }


def _aot(backend_mod):
    """torch.compile with the mlx_vulkan backend behind aot_autograd."""
    from torch._dynamo.backends.common import aot_autograd

    def lower(gm, example_inputs):
        runner = backend_mod.mlx_vulkan_backend(gm, example_inputs,
                                                return_all_outputs=True)

        def call(*inputs):
            flat = inputs
            if len(inputs) == 1 and isinstance(inputs[0], (list, tuple)) \
                    and not torch.is_tensor(inputs[0]):
                flat = tuple(inputs[0])
            out = runner(*flat)
            if isinstance(out, tuple):
                out = tuple(x.requires_grad_(True) if torch.is_tensor(x)
                            and x.is_floating_point() else x for x in out)
            elif torch.is_tensor(out) and out.is_floating_point():
                out = out.requires_grad_(True)
            return out

        call._boxed_call = True
        return call

    return aot_autograd(fw_compiler=lower, bw_compiler=lower)


def run_graph(fn, args):
    os.environ["MLX_VK_EAGER"] = "1"
    torch._dynamo.reset()
    compiled = torch.compile(fn, backend=_aot(mlx_vulkan), fullgraph=True)
    log = logging.getLogger("mlx_vulkan")
    log.setLevel(logging.INFO)
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    log.addHandler(handler)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            out = compiled(*args)
            out.backward()
    finally:
        log.removeHandler(handler)
    return out.detach(), buf.getvalue()


def _verdict(text: str, op: str) -> str:
    """The pinned census_ptf.py rule: LOWERED when the log names the op with
    LOWERED, or when the op appears with no FALLBACK after it."""
    if re.search(op + r"[^\n]*LOWERED", text) or re.search(r"LOWERED[^\n]*" + op, text):
        return "LOWERED"
    if op in text and "FALLBACK" not in text.split(op)[-1][:200]:
        return "LOWERED"
    return "FALLBACK"


def runtime_verdicts() -> dict:
    """The PT-F census graphs: select_backward and embedding_dense_backward.

    Each graph lowers through torch.compile with the mlx_vulkan backend; the
    backend logs LOWERED (or GLUE) per node, or FALLBACK for the CPU path.
    """
    import torch.nn.functional as F  # noqa: F401  (the backend reads it)

    w = torch.randn(32, 16, requires_grad=True)
    idx = torch.randint(0, 32, (8,))
    t_sel = torch.randn(16, requires_grad=True)

    def sel(w, idx, t):
        e = torch.embedding(w, idx)
        s = e[2]
        return (s * t).sum()

    _, text = run_graph(sel, (w, idx, t_sel))
    verdicts = {}
    for op in ("select_backward",):
        verdicts[op] = _verdict(text, op)
    w.grad = None
    t_sel.grad = None

    t_emb = torch.randn(8, 16, requires_grad=True)

    def emb(w, idx, t_emb):
        e = torch.embedding(w, idx)
        return (e * t_emb).sum()

    _, text = run_graph(emb, (w, idx, t_emb))
    for op in ("embedding_dense_backward",):
        verdicts[op] = _verdict(text, op)
    return verdicts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="census_ptf_functable")
    args = ap.parse_args()

    data = collect()
    data["reachable_ops"] = data.pop("reachable")
    data["missing_ops"] = data.pop("missing")
    data["targets_list"] = data.pop("targets")
    try:
        data["runtime_verdicts"] = runtime_verdicts()
    except Exception as exc:  # the runtime half is best-effort, the static half is not
        data["runtime_verdicts"] = {"error": f"{type(exc).__name__}: {exc}"}

    with open(args.out + ".json", "w") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)

    lines = [
        "# Q-19: PT-F target list vs the torch.compile FUNC_TABLE",
        "",
        f"- PT-F targets (omarchy_torch.ATEN_TABLE): {data['targets_list'].__len__() if False else len(data['targets_list'])}",
        f"- FUNC_TABLE entries (dynamo backend): {data['functable_entries']}",
        f"- reachable (in FUNC_TABLE): {len(data['reachable_ops'])}",
        f"- missing from FUNC_TABLE: {len(data['missing_ops'])}",
        "",
        "## Missing ops (named once)",
        "",
    ]
    lines += [f"- {op}" for op in data["missing_ops"]] or ["- (none)"]
    lines += ["", "## Runtime verdicts (the PT-F census graphs)", ""]
    for op, verdict in sorted(data["runtime_verdicts"].items()):
        lines.append(f"- {op}: {verdict}")
    with open(args.out + ".md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[:8]))
    print("missing_ops:", len(data["missing_ops"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
