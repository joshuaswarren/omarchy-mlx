# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Host-side rel-pos bias chain for the split-island encoder.

Between island A (the rel-pos scores + content matmul submit) and
island B (the -inf mask select) the encoder runs a short layout chain --
pad/reshape/slice/mul -- that turns the layer's ``attention_scores_*``
into ``matrix_bd_*``, the select's ``b`` operand.  On the device path
that chain is four dispatches whose result drains back to the host to
cross the wire, and the marshal's ``mx.eval`` readiness wait inside
island B's submit pays the full chain latency every layer.

Every input to the chain is already host-resident -- island A's wire
bytes and const weights marshalled from their blobs -- so the same ops
can run on numpy with identical semantics: pad/slice/reshape are pure
layout, and the fp16 mul matches the device path's fp32-upcast,
round-back arithmetic bit for bit.  With the chain on the host,
island B's marshal carries no mx tensors at all -- zero readiness wait,
zero GPU traffic for the bias, and ``attention_scores_*`` itself never
needs a device copy when the chain is its only consumer.

This module is deliberately free of any mlx import so the planner and
the op mirrors can be unit-tested on hosts without the runtime.  The
planner is fail-closed: a chain containing an op or operand it cannot
prove host-safe is left on the device path unchanged.
"""

import numpy as np

# Ops the host mirror implements with semantics identical to the
# device handlers in vulkan_encoder.  Anything else in the subgraph
# leaves the whole chain on the device.
HOST_SAFE_OPS = frozenset({
    "add", "sub", "mul", "cast", "pad", "reshape", "slice_by_index",
    "transpose", "squeeze", "expand_dims", "tile", "concat",
})

HOST_DTYPES = {
    "fp16": np.float16,
    "fp32": np.float32,
    "int32": np.int32,
    "bool": np.bool_,
}


class HostChainError(RuntimeError):
    pass


def _operand_tokens(stmt, operand_names):
    names = []
    for token in stmt.kwargs.values():
        names.extend(operand_names(token))
    return names


def plan_bias_chain(statements, select_stmts, root_names, is_const,
                    operand_names, forbidden=()):
    """Plan host execution of the bias chain feeding each island-B select.

    statements: the full statement list.
    select_stmts: the island-B ``select`` statements whose ``b`` kwargs
        point at the layer's ``matrix_bd_*``.
    root_names: island-A output names the chain may root at (the
        ``attention_scores_*`` wire tensors).
    is_const(name): the name is a host-readable constant (meta or blob).
    operand_names(token): producer-backed names inside one kwargs token.
    forbidden: statement indices that must never be moved (every
        island-bound statement).

    Returns ``(host_indices, host_roots, host_consts)``:

    - host_indices: statement indices safe to execute on the host.
    - host_roots: root names whose consumers are all inside the chain,
      so the island-A output may skip its device copy entirely.
    - host_consts: const names whose consumers are all host-chain or
      island statements, so they never need a device materialization.

    Any chain that cannot be fully proven host-safe contributes
    nothing; the pass then runs exactly as it does on the device path.
    """
    producer = {}
    for stmt in statements:
        for name in stmt.names:
            producer[name] = stmt

    consumers = {}
    for stmt in statements:
        for name in _operand_tokens(stmt, operand_names):
            consumers.setdefault(name, []).append(stmt.index)

    forbidden = set(forbidden)
    host_indices: set[int] = set()
    host_roots: set[str] = set()

    for sel in select_stmts:
        start = str(sel.kwargs.get("b", "")).strip()
        if not start or start not in producer:
            continue
        chain = {}
        leaves = []
        stack = [start]
        safe = True
        while stack and safe:
            name = stack.pop()
            if name in chain:
                continue
            if name in root_names or is_const(name):
                leaves.append(name)
                continue
            prod = producer.get(name)
            if (
                prod is None
                or prod.index in forbidden
                or prod.op not in HOST_SAFE_OPS
            ):
                safe = False
                break
            chain[name] = prod
            stack.extend(_operand_tokens(prod, operand_names))
        if not safe or not chain:
            continue
        indices = {prod.index for prod in chain.values()}
        # A chain result that escapes to a device statement is still
        # correct -- the consumer lazily uploads the host value -- but
        # a root only keeps its host residency when every consumer is
        # inside the chain.
        host_indices |= indices
        for name in leaves:
            if name in root_names and all(
                ci in indices for ci in consumers.get(name, [])
            ):
                host_roots.add(name)

    host_consts = set()
    for stmt in statements:
        if stmt.op != "const":
            continue
        name = stmt.names[0]
        readers = consumers.get(name, [])
        if readers and all(
            ci in host_indices or ci in forbidden for ci in readers
        ):
            host_consts.add(name)

    return host_indices, host_roots, host_consts


def apply_host(stmt, resolve, ints, bools, scalar, dtype_map=HOST_DTYPES,
               operand_names=None):
    """Execute one host-chain statement on numpy, mirroring the device
    handlers' dtype semantics exactly.

    resolve(name) -> np value for a tensor operand.
    ints/bools/scalar(token) -> host metadata, same contract as the
        runner's methods.
    dtype_map: MIL dtype name -> numpy dtype (cast targets).
    operand_names(token): producer-backed names inside a kwargs token;
        required only by concat.
    """
    kwargs = stmt.kwargs

    if stmt.op in ("add", "sub", "mul"):
        x, y = resolve(kwargs["x"]), resolve(kwargs["y"])
        if x.dtype == np.bool_ and y.dtype == np.bool_:
            if stmt.op != "mul":
                raise HostChainError(f"bool {stmt.op}")
            return np.logical_and(x, y)
        if x.dtype == np.int32 and y.dtype == np.int32:
            raw = {"add": x + y, "sub": x - y, "mul": x * y}[stmt.op]
            return raw.astype(np.int32)
        fx, fy = x.astype(np.float32), y.astype(np.float32)
        return {
            "add": fx + fy, "sub": fx - fy, "mul": fx * fy,
        }[stmt.op].astype(np.float16)

    if stmt.op == "pad":
        mode = scalar(kwargs["mode"])
        if mode != "constant":
            raise HostChainError(f"pad mode {mode}")
        pad = ints(kwargs["pad"])
        value = float(scalar(kwargs["constant_val"]))
        x = resolve(kwargs["x"])
        pairs = [(pad[i], pad[i + 1]) for i in range(0, len(pad), 2)]
        pairs = pairs[-x.ndim:]
        widths = [(0, 0)] * (x.ndim - len(pairs)) + pairs
        return np.pad(
            x.astype(np.float32), widths, constant_values=value,
        ).astype(np.float16)

    if stmt.op == "slice_by_index":
        x = resolve(kwargs["x"])
        begin = ints(kwargs["begin"])
        end = ints(kwargs["end"])
        begin_mask = bools(kwargs["begin_mask"]) if "begin_mask" in kwargs else None
        end_mask = bools(kwargs["end_mask"]) if "end_mask" in kwargs else None
        strides = ints(kwargs["strides"]) if "strides" in kwargs else None
        squeeze_mask = (
            bools(kwargs["squeeze_mask"]) if "squeeze_mask" in kwargs else None
        )
        index = []
        for axis in range(x.ndim):
            start = None if (begin_mask and begin_mask[axis]) else int(begin[axis])
            stop = None if (end_mask and end_mask[axis]) else int(end[axis])
            step = 1 if strides is None else int(strides[axis])
            if squeeze_mask and squeeze_mask[axis]:
                index.append(int(begin[axis]))
            else:
                index.append(slice(start, stop, step))
        return x[tuple(index)]

    if stmt.op == "cast":
        target = scalar(kwargs["dtype"])
        if target not in dtype_map:
            raise HostChainError(f"cast dtype {target}")
        return resolve(kwargs["x"]).astype(dtype_map[target])

    if stmt.op == "reshape":
        return resolve(kwargs["x"]).reshape(ints(kwargs["shape"]))

    if stmt.op == "transpose":
        x = resolve(kwargs["x"])
        perm = [a % x.ndim for a in ints(kwargs["perm"])]
        return np.ascontiguousarray(np.transpose(x, perm))

    if stmt.op == "squeeze":
        return np.squeeze(
            resolve(kwargs["x"]), axis=tuple(ints(kwargs["axes"]))
        )

    if stmt.op == "expand_dims":
        out = resolve(kwargs["x"])
        for axis in sorted(ints(kwargs["axes"])):
            out = np.expand_dims(out, axis)
        return out

    if stmt.op == "tile":
        return np.tile(resolve(kwargs["x"]), ints(kwargs["reps"]))

    if stmt.op == "concat":
        if operand_names is None:
            raise HostChainError("concat needs operand_names")
        names = operand_names(kwargs["values"])
        axis = ints(kwargs["axis"])[0]
        return np.concatenate([resolve(n) for n in names], axis=axis)

    raise HostChainError(f"no host mirror for {stmt.op}")
