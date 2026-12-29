#!/usr/bin/env python3
"""Attach a looped-core (workspace recurrence) driver to mlx-lm's qwen4_exp.

Installs ``mlx_lm/models/qwen4_exp/loop.py`` and rewrites the model
forward so a model directory that bundles ``loop_adapter_mlx.json`` +
``loop_adapter_mlx.safetensors`` (``mlx_serve_looped_qwen4_exp_v1``)
runs its middle-layer core for extra latent passes. Only the
``commit_p1`` cache policy is supported: Pass 1 writes the real
KV/GDN caches and extra passes run against zero-allocation read-only
shadow views, so cache count and memory stay 1x. With no adapter
manifest in the model directory the patched forward is byte-for-byte
the stock path.

``MLX_OMARCHY_LOOP`` overrides the pass count (``1`` disables the
adapter; a value the manifest does not declare is refused at load).
``MLX_OMARCHY_NO_LOOP=1`` skips adapter attachment entirely.

Idempotent: reports and skips an applied patch; a pin whose model.py
or utils.py has drifted from the anchored text is left stock. Usage:
python3 patch-mlx-lm-qwen4-loop.py /path/to/venv
"""
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
# Layout 1 (installed): loop.py sits next to this script. Layout 2
# (repo checkout): vendored under scripts/vendor/mlx_lm_qwen4_exp/.
_LOOP_SRC_CANDIDATES = (
    HERE / "vendor" / "mlx_lm_qwen4_exp" / "loop.py",
    HERE / "loop.py",
)

MODEL_OLD = """        pos0 = attn_cache[0].offset if attn_cache is not None else 0
        capture = set(capture_layer_ids or ())
        for layer, c in zip(held, cache, strict=True):
            h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)
            if capture_sink is not None and layer.layer_idx in capture:
                # Mixed single-stream hidden, same shape the draft's fc
                # projection consumes per tapped layer.
                capture_sink.append(self.hyper_connection_mixer(h))
"""
LOOP_BODY = """            # Looped core: commit_p1 replays the middle layers against
            # read-only shadow views of the Pass-1 state just written.
            from .loop import make_shadow_core_cache, snapshot_core_cache

            def _run_layer(i, states, layer_cache, capture_tap=False):
                states = held[i](
                    states, mask=mask, conv_mask=conv_mask, cache=layer_cache, ids=ids
                )
                if capture_tap and i in capture:
                    # One hidden state per tapped layer: draft taps fire on
                    # the committed Pass 1 only, never on core replays.
                    capture_sink.append(self.hyper_connection_mixer(states))
                return states

            for i in range(loop.core.start):
                h = _run_layer(i, h, cache[i], capture_tap=capture_sink is not None)
            anchor = h
            pre_snaps = {i: snapshot_core_cache(cache[i]) for i in loop.core}
            for i in loop.core:
                h = _run_layer(i, h, cache[i], capture_tap=capture_sink is not None)

            adaptive = loop.syndrome_early_exit
            taus = loop.syndrome_taus
            batch_size, seq_len = int(h.shape[0]), int(h.shape[1])
            active = None
            if adaptive:
                if isinstance(conv_mask, mx.array) and conv_mask.shape[-1] == seq_len:
                    active = conv_mask.astype(mx.bool_)
                    if active.ndim > 2:
                        active = active.reshape(batch_size, seq_len)
                else:
                    active = mx.ones((batch_size, seq_len), dtype=mx.bool_)
            passes_used = [1] * batch_size
            for p in range(loop.extra_passes):
                if adaptive and active is not None:
                    syndrome = loop.syndrome(h)
                    active = active & (syndrome > taus[p])
                    if not bool(mx.any(active).item()):
                        break
                previous = h
                next_states = loop.workspace_entry(anchor, previous, p)
                for i in loop.core:
                    next_states = loop.mix(next_states, previous, p, i)
                    next_states = _run_layer(
                        i, next_states, make_shadow_core_cache(pre_snaps[i])
                    )
                if adaptive and active is not None:
                    h = mx.where(active[..., None], next_states, h)
                    if seq_len == 1:
                        for row_idx, on in enumerate(active[:, 0].tolist()):
                            if on:
                                passes_used[row_idx] = p + 2
                else:
                    h = next_states
                    if seq_len == 1:
                        for row_idx in range(batch_size):
                            passes_used[row_idx] = p + 2
            if seq_len == 1:
                loop.record_decode_passes(passes_used)
            for i in range(loop.core.stop, len(held)):
                h = _run_layer(i, h, cache[i], capture_tap=capture_sink is not None)
"""
MODEL_NEW = """        pos0 = attn_cache[0].offset if attn_cache is not None else 0
        capture = set(capture_layer_ids or ())
        loop = getattr(self, "loop", None)
        if loop is not None and self.pipeline_size == 1:
""" + LOOP_BODY + """        else:
            for layer, c in zip(held, cache, strict=True):
                h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)
                if capture_sink is not None and layer.layer_idx in capture:
                    # Mixed single-stream hidden, same shape the draft's fc
                    # projection consumes per tapped layer.
                    capture_sink.append(self.hyper_connection_mixer(h))
"""

# The packaged model has neither pipeline partitions nor draft taps.
VENDORED_OLD = """        h = mx.tile(h, (1, 1, self.hc))
        for layer, c in zip(self.layers, cache, strict=True):
            h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)
        return self.hyper_connection_mixer(h)
"""
VENDORED_NEW = """        h = mx.tile(h, (1, 1, self.hc))
        loop = getattr(self, "loop", None)
        if loop is not None:
            held = self.layers
            capture_sink, capture = None, ()
""" + LOOP_BODY + """        else:
            for layer, c in zip(self.layers, cache, strict=True):
                h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)
        return self.hyper_connection_mixer(h)
"""

# Insert before the lazy-evaluation tail. Qwen3.5 LoopRes can already have
# inserted its own hook here on an earlier run of the patch series.
UTILS_LOAD = """    model.eval()
    model.load_weights(list(weights.items()), strict=strict)
"""
UTILS_TAIL = """    if not lazy:
        mx.eval(model.parameters())

    return model, config
"""
UTILS_LOOPRES = '    if os.environ.get("MLX_OMARCHY_NO_LOOPRES", "0") != "1":'
UTILS_HOOK_BODY = """        try:
            from .models.qwen4_exp.loop import (
                has_bundled_loop_adapter,
                load_loop_adapter,
                read_bundled_loop_passes,
            )

            if has_bundled_loop_adapter(model_path):
                passes = read_bundled_loop_passes(model_path)
                override = os.environ.get("MLX_OMARCHY_LOOP")
                if override is not None and override != "auto":
                    override_passes = int(override)
                    if override_passes <= 1:
                        passes = None
                    elif passes is not None and override_passes != passes:
                        raise ValueError(
                            f"MLX_OMARCHY_LOOP={override_passes} but the bundled "
                            f"loop adapter declares num_passes={passes}"
                        )
                if passes is not None:
                    load_loop_adapter(model, passes, model_path)
        except ImportError:
            pass
"""


UTILS_HOOK = """    if (
        os.environ.get("MLX_OMARCHY_NO_LOOP", "0") != "1"
        and (model_path / "loop_adapter_mlx.json").is_file()
    ):
""" + UTILS_HOOK_BODY


def _state(text, old, new):
    if new in text:
        return "applied"
    if old in text:
        return "clean"
    return "drifted"


def main() -> int:
    venv = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    site = next(venv.glob("lib/python*/site-packages"), None)
    if site is None:
        print("qwen4-loop: no site-packages under", venv, "- skipped")
        return 0
    pkg = site / "mlx_lm" / "models" / "qwen4_exp"
    model_py = pkg / "model.py"
    if not model_py.exists():
        print("qwen4-loop: no qwen4_exp/model.py - skipped")
        return 0
    utils_py = site / "mlx_lm" / "utils.py"
    if not utils_py.exists():
        print("qwen4-loop: no mlx_lm/utils.py - skipped")
        return 0

    loop_src = next((p for p in _LOOP_SRC_CANDIDATES if p.exists()), None)
    if loop_src is None:
        print("qwen4-loop: vendored loop.py not found - skipped")
        return 0

    # Validate every anchor before writing anything: a model.py that
    # applies while utils.py has drifted would leave an attached adapter
    # the stock forward never reads, and vice versa.
    model_text = model_py.read_text()
    old, new = MODEL_OLD, MODEL_NEW
    if VENDORED_OLD in model_text or VENDORED_NEW in model_text:
        old, new = VENDORED_OLD, VENDORED_NEW
    model_state = _state(model_text, old, new)
    utils_text = utils_py.read_text()
    utils_state = _state(utils_text, UTILS_LOAD + "\n" + UTILS_TAIL, UTILS_HOOK_BODY)
    if (
        utils_state == "drifted"
        and UTILS_LOAD + "\n\n" + UTILS_LOOPRES in utils_text
        and UTILS_TAIL in utils_text
    ):
        utils_state = "clean"
    for label, state in (("model.py", model_state), ("utils.py", utils_state)):
        if state == "drifted":
            print(f"qwen4-loop: {label} anchor drifted; left stock")
            return 0

    if model_state == "clean":
        model_py.write_text(model_text.replace(old, new, 1))
        print("qwen4-loop: model.py patched")
    else:
        print("qwen4-loop: model.py already applied")
    if utils_state == "clean":
        if "\nimport os\n" not in utils_text:
            utils_text = utils_text.replace("import glob\n", "import glob\nimport os\n", 1)
        utils_py.write_text(
            utils_text.replace(UTILS_LOAD, UTILS_LOAD + "\n" + UTILS_HOOK, 1)
        )
        print("qwen4-loop: utils.py patched")
    else:
        print("qwen4-loop: utils.py already applied")

    dest = pkg / "loop.py"
    src = loop_src.read_text()
    if dest.exists() and dest.read_text() == src:
        print("qwen4-loop: loop.py already installed")
    else:
        dest.write_text(src)
        print("qwen4-loop: loop.py installed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
