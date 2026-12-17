#!/usr/bin/env python3
"""Attach Sabi Noema-1.5 LoopRes (R=2) support to mlx-lm's qwen3_5.

Installs ``mlx_lm/models/qwen35_loopres.py`` (the vendored driver) and wires
two hook sites:

- ``mlx_lm/models/qwen3_5.py``: ``Qwen3_5TextModel.__call__`` consults a
  ``loopres`` attribute; when set, the looped forward replaces the stock one.
- ``mlx_lm/utils.py``: after a model loads, a model directory that bundles
  ``loopres_adapter/`` gets the driver attached (pass count from
  ``adapter_config.json``; ``MLX_OMARCHY_LOOPRES`` overrides, ``1`` disables;
  ``MLX_OMARCHY_NO_LOOPRES=1`` skips attachment).

Without a bundled adapter every path is byte-for-byte stock. Idempotent: a
re-run reports and skips; a file whose anchor text drifted is left stock with
a message (never half-patched: every anchor is validated before anything is
written). Chains cleanly after patch-mlx-lm-qwen4-loop.py's utils.py block.

Usage: python3 patch-mlx-lm-qwen35-loopres.py /path/to/venv
"""
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
VENDOR = HERE / "vendor" / "mlx_lm_qwen35_loopres" / "loopres.py"

QWEN_OLD = """        if input_embeddings is not None:
            hidden_states = input_embeddings
        else:
            hidden_states = self.embed_tokens(inputs)
"""
QWEN_NEW = """        if input_embeddings is not None:
            hidden_states = input_embeddings
        else:
            hidden_states = self.embed_tokens(inputs)
        loop = getattr(self, "loopres", None)
        if loop is not None and self.pipeline_size == 1:
            from .qwen35_loopres import looped_forward_entry
            return looped_forward_entry(self, loop, hidden_states, cache)
"""

# utils.py anchor states, oldest first. The block inserts immediately
# before the load_model tail so it runs after the qwen4-loop attach.
UTILS_TAIL = "    return model, config\n"
UTILS_STOCK = """    if not lazy:
        mx.eval(model.parameters())

    return model, config
"""
UTILS_QWEN4_TAIL = """            pass

    return model, config
"""
UTILS_INSERT = """
    if os.environ.get("MLX_OMARCHY_NO_LOOPRES", "0") != "1":
        try:
            from .models.qwen35_loopres import (
                attach_loopres,
                has_bundled_loopres_adapter,
                read_loopres_passes,
            )

            if has_bundled_loopres_adapter(model_path):
                passes = read_loopres_passes(model_path)
                override = os.environ.get("MLX_OMARCHY_LOOPRES")
                if override is not None and override != "auto":
                    want = int(override)
                    if want <= 1:
                        passes = None
                    elif passes is not None and want != passes:
                        raise ValueError(
                            f"MLX_OMARCHY_LOOPRES={want} but the adapter declares "
                            f"num_loops={passes}"
                        )
                if passes is not None:
                    attach_loopres(model, model_path, passes)
        except ImportError:
            pass

"""


def _state(text: str, marker: str, *olds: str) -> str:
    if marker in text:
        return "applied"
    for old in olds:
        if old in text:
            return "clean"
    return "drifted"


def _insert_before_tail(text: str, anchor: str) -> str:
    return text.replace(anchor, UTILS_INSERT + anchor, 1)


def main() -> int:
    venv = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    site = next(venv.glob("lib/python*/site-packages"), None)
    if site is None:
        # accept a site-packages dir directly (fixture-friendly)
        if venv.name == "site-packages":
            site = venv
        else:
            print("qwen35-loopres: no site-packages under", venv, "- skipped")
            return 0
    qwen_py = site / "mlx_lm" / "models" / "qwen3_5.py"
    utils_py = site / "mlx_lm" / "utils.py"
    if not qwen_py.exists() or not utils_py.exists():
        print("qwen35-loopres: qwen3_5.py/utils.py missing - skipped")
        return 0
    if not VENDOR.exists():
        print("qwen35-loopres: vendored loopres.py not found - skipped")
        return 0

    qwen_text = qwen_py.read_text()
    qwen_state = _state(qwen_text, "looped_forward_entry", QWEN_OLD)
    utils_text = utils_py.read_text()
    utils_state = _state(utils_text, "MLX_OMARCHY_NO_LOOPRES", UTILS_STOCK, UTILS_QWEN4_TAIL)
    for label, state in (("qwen3_5.py", qwen_state), ("utils.py", utils_state)):
        if state == "drifted":
            print(f"qwen35-loopres: {label} anchor drifted; left stock")
            return 0

    if qwen_state != "applied":
        qwen_py.write_text(qwen_text.replace(QWEN_OLD, QWEN_NEW, 1))
        print("qwen35-loopres: hooked qwen3_5.py")
    if utils_state != "applied":
        anchor = UTILS_QWEN4_TAIL if utils_state == "clean" and UTILS_QWEN4_TAIL in utils_text else UTILS_STOCK
        if anchor == UTILS_STOCK and UTILS_QWEN4_TAIL in utils_text:
            anchor = UTILS_QWEN4_TAIL
        utils_py.write_text(_insert_before_tail(utils_text, anchor))
        print("qwen35-loopres: hooked utils.py load_model")
    dest = site / "mlx_lm" / "models" / "qwen35_loopres.py"
    if not dest.exists() or dest.read_text() != VENDOR.read_text():
        shutil.copyfile(VENDOR, dest)
        print("qwen35-loopres: installed mlx_lm/models/qwen35_loopres.py")
    print("qwen35-loopres: applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
