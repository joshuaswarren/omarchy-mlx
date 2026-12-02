"""mlx_omarchy_ergo: load Amazon Ergo (model_type "ergo") checkpoints through mlx-lm.

mlx-lm has no Ergo class. This package adds one (ergo.py) that reads the released checkpoints directly:
Amazon-FMR/Ergo (MXFP4 experts), Amazon-FMR/Ergo-mxfp8 (MXFP8 experts) and Amazon-FMR/Ergo-bf16. The quantized experts
load packed (mlx-lm mode "mxfp4" / "mxfp8", group size 32); nothing is dequantized. It uses only mx operations, so
it runs on any MLX backend, and the class supports the mlx-lm pipeline split that omarchy-cluster uses.

    import mlx_omarchy_ergo
    mlx_omarchy_ergo.register()
    # mlx_lm.load(...) now resolves model_type "ergo"

The full MXFP4 model is 626 GB on disk: 575 GB of routed experts and 51 GB of everything else.
"""

import importlib
import importlib.util
import sys
from pathlib import Path

__version__ = "0.1.0"

MODEL_NAME = "mlx_lm.models.ergo"
MODEL_PATH = Path(__file__).with_name("ergo.py")
# "Recommended sampling parameters" of the Amazon-FMR/Ergo model card; its generation_config.json holds the same.
SAMPLING = {"temperature": 1.0, "top_p": 0.99}
# A chat prompt ends with "Assistant<ctrl0><ctrl1>": the model reasons, closes the reasoning with this token, then answers.
REASONING_END = "<ctrl2>"
# mlx-lm passes enable_thinking=False to a template whose think tokens it does not know, and Ergo's template then writes
# REASONING_END into the prompt and the model answers without reasoning; the model card says Ergo always reasons.
CHAT_TEMPLATE_KWARGS = {"enable_thinking": True}


def is_registered() -> bool:
    module = sys.modules.get(MODEL_NAME)
    return module is not None and getattr(module, "__file__", None) == str(MODEL_PATH)


def register() -> bool:
    """Install ergo.py as mlx_lm.models.ergo. Return True when it was installed, False when it already was."""
    if is_registered():
        return False
    spec = importlib.util.spec_from_file_location(MODEL_NAME, MODEL_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {MODEL_PATH}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(MODEL_NAME)
    sys.modules[MODEL_NAME] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            del sys.modules[MODEL_NAME]
        else:
            sys.modules[MODEL_NAME] = previous
        raise
    setattr(importlib.import_module("mlx_lm.models"), "ergo", module)
    return True


__all__ = ["CHAT_TEMPLATE_KWARGS", "MODEL_NAME", "MODEL_PATH", "REASONING_END", "SAMPLING", "is_registered", "register"]
