"""Regenerate ergo_tiny_reference.json: logits of transformers ErgoForCausalLM (fp32, CPU, eager) on the tiny weights.

The weights go through a real checkpoint directory in the released Ergo-bf16 layout, so transformers applies its own
checkpoint conversion (conversion_mapping.py "ergo"); nothing here restates that mapping.

    python tests/fixtures/ergo/generate_fixture.py   # needs torch, safetensors and transformers with models/ergo
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import weights  # noqa: E402


def main():
    dense, _, ids = weights.make_weights()
    with tempfile.TemporaryDirectory() as tmp:
        save_file(dense, f"{tmp}/model.safetensors", metadata={"format": "pt"})
        Path(tmp, "config.json").write_text(json.dumps({**weights.CONFIG, "torch_dtype": "float32"}))
        model = AutoModelForCausalLM.from_pretrained(tmp, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    loaded = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    if any(not np.isfinite(v).all() or (v == 0).all() for k, v in loaded.items() if "inv_freq" not in k):
        raise SystemExit("a parameter did not load from the checkpoint")
    with torch.no_grad():
        logits = model(torch.tensor(ids)[None]).logits[0].numpy()
    out = {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "config": weights.CONFIG,
        "ids": ids.tolist(),
        "logits": np.round(logits.astype(np.float64), 7).tolist(),
    }
    (HERE / "ergo_tiny_reference.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print("wrote", HERE / "ergo_tiny_reference.json", logits.shape, float(np.abs(logits).max()))


if __name__ == "__main__":
    main()
