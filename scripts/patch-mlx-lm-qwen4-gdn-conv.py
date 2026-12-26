#!/usr/bin/env python3
"""Wire the existing BF16 decode convolution into vendored Qwen4 DeltaNet."""

from pathlib import Path
import sys
from textwrap import indent

OLD = """        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            cache[0] = _keep_last(conv_input, n=n_keep, lengths=cache.lengths)
        conv_out = nn.silu(self.conv1d(conv_input))
"""
NEW = """        if (
            os.environ.get("MLX_OMARCHY_QWEN4_GDN_CONV") == "1"
            and not self.training
            and B > 0 and S == 1 and mask is None
            and cache is not None and cache.lengths is None
            and self.conv_kernel_size > 1
            and conv_state.dtype == mixed_qkv.dtype == self.conv1d.weight.dtype == mx.bfloat16
            and conv_state.shape == (B, self.conv_kernel_size - 1, self.conv_dim)
            and mx.default_device() == mx.gpu
            and hasattr(mx.fast, "gdn_conv_update")
        ):
            conv_out, cache[0] = mx.fast.gdn_conv_update(
                conv_state, mixed_qkv, self.conv1d.weight, activate=True
            )
        else:
""" + indent(OLD, "    ")


def main():
    target = next(Path(sys.argv[1]).glob(
        "lib/python*/site-packages/mlx_lm/models/qwen4_exp/layers.py"
    ), None)
    if target is None:
        print("qwen4-gdn-conv: no qwen4_exp/layers.py; skipped")
        return
    text = target.read_text()
    if NEW in text:
        print("qwen4-gdn-conv: already applied")
        return
    if text.count(OLD) != 1 or "\nimport math\n" not in text:
        print("qwen4-gdn-conv: GatedDeltaNet body drifted; left stock")
        return
    if "\nimport os\n" not in text:
        text = text.replace("\nimport math\n", "\nimport math\nimport os\n", 1)
    target.write_text(text.replace(OLD, NEW, 1))
    print("qwen4-gdn-conv: applied to", target)


if __name__ == "__main__":
    main()
