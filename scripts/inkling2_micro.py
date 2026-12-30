# SPDX-License-Identifier: MIT
"""Shared, download-free Inkling-2 / DFlash2 fixture for G24 (#3117)."""

import json
import struct


def micro_text_config():
    """The vendored text_config at tiny dims — the same field set the real
    checkpoint config carries (24 layers -> 20 local + 4 unique core layers
    x3 passes = the 48-visit loop)."""
    return {
        "hidden_size": 64,
        "num_hidden_layers": 24,
        "vocab_size": 128,
        "unpadded_vocab_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "swa_num_attention_heads": 4,
        "swa_num_key_value_heads": 2,
        "swa_head_dim": 16,
        "sliding_window_size": 64,
        "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
        "d_rel": 4,
        "rel_extent": 32,
        "log_scaling_n_floor": 8192,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-06,
        "qk_l2_clip_threshold": 22.627,
        "rel_l2_clip_threshold": 8.0,
        "sconv_kernel_size": 4,
        "n_layers_per_attn_res_block": 6,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "intermediate_size": 128,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "final_logit_softcapping": 30.0,
        "loop_config": {
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 16,
            "is_varloop": False,
        },
    }


def micro_model_args():
    from mlx_lm.models import inkling2

    return inkling2.ModelArgs.from_dict(
        {
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "text_config": micro_text_config(),
        }
    )


def quantize_mixed(target):
    """Pack in place; report the actual (bits, group size) of each packed linear."""
    from mlx import nn
    from mlx.utils import tree_flatten

    # The micro dimensions use group 64 for both precisions. Keep gates native.
    def mixed_predicate(path, module):
        if not isinstance(module, nn.Linear) or '_message_gate' in path:
            return False
        in_features = int(module.weight.shape[1])
        bits = 8 if (path == 'lm_head' or path.endswith(('k_proj', 'v_proj'))) else 4
        for group in ((128, 64) if bits == 8 else (64, 32, 16)):
            if in_features % group == 0:
                return {'bits': bits, 'group_size': group}
        return False

    nn.quantize(target, class_predicate=mixed_predicate)
    packed_bits = {}
    for path, module in tree_flatten(target.leaf_modules(), is_leaf=nn.Module.is_module):
        if isinstance(module, nn.QuantizedLinear):
            packed_bits[path] = (int(module.bits), int(module.group_size))
    return packed_bits


def make_draft(target, out):
    """Exercise the real drafter loader and Maya's binary shortlist format."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models.inkling2.dflash2 import (
        Inkling2DFlash2,
        _normalize_dflash2_config,
        load_dflash2,
    )

    out.mkdir(exist_ok=True)
    cfg = {
        'architectures': ['DFlash2DraftModel'], 'speculators_model_type': 'dflash2',
        'aux_hidden_state_layer_ids': [0, 41, 42, 47, 48], 'sample_from_anchor': True,
        'mask_token_id': 127, 'block_size': 8, 'selector_rank': 8, 'selector_top_k': 4,
        'conv_kernel_size': 2, 'conv_group_size': 16,
        'transformer_layer_config': {
            'hidden_size': 64, 'num_hidden_layers': 1, 'num_attention_heads': 4,
            'num_key_value_heads': 2, 'head_dim': 16, 'sliding_window': 32,
            'rope_parameters': {'rope_theta': 1000000.0}, 'rms_norm_eps': 1e-6,
            'vocab_size': 128, 'intermediate_size': 128,
        },
    }
    dmodel = Inkling2DFlash2(_normalize_dflash2_config(cfg))
    dweights = {k.removesuffix('.weight') if 'codebook' in k else k: v
                for k, v in tree_flatten(dmodel.parameters())}
    mx.save_safetensors(str(out / 'model.safetensors'), dweights)
    (out / 'config.json').write_text(json.dumps(cfg))
    draft = load_dflash2(target, out)
    vocab = out / 'draft.bin'
    vocab.write_bytes(struct.pack('<32i', *range(32)))
    return draft, vocab


def tokenizer():
    """Token IDs only: never terminate a fixed-length run at EOS."""
    from mlx_lm.tokenizer_utils import TokenizerWrapper

    class Detokenizer:
        last_segment = ''

        def add_token(self, token):
            self.last_segment = str(token)

        def finalize(self):
            self.last_segment = ''

    class Tokens(TokenizerWrapper):
        eos_token_ids = frozenset()
        detokenizer = Detokenizer()

        def __init__(self):
            pass

    return Tokens()
