"""Hub relation tests use real cache layouts and no weight downloads."""

import json
from types import SimpleNamespace

import pytest

from scripts import omarchy_drafter as od

BASE = 'thinkingmachines/Inkling-2-Mini'
TARGET = 'mlx-community/Inkling-2-Mini-4bit'
DRAFT = 'RedHatAI/Inkling-2-Mini-speculator.dflash2'
CONFIG = {'architectures': ['DFlash2DraftModel']}


def snapshot(root, repo, relation, base):
    repo_path = root / ('models--' + repo.replace('/', '--'))
    path = repo_path / 'snapshots' / ('a' * 40)
    path.mkdir(parents=True)
    (repo_path / 'refs').mkdir()
    (repo_path / 'refs/main').write_text(path.name)
    (path / 'README.md').write_text(f'---\nbase_model_relation: {relation}\nbase_model:\n- {base}\n---\n')
    (path / 'config.json').write_text(json.dumps(CONFIG))
    return path


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(od.constants, 'HF_HUB_CACHE', str(tmp_path))
    monkeypatch.setattr(od.constants, 'HF_HUB_OFFLINE', True)


def test_cached_cards_and_sharded_snapshot(tmp_path):
    target = snapshot(tmp_path, TARGET, 'quantized', BASE)
    draft = snapshot(tmp_path, DRAFT, 'drafter', BASE)
    (draft / 'model.safetensors.index.json').write_text(json.dumps({
        'weight_map': {'a': 'first.safetensors', 'b': 'second.safetensors'},
    }))
    (draft / 'first.safetensors').write_bytes(b'1')
    with pytest.raises(FileNotFoundError, match='second.safetensors'):
        od.cached_drafter(DRAFT)
    assert od.discover_drafter(TARGET) is None
    (draft / 'second.safetensors').write_bytes(b'2')
    assert od.discover_drafter(TARGET) == od.discover_drafter(str(target)) == DRAFT
    assert od.cached_drafter(DRAFT) == draft


def test_only_a_matching_relation_selects_a_drafter(monkeypatch):
    monkeypatch.setattr(od.constants, 'HF_HUB_OFFLINE', False)

    def candidate(repo, relation='drafter', base=BASE, tags=(), config=CONFIG):
        return SimpleNamespace(id=repo, tags=tags, config=config,
                               card_data={'base_model_relation': relation, 'base_model': base})

    class Hub:
        def model_info(self, repo):
            assert repo == TARGET
            return SimpleNamespace(card_data={'base_model': [BASE]}, tags=[])

        def list_models(self, *, filter, **kwargs):
            if filter != f'base_model:drafter:{BASE}':
                return
            yield candidate('A/not-a-draft', 'finetune')
            yield candidate('B/wrong-base', base=BASE + '-small')
            yield candidate('C/patch', config={})
            yield candidate('D/unsupported', tags=['fp8'])
            yield candidate('Z/other', relation=None, tags=[filter])
            yield candidate(DRAFT)

    monkeypatch.setattr(od, 'HfApi', Hub)
    assert od.discover_drafter(TARGET) == DRAFT
    with pytest.raises(FileNotFoundError, match=DRAFT):
        od.cached_drafter(DRAFT)


def test_speculators_config_uses_input_taps_including_embedding_zero():
    cfg = {
        **CONFIG, 'speculators_model_type': 'dflash2', 'aux_hidden_state_layer_ids': [0, 41, 42, 47, 48],
        'mask_token_id': 200058, 'block_size': 8, 'conv_kernel_size': 2, 'conv_group_size': 16,
        'selector_rank': 256, 'selector_top_k': 16,
        'transformer_layer_config': {'hidden_size': 2304, 'num_hidden_layers': 3},
    }
    native = od.normalize_config(cfg)
    assert native['dflash_config']['target_layer_ids'] == [0, 41, 42, 47, 48]
    assert native['num_hidden_layers'] == 3 and native['dflash_config']['mask_token_id'] == 200058
    assert od.normalize_config(native) == native
