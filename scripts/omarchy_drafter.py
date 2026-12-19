# SPDX-License-Identifier: MIT
"""Find compatible DFlash2 snapshots by Hub relation, without importing Hub model code."""

import json
from pathlib import Path

from huggingface_hub import HfApi, ModelCard, constants, snapshot_download, try_to_load_from_cache
from huggingface_hub.errors import RepositoryNotFoundError
from yaml import YAMLError


def _bases(card):
    value = card.get('base_model') if card else None
    if isinstance(value, str):
        value = [value]
    return {v for v in value or () if isinstance(v, str) and v.count('/') == 1}


def _read_card(path):
    if path and Path(path).is_file():
        try:
            return ModelCard.load(Path(path)).data
        except (OSError, ValueError, YAMLError):
            # One malformed cached card must not hide other drafters.
            return None
    return None


def _matches(bases, card, tags, config):
    if 'DFlash2DraftModel' not in (config or {}).get('architectures', []):
        return False
    if any(t in ('fp8', 'gguf', 'quantized') or t.startswith('base_model:quantized:') for t in tags):
        return False
    relation = card.get('base_model_relation') if card else None
    if relation is not None:
        return relation == 'drafter' and bool(_bases(card) & bases)
    return any(f'base_model:drafter:{base}' in tags for base in bases)


def _cached_matches(bases):
    for folder in Path(constants.HF_HUB_CACHE).glob('models--*--*'):
        repo = folder.name.removeprefix('models--').replace('--', '/')
        card_path = try_to_load_from_cache(repo, 'README.md')
        if not isinstance(card_path, str):
            continue
        card = _read_card(card_path)
        if not card or card.get('base_model_relation') != 'drafter' or not _bases(card) & bases:
            continue
        try:
            path = cached_drafter(repo)
            config = json.loads((path / 'config.json').read_text())
        except (OSError, ValueError):
            continue
        if _matches(bases, card, card.get('tags') or (), config):
            yield repo


def discover_drafter(target: str) -> str | None:
    """Prefer a complete local snapshot, then use the Hub's reverse relation index."""
    path = Path(target).expanduser()
    api = HfApi()
    if path.is_dir():
        bases = _bases(_read_card(path / 'README.md'))
        if path.parent.name == 'snapshots' and path.parent.parent.name.startswith('models--'):
            bases.add(path.parent.parent.name[8:].replace('--', '/'))
    else:
        bases = {target}
        card_path = try_to_load_from_cache(target, 'README.md')
        if isinstance(card_path, str):
            bases.update(_bases(_read_card(card_path)))
        elif not constants.HF_HUB_OFFLINE:
            try:
                info = api.model_info(target)
            except RepositoryNotFoundError:
                return None
            bases.update(_bases(info.card_data))
            bases.update(t.split(':', 2)[2] for t in info.tags or () if t.startswith('base_model:quantized:'))
    cached = min(_cached_matches(bases), default=None)
    if cached or constants.HF_HUB_OFFLINE:
        return cached
    candidates = set()
    for base in sorted(bases):
        for info in api.list_models(filter=f'base_model:drafter:{base}', cardData=True, fetch_config=True):
            if _matches(bases, info.card_data, info.tags or (), info.config):
                candidates.add(info.id)
    return min(candidates, default=None)


def cached_drafter(repo_id: str) -> Path:
    """Hub snapshots can be partial, for example after a config-only download."""
    try:
        path = Path(snapshot_download(repo_id, local_files_only=True))
    except OSError as exc:
        raise FileNotFoundError(f'Drafter {repo_id} is not cached. Run: hf download {repo_id}') from exc
    index = path / 'model.safetensors.index.json'
    if index.is_file():
        shards = set(json.loads(index.read_text())['weight_map'].values())
        if not shards or any(Path(name).name != name or not name.endswith('.safetensors') for name in shards):
            raise ValueError(f'Invalid shard index for {repo_id}')
    else:
        shards = {'model.safetensors'}
    for name in sorted(shards | {'config.json'}):
        file = path / name
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(f'Drafter {repo_id} lacks {name}. Run: hf download {repo_id}')
    return path


def normalize_config(cfg):
    """Translate Speculators taps to Inkling's zero-based layer inputs plus final output."""
    if 'dflash_config' in cfg:
        return cfg
    if cfg.get('speculators_model_type') != 'dflash2':
        raise ValueError('Expected an Inkling DFlash2 drafter')
    keys = ('mask_token_id', 'block_size', 'conv_kernel_size', 'conv_group_size', 'selector_rank', 'selector_top_k')
    required = ('aux_hidden_state_layer_ids', 'transformer_layer_config', *keys)
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f'DFlash2 config lacks {", ".join(missing)}')
    taps = cfg['aux_hidden_state_layer_ids']
    if not taps or taps != sorted(set(taps)) or taps[0] < 0:
        raise ValueError('Expected increasing DFlash2 tap positions')
    draft = {key: cfg[key] for key in keys}
    draft['target_layer_ids'] = taps
    draft['sample_from_anchor'] = cfg.get('sample_from_anchor', False)
    return {**cfg['transformer_layer_config'], 'dflash_config': draft}
