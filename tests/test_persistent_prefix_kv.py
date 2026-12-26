# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
import os
import struct
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
cache_module = pytest.importorskip("mlx_lm.models.cache")

from omarchy_mlx.downshift_kv import PrefixKVStore
from serve.mlx_omarchy_serve.prefix_kv import install_prefix_kv


def make_cache(value):
    cache = cache_module.KVCache()
    keys = mx.full((1, 1, 2, 4), value, dtype=mx.float32)
    cache.update_and_fetch(keys, keys + 1)
    return [cache]


def test_resume_uses_longest_strict_prefix_and_drops_pages(tmp_path, monkeypatch):
    advice = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, off, size, flag: advice.append(flag))
    with PrefixKVStore(tmp_path, "model-a") as store:
        store.put([1], make_cache(2))
        store.put([1, 2], make_cache(3))
    assert advice == [os.POSIX_FADV_DONTNEED] * 2

    with PrefixKVStore(tmp_path, "model-a") as store:
        restored, rest = store.fetch([1, 2, 3])
        assert rest == [3]
        assert restored[0].offset == 2
        assert restored[0].state[0].tolist() == make_cache(3)[0].state[0].tolist()
        assert advice == [os.POSIX_FADV_DONTNEED] * 3
        assert store.fetch([1, 2, 3], min_prefix=2) == (None, [1, 2, 3])
        _, rest = store.fetch([1, 2])
        assert rest == [2]
        restored[0].update_and_fetch(mx.ones((1, 1, 1, 4)), mx.ones((1, 1, 1, 4)))
        assert store.fetch([1, 2, 3])[0][0].offset == 2

    with PrefixKVStore(tmp_path, "model-b") as store:
        assert store.fetch([1, 2, 3]) == (None, [1, 2, 3])


def test_disk_budget_and_corrupt_checkpoint_fall_back(tmp_path):
    with PrefixKVStore(tmp_path, "model-a", max_entries=1) as store:
        store.put([1], make_cache(2))
        store.put([2], make_cache(3))
        assert store.fetch([1, 4]) == (None, [1, 4])
        assert store.fetch([2, 4])[1] == [4]
        next(tmp_path.glob("*.safetensors")).write_bytes(b"malformed")
        assert store.fetch([2, 4]) == (None, [2, 4])


def test_resume_uses_existing_filename_index_and_falls_back(tmp_path, monkeypatch):
    # Write prior-format files directly; no manifest or raw tokens on disk.
    tag = sha256(b"model-a").hexdigest()

    def checkpoint(tokens, value):
        data = struct.pack(f"<{len(tokens)}I", *tokens)
        path = tmp_path / f"kv1-{tag}-{len(tokens)}-{sha256(data).hexdigest()}.safetensors"
        cache_module.save_prompt_cache(str(path), make_cache(value))
        return path

    shorter = checkpoint([1, 2], 3)
    longest = checkpoint([1, 2, 3], 5)
    checkpoint([4, 5], 7)  # Same length as shorter, different digest.
    longest.write_bytes(b"corrupt")
    (tmp_path / f"kv1-{tag}-9oops-invalid.safetensors").touch()
    os.utime(shorter, ns=(1, 1))

    class Prompt(list):
        def __init__(self, tokens):
            super().__init__(tokens)
            self.slices = []

        def __getitem__(self, index):
            if isinstance(index, slice):
                self.slices.append(index)
            return super().__getitem__(index)

    with PrefixKVStore(tmp_path, "model-a") as store:
        def no_glob(*args, **kwargs):
            raise AssertionError("resume must not enumerate the directory")

        monkeypatch.setattr(Path, "glob", no_glob)
        prompt = Prompt([1, 2, 3, 4])
        restored, rest = store.fetch(prompt)
        assert rest == [3, 4]
        assert restored[0].state[0].tolist() == make_cache(3)[0].state[0].tolist()
        assert prompt.slices == [slice(None, 3), slice(2, None)]
        assert shorter.stat().st_mtime_ns > 1
        assert store.fetch(prompt, min_prefix=2) == (None, prompt)


def test_checkpoint_catalog_stops_probing_evicted_paths(tmp_path, monkeypatch):
    with PrefixKVStore(tmp_path, "model-a", max_entries=1) as store:
        store.put([1], make_cache(2))
        store.put([1, 2], make_cache(3))
        load = cache_module.load_prompt_cache
        loads = []

        def record_load(path):
            loads.append(Path(path))
            return load(path)

        monkeypatch.setattr(cache_module, "load_prompt_cache", record_load)
        assert store.fetch([1, 3]) == (None, [1, 3])
        assert not loads
        assert store.fetch([1, 2, 3])[1] == [3]
        assert loads == list(tmp_path.glob("*.safetensors"))


def test_cache_directory_is_private_and_has_one_writer(tmp_path):
    tmp_path.chmod(0o755)
    with pytest.raises(ValueError, match="private"):
        PrefixKVStore(tmp_path, "model-a")
    tmp_path.chmod(0o700)
    with PrefixKVStore(tmp_path, "model-a"):
        with pytest.raises(OSError):
            PrefixKVStore(tmp_path, "model-a")


def test_stock_cache_hook_prefers_disk_after_restart(tmp_path):
    class Generator:
        def __init__(self, model_provider, prompt_cache):
            self.model_provider = model_provider
            self.prompt_cache = prompt_cache

        def _tokenize(self, tokenizer, request, args):
            return [1, 2, 3], [[1, 2, 3]], ["assistant"], "normal"

    provider = SimpleNamespace(
        model_key=(str(tmp_path), None, None),
        is_distributed=False,
        cli_args=SimpleNamespace(
            model=str(tmp_path), host="127.0.0.1", adapter_path=None,
            draft_model=None, trust_remote_code=False,
        ),
    )
    (tmp_path / "config.json").write_text("{}")
    server = SimpleNamespace(ResponseGenerator=Generator, mx=mx,
                             LRUPromptCache=cache_module.LRUPromptCache)
    install_prefix_kv(server, tmp_path / "cache", "test")
    first = Generator(provider, cache_module.LRUPromptCache(max_size=0))
    with first.prompt_cache.store:
        prompt, _, kinds, _ = first._tokenize(None, None, None)
        first.prompt_cache.insert_cache(provider.model_key, prompt[:-1],
                                        make_cache(3), cache_type=kinds[0])
        assert first.prompt_cache.nbytes == 0

    restarted = Generator(provider, cache_module.LRUPromptCache(max_size=0))
    with restarted.prompt_cache.store:
        state, rest = restarted.prompt_cache.fetch_nearest_cache(provider.model_key, prompt)
        assert state[0].offset == 2
        assert rest == [3]
        assert restarted.prompt_cache.fetch_nearest_cache(("other", None, None), prompt) == (None, prompt)

    (tmp_path / "config.json").write_text('{"updated":true}')
    changed = Generator(provider, cache_module.LRUPromptCache(max_size=0))
    with changed.prompt_cache.store:
        assert changed.prompt_cache.fetch_nearest_cache(provider.model_key, prompt) == (None, prompt)
