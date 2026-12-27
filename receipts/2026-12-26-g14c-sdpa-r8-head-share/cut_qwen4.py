"""Cut Qwen4-35B-A3B-4bit to 8 layers (6 linear, 2 full attention, the model's own 3:1 mix) with HTTP range reads.

Source layer 1 is skipped because it carries the n-gram table. Every tensor is copied byte for byte. The text such a model
writes means nothing; it exists to time decode with the real layer shapes.
"""
import hashlib
import json
import struct
import urllib.request
from pathlib import Path

REVISION = "8f55c0174eea7d6ee46ccaefdc1b59b219800209"
BASE = f"https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/resolve/{REVISION}"
SOURCE_LAYERS = [0, 2, 4, 3, 5, 6, 8, 7]
OUT = Path("qwen4-cut8")
OUT.mkdir(exist_ok=True)


def fetch(name, start=None, end=None):
    headers = {} if start is None else {"Range": f"bytes={start}-{end - 1}"}
    with urllib.request.urlopen(urllib.request.Request(f"{BASE}/{name}", headers=headers), timeout=120) as reply:
        data = reply.read()
    assert start is None or len(data) == end - start, (name, start, end, len(data))
    return data


config = json.loads(fetch("config.json"))
text = config.get("text_config", config)
source_types = text["layer_types"]
text["num_hidden_layers"] = len(SOURCE_LAYERS)
text["layer_types"] = [source_types[i] for i in SOURCE_LAYERS]
text["ple_layer_ids"] = []
text.pop("mtp", None)
(OUT / "config.json").write_text(json.dumps(config, indent=1))
for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"):
    try:
        (OUT / name).write_bytes(fetch(name))
    except urllib.error.HTTPError as error:
        print("skipped", name, error.code)

renamed = {}
for key in json.loads(fetch("model.safetensors.index.json"))["weight_map"].items():
    name, shard = key
    head, dot, tail = name.partition(".layers.")
    if dot and "mtp" not in name:
        layer, rest = tail.split(".", 1)
        if int(layer) in SOURCE_LAYERS:
            renamed.setdefault(shard, {})[name] = f"{head}.layers.{SOURCE_LAYERS.index(int(layer))}.{rest}"
    elif not dot and "mtp" not in name and "ngram" not in name and "ple" not in name and "vision_tower" not in name:
        renamed.setdefault(shard, {})[name] = name

plan, offset = [], 0
for shard, names in sorted(renamed.items()):
    size = struct.unpack("<Q", fetch(shard, 0, 8))[0]
    header = json.loads(fetch(shard, 8, 8 + size))
    for old, new in sorted(names.items(), key=lambda item: header[item[0]]["data_offsets"][0]):
        begin, end = header[old]["data_offsets"]
        plan.append((new, header[old], shard, 8 + size + begin, 8 + size + end, offset))
        offset += end - begin
header = {new: {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [at, at + end - start]} for new, info, _, start, end, at in plan}
blob = json.dumps(header).encode()
blob += b" " * (-len(blob) % 8)
print(f"{len(plan)} tensors, {offset / 1e9:.2f} GB", flush=True)
digest = hashlib.sha256()
with open(OUT / "model.safetensors", "wb") as out:
    def write(data):
        digest.update(data)
        out.write(data)

    write(struct.pack("<Q", len(blob)) + blob)
    for new, _, shard, start, end, _ in plan:
        for at in range(start, end, 1 << 27):
            write(fetch(shard, at, min(end, at + (1 << 27))))
print("CUT-COMPLETE sha256", digest.hexdigest(), flush=True)
