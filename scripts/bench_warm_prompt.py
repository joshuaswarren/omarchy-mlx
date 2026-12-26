#!/usr/bin/env python3
"""Before/after microbenchmark for the ergo warm-prompt table.

Workload mirrors multi-agent serve: `agents` conversations sharing one
system prompt, each growing a user+assistant turn at a time. Every turn
renders the closed conversation (append-only) and needs its token ids.

  before: encode(closed + marker) fresh every turn — O(history) per turn
  after:  WarmPrompt.tokens(closed) + stored marker ids — the stored
          boundary-bounded prefix is reused, only the new span is encoded

The arms run interleaved (A B B A ...) on the same renders and the run
aborts on any id mismatch, so the measured difference is the table alone.

Usage: python3 scripts/bench_warm_prompt.py [--agents N] [--turns N]
       [--turn-chars N] [--reps N] [--tokenizer DIR]
"""
import argparse
import json
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "serve"))

from mlx_omarchy_ergo.warm_prompt import WarmPrompt, encode_rendered

LABELS = {"system": "System", "user": "User", "assistant": "Assistant"}
MARKER = "\nAssistant<ctrl0><ctrl1>"
BOUNDARY = "<ctrl100>"


def render(messages):
    """The ergo chat template of tests/fixtures/ergo/weights.py, closed form."""
    out = []
    for i, m in enumerate(messages):
        out.append(("\n" if i else "") + LABELS[m["role"]] + "<ctrl0>"
                   + ("<ctrl1><ctrl2>" if m["role"] == "assistant" else "")
                   + m["content"] + BOUNDARY)
    return "".join(out)


def make_encoder(vocab_size=32_000, seed=0):
    """A deterministic encoder with O(text) cost: control tokens are atomic
    (special tokens, as in the real tokenizer), the rest word-splits like a
    fast tokenizer's shape."""
    rng = random.Random(seed)
    common = {w: rng.randrange(vocab_size) for w in
              ("the a is are was were of to and in that it for on as at by an be this have from or one had "
               "not but what all they we when your can said there use each which she do how their if will up "
               "you terse question answer about x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 ask say context round step").split()}
    specials = {f"<ctrl{n}>": vocab_size + n for n in range(256)}

    def encode(text, add_special_tokens=True):
        ids, pieces = [], []
        i = 0  # split control tokens out so they are atomic, like special tokens
        for m in __import__("re").finditer(r"<ctrl\d+>", text):
            pieces.extend(text[i:m.start()].split())
            pieces.append(m.group(0))
            i = m.end()
        pieces.extend(text[i:].split())
        for piece in pieces:
            got = specials.get(piece, common.get(piece))
            if got is None:
                got = sum(ord(c) for c in piece) % vocab_size
            ids.append(got)
        return ids

    return encode


def load_encode(path):
    if path is None:
        return make_encoder()
    tokenizers = __import__("tokenizers")
    tok = tokenizers.Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
    return lambda s, add_special_tokens=True: tok.encode(
        s, add_special_tokens=add_special_tokens).ids


class BenchTokenizer:
    """Tokenizer-shaped view over a bench encoder so the arms observe the
    same special-token policy calls run.py makes. Neither the synthetic
    vocab nor the ergo fixture has a BOS-inserting post-processor, so
    ``bos_token`` stays unset and ``encode_rendered`` passes ``True``."""

    bos_token = None

    def __init__(self, encode):
        self._encode = encode

    def encode(self, text, add_special_tokens=True):
        return self._encode(text, add_special_tokens=add_special_tokens)


def conversation(rng, turns, turn_chars):
    """`turns` closed renders of one growing conversation."""
    words = ("the a is are was were of to and in that it for on as at by an be this have from or one had not "
             "but what all they we when your can said there use each which she do how their if will up").split()
    messages = [{"role": "system", "content": "you are terse"}]
    out = []
    for i in range(turns):
        messages.append({"role": "user", "content": " ".join(
            rng.choice(words) for _ in range(max(1, turn_chars // 5)))})
        out.append(render(messages))
        messages.append({"role": "assistant", "content": " ".join(
            rng.choice(words) for _ in range(max(1, turn_chars // 5)))})
    return out


def before_arm(closeds, encode, marker_ids):
    """The retired path, verbatim: the full generation render encoded as
    one string, per turn — not the spliced form the new path produces."""
    return [encode(text + MARKER) for text in closeds]


def after_arm(closeds, encode, marker_ids):
    warm = WarmPrompt(encode, boundary=BOUNDARY)
    ids = [warm.tokens(text) + marker_ids for text in closeds]
    return ids, (warm.hits, warm.extensions, warm.misses)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--agents", type=int, default=4, help="interleaved conversations")
    p.add_argument("--turns", type=int, default=24, help="closed renders per conversation")
    p.add_argument("--turn-chars", type=int, default=400, help="approx chars per new user/assistant turn")
    p.add_argument("--reps", type=int, default=7, help="measured rounds per arm")
    p.add_argument("--tokenizer", default=None,
                   help="a fixture dir with tokenizer.json; default is the built-in vocab encoder")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()

    tokenizer = BenchTokenizer(load_encode(a.tokenizer))
    encode = lambda text: encode_rendered(tokenizer, text)
    # The marker is a mid-prompt segment, as in run.py: no post-processor
    # specials or a BOS-inserter would break the splice.
    marker_ids = tokenizer.encode(MARKER, add_special_tokens=False)
    rng = random.Random(a.seed)
    convos = [conversation(rng, a.turns, a.turn_chars) for _ in range(a.agents)]
    # Interleave the conversations: agent 0 turn 0, agent 1 turn 0, ...
    turns = [c[t] for t in range(a.turns) for c in convos]
    print(f"{a.agents} agents x {a.turns} turns, ~{a.turn_chars} chars/turn; "
          f"prompt at last turn {len(turns[-1])} chars")

    expected = before_arm(turns, encode, marker_ids)  # parity baseline, untimed
    stats, times = [], OrderedDict((arm, []) for arm in ("before", "after"))
    order = ["before", "after", "after", "before"] * a.reps
    for arm in order:
        t0 = time.perf_counter()
        if arm == "before":
            got = before_arm(turns, encode, marker_ids)
        else:
            got, counts = after_arm(turns, encode, marker_ids)
            stats.append(counts)
        times[arm].append(time.perf_counter() - t0)
        if got != expected:
            print(f"PARITY FAILURE: {arm} arm ids differ from fresh encode", file=sys.stderr)
            raise SystemExit(2)

    for arm in ("before", "after"):
        times[arm].sort()
    b, w = times["before"][len(times["before"]) // 2], times["after"][len(times["after"]) // 2]
    print(f"before: {1000 * b / len(turns):.3f} ms/turn   after: {1000 * w / len(turns):.3f} ms/turn   "
          f"speedup {b / w if w else float('inf'):.1f}x")
    if stats:
        hits, extensions, misses = stats[-1]
        print(f"warm table: {hits} exact hits, {extensions} extensions, {misses} full encodes "
              f"over {len(turns)} turns")
    print(json.dumps({"ms_per_turn": {"before": 1000 * b / len(turns), "after": 1000 * w / len(turns)},
                      "speedup": b / w if w else None, "turns": len(turns)}))


if __name__ == "__main__":
    main()
