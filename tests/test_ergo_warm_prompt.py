"""WarmPrompt (mlx_omarchy_ergo.warm_prompt): the pre-tokenized prompt table.

The boundary splice is checked against token ids, so the tests pin three
things: the returned ids are always exactly encode(text); an extending
render encodes only the appended span; and any boundary that does not
tokenize atomically on BOTH sides of the splice is refused into a full
encode. The last class runs on the tiny Ergo fixture tokenizer (a real
WordLevel tokenizer with the release's control tokens as special tokens)
when the `tokenizers` wheel is installed.
"""

import re
import sys
import unittest
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "serve"))
sys.path.insert(0, str(REPO / "tests" / "fixtures" / "ergo"))

from mlx_omarchy_ergo.warm_prompt import WarmPrompt, encode_rendered, probe_warm  # noqa: E402

LABELS = {"system": "System", "user": "User", "assistant": "Assistant"}


def render(messages, gen=False, thinking=True):
    """The ergo chat template of fixtures/ergo/weights.py, in Python."""
    out = []
    for i, m in enumerate(messages):
        out.append(("\n" if i else "") + LABELS[m["role"]] + "<ctrl0>"
                   + ("<ctrl1><ctrl2>" if m["role"] == "assistant" else "")
                   + m["content"] + "<ctrl100>")
    if gen:
        out.append("\nAssistant<ctrl0><ctrl1>" + ("" if thinking else "<ctrl2>"))
    return "".join(out)


def convo(turns):
    """`turns` closed renders of a growing conversation."""
    messages = [{"role": "system", "content": "you are terse"}]
    out = []
    for i in range(turns):
        messages.append({"role": "user", "content": f"question {i} about x{i}"})
        out.append(render(messages))
        messages.append({"role": "assistant", "content": f"answer {i} is y{i}"})
    return out


class Counting:
    """An encode that counts calls and encoded characters."""

    def __init__(self, inner):
        self.inner, self.calls, self.chars = inner, 0, 0

    def __call__(self, text):
        self.calls += 1
        self.chars += len(text)
        return self.inner(text)


def byte_encode(text):
    """One id per character; no merges — the baseline encode."""
    return [ord(c) for c in text]


def make_encoder(atomic=(), merges=()):
    """Greedy encode: longest `atomic` string first, then a `merges` char pair,
    then the character alone. Models a BPE that may merge across a bad boundary."""

    def encode(text):
        ids, i = [], 0
        while i < len(text):
            for s in sorted(atomic, key=len, reverse=True):
                if text.startswith(s, i):
                    ids.append(10000 + len(s))
                    i += len(s)
                    break
            else:
                pair = text[i:i + 2]
                if pair in merges:
                    ids.append(20000 + ord(pair[0]) + ord(pair[1]))
                    i += 2
                else:
                    ids.append(ord(text[i]))
                    i += 1
        return ids

    return encode


class Table(unittest.TestCase):
    def test_an_exact_repeat_pays_no_encode(self):
        enc = Counting(byte_encode)
        warm = WarmPrompt(enc, boundary="<ctrl100>")
        text = render([{"role": "user", "content": "hi"}])
        self.assertEqual(warm.tokens(text), enc.inner(text))
        calls = enc.calls
        self.assertEqual(warm.tokens(text), enc.inner(text))
        self.assertEqual((enc.calls, warm.hits), (calls, 1))

    def test_a_growing_conversation_encodes_only_the_new_suffix(self):
        enc = Counting(byte_encode)
        warm = WarmPrompt(enc, boundary="<ctrl100>")
        renders = convo(4)
        warm.tokens(renders[0])
        for prev, text in zip(renders, renders[1:]):
            before = enc.chars
            self.assertEqual(warm.tokens(text), enc.inner(text))
            # The extension encodes the boundary marker plus the appended span, never the history again.
            self.assertEqual(enc.chars - before, len("<ctrl100>") + len(text) - len(prev))
        self.assertEqual(warm.extensions, 3)

    def test_the_ids_are_always_exactly_the_encode(self):
        warm = WarmPrompt(byte_encode, boundary="<ctrl100>")
        for text in convo(6):
            self.assertEqual(warm.tokens(text), byte_encode(text))

    def test_a_wrong_boundary_only_loses_the_speedup(self):
        warm = WarmPrompt(byte_encode, boundary="<ctrl99>")
        for text in convo(3):
            self.assertEqual(warm.tokens(text), byte_encode(text))
        self.assertEqual(warm.extensions, 0)

    def test_a_render_not_ending_on_the_marker_is_not_extended(self):
        warm = WarmPrompt(byte_encode, boundary="<ctrl100>")
        warm.tokens("User<ctrl0>hi")  # no closing marker
        self.assertEqual(warm.tokens("User<ctrl0>hi<ctrl100>\nUser<ctrl0>lo<ctrl100>"),
                         byte_encode("User<ctrl0>hi<ctrl100>\nUser<ctrl0>lo<ctrl100>"))
        self.assertEqual(warm.extensions, 0)

    def test_a_boundary_the_marker_merges_past_is_refused(self):
        # 'b' is not atomic: it merges with a following 'c' into one id.
        warm = WarmPrompt(make_encoder(merges={"bc"}), boundary="b")
        warm.tokens("xab")
        got = warm.tokens("xabc")
        self.assertEqual(got, make_encoder(merges={"bc"})("xabc"))
        self.assertEqual(warm.extensions, 0)

    def test_a_boundary_merged_into_the_previous_tail_is_refused(self):
        # 'ab' merges, so a stored render ending in "ab" does not END with
        # encode("b"): the boundary's own ids are not at the tail.
        warm = WarmPrompt(make_encoder(merges={"ab"}), boundary="b")
        warm.tokens("xab")
        self.assertEqual(warm.tokens("xabc"), make_encoder(merges={"ab"})("xabc"))
        self.assertEqual(warm.extensions, 0)

    def test_an_alternating_agent_pair_still_extends_each_conversation(self):
        warm = WarmPrompt(byte_encode, boundary="<ctrl100>")
        conv_a, conv_b = convo(3), convo(3)
        conv_b = [t.replace("question", "ask").replace("answer", "say") for t in conv_b]
        warm.tokens(conv_a[0])
        warm.tokens(conv_b[0])
        for a, b in zip(conv_a[1:], conv_b[1:]):
            self.assertEqual(warm.tokens(a), byte_encode(a))
            self.assertEqual(warm.tokens(b), byte_encode(b))
        self.assertEqual(warm.extensions, 4)

    def test_the_lru_bound_drops_the_oldest_render(self):
        warm = WarmPrompt(byte_encode, boundary="<ctrl100>", capacity=2)
        renders = convo(3)
        for text in renders:
            warm.tokens(text)
        self.assertEqual(len(warm._entries), 2)
        warm.tokens("unrelated<ctrl100>")
        self.assertNotIn(renders[0], warm._entries)

    def test_zero_capacity_keeps_every_call_a_miss(self):
        enc = Counting(byte_encode)
        warm = WarmPrompt(enc, boundary="<ctrl100>", capacity=0)
        text = render([{"role": "user", "content": "hi"}])
        self.assertEqual(warm.tokens(text), enc.inner(text))
        self.assertEqual(warm.tokens(text), enc.inner(text))
        self.assertEqual((warm.hits, enc.calls), (0, 3))


class Boundary(unittest.TestCase):
    def test_ends_on_boundary(self):
        warm = WarmPrompt(byte_encode, boundary="<ctrl100>")
        ids = byte_encode("x<ctrl100>")
        self.assertTrue(warm.ends_on_boundary(ids))
        self.assertFalse(warm.ends_on_boundary(ids[:-1] + [1]))

    def test_no_boundary_means_no_extensions(self):
        warm = WarmPrompt(byte_encode)
        self.assertEqual(warm.boundary_ids(), [])
        for text in convo(3):
            warm.tokens(text)
        self.assertEqual(warm.extensions, 0)


class RenderedPolicy(unittest.TestCase):
    """encode_rendered mirrors stream_generate's string-prompt policy: a
    post-processor that inserts BOS must not add a second one when the
    render already starts with bos_token text."""

    class BosTok:
        bos_token = "<s>"

        def encode(self, text, add_special_tokens=True):
            ids = [ord(c) for c in text]
            return ([9] + ids) if add_special_tokens else ids

    class NoBos:
        bos_token = None

        def encode(self, text, add_special_tokens=True):
            ids = [ord(c) for c in text]
            return ([9] + ids) if add_special_tokens else ids

    def test_bos_starting_render_gets_no_second_bos(self):
        tok = self.BosTok()
        self.assertEqual(encode_rendered(tok, "<s>hi"), [ord(c) for c in "<s>hi"])

    def test_non_bos_render_takes_the_post_processor_bos(self):
        tok = self.BosTok()
        self.assertEqual(encode_rendered(tok, "hi"), [9, ord("h"), ord("i")])

    def test_missing_bos_token_attr_means_specials_always(self):
        tok = self.NoBos()
        self.assertEqual(encode_rendered(tok, "hi"), [9, ord("h"), ord("i")])


class Probe(unittest.TestCase):
    """probe_warm: the --chat probe must build a table whose spliced ids
    equal apply_chat_template's own ids. The fake tokenizer refuses an
    empty conversation and returns ids under tokenize=True — the two
    shapes that left the probe dead and the table unmade."""

    class FakeTok:
        """apply_chat_template/encode stand-in over the fixture's render()."""

        def __init__(self, bos=False):
            self._vocab = {}
            self._bos = bos

        def _id(self, tok):
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab) + 10
            return self._vocab[tok]

        def encode(self, text, add_special_tokens=True):
            # Control tokens are atomic, everything else splits on
            # whitespace — every piece boundary is already token-aligned.
            ids = []
            for piece in re.split(r"(<ctrl\d+>)", text):
                if piece.startswith("<ctrl"):
                    ids.append(self._id(piece))
                else:
                    ids.extend(self._id(w) for w in piece.split())
            if add_special_tokens and self._bos:
                ids.insert(0, 1)
            return ids

        def apply_chat_template(self, messages, add_generation_prompt=False,
                                tokenize=True, **_kw):
            if not messages:
                raise ValueError("Cannot apply chat template to an empty conversation")
            text = render(messages, gen=add_generation_prompt)
            return self.encode(text, add_special_tokens=False) if tokenize else text

    def test_the_table_engages_and_splices_the_template_ids(self):
        tok = self.FakeTok()
        got = probe_warm(tok, {})
        self.assertIsNotNone(got)
        table, marker_ids = got
        messages = [{"role": "system", "content": "you are terse"}]
        for i in range(4):
            messages.append({"role": "user", "content": f"question {i}"})
            closed = tok.apply_chat_template(messages, add_generation_prompt=False,
                                             tokenize=False)
            full = tok.apply_chat_template(messages, add_generation_prompt=True)
            self.assertEqual(table.tokens(closed) + marker_ids, full)
            messages.append({"role": "assistant", "content": f"answer {i}"})

    def test_a_bos_post_processor_does_not_leak_an_extra_bos(self):
        # apply_chat_template ids never carry post-processor specials; the
        # table's encode must not add one either.
        tok = self.FakeTok(bos=True)
        table, marker_ids = probe_warm(tok, {})
        messages = [{"role": "user", "content": "hi"}]
        closed = tok.apply_chat_template(messages, add_generation_prompt=False,
                                         tokenize=False)
        ids = table.tokens(closed)
        self.assertNotEqual(ids[0], 1)  # the post-processor's BOS id
        full = tok.apply_chat_template(messages, add_generation_prompt=True)
        self.assertEqual(ids + marker_ids, full)

    def test_a_template_that_does_not_compose_probes_to_none(self):
        class Reorder(self.FakeTok):
            def apply_chat_template(self, messages, add_generation_prompt=False,
                                    tokenize=True, **kw):
                out = super().apply_chat_template(
                    messages, add_generation_prompt=add_generation_prompt,
                    tokenize=False, **kw)
                if add_generation_prompt:
                    out = "PRE" + out  # the open render does not extend the closed one
                return out
        self.assertIsNone(probe_warm(Reorder(), {}))


class ErgoTokenizer(unittest.TestCase):
    def test_parity_with_the_fixture_tokenizer_on_the_real_template(self):
        tokenizers = pytest.importorskip("tokenizers")
        import tempfile

        import weights

        with tempfile.TemporaryDirectory() as tmp:
            weights.write_tokenizer(tmp)
            tok = tokenizers.Tokenizer.from_file(str(Path(tmp) / "tokenizer.json"))
        enc = Counting(lambda s: tok.encode(s).ids)
        warm = WarmPrompt(enc, boundary="<ctrl100>")
        renders = convo(5)
        for text in renders:
            self.assertEqual(warm.tokens(text), tok.encode(text).ids)
        # The control token is atomic, so every later turn extends; the total
        # encoded text stays under half the naive per-turn history encode.
        self.assertEqual(warm.extensions, len(renders) - 1)
        self.assertLess(enc.chars, sum(len(t) for t in renders) // 2)


if __name__ == "__main__":
    unittest.main()
