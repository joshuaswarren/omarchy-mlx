"""Precomputed-bytes streaming BPE detokenizer (Joshua #18301, 7x headroom hunt).

The serve loop calls ``detokenizer.add_token`` plus ``last_segment`` for every
token of every request, on both the streaming and the continuous-batch paths.
``BPEStreamingDetokenizer`` (mlx-lm 0.32 ``tokenizer_utils.py``) re-maps the
accumulated piece string through the byte-decoder dict one character at a
time on every token: ~4-10 dict probes, a bytearray build, a utf-8 decode and
two ``_byte_decoder()`` calls per token, plus a second char walk in
``finalize``. A piece's byte mapping is a pure function of the piece string,
so all of it can be precomputed once at init into a ``token id -> bytes``
table; the per-token path then only appends bytes and decodes them.

Reference semantics, pure Python, no mlx import: ``FastBPEStreamingDetokenizer``
is constructed from the same ``tokenizer`` (``len`` +
``convert_ids_to_tokens``) and exposes the same public surface as the stock
class — ``reset``, ``add_token``, ``finalize``, ``text``, ``tokens``,
``offset``, ``last_segment`` — with identical output on every token order.

1. Piece->bytes table. For each vocab id the byte sequence
   ``_decode_bytes(piece)`` produces is computed once. It is NOT the plain
   byte-decoder image: upstream's ``res = byte_decoder.get(c, False);
   if res: ...`` treats a mapped byte of 0 as a miss and emits the raw
   character's utf-8 instead, so 'Ā' (which maps to byte 0x00) yields
   b'\\xc4\\x80'. The table stores exactly what the original loop emits,
   quirk included.
2. Lone-space holdback. Stock holds a token back when the whole piece is a
   single character that byte-maps to 32 (the 'Ġ' space): it can be trimmed
   only once the next piece arrives. The flag is precomputed per id.
3. Held-back bytes stay bytes. ``_unflushed`` accumulates the per-piece byte
   strings directly, so the partial-utf-8 holdback (a flush ends in U+FFFD)
   is decided on identical bytes and the decoded text is identical.
4. ``finalize`` quirk preserved. Upstream's finalize maps each unflushed
   *character* through the decoder directly — different code with different
   behavior for byte-0 pieces ('Ā' -> b'\\x00', not the add_token fallback
   bytes) and a KeyError on unmapped chars. ``FastBPE`` therefore keeps the
   unflushed piece string too and runs the identical char loop at finalize;
   that path runs once per request, so the exactness costs nothing.
5. Parity contract. For any token stream: ``text``, ``last_segment``,
   ``tokens`` and ``offset`` agree with ``StockBPE`` after every
   ``add_token`` and after ``finalize``, including the padded-vocab ``"!"``
   fallback, space trimming on the first flushed segment, multi-byte pieces
   split across the holdback boundary, and a ``reset`` mid-stream.
   ``StockBPE`` below is a verbatim vendoring of the upstream class and is
   the honest baseline for the benchmark.
"""

from __future__ import annotations

import functools
from typing import List


# --- vendored stock baseline (mlx-lm 0.32 tokenizer_utils.py, verbatim) ---


@functools.lru_cache(maxsize=1)
def _byte_decoder():
    """See https://github.com/openai/gpt-2/blob/master/src/encoder.py for the rationale."""
    char_to_bytes = {}
    limits = [
        0,
        ord("!"),
        ord("~") + 1,
        ord("¡"),
        ord("¬") + 1,
        ord("®"),
        ord("ÿ") + 1,
    ]
    n = 0
    for i, (start, stop) in enumerate(zip(limits, limits[1:])):
        if i % 2 == 0:
            for b in range(start, stop):
                char_to_bytes[chr(2**8 + n)] = b
                n += 1
        else:
            for b in range(start, stop):
                char_to_bytes[chr(b)] = b
    return char_to_bytes


class StockBPE:
    """Byte-identical copy of ``BPEStreamingDetokenizer`` minus the ABC."""

    def __init__(self, tokenizer):
        ids = list(range(len(tokenizer)))
        self.tokenmap = tokenizer.convert_ids_to_tokens(ids)

        self.reset()

    def reset(self):
        self.offset = 0
        self._unflushed = ""
        self.text = ""
        self.tokens = []

    def _decode_bytes(self, seq):
        byte_decoder = _byte_decoder()
        barr = bytearray()
        for c in seq:
            res = byte_decoder.get(c, False)
            if res:
                barr.append(res)
            else:
                barr.extend(bytes(c, "utf-8"))
        return barr.decode("utf-8", "replace")

    def _maybe_trim_space(self, current_text):
        if len(current_text) == 0:
            return current_text
        elif current_text[0] != " ":
            return current_text
        elif not self.text:
            return current_text[1:]
        return current_text

    def add_token(self, token):
        self.tokens.append(token)
        # Undocumented fallback from #418, likely for a padded model vocab.
        v = self.tokenmap[token] if token < len(self.tokenmap) else "!"
        self._unflushed += v
        text = self._decode_bytes(self._unflushed)

        # For multi-byte utf-8 wait until they are complete
        # For single spaces wait until the next token to clean it if needed
        if not text.endswith("\ufffd") and not (
            len(v) == 1 and _byte_decoder().get(v[0]) == 32
        ):
            self.text += self._maybe_trim_space(text)
            self._unflushed = ""

    def finalize(self):
        byte_decoder = _byte_decoder()
        current_text = bytearray(byte_decoder[c] for c in self._unflushed).decode(
            "utf-8",
            "replace",
        )
        self.text += self._maybe_trim_space(current_text)
        self._unflushed = ""

    @property
    def last_segment(self):
        text = self.text
        segment = text[self.offset :]
        self.offset = len(text)
        return segment


# --- fast path ---


class FastBPE:
    """``StockBPE`` with the per-token byte mapping precomputed per piece."""

    def __init__(self, tokenizer):
        ids = list(range(len(tokenizer)))
        self.tokenmap = tokenizer.convert_ids_to_tokens(ids)
        decoder = _byte_decoder()
        # `decoder.get(c, False)` must stay falsy-tested: a char mapped to
        # byte 0 takes the utf-8 fallback, exactly like the stock loop.
        self._piece_bytes = []
        for piece in self.tokenmap:
            barr = bytearray()
            for c in piece:
                res = decoder.get(c, False)
                if res:
                    barr.append(res)
                else:
                    barr.extend(bytes(c, "utf-8"))
            self._piece_bytes.append(bytes(barr))
        self._lone_space = [
            len(piece) == 1 and decoder.get(piece[0]) == 32
            for piece in self.tokenmap
        ]
        self._bang_bytes = self._piece_for("!")

        self.reset()

    def _piece_for(self, piece):
        barr = bytearray()
        for c in piece:
            res = _byte_decoder().get(c, False)
            if res:
                barr.append(res)
            else:
                barr.extend(bytes(c, "utf-8"))
        return bytes(barr)

    def reset(self):
        self.offset = 0
        self._unflushed = ""       # piece string, for finalize's char loop
        self._unflushed_b = b""    # same bytes, for the hot decode
        self.text = ""
        self.tokens = []

    def _maybe_trim_space(self, current_text):
        if len(current_text) == 0:
            return current_text
        elif current_text[0] != " ":
            return current_text
        elif not self.text:
            return current_text[1:]
        return current_text

    def add_token(self, token):
        self.tokens.append(token)
        # Undocumented fallback from #418, likely for a padded model vocab.
        if token < len(self.tokenmap):
            v = self.tokenmap[token]
            pb = self._piece_bytes[token]
            space = self._lone_space[token]
        else:
            v = "!"
            pb = self._bang_bytes
            space = False
        self._unflushed += v
        self._unflushed_b += pb
        text = self._unflushed_b.decode("utf-8", "replace")

        # For multi-byte utf-8 wait until they are complete
        # For single spaces wait until the next token to clean it if needed
        if not text.endswith("\ufffd") and not space:
            self.text += self._maybe_trim_space(text)
            self._unflushed = ""
            self._unflushed_b = b""

    def finalize(self):
        # Byte-for-byte the stock char loop, quirks included (see module doc).
        byte_decoder = _byte_decoder()
        current_text = bytearray(byte_decoder[c] for c in self._unflushed).decode(
            "utf-8",
            "replace",
        )
        self.text += self._maybe_trim_space(current_text)
        self._unflushed = ""
        self._unflushed_b = b""

    @property
    def last_segment(self):
        text = self.text
        segment = text[self.offset :]
        self.offset = len(text)
        return segment
