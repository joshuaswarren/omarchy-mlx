# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Request-local SSE framing for stock MLX-LM's plain text deltas."""

import json
from json.encoder import encode_basestring_ascii


def text_delta_encoder(make_response):
    """Return a framer for nonempty text-only deltas, or None for other schemas.

    Use the stock response builder once so IDs and other request metadata are
    escaped exactly as on the original path. Check the full final field rather
    than replacing a string that might also occur in earlier metadata.
    """
    payload = json.dumps(make_response("\0", None))
    marker = '"\\u0000"'
    for field, tail in (("content", "}}]}"), ("text", "}]}")):
        if payload.endswith(f'"{field}": {marker}{tail}'):
            prefix = ("data: " + payload[: -len(marker + tail)]).encode("ascii")
            suffix = (tail + "\n\n").encode("ascii")

            def frame(text):
                escaped = encode_basestring_ascii(text).encode("ascii")
                return b"".join((prefix, escaped, suffix))

            return frame
    return None
