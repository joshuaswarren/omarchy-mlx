#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract tests for the release-once plan-ref sweep in fused_chain.cpp.

`EagerFusionState::release_completed()` runs once per tape node. The
first version re-walked every plan family on every node and re-released
every finished plan (~5 us per 100 plans, ~2 ms/token on the 9B tape at
714 nodes) because nothing marked a plan as released. Each plan struct
now carries `released`, and every terminal-state guard in the sweep is
`!x.released`-gated with `x.released = true;` set inside.

The v2 regression (crash: `vector::_M_range_check` in RMSNorm::eval_gpu
at T>=96) came from clearing member inputs() unconditionally: claimed
members still dispatch at their own settle position and read inputs()
there. The fix defers pending members through `detachable_members` so
the settle loop detaches them right after their own dispatch. Both
contracts are pinned here at the source level - a GPU run cannot
reproduce either on CI.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FUSED_CHAIN = REPO / "overlay" / "mlx" / "backend" / "omarchy" / "fused_chain.cpp"


def _release_completed_body(src: str) -> str:
    start = src.index("void release_completed() {")
    depth, i = 0, src.index("{", start)
    for j in range(i, len(src)):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                return src[i : j + 1]
    raise AssertionError("release_completed() has no balanced body")


def _struct_body(src: str, name: str) -> str:
    m = re.search(r"struct %s \{" % name, src)
    assert m, f"{name} not found"
    depth, i = 0, m.end() - 1
    for j in range(i, len(src)):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                return src[i : j + 1]
    raise AssertionError(f"{name} has no balanced body")


class ReleaseOnceContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = FUSED_CHAIN.read_text(encoding="utf-8")
        cls.body = _release_completed_body(cls.src)

    def test_every_terminal_guard_is_release_once(self):
        guards = re.findall(
            r"if \(\((\w+)\.(?:state|fired)[^)]*\) &&\s*!\1\.released\)"
            r" \{\s*\1\.released = true;",
            self.body,
        )
        self.assertGreaterEqual(len(guards), 20)
        leftover = re.findall(r"if \(\w+\.(?:state ==|fired[^&])", self.body)
        self.assertEqual(leftover, [])

    def test_every_swept_struct_carries_the_flag(self):
        swept = set(re.findall(r"== (\w+)::State::", self.body))
        swept.add("SdpaOutgateFold")  # fired-flag plan, no State enum
        self.assertGreaterEqual(len(swept), 20)
        for name in swept:
            with self.subTest(struct=name):
                self.assertIn("released", _struct_body(self.src, name))

    def test_pending_members_detach_after_their_own_dispatch(self):
        # The crashing v2 cleared member inputs() unconditionally. The
        # fix defers: unscheduled members with no data are recorded in
        # detachable_members and the settle loop detaches them right
        # after their own dispatch.
        self.assertIn("detachable_members.insert", self.body)
        self.assertIn("a.status() != array::Status::unscheduled", self.body)
        self.assertIn("es.detachable_members.count(n.id())", self.src)
        self.assertIn("n.detach()", self.src)


if __name__ == "__main__":
    unittest.main()
