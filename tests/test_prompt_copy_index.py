# SPDX-License-Identifier: MIT
"""Exact proposal and committed-window parity for the prompt-copy scheduler."""

import random
import unittest

from scripts.omarchy_maya import PromptCopy


def _oracle(tokens, minimum, maximum, count):
    if count <= 0 or len(tokens) <= minimum:
        return []
    suffix = tokens[-minimum:]
    ends = [end for end in range(minimum, len(tokens))
            if tokens[end - minimum:end] == suffix][-4:]
    for width in range(maximum, minimum - 1, -1):
        query = tokens[-width:]
        for end in reversed(ends):
            if end >= width and tokens[end - width:end] == query:
                return tokens[end:end + count]
    return []


class TestPromptCopyIndex(unittest.TestCase):
    def test_prefill_matches_incremental_index_and_does_not_alias(self):
        for minimum in (1, 2, 3, 4, 7):
            for length in (0, minimum - 1, minimum, minimum + 1, 73):
                with self.subTest(minimum=minimum, length=length):
                    source = [i % 4 for i in range(length)]
                    from_prompt = PromptCopy(source, minimum, 32)
                    incremental = PromptCopy((), minimum, 32)
                    for token in source:
                        incremental.append(token)
                    self.assertEqual(from_prompt.ends, incremental.ends)
                    self.assertEqual(from_prompt.tokens, incremental.tokens)
                    source.append(9000)
                    self.assertEqual(len(from_prompt.tokens), length)
                    for token in (0, 1, 2, 3):
                        from_prompt.append(token)
                        incremental.append(token)
                    self.assertEqual(from_prompt.ends, incremental.ends)

    def test_exact_proposals_on_incremental_commits(self):
        rng = random.Random(719)
        fixtures = [
            [5] * 50,
            [i % 7 for i in range(74)],
            [rng.randrange(5) for _ in range(79)],
            [9, 2, 3, 8, 2, 3, 7, 2, 3, 6, 2, 3, 5, 2, 3, 0, 9, 2, 3],
        ]
        for stream in fixtures:
            for minimum, maximum in ((2, 2), (2, 3), (3, 32), (4, 7)):
                for initial in (0, 13, len(stream)):
                    tokens = stream[:initial]
                    copy = PromptCopy(iter(tokens), minimum, maximum)
                    for i in range(initial, len(stream) + 1):
                        for count in (-1, 0, 1, 3, 7):
                            self.assertEqual(copy.propose(count),
                                             _oracle(tokens, minimum, maximum, count),
                                             (minimum, maximum, initial, i, count))
                        if i < len(stream):
                            copy.append(stream[i])
                            tokens.append(stream[i])

    def test_long_match_can_beat_a_newer_partial_match(self):
        long = list(range(50000, 50040))
        near = [1] + long[-21:]
        for maximum, expected in ((3, [101]), (21, [101]), (22, [100]), (40, [100]), (90, [100])):
            tokens = long + [100] + near + [101] + long
            self.assertEqual(PromptCopy(tokens, 3, maximum).propose(1), expected)
            tokens = long + [100] + long + [101] + long
            self.assertEqual(PromptCopy(tokens, 3, maximum).propose(1), [101])

    def test_evicts_old_suffix_and_prefers_latest_exact_tie(self):
        tokens = [42, 1, 2, 100, 0, 1, 2, 101, 0, 1, 2, 102,
                  0, 1, 2, 103, 42, 1, 2, 104, 42, 1, 2, 105, 42, 1, 2]
        copy = PromptCopy(tokens, 2, 3)
        self.assertEqual(copy.ends[(1, 2)], [11, 15, 19, 23])
        self.assertEqual(copy.propose(1), [105])
