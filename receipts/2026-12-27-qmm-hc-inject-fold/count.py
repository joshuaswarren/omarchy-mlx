#!/usr/bin/env python3
"""Dispatches by kernel of one arm A and one arm B step timeline, and the difference per token."""
import collections
import json
import re
import sys

src, a, b, tokens = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
body = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\n\};", open(src).read(), re.S)[1]
names = re.findall(r"^\s*(\w+)\s*(?:=[^,]*)?,", re.sub(r"//[^\n]*", "", body), re.M)


def read(path):
    n = collections.Counter()
    for line in open(path):
        e = json.loads(line)
        if e.get("k") == "meta":
            assert not e.get("dropped") and not e.get("busy_dropped"), e
        if e.get("kind") == "cmd_record" and e.get("sub") == "dispatch":
            n[names[e["d"]]] += 1
    return n


A, B = read(a), read(b)
print("total dispatches A", sum(A.values()), "B", sum(B.values()),
      "fewer per token", (sum(A.values()) - sum(B.values())) / tokens)
for k in sorted(set(A) | set(B)):
    if A[k] != B[k]:
        print(f"  {k}: A {A[k]} B {B[k]} per token {(B[k] - A[k]) / tokens:+.3f}")
