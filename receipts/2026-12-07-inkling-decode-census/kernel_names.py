#!/usr/bin/env python3
"""ComputeKernel enum ordinals -> names, from compute.h (one name per enumerator)."""
import re
import sys

src = open(sys.argv[1]).read()
body = src[src.index("enum class ComputeKernel"):]
body = body[body.index("{") + 1: body.index("};")]
body = re.sub(r"//[^\n]*", "", body)
body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
index = 0
for item in body.split(","):
    item = item.strip()
    if not item:
        continue
    name, _, value = item.partition("=")
    if value.strip():
        index = int(value.strip(), 0)
    print(index, name.strip())
    index += 1
