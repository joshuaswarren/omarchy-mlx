import json
import sys

names = None
order = []
seen = set()
with open(sys.argv[1]) as fh:
    for line in fh:
        r = json.loads(line)
        if r["k"] == "kn":
            names = r["names"]
        elif r["k"] == "d":
            e = r["e"]
            if e not in seen:
                seen.add(e)
                order.append(e)
print(len(order))
for i, e in enumerate(order, 1):
    print(i, names[e])
