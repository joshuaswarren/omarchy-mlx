"""Build the NLL text: plain-text extracts of long English Wikipedia articles, joined in a fixed order."""
import json
import sys
import urllib.parse
import urllib.request

TITLES = ["World War II", "History of mathematics", "Evolution", "Roman Empire", "Industrial Revolution",
          "Photosynthesis", "French Revolution", "Computer", "Ancient Egypt", "Climate change"]


def extract(title):
    q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "format": "json",
                                "titles": title, "redirects": 1})
    req = urllib.request.Request("https://en.wikipedia.org/w/api.php?" + q, headers={"User-Agent": "wdn-nll/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        pages = json.load(r)["query"]["pages"]
    return next(iter(pages.values()))["extract"]


parts = [extract(t) for t in TITLES]
with open(sys.argv[1], "w", encoding="utf-8") as fh:
    fh.write("\n\n".join(parts))
print("articles", len(parts), "chars", sum(len(p) for p in parts))
