#!/usr/bin/env python3
"""Regenerate receipts/README.md — one line per receipt directory.

Fixes from the wB4 review of #2275:
- privacy: internal hostnames in descriptions are normalized to machine
  models (jwm1 -> 13-inch M1 (G13G), jw16 -> 16-inch M1 Max (G13C),
  jwm2 -> M2 Max (G14C)); unknown hostnames redact to <host>.
- format: heading whitespace (including newlines) collapses to single
  spaces, so every entry stays one line.
- preservation: a directory with no markdown heading keeps its existing
  description from the current index instead of degrading to the dirname.
"""
import os, re, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
RECEIPTS = os.path.join(ROOT, "..", "receipts")

HOST_MAP = {
    "jwm1": "13-inch M1 (G13G)",
    "jw16": "16-inch M1 Max (G13C)",
    "jwm2": "M2 Max (G14C)",
    "jw14m2": "M2",
}
WS = re.compile(r"\s+")


def normalize(text):
    text = WS.sub(" ", text or "").strip()
    for host, model in HOST_MAP.items():
        text = re.sub(r"\b%s\b" % host, model, text)
    # any other internal-looking host token redacts
    text = re.sub(r"\bjw[a-z0-9]+\b", "<host>", text)
    return text


def first_heading(d):
    for name in ["README.md"] + sorted(
        f for f in os.listdir(d) if f.endswith(".md") and f != "README.md"
    ):
        p = os.path.join(d, name)
        try:
            for line in open(p, encoding="utf-8", errors="replace"):
                m = re.match(r"^#\s+(.+)", line)
                if m:
                    return normalize(m.group(1).lstrip("# ").strip())
        except OSError:
            continue
    return None


def existing_descriptions():
    """Baseline = main's index (the last human-curated descriptions), not the
    branch's own output; fragments (table rows from a previous bad walk) are
    skipped so they never resurrect."""
    import subprocess
    try:
        proc = subprocess.run(
            ["git", "show", "origin/main:receipts/README.md"],
            capture_output=True, text=True, cwd=ROOT)
    except OSError as exc:  # git itself cannot run
        raise SystemExit(f"gen-receipt-index: cannot read the baseline index ({exc})")
    if proc.returncode != 0:
        raise SystemExit(
            "gen-receipt-index: cannot read the baseline index "
            f"(git show failed: {proc.stderr.strip() or 'no stderr'}); refusing "
            "to write an index that degrades every preserved description to a dirname")
    raw = proc.stdout
    out = {}
    for line in raw.splitlines():
        m = re.match(r"^- \[([^\]]+)\]\(\1/\) — (.*)$", line)
        if m and not m.group(2).lstrip().startswith("|"):
            out[m.group(1)] = normalize(m.group(2))
    return out


def main():
    old = existing_descriptions()
    dirs = sorted(
        d for d in os.listdir(RECEIPTS)
        if os.path.isdir(os.path.join(RECEIPTS, d))
    )
    lines = ["# Receipt index", "",
             "One line per receipt directory. Generated; see docs for the repo's",
             "receipt standard.", ""]
    for d in dirs:
        desc = first_heading(os.path.join(RECEIPTS, d))
        if not desc:
            desc = normalize(old.get(d, d))
        lines.append(f"- [{d}]({d}/) — {desc}")
    open(os.path.join(RECEIPTS, "README.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"indexed {len(dirs)} directories")


if __name__ == "__main__":
    main()
