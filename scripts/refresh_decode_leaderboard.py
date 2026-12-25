#!/usr/bin/env python3
"""R68: regenerate docs/decode-leaderboard.md's table from receipts.

Reads scripts/leaderboard_rows.tsv (one row per leaderboard entry), verifies
each cited receipt exists in omarchy-mplus-private/receipts/ (or omarchy-mlx
receipts/, or an absolute path), spot-checks that the cited decode numbers
appear in the receipt text for verify=1 rows (a presence check — it does not
prove the two arms form a matched pair), ranks by Linux/macOS ratio
ascending, rewrites the table between the LEADERBOARD markers, verifies
prose "row (N)" references against the rendered ranks, and applies the
same receipt-existence check to receipts/ citations in prose and
footnotes outside the markers.

Usage: scripts/refresh_decode_leaderboard.py [--check]
  --check   verify + report only; exit 1 on any drift (missing receipt,
            missing number, or the rendered table differing from the file).
"""
import math, os, re, sys, pathlib, subprocess

ROOT = pathlib.Path(subprocess.check_output(
    ["git", "rev-parse", "--show-toplevel"], cwd=pathlib.Path(__file__).parent,
    text=True).strip())
DOC = ROOT / "docs" / "decode-leaderboard.md"
TSV = ROOT / "scripts" / "leaderboard_rows.tsv"
PRIVATE = pathlib.Path(os.environ.get(
    "OMP_PRIVATE", os.path.expanduser("~/src/omarchy-mplus-private")))

BEGIN = "<!-- LEADERBOARD:BEGIN -->"
END = "<!-- LEADERBOARD:END -->"

def receipt_path(cite):
    p = os.path.expanduser(cite)
    if os.path.exists(p):
        return pathlib.Path(p)
    for base in (PRIVATE / "receipts", ROOT / "receipts"):
        cand = base / cite.removeprefix("receipts/")
        if cand.exists():
            return cand
    return None

def number_present(text, tok):
    tok = tok.lstrip("~")
    return re.search(r"(?<![\d.])%s(?![\d.])" % re.escape(tok), text) is not None

def tok_value(text):
    """A tok/s field as a number, or None when it is not a finite positive one.
    "-" (no pair) is decided by the caller; "~" marks an approximate figure on
    either column, and "nan", "inf" or 0 would otherwise crash float()/the
    division or rank a row by a meaningless ratio."""
    try:
        v = float(text.lstrip("~"))
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None

def main():
    check = "--check" in sys.argv
    rows, problems = [], []
    for ln, line in enumerate(TSV.read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split("\t")
        if len(f) != 8:
            problems.append(f"{TSV}:{ln}: expected 8 fields, got {len(f)}")
            continue
        mac, linux, macos, model, ctx, cite, note, verify = f
        texts = []
        for one in cite.split(";"):
            path = receipt_path(one.strip())
            if path is None:
                problems.append(f"{mac} ({model}): receipt not found: {one}")
                continue
            if path.is_dir():
                texts.append("\n".join(f.read_text(errors="replace")
                             for f in path.rglob("*") if f.is_file()))
            else:
                texts.append(path.read_text(errors="replace"))
        if verify == "1" and texts:
            text = "\n".join(texts)
            for label, tok in (("Linux", linux), ("macOS", macos)):
                if tok != "-" and not number_present(text, tok):
                    problems.append(
                        f"{mac} ({model}): {label} {tok} not found in {cite}")
        if linux == "-" or macos == "-":
            ratio = None
        else:
            lv, mv = tok_value(linux), tok_value(macos)
            ratio = lv / mv if lv is not None and mv is not None else None
            if ratio is None:
                problems.append(
                    f"{mac} ({model}): tok/s fields must be finite positive "
                    f"numbers, got linux={linux!r} macos={macos!r}")
        rows.append(dict(mac=mac, linux=linux, macos=macos, model=model,
                         ctx=ctx, cite=cite, note=note, ratio=ratio))

    ranked = sorted((r for r in rows if r["ratio"] is not None),
                    key=lambda r: r["ratio"])
    ranked += [r for r in rows if r["ratio"] is None]

    out = ["| Rank | Mac | Linux dec tok/s | macOS dec tok/s | ratio | "
           "2B or 4B | ctx | Receipt path |",
           "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(ranked, 1):
        ratio = f'**{r["ratio"]:.3f}**' if r["ratio"] is not None else "—"
        cite = r["cite"]
        out.append(
            f'| {i} | {r["mac"]} | {r["linux"]} | {r["macos"]} | {ratio} | '
            f'{r["model"]} | {r["ctx"]} | {cite} ({r["note"]}) |')

    doc = DOC.read_text()
    if BEGIN not in doc or END not in doc:
        print(f"markers missing in {DOC}", file=sys.stderr)
        return 2
    prose = doc[:doc.index(BEGIN)] + doc[doc.index(END):]
    by_len = sorted(enumerate(ranked, 1),
                    key=lambda p: len(p[1]["mac"].split(" (")[0]),
                    reverse=True)
    for m in re.finditer(r"([^\n]*?)\s+row \((\d+)\)", prose):
        ctx, rank = m.group(1).lower(), int(m.group(2))
        for i, r in by_len:
            name = r["mac"].split(" (")[0].lower()
            if re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(name), ctx):
                if i != rank:
                    problems.append(
                        f"{DOC}: \"row ({rank})\" names {r['mac']} but it ranks {i}")
                break
    # Footnotes and prose cite receipts too; apply the same existence check
    # as TSV rows so an unverifiable citation cannot pass --check.
    for m in re.finditer(r"receipts/[\w./-]+", prose):
        cite_in_prose = m.group(0).rstrip(".,;:!?)")
        if not cite_in_prose.removeprefix("receipts/").rstrip("/"):
            continue  # template text like `receipts/...`, not a citation
        if receipt_path(cite_in_prose) is None:
            problems.append(
                f"{DOC}: prose cites missing receipt: {cite_in_prose}")
    new = doc[:doc.index(BEGIN)] + BEGIN + "\n" + "\n".join(out) + "\n" \
        + doc[doc.index(END):]
    if check:
        if new != doc:
            problems.append(f"{DOC}: table differs from regenerated output")
        for p in problems:
            print("DRIFT:", p)
        print(f"{len(rows)} rows checked, {len(problems)} problem(s)")
        return 1 if problems else 0
    for p in problems:
        print("WARN:", p)
    if new != doc:
        DOC.write_text(new)
        print(f"rewrote {DOC}")
    else:
        print("table already current")
    return 1 if problems else 0

if __name__ == "__main__":
    sys.exit(main())
