#!/usr/bin/env python3
"""mlx_lm_twin_sync: the mlx-lm twin-patch parity gate.

patches/ holds the mlx-lm 0.31.3 serve series and patches/mlx-lm-0.32/ the
same series rebuilt for the mlx-lm 0.32 API line (selected by
scripts/apply-mlx-lm-patches.sh). Patches with the same basename are twins:
they make the same change on two different pinned upstream trees. A twin
pair may diverge only where the two API lines force it, and every such pair
is declared in patches/mlx-lm-twin-sync.json with a reason and the payload
hash of each copy.

The payload of a patch is its ordered (target file, +/-/\\ line) stream -
what the patch adds and removes, whitespace-normalized. @@ offsets, index
lines and context lines are placement: the two pinned trees legitimately
differ there. A pair whose payload matches is in sync even when every hunk
sits at a different offset or the whole file was reindented.

  check   every twin pair is either payload-identical or declared; every
          declared pair's payload hashes still match both copies; every
          declared pair carries a non-TODO reason; no stale entries.
  update  rewrites patches/mlx-lm-twin-sync.json from the working tree,
          keeping the reason of every entry that still diverges. Run it
          after an intentional divergence, then fill in the reason.

Usage:
  mlx_lm_twin_sync.py check
  mlx_lm_twin_sync.py update
Exit: 0 pass / manifest written, 1 gate failure, 2 usage error.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERIES_031 = ROOT / "patches"
SERIES_032 = ROOT / "patches" / "mlx-lm-0.32"
MANIFEST = ROOT / "patches" / "mlx-lm-twin-sync.json"
TODO_REASON = "TODO: justify the divergence or resync the pair"


def patch_payload(path: Path) -> list[tuple[str, str, str]]:
    """(target file, tag, stripped line) for every +/-/\\ line in the patch."""
    lines = path.read_text(encoding="utf-8", errors="surrogateescape").splitlines()
    out: list[tuple[str, str, str]] = []
    cur = None
    in_hunk = False
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            rel = lines[i + 1][4:].split("\t", 1)[0].strip()
            if rel == "/dev/null":
                rel = lines[i][4:].split("\t", 1)[0].strip()
            if rel.startswith(("a/", "b/")):
                rel = rel[2:]
            cur = rel
            in_hunk = False
            i += 2
            continue
        if ln.startswith("@@"):
            in_hunk = True
        elif in_hunk:
            if ln.startswith("+"):
                out.append((cur or "?", "+", ln[1:].strip()))
            elif ln.startswith("-"):
                out.append((cur or "?", "-", ln[1:].strip()))
            elif ln.startswith("\\"):
                out.append((cur or "?", "\\", ln.strip()))
        i += 1
    return out


def payload_hash(path: Path) -> str:
    payload = patch_payload(path)
    digest = hashlib.sha256()
    for rel, tag, line in payload:
        digest.update(f"{tag} {rel}\t{line}\n".encode())
    return digest.hexdigest()


def strip_offsets(path: Path) -> list[str]:
    """The file minus index/blob lines and @@ line numbers."""
    out = []
    for ln in path.read_text(encoding="utf-8", errors="surrogateescape").splitlines():
        if ln.startswith(("index ", "Index: ")):
            continue
        out.append("@@" if ln.startswith("@@") else ln)
    return out


def pair_class(p031: Path, p032: Path) -> str:
    if p031.read_bytes() == p032.read_bytes():
        return "identical"
    if strip_offsets(p031) == strip_offsets(p032):
        return "offsets-only"
    if patch_payload(p031) == patch_payload(p032):
        return "payload-same"
    return "diverged"


def twin_pairs() -> dict[str, tuple[Path, Path]]:
    pairs = {}
    for f in sorted(SERIES_032.glob("*.patch")):
        other = SERIES_031 / f.name
        if other.exists():
            pairs[f.name] = (other, f)
    return pairs


def load_manifest() -> dict:
    if not MANIFEST.is_file():
        return {"version": 1, "diverged": {}}
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def cmd_check() -> int:
    manifest = load_manifest()
    declared = manifest.get("diverged", {})
    pairs = twin_pairs()
    failures = []

    for name, (p031, p032) in pairs.items():
        cls = pair_class(p031, p032)
        if cls != "diverged":
            if name in declared:
                failures.append(
                    f"{name}: declared in {MANIFEST.name} but the pair is {cls} - remove the stale entry"
                )
            continue
        entry = declared.get(name)
        if entry is None:
            failures.append(
                f"{name}: twin pair payload diverged and is not declared in {MANIFEST.name} - "
                f"resync the copies or run mlx_lm_twin_sync.py update and state the reason"
            )
            continue
        if entry.get("sha031") != payload_hash(p031) or entry.get("sha032") != payload_hash(p032):
            failures.append(
                f"{name}: declared pair's payload drifted past its manifest hashes - "
                f"verify both copies carry the intended change, then mlx_lm_twin_sync.py update"
            )
        if not entry.get("reason") or entry["reason"].startswith("TODO"):
            failures.append(f"{name}: manifest entry needs a real reason")

    for name in declared:
        if name not in pairs:
            failures.append(f"{name}: declared in {MANIFEST.name} but no longer a twin pair - remove it")

    counts: dict[str, int] = {}
    for name, (p031, p032) in pairs.items():
        cls = pair_class(p031, p032)
        counts[cls] = counts.get(cls, 0) + 1
    only_031 = len([f for f in SERIES_031.glob("mlx-lm-*.patch")
                    if not (SERIES_032 / f.name).exists()])
    only_032 = len([f for f in SERIES_032.glob("*.patch")
                    if not (SERIES_031 / f.name).exists()])
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"mlx-lm twin sync: {len(pairs)} pairs ({summary}); "
          f"single-series: 0.31.3-only={only_031} 0.32-only={only_032}; "
          f"declared divergences: {len(declared)}")
    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    return 0


def cmd_update() -> int:
    manifest = load_manifest()
    old = manifest.get("diverged", {})
    diverged = {}
    for name, (p031, p032) in twin_pairs().items():
        if pair_class(p031, p032) != "diverged":
            continue
        reason = old.get(name, {}).get("reason", TODO_REASON)
        diverged[name] = {
            "sha031": payload_hash(p031),
            "sha032": payload_hash(p032),
            "reason": reason,
        }
    out = {
        "version": 1,
        "comment": manifest.get(
            "comment",
            "Declared mlx-lm twin-patch divergences (patches/ = 0.31.3 series, "
            "patches/mlx-lm-0.32/ = 0.32 series). sha031/sha032 pin each copy's "
            "normalized +/-/\\ payload; scripts/ci/mlx_lm_twin_sync.py check "
            "fails when either side drifts past them.",
        ),
        "diverged": dict(sorted(diverged.items())),
    }
    MANIFEST.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    todos = [n for n, e in diverged.items() if e["reason"].startswith("TODO")]
    try:
        shown = str(MANIFEST.relative_to(ROOT))
    except ValueError:
        shown = str(MANIFEST)
    print(f"wrote {shown}: {len(diverged)} declared divergences"
          + (f"; {len(todos)} still need a reason: {', '.join(todos)}" if todos else ""))
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] not in ("check", "update"):
        sys.stderr.write(__doc__ or "usage: mlx_lm_twin_sync.py check|update\n")
        return 2
    return cmd_check() if argv[1] == "check" else cmd_update()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
