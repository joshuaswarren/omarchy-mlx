#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""coreglass_spec_bundle: hold the Coreglass numerics and rounding spec
pack to its committed CI receipt.

omarchy-mlx judges every pull request against a pinned Coreglass checkout
(the `joshuaswarren/coreglass` step of
.github/workflows/kernel-numerics.yml). The pack that defines the numerics
and rounding invariants, specs/numerics.json, is part of that judgment:
when a coreglass bump deletes it, edits a bound or rewrites a rounding
vector, the CI receipt this repository commits for the pack must be
refreshed in the same change, so the drift is a reviewed decision instead
of a silent one.

The receipt directory receipts/2026-12-30-g14-coreglass-numerics-spec-ci/
holds:

- coreglass-v1-numerics.json  the pack, byte for byte, as the pinned
  Coreglass commit ships it;
- receipt.json  the CI receipt: schema
  omarchy/coreglass-numerics-spec-receipt/v1, the pinned coreglass commit,
  the sha256 of the pack copy and its invariant count.

check compares the checkout's pack against that receipt and fails (exit 1,
one finding per line) when the pack or the receipt is missing or stale: a
pin that moved, a pack that no longer matches its recorded bytes, a receipt
whose digest no longer matches the copy, or a pack that stopped being the
v1 numerics pack. negative-control plants every one of those failures in a
temporary tree and requires the same verdict logic to reject them. emit
refreshes the receipt from a Coreglass checkout after a reviewed bump.

Usage:
  coreglass_spec_bundle.py check [--specs DIR] [--receipt DIR] [--workflow FILE]
  coreglass_spec_bundle.py negative-control
  coreglass_spec_bundle.py emit [--specs DIR] [--out DIR]

Exit: 0 pass, 1 gate failure, 2 usage error. Standard library only: the
pack is judged by receipt equality, not by importing coreglass.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = "joshuaswarren/coreglass"
COREGLASS_REF = "945c2ea542bfe1e6d2eb7935bab711382cc64553"
WORKFLOW = ".github/workflows/kernel-numerics.yml"
SPEC_PATH = "specs/numerics.json"
RECEIPT_DIR = Path("receipts/2026-12-30-g14-coreglass-numerics-spec-ci")
BUNDLE_NAME = "coreglass-v1-numerics.json"
RECEIPT_NAME = "receipt.json"
RECEIPT_SCHEMA = "omarchy/coreglass-numerics-spec-receipt/v1"
PACK_SCHEMA = "coreglass/spec-pack/v1"
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
# The same shape coreglass/spec_check.py requires of an invariant id.
INVARIANT_ID = re.compile(r"[A-Z][A-Z0-9]*(-[A-Z0-9]+)+\Z")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pack_bytes(doc) -> bytes:
    return (json.dumps(doc, indent=1) + "\n").encode("utf-8")


def receipt_for(raw: bytes, count: int) -> dict:
    """The CI receipt for a pack copy of `raw` with `count` invariants."""
    return {
        "schema": RECEIPT_SCHEMA,
        "pack": "numerics",
        "coreglass_ref": COREGLASS_REF,
        "spec_sha256": sha256_bytes(raw),
        "invariants": count,
        "source": f"{REPO} {SPEC_PATH}",
        "generated": date.today().isoformat(),
    }


def workflow_with(ref: str = COREGLASS_REF) -> str:
    """The shape of the checkout step the pin is read from."""
    return (
        "      - uses: actions/checkout@v4\n"
        "        with:\n"
        f"          repository: {REPO}\n"
        f"          ref: {ref}\n"
        "          path: .work/coreglass\n"
        "          persist-credentials: false\n"
    )


def workflow_refs(text: str) -> list[str]:
    """The ref of every `joshuaswarren/coreglass` checkout step, in order."""
    lines = text.splitlines()
    refs = []
    for i, line in enumerate(lines):
        if line.strip() != f"repository: {REPO}":
            continue
        indent = len(line) - len(line.lstrip(" "))
        for probe in lines[i + 1:]:
            if not probe.strip():
                continue
            if len(probe) - len(probe.lstrip(" ")) < indent:
                break
            found = re.match(r"\s*ref:\s*(\S+)\s*(?:#.*)?$", probe)
            if found:
                refs.append(found.group(1))
                break
    return refs


def pack_problems(doc) -> list[str]:
    """What disqualifies `doc` as the Coreglass v1 numerics pack."""
    if not isinstance(doc, dict):
        return [f"pack: expected an object with schema {PACK_SCHEMA}, got {type(doc).__name__}"]
    problems = []
    if doc.get("schema") != PACK_SCHEMA:
        problems.append(f"pack: schema must be {PACK_SCHEMA}, got {doc.get('schema')!r}")
    if doc.get("pack") != "numerics":
        problems.append(f"pack: pack must be numerics, got {doc.get('pack')!r}")
    invariants = doc.get("invariants")
    if not isinstance(invariants, list) or not invariants:
        problems.append("pack: invariants is missing or empty — a pack with "
                        "nothing to gate must fail, not pass")
        return problems
    seen = set()
    for i, inv in enumerate(invariants):
        ident = inv.get("id") if isinstance(inv, dict) else None
        if not isinstance(ident, str) or not INVARIANT_ID.fullmatch(ident):
            problems.append(f"pack: invariants[{i}] has no valid invariant id ({ident!r})")
        elif ident in seen:
            problems.append(f"pack: duplicate invariant id {ident!r}")
        else:
            seen.add(ident)
    return problems


def invariants_of(doc) -> dict:
    if not isinstance(doc, dict) or not isinstance(doc.get("invariants"), list):
        return {}
    return {inv["id"]: inv for inv in doc["invariants"]
            if isinstance(inv, dict) and isinstance(inv.get("id"), str)
            and INVARIANT_ID.fullmatch(inv["id"])}


def diff_lines(committed, upstream) -> list[str]:
    """Name every invariant the upstream pack adds, drops or changes."""
    lines = []
    ours, theirs = invariants_of(committed), invariants_of(upstream)
    for ident in sorted(set(theirs) - set(ours)):
        lines.append(f"added {ident}")
    for ident in sorted(set(ours) - set(theirs)):
        lines.append(f"removed {ident}")
    for ident in sorted(set(ours) & set(theirs)):
        if json.dumps(ours[ident], sort_keys=True) != json.dumps(theirs[ident], sort_keys=True):
            keys = sorted(k for k in set(ours[ident]) | set(theirs[ident])
                          if json.dumps(ours[ident].get(k)) != json.dumps(theirs[ident].get(k)))
            lines.append(f"changed {ident} ({', '.join(keys)})")
    return lines


def receipt_problems(path: Path):
    """Load the CI receipt; returns (doc, problems). doc is None when the
    receipt is absent or unreadable, so digest checks are skipped."""
    try:
        raw = path.read_bytes()
    except OSError:
        return None, [(
            f"missing: the CI receipt {path} is absent; refresh it with "
            "scripts/ci/coreglass_spec_bundle.py emit"
        )]
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        return None, [f"stale: the CI receipt {path} is not valid JSON: {exc}"]
    if not isinstance(doc, dict):
        return None, [
            f"stale: the CI receipt {path} must be an object with schema {RECEIPT_SCHEMA}",
        ]
    problems = []
    if doc.get("schema") != RECEIPT_SCHEMA:
        problems.append(f"stale: the CI receipt {path}: schema must be {RECEIPT_SCHEMA}, "
                        f"got {doc.get('schema')!r}")
    if not isinstance(doc.get("coreglass_ref"), str) or not HEX40.fullmatch(doc["coreglass_ref"]):
        problems.append(f"stale: the CI receipt {path}: coreglass_ref must be a 40-hex "
                        f"commit, got {doc.get('coreglass_ref')!r}")
    if not isinstance(doc.get("spec_sha256"), str) or not HEX64.fullmatch(doc["spec_sha256"]):
        problems.append(f"stale: the CI receipt {path}: spec_sha256 must be a 64-hex "
                        f"digest, got {doc.get('spec_sha256')!r}")
    count = doc.get("invariants")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        problems.append(f"stale: the CI receipt {path}: invariants must be a positive "
                        f"count, got {count!r}")
    return doc, problems


def check(specs, receipt_dir, workflow_text: str) -> list[str]:
    """Every finding that makes the bundle missing or stale; empty is green.
    `specs` is the specs/ folder of the Coreglass checkout under review."""
    specs, receipt_dir = Path(specs), Path(receipt_dir)
    problems = []

    refs = workflow_refs(workflow_text)
    if not refs:
        problems.append(f"missing: {WORKFLOW} has no {REPO} checkout to pin")
    for ref in refs:
        if ref != COREGLASS_REF:
            problems.append(f"stale: {WORKFLOW} pins coreglass {ref} but the gate pins "
                            f"{COREGLASS_REF}; move the gate and the receipt in the "
                            "same change")

    receipt, receipt_bad = receipt_problems(receipt_dir / RECEIPT_NAME)
    problems += receipt_bad

    upstream = specs / "numerics.json"
    if not specs.is_dir():
        problems.append(f"missing: no Coreglass checkout at {specs}; CI checks out "
                        f"{REPO} at {COREGLASS_REF} to .work/coreglass, or pass --specs")
    elif not upstream.is_file():
        problems.append(f"missing: {SPEC_PATH} is absent from the Coreglass checkout at "
                        f"{specs}; the numerics and rounding pack is gone")

    bundle_raw = None
    try:
        bundle_raw = (receipt_dir / BUNDLE_NAME).read_bytes()
    except OSError:
        problems.append(f"missing: the committed pack copy {receipt_dir / BUNDLE_NAME} "
                        "is absent; refresh it with scripts/ci/coreglass_spec_bundle.py emit")
    upstream_raw = None
    if upstream.is_file():
        try:
            upstream_raw = upstream.read_bytes()
        except OSError as exc:
            problems.append(f"stale: cannot read {upstream}: {exc}")

    if bundle_raw is not None and upstream_raw is not None:
        if bundle_raw != upstream_raw:
            problems += stale_copy(upstream_raw, bundle_raw, upstream, receipt_dir)
        else:
            problems += receipt_matches(receipt, bundle_raw, receipt_dir)
    elif bundle_raw is None and upstream_raw is not None:
        problems += live_pack_problems(upstream_raw)

    if receipt is not None and refs and all(r == COREGLASS_REF for r in refs) \
            and receipt.get("coreglass_ref") != COREGLASS_REF:
        problems.append(f"stale: the CI receipt pins coreglass {receipt.get('coreglass_ref')!r} "
                        f"but the workflow pins {COREGLASS_REF}; refresh the receipt")
    return problems


def stale_copy(upstream_raw: bytes, bundle_raw: bytes, upstream: Path, receipt_dir: Path):
    """The checkout's pack no longer matches the committed copy."""
    note = ""
    try:
        moved = diff_lines(json.loads(bundle_raw.decode("utf-8")),
                           json.loads(upstream_raw.decode("utf-8")))
        if moved:
            shown = ", ".join(moved[:6])
            if len(moved) > 6:
                shown += f" (+{len(moved) - 6} more)"
            note = f"; {shown}"
    except (ValueError, UnicodeDecodeError):
        pass
    return [(
        f"stale: the pinned pack {upstream} differs from the CI receipt copy "
        f"{receipt_dir / BUNDLE_NAME}{note}; refresh the receipt with "
        "scripts/ci/coreglass_spec_bundle.py emit"
    )]


def receipt_matches(receipt, bundle_raw: bytes, receipt_dir: Path) -> list[str]:
    """The copy is byte-identical to the pack; hold the receipt to it."""
    problems = []
    digest = sha256_bytes(bundle_raw)
    if receipt is not None:
        if receipt.get("spec_sha256") != digest:
            problems.append(f"stale: the CI receipt records spec_sha256 "
                            f"{receipt.get('spec_sha256')!r} but "
                            f"{receipt_dir / BUNDLE_NAME} hashes to {digest}; refresh "
                            "the receipt")
        try:
            doc = json.loads(bundle_raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            doc = None
        if doc is not None:
            live = len(doc.get("invariants") or [])
            if receipt.get("invariants") != live:
                problems.append(f"stale: the CI receipt counts {receipt.get('invariants')!r} "
                                f"invariants but {receipt_dir / BUNDLE_NAME} carries {live}; "
                                "refresh the receipt")
            problems += [f"{SPEC_PATH}: {p}" for p in pack_problems(doc)]
    return problems


def live_pack_problems(upstream_raw: bytes) -> list[str]:
    """Judge the checkout's pack even when the committed copy is gone."""
    try:
        doc = json.loads(upstream_raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return []
    return [f"{SPEC_PATH}: {p}" for p in pack_problems(doc)]


class Fixture:
    """A temporary tree with the shape the gate reads."""

    def __init__(self, root, ref: str = COREGLASS_REF):
        self.root = Path(root)
        self.specs = self.root / "specs"
        self.receipt = self.root / "receipt"
        self.specs.mkdir(parents=True)
        self.receipt.mkdir()
        self.doc = demo_pack()
        self.write_pack(self.doc)
        self.write_bundle()
        self.write_receipt(receipt_for(self.pack_bytes, len(self.doc["invariants"])))
        self.workflow_text = workflow_with(ref)

    def write_pack(self, doc):
        self.pack_bytes = pack_bytes(doc)
        (self.specs / "numerics.json").write_bytes(self.pack_bytes)

    def write_bundle(self):
        (self.receipt / BUNDLE_NAME).write_bytes(self.pack_bytes)

    def write_receipt(self, doc):
        (self.receipt / RECEIPT_NAME).write_text(json.dumps(doc, indent=1) + "\n")

    def live_receipt(self):
        return json.loads((self.receipt / RECEIPT_NAME).read_text())

    def problems(self, **over) -> list[str]:
        return check(over.get("specs", self.specs), self.receipt,
                     over.get("workflow", self.workflow_text))


def demo_pack() -> dict:
    """A small valid v1 numerics pack for the negative control."""
    return {
        "schema": PACK_SCHEMA,
        "pack": "numerics",
        "title": "synthetic negative-control pack",
        "invariants": [
            {"id": "NUM-DEMO-BIT", "kind": "ulp", "statement": "same stored bits",
             "prov": "policy", "dtypes": ["f16"], "max_ulp": 0, "bitwise": True},
            {"id": "RND-DEMO-NEAREST", "kind": "rounding",
             "statement": "nearest fp16 number, ties to even", "prov": "documented",
             "format": "f16", "mode": "nearest-even",
             "vectors": [{"input": "0x1.002p+0", "bits": "0x3c00"}]},
        ],
    }


def cmd_negative_control() -> int:
    """Plant missing and stale cases in temporary trees; the verdict logic
    CI runs must reject each one with its failure class named. The tree is
    never touched: every case lives under its own TemporaryDirectory."""
    cases = [
        ("the clean fixture", None, lambda fixture: fixture.problems()),
        ("a deleted upstream pack", "missing", deleted_upstream),
        ("an edited upstream pack", "stale", edited_upstream),
        ("an unreadable upstream pack", "stale", unreadable_upstream),
        ("a moved workflow pin", "stale", moved_pin),
        ("a deleted receipt", "missing", lambda fixture: delete_receipt(fixture)),
        ("a tampered receipt digest", "stale", tampered_digest),
        ("a receipt pinned to another commit", "stale", receipt_other_ref),
        ("a deleted pack copy", "missing", lambda fixture: delete_bundle(fixture)),
        ("a pack that is not the v1 numerics pack", "pack", broken_pack),
        ("a missing Coreglass checkout", "missing", missing_checkout),
    ]
    failures = []
    for name, wanted, plant in cases[1:]:
        with tempfile_dir() as tmp:
            problems = plant(Fixture(tmp))
        if not any(wanted in p for p in problems):
            failures.append(f"{name}: wanted a {wanted} finding, got "
                            f"{problems or 'an accepted change'}")

    with tempfile_dir() as tmp:
        clean = Fixture(tmp).problems()
    if clean:
        print("coreglass-spec-bundle: the clean fixture must pass, got:", file=sys.stderr)
        for line in clean:
            print(f"  {line}", file=sys.stderr)
        return 1

    if failures:
        print("coreglass-spec-bundle: planted cases were accepted:", file=sys.stderr)
        for line in failures:
            print(f"  {line}", file=sys.stderr)
        return 1
    print(f"coreglass-spec-bundle: planted cases all rejected ({len(cases) - 1} planted)")
    return 0


def tempfile_dir():
    return tempfile.TemporaryDirectory()


def deleted_upstream(fixture):
    (fixture.specs / "numerics.json").unlink()
    return fixture.problems()


def edited_upstream(fixture):
    doc = copy.deepcopy(fixture.doc)
    doc["invariants"][0]["max_ulp"] = 1
    doc["invariants"][1]["vectors"][0]["bits"] = "0x3c01"
    fixture.write_pack(doc)
    return fixture.problems()


def unreadable_upstream(fixture):
    (fixture.specs / "numerics.json").write_bytes(b"{ not json")
    return fixture.problems()


def moved_pin(fixture):
    return fixture.problems(workflow=workflow_with("e" * 40))


def delete_receipt(fixture):
    (fixture.receipt / RECEIPT_NAME).unlink()
    return fixture.problems()


def tampered_digest(fixture):
    doc = fixture.live_receipt()
    doc["spec_sha256"] = "0" * 64
    fixture.write_receipt(doc)
    return fixture.problems()


def receipt_other_ref(fixture):
    doc = fixture.live_receipt()
    doc["coreglass_ref"] = "d" * 40
    fixture.write_receipt(doc)
    return fixture.problems()


def delete_bundle(fixture):
    (fixture.receipt / BUNDLE_NAME).unlink()
    return fixture.problems()


def broken_pack(fixture):
    bad = {"schema": "coreglass/spec-pack/v0", "pack": "numerics",
           "invariants": [{"id": "NUM-DUP"}, {"id": "NUM-DUP"}]}
    fixture.write_pack(bad)
    fixture.write_bundle()
    fixture.write_receipt(receipt_for(fixture.pack_bytes, len(bad["invariants"])))
    return fixture.problems()


def missing_checkout(fixture):
    return fixture.problems(specs=fixture.root / "absent")


def cmd_check(args) -> int:
    try:
        workflow_text = Path(args.workflow).read_text(encoding="utf-8")
    except OSError as exc:
        print(f"coreglass-spec-bundle: missing: cannot read the workflow "
              f"{args.workflow}: {exc}", file=sys.stderr)
        return 1
    problems = check(args.specs, args.receipt, workflow_text)
    if problems:
        print(f"coreglass-spec-bundle: {len(problems)} finding(s):", file=sys.stderr)
        for line in problems:
            print(f"coreglass-spec-bundle: {line}", file=sys.stderr)
        return 1
    count = len(json.loads((Path(args.receipt) / BUNDLE_NAME)
                           .read_bytes().decode("utf-8")).get("invariants") or [])
    print(f"coreglass-spec-bundle: the numerics and rounding pack is fresh at "
          f"{COREGLASS_REF} ({count} invariants)")
    return 0


def cmd_emit(args) -> int:
    upstream = Path(args.specs) / "numerics.json"
    raw = upstream.read_bytes()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"{upstream} is not valid JSON: {exc}") from exc
    bad = pack_problems(doc)
    if bad:
        raise ValueError("; ".join(bad))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / BUNDLE_NAME).write_bytes(raw)
    receipt = receipt_for(raw, len(doc["invariants"]))
    (out / RECEIPT_NAME).write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(f"coreglass-spec-bundle: wrote {out / BUNDLE_NAME} and {out / RECEIPT_NAME}")
    print(f"coreglass-spec-bundle: {len(doc['invariants'])} invariants, "
          f"spec_sha256 {receipt['spec_sha256']}, coreglass {COREGLASS_REF}")
    print("coreglass-spec-bundle: review the copy diff, update the receipt README "
          "date, and commit both files")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(
        description="hold the Coreglass numerics and rounding spec pack to its "
                    "committed CI receipt")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_check = sub.add_parser(
        "check", help="hold the checkout's pack to the committed CI receipt")
    p_check.add_argument("--specs", default=str(ROOT / ".work/coreglass/specs"),
                         help="the specs/ folder of the Coreglass checkout")
    p_check.add_argument("--receipt", default=str(ROOT / RECEIPT_DIR),
                         help="the committed receipt directory")
    p_check.add_argument("--workflow", default=str(ROOT / WORKFLOW),
                         help="the workflow that pins the Coreglass commit")
    sub.add_parser("negative-control",
                   help="planted missing and stale cases must fail")
    p_emit = sub.add_parser("emit",
                            help="refresh the CI receipt from a Coreglass checkout")
    p_emit.add_argument("--specs", default=str(ROOT / ".work/coreglass/specs"),
                        help="the specs/ folder of the Coreglass checkout")
    p_emit.add_argument("--out", default=str(ROOT / RECEIPT_DIR),
                        help="the committed receipt directory")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "check":
            return cmd_check(args)
        if args.cmd == "negative-control":
            return cmd_negative_control()
        return cmd_emit(args)
    except (ValueError, OSError) as exc:
        print(f"coreglass-spec-bundle: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
