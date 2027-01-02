#!/usr/bin/env python3
"""coreglass-kernel-proof-receipts: every registered kernel carries a fresh
Lean 4 proof receipt, or the build fails.

The kernel registry is the pin table in proofs/verify_pin.py: those are the
sources the Lean 4 models in proofs/ (Replay, Dispatch, Barrier) assert
properties of, and the pin docstring already stops their drift. The proof
modules are the [[lean_lib]] entries of proofs/lakefile.toml.

A Lean 4 proof receipt is receipts/**/lean-proof-receipt.json with schema
omarchy/lean-proof-receipt/v1. It records, at the time lake build passed:

  kernels   every registered kernel path with the sha256 of its bytes
  proofs    every proof module with the sha256 of its bytes
  toolchain the proofs/lean-toolchain pin the build used
  proof_commit   the commit whose tree was proven
  coreglass_ref  the coreglass commit the workflow pinned; the pin has one
                 constant, COREGLASS_REF in coreglass_spec_bundle.py, and a
                 receipt that names another commit is stale

Freshness is digest equality: the receipt is fresh for a kernel only if it
recorded the sha256 of the bytes the tree carries now. A commit that moves
kernel bytes after the receipt makes it stale even when the bump is a fix,
because the proof never judged those bytes. Refreshing the receipt is a
delete-and-regenerate, never an edit:

  python3 scripts/ci/coreglass_kernel_proof_receipts.py emit --out receipts/<date>-lean-proof-receipts

There must be exactly one live receipt: an old one kept beside a new one
leaves the gate answer ambiguous, so keeping both is a failure, not history.
Receipts/ keeps the README of each refresh instead.

Usage:
  coreglass_kernel_proof_receipts.py check             exit 0 pass, 1 failure, 2 usage
  coreglass_kernel_proof_receipts.py negative-control  planted missing, stale, and duplicate receipts must fail
  coreglass_kernel_proof_receipts.py mute-audit        the gate itself is not muted (no
                                                       quarantine entry, no skip mark)
  coreglass_kernel_proof_receipts.py emit --out DIR    run lake build, write the receipt and log

check prints one verdict per registered kernel and proof module. The
negative control mutates copies in memory and requires the same verdict
logic to reject them; the tree is never touched.

mute-audit keeps the gate itself unmuted. A stale receipt fails the same
way on every run, so the freshness checks are deterministic, not flaky,
and the quarantine list (tests/quarantine.txt) is the wrong tool: an
entry there turns a real staleness red into a green xfail in the pytest
workflows. The audit fails if the gate's tests are quarantined, carry
skip/xfail marks, or are special-cased by the conftest hook.
"""
import ast
import copy
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

# python3 -P leaves the script's own directory off sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from coreglass_spec_bundle import COREGLASS_REF
finally:
    sys.path.pop(0)

ROOT = Path(__file__).resolve().parents[2]
RECEIPT_NAME = "lean-proof-receipt.json"
SCHEMA = "omarchy/lean-proof-receipt/v1"
GATE_TEST = "tests/test_coreglass_kernel_proof_receipts.py"
QUARANTINE = "tests/quarantine.txt"
# Calls and decorators that silence a test. The audit reads the AST, not
# the text: plain prose and planted example strings may mention quarantine
# or xfail (the guard tests do), and only a real mark mutes one.
MUTE_NAMES = {"skip", "skipIf", "skipUnless", "expectedFailure", "xfail"}


def _dotted_name(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def mute_marks(source):
    """The skip/xfail marks that appear as live code in the module."""
    marks = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for deco in node.decorator_list:
                name = _dotted_name(deco)
                if name and name.rsplit(".", 1)[-1] in MUTE_NAMES:
                    marks.add(name)
        elif isinstance(node, ast.Call):
            name = _dotted_name(node.func)
            if name and name.rsplit(".", 1)[-1] in MUTE_NAMES:
                marks.add(name)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in MUTE_NAMES:
                    marks.add(f"{node.module}.{alias.name}")
    return marks
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
HEX40 = re.compile(r"[0-9a-f]{40}\Z")


def registry():
    """Registered kernels: every source the Lean models pin. The import is
    deliberate: verify_pin.py is the single table, and a gate with its own
    copy would drift the first time a proof is added."""
    sys.path.insert(0, str(ROOT))
    try:
        from proofs.verify_pin import PINS
    finally:
        sys.path.remove(str(ROOT))
    return dict(sorted(PINS.items()))


def proof_modules():
    """Proof modules: the [[lean_lib]] entries of the lakefile, as paths."""
    libs = re.findall(r'\[\[lean_lib\]\]\s*\nname = "([^"]+)"',
                      (ROOT / "proofs/lakefile.toml").read_text(encoding="utf-8"))
    if not libs:
        raise ValueError("proofs/lakefile.toml declares no [[lean_lib]]")
    return sorted(f"proofs/{name}.lean" for name in libs)


def sha256(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def receipts():
    return sorted(ROOT.glob(f"receipts/**/{RECEIPT_NAME}"))


class Failure(ValueError):
    pass


def load_receipt(path, problems):
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        problems.append(f"{path}: unreadable receipt: {exc}")
        return None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        problems.append(f"{path}: schema must be {SCHEMA}")
        return None
    return doc


def entry_map(doc, key, problems, where):
    entries = doc.get(key)
    if not isinstance(entries, list):
        problems.append(f"{where}: {key} must be a list")
        return {}
    out = {}
    for entry in entries:
        if (isinstance(entry, dict) and isinstance(entry.get("path"), str)
                and isinstance(entry.get("sha256"), str) and HEX64.match(entry["sha256"])):
            if entry["path"] in out:
                problems.append(f"{where}: {key} names {entry['path']} twice")
            out[entry["path"]] = entry["sha256"]
        else:
            problems.append(f"{where}: {key} entries need path and a 64-hex sha256")
    return out


def verdict(doc, digests, live_proofs, wanted_kernels, wanted_proofs, where):
    """One list of findings. digests: live kernel sha256 by path (the live
    tree). live_proofs: same for the proof modules. Pure so the tests and
    the negative control judge the same logic CI does."""
    problems = []
    kernels = entry_map(doc, "kernels", problems, where)
    proofs = entry_map(doc, "proofs", problems, where)
    for path in sorted(wanted_kernels):
        if path not in kernels:
            problems.append(f"missing: no proof receipt covers registered kernel {path}")
        elif kernels[path] != digests[path]:
            problems.append(f"stale: {path} changed after the receipt; "
                            "re-run lake build and regenerate it")
    for path in sorted(kernels):
        if path not in wanted_kernels:
            problems.append(f"{where}: kernels names {path}, which is not a "
                            "registered kernel (proofs/verify_pin.py)")
    for path in sorted(wanted_proofs):
        if path not in proofs:
            problems.append(f"missing: no proof receipt covers proof module {path}")
        elif proofs[path] != live_proofs[path]:
            problems.append(f"stale: proof module {path} changed after the "
                            "receipt; re-run lake build and regenerate it")
    for path in sorted(proofs):
        if path not in wanted_proofs:
            problems.append(f"{where}: proofs names {path}, which is not a "
                            "lean_lib in proofs/lakefile.toml")
    if not isinstance(doc.get("toolchain"), str) or not doc["toolchain"].strip():
        problems.append(f"{where}: toolchain must name the proofs/lean-toolchain pin")
    elif doc["toolchain"].strip() != (ROOT / "proofs/lean-toolchain").read_text(encoding="utf-8").strip():
        problems.append(f"stale: the receipt's toolchain no longer matches proofs/lean-toolchain")
    if not isinstance(doc.get("proof_commit"), str) or not HEX40.match(doc["proof_commit"]):
        problems.append(f"{where}: proof_commit must be a 40-hex commit")
    if not isinstance(doc.get("coreglass_ref"), str) or not HEX40.match(doc["coreglass_ref"]):
        problems.append(f"{where}: coreglass_ref must be a 40-hex commit")
    elif doc["coreglass_ref"] != COREGLASS_REF:
        problems.append(f"stale: the receipt names coreglass {doc['coreglass_ref']} but the "
                        f"gate pins {COREGLASS_REF}; re-run lake build and regenerate it")
    return problems


def check(digests=None, live_proofs=None, live=None):
    """Returns the findings; empty means the gate is green."""
    wanted_kernels = registry()
    wanted_proofs = proof_modules()
    digests = digests if digests is not None else {p: sha256(p) for p in wanted_kernels}
    live_proofs = live_proofs if live_proofs is not None else {p: sha256(p) for p in wanted_proofs}
    live = live if live is not None else receipts()
    if not live:
        return ["missing: no Lean 4 proof receipt anywhere under receipts/ "
                f"({RECEIPT_NAME}, schema {SCHEMA}); run the emit mode of "
                "scripts/ci/coreglass_kernel_proof_receipts.py after lake build"]
    if len(live) > 1:
        names = ", ".join(str(p) for p in live)
        return [f"ambiguous: more than one live proof receipt ({names}); a "
                "refresh deletes the receipt it supersedes"]
    where = str(live[0])
    doc = load_receipt(live[0], problems := [])
    if doc is None:
        return problems
    return verdict(doc, digests, live_proofs, wanted_kernels, wanted_proofs, where)


def cmd_check():
    problems = check()
    if problems:
        for problem in problems:
            print(f"FAIL {problem}")
        print("coreglass-kernel-proof-receipts: "
              f"{len(problems)} finding(s)")
        return 1
    print(f"coreglass-kernel-proof-receipts: fresh Lean 4 proof receipt for "
          f"{len(registry())} registered kernel(s), {len(proof_modules())} proof module(s)")
    return 0


def flip(digest):
    return ("0" if digest[0] != "0" else "1") + digest[1:]


def mute_audit(module=None, quarantine=None, conftest=None):
    """Returns the findings; empty means the freshness gate is not muted.

    Injectable paths, like check(): the tests plant copies to prove the
    audit rejects every mute vector it claims to.
    """
    module_path = ROOT / GATE_TEST if module is None else Path(module)
    quarantine_path = ROOT / QUARANTINE if quarantine is None else Path(quarantine)
    conftest_path = ROOT / "tests/conftest.py" if conftest is None else Path(conftest)
    problems = []
    if quarantine_path.is_file():
        muted = [line.strip()
                 for line in quarantine_path.read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.lstrip().startswith("#")
                 and (GATE_TEST in line or Path(GATE_TEST).name in line)]
        if muted:
            names = ", ".join(muted)
            problems.append(f"muted: {GATE_TEST} is quarantined in {QUARANTINE} "
                            f"({names}); a stale receipt fails the same way every "
                            "run, so it is not a flake - regenerate the receipt "
                            "instead of xfail-ing its gate")
    else:
        problems.append(f"{QUARANTINE}: missing; the quarantine list must exist "
                        "so the audit can prove the gate is not on it")
    if not module_path.is_file():
        problems.append(f"{GATE_TEST}: missing; the freshness gate's tests "
                        "must exist for the audit to vouch for them")
    else:
        try:
            marks = sorted(mute_marks(module_path.read_text(encoding="utf-8")))
        except SyntaxError as exc:
            problems.append(f"{GATE_TEST}: unreadable to the mute audit: {exc}")
            marks = []
        if marks:
            problems.append(f"muted: {GATE_TEST} carries skip/xfail marks "
                            f"({', '.join(marks)}); the gate must fail loudly")
    if conftest_path.is_file():
        hook = conftest_path.read_text(encoding="utf-8")
        if Path(GATE_TEST).name in hook:
            problems.append(f"muted: tests/conftest.py special-cases "
                            f"{Path(GATE_TEST).name}; the quarantine hook must "
                            "stay module-agnostic")
    return problems


def cmd_mute_audit():
    problems = mute_audit()
    if problems:
        for problem in problems:
            print(f"FAIL {problem}")
        print(f"coreglass-kernel-proof-receipts: mute audit failed, "
              f"{len(problems)} finding(s)")
        return 1
    print("coreglass-kernel-proof-receipts: mute audit clean - the Lean 4 "
          "kernel proof freshness gate is not quarantined, carries no "
          "skip/xfail marks, and is not special-cased by tests/conftest.py")
    return 0


def cmd_negative_control():
    """A planted stale, missing, or duplicate live receipt must fail the
    gate's logic, with the failure class named. No tree mutation: copies
    in memory; the duplicate case plants a second live path only."""
    live = receipts()
    if len(live) != 1:
        print("negative control needs exactly one live receipt to mutate")
        return 2
    doc = json.loads(live[0].read_text(encoding="utf-8"))
    digests = {p: sha256(p) for p in registry()}
    live_proofs = {p: sha256(p) for p in proof_modules()}
    wanted_kernels, wanted_proofs = registry(), proof_modules()
    cases = {"no receipt at all": (None, "missing")}
    kernel = min(wanted_kernels)
    stale_kernel = copy.deepcopy(doc)
    stale_kernel["kernels"] = [dict(e, sha256=flip(e["sha256"])) if e["path"] == kernel else e
                               for e in stale_kernel["kernels"]]
    cases[f"stale digest for {kernel}"] = (stale_kernel, "stale")
    proof = min(wanted_proofs)
    stale_proof = copy.deepcopy(doc)
    stale_proof["proofs"] = [dict(e, sha256=flip(e["sha256"])) if e["path"] == proof else e
                             for e in stale_proof["proofs"]]
    cases[f"stale digest for {proof}"] = (stale_proof, "stale")
    dropped = copy.deepcopy(doc)
    dropped["kernels"] = [e for e in dropped["kernels"] if e["path"] != kernel]
    cases[f"receipt without {kernel}"] = (dropped, "missing")
    extra = copy.deepcopy(doc)
    extra["kernels"] = list(extra["kernels"]) + [
        {"path": "overlay/mlx/backend/omarchy/not_registered.cpp",
         "sha256": "0" * 64}]
    cases["receipt covering an unregistered kernel"] = (extra, "not a registered kernel")
    cases["receipt from another coreglass pin"] = (
        dict(copy.deepcopy(doc), coreglass_ref=flip(COREGLASS_REF)), "stale: the receipt names coreglass")
    bad = []
    for name, (mutant, tag) in cases.items():
        problems = (["missing: no receipt"] if mutant is None else
                    verdict(mutant, digests, live_proofs, wanted_kernels, wanted_proofs,
                            "negative-control"))
        if not problems or not any(tag in p for p in problems):
            bad.append(name)
            print(f"UNCAUGHT {name}: verdict {problems!r}")
        else:
            print(f"caught {name}: {problems[0]}")
    # The duplicate-live class (issue #3263) is judged by check(live=...),
    # not by verdict(): a second receipt beside the live one must fail as
    # ambiguous and name both paths, or a refresh that forgets to delete
    # its predecessor re-opens the ambiguity on main.
    duplicate = check(live=[live[0], Path("receipts/duplicate-live/lean-proof-receipt.json")])
    if len(duplicate) != 1 or not duplicate[0].startswith(
            "ambiguous: more than one live proof receipt"):
        bad.append("two live receipts at once")
        print(f"UNCAUGHT two live receipts at once: check {duplicate!r}")
    else:
        print(f"caught two live receipts at once: {duplicate[0]}")
    planted = len(cases) + 1  # cases above, plus the duplicate-live case
    if bad:
        print(f"negative control FAILED: {len(bad)} planted case(s) passed the verdict")
        return 1
    print(f"negative control: {planted} planted cases all rejected")
    return 0


def cmd_emit(out):
    """Run the real proof build, then write the receipt beside its log."""
    proofs_dir = ROOT / "proofs"
    log = subprocess.run(["lake", "build"], cwd=proofs_dir, check=False,
                         capture_output=True, text=True)
    transcript = log.stdout + log.stderr
    if log.returncode:
        print(f"lake build failed; no receipt written\n{transcript[-2000:]}")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    (out / "lake-build.log").write_text(transcript, encoding="utf-8")
    lines = [line for line in transcript.splitlines() if line.strip()]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    import datetime
    import platform
    doc = {
        "schema": SCHEMA,
        "date": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d"),
        # Neutral platform label, never a machine hostname: receipts are
        # public and a hostname pins the build to one box.
        "host": f"{platform.system().lower()}-{platform.machine().lower()}",
        "proof_commit": commit,
        "coreglass_ref": COREGLASS_REF,
        "toolchain": (proofs_dir / "lean-toolchain").read_text(encoding="utf-8").strip(),
        "lake_build": {
            "command": "lake build",
            "status": "pass",
            "log": "lake-build.log",
            "summary": lines[-1] if lines else "",
        },
        "kernels": [{"path": p, "sha256": sha256(p)} for p in sorted(registry())],
        "proofs": [{"path": p, "sha256": sha256(p)} for p in sorted(proof_modules())],
    }
    target = out / RECEIPT_NAME
    target.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"{target}: receipt for {len(doc['kernels'])} kernels, "
          f"{len(doc['proofs'])} proof modules; log at {out / 'lake-build.log'}")
    return 0


def main(argv):
    if argv == ["check"]:
        return cmd_check()
    if argv == ["negative-control"]:
        return cmd_negative_control()
    if argv == ["mute-audit"]:
        return cmd_mute_audit()
    if len(argv) == 3 and argv[0] == "emit" and argv[1] == "--out":
        return cmd_emit(Path(argv[2]).resolve())
    print(__doc__.splitlines()[0])
    print("usage: check | negative-control | emit --out DIR", file=sys.stderr)
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (ValueError, OSError) as exc:
        sys.exit(f"coreglass-kernel-proof-receipts: {exc}")
