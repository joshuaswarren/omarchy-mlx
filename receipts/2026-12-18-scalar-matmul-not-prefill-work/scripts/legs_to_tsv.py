"""Export every leg of a run directory (leg-<model>-ctx<ctx>-<warm|rN>-<arm>.log) as one TSV row: model ctx round arm prefill_tps decode_tps ids_hash.
Usage: legs_to_tsv.py DIR > out.tsv"""
import pathlib
import re
import sys

NAME = re.compile(r"^leg-(.+)-ctx(\d+)-(warm|r\d+)-([A-Za-z0-9]+)\.log$")
PF = re.compile(r'"prefill_tps": ([0-9.]+)')
DT = re.compile(r'"decode_tps": ([0-9.]+)')
SHA = re.compile(r"generated_ids sha256:([0-9a-f]+)")
print("model\tctx\tround\tarm\tprefill_tps\tdecode_tps\tids_hash")
for p in sorted(pathlib.Path(sys.argv[1]).glob("leg-*.log")):
    m = NAME.match(p.name)
    if not m:
        continue
    text = p.read_text(encoding="utf-8", errors="replace")
    a, b, c = PF.search(text), DT.search(text), SHA.search(text)
    print("\t".join(m.groups()) + f"\t{a.group(1) if a else ''}\t{b.group(1) if b else ''}\t{c.group(1) if c else ''}")
