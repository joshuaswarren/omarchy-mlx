import re
import sys

text = open(sys.argv[1]).read()
blocks = text.split("NIR right before from_nir:")[1:]
stats = re.findall(r"^CS SIMD\d+ shader: (.*)$", text, re.M)
print(len(blocks), "blocks", len(stats), "stat lines")
for i, b in enumerate(blocks):
    wg = re.search(r"workgroup_size: (\S+, \S+, \S+)", b)
    ss = re.search(r"num_ssbos: (\d+)", b)
    un = re.search(r"uniforms: (\d+)", b)
    sh = re.search(r"shared_size: (\d+)", b)
    st = stats[i] if i < len(stats) else ""
    m = re.match(r"(\d+) instrs, \d+ code size, (\d+) sends, (\d+) loops, (\d+) cycles, (\d+):(\d+) spills:fills, (\d+) scratch.*?(\d+) workgroup memory", st)
    print(i + 1, "wg", wg.group(1) if wg else "?", "ssbo", ss.group(1) if ss else "?",
          "unif", un.group(1) if un else "?", "shared", sh.group(1) if sh else "?",
          "|", m.groups() if m else st[:60])
