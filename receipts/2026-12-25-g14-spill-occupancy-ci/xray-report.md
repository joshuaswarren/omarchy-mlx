# Coreglass x-ray: xray

Tools: shaderdb:agx/xe-stats, shaderdb:agx/xe-stats

## Compiler pressure / caveats
- [agx/xe-stats] CS shader (1183 instrs): 201 gprs at zero spills — near the AGX occupancy edge
- [agx/xe-stats] CS shader (981 instrs): 183 gprs at zero spills — near the AGX occupancy edge

## Roofline headroom (largest factor first)
| factor | achieved | ceiling | headroom | label | prov | src |
|---|---|---|---|---|---|---|
| 1.272x | 78.598 % | 100.0 % | 21.4% | ALU instruction share | measured | `receipts/2026-12-21-m1-gdn-scan/shaderdb.log` |
| 1.1x | 90.909 % | 100.0 % | 9.1% | spill-free shader share | modeled | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| 1.0x | 100.0 % | 100.0 % | 0.0% | spill-free shader share | modeled | `receipts/2026-12-21-m1-gdn-scan/shaderdb.log` |

## Bottleneck attribution
| share | value | component | label | note | src |
|---|---|---|---|---|---|
| – | 128 grfs | gpu | CS SIMD32 shader (1015 instrs) | 128 grfs; 3 loops; 16 sends; 46497 cycles; 14960 B code; 128 B VRT; 4294967295 vrt threads | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 128 grfs | gpu | CS SIMD32 shader (1053 instrs) | 128 grfs; 3 loops; 16 sends; 48037 cycles; 15392 B code; 128 B VRT; 4294967295 vrt threads | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 128 grfs | gpu | CS SIMD32 shader (325 instrs) | 128 grfs; 4 loops; 20 sends; 610543 cycles; 4768 B code; 128 B VRT; 4294967295 vrt threads | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 128 grfs | gpu | CS SIMD32 shader (1170 instrs) | 128 grfs; 13 loops; 80 sends; 492370 cycles; 17216 B code; 2048 B workgroup mem; 128 B VRT; 4294967295 vrt threads | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 128 grfs | gpu | CS SIMD32 shader (277 instrs) | 128 grfs; 1 loops; 8 sends; 8287 cycles; 3952 B code; 128 B VRT; 4294967295 vrt threads | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 128 grfs | gpu | CS SIMD32 shader (169 instrs) | 128 grfs; 2 loops; 11 sends; 19276 cycles; 2464 B code; 128 B VRT; 4294967295 vrt threads | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 128 grfs | gpu | CS SIMD32 shader (225 instrs) | 128 grfs; 3 loops; 58 sends; 101281 cycles; 3984 B code; 1024 B workgroup mem; 128 B VRT; 4294967295 vrt threads | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 128 grfs | gpu | CS SIMD32 shader (128 instrs) | 128 grfs; 2 loops; 15 sends; 62234 cycles; 1888 B code; 128 B VRT; 4294967295 vrt threads; x2 compiles | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 128 grfs | gpu | CS SIMD32 shader (831 instrs) | 128 grfs; 1 loops; 66 sends; 29573 cycles; 12832 B code; 1024 B workgroup mem; 128 B VRT; 4294967295 vrt threads | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 128 grfs | gpu | CS SIMD32 shader (99 instrs) | 128 grfs; 2 loops; 12 sends; 56034 cycles; 1488 B code; 128 B VRT; 4294967295 vrt threads | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 128 grfs | gpu | CS SIMD32 shader (1044 instrs) | 128 grfs; 7 loops; 42 sends; 531867 cycles; 15856 B code; 128 B VRT; 4294967295 vrt threads | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 128 grfs | gpu | CS SIMD32 shader (175 instrs) | 128 grfs; 1 loops; 7 sends; 8165 cycles; 2544 B code; 128 B VRT; 4294967295 vrt threads | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 128 grfs | gpu | CS SIMD32 shader (264 instrs) | 128 grfs; 1 loops; 8 sends; 9467 cycles; 4096 B code; 128 B VRT; 4294967295 vrt threads | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 128 grfs | gpu | CS SIMD32 shader (743 instrs) | 128 grfs; 4 loops; 140 sends; 24524142 cycles; 12112 B code; 10240 B workgroup mem; 128 B VRT; 4294967295 vrt threads | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 128 grfs | gpu | CS SIMD32 shader (726 instrs) | 128 grfs; 3 loops; 97 sends; 30596 cycles; 9712 B code; 12416 B workgroup mem; 128 B VRT; 4294967295 vrt threads | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 128 grfs | gpu | CS SIMD32 shader (211 instrs) | 128 grfs; 4 loops; 34 sends; 6887 cycles; 3248 B code; 2128 B workgroup mem; 128 B VRT; 4294967295 vrt threads | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| – | 201 gprs | gpu | CS shader (1183 instrs) | 201 gprs; 935 alu; 935 fscib; 88 ic; 1 loops; 1191 native instrs; 8 native ldimm; 6 loop immediates; 6 loop uniform copies; 188 uniforms; 512 threads; 124 preamble inst; 8052 B code | `receipts/2026-12-21-m1-gdn-scan/shaderdb.log` |
| – | 183 gprs | gpu | CS shader (981 instrs) | 183 gprs; 854 alu; 854 fscib; 92 ic; 1 loops; 989 native instrs; 8 native ldimm; 6 loop immediates; 6 loop uniform copies; 144 uniforms; 576 threads; 124 preamble inst; 6548 B code | `receipts/2026-12-21-m1-gdn-scan/shaderdb.log` |
| – | 55 gprs | gpu | CS shader (574 instrs) | 55 gprs; 363 alu; 363 fscib; 50 ic; 6 loops; 582 native instrs; 10 native ldimm; 156 uniforms; 1024 threads; 117 preamble inst; 4168 B code | `receipts/2026-12-21-m1-gdn-scan/shaderdb.log` |

## Compile statistics
| target | value | label | note | tool | src |
|---|---|---|---|---|---|
| shader | 22 shaders | unique shaders |  | shaderdb | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| shader | 20 shaders | spill-free shaders |  | shaderdb | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| shader | 36 ops | spill and fill ops, all shaders |  | shaderdb | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| shader | 128 grfs | largest register count |  | shaderdb | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| shader | 2048 B | largest scratch |  | shaderdb | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| shader | 100.0 % | worst occupancy | CS SIMD32 shader (8 of 8) | shaderdb | `receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt` |
| shader | 3 shaders | unique shaders |  | shaderdb | `receipts/2026-12-21-m1-gdn-scan/shaderdb.log` |
| shader | 3 shaders | spill-free shaders |  | shaderdb | `receipts/2026-12-21-m1-gdn-scan/shaderdb.log` |
| shader | 0 ops | spill and fill ops, all shaders |  | shaderdb | `receipts/2026-12-21-m1-gdn-scan/shaderdb.log` |
| shader | 201 gprs | largest register count |  | shaderdb | `receipts/2026-12-21-m1-gdn-scan/shaderdb.log` |
| shader | 0 B | largest scratch |  | shaderdb | `receipts/2026-12-21-m1-gdn-scan/shaderdb.log` |
| shader | 2152 instrs | ALU instructions, all shaders |  | shaderdb | `receipts/2026-12-21-m1-gdn-scan/shaderdb.log` |

prov: measured = parsed counter; modeled = derived by a stated rule. No stand-in values: a missing ceiling renders as 'no ceiling'.
