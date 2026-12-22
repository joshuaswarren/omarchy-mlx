#include "rdna_fa_select.h"

#include <cstdio>

using namespace mlx::core::omarchy;

static int fail(int code, const char* what) {
  std::fprintf(stderr, "rdna_fa_select: %s\n", what);
  return code;
}

int main() {
  if (rdna_arch_from_name("AMD Radeon RX 9070 (RADV GFX1201)") != RdnaArch::kRdna4 ||
      rdna_arch_from_name("AMD Radeon RX 7600 (RADV NAVI33)") != RdnaArch::kRdna3 ||
      rdna_arch_from_name("Apple M4 Pro") != RdnaArch::kUnknown) {
    return fail(1, "device names");
  }

  RdnaFaShape decode{1, 32, 2, 1, 4096, 128, 4096, 64, true, false};
  if (rdna_gqa_group(decode) != 16 ||
      rdna_flash_route(RdnaArch::kRdna4, decode) != RdnaFaRoute::kDecode ||
      rdna_flash_route(RdnaArch::kRdna3, decode) != RdnaFaRoute::kDecode) {
    return fail(2, "GQA 16 decode stays on the fast path");
  }
  decode.q_heads = 34;
  if (rdna_flash_route(RdnaArch::kRdna4, decode) != RdnaFaRoute::kRefuse) {
    return fail(3, "group 17 is refused");
  }

  RdnaFaShape prefill{1, 16, 2, 4096, 4096, 128, 4096, 64, true, false};
  if (rdna_flash_route(RdnaArch::kRdna4, prefill) != RdnaFaRoute::kPrefillRdna4Qm1 ||
      rdna_flash_route(RdnaArch::kRdna3, prefill) != RdnaFaRoute::kPrefillRdna3Bn2) {
    return fail(4, "windowed prefill stays on the causal kernel");
  }
  prefill.sliding_window = 65537;
  if (rdna_flash_route(RdnaArch::kRdna4, prefill) != RdnaFaRoute::kRefuse) {
    return fail(5, "window above 65536 leaves the fast path");
  }

  RdnaFaShape split{1, 12, 2, 256, 256, 320, 128, 0, true, false};
  if (rdna_gqa_group(split) != 6 ||
      rdna_flash_route(RdnaArch::kRdna4, split) != RdnaFaRoute::kPrefillRdna4Dsplit) {
    return fail(6, "window does not disable the RDNA4 split");
  }
  split.relative = true;
  if (rdna_flash_route(RdnaArch::kRdna4, split) == RdnaFaRoute::kPrefillRdna4Dsplit) {
    return fail(7, "relative attention still disables the split");
  }

  RdnaFaShape wide{1, 8, 1, 512, 512, 128, 0, 0, true, false};
  if (rdna_flash_route(RdnaArch::kRdna4, wide) != RdnaFaRoute::kPrefillRdna4Qm2) {
    return fail(8, "short head, long query uses the wide RDNA4 tile");
  }
  wide.sliding_window = 64;
  if (rdna_flash_route(RdnaArch::kRdna4, wide) != RdnaFaRoute::kPrefillRdna4Qm1) {
    return fail(9, "a window leaves the wide tile");
  }

  RdnaFaShape gqa8{1, 16, 2, 4096, 4096, 128, 0, 0, true, false};
  if (rdna_gqa_waves(RdnaArch::kRdna3, gqa8) != 8 ||
      rdna_flash_route(RdnaArch::kRdna3, gqa8) != RdnaFaRoute::kPrefillRdna3Bn2) {
    return fail(10, "RDNA3 GQA-8 does not take the 4-wide KV tile");
  }
  RdnaFaShape bn4{1, 4, 2, 128, 256, 128, 0, 0, true, false};
  if (rdna_gqa_waves(RdnaArch::kRdna3, bn4) != 2 ||
      rdna_flash_route(RdnaArch::kRdna3, bn4) != RdnaFaRoute::kPrefillRdna3Bn4) {
    return fail(11, "small RDNA3 head uses the 4-wide KV tile");
  }

  if (rdna_reusable_prefix(39, 100, 64, 4) != 39 ||
      rdna_reusable_prefix(38, 100, 64, 4) != 0 ||
      rdna_reusable_prefix(20, 10, 0, 0) != 0 ||
      rdna_reusable_prefix(10, 16, 0, 4) != 10 ||
      rdna_prefill_chunk(4096, 4096, false) != 256 ||
      rdna_prefill_chunk(4096, 65537, false) != 32) {
    return fail(12, "prefix reuse and chunk size");
  }
  if (!rdna3_fast_b_quant(RdnaFastQuant::kIq3S) ||
      !rdna3_fast_b_quant(RdnaFastQuant::kIq2S) ||
      rdna3_fast_b_quant(RdnaFastQuant::kOther)) {
    return fail(13, "IQ3_S and IQ2_S join the RDNA3 fast set");
  }
  if (!rdna_decode_fast_admitted("RADV GFX1201", 32, 4, 1, 1341, 128, 0) ||
      rdna_decode_fast_admitted("RADV GFX1201", 34, 2, 1, 1341, 128, 0) ||
      rdna_decode_fast_admitted("RADV GFX1201", 32, 4, 1, 1341, 128, 65537) ||
      !rdna_decode_fast_admitted("Apple M4 Pro", 34, 2, 1, 1341, 128, 0)) {
    return fail(14, "live decode gate keeps ctx=1341 and refuses group 17");
  }
  return 0;
}
