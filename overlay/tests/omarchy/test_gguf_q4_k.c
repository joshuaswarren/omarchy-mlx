// Exercise the GGUF reader used by mx.load, without a model or GPU.
#include <stdint.h>
#include <stdalign.h>
#include <stdio.h>
#include <stdlib.h>

#include "fp16.h"
#include "gguflib.h"

int main(void) {
  // Two half-precision multipliers (1 and 0.5) followed by the packed
  // six-bit scales and minima of eight distinct 32-value groups.
  alignas(uint16_t) uint8_t block[144] = {
      0, 60, 0, 56, 65, 197, 146, 42, 144, 206, 8, 174, 193, 220, 241, 11};
  const int scales[] = {1, 5, 18, 42, 17, 60, 33, 11};
  const int minima[] = {16, 14, 8, 46, 44, 61, 15, 32};
  for (int i = 0; i < 128; ++i) {
    int q = (i + i / 32) % 16;
    block[16 + i] = q | ((15 - q) << 4);
  }
  gguf_tensor input = {
      .type = GGUF_TYPE_Q4_K,
      .ndim = 1,
      .dim = {256},
      .bsize = sizeof(block),
      .num_weights = 256,
      .weights_data = block,
  };
  int16_t* half = gguf_tensor_to_f16(&input);
  float* full = gguf_tensor_to_float(&input);
  int errors = 0;
  if (!half || !full) {
    fprintf(stderr, "Q4_K conversion failed\n");
    errors = 1;
  } else {
    for (int i = 0; i < 256; ++i) {
      int group = i / 32;
      int q = (i + group / 2) % 16;
      if (group % 2) {
        q = 15 - q;
      }
      float expected = scales[group] * q - 0.5f * minima[group];
      if (full[i] != expected || from_half((uint16_t)half[i]) != expected) {
        if (!errors) {
          fprintf(stderr, "Q4_K index %d expected %g, got %g / %g\n",
                  i, expected, full[i], from_half((uint16_t)half[i]));
        }
        ++errors;
      }
    }
  }
  free(half);
  free(full);
  if (errors) {
    fprintf(stderr, "%d Q4_K values failed\n", errors);
  }
  return errors != 0;
}
