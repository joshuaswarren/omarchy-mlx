// Runs the five-value benchmark shader with exactly sized fixture buffers.
#include <iostream>
#include <limits>

#include "glsl_on_cpu.h"

namespace fv5 {
#include "fv5_verify.inc"
}

static cpu::array buffer(size_t words, bool input) {
  auto memory = std::make_shared<cpu::Memory>();
  memory->words.resize(words);
  memory->writes.resize(2 * words);
  if (input) {
    std::cin.read(reinterpret_cast<char*>(memory->words.data()), words * sizeof(uint32_t));
  }
  return {std::move(memory), words, sizeof(uint32_t), 0};
}

int main() {
  fv5::Params params{};
  if (!std::cin.read(reinterpret_cast<char*>(&params), sizeof(params))) {
    return 2;
  }
  if (!params.k || !params.m || params.m > 16 || !params.weight_rows || !params.gather_rows) {
    std::cerr << "invalid FV5 dispatch dimensions\n";
    return 2;
  }
  const uint64_t blocks = (uint64_t(params.k) + 12) / 13;
  constexpr auto max_span = std::numeric_limits<uint32_t>::max();
  if (params.weight_rows * blocks > max_span || uint64_t(params.m) * params.k > max_span ||
      uint64_t(params.m) * params.gather_rows > max_span) {
    std::cerr << "FV5 dispatch exceeds uint32 indexing\n";
    return 2;
  }
  auto weight = buffer(params.weight_rows * blocks, true);
  auto x = buffer(size_t(params.m) * params.k, true);
  auto rows = buffer(params.gather_rows, true);
  auto y = buffer(size_t(params.m) * params.gather_rows, false);
  if (!std::cin) {
    return 2;
  }
  // Leave non-gathered rows unreadable to the shader simulator: the kernel
  // must not traverse the rest of the weight matrix.
  weight.memory->fresh = true;
  for (uint32_t row : rows.memory->words) {
    if (row >= params.weight_rows) {
      return 2;
    }
    std::fill_n(weight.memory->writes.begin() + 2 * size_t(row) * blocks, 2 * blocks, 1);
  }
  const cpu::array* arrays[] = {&weight, &x, &rows, &y};
  uint groups = params.gather_rows / 32 + (params.gather_rows % 32 != 0);
  fv5::shader.dispatch(arrays, &params, sizeof(params), groups);
  if (!std::all_of(y.memory->writes.begin(), y.memory->writes.end(),
                   [](uint8_t writes) { return writes == 1; })) {
    cpu::fault("one or more output elements were skipped or written twice");
  }
  for (const auto& message : cpu::faults) {
    std::cerr << message << '\n';
  }
  if (!cpu::faults.empty()) {
    return 1;
  }
  std::cout.write(reinterpret_cast<const char*>(y.memory->words.data()), y.nbytes());
  return std::cout.good() ? 0 : 2;
}
