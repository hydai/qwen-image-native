#pragma once
#include <cstdint>
#include <string>

namespace zero_bench {
inline std::string experiment;
void select(const char* mode);
int self_test();
void observe(int block, int slot, const int8_t* x, const int8_t* w, int rows);
void down(int block, const int8_t* x, const float* xs, const int8_t* w, const float* ws,
          uint16_t* dst, const float* gate, int rows);
void finish();
} // namespace zero_bench
