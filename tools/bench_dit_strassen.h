#pragma once
#include <cstdint>
#include <string>

namespace strassen {
inline std::string experiment;
void select(const char* mode);
int self_test();
void project(int block, const int8_t* x, const float* xs, const int8_t* w, const float* ws,
             uint16_t* dst, int rows);
void finish();
} // namespace strassen
