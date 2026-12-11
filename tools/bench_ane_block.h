#pragma once
#include "metal/parameters.h"
#include <cstdint>
#include <functional>

bool ane_emulates_w4a4_down();
bool ane_projection(const char* label, const void* x, const float* xs, const float* ws,
                    void* out, const void* second, uint16_t* third, const Projection& p);
void run_ane_block(uint16_t* x, int rows, int step, bool apply, const std::function<void()>& run);
