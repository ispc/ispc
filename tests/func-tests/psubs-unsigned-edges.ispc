// Copyright (c) 2026, Intel Corporation
// SPDX-License-Identifier: BSD-3-Clause

#include "test_static.isph"

static_assert(saturating_sub((uniform uint8)UINT8_MAX, (uniform uint8)128) == 127);
static_assert(saturating_sub((uniform uint16)UINT16_MAX, (uniform uint16)32768) == 32767);
static_assert(saturating_sub((uniform uint32)UINT32_MAX, (uniform uint32)0x80000000u) == 0x7fffffffu);
static_assert(saturating_sub((uniform uint64)UINT64_MAX, (uniform uint64)0x8000000000000000ull) == 0x7fffffffffffffffull);

template <typename T> static inline varying bool check_subtract(uniform T high, uniform int offset) {
    uniform T midpoint = (high >> 1) + 1;
    uniform T operands[4] = {0, 1, midpoint, high};
    uniform T expected[4][4] = {
        {0, 0, 0, 0},
        {1, 0, 0, 0},
        {midpoint, midpoint - 1, 0, 0},
        {high, high - 1, midpoint - 1, 0},
    };
    uniform bool uniform_ok = true;
    varying bool varying_ok = true;
    for (uniform int i = 0; i < 4; ++i) {
        for (uniform int j = 0; j < 4; ++j) {
            uniform int a = (i + offset) & 3;
            uniform int b = (j + offset) & 3;
            uniform_ok &= saturating_sub(operands[a], operands[b]) == expected[a][b];

            varying int lane_a = (a + programIndex) & 3;
            varying int lane_b = (b + (programIndex >> 1)) & 3;
#pragma ignore warning(perf)
            varying_ok &= saturating_sub(operands[lane_a], operands[lane_b]) == expected[lane_a][lane_b];
        }
    }
    return uniform_ok && varying_ok;
}

task void f_f(uniform float RET[], uniform float input[]) {
    uniform int offset = (uniform int)input[0] & 3;
    varying bool ok = check_subtract<uint8>(UINT8_MAX, offset) && check_subtract<uint16>(UINT16_MAX, offset) &&
                      check_subtract<uint32>(UINT32_MAX, offset) && check_subtract<uint64>(UINT64_MAX, offset);
    RET[programIndex] = ok ? 1.f : 0.f;
}

task void result(uniform float RET[]) { RET[programIndex] = 1.f; }
