// Copyright (c) 2026, Intel Corporation
// SPDX-License-Identifier: BSD-3-Clause

#include "test_static.isph"

static_assert(saturating_sub((uniform int8)-1, (uniform int8)INT8_MIN) == INT8_MAX);
static_assert(saturating_sub((uniform int16)-1, (uniform int16)INT16_MIN) == INT16_MAX);
static_assert(saturating_sub((uniform int32)-1, (uniform int32)INT32_MIN) == INT32_MAX);
static_assert(saturating_sub((uniform int64)-1, (uniform int64)INT64_MIN) == INT64_MAX);

template <typename T> static inline varying bool check_subtract(uniform T low, uniform T high, uniform int offset) {
    uniform T operands[4] = {low, -1, 0, high};
    uniform T expected[4][4] = {
        {0, low + 1, low, low},
        {high, 0, -1, low},
        {high, 1, 0, -high},
        {high, high, high, 0},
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

task void f_f(uniform float RET[], uniform float aFOO[]) {
    uniform int offset = aFOO[0] > 0 ? 0 : 1;
    varying bool ok =
        check_subtract<int8>(INT8_MIN, INT8_MAX, offset) && check_subtract<int16>(INT16_MIN, INT16_MAX, offset) &&
        check_subtract<int32>(INT32_MIN, INT32_MAX, offset) && check_subtract<int64>(INT64_MIN, INT64_MAX, offset);
    RET[programIndex] = ok ? 1.f : 0.f;
}

task void result(uniform float RET[]) { RET[programIndex] = 1.f; }
