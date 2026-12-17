// Copyright (c) 2026, Intel Corporation
// SPDX-License-Identifier: BSD-3-Clause

#include "../../stdlib/include/intrinsics/emmintrin.isph"
#include "test_static.isph"

template <typename T, int N>
static inline uniform __m128i operands(uniform T low, uniform T high, uniform int offset, uniform int first,
                                        uniform int stride) {
    uniform T values[4] = {low, -1, 0, high};
    uniform T<N> lanes;
    for (uniform int i = 0; i < N; ++i) {
        lanes[i] = values[((first + i) / stride + offset) & 3];
    }
    return __mm_from_short_vector<T, N>(lanes);
}

template <typename T, int N>
static inline uniform bool check_lanes(uniform __m128i add_bits, uniform __m128i sub_bits, uniform int offset,
                                       uniform int first, const uniform int expected_add[4][4],
                                       const uniform int expected_sub[4][4]) {
    uniform T<N> add = __mm_to_short_vector<T, N>(add_bits);
    uniform T<N> sub = __mm_to_short_vector<T, N>(sub_bits);
    uniform bool ok = true;
    for (uniform int i = 0; i < N; ++i) {
        uniform int a = ((first + i) / 4 + offset) & 3;
        uniform int b = (first + i + offset) & 3;
        ok &= add[i] == expected_add[a][b] && sub[i] == expected_sub[a][b];
    }
    return ok;
}

template <typename T, int N, int Low, int High>
static inline uniform bool check_signed(uniform __m128i add, uniform __m128i sub, uniform int offset, uniform int first) {
    constexpr uniform int expected_add[4][4] = {
        {Low, Low, Low, -1},
        {Low, -2, -1, High - 1},
        {Low, -1, 0, High},
        {-1, High - 1, High, High},
    };
    constexpr uniform int expected_sub[4][4] = {
        {0, Low + 1, Low, Low},
        {High, 0, -1, Low},
        {High, 1, 0, -High},
        {High, High, High, 0},
    };
    return check_lanes<T, N>(add, sub, offset, first, expected_add, expected_sub);
}

template <typename T, int N, int Mid, int High>
static inline uniform bool check_unsigned(uniform __m128i add, uniform __m128i sub, uniform int offset,
                                          uniform int first) {
    // The signed input bit patterns represent MID, MAX, 0, and MID - 1 as unsigned lanes.
    constexpr uniform int expected_add[4][4] = {
        {High, High, Mid, High},
        {High, High, High, High},
        {Mid, High, 0, Mid - 1},
        {High, High, Mid - 1, High - 1},
    };
    constexpr uniform int expected_sub[4][4] = {
        {0, 0, Mid, 1},
        {Mid - 1, 0, High, Mid},
        {0, 0, 0, 0},
        {0, 0, Mid - 1, 0},
    };
    return check_lanes<T, N>(add, sub, offset, first, expected_add, expected_sub);
}

static noinline uniform bool check_bytes(uniform int offset) {
    uniform __m128i a = operands<int8, 16>(INT8_MIN, INT8_MAX, offset, 0, 4);
    uniform __m128i b = operands<int8, 16>(INT8_MIN, INT8_MAX, offset, 0, 1);
    return check_signed<int8, 16, INT8_MIN, INT8_MAX>(_mm_adds_epi8(a, b), _mm_subs_epi8(a, b), offset, 0) &&
           check_unsigned<uint8, 16, 128, UINT8_MAX>(_mm_adds_epu8(a, b), _mm_subs_epu8(a, b), offset, 0);
}

static noinline uniform bool check_words(uniform int offset, uniform int first) {
    uniform __m128i a = operands<int16, 8>(INT16_MIN, INT16_MAX, offset, first, 4);
    uniform __m128i b = operands<int16, 8>(INT16_MIN, INT16_MAX, offset, first, 1);
    return check_signed<int16, 8, INT16_MIN, INT16_MAX>(_mm_adds_epi16(a, b), _mm_subs_epi16(a, b), offset, first) &&
           check_unsigned<uint16, 8, 32768, UINT16_MAX>(_mm_adds_epu16(a, b), _mm_subs_epu16(a, b), offset, first);
}

task void f_f(uniform float RET[], uniform float input[]) {
    uniform int offset = (uniform int)input[0] & 3;
    uniform bool ok = check_bytes(offset) && check_words(offset, 0) && check_words(offset, 8);
    RET[programIndex] = ok ? 1.f : 0.f;
}

task void result(uniform float RET[]) { RET[programIndex] = 1.f; }
