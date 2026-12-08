#include "test_static.isph"

// Both signs of zero, Inf and quiet/signaling NaN, and ordinary inputs. Every lane runs every case.
// The double cases are in rsqrt-special-cases-double.ispc.
static const uniform int float_case_count = 18;
static const uniform unsigned int float_cases[float_case_count] = {
    0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u,
    0x7fa00000u, 0xffa00000u, 0x3e800000u, 0xbe800000u, 0x3f800000u, 0xbf800000u,
    0x40000000u, 0xc0000000u, 0x40800000u, 0xc0800000u, 0x41200000u, 0xc1200000u};

// Expected: +-0 gives +-Inf, +Inf gives 0, NaN and every negative nonzero input give NaN, and an ordinary
// positive input gives a positive 1/sqrt(x) within the tolerance. Squaring alone cannot check the sign.
// Multiply x*y first to avoid the range problems of y*y for extreme inputs.
static inline bool check_float_rsqrt(float x, float y, uniform float max_error = 0.001f) {
    unsigned int input_bits = intbits(x);
    unsigned int abs_bits = input_bits & 0x7fffffffu;
    unsigned int sign = input_bits & 0x80000000u;
    unsigned int result_bits = intbits(y);
    return abs_bits == 0             ? (result_bits == (sign | 0x7f800000u))
           : abs_bits > 0x7f800000u  ? (y != y)
           : sign != 0               ? (y != y)
           : abs_bits == 0x7f800000u ? (result_bits == 0)
                                     : (y > 0.0f && abs((x * y) * y - 1.0f) < max_error);
}

static inline uniform bool check_float_rsqrt(uniform float x, uniform float y, uniform float max_error = 0.001f) {
    uniform unsigned int input_bits = intbits(x);
    uniform unsigned int abs_bits = input_bits & 0x7fffffffu;
    uniform unsigned int sign = input_bits & 0x80000000u;
    uniform unsigned int result_bits = intbits(y);
    return abs_bits == 0             ? (result_bits == (sign | 0x7f800000u))
           : abs_bits > 0x7f800000u  ? (y != y)
           : sign != 0               ? (y != y)
           : abs_bits == 0x7f800000u ? (result_bits == 0)
                                     : (y > 0.0f && abs((x * y) * y - 1.0f) < max_error);
}

// aFOO[0] is 1, so "zero" is 0 at run time and the compiler cannot fold the uniform inputs below.
task void f_f(uniform float RET[], uniform float aFOO[]) {
    uniform unsigned int zero = (uniform unsigned int)(aFOO[0] - 1.0f);
    bool ok = true;

    for (uniform int k = 0; k < float_case_count; k++) {
        varying int idx = (programIndex + k) % float_case_count;
        varying float x = floatbits(float_cases[idx]);

        ok = ok && check_float_rsqrt(x, rsqrt(x));
        ok = ok && check_float_rsqrt(x, rsqrt_fast(x), 0.01f);

        // Partially active lanes: only the odd lanes make the calls.
        if ((programIndex & 1) == 1) {
            ok = ok && check_float_rsqrt(x, rsqrt(x));
            ok = ok && check_float_rsqrt(x, rsqrt_fast(x), 0.01f);
        }

        uniform float ux = floatbits(float_cases[k] | zero);
        ok = ok && check_float_rsqrt(ux, rsqrt(ux));
        ok = ok && check_float_rsqrt(ux, rsqrt_fast(ux), 0.01f);
    }

    RET[programIndex] = ok ? 0.0f : 1.0f;
}

task void result(uniform float RET[]) { RET[programIndex] = 0.0f; }
