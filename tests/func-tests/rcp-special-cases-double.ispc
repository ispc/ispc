#include "test_static.isph"
// rule: skip on cpu=tgllp
// rule: skip on cpu=dg2

// Both signs of zero, Inf and quiet/signaling NaN, and ordinary inputs. Every lane runs every case.
// Keep the ordinary inputs at 4/-4: native double _fast estimates have a different precision contract.
static const uniform int double_case_count = 10;
static const uniform unsigned int64 double_cases[double_case_count] = {
    0x0000000000000000, 0x8000000000000000, 0x7ff0000000000000, 0xfff0000000000000, 0x7ff8000000000000,
    0xfff8000000000000, 0x7ff4000000000000, 0xfff4000000000000, 0x4010000000000000, 0xc010000000000000};

static inline bool check_double_rcp(double x, double y) {
    unsigned int64 input_bits = intbits(x);
    unsigned int64 abs_bits = input_bits & 0x7fffffffffffffff;
    unsigned int64 sign = input_bits & 0x8000000000000000;
    unsigned int64 result_bits = intbits(y);
    return abs_bits == 0                    ? (result_bits == (sign | 0x7ff0000000000000))
           : abs_bits == 0x7ff0000000000000 ? (result_bits == sign)
           : abs_bits > 0x7ff0000000000000  ? (y != y)
                                            : (abs(y * x - 1.0d) < 1.0e-9d);
}

static inline uniform bool check_double_rcp(uniform double x, uniform double y) {
    uniform unsigned int64 input_bits = intbits(x);
    uniform unsigned int64 abs_bits = input_bits & 0x7fffffffffffffff;
    uniform unsigned int64 sign = input_bits & 0x8000000000000000;
    uniform unsigned int64 result_bits = intbits(y);
    return abs_bits == 0                    ? (result_bits == (sign | 0x7ff0000000000000))
           : abs_bits == 0x7ff0000000000000 ? (result_bits == sign)
           : abs_bits > 0x7ff0000000000000  ? (y != y)
                                            : (abs(y * x - 1.0d) < 1.0e-9d);
}

// A denormal below 2^-1024 has a reciprocal that does not fit in a double, so the result is an infinity with
// the sign of the input.
static inline uniform bool check_uniform_double_rcp_overflow(uniform unsigned int64 input_bits) {
    uniform double x = doublebits(input_bits);
    uniform unsigned int64 expected = (input_bits & 0x8000000000000000) | 0x7ff0000000000000;
    return intbits(rcp(x)) == expected;
}

static inline bool check_varying_double_rcp_overflow(double x) {
    unsigned int64 expected = (intbits(x) & 0x8000000000000000) | 0x7ff0000000000000;
    return intbits(rcp(x)) == expected;
}

// aFOO[0] is 1, so "zero" is 0 at run time and the compiler cannot fold the uniform inputs below.
task void f_f(uniform float RET[], uniform float aFOO[]) {
    uniform unsigned int zero = (uniform unsigned int)(aFOO[0] - 1.0f);
    bool ok = true;

    for (uniform int k = 0; k < double_case_count; k++) {
        varying int idx = (programIndex + k) % double_case_count;
        varying double x = doublebits(double_cases[idx]);

        ok = ok && check_double_rcp(x, rcp(x));
        ok = ok && check_double_rcp(x, rcp_fast(x));

        // Partially active lanes: only the odd lanes make the calls.
        if ((programIndex & 1) == 1) {
            ok = ok && check_double_rcp(x, rcp(x));
            ok = ok && check_double_rcp(x, rcp_fast(x));
        }

        uniform double ux = doublebits(double_cases[k] | zero);
        ok = ok && check_double_rcp(ux, rcp(ux));
        ok = ok && check_double_rcp(ux, rcp_fast(ux));
    }

    // 1e-310 and the smallest denormal, both signs
    ok = ok && check_uniform_double_rcp_overflow(0x000012688b70e62b | zero);
    ok = ok && check_uniform_double_rcp_overflow(0x800012688b70e62b | zero);
    ok = ok && check_uniform_double_rcp_overflow(0x0000000000000001 | zero);
    ok = ok && check_uniform_double_rcp_overflow(0x8000000000000001 | zero);
    varying double denormal = (programIndex & 1) ? doublebits(0x800012688b70e62b) : doublebits(0x000012688b70e62b);
    ok = ok && check_varying_double_rcp_overflow(denormal);
    varying double min_denormal = (programIndex & 1) ? doublebits(0x8000000000000001) : doublebits(0x0000000000000001);
    ok = ok && check_varying_double_rcp_overflow(min_denormal);

    RET[programIndex] = ok ? 0.0f : 1.0f;
}

task void result(uniform float RET[]) { RET[programIndex] = 0.0f; }
