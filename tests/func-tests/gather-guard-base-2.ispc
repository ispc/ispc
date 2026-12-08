#include "test_static.isph"
// rule: skip on arch=xe64
// Masked gathers whose index has a negative or a large constant part, and
// whose lanes that are off would point outside vint (the harness starts vint
// right after an inaccessible page). The lanes that are on read elements of
// vint. Whatever the compiler makes the base of the gather, a lane that is
// off must not read memory that no lane that is on reads.

#define BYTES 1024

// The value of element k of vint, viewed as T.
template <typename T> inline T val(int k) { return (T)((k * 37 + 11) & 0x3f); }

template <typename T> int check(uniform int vint[], uniform int one, int r) {
    uniform int cap = BYTES / sizeof(uniform T);
    uniform T *uniform p = (uniform T * uniform) vint;
    foreach (k = 0 ... cap)
        p[k] = val<T>(k);

    int err = 0;
    // p[b + 2 * programIndex] with b = -2: lane 0 points before vint and is
    // off.
    uniform int b = -2 * one;
    if (programIndex != 0) {
        #pragma ignore warning(perf)
        err += p[b + 2 * programIndex] != val<T>(b + 2 * programIndex) ? 1 : 0;
    }
    // p[i + 4096 + 2 * programIndex] with a 64-bit index whose constant part
    // points past the end of the page of vint and is cancelled by i (-4096 at
    // run time).
    int64 i = (int64)(r - programIndex) - 4096 * one;
    if (programIndex % 3 == 1) {
        #pragma ignore warning(perf)
        err += p[i + 4096 + 2 * (int64)programIndex] != val<T>(2 * programIndex) ? 1 : 0;
    }
    return err;
}

task void f_fi(uniform float RET[], uniform float aFOO[], uniform int vint[]) {
    int r = (int)aFOO[programIndex] - 1;
    uniform int one = (uniform int)aFOO[0];
    int err = check<int8>(vint, one, r) + check<int16>(vint, one, r) + check<int32>(vint, one, r) +
              check<float>(vint, one, r);
    RET[programIndex] = err;
}

task void result(uniform float RET[]) { RET[programIndex] = 0; }
