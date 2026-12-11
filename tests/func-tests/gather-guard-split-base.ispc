#include "test_static.isph"
// rule: skip on arch=xe64
// A masked gather p[b + 2 * programIndex] whose uniform part b is negative.
// The optimizer may move b into the base of the gather, so the base points
// before vint, into the guard page that the harness puts right before it.
// The lanes that are on read elements of vint; a lane that is off must not
// read the base.

#define BYTES 1024

// The value of element k of vint, viewed as T.
template <typename T> inline T val(int k) { return (T)((k * 37 + 11) & 0x3f); }

template <typename T> int check(uniform int vint[], uniform int one) {
    uniform int cap = BYTES / sizeof(uniform T);
    uniform T *uniform p = (uniform T * uniform) vint;
    foreach (k = 0 ... cap)
        p[k] = val<T>(k);
    // b is -2 and lane 0 is off at run time, so the lanes that are on read
    // p[0], p[2], ...
    uniform int b = -2 * one;
    int err = 0;
    if (programIndex >= one) {
        #pragma ignore warning(perf)
        err += p[b + 2 * programIndex] != val<T>(b + 2 * programIndex) ? 1 : 0;
    }
    return err;
}

task void f_fi(uniform float RET[], uniform float aFOO[], uniform int vint[]) {
    uniform int one = (uniform int)aFOO[0];
    int err = check<int8>(vint, one) + check<int16>(vint, one) + check<int32>(vint, one) + check<float>(vint, one) +
              check<int64>(vint, one) + check<double>(vint, one);
    RET[programIndex] = err;
}

task void result(uniform float RET[]) { RET[programIndex] = 0; }
