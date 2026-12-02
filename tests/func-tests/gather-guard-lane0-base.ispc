#include "test_static.isph"
// rule: skip on arch=xe64
// A masked byte gather p[i + 4096 + 2 * programIndex] with
// i = -4096 - 2 * lane, so every lane reads p[0]. The optimizer may move the
// constant of lane 0, 4096, into the base of the gather, so the base points
// 4096 bytes past p: past the end of aFOO, into the guard page that the
// harness puts right after it. Only lane 0 is on; a lane that is off must not
// read the base.

#define BYTES 1024

// The value of byte k of aFOO.
inline int8 val(int k) { return (int8)((k * 37 + 11) & 0x3f); }

task void f_f(uniform float RET[], uniform float aFOO[]) {
    int r = (int)aFOO[programIndex] - 1;
    int i = -4096 - 2 * r;
    uniform int8 *uniform p = (uniform int8 * uniform) aFOO;
    foreach (k = 0 ... BYTES)
        p[k] = val(k);
    int err = 0;
    if (r == 0) {
        #pragma ignore warning(perf)
        err += p[(int64)i + 4096 + 2 * (int64)r] != val(0) ? 1 : 0;
    }
    RET[programIndex] = err;
}

task void result(uniform float RET[]) { RET[programIndex] = 0; }
