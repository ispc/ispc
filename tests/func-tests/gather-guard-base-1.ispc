#include "test_static.isph"
// rule: skip on arch=xe64
// Masked gathers from a base one past the end of aFOO, which is a valid
// pointer to form in ISPC: the program passes aFOO, the gather indexes
// backwards from aFOO + n. The harness puts aFOO at the end of its pages, so
// the element at the base is in the guard page. The lanes that are on read
// the last elements of aFOO; a lane that is off must not read the base.

#define BYTES 1024

// The value of element k of aFOO, viewed as T.
template <typename T> inline T val(int k) { return (T)((k * 37 + 11) & 0x3f); }

template <typename T> int check(uniform float aFOO[], int r) {
    uniform int cap = BYTES / sizeof(uniform T);
    uniform T *uniform p = (uniform T * uniform) aFOO;
    foreach (k = 0 ... cap)
        p[k] = val<T>(k);
    uniform T *uniform end = p + cap;

    int err = 0;
    // Only the first lane on, every third lane on, only the last lane on (the
    // first lane that is on is not lane 0).
    for (uniform int c = 0; c < 3; ++c) {
        bool on = c == 0 ? r == 0 : c == 1 ? r % 3 == 0 : r == programCount - 1;
        if (on) {
            #pragma ignore warning(perf)
            err += end[-1 - 2 * r] != val<T>(cap - 1 - 2 * r) ? 1 : 0;
        }
    }
    // The tail of a foreach loop: its last iteration has 2 lanes on. The
    // index j ^ 1 is a permutation of [0, m) (m is even), so the access stays
    // a gather in the partial iteration.
    uniform int m = programCount + 2;
    foreach (j = 0 ... m) {
        int t = -1 - (j ^ 1);
        #pragma ignore warning(perf)
        err += end[t] != val<T>(cap + t) ? 1 : 0;
    }
    return err;
}

task void f_f(uniform float RET[], uniform float aFOO[]) {
    int r = (int)aFOO[programIndex] - 1;
    int err = check<int8>(aFOO, r) + check<int16>(aFOO, r) + check<float>(aFOO, r);
    RET[programIndex] = err;
}

task void result(uniform float RET[]) { RET[programIndex] = 0; }
