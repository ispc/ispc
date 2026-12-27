#include "test_static.isph"
uniform int64 s = -1;

task void f_f(uniform float RET[], uniform float aFOO[]) {
    #pragma ignore warning(perf)
    int64 b = atomic_and_global(&s, ~(1ll << programIndex));
    // Only this lane clears its bit, so the old value must still have it set.
    RET[programIndex] = ((b >> programIndex) & 1) ? s : 1;
}

task void result(uniform float RET[]) {
    RET[programIndex] = (programCount >= 64) ? 0 : -(1ll << programCount);
}
