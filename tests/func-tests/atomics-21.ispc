#include "test_static.isph"
uniform int32 s = -1;

task void f_f(uniform float RET[], uniform float aFOO[]) {
    int bit = programIndex & 31;
    #pragma ignore warning(perf)
    int32 b = atomic_and_global(&s, (int32)~(1ul << bit));
    // Only this lane clears its bit (for the first 32 lanes), so the old value must still have it set.
    RET[programIndex] = (programIndex >= 32 || ((b >> bit) & 1)) ? s : 1;
}

task void result(uniform float RET[]) {
    RET[programIndex] = (programCount >= 32) ? 0 : -(1ll << programCount);
}
