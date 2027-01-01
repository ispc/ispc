#include "test_static.isph"
uniform unsigned int32 s = 0xffffffff;

task void f_f(uniform float RET[], uniform float aFOO[]) {
    int bit = programIndex & 31;
    if (programIndex & 1) {
        #pragma ignore warning(perf)
        atomic_and_global(&s, (unsigned int32)~(1ul << bit));
    }
    RET[programIndex] = (s >> bit) & 1;
}

task void result(uniform float RET[]) { RET[programIndex] = (programIndex & 1) ? 0 : 1; }
