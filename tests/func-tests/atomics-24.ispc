#include "test_static.isph"
uniform unsigned int64 s = 0xffffffffffffffff;

task void f_f(uniform float RET[], uniform float aFOO[]) {
    if (programIndex & 1) {
        #pragma ignore warning(perf)
        atomic_and_global(&s, ~(1ull << programIndex));
    }
    RET[programIndex] = (s >> programIndex) & 1;
}

task void result(uniform float RET[]) { RET[programIndex] = (programIndex & 1) ? 0 : 1; }
