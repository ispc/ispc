#include "test_static.isph"
// A varying ?: of pointers whose lanes point into different objects: a
// global, the caller's array and a local array.
uniform float g[80];

task void f_f(uniform float RET[], uniform float aFOO[]) {
    uniform float local[80];
    for (uniform int i = 0; i < 80; ++i) {
        g[i] = 100 + i;
        local[i] = 200 + i;
    }
    int lane = programIndex;
    uniform float *varying p = (lane % 3 == 0) ? &g[lane] : ((lane % 3 == 1) ? &aFOO[lane] : &local[lane]);
    uniform float *varying q = (lane & 1) ? p + 1 : p;
    RET[programIndex] = *q;
}

task void result(uniform float RET[]) {
    int lane = programIndex;
    int i = (lane & 1) ? lane + 1 : lane;
    if (lane % 3 == 0)
        RET[programIndex] = 100 + i;
    else if (lane % 3 == 1)
        RET[programIndex] = i + 1;
    else
        RET[programIndex] = 200 + i;
}
