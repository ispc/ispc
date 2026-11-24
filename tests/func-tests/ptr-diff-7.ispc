#include "test_static.isph"
// The difference of pointers to varying bool counts elements of its size in
// memory, one byte per lane, by which pointer addition steps.
task void f_f(uniform float RET[], uniform float aFOO[]) {
    varying bool vb[4];
    varying bool *varying p = &vb[programIndex & 1];
    varying bool *uniform u = &vb[1];
    RET[programIndex] = ((p + 2) - p) + 10 * (&vb[3] - u) + 100 * ((u + 1) - u);
}

task void result(uniform float RET[]) {
    RET[programIndex] = 122;
}
