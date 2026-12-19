#include "test_static.isph"
// A varying pointer to a varying element, made by a constant initializer,
// holds the address of the element, and a dereference reads the lane's own
// value in it, also for an array member after another member.
varying int a[4];
varying int *varying gp = &a[programIndex & 3];
struct VS {
    varying int tag;
    varying int m[4];
};
uniform VS vs;
varying int *varying gm = &vs.m[programIndex & 3];

task void f_f(uniform float RET[], uniform float aFOO[]) {
    for (uniform int i = 0; i < 4; ++i) {
        a[i] = i * 100 + programIndex;
        vs.m[i] = i * 100 + programIndex;
    }
    vs.tag = -1000;
    varying int *varying p = &a[(varying int)2];
    varying int *varying lm = &vs.m[programIndex & 3];
    RET[programIndex] = *p + *gp + *gm + *lm;
}

task void result(uniform float RET[]) {
    RET[programIndex] = 200 + programIndex + 3 * ((programIndex & 3) * 100 + programIndex);
}
