#include "test_static.isph"
// A varying pointer to a varying element, made by a constant initializer,
// holds the address of the element, and a dereference reads the lane's own
// value in it.
varying int a[4];
varying int *varying gp = &a[programIndex & 3];

task void f_f(uniform float RET[], uniform float aFOO[]) {
    for (uniform int i = 0; i < 4; ++i)
        a[i] = i * 100 + programIndex;
    varying int *varying p = &a[(varying int)2];
    RET[programIndex] = *p + *gp;
}

task void result(uniform float RET[]) {
    RET[programIndex] = 200 + programIndex + (programIndex & 3) * 100 + programIndex;
}
