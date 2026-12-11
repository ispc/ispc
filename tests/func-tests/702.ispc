#include "test_static.isph"
// Regression test for https://github.com/ispc/ispc/issues/702: write through
// a dereferenced cast and through the address of a reference cast.

struct Foo {
    float x;
    float y;
};

struct Bar {
    float x;
    float y;
};

task void f_f(uniform float RET[], uniform float aFOO[]) {
    Foo f;
    f.x = aFOO[programIndex];
    f.y = 0;
    Bar b;
    b.x = 2 * aFOO[programIndex];
    b.y = 3;
    *(varying Bar *uniform)&f = b;
    (*(varying Bar *uniform)&f).y += 1;
    varying float *uniform p = &(varying float &)f.x;
    *p += 10;
    RET[programIndex] = f.x + 2 * f.y;
}

task void result(uniform float RET[]) { RET[programIndex] = 2 * (programIndex + 1) + 18; }
