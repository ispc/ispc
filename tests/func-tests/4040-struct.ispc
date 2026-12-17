#include "test_static.isph"

struct Point {
    float<2> xy;
    float z;
};

task void f_f(uniform float result[], uniform float a[]) {
    varying Point *uniform p = (varying Point *uniform)(a + 1);
    varying Point v = *p;
    result[programIndex] = v.xy.x + v.xy.y + v.z;
}

task void result(uniform float result[]) {
    result[programIndex] = 3 * (programIndex + 2 + programCount);
}
