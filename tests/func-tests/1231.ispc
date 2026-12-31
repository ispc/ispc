#include "test_static.isph"
// Regression test for https://github.com/ispc/ispc/issues/1231:
// Brace-initialized default parameters for structs and short vectors.

static const uniform float K = 3.0f;

struct Foo {
    float x;
    float y;
};

struct WithBool {
    float x;
    bool b;
};

struct Nested {
    Foo a;
    int<2> v;
    float arr[2];
};

float bar_varying(Foo f = {1.0f, 2.0f}) { return f.x + f.y; }
uniform float bar_uniform(uniform Foo f = {1.0f + K}) { return f.x + f.y; }
float bar_const(const Foo f = {5.0f, 6.0f}) { return f.x + f.y; }
float bar_bool_struct(WithBool s = {7.0f}) { return s.b ? s.x : -s.x; }
float bar_nested(Nested n = {{1.0f, 2.0f}, {3, 4}, {5.0f, 6.0f}}) {
    return n.a.x + n.a.y + n.v.x + n.v.y + n.arr[0] + n.arr[1];
}
float bar_vec(float<3> v = {1.0f, 2.0f}) { return v.x + v.y + v.z; }
uniform float bar_uvec(uniform float<3> v = {1.0f, 2.0f, 3.0f}) { return v.x + v.y + v.z; }
int bar_bvec(bool<2> b = {true, false}) { return (b.x ? 10 : 0) + (b.y ? 1 : 0); }
uniform int bar_ubvec(uniform bool<2> b = {true, false}) { return (b.x ? 10 : 0) + (b.y ? 1 : 0); }

template <typename T> T bar_templ(T x, uniform Foo f = {2.0f, 3.0f}) { return x + (T)(f.x + f.y); }

task void f_f(uniform float RET[], uniform float aFOO[]) {
    float acc = 0.0f;
    acc += bar_varying();
    acc += bar_varying();
    Foo custom = {10.0f, 20.0f};
    acc += bar_varying(custom);
    acc += bar_uniform();
    acc += bar_const();
    acc += bar_bool_struct();
    acc += bar_nested();
    acc += bar_vec();
    acc += bar_uvec();
    acc += (float)bar_bvec();
    acc += (float)bar_ubvec();
    acc += bar_templ(1.0f);
    if (programIndex > 0) {
        acc += bar_varying();
    }
    RET[programIndex] = acc;
}

task void result(uniform float RET[]) { RET[programIndex] = programIndex > 0 ? 103.0f : 100.0f; }
