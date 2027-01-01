// Regression test for https://github.com/ispc/ispc/issues/1231
// Brace-initialized compile-time constant default parameters for structs and short vectors.

// RUN: %{ispc} %s --target=host --nostdlib --nowrap -O2 --emit-llvm-text -o - 2>&1 | FileCheck %s
// RUN: %{ispc} %s --target=host --nostdlib --nowrap -O0 --emit-llvm-text -o - 2>&1 | FileCheck %s --check-prefix=CHECK-O0
// RUN: not %{ispc} %s -DTEST_ERRORS --target=host --nostdlib --nowrap -o - 2>&1 | FileCheck %s --check-prefix=CHECK-ERR

// CHECK-NOT: Error
// CHECK-O0-NOT: Error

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

#ifndef TEST_ERRORS

static const uniform float K = 3.0f;

uniform float sum_ufoo(uniform Foo f = {1.0f, 2.0f}) { return f.x + f.y; }
uniform float sum_ufoo_partial(uniform Foo f = {1.0f + K}) { return f.x + f.y; }
float sum_vfoo(Foo f = {1.0f, 2.0f}) { return f.x + f.y; }
float sum_cfoo(const Foo f = {5.0f, 6.0f}) { return f.x + f.y; }
float sum_with_bool(WithBool s = {7.0f}) { return s.b ? s.x : -s.x; }
float sum_nested(Nested n = {{1.0f, 2.0f}, {3, 4}, {5.0f, 6.0f}}) {
    return n.a.x + n.a.y + n.v.x + n.v.y + n.arr[0] + n.arr[1];
}
uniform float sum_uvec(uniform float<3> v = {1.0f, 2.0f, 3.0f}) { return v.x + v.y + v.z; }
float sum_vvec(float<3> v = {1.0f, 2.0f}) { return v.x + v.y + v.z; }
uniform int sum_ubvec(uniform bool<2> b = {true, false}) { return (b.x ? 10 : 0) + (b.y ? 1 : 0); }
int sum_vbvec(bool<2> b = {true, false}) { return (b.x ? 10 : 0) + (b.y ? 1 : 0); }

float sink_foo(Foo f = {1.0f, 0.0f});
float sink_vec(float<3> v = {1.0f, 2.0f, 3.0f});

// CHECK-LABEL: @call_uniform_defaults
// CHECK: ret float 2.300000e+01
// CHECK-O0-LABEL: @call_uniform_defaults
uniform float call_uniform_defaults() {
    return sum_ufoo() + sum_ufoo_partial() + sum_uvec() + (uniform float)sum_ubvec();
}

// CHECK-LABEL: @call_varying_defaults
// CHECK: call {{.*}} @sink_foo
// CHECK: call {{.*}} @sink_vec
// CHECK-O0-LABEL: @call_varying_defaults
// CHECK-O0: call {{.*}} @sink_foo
// CHECK-O0: call {{.*}} @sink_vec
float call_varying_defaults() {
    Foo custom = {10.0f, 20.0f};
    return sum_vfoo() + sum_vfoo(custom) + sum_cfoo() + sum_with_bool() + sum_nested() + sum_vvec() +
           (float)sum_vbvec() + sink_foo() + sink_vec();
}

#else

struct Incomplete;
uniform float g = 1.0f;

// CHECK-ERR: Error: Default value for parameter "f" must be a compile-time constant.
void err_nonconst_struct(Foo f = {g, 0.0f}) {}

// CHECK-ERR: Error: Default value for parameter "v" must be a compile-time constant.
void err_nonconst_vec(float<2> v = {g, 0.0f}) {}

// CHECK-ERR: Error: Initializer list for struct "varying struct Foo" must have no more than 2 elements (has 3).
void err_too_many_struct(Foo f = {1.0f, 2.0f, 3.0f}) {}

// CHECK-ERR: Error: Initializer list for vector "varying float<2>" must have no more than 2 elements (has 3).
void err_too_many_vec(float<2> v = {1.0f, 2.0f, 3.0f}) {}

// CHECK-ERR: Error: Default value for parameter "x" must be a compile-time constant.
void err_scalar(int x = {1}) {}

// CHECK-ERR: Error: Default value for parameter "r" must be a compile-time constant.
void err_ref(Foo &r = {1.0f, 2.0f}) {}

// CHECK-ERR: Error: Default value for parameter "inc" must be a compile-time constant.
void err_incomplete(Incomplete inc = {1.0f}) {}

// CHECK-ERR: Error: Parameter "x" is missing default
void err_missing_after(Foo f = {1.0f, 2.0f}, int x) {}

#endif
