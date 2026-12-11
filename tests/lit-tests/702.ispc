// Regression test for https://github.com/ispc/ispc/issues/702
// The operand of unary '*' and '&' can be a type cast, as in C.

// RUN: %{ispc} %s --target=host --nostdlib --nowrap -O2 --emit-llvm-text -o - 2>&1 | FileCheck %s

// CHECK-NOT: Error

struct Foo {
    float x;
    float y;
};

struct Bar {
    float x;
    float y;
};

extern "C" void bar(varying Bar &b);

// CHECK-LABEL: @deref_cast_struct
// CHECK: call void @bar
// CHECK: call void @bar
void deref_cast_struct() {
    Foo f;
    bar(*(varying Bar *uniform)&f);
    bar(*(varying Bar *)&f);
}

// The cast applies to the pointer before it is dereferenced, so the load is i32.
// CHECK-LABEL: @deref_cast_int
// CHECK: load i32
uniform int deref_cast_int(uniform int8 *uniform p) { return *(uniform int *)p; }

// CHECK-LABEL: @neg_deref_cast
// CHECK: load i32
uniform int neg_deref_cast(uniform int8 *uniform p) { return -*(uniform int *)p; }

// CHECK-LABEL: @addr_deref_cast
uniform int *uniform addr_deref_cast(uniform int8 *uniform p) { return &*(uniform int *)p; }

// The operand of '&' is a cast expression, not a unary expression.
// CHECK-LABEL: @addr_ref_cast
// CHECK: ret ptr %r
uniform int *uniform addr_ref_cast(uniform int &r) { return &(uniform int &)r; }
