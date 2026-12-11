// Check that an lvalue can be explicitly cast to a reference to an
// unrelated type, the same way an existing reference can (#721), and that a
// reference type with unspecified variability can be the target of the cast.
// RUN: %{ispc} --target=avx2-i32x8 --nostdlib --nowrap -O0 --emit-llvm-text -o - %s 2>&1 | FileCheck %s
// RUN: not %{ispc} --target=avx2-i32x8 --nostdlib --nowrap -DERRORS -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=ERR

// REQUIRES: X86_ENABLED

// CHECK-NOT: Error
// CHECK: Warning: Typecasting to type "/*unbound*/ struct Bar &" (variability not specified) from "uniform" type "uniform struct Foo &" results in "uniform" variability.
// CHECK-NOT: Error
// CHECK-LABEL: define void @varying_lvalue
// CHECK: call void @bar(ptr %refcast)
// CHECK: call void @bar(ptr %refcast1)
// CHECK-LABEL: define void @uniform_lvalue
// CHECK: call void @ubar(ptr %refcast)
// CHECK: call void @ubar(ptr %refcast1)
// CHECK-LABEL: define void @const_lvalue
// CHECK: call void @cbar(ptr %refcast)
// CHECK-LABEL: define void @member_lvalue
// CHECK: call void @bar(ptr %refcast)
// CHECK-LABEL: define void @reference
// CHECK: call void @bar(ptr %refcast)

// ERR: Error: Can't convert between incompatible reference types "varying struct Foo &" and "varying struct Bar &" for type cast expression.
// ERR: Error: Can't convert between incompatible reference types "uniform struct Foo &" and "varying struct Bar &" for type cast expression.
// ERR: Error: Can't convert between incompatible reference types "const varying struct Foo &" and "varying struct Bar &" for type cast expression.
// ERR: Error: Can't convert between incompatible reference types "varying struct Foo &" and "varying struct Bar &" for type cast expression.
// ERR: Error: Can't convert between incompatible reference types "varying struct Foo &" and "varying struct Bar &" for type cast expression.
// ERR: Error: Can't convert between incompatible reference types "uniform struct Foo &" and "uniform struct Bar &" for type cast expression.
// ERR-NOT: Assertion

struct Foo {
    float x;
    float y;
};

struct Bar {
    float x;
    float y;
};

struct Outer {
    Foo foo;
};

extern "C" void bar(varying Bar &b);
extern "C" void ubar(uniform Bar &b);
extern "C" void cbar(const varying Bar &b);

#ifndef ERRORS
void varying_lvalue() {
    Foo f;
    bar((varying Bar &)f);
    bar((Bar &)f);
}

void uniform_lvalue() {
    uniform Foo uf;
    ubar((uniform Bar &)uf);
    ubar((Bar &)uf);
}

void const_lvalue(Foo f) {
    const Foo cf = f;
    cbar((const varying Bar &)cf);
}

void member_lvalue(Outer &o) { bar((Bar &)o.foo); }

void reference(Foo &rf) { bar((Bar &)rf); }
#else
Foo make_foo();

// A temporary has no memory to refer to.
void temporary() { bar((Bar &)make_foo()); }

// The layouts of uniform and varying structs differ.
void variability_mismatch() {
    uniform Foo uf;
    bar((varying Bar &)uf);
}

// The cast doesn't drop const.
void drop_const(Foo f) {
    const Foo cf = f;
    bar((Bar &)cf);
}

// A reference has a single address.
void varying_lvalue(uniform Foo a[]) { bar((varying Bar &)a[programIndex]); }

void varying_pointer(uniform Foo *varying p) { bar((varying Bar &)*p); }

void slice(soa<8> Foo a[]) { ubar((uniform Bar &)a[0]); }
#endif
