// Regression test for https://github.com/ispc/ispc/issues/702
// The operand of unary '*' and '&' can be a type cast, as in C.

// RUN: %{ispc} %s --target=host --nostdlib --nowrap -O2 --emit-llvm-text -o - 2>&1 | FileCheck %s
// RUN: not %{ispc} %s -DERROR --target=host --nostdlib --nowrap -o %t.o 2>&1 | FileCheck %s --check-prefix=CHECK-ERROR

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

// The address of a reference cast is the address of the referenced variable.
// CHECK-LABEL: @addr_ref_cast
// CHECK: ret ptr %r
uniform unsigned int *uniform addr_ref_cast(uniform int &r) { return &(uniform unsigned int &)r; }

typedef void F();
void g() {}

// The address of a function is still allowed.
// CHECK-LABEL: @addr_func
// CHECK: ret ptr @g
F *uniform addr_func() { return &g; }

#ifdef ERROR
// A pointer cast produces a value with no storage, so its address can't be taken.
// CHECK-ERROR: 702.ispc:[[@LINE+1]]:{{[0-9]+}}: Error: Illegal to take address of non-lvalue or function.
uniform int *uniform addr_ptr_cast(uniform int *uniform p) { return &(uniform int *uniform)p; }
// CHECK-ERROR: 702.ispc:[[@LINE+1]]:{{[0-9]+}}: Error: Illegal to take address of non-lvalue or function.
uniform int *uniform addr_paren_ptr_cast(uniform int *uniform p) { return &((uniform int *uniform)p); }
// Type checking replaces a value cast of a reference with a dereference of it.
typedef uniform int *uniform P;
// CHECK-ERROR: 702.ispc:[[@LINE+1]]:{{[0-9]+}}: Error: Illegal to take address of non-lvalue or function.
P addr_ptr_cast_of_ref(P &r) { return &(P)r; }
// A function type isn't a valid cast target.
// CHECK-ERROR: 702.ispc:[[@LINE+1]]:{{[0-9]+}}: Error: Can't type cast from type "{{.*}}void()" to function type "{{.*}}void()".
F *uniform addr_func_cast() { return &(F)g; }
// CHECK-ERROR: 702.ispc:[[@LINE+1]]:{{[0-9]+}}: Error: Can't type cast from type "{{.*}}void()" to function type "{{.*}}void()".
F *uniform addr_paren_func_cast() { return &((F)g); }
#endif
