// A global that isn't static has one copy for all the targets of a
// multi-target compilation, so an initializer that differs between the
// targets, as one from programCount, TARGET_WIDTH or the size of an array of
// programCount elements, is diagnosed. A single-target compilation accepts
// it, a static global has a copy per target, and an initializer that is the
// same on every target, also of a struct whose type is named by the vector
// width, is a constant. Struct types that contain such a struct, as in an
// address into an array of them, are compared by their elements, so they are
// neither reported as a layout mismatch nor as an initializer that differs.

// RUN: %{ispc} %s -o %t.o --nowrap --target=avx2-i32x8 2>&1 | FileCheck %s -check-prefix=CHECK_SINGLE --allow-empty
// RUN: not %{ispc} %s -o %t.o --nowrap --target=sse4-i32x4,avx2-i32x8 2>&1 | FileCheck %s -check-prefix=CHECK_MULTI
// RUN: not %{ispc} %s -o %t.o --nowrap --target=sse4-i32x4,avx2-i32x8 -O0 2>&1 | FileCheck %s -check-prefix=CHECK_MULTI
// RUN: not %{ispc} %s -o %t.o --nowrap --target=sse4-i32x4,avx2-i32x8 -O0 2>&1 | FileCheck %s -check-prefix=NOWARN

// NOWARN-NOT: Warning

// REQUIRES: X86_ENABLED

// CHECK_SINGLE-NOT: Error

// CHECK_MULTI: [[@LINE+1]]:{{[0-9]+}}: Error: Initializer for global variable "count" differs between targets
uniform int count = programCount;
// CHECK_MULTI: [[@LINE+1]]:{{[0-9]+}}: Error: Initializer for global variable "width" differs between targets
uniform int width = TARGET_WIDTH;
// CHECK_MULTI: [[@LINE+1]]:{{[0-9]+}}: Error: Initializer for global variable "size" differs between targets
uniform int size = sizeof(uniform int[programCount]);
// CHECK_MULTI: [[@LINE+1]]:{{[0-9]+}}: Error: Initializer for global variable "table" differs between targets
uniform int table[3] = {1, programCount, 3};
struct S {
    uniform int a;
    uniform float b;
};
// CHECK_MULTI: [[@LINE+1]]:{{[0-9]+}}: Error: Initializer for global variable "member" differs between targets
uniform S member = {programCount, 2.0};
uniform int arr[16];
// CHECK_MULTI: [[@LINE+1]]:{{[0-9]+}}: Error: Initializer for global variable "address" differs between targets
uniform int *uniform address = &arr[programCount];

// CHECK_MULTI-NOT: Error
static uniform int perTarget = programCount;
uniform int fixed = sizeof(uniform int[8]);
uniform S fixedStruct = {1, 2.0};
uniform S zeroStruct;
uniform int *uniform fixedAddress = &arr[2];
struct Inner {
    uniform int x;
};
struct Outer {
    uniform Inner inner;
    uniform int y;
};
uniform Outer nested[2];
uniform Outer *uniform nestedAddress = &nested[1];

export uniform int test() {
    return count + width + size + table[1] + member.a + *address + perTarget + fixed + fixedStruct.a + zeroStruct.a +
           *fixedAddress + nestedAddress->y;
}
