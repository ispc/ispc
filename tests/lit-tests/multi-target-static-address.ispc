// A global that isn't static has one copy for all the targets of a
// multi-target compilation, and a static global one copy per target, so the
// first can't be initialized with the address of the second. A single-target
// compilation accepts it, and a static pointer to a static global or a global
// pointer to a global is a constant also for multiple targets.

// RUN: %{ispc} %s -o %t.o --nowrap --target=avx2-i32x8 2>&1 | FileCheck %s -check-prefix=CHECK_SINGLE --allow-empty
// RUN: not %{ispc} %s -o %t.o --nowrap --target=sse4-i32x4,avx2-i32x8 2>&1 | FileCheck %s -check-prefix=CHECK_MULTI

// REQUIRES: X86_ENABLED

// CHECK_SINGLE-NOT: Error

struct S {
    uniform int tag;
    uniform int a[2];
};
static uniform S s = {1, {2, 3}};
static uniform int arr[2] = {4, 5};
uniform S gs = {1, {2, 3}};

// CHECK_MULTI: [[@LINE+1]]:{{[0-9]+}}: Error: Initializer for global variable "member" refers to a static global
uniform int *uniform member = &s.a[1];
// CHECK_MULTI: [[@LINE+1]]:{{[0-9]+}}: Error: Initializer for global variable "decayed" refers to a static global
uniform int *uniform decayed = arr;
// CHECK_MULTI: [[@LINE+1]]:{{[0-9]+}}: Error: Initializer for global variable "braced" refers to a static global
uniform int *uniform braced = {&arr[1]};
// CHECK_MULTI-NOT: Error
static uniform int *uniform staticMember = &s.a[1];
uniform int *uniform globalMember = &gs.a[1];

export uniform int test() { return *member + *decayed + *braced + *staticMember + *globalMember; }
