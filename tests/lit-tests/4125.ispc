// Regression test for https://github.com/ispc/ispc/issues/4125
// atomic_and_global with a varying value on targets using builtins/generic.ispc
// must emit atomicrmw and, not atomicrmw sub.

// RUN: %{ispc} %s --target=generic-i32x4 --arch=x86-64 -O2 --nowrap --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=generic-i32x8 --arch=x86-64 -O2 --nowrap --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED

// CHECK-LABEL: define void @test_and_i32(
// CHECK-NOT: atomicrmw sub
// CHECK: atomicrmw and ptr %p, i32
// CHECK-LABEL: define void @test_and_i64(
// CHECK-NOT: atomicrmw sub
// CHECK: atomicrmw and ptr %p, i64

export void test_and_i32(uniform int32 *uniform p) {
    varying int32 mask = ~(1 << programIndex);
    atomic_and_global(p, mask);
}

export void test_and_i64(uniform int64 *uniform p) {
    varying int64 mask = ~((int64)1 << programIndex);
    atomic_and_global(p, mask);
}
