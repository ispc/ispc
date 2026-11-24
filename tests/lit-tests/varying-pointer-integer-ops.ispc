// The loads, stores, selects and comparisons of varying pointers fold as
// their integer forms do.

// RUN: %{ispc} %s --target=avx2-i32x8 --nowrap -O2 --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED

// The pointers stored to p are forwarded to *p, a vector load from a.
// CHECK-LABEL: @forward___
// CHECK: store <8 x ptr> %{{.*}}, ptr @p
// CHECK-NEXT: load <8 x i32>, ptr %a
uniform int *varying p;
unmasked int forward(uniform int a[]) {
    p = &a[programIndex];
    return *p;
}

// Both arms of the select are based on a, so the gather keeps a as its base.
// Its offsets are 64-bit: the sum of the 32-bit index and the lane offsets
// isn't known to fit in 32 bits.
// CHECK-LABEL: @choose___
// CHECK: @llvm.x86.avx2.gather.q.d.256(<4 x i32> poison, ptr {{.*}}%a, <4 x i64>
unmasked int choose(uniform int a[], uniform int i, int x) {
    return (i ? a + (varying int)i : a + x)[programIndex];
}

// &a[i] == a is i == 0.
// CHECK-LABEL: @same___
// CHECK: icmp eq <8 x i32> %i, zeroinitializer
unmasked bool same(uniform int a[], int i) {
    return &a[i] == a;
}
