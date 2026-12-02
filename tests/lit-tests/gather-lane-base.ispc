// A base-offset gather takes the constant of lane 0 into its base, so that the
// members of a struct share one offset vector. The constant moves even if the
// new base is outside the array, as in p[2 * programIndex - 1]: the lanes that
// are off read no memory through it (gather-guard-lane0-before.ispc).

// RUN: %{ispc} %s --target=avx2-i32x8 --nowrap -O2 --woff --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=avx2-i32x8 --addressing=64 --nowrap -O2 --woff --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED

struct S {
    int8 a, b, c, d, e, f, g, h;
};

// CHECK-LABEL: @member___
// CHECK: %lane_base = getelementptr i8, ptr %p, i64 1
unmasked int8 member(uniform S p[]) { return p[programIndex].b; }

// CHECK-LABEL: @backward___
// CHECK: %lane_base = getelementptr i8, ptr %p, i64 -1
unmasked int8 backward(uniform int8 p[]) { return p[-3 * programIndex - 1]; }

// CHECK-LABEL: @before_array___
// CHECK: %lane_base = getelementptr i8, ptr %p, i64 -1
int8 before_array(uniform int8 p[], uniform int active) {
    int8 v = 0;
    if ((programIndex > 0) & (programIndex < active))
        v = p[2 * programIndex - 1];
    return v;
}
