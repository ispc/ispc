// A base-offset gather takes the constant of lane 0 into its base, so that the
// members of a struct share one offset vector. An emulated gather reads the
// base for the lanes that are off, so the constant moves only if the new base
// lies between the old one and every lane's address: inside the object that
// the old base and the lanes that are on are in. p[2 * programIndex - 1]
// keeps its base p: with only lane 1 on, p - 1 may be outside the array.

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
// CHECK-NOT: lane_base
// CHECK: {{^}}}
int8 before_array(uniform int8 p[], uniform int active) {
    int8 v = 0;
    if ((programIndex > 0) & (programIndex < active))
        v = p[2 * programIndex - 1];
    return v;
}
