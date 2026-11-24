// The Xe gathers with 64-bit offsets sign-extend their 32-bit scale, so a
// scale of -1 subtracts the offset, as in the broadcast that an all-on mask
// gives.

// RUN: %{ispc} %s --target=xehpg-x16 -O2 --nowrap --woff --emit-llvm-text -o - | FileCheck %s

// REQUIRES: XE_ENABLED

// The offsets of g vary, so that it stays a gather whatever the mask.
// CHECK-LABEL: define spir_func <16 x i32> @g___
// CHECK-NOT: 4294967295
// CHECK: <i64 -1, i64 -3, i64 -5,
// CHECK: @llvm.genx.svm.gather
int g(uniform int8 p[], bool m) {
    return __pseudo_gather_base_offsets64_i32(p, -1, (int64)(2 * programIndex + 1), m);
}

// CHECK-LABEL: define spir_func <16 x i32> @h
// CHECK: getelementptr i8, ptr %p, i64 -1
int h(uniform int8 p[]) { return __pseudo_gather_base_offsets64_i32(p, -1, 1ll, true); }

// The lanes of s write to different addresses.
// CHECK-LABEL: define spir_func void @s
// CHECK-NOT: 4294967295
// CHECK: <i64 -1, i64 -5, i64 -9,
// CHECK: @llvm.genx.svm.scatter
void s(uniform int8 p[], int v, bool m) {
    __pseudo_scatter_base_offsets64_i32(p, -1, (int64)(4 * programIndex + 1), v, m);
}
