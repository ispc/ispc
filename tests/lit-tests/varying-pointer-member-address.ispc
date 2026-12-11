// The pointer to a member of a varying struct reached through a varying
// pointer is computed at 64 bits: the index, the member offset and the lane
// offsets are added to the pointers as GEPs, not as one 32-bit sum, so an
// index near 2^31 plus the member and lane offsets gives the right address.

// RUN: %{ispc} %s --target=avx2-i32x8 --arch=x86-64 --nostdlib -O2 --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED

struct F {
    varying int8 x;
    varying int8 y;
};

// CHECK-LABEL: @member_address___
// CHECK-NOT: <8 x i32>{{.*}}<i32 8, i32 9, i32 10
// CHECK: [[X:%[^ ]+]] = sext <8 x i32> %idx to <8 x i64>
// CHECK: [[P:%[^ ]+]] = getelementptr i8, ptr %p, <8 x i64> [[X]]
// CHECK: [[M:%[^ ]+]] = getelementptr i8, <8 x ptr> [[P]], i64 8
// CHECK: getelementptr i8, <8 x ptr> [[M]], <8 x i64> <i64 0, i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7>
// CHECK: ret <8 x i64>
int64 member_address(uniform int8 *uniform p, int idx) {
    varying int8 *varying q = &((uniform F *varying)(p + idx))->y;
    return (int64)q;
}
