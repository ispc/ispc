// The factored scatters of generic.ispc, which NEON uses, compute the address
// at 64 bits, so that it doesn't wrap where the 32-bit offset * scale + delta
// would. Where the ranges of the operands prove that the 32-bit sum doesn't
// overflow, the scatter takes that sum as its offsets, extended once, so that
// the multiply and the add stay at 32 bits (umlal).

// RUN: %{ispc} %s --target=neon-i32x4 --arch=aarch64 --nowrap -O2 --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=neon-i32x4 --arch=aarch64 --nowrap -O2 --emit-asm -o - | FileCheck %s --check-prefix=ASM

// REQUIRES: ARM_ENABLED

// CHECK-LABEL: @bounded(
// CHECK: add nuw nsw <4 x i32> %{{.*}}, <i32 0, i32 4, i32 8, i32 12>
// CHECK: zext nneg <4 x i32> %{{.*}} to <4 x i64>
// CHECK-NOT: add <4 x i64> {{.*}}<i64 0, i64 4, i64 8, i64 12>
// CHECK: @llvm.masked.scatter
// ASM-LABEL: bounded:
// ASM: umlal
// ASM: ret
export void bounded(uniform int p[], uniform int q[], uniform int b) {
    uniform int *varying r = p + programIndex * (b & 127);
    *(r + programIndex) = q[programIndex];
}

// The range of a sign-extended int16 stride, which known bits lose, and of a
// stride that goes down bound the sum too (smlal for signed offsets).
// CHECK-LABEL: @stride16(
// CHECK: add nsw <4 x i32> %{{.*}}, <i32 0, i32 4, i32 8, i32 12>
// CHECK: sext <4 x i32> %{{.*}} to <4 x i64>
// CHECK-NOT: add <4 x i64> {{.*}}<i64 0, i64 4, i64 8, i64 12>
// CHECK: @llvm.masked.scatter
// ASM-LABEL: stride16:
// ASM: smlal
// ASM: ret
export void stride16(uniform int p[], uniform int q[], uniform int16 b) {
    uniform int *varying r = p + programIndex * b;
    *(r + programIndex) = q[programIndex];
}

// CHECK-LABEL: @downward(
// CHECK: add nsw <4 x i32> %{{.*}}, <i32 0, i32 4, i32 8, i32 12>
// CHECK: sext <4 x i32> %{{.*}} to <4 x i64>
// CHECK-NOT: add <4 x i64> {{.*}}<i64 0, i64 4, i64 8, i64 12>
// CHECK: @llvm.masked.scatter
// ASM-LABEL: downward:
// ASM: smlal
// ASM: ret
export void downward(uniform int p[], uniform int q[], uniform int b) {
    uniform int *varying r = p - programIndex * (b & 127);
    *(r + programIndex) = q[programIndex];
}

// Nothing bounds b, so the offsets and the delta are added at 64 bits.
// CHECK-LABEL: @unbounded(
// CHECK: sext <4 x i32> %{{.*}} to <4 x i64>
// CHECK: add <4 x i64> %{{.*}}, <i64 0, i64 4, i64 8, i64 12>
// CHECK: @llvm.masked.scatter
export void unbounded(uniform int p[], uniform int q[], uniform int b) {
    uniform int *varying r = p + programIndex * b;
    *(r + programIndex) = q[programIndex];
}
