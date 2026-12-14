// Verifies that a narrow varying index that may wrap across the lanes stays a
// gather or a scatter: (uint8)(start + programIndex) is 250..255, 0, 1 for
// start = 250, so its zext isn't a contiguous sequence. The same holds for the
// sext of an int8 and the zext of a uint16 index.

// RUN: %{ispc} %s --target=avx2-i32x8 --nowrap -O2 --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED

uniform int A[512];

// CHECK-LABEL: @load_uint8(
// CHECK-NOT: load <8 x i32>
// CHECK: @llvm.x86.avx2.gather
// CHECK: ret void
export void load_uint8(uniform int start, uniform int out[]) {
    uint8 i = (uint8)(start + programIndex);
    out[programIndex] = A[i];
}

// CHECK-LABEL: @load_int8(
// CHECK-NOT: load <8 x i32>
// CHECK: @llvm.x86.avx2.gather
// CHECK: ret void
export void load_int8(uniform int start, uniform int out[]) {
    int8 i = (int8)(start + programIndex);
    out[programIndex] = A[256 + i];
}

uniform int A16[65536];

// CHECK-LABEL: @load_uint16(
// CHECK-NOT: load <8 x i32>
// CHECK: @llvm.x86.avx2.gather
// CHECK: ret void
export void load_uint16(uniform int start, uniform int out[]) {
    uint16 i = (uint16)(start + programIndex);
    out[programIndex] = A16[i];
}

// CHECK-LABEL: @store_uint8(
// CHECK-NOT: store <8 x i32>
// CHECK: ret void
export void store_uint8(uniform int start) {
    uint8 i = (uint8)(start + programIndex);
    A[i] = programIndex + 1;
}
